"""6c-1: batched argmax inference of a NumpyPolicy snapshot (selfplay/policy.py).

    pol = PolicyBatch(path_or_NumpyPolicy, device="cuda", dtype=torch.float64, mode="fast")
    bins = pol.act(feat)          # feat (B, 44) float32 tensor -> (B, 4) long

The network is the snapshot's MLP actor: hidden layers ``x = act(x @ W.T + b)`` (tanh or relu), then
``logits = x @ act_w.T + act_b`` split by ``nvec``; each axis takes argmax (first maximum on ties), as
``NumpyPolicy.act(deterministic=True)``.  The input is the float32 feature vector cast to float64.

mode "fast": torch matmul on ``device`` in ``dtype``.
mode "exact" (CPU): the batched matmul (BLAS gemm) does not round like the CPU path's per-row
``x @ w.T`` (gemv) -- logits differ in the last bits (max 3.6e-14 measured, duel.md section 1.7).
The batch is computed with numpy, and every row whose best and second-best logit on some axis are
closer than ``tie_tol`` is recomputed with the original ``NumpyPolicy.act`` on that single row, so
the chosen bins are the CPU's.  ``n_fallback`` counts those rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import torch

from selfplay.policy import NumpyPolicy

Tensor = torch.Tensor


class PolicyBatch:
    def __init__(self, policy: Union[str, Path, NumpyPolicy], device="cpu", dtype=torch.float64,
                 mode: str = "exact", tie_tol: float = 1e-9):
        self.np_policy = policy if isinstance(policy, NumpyPolicy) else NumpyPolicy.load(policy)
        p = self.np_policy
        self.mode = mode
        self.device = torch.device(device)
        self.dtype = dtype
        if mode == "exact" and (self.device.type != "cpu" or dtype != torch.float64):
            raise ValueError("mode='exact' is CPU float64 only")
        self.nvec = list(p.nvec)
        self.throttle_levels = p.throttle_levels
        self.activation = p.activation
        self.tie_tol = float(tie_tol)
        f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64)).to(self.device, dtype)
        self.W = [f(w) for w in p.weights]
        self.b = [f(b) for b in p.biases]
        self.Wa, self.ba = f(p.act_w), f(p.act_b)
        self._act = torch.tanh if p.activation == "tanh" else torch.relu
        self.splits = np.cumsum([0] + self.nvec).tolist()
        self.n_fallback = 0
        self.n_rows = 0

    # ------------------------------------------------------------------
    def logits(self, feat: Tensor) -> Tensor:
        x = feat.to(self.device, self.dtype)
        for W, b in zip(self.W, self.b):
            x = self._act(x @ W.T + b)
        return x @ self.Wa.T + self.ba

    def _argmax(self, lg: Tensor) -> Tensor:
        return torch.stack([lg[:, a:b].argmax(1) for a, b in zip(self.splits[:-1], self.splits[1:])], 1)

    def act(self, feat: Tensor) -> Tensor:
        if self.mode != "exact":
            return self._argmax(self.logits(feat))
        p = self.np_policy
        x = np.asarray(feat.detach().cpu().numpy(), dtype=np.float64)
        for w, b in zip(p.weights, p.biases):
            x = p._f(x @ w.T + b)
        lg = x @ p.act_w.T + p.act_b
        bins = np.empty((lg.shape[0], len(self.nvec)), dtype=np.int64)
        close = np.zeros(lg.shape[0], dtype=bool)
        for k, (a, b) in enumerate(zip(self.splits[:-1], self.splits[1:])):
            seg = lg[:, a:b]
            bins[:, k] = seg.argmax(1)
            top2 = np.sort(seg, axis=1)[:, -2:]
            close |= (top2[:, 1] - top2[:, 0]) <= self.tie_tol * np.maximum(1.0, np.abs(top2[:, 1]))
        rows = np.nonzero(close)[0]
        f32 = feat.detach().cpu().numpy()
        for i in rows:  # near-ties only: the original single-row numpy path decides
            bins[i] = p.act(f32[i], True)
        self.n_fallback += len(rows)
        self.n_rows += lg.shape[0]
        return torch.as_tensor(bins, device=self.device)
