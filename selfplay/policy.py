"""Numpy-only copy of an SB3 PPO MlpPolicy actor, and an arena ``Agent``
that flies it from the ICD obs stream.

Snapshots for the self-play pool are stored as ``.npz`` (actor weights only)
so env workers need neither torch nor the SB3 zip loader, and the same file
is what a HOST player would load.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from arena.agents.base import Agent, InitInfo

from .actions import bins_to_semantic, semantic_to_surfaces, throttle_table
from .config import ACTION_REPEAT, N_BINS
from .features import IcdTracker, observe

_ACTS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.0)}


class NumpyPolicy:
    """``throttle_levels``: the throttle command of each bin of the last action axis (its decoding), or None
    for the classic 21-bin axis (command = bin / 20). The decoding travels with the policy: a snapshot whose
    throttle axis is not the classic one MUST say so, otherwise construction / load raises (an old decoder
    would silently fly a 3-bin policy at throttle 0 / 0.05 / 0.10)."""

    def __init__(self, weights: List[np.ndarray], biases: List[np.ndarray], act_w: np.ndarray, act_b: np.ndarray,
                 nvec: Sequence[int], activation: str = "tanh",
                 throttle_levels: Optional[Sequence[float]] = None) -> None:
        self.weights = [np.asarray(w, dtype=np.float64) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float64) for b in biases]
        self.act_w = np.asarray(act_w, dtype=np.float64)
        self.act_b = np.asarray(act_b, dtype=np.float64)
        self.nvec = [int(n) for n in nvec]
        self.activation = activation
        self._f = _ACTS[activation]
        self._splits = np.cumsum(self.nvec)[:-1]
        if throttle_levels is None:
            if self.nvec[3] != N_BINS:
                raise ValueError(f"throttle axis has {self.nvec[3]} bins but the policy carries no throttle_levels: "
                                 f"refusing to decode it as the classic {N_BINS}-bin axis")
            self.throttle_levels: Optional[Tuple[float, ...]] = None
        else:
            levels = tuple(float(x) for x in np.asarray(throttle_levels, dtype=np.float64).reshape(-1))
            if len(levels) != self.nvec[3]:
                raise ValueError(f"throttle_levels has {len(levels)} entries but nvec[3] = {self.nvec[3]}")
            if not all(0.0 <= x <= 1.0 for x in levels):
                raise ValueError(f"throttle_levels outside [0, 1]: {levels}")
            self.throttle_levels = levels

    # ---- conversion -----------------------------------------------------
    @classmethod
    def from_sb3(cls, policy) -> "NumpyPolicy":
        import torch.nn as nn

        ws, bs, act = [], [], "tanh"
        for mod in policy.mlp_extractor.policy_net:
            if isinstance(mod, nn.Linear):
                ws.append(mod.weight.detach().cpu().numpy())
                bs.append(mod.bias.detach().cpu().numpy())
            elif isinstance(mod, nn.ReLU):
                act = "relu"
        an = policy.action_net
        nvec = policy.action_space.nvec.tolist()
        # the throttle axis size of the trained net decides the decoding (None for the classic 21 bins)
        levels = None if nvec[3] == N_BINS else throttle_table(nvec[3])
        return cls(ws, bs, an.weight.detach().cpu().numpy(), an.bias.detach().cpu().numpy(), nvec, act,
                   throttle_levels=levels)

    def save(self, path) -> None:
        d = {f"w{i}": w for i, w in enumerate(self.weights)}
        d.update({f"b{i}": b for i, b in enumerate(self.biases)})
        if self.throttle_levels is not None:  # classic snapshots keep the exact 9-key layout
            d["throttle_levels"] = np.asarray(self.throttle_levels, dtype=np.float64)
        np.savez(path, act_w=self.act_w, act_b=self.act_b, nvec=np.asarray(self.nvec),
                 activation=np.asarray(self.activation), n_layers=np.asarray(len(self.weights)), **d)

    @classmethod
    def load(cls, path) -> "NumpyPolicy":
        with np.load(path, allow_pickle=False) as z:
            n = int(z["n_layers"])
            levels = z["throttle_levels"].tolist() if "throttle_levels" in z.files else None
            return cls([z[f"w{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)], z["act_w"], z["act_b"],
                       z["nvec"].tolist(), str(z["activation"]), throttle_levels=levels)

    # ---- inference ------------------------------------------------------
    def logits(self, obs: np.ndarray) -> List[np.ndarray]:
        x = np.asarray(obs, dtype=np.float64)
        for w, b in zip(self.weights, self.biases):
            x = self._f(x @ w.T + b)
        return np.split(x @ self.act_w.T + self.act_b, self._splits, axis=-1)

    def act(self, obs: np.ndarray, deterministic: bool = True, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        out = []
        for lg in self.logits(obs):
            if deterministic:
                out.append(int(np.argmax(lg)))
            else:
                p = np.exp(lg - lg.max())
                p /= p.sum()
                out.append(int((rng or np.random.default_rng()).choice(len(p), p=p)))
        return np.asarray(out, dtype=np.int64)


def load_policy(path) -> NumpyPolicy:
    """.npz snapshot, or an SB3 PPO .zip checkpoint (actor extracted on load)."""
    path = Path(path)
    if path.suffix == ".npz":
        return NumpyPolicy.load(path)
    from stable_baselines3 import PPO

    return NumpyPolicy.from_sb3(PPO.load(str(path), device="cpu").policy)


class PolicyAgent(Agent):
    """Deploy path: 60 Hz ``act(obs)`` with only the ICD obs, deciding every
    ``ACTION_REPEAT`` ticks and holding the command in between -- the same
    timing as ``SelfPlayEnv`` (decision on the obs at tick 0, 6, 12, ...).
    Records the minimum own altitude seen for evaluation reports."""

    def __init__(self, policy: NumpyPolicy, round_seconds: float = 300.0, action_curve: float = 1.5,
                 proxy_cone_deg: float = 5.0, deterministic: bool = True, seed: Optional[int] = None) -> None:
        self.policy = policy
        # decoding of the throttle bins follows the policy (read once: diag6/trace.py later swaps in a recording wrapper)
        self.throttle_levels = getattr(policy, "throttle_levels", None)
        self.round_seconds = round_seconds
        self.curve = action_curve
        self.proxy_cone_deg = proxy_cone_deg
        self.deterministic = deterministic
        self._rng = np.random.default_rng(seed)
        self.tracker = IcdTracker(1.0 / 60.0, proxy_cone_deg)
        self.min_alt_m = float("inf")
        self._tick = 0
        self._prev_u = (0.0, 0.0, 0.0, 0.5)
        self._cmd = semantic_to_surfaces(*self._prev_u)
        self._last_bins = None

    def reset(self, side: int, init: InitInfo) -> None:
        self.tracker = IcdTracker(1.0 / init.sim_hz, self.proxy_cone_deg)
        self.min_alt_m = float("inf")
        self._tick = 0
        self._prev_u = (0.0, 0.0, 0.0, 0.5)
        self._cmd = semantic_to_surfaces(*self._prev_u)

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self._tick > 0:
            self.tracker.update(obs)
        self.min_alt_m = min(self.min_alt_m, float(obs[2]) * 0.3048)
        if self._tick % ACTION_REPEAT == 0:
            feat = observe(obs, self.tracker.t_att_own, self.tracker.t_threat_enemy, self.tracker.t,
                           self.round_seconds, self._prev_u)
            bins = self.policy.act(feat, self.deterministic, self._rng)
            self._last_bins = bins
            self._prev_u = bins_to_semantic(bins, self.curve, self.throttle_levels)
            self._cmd = semantic_to_surfaces(*self._prev_u)
        self._tick += 1
        return self._cmd.copy()

