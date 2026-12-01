"""6d-1: PPO on the device (torch), the same algorithm as the CPU trainer's SB3 PPO (selfplay/train.py).

Network = SB3 ``ActorCriticPolicy`` with ``net_arch=dict(pi=[256, 256], vf=[256, 256])``, ``activation_fn=Tanh``
(train.py:407-413): FlattenExtractor (identity on the 44-dim obs), two separate MLPs (no shared layers), action
head Linear(256, sum(nvec)) of a MultiCategorical distribution, value head Linear(256, 1).  The parameter names
are SB3's (``mlp_extractor.policy_net.0.weight`` ...), so ``state_dict()`` loads into an SB3 policy as is.
Initialisation = SB3 ortho_init (orthogonal, gain sqrt(2) for the MLPs, 0.01 action head, 1 value head, biases
0) + the throttle-bias init of train.py:50-63 (log(.15, .15, .70) for the 3 throttle bins).

Loss = SB3 PPO.train (ppo.py:204-278 of SB3 2.4.0): per-minibatch advantage normalisation (std + 1e-8, unbiased
std), clipped surrogate, value loss MSE(returns, values) without value clipping, entropy loss -mean(entropy),
loss = pg + ent_coef * ent + vf_coef * vf, grad-norm clip, Adam(eps=1e-5), constant lr, no target_kl.
GAE = SB3 RolloutBuffer.compute_returns_and_advantage (episode_starts[t+1] = done[t]; a done step never
bootstraps; the CPU env's timeout is a true terminal, truncated is always False).

Differences to SB3 (numerics only, not the algorithm): actions are sampled by Gumbel-max from our own
torch.Generator (SB3: torch.multinomial via Categorical.sample); log-prob = sum(one-hot * log_softmax) (a gather
would make the backward non-deterministic on CUDA); samples of invalid rounds are dropped (SB3 has none);
loss statistics are reduced on the device and read once per update.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor

THROTTLE_INIT_PROBS = {3: (0.15, 0.15, 0.70)}     # = selfplay/train.py:42


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 65536
    normalize_advantage: bool = True
    adam_eps: float = 1e-5

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ network
class _MlpExtractor(nn.Module):
    def __init__(self, obs_dim: int, hidden: Sequence[int]):
        super().__init__()

        def mlp():
            layers, d = [], obs_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.Tanh()]
                d = h
            return nn.Sequential(*layers)
        self.policy_net = mlp()
        self.value_net = mlp()


class ActorCritic(nn.Module):
    """SB3 MlpPolicy (separate pi / vf MLPs, Tanh) for a MultiDiscrete action space."""

    def __init__(self, obs_dim: int = 44, nvec: Sequence[int] = (21, 21, 21, 3), hidden: Sequence[int] = (256, 256),
                 throttle_init: bool = True):
        super().__init__()
        self.obs_dim, self.nvec, self.hidden = int(obs_dim), [int(n) for n in nvec], [int(h) for h in hidden]
        self.mlp_extractor = _MlpExtractor(obs_dim, hidden)
        self.action_net = nn.Linear(self.hidden[-1], sum(self.nvec))
        self.value_net = nn.Linear(self.hidden[-1], 1)
        # SB3 ActorCriticPolicy._build (policies.py:611-631): module.apply(init_weights(gain)) in this order
        for module, gain in ((self.mlp_extractor, math.sqrt(2)), (self.action_net, 0.01), (self.value_net, 1.0)):
            module.apply(lambda m, g=gain: _init_weights(m, g))
        if throttle_init and self.nvec[3] in THROTTLE_INIT_PROBS:      # train.py:50-63
            off = sum(self.nvec[:3])
            probs = THROTTLE_INIT_PROBS[self.nvec[3]]
            with torch.no_grad():
                self.action_net.bias[off:off + self.nvec[3]] = torch.tensor(
                    np.log(np.asarray(probs, dtype=np.float64)), dtype=self.action_net.bias.dtype)
        # one-hot helper layout: axis offsets
        self._off = np.concatenate([[0], np.cumsum(self.nvec)]).tolist()

    def forward(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
        """obs (B, 44) float32 -> (logits (B, sum nvec), value (B,))."""
        lat_pi = self.mlp_extractor.policy_net(obs)
        lat_vf = self.mlp_extractor.value_net(obs)
        return self.action_net(lat_pi), self.value_net(lat_vf).squeeze(-1)

    def logits_only(self, obs: Tensor) -> Tensor:
        return self.action_net(self.mlp_extractor.policy_net(obs))

    # ---------------------------------------------------------- distribution (MultiCategorical)
    def split(self, logits: Tensor) -> List[Tensor]:
        return list(torch.split(logits, self.nvec, dim=-1))

    def log_prob_entropy(self, logits: Tensor, actions: Tensor) -> Tuple[Tensor, Tensor]:
        """Sum over the 4 axes of log pi(a) and of the entropy (SB3 MultiCategoricalDistribution)."""
        lp = 0.0
        ent = 0.0
        for ax, lg in enumerate(self.split(logits)):
            lsm = torch.log_softmax(lg, dim=-1)
            oh = F.one_hot(actions[:, ax].long(), lg.shape[-1]).to(lsm.dtype)
            lp = lp + (lsm * oh).sum(-1)
            ent = ent - (torch.exp(lsm) * lsm).sum(-1)
        return lp, ent

    def sample(self, logits: Tensor, gen: torch.Generator) -> Tensor:
        """Gumbel-max sample of every axis -> (B, 4) long."""
        u = torch.rand(logits.shape, generator=gen, device=logits.device, dtype=logits.dtype)
        g = -torch.log(-torch.log(u.clamp(min=1e-20, max=1.0 - 1e-7)))
        out = [torch.argmax(lg + gg, dim=-1) for lg, gg in zip(self.split(logits), self.split(g))]
        return torch.stack(out, dim=1)

    def argmax(self, logits: Tensor) -> Tensor:
        return torch.stack([torch.argmax(lg, dim=-1) for lg in self.split(logits)], dim=1)


def _init_weights(m: nn.Module, gain: float) -> None:
    """SB3 BasePolicy.init_weights (policies.py:309-316)."""
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


def make_optimizer(model: nn.Module, cfg: PPOConfig) -> torch.optim.Optimizer:
    return torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)


# ------------------------------------------------------------------ export to the CPU NumpyPolicy format
def to_numpy_policy(model: ActorCritic, throttle_levels: Optional[Sequence[float]]):
    """-> selfplay.policy.NumpyPolicy (actor only, float64 copies of the float32 weights), the same layout as
    NumpyPolicy.from_sb3 (policy.py:56-71)."""
    from selfplay.policy import NumpyPolicy

    ws, bs = [], []
    for mod in model.mlp_extractor.policy_net:
        if isinstance(mod, nn.Linear):
            ws.append(mod.weight.detach().cpu().numpy())
            bs.append(mod.bias.detach().cpu().numpy())
    an = model.action_net
    return NumpyPolicy(ws, bs, an.weight.detach().cpu().numpy(), an.bias.detach().cpu().numpy(), model.nvec, "tanh",
                       throttle_levels=throttle_levels)


# ------------------------------------------------------------------ rollout buffer and GAE
class RolloutBuffer:
    """Preallocated (T, G, ...) device buffers of one rollout."""

    def __init__(self, T: int, G: int, obs_dim: int, n_axes: int, device):
        self.T, self.G = int(T), int(G)
        z = lambda *s, dtype=torch.float32: torch.zeros(s, dtype=dtype, device=device)
        self.obs = z(T, G, obs_dim)
        self.actions = z(T, G, n_axes, dtype=torch.uint8)
        self.logp = z(T, G)
        self.values = z(T, G)
        self.rewards = z(T, G)
        self.dones = z(T, G, dtype=torch.bool)
        self.invalid = z(T, G, dtype=torch.bool)
        self.adv = z(T, G)
        self.returns = z(T, G)
        self.keep = z(T, G, dtype=torch.bool)


def compute_gae(rewards: Tensor, values: Tensor, dones: Tensor, last_values: Tensor, gamma: float,
                lam: float) -> Tuple[Tensor, Tensor]:
    """SB3 RolloutBuffer.compute_returns_and_advantage, batched over the games: (T, G) float32 each,
    ``dones[t]`` = the step t ended the round (the obs after it is the next round's first one) -> (adv, returns).
    next_non_terminal(t) = 1 - dones[t]; next value = values[t+1] (t < T-1) or last_values."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_values)
    nnt_all = 1.0 - dones.to(rewards.dtype)
    for t in range(T - 1, -1, -1):
        nv = last_values if t == T - 1 else values[t + 1]
        nnt = nnt_all[t]
        delta = rewards[t] + gamma * nv * nnt - values[t]
        last = delta + gamma * lam * nnt * last
        adv[t] = last
    return adv, adv + values


def invalid_mask(dones: Tensor, invalid: Tensor) -> Tensor:
    """(T, G) bool: True for the samples of a round that ended invalid within this rollout (to be dropped).
    Sample t belongs to the round that ends at the first done s >= t; a round that has not ended by the end of
    the rollout is kept (its invalid end, if any, is only seen in the next rollout)."""
    T = dones.shape[0]
    m = torch.zeros_like(dones)
    carry = torch.zeros_like(dones[0])
    for t in range(T - 1, -1, -1):
        carry = torch.where(dones[t], invalid[t], carry)
        m[t] = carry
    return m


# ------------------------------------------------------------------ loss (SB3 PPO.train, one minibatch)
def ppo_loss(model: ActorCritic, obs: Tensor, actions: Tensor, old_logp: Tensor, adv: Tensor, returns: Tensor,
             cfg: PPOConfig) -> Dict[str, Tensor]:
    logits, values = model(obs)
    log_prob, entropy = model.log_prob_entropy(logits, actions)
    if cfg.normalize_advantage and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = torch.exp(log_prob - old_logp)
    pl1 = adv * ratio
    pl2 = adv * torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range)
    policy_loss = -torch.min(pl1, pl2).mean()
    value_loss = F.mse_loss(returns, values)
    entropy_loss = -torch.mean(entropy)
    loss = policy_loss + cfg.ent_coef * entropy_loss + cfg.vf_coef * value_loss
    with torch.no_grad():
        log_ratio = log_prob - old_logp
        approx_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)
        clip_frac = torch.mean((torch.abs(ratio - 1) > cfg.clip_range).float())
    return {"loss": loss, "policy_loss": policy_loss, "value_loss": value_loss, "entropy_loss": entropy_loss,
            "approx_kl": approx_kl, "clip_fraction": clip_frac}


def ppo_update(model: ActorCritic, opt: torch.optim.Optimizer, buf: RolloutBuffer, cfg: PPOConfig,
               gen: torch.Generator) -> Dict[str, float]:
    """n_epochs passes over the kept samples in random minibatches of batch_size (the last one smaller), the SB3
    loop.  Returns the SB3 log quantities: means over all minibatches of every epoch for the losses and the
    clip fraction, mean over the LAST epoch for approx_kl (SB3 resets approx_kl_divs every epoch), explained
    variance over the kept buffer, plus the mean entropy (= -entropy_loss)."""
    dev = buf.obs.device
    keep = buf.keep.reshape(-1)
    n_all = keep.numel()
    obs = buf.obs.reshape(n_all, -1)
    act = buf.actions.reshape(n_all, -1)
    logp, adv, ret, val = (x.reshape(-1) for x in (buf.logp, buf.adv, buf.returns, buf.values))
    if bool(keep.all()):
        idx_keep = None
        n = n_all
    else:
        idx_keep = torch.nonzero(keep).squeeze(1)
        n = int(idx_keep.numel())
    sums = {k: torch.zeros((), dtype=torch.float64, device=dev) for k in
            ("policy_loss", "value_loss", "entropy_loss", "clip_fraction", "loss_last")}
    kl_last = torch.zeros((), dtype=torch.float64, device=dev)
    n_mb = 0
    n_mb_last = 0
    model.train()
    for epoch in range(cfg.n_epochs):
        perm = torch.randperm(n, generator=gen, device=dev)
        if idx_keep is not None:
            perm = idx_keep.index_select(0, perm)
        kl_last.zero_()
        n_mb_last = 0
        for s in range(0, n, cfg.batch_size):
            ib = perm[s:s + cfg.batch_size]
            out = ppo_loss(model, obs.index_select(0, ib), act.index_select(0, ib), logp.index_select(0, ib),
                           adv.index_select(0, ib), ret.index_select(0, ib), cfg)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            for k in ("policy_loss", "value_loss", "entropy_loss", "clip_fraction"):
                sums[k] += out[k].detach().double()
            sums["loss_last"] = out["loss"].detach().double()
            kl_last += out["approx_kl"].double()
            n_mb += 1
            n_mb_last += 1
    model.eval()
    with torch.no_grad():
        if idx_keep is None:
            v, r = val, ret
        else:
            v, r = val.index_select(0, idx_keep), ret.index_select(0, idx_keep)
        var_y = torch.var(r.double(), unbiased=False)
        ev = 1.0 - torch.var((r - v).double(), unbiased=False) / var_y
        ev = torch.where(var_y == 0, torch.full_like(ev, float("nan")), ev)
    vals = torch.stack([sums["policy_loss"] / n_mb, sums["value_loss"] / n_mb, sums["entropy_loss"] / n_mb,
                        sums["clip_fraction"] / n_mb, kl_last / max(n_mb_last, 1), sums["loss_last"], ev]).tolist()
    keys = ("policy_loss", "value_loss", "entropy_loss", "clip_fraction", "approx_kl", "loss", "explained_variance")
    d = dict(zip(keys, vals))
    d["entropy"] = -d["entropy_loss"]
    d["n_minibatches"] = n_mb
    d["n_samples_used"] = n
    return d


def explained_variance_np(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """SB3 common.utils.explained_variance."""
    var_y = np.var(y_true)
    return float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)
