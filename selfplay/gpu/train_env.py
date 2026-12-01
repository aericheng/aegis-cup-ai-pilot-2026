"""6c-3: the batched training environment -- ``selfplay.env.SelfPlayEnv`` for G games at once.

    env_cfg = env_config_from_dict(json.load(open(".../armN_s0/config.json"))["env"])
    pool = OpeningPool.load("selfplay/out/gpu/duel/pool_train_32768.npz")
    env = TrainEnv(G, env_cfg, pool, device="cuda", mode="fast", seed=0)
    env.add_snapshot("selfplay/out/.../pool/snap_000000000000.npz")      # the self-play pool (fixed capacity)
    obs = env.reset()                                                    # (G, 44) float32, the learner's obs
    env.step(bins); env.capture()                                        # one eager step, then the CUDA graph
    for t in range(T):
        env.set_progress(global_steps)                                   # pursuit anneal (train.py:164-166)
        obs, reward, done, info = env.step(bins)                         # bins (G, 4) long, the learner's action

One decision step (``_body``; eager and graph run the same code):
  1. the snapshot opponents' bins: per-game snapshot from a fixed-capacity pool (``SnapshotPool``; weights
     stacked [K, ...], batched by a sort into fixed-size tiles so every game uses its own snapshot), argmax or
     sampled from the logits with the uniforms of the step's random buffer (inverse CDF = numpy
     ``Generator.choice``);
  2. ``DuelBatch.step``: decoding (learner: the env's throttle table; opponent: its own snapshot's), 6 x
     {scripted opponent (60 Hz, ``ScriptedBatch``, own guards), ground guard on the learner and the snapshot
     opponents only (per-row mask), physics, referee, the env's threat proxy (referee frame)};
  3. reward (``RewardBatch``, the nine parts) on the step's last tick -- before any reset, so a finished
     round's terminal reward reads its own end state; invalid rounds get 0;
  4. outcome of the rounds that ended (``info["out"]``), PFSP win counts per snapshot;
  5. masked reset of those rounds: new opponent (kind by ``OpponentMix``, snapshot by ``latest_frac`` / PFSP),
     new opening (seed index and learner seat drawn uniformly from the pool), all drawn on the device from
     the step's random buffer; physics state from the pool, duel layers, scripted opponent state, the env's
     threat proxy, ``min_alt`` (= opening altitude, env.py:219), reward state (Phi of the new opening);
  6. observations of both sides, "env" definition (SelfPlayEnv._obs: referee cone time, the env's threat
     proxy, referee time; env.py:234-236, 360-366) or "deploy" (IcdTracker, DuelBatch.features).

6e-1 population (``population=[...]``, ``population_weight > 0``; off by default, and off = the 6d env bit for bit:
no extra buffer, kind row, snapshot slot or random number): fixed external snapshots in ``n_pop`` extra slots of
the same SnapshotPool (slots ``n_main .. n_main + n_pop - 1``, after the ``snapshot_capacity`` self-play slots; one
batched forward for both), opponent kind ``KIND_POP`` (weight normalised together with the mix's raw weights), the
member picked by the PFSP formula on the population's own counts ``pop_w`` / ``pop_n`` with the R_PICK uniform (a
round is either self-play or population, so no new random column), ``snap`` = its slot.  Played exactly like a
snapshot opponent (sampling, decoding, the env's guard); its rounds never enter the snapshot pool's PFSP counts.

Random numbers: ``rand`` (G, NR) float64 uniforms in [0, 1), refilled outside the graph before every step
from the env's own torch.Generator (or written by the caller: ``auto_rand=False``); column layout ``R_*``.
Returned tensors are static buffers (valid until the next step).  ``mode="exact"`` (CPU float64) reproduces
the CPU env bit for bit (see train_env.md); ``mode="fast"`` is torch only (CUDA graph).
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from selfplay.actions import throttle_table
from selfplay.config import N_BINS, REWARD_PART_NAMES, EnvConfig
from selfplay.features import GUN_MAX_M, GUN_MIN_M
from selfplay.guard import GuardConfig
from selfplay.policy import NumpyPolicy
from selfplay.gpu.duel_batch import (R_CRASH, R_INVALID, ActionDecoder, DuelBatch, SideSpec,
                                     aircraft_states, features)
from selfplay.gpu.duel_env import DuelEnv, OpeningPool, _select, tree_copy_, tree_map, tree_paths, tree_select
from selfplay.gpu.opponents_batch import KIND_A150, KIND_DIVE, KIND_NONE, KIND_STRAIGHT, ScriptedBatch
from selfplay.gpu.reward_batch import RewardBatch, RewardState, cone_geometry, states_from_duel

Tensor = torch.Tensor

# opponent kinds of TrainEnv (scripted codes = opponents_batch codes)
KIND_SNAP = 3
KIND_POP = 4      # 6e-1: a fixed external snapshot of the population (only exists when the population is on)
KIND_NAMES = {KIND_STRAIGHT: "straight", KIND_A150: "a150", KIND_DIVE: "dive_low", KIND_SNAP: "selfplay",
              KIND_POP: "population"}
MIX_CODE = {"selfplay": KIND_SNAP, "straight": KIND_STRAIGHT, "a150": KIND_A150, "dive_low": KIND_DIVE,
            "population": KIND_POP}
UNSUPPORTED = ("korea", "ace", "frozen")

# random buffer columns
R_U0 = 0          # 4 columns: the snapshot opponent's sampling uniforms (one per action axis)
R_KIND = 4        # opponent kind (inverse CDF over OpponentMix.weights())
R_LATEST = 5      # latest_frac test
R_PICK = 6        # PFSP / uniform pick among the pool's snapshots; 6e-1: also the population member pick (a round
                  # is either self-play or population, so the column is never needed twice; no new column)
R_SEED = 7        # opening: seed index of the pool
R_SEAT = 8        # learner seat
R_DIVE = 9        # dive_low target altitude
NR = 10

OUT_KEYS = ("result", "reason", "learner_crashed", "enemy_crashed", "t_att_learner", "t_att_enemy", "s_learner",
            "s_enemy", "min_alt_learner_m", "min_alt_enemy_m", "guard_s_learner", "guard_s_enemy", "length_s",
            "init_dist_m", "terminal_reward", "return", "steps", "rp", "opp_kind", "snap", "seat_L", "seed_i",
            "ep_id", "invalid")


# ------------------------------------------------------------------ snapshot pool
def policy_from_state_dict(sd: dict, nvec: Optional[Sequence[int]] = None) -> NumpyPolicy:
    """An SB3 MlpPolicy state_dict (``mlp_extractor.policy_net.{i}.weight/bias``, ``action_net.*``) or a
    NumpyPolicy-npz-like dict (``w0, b0, ..., act_w, act_b, nvec[, throttle_levels, activation]``) ->
    NumpyPolicy.  The throttle decoding follows NumpyPolicy.from_sb3: 21 throttle bins = classic, else
    actions.throttle_table(n)."""
    a = lambda x: x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x)
    if "act_w" in sd:
        n = int(a(sd["n_layers"])) if "n_layers" in sd else sum(1 for k in sd if k.startswith("w"))
        nv = [int(x) for x in a(sd["nvec"])]
        lv = a(sd["throttle_levels"]).tolist() if "throttle_levels" in sd else None
        act = str(a(sd["activation"])) if "activation" in sd else "tanh"
        return NumpyPolicy([a(sd[f"w{i}"]) for i in range(n)], [a(sd[f"b{i}"]) for i in range(n)], a(sd["act_w"]),
                           a(sd["act_b"]), nv, act, throttle_levels=lv)
    idx = sorted({int(k.split(".")[2]) for k in sd if k.startswith("mlp_extractor.policy_net.")
                  and k.endswith(".weight")})
    ws = [a(sd[f"mlp_extractor.policy_net.{i}.weight"]) for i in idx]
    bs = [a(sd[f"mlp_extractor.policy_net.{i}.bias"]) for i in idx]
    aw, ab = a(sd["action_net.weight"]), a(sd["action_net.bias"])
    if nvec is None:
        n_out = aw.shape[0]
        nvec = [N_BINS] * 3 + [n_out - 3 * N_BINS]
    nvec = [int(x) for x in nvec]
    lv = None if nvec[3] == N_BINS else throttle_table(nvec[3])
    return NumpyPolicy(ws, bs, aw, ab, nvec, "tanh", throttle_levels=lv)


class SnapshotPool:
    """Fixed-capacity pool of NumpyPolicy snapshots on the device.  Logits are kept in a canonical layout of
    4 axes x 21 slots (axis a, bin b -> column 21 a + b; slots beyond a snapshot's nvec are invalid, -inf), so
    snapshots with different throttle axes (21 bins / 3 levels) share one pool.  Hidden layers must have the
    same shapes and activation in all snapshots."""

    NB = N_BINS

    def __init__(self, capacity: int, device, dtype, mode: str, action_curve: float, tile: int = 128,
                 extra: int = 0):
        # 6e-1: ``extra`` fixed slots after the ``capacity`` self-play slots, for the population members
        # (add_fixed); they share every buffer and the one batched forward (logits_fast) with the self-play
        # snapshots but are never written by add().  extra = 0: the pool is exactly the 6d one.
        self.n_main = int(capacity)
        self.n_extra = int(extra)
        self.cap, self.device, self.dtype, self.mode = self.n_main + self.n_extra, torch.device(device), dtype, mode
        self.curve = float(action_curve)
        self.tile = int(tile)
        self.names: List[str] = []
        self.policies: List[NumpyPolicy] = []
        self.fixed_names: List[str] = []
        self.fixed_policies: List[NumpyPolicy] = []
        self.count = torch.zeros((), dtype=torch.long, device=self.device)   # device mirror of len(names)
        self.shapes = None
        self.W: List[Tensor] = []
        self.b: List[Tensor] = []
        K, NB = self.cap, self.NB
        self.Wa = self.ba = None
        self.valid = torch.zeros((K, 4, NB), dtype=torch.bool, device=self.device)
        self.nax = torch.ones((K, 4), dtype=torch.long, device=self.device)
        # decode tables (semantic, surface) per snapshot, row K = a neutral table for non-snapshot games
        neutral = ActionDecoder([NB] * 4, None, self.curve, "cpu", torch.float64)
        self.sem = neutral.sem[None].repeat(K + 1, 1, 1).to(self.device, dtype)
        self.srf = neutral.srf[None].repeat(K + 1, 1, 1).to(self.device, dtype)
        self._ax = torch.arange(4, device=self.device)

    def __len__(self):
        return len(self.names)

    def _alloc(self, p: NumpyPolicy):
        K = self.cap
        self.shapes = ([w.shape for w in p.weights], p.activation)
        self.W = [torch.zeros((K,) + w.shape, dtype=self.dtype, device=self.device) for w in p.weights]
        self.b = [torch.zeros((K,) + b.shape, dtype=self.dtype, device=self.device) for b in p.biases]
        H = p.act_w.shape[1]
        self.Wa = torch.zeros((K, 4 * self.NB, H), dtype=self.dtype, device=self.device)
        self.ba = torch.zeros((K, 4 * self.NB), dtype=self.dtype, device=self.device)
        self._act = torch.tanh if p.activation == "tanh" else torch.relu

    @staticmethod
    def _policy(src) -> Tuple[NumpyPolicy, Optional[str]]:
        if isinstance(src, NumpyPolicy):
            return src, None
        if isinstance(src, dict):
            return policy_from_state_dict(src), None
        return NumpyPolicy.load(src), Path(src).stem

    def add(self, src: Union[str, Path, NumpyPolicy, dict], name: Optional[str] = None) -> int:
        """Write a snapshot into the next slot (in place; a captured graph keeps reading the same buffers)."""
        p, stem = self._policy(src)
        name = name or stem
        name = name or f"snap{len(self.names)}"
        if len(self.names) >= self.n_main:
            raise RuntimeError(f"snapshot pool full (capacity {self.n_main}); build TrainEnv with a larger "
                               "snapshot_capacity")
        k = len(self.names)
        self._write(k, p, name)
        self.names.append(name)
        self.policies.append(p)
        self.count.fill_(len(self.names))
        return k

    def add_fixed(self, src: Union[str, Path, NumpyPolicy, dict], name: Optional[str] = None) -> int:
        """6e-1: write a fixed (population) member into the next extra slot, n_main + j.  Never evicted or
        overwritten by add(); not counted in ``count`` / ``len``.  Returns its slot."""
        p, stem = self._policy(src)
        j = len(self.fixed_names)
        name = name or stem or f"fixed{j}"
        if j >= self.n_extra:
            raise RuntimeError(f"no free fixed slot (extra {self.n_extra})")
        k = self.n_main + j
        self._write(k, p, name)
        self.fixed_names.append(name)
        self.fixed_policies.append(p)
        return k

    def policy_at(self, k: int) -> NumpyPolicy:
        return self.policies[k] if k < self.n_main else self.fixed_policies[k - self.n_main]

    def _write(self, k: int, p: NumpyPolicy, name: str) -> None:
        if any(n > self.NB for n in p.nvec) or len(p.nvec) != 4:
            raise ValueError(f"unsupported nvec {p.nvec}")
        if self.shapes is None:
            self._alloc(p)
        elif ([w.shape for w in p.weights], p.activation) != self.shapes:
            raise ValueError(f"snapshot {name}: hidden layers {[w.shape for w in p.weights]} / {p.activation} != "
                             f"pool's {self.shapes}")
        f = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64)).to(self.device, self.dtype)
        for i, (w, b) in enumerate(zip(p.weights, p.biases)):
            self.W[i][k].copy_(f(w))
            self.b[i][k].copy_(f(b))
        off = np.concatenate([[0], np.cumsum(p.nvec)])
        Wa = np.zeros((4 * self.NB, p.act_w.shape[1]))
        ba = np.zeros(4 * self.NB)
        valid = np.zeros((4, self.NB), dtype=bool)
        for ax in range(4):
            n = p.nvec[ax]
            Wa[self.NB * ax:self.NB * ax + n] = p.act_w[off[ax]:off[ax] + n]
            ba[self.NB * ax:self.NB * ax + n] = p.act_b[off[ax]:off[ax] + n]
            valid[ax, :n] = True
        self.Wa[k].copy_(f(Wa))
        self.ba[k].copy_(f(ba))
        self.valid[k].copy_(torch.as_tensor(valid))
        self.nax[k].copy_(torch.as_tensor(np.asarray(p.nvec, dtype=np.int64)))
        dec = ActionDecoder(p.nvec, p.throttle_levels, self.curve, "cpu", torch.float64)
        sem = torch.nan_to_num(dec.sem, nan=0.0)
        srf = torch.nan_to_num(dec.srf, nan=0.0)
        self.sem[k].copy_(sem.to(self.device, self.dtype))
        self.srf[k].copy_(srf.to(self.device, self.dtype))

    # ---------------------------------------------------------- decoding (per game)
    def decode(self, sel: Tensor, bins: Tensor) -> Tuple[Tensor, Tensor]:
        """sel (G,) snapshot index (cap = neutral), bins (G, 4) -> (semantic, surface) (G, 4)."""
        b = bins.long().clamp(0, self.NB - 1)
        s = sel[:, None]
        return self.sem[s, self._ax, b], self.srf[s, self._ax, b]

    # ---------------------------------------------------------- logits (fast mode, every game its own snapshot)
    def logits_fast(self, x: Tensor, snap: Tensor, use: Tensor) -> Tensor:
        """x (G, 44) float, snap (G,) in [0, cap), use (G,) bool -> (G, 4, 21) logits (-inf outside nvec;
        rows with use False are undefined).  Games are sorted by snapshot and packed into fixed-size tiles of
        ``tile`` rows (one snapshot per tile, at most ceil(G / tile) + cap tiles), then one batched matmul
        per layer with each tile's own weights; no host synchronisation, fixed shapes (CUDA-graph safe)."""
        G, T, K, dev = x.shape[0], self.tile, self.cap, x.device
        NT = -(-G // T) + K
        x = x.to(self.dtype)
        key = torch.where(use, snap, torch.full_like(snap, K))
        skey, order = torch.sort(key, stable=True)
        counts = torch.zeros(K + 1, dtype=torch.long, device=dev).index_add_(0, key, torch.ones_like(key))
        gstart = torch.cumsum(counts, 0) - counts
        ar = torch.arange(G, device=dev)
        rank = ar - gstart[skey]
        ntile = (counts[:K] + (T - 1)) // T
        tend = torch.cumsum(ntile, 0)
        tstart = tend - ntile
        tile = tstart[skey.clamp(max=K - 1)] + rank // T
        dest = torch.where(skey < K, tile * T + rank % T, NT * T + ar)      # trash rows: unique, never read
        X = torch.zeros((NT * T + G, x.shape[1]), dtype=self.dtype, device=dev)
        X.index_copy_(0, dest, x.index_select(0, order))
        tg = torch.searchsorted(tend, torch.arange(NT, device=dev), right=True).clamp(max=K - 1)
        h = X[:NT * T].view(NT, T, -1)
        for W, b in zip(self.W, self.b):
            h = self._act(torch.bmm(h, W.index_select(0, tg).transpose(1, 2)) + b.index_select(0, tg)[:, None, :])
        lg = torch.bmm(h, self.Wa.index_select(0, tg).transpose(1, 2)) + self.ba.index_select(0, tg)[:, None, :]
        lg = lg.reshape(NT * T, -1)
        lg_sorted = lg.index_select(0, dest.clamp(max=NT * T - 1))
        out = torch.empty_like(lg_sorted).index_copy_(0, order, lg_sorted).view(G, 4, self.NB)
        valid = self.valid.index_select(0, snap.clamp(0, K - 1))
        return torch.where(valid, out, torch.full_like(out, float("-inf")))

    def logits_dense(self, x: Tensor, k: int) -> Tensor:
        """All games through snapshot k (reference for tests): (G, 4, 21)."""
        h = x.to(self.dtype)
        for W, b in zip(self.W, self.b):
            h = self._act(h @ W[k].T + b[k])
        lg = (h @ self.Wa[k].T + self.ba[k]).view(-1, 4, self.NB)
        return torch.where(self.valid[k], lg, torch.full_like(lg, float("-inf")))


def sample_fast(lg: Tensor, u: Tensor, nax: Tensor) -> Tensor:
    """numpy Generator.choice(n, p=softmax(lg)) with the uniform u, per axis: (G, 4, 21) logits (-inf =
    invalid), u (G, 4), nax (G, 4) valid bins -> (G, 4) long.  p = exp(lg - max); p /= sum; cdf = cumsum(p);
    cdf /= cdf[-1]; index = #(cdf <= u) (searchsorted 'right'), as env.py:329 -> policy.py:143-146."""
    m = lg.max(-1, keepdim=True).values
    p = torch.exp(lg - m)
    p = p / p.sum(-1, keepdim=True)
    cdf = torch.cumsum(p, -1)
    cdf = cdf / cdf[..., -1:]
    idx = (cdf <= u[..., None]).sum(-1)
    return torch.minimum(idx, nax - 1)


def sample_exact(lg: np.ndarray, u: float) -> int:
    """The same on one axis with numpy (bit-identical to Generator.choice given the uniform it draws)."""
    p = np.exp(lg - lg.max())
    p /= p.sum()
    cdf = p.cumsum()
    cdf /= cdf[-1]
    return int(cdf.searchsorted(u, side="right"))


# ------------------------------------------------------------------ the environment
class TrainEnv(DuelEnv):
    ENV_FIELDS = ("seat_L", "L_rows", "E_rows", "prev_u", "cmd_pol", "trk_t", "trk_att", "trk_thr", "guard_ticks",
                  "min_alt", "ticks", "slot", "feat_L", "feat_E", "step_done", "n_finished", "n_invalid_total",
                  # 6c-3
                  "opp_kind", "snap", "snap_argmax", "seed_i", "ep_id", "ep_counter", "env_thr",
                  "rew_phi", "rew_t_att0", "rew_t_g0", "rew_p0", "ep_ret", "ep_rp", "ep_steps", "init_dist",
                  "reward", "parts", "step_invalid", "snap_bins", "out", "pfsp_w", "pfsp_n",
                  "force_on", "force_kind", "force_snap", "force_seed_i", "force_seat", "force_dive", "force_argmax",
                  "n_reset_kind",
                  # 6e-1 (None while the population is off: then left out of buffers() / checkpoints)
                  "pop_w", "pop_n")

    def __init__(self, n_games: int, env_cfg: EnvConfig, pool: OpeningPool, device="cpu", dtype=torch.float64,
                 mode: str = "exact", seed: int = 0, snapshot_capacity: int = 64, obs_source: str = "env",
                 tile: int = 128, auto_rand: bool = True, population: Optional[Sequence] = None,
                 population_weight: float = 0.0):
        """6e-1 ``population``: fixed external snapshots, each a path / NumpyPolicy / state_dict or a (name, src)
        pair, played with weight ``population_weight`` (normalised together with the opponents mix weights).
        population_weight 0 (default): the list is ignored and the env is exactly the 6d one."""
        cfg = env_cfg
        if cfg.opening_preset != "host_1008" or cfg.opening_mix:
            raise NotImplementedError("TrainEnv: host_1008 openings only (no opening_mix)")
        mix = cfg.opponents
        w_all = dataclass_weights(mix)
        for k in UNSUPPORTED:
            if w_all.get(k, 0.0) > 0:
                raise NotImplementedError(f"TrainEnv: opponent kind {k!r} (weight {w_all[k]}) is not supported")
        if obs_source not in ("env", "deploy"):
            raise ValueError(obs_source)
        self.env_cfg = cfg
        self.obs_source = obs_source
        thr = throttle_table(cfg.throttle_levels)
        gcfg = GuardConfig(floor_m=cfg.guard_floor_m, look_ahead_s=cfg.guard_look_ahead_s) if cfg.guard else None
        side_L = SideSpec(nvec=(N_BINS,) * 3 + ((N_BINS,) if thr is None else (len(thr),)), throttle_levels=thr,
                          guard=gcfg)
        side_E = SideSpec(nvec=(N_BINS,) * 4, throttle_levels=None, guard=gcfg)
        super().__init__(n_games, pool, device=device, dtype=dtype, mode=mode, side_L=side_L, side_E=side_E,
                         auto_reset=True, round_seconds=cfg.round_seconds, action_curve=cfg.action_curve,
                         proxy_cone_deg=cfg.proxy_cone_deg)
        G, dev = self.G, self.device
        self.pop_weight = float(population_weight or 0.0)
        if not np.isfinite(self.pop_weight) or self.pop_weight < 0:
            raise ValueError(f"population weight {population_weight!r}")
        pop = list(population or []) if self.pop_weight > 0 else []
        if self.pop_weight > 0 and not pop:
            raise ValueError("opponents.population > 0 but the population list is empty")
        self.n_pop = len(pop)
        self.n_kinds = 5 if self.n_pop else 4
        self.snaps = SnapshotPool(snapshot_capacity, dev, dtype, mode, cfg.action_curve, tile=tile,
                                  extra=self.n_pop)
        for item in pop:
            nm, src = item if isinstance(item, tuple) else (None, item)
            self.snaps.add_fixed(src, nm)
        self.pop_names = list(self.snaps.fixed_names)
        if len(set(self.pop_names)) != len(self.pop_names):
            raise ValueError(f"population member names not unique: {self.pop_names}")
        self.dec["E"] = lambda bins: self.snaps.decode(self._dec_sel, bins)
        self.opp = ScriptedBatch(G, dev, dtype, mode)
        self.rwd = RewardBatch(cfg.reward, mode=mode)
        self.num = self.rwd.num
        # opponent-kind draw: numpy Generator.choice's CDF over OpponentMix.weights() (CPU order)
        w = mix.weights()
        names = list(w)
        p = np.asarray([w[n] for n in names], dtype=np.float64)
        if self.n_pop:      # 6e-1: the mix's raw weights + population, normalised together
            names = names + ["population"]
            p = np.asarray([max(float(getattr(mix, n)), 0.0) for n in names[:-1]] + [self.pop_weight],
                           dtype=np.float64)
            p = p / p.sum()
        cdf = p.cumsum()
        cdf /= cdf[-1]
        self.kind_names, self.kind_p = names, p
        self._kind_cdf_np = cdf
        self._kind_codes_np = np.asarray([MIX_CODE.get(n, KIND_A150) for n in names], dtype=np.int64)
        self._kind_cdf = torch.as_tensor(cdf, dtype=torch.float64, device=dev)
        self._kind_codes = torch.as_tensor(self._kind_codes_np, device=dev)
        self.latest_frac = float(mix.latest_frac)
        self.pfsp_power = float(mix.pfsp_power)
        self.stochastic = bool(mix.snapshot_stochastic)
        self.fixed_seat = None if cfg.learner_side is None else {"a": 0, "b": 1}[cfg.learner_side]
        # static inputs (written outside the graph)
        self.in_bins_L = torch.zeros((G, 4), dtype=torch.long, device=dev)
        self.rand = torch.zeros((G, NR), dtype=torch.float64, device=dev)
        self.progress = torch.zeros(G, dtype=torch.float64, device=dev)
        self.auto_rand = bool(auto_rand)
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed))
        self._pool_alt_m = torch.as_tensor(np.asarray(pool.init["ic/alt_ft"], dtype=np.float64) * 0.3048,
                                           dtype=dtype, device=dev)
        self._seeds_t = torch.as_tensor(pool.seeds, device=dev)
        # forced next reset per game (tests / evaluation); consumed by the reset
        self.force_on = torch.zeros(G, dtype=torch.bool, device=dev)
        self.force_kind = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.force_snap = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.force_seed_i = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.force_seat = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.force_dive = torch.full((G,), float("nan"), dtype=dtype, device=dev)
        self.force_argmax = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.pfsp_w = torch.zeros(self.snaps.n_main, dtype=torch.float64, device=dev)
        self.pfsp_n = torch.zeros(self.snaps.n_main, dtype=torch.float64, device=dev)
        # 6e-1: the population's own PFSP counts (learner wins / games per member; valid finished rounds)
        self.pop_w = torch.zeros(self.n_pop, dtype=torch.float64, device=dev) if self.n_pop else None
        self.pop_n = torch.zeros(self.n_pop, dtype=torch.float64, device=dev) if self.n_pop else None
        self._dec_sel = torch.full((G,), self.snaps.cap, dtype=torch.long, device=dev)

    # ---------------------------------------------------------- snapshots / PFSP
    def add_snapshot(self, src, name: Optional[str] = None) -> int:
        """Add a snapshot (npz path, NumpyPolicy, or state_dict) to the opponent pool; it becomes the newest
        ('latest') one.  In place: no graph re-capture needed.  Returns its index."""
        return self.snaps.add(src, name)

    def pfsp_stats(self) -> Dict[str, Tuple[float, float]]:
        """{snapshot name: (learner wins, games)} accumulated by this env (finished, valid rounds)."""
        w, n = self.pfsp_w.cpu().tolist(), self.pfsp_n.cpu().tolist()
        return {nm: (w[i], n[i]) for i, nm in enumerate(self.snaps.names)}

    def set_pfsp_stats(self, stats: Dict[str, Tuple[float, float]]) -> None:
        """Replace the counts (e.g. on resume); names not in the pool are ignored."""
        w = torch.zeros_like(self.pfsp_w)
        n = torch.zeros_like(self.pfsp_n)
        for i, nm in enumerate(self.snaps.names):
            if nm in stats:
                w[i], n[i] = float(stats[nm][0]), float(stats[nm][1])
        self.pfsp_w.copy_(w)
        self.pfsp_n.copy_(n)

    def reset_pfsp_stats(self) -> None:
        self.pfsp_w.zero_()
        self.pfsp_n.zero_()

    # ---------------------------------------------------------- 6e-1 population
    def _snap_like(self, kind: Tensor) -> Tensor:
        """Rounds whose opponent is a network from the snapshot pool (self-play or population)."""
        if not self.n_pop:
            return kind == KIND_SNAP
        return (kind == KIND_SNAP) | (kind == KIND_POP)

    def population_stats(self) -> Dict[str, Tuple[float, float]]:
        """{member name: (learner wins, games)}, the population's own PFSP counts."""
        if not self.n_pop:
            return {}
        w, n = self.pop_w.cpu().tolist(), self.pop_n.cpu().tolist()
        return {nm: (w[i], n[i]) for i, nm in enumerate(self.pop_names)}

    def set_population_stats(self, stats: Dict[str, Tuple[float, float]]) -> None:
        if not self.n_pop:
            return
        w = torch.zeros_like(self.pop_w)
        n = torch.zeros_like(self.pop_n)
        for i, nm in enumerate(self.pop_names):
            if nm in stats:
                w[i], n[i] = float(stats[nm][0]), float(stats[nm][1])
        self.pop_w.copy_(w)
        self.pop_n.copy_(n)

    def population_probs(self) -> Tensor:
        """The population member pick: the snapshot pool's PFSP formula on the population's own counts,
        (1 - p)^pfsp_power + 1e-3 normalised, p = (wins + 1) / (games + 2); no latest_frac.  (n_pop,)"""
        if self.mode == "exact":
            wl, nl = self.pop_w.tolist(), self.pop_n.tolist()
            w = np.empty(self.n_pop)
            for i in range(self.n_pop):
                p = (wl[i] + 1.0) / (nl[i] + 2.0)
                w[i] = (1.0 - p) ** self.pfsp_power + 1e-3
            return torch.as_tensor(w / w.sum(), dtype=torch.float64)
        p = (self.pop_w + 1.0) / (self.pop_n + 2.0)
        w = torch.pow(1.0 - p, self.pfsp_power) + 1e-3
        return w / w.sum()

    def pfsp_probs(self) -> Tensor:
        """SelfPlayEnv._pfsp_probs over the current pool: (1 - p)^pfsp_power + 1e-3 normalised,
        p = (wins + 1) / (games + 2); (n_main,) with zeros beyond the pool (6e-1: n_main = cap when the
        population is off)."""
        K = self.snaps.n_main
        if self.mode == "exact":
            n = len(self.snaps)
            out = np.zeros(K)
            if n:
                wl, nl = self.pfsp_w.tolist(), self.pfsp_n.tolist()
                w = np.empty(n)
                for i in range(n):        # env.py:163-168 literally (Python floats)
                    p = (wl[i] + 1.0) / (nl[i] + 2.0)
                    w[i] = (1.0 - p) ** self.pfsp_power + 1e-3
                out[:n] = w / w.sum()
            return torch.as_tensor(out, dtype=torch.float64)
        p = (self.pfsp_w + 1.0) / (self.pfsp_n + 2.0)
        w = torch.pow(1.0 - p, self.pfsp_power) + 1e-3
        w = torch.where(torch.arange(K, device=self.device) < self.snaps.count, w, torch.zeros_like(w))
        return w / w.sum().clamp(min=1e-300)

    def snapshot_probs(self) -> Tensor:
        """Probability of each snapshot given that the opponent is 'selfplay': latest_frac on the newest,
        the rest by PFSP (or uniform when pfsp_power = 0)."""
        K = self.snaps.n_main
        n = len(self.snaps)
        q = torch.zeros(K, dtype=torch.float64, device=self.pfsp_w.device)
        if n == 0:
            return q
        base = self.pfsp_probs().to(q.device) if self.pfsp_power > 0 else torch.cat(
            [torch.full((n,), 1.0 / n, dtype=torch.float64, device=q.device),
             torch.zeros(K - n, dtype=torch.float64, device=q.device)])
        q = (1.0 - self.latest_frac) * base
        q[n - 1] += self.latest_frac
        return q

    # ---------------------------------------------------------- inputs
    def set_progress(self, steps) -> None:
        """Global env-step count for the pursuit-scale anneal (SelfPlayEnv.set_progress): a number, or (G,)."""
        if isinstance(steps, Tensor):
            self.progress.copy_(steps.to(self.progress))
        else:
            self.progress.fill_(float(steps))

    def force_next(self, games, kind=None, snap=None, seed_i=None, seat=None, dive_alt_m=None, argmax=None):
        """Fix the next reset of ``games`` (consumed by that reset).  kind: KIND_* code; snap: pool index;
        seed_i: opening pool seed index; seat: 0 = a / 1 = b; dive_alt_m: dive_low target; argmax: bool."""
        gi = torch.as_tensor(np.asarray(games, dtype=np.int64).reshape(-1), device=self.device)

        def put(buf, v, fill):
            if v is None:
                v = fill
            buf[gi] = torch.as_tensor(np.broadcast_to(np.asarray(v), gi.shape).copy(), device=self.device,
                                      dtype=buf.dtype)
        put(self.force_kind, kind, -1)
        put(self.force_snap, snap, -1)
        put(self.force_seed_i, seed_i, -1)
        put(self.force_seat, seat, -1)
        put(self.force_dive, dive_alt_m, float("nan"))
        put(self.force_argmax, None if argmax is None else np.asarray(argmax).astype(np.int64), -1)
        self.force_on[gi] = True

    def _fill_rand(self):
        if self.auto_rand:
            torch.rand(self.rand.shape, generator=self.gen, dtype=torch.float64, device=self.device, out=self.rand)

    # ---------------------------------------------------------- state containers
    def _refs(self) -> dict:
        refs = super()._refs()
        refs["opp"] = {"kind": self.opp.kind, **self.opp.state}
        return tree_map(lambda t: t, refs)

    def _install(self, refs: dict):
        super()._install(refs)
        self.opp.kind = refs["opp"]["kind"]
        self.opp.state = {k: v for k, v in refs["opp"].items() if k != "kind"}

    # ---------------------------------------------------------- reset
    def reset(self) -> Tensor:
        """Full reset of all G games (host, once): every game draws its opponent and opening like a masked
        reset does (forced games use their ``force_next`` values).  Drops captured graphs."""
        G, dev, dt = self.G, self.device, self.dtype
        DuelEnv.reset(self, slots=np.arange(G) % self.pool.P)
        K = self.snaps.cap
        z = lambda *s, dtype=dt: torch.zeros(s, dtype=dtype, device=dev)
        self.opp_kind = torch.full((G,), KIND_A150, dtype=torch.long, device=dev)
        self.snap = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.snap_argmax = torch.zeros(G, dtype=torch.bool, device=dev)
        self.seed_i = torch.zeros(G, dtype=torch.long, device=dev)
        self.ep_id = torch.full((G,), -1, dtype=torch.long, device=dev)
        self.ep_counter = torch.zeros((), dtype=torch.long, device=dev)
        self.env_thr = z(2 * G)
        self.rew_phi, self.rew_t_att0, self.rew_t_g0, self.rew_p0 = z(G), z(G, 2), z(G, 2), z(G, 2)
        self.ep_ret, self.ep_rp, self.ep_steps, self.init_dist = z(G), z(G, len(REWARD_PART_NAMES)), \
            z(G, dtype=torch.long), z(G)
        self.reward, self.parts = z(G), z(G, len(REWARD_PART_NAMES))
        self.step_invalid = z(G, dtype=torch.bool)
        self.snap_bins = z(G, 4, dtype=torch.long)
        self.n_reset_kind = z(self.n_kinds, dtype=torch.long)
        self.out = {k: v for k, v in self._outcome_train().items()}
        self.out = tree_map(lambda t: torch.zeros_like(t), self.out)
        self._fill_rand()
        self._train_reset(torch.ones(G, dtype=torch.bool, device=dev))
        self.n_reset_kind.zero_()
        self.feat_L, self.feat_E = self._observe_train()
        self.feat_L, self.feat_E = self.feat_L.clone(), self.feat_E.clone()
        self.sim.state = tree_map(lambda t: t.clone(), self.sim.state)
        self.sim.obs = {k: v.clone() for k, v in self.sim.obs.items()}
        self._graphs = {}
        return self.feat_L

    def draw(self, fin: Tensor, r: Tensor) -> Dict[str, Tensor]:
        """The reset draws (no forcing) of every game from uniforms r (G, NR): kind, snap, seed_i, seat,
        dive target, argmax flag.  SelfPlayEnv.reset / _sample_opponent (env.py:136-159, 180, 209)."""
        G, dev, S = self.G, self.device, self.pool.S
        K = self.snaps.count
        exact = self.mode == "exact"
        # kind: numpy choice over OpponentMix.weights()
        if exact:
            ki = np.searchsorted(self._kind_cdf_np, r[:, R_KIND].numpy(), side="right")
            ki = np.minimum(ki, len(self._kind_cdf_np) - 1)
            kind = torch.as_tensor(self._kind_codes_np[ki])
        else:
            ki = (self._kind_cdf[None, :] <= r[:, R_KIND:R_KIND + 1]).sum(1).clamp(max=self._kind_cdf.shape[0] - 1)
            kind = self._kind_codes[ki]
        kind = torch.where((kind == KIND_SNAP) & (K == 0), torch.full_like(kind, KIND_A150), kind)
        # snapshot: newest with latest_frac, else PFSP / uniform over the pool
        Kc = K.clamp(min=1)
        if self.pfsp_power > 0:
            probs = self.pfsp_probs().to(dev)
            if exact:
                n = len(self.snaps)
                pk = probs.numpy()[:max(n, 1)]
                cdf = pk.cumsum()
                cdf /= cdf[-1] if cdf[-1] > 0 else 1.0
                pick = torch.as_tensor(np.minimum(np.searchsorted(cdf, r[:, R_PICK].numpy(), side="right"),
                                                  max(n, 1) - 1))
            else:
                cdf = torch.cumsum(probs, 0)
                cdf = cdf / cdf.index_select(0, (Kc - 1).view(1)).clamp(min=1e-300)
                cdf = torch.where(torch.arange(self.snaps.n_main, device=dev) < K, cdf, torch.full_like(cdf, 2.0))
                pick = (cdf[None, :] <= r[:, R_PICK:R_PICK + 1]).sum(1)
                pick = torch.minimum(pick, Kc - 1)
        else:
            pick = torch.minimum((r[:, R_PICK] * Kc.to(r.dtype)).long(), Kc - 1)
        snap = torch.where(r[:, R_LATEST] < self.latest_frac, Kc - 1, pick)
        snap = torch.where(kind == KIND_SNAP, snap, torch.full_like(snap, -1))
        pop_snap = None
        if self.n_pop:      # 6e-1: member by the population's PFSP, from the same R_PICK uniform (no new draw)
            pp = self.population_probs()
            if exact:
                cdf = pp.numpy().cumsum()
                cdf /= cdf[-1]
                ppick = torch.as_tensor(np.minimum(np.searchsorted(cdf, r[:, R_PICK].numpy(), side="right"),
                                                   self.n_pop - 1))
            else:
                cdf = torch.cumsum(pp.to(dev), 0)
                cdf = cdf / cdf[-1:]
                ppick = (cdf[None, :] <= r[:, R_PICK:R_PICK + 1]).sum(1)
                ppick = torch.clamp(ppick, max=self.n_pop - 1)
            pop_snap = self.snaps.n_main + ppick
            snap = torch.where(kind == KIND_POP, pop_snap, snap)
        seed_i = torch.minimum((r[:, R_SEED] * S).long(), torch.full_like(snap, S - 1))
        if self.fixed_seat is None:
            seat = (r[:, R_SEAT] >= 0.5).long()
        else:
            seat = torch.full_like(snap, self.fixed_seat)
        lo, hi = self.opp.dcfg.band_m
        dive = (lo + (hi - lo) * r[:, R_DIVE]).to(self.dtype)
        argmax = torch.full((G,), not self.stochastic, dtype=torch.bool, device=dev)
        d = {"kind": kind, "snap": snap, "seed_i": seed_i, "seat": seat, "dive": dive, "argmax": argmax}
        if pop_snap is not None:
            d["pop_snap"] = pop_snap
        return d

    def _train_reset(self, fin: Tensor):
        G, S, dev = self.G, self.pool.S, self.device
        d = self.draw(fin, self.rand)
        f = self.force_on & fin
        fv = lambda buf: f & (buf >= 0)
        kind = torch.where(fv(self.force_kind), self.force_kind, d["kind"])
        snap = torch.where(fv(self.force_snap), self.force_snap, d["snap"])
        if self.n_pop:
            # 6e-1: population rounds use slot n_main + member; force_snap of a population round = member index
            is_pop = kind == KIND_POP
            psnap = torch.where(fv(self.force_snap), self.force_snap + self.snaps.n_main, d["pop_snap"])
            snap = torch.where(is_pop, psnap, snap)
            snap = torch.where((kind == KIND_SNAP) | is_pop, snap, torch.full_like(snap, -1))
        else:
            snap = torch.where(kind == KIND_SNAP, snap, torch.full_like(snap, -1))
        seed_i = torch.where(fv(self.force_seed_i), self.force_seed_i, d["seed_i"])
        seat = torch.where(fv(self.force_seat), self.force_seat, d["seat"])
        dive = torch.where(f & ~torch.isnan(self.force_dive), self.force_dive, d["dive"])
        argmax = torch.where(fv(self.force_argmax), self.force_argmax == 1, d["argmax"])
        self.force_on = self.force_on & ~fin
        self.opp_kind = torch.where(fin, kind, self.opp_kind)
        self.snap = torch.where(fin, snap, self.snap)
        self.snap_argmax = torch.where(fin, argmax, self.snap_argmax)
        self.seed_i = torch.where(fin, seed_i, self.seed_i)
        self.n_reset_kind = self.n_reset_kind + torch.zeros(self.n_kinds, dtype=torch.long, device=dev).index_add_(
            0, kind.clamp(0, self.n_kinds - 1), fin.long())
        rank = torch.cumsum(fin.long(), 0) - 1
        self.ep_id = torch.where(fin, self.ep_counter + rank, self.ep_id)
        self.ep_counter = self.ep_counter + fin.long().sum()
        # physics state and duel layers (DuelEnv._masked_reset with the drawn seed index / seat)
        self.slot = torch.where(fin, seed_i + S * seat, self.slot)
        src = torch.cat([self.seed_i, self.seed_i + S])
        m_r = fin.repeat(2)
        self.sim.state = tree_select(m_r, self._pool_state, src, self.sim.state)
        self.sim.obs = {k: _select(m_r, self._pool_obs[k], src, v) if k in self._pool_obs else v
                        for k, v in self.sim.obs.items()}
        m2 = m_r[:, None]
        self.seat_L = torch.where(fin, seat, self.seat_L)
        self.L_rows = self._ar + G * self.seat_L
        self.E_rows = self._ar + G * (1 - self.seat_L)
        self.prev_u = torch.where(m2, self._u0, self.prev_u)
        self.cmd_pol = torch.where(m2, torch.zeros_like(self.cmd_pol), self.cmd_pol)
        zr = lambda t: torch.where(m_r, torch.zeros_like(t), t)
        self.trk_t, self.trk_att, self.trk_thr = zr(self.trk_t), zr(self.trk_att), zr(self.trk_thr)
        self.env_thr = zr(self.env_thr)
        self.guard_ticks = torch.where(m_r, torch.zeros_like(self.guard_ticks), self.guard_ticks)
        self.min_alt = torch.where(m_r, self._pool_alt_m.index_select(0, src), self.min_alt)   # env.py:219
        self.ticks = torch.where(fin, torch.zeros_like(self.ticks), self.ticks)
        self.rb.ref = {k: torch.where(fin.view((G,) + (1,) * (v.dim() - 1)), torch.zeros_like(v), v)
                       for k, v in self.rb.ref.items()}
        self.rb.done = self.rb.done & ~fin
        self.rb.reason = torch.where(fin, torch.zeros_like(self.rb.reason), self.rb.reason)
        self.rb.winner = torch.where(fin, torch.full_like(self.rb.winner, -1), self.rb.winner)
        # scripted opponent (Agent.reset with the opening's InitInfo; dive_low target)
        icd = self.icd()
        icdE = icd.index_select(0, self.E_rows)
        sk = torch.where(self._snap_like(kind), torch.full_like(kind, KIND_NONE), kind)
        self.opp.reset(sk, icdE, dive_target_alt_m=dive, mask=fin)
        # reward state: Phi of the opening, accumulators 0 (env.py:222-228)
        st0 = states_from_duel(aircraft_states(self.ops, self.sim.observe(), G), G)
        g0 = self.rwd.geometry(st0)
        phi0 = self.rwd.potential(st0, self.seat_L, g0)
        self.rew_phi = torch.where(fin, phi0, self.rew_phi)
        f2 = fin[:, None]
        self.rew_t_att0 = torch.where(f2, torch.zeros_like(self.rew_t_att0), self.rew_t_att0)
        self.rew_t_g0 = torch.where(f2, torch.zeros_like(self.rew_t_g0), self.rew_t_g0)
        self.rew_p0 = torch.where(f2, torch.zeros_like(self.rew_p0), self.rew_p0)
        self.init_dist = torch.where(fin, g0["d"], self.init_dist)
        self.ep_ret = torch.where(fin, torch.zeros_like(self.ep_ret), self.ep_ret)
        self.ep_rp = torch.where(f2, torch.zeros_like(self.ep_rp), self.ep_rp)
        self.ep_steps = torch.where(fin, torch.zeros_like(self.ep_steps), self.ep_steps)

    # ---------------------------------------------------------- observation
    def _observe_train(self, f32: bool = True) -> Tuple[Tensor, Tensor]:
        G = self.G
        icd = self.icd()
        if self.obs_source == "env":     # SelfPlayEnv._obs (env.py:234-236)
            t_att = torch.cat([self.ref["t_att"][:, 0], self.ref["t_att"][:, 1]])
            thr, t = self.env_thr, self.ref["t"].repeat(2)
        else:                            # deployed PolicyAgent (IcdTracker)
            t_att, thr, t = self.trk_att, self.trk_thr, self.trk_t
        f = features(self.ops, icd, t_att, thr, t, self.prev_u, self.round_seconds, f32=f32)
        return f.index_select(0, self.L_rows), f.index_select(0, self.E_rows)

    # ---------------------------------------------------------- per-step pieces
    def _snapshot_bins(self) -> Tensor:
        """Bins of the snapshot opponents (argmax or sampled; 0 for scripted games)."""
        use = self._snap_like(self.opp_kind)
        K = self.snaps.cap
        snap_c = self.snap.clamp(0, K - 1)
        if len(self.snaps) == 0 and not self.n_pop and self.mode == "exact":
            return torch.zeros((self.G, 4), dtype=torch.long)
        if self.mode == "exact":
            bins = np.zeros((self.G, 4), dtype=np.int64)
            f32 = self.feat_E.numpy()
            u = self.rand[:, R_U0:R_U0 + 4].numpy()
            am = self.snap_argmax.numpy()
            for g in np.nonzero(use.numpy())[0]:
                pol = self.snaps.policy_at(int(snap_c[g]))
                for ax, lg in enumerate(pol.logits(f32[g])):      # NumpyPolicy.act, row by row (gemv)
                    bins[g, ax] = int(np.argmax(lg)) if am[g] else sample_exact(lg, float(u[g, ax]))
            return torch.as_tensor(bins)
        if self.snaps.shapes is None:
            return torch.zeros((self.G, 4), dtype=torch.long, device=self.device)
        lg = self.snaps.logits_fast(self.feat_E, snap_c, use)
        nax = self.snaps.nax.index_select(0, snap_c)
        am = lg.argmax(-1)
        sm = sample_fast(lg, self.rand[:, R_U0:R_U0 + 4], nax)
        b = torch.where(self.snap_argmax[:, None], am, sm)
        return torch.where(use[:, None], b, torch.zeros_like(b))

    def _hook(self, duel, icd, j, live_r):
        """Scripted opponents (60 Hz, before the guard; env.py:347-348)."""
        G = self.G
        live_g = live_r[:G]
        cmdE = self.opp.act(icd.index_select(0, self.E_rows), live_g)
        sc = ~self._snap_like(self.opp_kind)
        mask = torch.cat([sc & (self.seat_L == 1), sc & (self.seat_L == 0)])
        return mask, torch.cat([cmdE, cmdE])

    def _guard_rows(self) -> Optional[Tensor]:
        """env.py:345: the learner and the snapshot opponents (scripted opponents keep their own guards)."""
        if not self.env_cfg.guard:
            return None
        snap_g = self._snap_like(self.opp_kind)
        a_is_L = self.seat_L == 0
        rows_a = a_is_L | snap_g
        rows_b = ~a_is_L | snap_g
        return torch.cat([rows_a, rows_b])

    def _tick_hook(self, duel, st, live_g, fin):
        """The env's threat proxy of both seats in the referee frame, every tick (env.py:360-366)."""
        G, num = self.G, self.num
        pa, pb, va, vb = st["pos"][:G], st["pos"][G:], st["vel"][:G], st["vel"][G:]
        d, _, thr_a = cone_geometry(num, pa, st["psi"][:G], st["theta"][:G], pb, vb)
        _, _, thr_b = cone_geometry(num, pb, st["psi"][G:], st["theta"][G:], pa, va)
        rng = (GUN_MIN_M <= d) & (d <= GUN_MAX_M)
        px = self.proxy
        ta, tb = self.env_thr[:G], self.env_thr[G:]
        ta = torch.where(live_g & (thr_a <= px) & rng, ta + self.dt, ta)
        tb = torch.where(live_g & (thr_b <= px) & rng, tb + self.dt, tb)
        self.env_thr = torch.cat([ta, tb])

    def _outcome_train(self, term: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """SelfPlayEnv._terminal_reward's outcome dict (env.py:294-315) + return / steps / rp_* of every game."""
        G = self.G
        idx = torch.arange(G, device=self.device)
        sL, sE = self.seat_L, 1 - self.seat_L
        sc = self.rb.scores()["s_total"]
        alt = self.sim.observe()["position/h-sl-meters"]
        aL, aE = alt.index_select(0, self.L_rows), alt.index_select(0, self.E_rows)
        res = torch.where(self.winner == sL, 1, torch.where(self.winner == sE, -1, 0))
        crash = self.reason == R_CRASH
        ca = self.cfg.crash_alt_m
        dt = self.dt
        return {
            "result": res, "reason": self.reason.clone(),
            "learner_crashed": crash & (aL < ca), "enemy_crashed": crash & (aE < ca),
            "t_att_learner": self.ref["t_att"][idx, sL], "t_att_enemy": self.ref["t_att"][idx, sE],
            "s_learner": sc[idx, sL], "s_enemy": sc[idx, sE],
            "min_alt_learner_m": self.min_alt.index_select(0, self.L_rows),
            "min_alt_enemy_m": self.min_alt.index_select(0, self.E_rows),
            "guard_s_learner": self.guard_ticks.index_select(0, self.L_rows).to(self.dtype) * dt,
            "guard_s_enemy": self.guard_ticks.index_select(0, self.E_rows).to(self.dtype) * dt,
            "length_s": self.ref["t"].clone(), "init_dist_m": self.init_dist,
            "terminal_reward": torch.zeros(G, dtype=self.dtype, device=self.device) if term is None else term,
            "return": self.ep_ret, "steps": self.ep_steps, "rp": self.ep_rp,
            "opp_kind": self.opp_kind, "snap": self.snap, "seat_L": self.seat_L, "seed_i": self.seed_i,
            "ep_id": self.ep_id, "invalid": self.reason == R_INVALID,
        }

    # ---------------------------------------------------------- one decision step
    def _body(self, ext_L: bool = True, ext_E: bool = False):
        before = self._refs()
        G = self.G
        bE = self._snapshot_bins()
        self.snap_bins = bE
        self._dec_sel.copy_(torch.where(self._snap_like(self.opp_kind), self.snap.clamp(min=0),
                                        torch.full_like(self.snap, self.snaps.cap)))
        ticks0 = self.ticks
        DuelBatch.step(self, self.in_bins_L, bE, observe=False, cmd_hook=self._hook, guard_rows=self._guard_rows(),
                       tick_hook=self._tick_hook, track=self.obs_source == "deploy")
        self.sim.kmax = min(self.sim.kmax, self.round_ticks + 2)
        fin = self.rb.done.clone()            # every game is live at the start of a step (auto reset)
        # reward (env.py:373-421) on the step's last executed tick, before any reset
        st = states_from_duel(aircraft_states(self.ops, self.sim.observe(), G), G)
        acc = {"t_att": self.ref["t_att"], "t_g": self.ref["t_g"], "sum_p_dt": self.ref["sum_p_dt"]}
        rs = RewardState(self.rew_phi, self.rew_t_att0, self.rew_t_g0, self.rew_p0)
        reward, parts, ns = self.rwd.step(rs, st, acc, self.ticks - ticks0, fin, self.reason, self.winner,
                                          self.rb.scores()["s_total"], self.seat_L, self.progress)
        invalid = fin & (self.reason == R_INVALID)
        reward = torch.where(invalid, torch.zeros_like(reward), reward)
        parts = torch.where(invalid[:, None], torch.zeros_like(parts), parts)
        self.rew_phi, self.rew_t_att0, self.rew_t_g0, self.rew_p0 = ns.phi, ns.t_att0, ns.t_g0, ns.p0
        self.reward, self.parts, self.step_invalid = reward, parts, invalid
        self.ep_ret = self.ep_ret + reward
        self.ep_rp = self.ep_rp + parts
        self.ep_steps = self.ep_steps + 1
        self.n_finished = self.n_finished + fin.long().sum()
        self.n_invalid_total = self.n_invalid_total + invalid.long().sum()
        # outcome of the rounds that ended, PFSP counts
        out = self._outcome_train(parts[:, REWARD_PART_NAMES.index("terminal")])
        self.out = {k: torch.where(fin.view((G,) + (1,) * (v.dim() - 1)), v, self.out[k]) for k, v in out.items()}
        snap_fin = (fin & ~invalid & (self.opp_kind == KIND_SNAP)).to(torch.float64)
        sidx = self.snap.clamp(min=0) if not self.n_pop else self.snap.clamp(0, self.snaps.n_main - 1)
        self.pfsp_w.index_add_(0, sidx, snap_fin * (out["result"] == 1).to(torch.float64))
        self.pfsp_n.index_add_(0, sidx, snap_fin)
        if self.n_pop:      # 6e-1: the population's own counts (never the snapshot pool's)
            pop_fin = (fin & ~invalid & (self.opp_kind == KIND_POP)).to(torch.float64)
            pidx = (self.snap - self.snaps.n_main).clamp(0, self.n_pop - 1)
            self.pop_w.index_add_(0, pidx, pop_fin * (out["result"] == 1).to(torch.float64))
            self.pop_n.index_add_(0, pidx, pop_fin)
        # masked reset of the rounds that ended
        self._train_reset(fin)
        self.feat_L, self.feat_E = self._observe_train()
        self.step_done = fin
        after = self._refs()
        pb, pa = [p for p, _ in tree_paths(before)], [p for p, _ in tree_paths(after)]
        if pb == pa:
            tree_copy_(before, after)
            self._install(before)
        else:  # first eager step after a full reset: F16Batch's observation keys change once
            if self._graph_capturing:
                raise RuntimeError("state structure changed during graph capture")
            self._install(tree_map(lambda t: t.clone(), after))

    def step(self, bins_L: Tensor):
        """One decision step with the learner's bins (G, 4).  Returns (obs (G, 44) float32, reward (G,),
        done (G,) bool, info); all static buffers.  info: opp_kind / snap / ep_id of the game's *current*
        round (after a reset), invalid (this step ended an invalid round), parts (G, 9) of this step, and
        "out": the outcome of the rounds that ended in this step (valid where done)."""
        self.in_bins_L.copy_(bins_L)
        self._fill_rand()
        g = self._graphs.get((True, False))
        if g is not None:
            g.replay()
        else:
            self._body(True, False)
        return self.feat_L, self.reward, self.step_done, self.info()

    def info(self) -> Dict[str, Tensor]:
        return {"opp_kind": self.opp_kind, "snap": self.snap, "ep_id": self.ep_id, "invalid": self.step_invalid,
                "parts": self.parts, "out": self.out}

    def capture(self, warmup: int = 2):
        """Record one decision step as a CUDA graph (fast, CUDA); call after reset() and one step()."""
        return DuelEnv.capture(self, ext_L=True, ext_E=False, warmup=warmup)


def dataclass_weights(mix) -> Dict[str, float]:
    """Every opponent weight of an OpponentMix, including the ones weights() leaves out at 0."""
    import dataclasses
    skip = {"latest_frac", "pfsp_power", "snapshot_stochastic"}
    return {f.name: float(getattr(mix, f.name)) for f in dataclasses.fields(mix) if f.name not in skip}
