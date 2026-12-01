"""6c-2 (A): opening pool, masked in-place reset, whole decision step as one CUDA graph.

    pool = OpeningPool.load("selfplay/out/gpu/duel/pool_train_8192.npz")     # built by `build-pool` below
    env = DuelEnv(G, pool, device="cuda", mode="fast", side_L=SideSpec.from_npz(pL, guard=True),
                  side_E=SideSpec.from_npz(pE, guard=True), policy_L=PolicyBatch(pL, "cuda", mode="fast"),
                  policy_E=PolicyBatch(pE, "cuda", mode="fast"), auto_reset=True)
    feat_L, feat_E = env.reset()                    # slots 0..G-1 of the pool
    env.step(); env.capture()                       # (a) both sides by the built-in policies
    for _ in range(T):
        feat_L, feat_E, done, last = env.step()     # replays the graph
    # training entry (b): env.step(bins_L) (+ env.capture(ext_L=True)): L's bins come from outside

On top of selfplay/gpu/duel_batch.py (DuelBatch, 6c-1).  One decision step (``_body``) =
    bins (built-in policy on the current features, or the static input buffer) -> DuelBatch.step
    (decoding, 6 x {guard, F16Batch physics step, referee, tracker}) -> outcome snapshot of the rounds that
    ended in this step -> masked reset of those rounds from the opening pool (auto_reset) -> features.
Everything is torch on the batch's device: no host branch, no host<->device copy, no tensor (re)allocation
that outlives the step -- every piece of state lives in a fixed buffer that the step overwrites in place
(``_refs`` / copy-back at the end of ``_body``), so the step can be recorded as one CUDA graph.

Opening pool (``OpeningPool``): S seeds -> 2S aircraft row-0 dicts (seat a of every seed, then seat b),
built on the CPU by row0_provider.build_row0 (HostPlant replica, verified against a real HostPlant) from
arena.sim.plan_host_1008(np.random.default_rng(seed)) -- the same draw as DualSim.reset(seed).
Slot j in [0, 2S) = (seed index j % S, seat of side L (j // S) % 2).  A reset game takes the next slot
from a device counter (``next_slot``; slots are handed out in game-index order within a step).

Auto reset (``auto_reset=True``, training): a round that ends inside a decision step is frozen for the rest
of that step (as in 6c-1) and, at the end of the step, replaced by the next opening; the step returns the
new round's first features, ``done`` (= ended in this step) and ``last`` (the ended rounds' outcome; kept
until that game ends again).  ``auto_reset=False`` (evaluation): ended rounds stay frozen.

Returned tensors are the env's static buffers: valid until the next ``step``; clone what you keep.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from selfplay.gpu.duel_batch import R_INVALID, R_NONE, DuelBatch, SideSpec  # noqa: E402

Tensor = torch.Tensor
POOL_DIR = REPO / "selfplay" / "out" / "gpu" / "duel"


# ------------------------------------------------------------------ nested-structure helpers
def _is_nt(x) -> bool:
    return isinstance(x, tuple) and hasattr(x, "_fields")


def tree_paths(tree, prefix="") -> List[Tuple[str, Tensor]]:
    """[(path, tensor)] of every tensor leaf (dict / NamedTuple / tuple / list), in a fixed order."""
    out = []
    if isinstance(tree, dict):
        for k in tree:
            out += tree_paths(tree[k], f"{prefix}/{k}")
    elif _is_nt(tree):
        for k, v in zip(tree._fields, tree):
            out += tree_paths(v, f"{prefix}/{k}")
    elif isinstance(tree, (tuple, list)):
        for i, v in enumerate(tree):
            out += tree_paths(v, f"{prefix}/{i}")
    elif isinstance(tree, Tensor):
        out.append((prefix, tree))
    return out


def tree_map(fn, tree):
    if isinstance(tree, dict):
        return {k: tree_map(fn, v) for k, v in tree.items()}
    if _is_nt(tree):
        return type(tree)(*(tree_map(fn, v) for v in tree))
    if isinstance(tree, (tuple, list)):
        return type(tree)(tree_map(fn, v) for v in tree)
    return fn(tree) if isinstance(tree, Tensor) else tree


def tree_copy_(dst, src):
    """dst <- src in place (same structure)."""
    for (pd, d), (ps, s) in zip(tree_paths(dst), tree_paths(src)):
        assert pd == ps, (pd, ps)
        if d is not s:
            d.copy_(s)


def _select(mask: Tensor, pool_leaf: Tensor, src: Tensor, cur: Tensor) -> Tensor:
    """where(mask, pool_leaf[src], cur) per aircraft row (pool leaves with leading dim 1 broadcast)."""
    if pool_leaf.dim() == 0 or pool_leaf.shape[0] == 1:
        new = pool_leaf
    else:
        new = pool_leaf.index_select(0, src)
    m = mask.view(mask.shape + (1,) * (cur.dim() - 1))
    return torch.where(m, new.to(cur.dtype), cur)


def tree_select(mask: Tensor, pool_tree, src: Tensor, cur_tree):
    """Structure of ``cur_tree``; leaves where(mask, pool[src], cur)."""
    if isinstance(cur_tree, dict):
        return {k: tree_select(mask, pool_tree[k], src, v) for k, v in cur_tree.items()}
    if _is_nt(cur_tree):
        return type(cur_tree)(*(tree_select(mask, getattr(pool_tree, f), src, v)
                                for f, v in zip(cur_tree._fields, cur_tree)))
    if isinstance(cur_tree, (tuple, list)):
        return type(cur_tree)(tree_select(mask, p, src, v) for p, v in zip(pool_tree, cur_tree))
    return _select(mask, pool_tree, src, cur_tree)


# ------------------------------------------------------------------ opening pool
def seeds_gate(n: int, start: int = 0) -> List[int]:
    """selfplay/diag6/trace.py gate seeds: SeedSequence(0).spawn(K)[start:start+n] (index-only dependence)."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(0).spawn(start + n)][start:start + n]


def seeds_train(n: int, root: int = 1) -> List[int]:
    """Training pool seeds, drawn like SelfPlayEnv.reset's sim_seed (rng.integers(2**31))."""
    return [int(x) for x in np.random.default_rng(root).integers(2 ** 31, size=n)]


def _ic(plan) -> Dict[str, float]:
    return {"lat_deg": plan.lat_deg, "lon_deg": plan.lon_deg, "alt_ft": plan.alt_ft, "psi_deg": plan.psi_deg,
            "vc_kts": plan.speed_kts}


def plans_for_seed(seed: int):
    from arena.config import ArenaConfig
    from arena.sim import plan_host_1008
    cfg = ArenaConfig(round_seconds=300.0, opening_preset="host_1008")
    return plan_host_1008(cfg, np.random.default_rng(int(seed)))


def _build_chunk(args):
    """Worker: row-0 dicts (seat a, seat b) for a chunk of seeds (CPU HostPlant replica, verified)."""
    seeds, verify = args
    from selfplay.gpu import row0_provider as R0
    out = []
    for s in seeds:
        pa, pb = plans_for_seed(s)
        out.append((R0.build_row0(**_ic(pa), verify=verify), R0.build_row0(**_ic(pb), verify=verify)))
    return out


class OpeningPool:
    """host_1008 openings of S seeds: ``init`` = row-0 dict with leading dim 2S (seat a of every seed, then
    seat b), ``seeds`` (S,).  Slot j in [0, 2S): seed index j % S, seat of side L (j // S) % 2."""

    def __init__(self, init: Dict[str, np.ndarray], seeds: Sequence[int], meta: Optional[dict] = None,
                 slot_table: Optional[np.ndarray] = None):
        self.init = {k: np.asarray(v, dtype=np.float64) for k, v in init.items()}
        self.seeds = np.asarray(seeds, dtype=np.int64)
        self.S = int(len(self.seeds))
        self.meta = meta or {}
        assert self.init["ic/alt_ft"].shape[0] == 2 * self.S
        if slot_table is None:   # default: slot j = (seed j % S, seat j // S)
            j = np.arange(2 * self.S)
            slot_table = np.stack([j % self.S, j // self.S], 1)
        self.slot_table = np.asarray(slot_table, dtype=np.int64).reshape(-1, 2)
        assert ((0 <= self.slot_table[:, 0]) & (self.slot_table[:, 0] < self.S)).all()
        assert np.isin(self.slot_table[:, 1], (0, 1)).all()
        self.P = int(self.slot_table.shape[0])

    def with_slots(self, slot_table) -> "OpeningPool":
        """Same openings, another slot order: rows (seed index, seat of L)."""
        return OpeningPool(self.init, self.seeds, self.meta, slot_table)

    def slot_seed_seat(self, slots) -> Tuple[np.ndarray, np.ndarray]:
        slots = np.asarray(slots, dtype=np.int64) % self.P
        return self.slot_table[slots, 0], self.slot_table[slots, 1]

    def host_init(self, slots) -> Tuple[Dict[str, np.ndarray], List[int]]:
        """Row-0 dict of the 2G aircraft of games playing ``slots`` (seat a rows, then seat b), seat_L."""
        i, seat = self.slot_seed_seat(slots)
        rows = np.concatenate([i, i + self.S])
        return {k: v[rows] for k, v in self.init.items()}, [int(x) for x in seat]

    def slots_for(self, seeds: Sequence[int], seats: Sequence[int]) -> np.ndarray:
        pos = {int(s): k for k, s in enumerate(self.seeds)}
        return np.asarray([pos[int(s)] + self.S * int(t) for s, t in zip(seeds, seats)], dtype=np.int64)

    # ---------------------------------------------------------------- build / io
    @classmethod
    def build(cls, seeds: Sequence[int], workers: int = 12, verify: bool = True, chunk: int = 32,
              meta: Optional[dict] = None) -> "OpeningPool":
        from selfplay.gpu import row0_provider as R0
        seeds = [int(s) for s in seeds]
        chunks = [(seeds[i:i + chunk], verify) for i in range(0, len(seeds), chunk)]
        rows: List[Tuple[dict, dict]] = []
        if workers <= 1:
            for c in chunks:
                rows += _build_chunk(c)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for part in ex.map(_build_chunk, chunks):
                    rows += part
        init = R0.stack([r[0] for r in rows] + [r[1] for r in rows])
        return cls(init, seeds, meta)

    def save(self, path) -> Path:
        import jsbsim
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta, jsbsim=jsbsim.__version__, S=self.S)
        np.savez(path, **{k.replace("/", "__"): v for k, v in self.init.items()},
                 __names__=np.array(list(self.init)), __seeds__=self.seeds, __slot_table__=self.slot_table,
                 __meta__=np.array(json.dumps(meta)))
        return path

    @classmethod
    def load(cls, path) -> "OpeningPool":
        with np.load(path, allow_pickle=False) as d:
            names = [str(x) for x in d["__names__"]]
            init = {n: d[n.replace("/", "__")] for n in names}
            st = d["__slot_table__"] if "__slot_table__" in d.files else None
            return cls(init, d["__seeds__"], json.loads(str(d["__meta__"])), st)


# ------------------------------------------------------------------ the environment
class DuelEnv(DuelBatch):
    """DuelBatch + opening pool + masked reset + one-graph decision step (see module docstring)."""

    ENV_FIELDS = ("seat_L", "L_rows", "E_rows", "prev_u", "cmd_pol", "trk_t", "trk_att", "trk_thr", "guard_ticks",
                  "min_alt", "ticks", "slot", "next_slot", "feat_L", "feat_E", "step_done", "n_finished",
                  "n_invalid_total", "last", "term_feat_L", "term_feat_E")

    def __init__(self, n_games: int, pool: OpeningPool, device="cpu", dtype=torch.float64, mode: str = "exact",
                 side_L: Optional[SideSpec] = None, side_E: Optional[SideSpec] = None, policy_L=None, policy_E=None,
                 opponent=None, auto_reset: bool = True, keep_terminal_obs: bool = False,
                 round_seconds: float = 300.0, action_curve: float = 1.5, proxy_cone_deg: float = 5.0):
        super().__init__(n_games, device=device, dtype=dtype, mode=mode, side_L=side_L, side_E=side_E,
                         round_seconds=round_seconds, action_curve=action_curve, proxy_cone_deg=proxy_cone_deg)
        self.pool = pool
        self.pol = {"L": policy_L, "E": policy_E}
        self.opponent = opponent
        self.auto_reset = bool(auto_reset)
        self.keep_terminal_obs = bool(keep_terminal_obs)
        self.round_ticks = int(round(self.round_seconds * self.cfg.sim_hz))
        self._pool_state = None
        self._pool_obs = None
        self._graphs: Dict[Tuple[bool, bool], torch.cuda.CUDAGraph] = {}
        self.term_feat_L = self.term_feat_E = None

    # ---------------------------------------------------------- state buffers
    def _refs(self) -> dict:
        """The current state tensors in fresh containers (the step code also mutates dicts in place,
        e.g. RefereeBatch.step assigns into ``ref``; the containers must not be shared)."""
        refs = {"sim_state": self.sim.state, "sim_obs": self.sim.obs, "ref": self.rb.ref,
                "rb": {"done": self.rb.done, "reason": self.rb.reason, "winner": self.rb.winner},
                "env": {n: getattr(self, n) for n in self.ENV_FIELDS if getattr(self, n) is not None}}
        return tree_map(lambda t: t, refs)

    def _install(self, refs: dict):
        self.sim.state, self.sim.obs, self.rb.ref = refs["sim_state"], refs["sim_obs"], refs["ref"]
        self.rb.done, self.rb.reason, self.rb.winner = refs["rb"]["done"], refs["rb"]["reason"], refs["rb"]["winner"]
        for n, v in refs["env"].items():
            setattr(self, n, v)

    def buffers(self) -> Dict[str, Tensor]:
        """Every state tensor of the env by path (for the graph-vs-eager comparison)."""
        return dict(tree_paths(self._refs()))

    # ---------------------------------------------------------- reset (host, once)
    def reset(self, slots=None, next_slot: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        """Full reset of all G games from pool ``slots`` (default 0..G-1); later resets are masked, in the step.
        Drops captured graphs (buffers are reallocated)."""
        G, dev = self.G, self.device
        slots = np.arange(G) % self.pool.P if slots is None else np.asarray(slots, dtype=np.int64) % self.pool.P
        assert slots.shape == (G,)
        init, seat = self.pool.host_init(slots)
        fL, fE = DuelBatch.reset(self, init, seat)
        if self._pool_state is None:
            self._pool_state, self._pool_obs = self.sim._init_state(self.pool.init)
        self._slot_seed = torch.as_tensor(self.pool.slot_table[:, 0], dtype=torch.long, device=dev)
        self._slot_seat = torch.as_tensor(self.pool.slot_table[:, 1], dtype=torch.long, device=dev)
        self._graphs = {}
        cl = lambda t: t.clone()
        self.sim.state = tree_map(cl, self.sim.state)        # every buffer its own storage (no aliasing)
        self.sim.obs = {k: v.clone() for k, v in self.sim.obs.items()}
        self.slot = torch.as_tensor(slots, dtype=torch.long, device=dev)
        self.next_slot = torch.tensor(int(G if next_slot is None else next_slot) % self.pool.P, dtype=torch.long,
                                      device=dev)
        self.feat_L, self.feat_E = fL.clone(), fE.clone()
        self.step_done = torch.zeros(G, dtype=torch.bool, device=dev)
        self.n_finished = torch.zeros((), dtype=torch.long, device=dev)
        self.n_invalid_total = torch.zeros((), dtype=torch.long, device=dev)
        self.last = tree_map(lambda t: torch.zeros_like(t), self._outcome())
        if self.keep_terminal_obs:
            self.term_feat_L, self.term_feat_E = torch.zeros_like(fL), torch.zeros_like(fE)
        self._u0 = torch.tensor([[0.0, 0.0, 0.0, 0.5]], dtype=self.dtype, device=dev)
        self._ar = torch.arange(G, device=dev)
        self._zero_bins = torch.zeros((G, 4), dtype=torch.long, device=dev)
        self.in_bins_L = torch.zeros((G, 4), dtype=torch.long, device=dev)
        self.in_bins_E = torch.zeros((G, 4), dtype=torch.long, device=dev)
        return self.feat_L, self.feat_E

    # ---------------------------------------------------------- outcome of the rounds that end
    def _outcome(self) -> Dict[str, Tensor]:
        out = dict(self.results())
        sc = self.rb.scores()
        out.update(seat_L=self.seat_L, slot=self.slot,
                   t_att=self.ref["t_att"], t_g=self.ref["t_g"], sum_p_raw=self.ref["sum_p_raw"],
                   sum_p_dt=self.ref["sum_p_dt"], max_g=self.ref["max_g"], s_total=sc["s_total"],
                   s_kill=sc["s_kill"], winner=self.winner)
        return out

    # ---------------------------------------------------------- masked reset (in the step)
    def _masked_reset(self, fin: Tensor):
        G, S, P = self.G, self.pool.S, self.pool.P
        rank = torch.cumsum(fin.long(), 0) - 1
        new_slot = torch.remainder(self.next_slot + rank, P)
        self.slot = torch.where(fin, new_slot, self.slot)
        self.next_slot = torch.remainder(self.next_slot + fin.long().sum(), P)
        seed_i = self._slot_seed.index_select(0, self.slot)
        seat = self._slot_seat.index_select(0, self.slot)
        src = torch.cat([seed_i, seed_i + S])
        m_r = fin.repeat(2)
        # F16Batch state and observation (keys the pool lacks keep their old values, as F16Batch.reset(idx))
        self.sim.state = tree_select(m_r, self._pool_state, src, self.sim.state)
        self.sim.obs = {k: _select(m_r, self._pool_obs[k], src, v) if k in self._pool_obs else v
                        for k, v in self.sim.obs.items()}
        # duel layers (= DuelBatch.reset(..., idx) / RefereeBatch.reset(idx))
        m2 = m_r[:, None]
        self.seat_L = torch.where(fin, seat, self.seat_L)
        self.L_rows = self._ar + G * self.seat_L
        self.E_rows = self._ar + G * (1 - self.seat_L)
        self.prev_u = torch.where(m2, self._u0, self.prev_u)
        self.cmd_pol = torch.where(m2, 0.0, self.cmd_pol)
        self.trk_t = torch.where(m_r, 0.0, self.trk_t)
        self.trk_att = torch.where(m_r, 0.0, self.trk_att)
        self.trk_thr = torch.where(m_r, 0.0, self.trk_thr)
        self.guard_ticks = torch.where(m_r, 0, self.guard_ticks)
        self.min_alt = torch.where(m_r, float("inf"), self.min_alt)
        self.ticks = torch.where(fin, 0, self.ticks)
        self.rb.ref = {k: torch.where(fin.view((G,) + (1,) * (v.dim() - 1)), 0.0, v) for k, v in self.rb.ref.items()}
        self.rb.done = self.rb.done & ~fin
        self.rb.reason = torch.where(fin, R_NONE, self.rb.reason)
        self.rb.winner = torch.where(fin, -1, self.rb.winner)

    # ---------------------------------------------------------- one decision step
    def _body(self, ext_L: bool, ext_E: bool):
        before = self._refs()
        bL = self.in_bins_L if ext_L else self.pol["L"].act(self.feat_L)
        hook = None
        if self.opponent is not None:
            bE, hook = self._zero_bins, self.opponent
        else:
            bE = self.in_bins_E if ext_E else self.pol["E"].act(self.feat_E)
        _, _, _, info = DuelBatch.step(self, bL, bE, observe=False, cmd_hook=hook)
        self.sim.kmax = min(self.sim.kmax, self.round_ticks + 2)     # per-aircraft k <= round ticks
        fin = info["finished"]
        self.n_finished = self.n_finished + fin.long().sum()
        self.n_invalid_total = self.n_invalid_total + (fin & (self.reason == R_INVALID)).long().sum()
        if self.keep_terminal_obs:
            fL, fE = self.observe()
            self.term_feat_L = torch.where(fin[:, None], fL, self.term_feat_L)
            self.term_feat_E = torch.where(fin[:, None], fE, self.term_feat_E)
        out = self._outcome()
        self.last = {k: torch.where(fin.view((self.G,) + (1,) * (v.dim() - 1)), v, self.last[k])
                     for k, v in out.items()}
        if self.auto_reset:
            if self.opponent is not None and hasattr(self.opponent, "reset_games"):
                self.opponent.reset_games(fin)
            self._masked_reset(fin)
        self.feat_L, self.feat_E = self.observe()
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

    _graph_capturing = False

    def step(self, bins_L: Optional[Tensor] = None, bins_E: Optional[Tensor] = None):
        """One decision step.  bins_L / bins_E None -> the built-in policy of that side (or the scripted
        opponent for E); given -> copied into the static input buffer.  Returns (feat_L, feat_E, done, last)."""
        ext_L, ext_E = bins_L is not None, bins_E is not None
        if ext_L:
            self.in_bins_L.copy_(bins_L)
        if ext_E:
            self.in_bins_E.copy_(bins_E)
        g = self._graphs.get((ext_L, ext_E))
        if g is not None:
            g.replay()
        else:
            self._body(ext_L, ext_E)
        return self.feat_L, self.feat_E, self.step_done, self.last

    # ---------------------------------------------------------- CUDA graph
    def capture(self, ext_L: bool = False, ext_E: bool = False, warmup: int = 2):
        """Record ``_body`` (one whole decision step) as a CUDA graph (mode "fast", CUDA).  Call after
        ``reset`` and at least one ``step``.  The env state is unchanged by the capture."""
        if self.mode != "fast" or self.device.type != "cuda":
            raise ValueError("CUDA graphs need mode='fast' on CUDA")
        if self.sim.kmax == 0:
            raise ValueError("run at least one eager step before capture (fixes F16Batch's observation keys)")
        self.sim._epa_table(self.round_ticks + 8)
        saved = tree_map(lambda t: t.clone(), self._refs())
        saved_k = self.sim.kmax
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        self._graph_capturing = True
        try:
            with torch.cuda.stream(s):
                for _ in range(warmup):
                    self._body(ext_L, ext_E)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body(ext_L, ext_E)
        finally:
            self._graph_capturing = False
        tree_copy_(self._refs(), saved)
        self.sim.kmax = saved_k
        self._graphs[(ext_L, ext_E)] = g
        return g


# ------------------------------------------------------------------ CLI: build a pool
def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="build an opening pool npz (CPU, parallel)")
    p.add_argument("cmd", choices=["build-pool"])
    p.add_argument("--kind", choices=["train", "gate"], default="train")
    p.add_argument("--n-seeds", type=int, default=8192)
    p.add_argument("--start", type=int, default=0, help="gate: first seed index")
    p.add_argument("--root", type=int, default=1, help="train: default_rng root")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    seeds = seeds_gate(a.n_seeds, a.start) if a.kind == "gate" else seeds_train(a.n_seeds, a.root)
    t0 = time.perf_counter()
    pool = OpeningPool.build(seeds, workers=a.workers,
                             meta={"kind": a.kind, "n_seeds": a.n_seeds, "start": a.start, "root": a.root,
                                   "rule": "arena.sim.plan_host_1008(np.random.default_rng(seed)); row0_provider.build_row0(verify=True)"})
    path = pool.save(a.out)
    print(f"pool {a.kind}: {pool.S} seeds, {pool.P} aircraft, {time.perf_counter() - t0:.0f} s -> {path} "
          f"({path.stat().st_size / 2 ** 20:.1f} MiB)")


if __name__ == "__main__":
    main()
