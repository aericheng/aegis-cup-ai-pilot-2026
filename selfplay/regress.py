"""Bit-exact regression fingerprints for the self-play pipeline (the "golden").

Every scenario is a fixed-seed, short rollout (or a pure function sweep). It feeds the raw bytes
of obs / reward / terminated / truncated and a canonical serialisation of each finished
episode's ``info["outcome"]`` into a sha256, so ANY change to the random-number consumption
order, the physics hand-off, the reward terms or the action decoding moves a hash. The
learner's actions come from a separate, fixed-seed ``np.random.default_rng`` (independent of
the environment's own RNG), so the action sequence is fixed too.

    python -B selfplay/regress.py --write selfplay/tests/golden_pre_p0a.json
    python -B selfplay/regress.py --check selfplay/tests/golden_pre_p0a.json [--only a,b]
    python -B selfplay/regress.py --list

``compute_golden(names=None)`` -> {scenario: {"sha256": hex, <readable summary>}}.

Snapshots are generated here from fixed seeds (no model file on disk is read); scratch files go
under ``selfplay/out/sp-v6-p0/golden_tmp/`` and are removed afterwards.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if sys.path[0] != str(REPO):
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import uuid  # noqa: E402
from typing import Any, Callable, Dict, Iterator, List, Optional  # noqa: E402

import numpy as np  # noqa: E402

from selfplay.actions import bins_to_semantic, bins_to_surfaces, semantic_to_bins, semantic_to_surfaces  # noqa: E402
from selfplay.config import (N_BINS, EnvConfig, OpponentMix, RewardConfig, env_config_from_dict,  # noqa: E402
                             to_jsonable)
from selfplay.features import OBS_DIM  # noqa: E402
from selfplay.guard import GuardConfig, GuardedAgent  # noqa: E402
from selfplay.policy import NumpyPolicy, PolicyAgent, load_policy  # noqa: E402

GOLDEN_TMP = REPO / "selfplay" / "out" / "sp-v6-p0" / "golden_tmp"
SPV5_MIX = "selfplay=0.4,a150=0.25,dive_low=0.15,straight=0.2,latest_frac=0.5"
CENTER = (N_BINS - 1) // 2
NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])
DIVE = np.array([CENTER, 8, CENTER, 14])  # gentle nose-down stick (see tests/test_sp5.py)
SOURCES = ("actions", "config", "env", "features", "guard", "holdout", "opponents", "policy", "train")


# ---------------------------------------------------------------- hashing helpers
class _H:
    """sha256 over length-framed chunks (no two different feeds can concatenate to the same bytes)."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()

    def _put(self, kind: bytes, payload: bytes) -> None:
        self._h.update(kind + len(payload).to_bytes(8, "little") + payload)

    def arr(self, a) -> None:
        """Raw bytes of an array; dtype and shape are part of the fingerprint (no silent dtype change)."""
        a = np.ascontiguousarray(a)
        self._put(b"A", f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes())

    def f64(self, x: float) -> None:
        self._put(b"F", struct.pack("<d", float(x)))

    def flag(self, b: bool) -> None:
        self._put(b"B", b"\x01" if b else b"\x00")

    def text(self, s: str) -> None:
        self._put(b"T", s.encode("utf-8"))

    def outcome(self, d: Dict[str, Any]) -> None:
        self._put(b"O", canonical_json(d).encode("utf-8"))

    def hex(self) -> str:
        return self._h.hexdigest()


def _canon(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return _canon(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return "f:" + repr(v)
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    raise TypeError(f"cannot canonicalise {type(v)!r}")


def canonical_json(d: Dict[str, Any]) -> str:
    """Keys sorted, floats as ``repr``, numpy scalars converted to python types."""
    return json.dumps(_canon(d), sort_keys=True, separators=(",", ":"))


class _Stats:
    def __init__(self) -> None:
        self.resets = 0
        self.steps = 0
        self.episodes = 0
        self.reward = 0.0
        self.t_att = 0.0
        self.opp: collections.Counter = collections.Counter()
        self.reasons: collections.Counter = collections.Counter()
        self.openings: collections.Counter = collections.Counter()

    def summary(self, h: _H, **extra: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {"sha256": h.hex(), "resets": self.resets, "steps": self.steps,
                               "episodes": self.episodes, "total_reward": repr(self.reward),
                               "t_att_total_s": repr(self.t_att)}
        if self.opp:
            out["opponents"] = dict(sorted(self.opp.items()))
            groups: collections.Counter = collections.Counter()
            for k, n in self.opp.items():
                groups["selfplay" if k.startswith("snap:") else k] += n
            out["opponent_groups"] = dict(sorted(groups.items()))
        if self.reasons:
            out["reasons"] = dict(sorted(self.reasons.items()))
        if len(self.openings) > 1:
            out["openings"] = dict(sorted(self.openings.items()))
        out.update(extra)
        return out


@contextlib.contextmanager
def _workdir(prefix: str) -> Iterator[Path]:
    GOLDEN_TMP.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=prefix + "_", dir=str(GOLDEN_TMP)))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- fixed-seed fixtures
def make_policy(seed: int, hidden=(16, 16), activation: str = "tanh", logit_scale: float = 1.5) -> NumpyPolicy:
    """A small random actor generated from ``seed`` only (never read from disk)."""
    rng = np.random.default_rng(seed)
    sizes = [OBS_DIM, *hidden]
    ws = [rng.normal(0.0, 1.0 / np.sqrt(sizes[i]), size=(sizes[i + 1], sizes[i])) for i in range(len(hidden))]
    bs = [rng.normal(0.0, 0.1, size=sizes[i + 1]) for i in range(len(hidden))]
    act_w = rng.normal(0.0, 1.0 / np.sqrt(sizes[-1]), size=(4 * N_BINS, sizes[-1])) * logit_scale
    act_b = rng.normal(0.0, 0.3, size=4 * N_BINS)
    return NumpyPolicy(ws, bs, act_w, act_b, [N_BINS] * 4, activation)


def make_pool(d: Path, seeds=(101, 102, 103)) -> List[Path]:
    paths = []
    for i, s in enumerate(seeds, start=1):
        p = d / f"snap_{i:012d}.npz"
        make_policy(s).save(p)
        paths.append(p)
    return paths


def diving_snapshot(path: Path) -> str:
    """A policy that always outputs DIVE (zero weights, biased logits), as in tests/test_sp5.py."""
    act_b = np.zeros(4 * N_BINS)
    for ch, b in enumerate(DIVE):
        act_b[N_BINS * ch + int(b)] = 10.0
    NumpyPolicy([np.zeros((8, OBS_DIM))], [np.zeros(8)], np.zeros((4 * N_BINS, 8)), act_b, [N_BINS] * 4).save(path)
    return str(path)


def spv5_env_config() -> EnvConfig:
    """EnvConfig of sp-v5 (the ``env`` section of selfplay/out/sp-v5/config.json, read only)."""
    for base in (REPO, *REPO.parents):
        p = base / "selfplay" / "out" / "sp-v5" / "config.json"
        if p.is_file():
            return env_config_from_dict(json.loads(p.read_text(encoding="utf-8"))["env"])
    raise FileNotFoundError("selfplay/out/sp-v5/config.json not found above " + str(REPO))


# ---------------------------------------------------------------- env rollout driver
ActFn = Callable[[int, np.random.Generator], np.ndarray]


def _rollout(env, h: _H, st: _Stats, *, n_resets: int, max_steps: int, act_seed: int = 0,
             first_seed: Optional[int] = None, reseed_each: Optional[int] = None,
             options_fn: Optional[Callable[[int], Optional[dict]]] = None, act_fn: Optional[ActFn] = None) -> None:
    """``first_seed``: only the first reset gets a seed (what SB3 does); ``reseed_each``: every reset i
    gets ``reseed_each + i``; neither: the constructor's seed stream is used throughout."""
    rng = np.random.default_rng(act_seed)
    for i in range(n_resets):
        seed = (reseed_each + i) if reseed_each is not None else (first_seed if i == 0 else None)
        obs, info = env.reset(seed=seed, options=options_fn(i) if options_fn else None)
        h.arr(obs)
        h.text(f"{info['opponent']}|{info['learner_side']}|{env.sim_seed}|{env._opening_key}")
        st.resets += 1
        st.opp[info["opponent"]] += 1
        st.openings[env._opening_key] += 1
        for t in range(max_steps):
            a = act_fn(t, rng) if act_fn else rng.integers(0, N_BINS, size=4)
            obs, r, term, trunc, info = env.step(a)
            h.arr(obs)
            h.f64(r)
            h.flag(term)
            h.flag(trunc)
            st.steps += 1
            st.reward += float(r)
            if term:
                h.outcome(info["outcome"])
                st.episodes += 1
                st.reasons[info["outcome"]["reason"]] += 1
                st.t_att += info["outcome"]["t_att_learner"] + info["outcome"]["t_att_enemy"]
                break


def _env(cfg: EnvConfig, ctor_seed: Optional[int] = 0):
    from selfplay.env import SelfPlayEnv

    return SelfPlayEnv(cfg, seed=ctor_seed)


def _mix_cfg(pool_dir: Optional[Path], mix: str = SPV5_MIX, snapshot_stochastic: Optional[bool] = None,
             **kw: Any) -> EnvConfig:
    opp = OpponentMix.parse(mix)
    if snapshot_stochastic is not None:
        opp.snapshot_stochastic = snapshot_stochastic
    return EnvConfig(opponents=opp, pool_dir=None if pool_dir is None else str(pool_dir), **kw)


# ---------------------------------------------------------------- scenarios
def sc_a_reset_seed_once() -> Dict[str, Any]:
    """(a) reset(seed) on the first reset only (as SB3 does), no learner_side, no sim_seed; the next
    resets continue the env's RNG stream: side, opponent class, script seed, sim_seed all drawn."""
    h, st = _H(), _Stats()
    _rollout(_env(EnvConfig(round_seconds=40.0)), h, st, n_resets=6, max_steps=420, act_seed=1, first_seed=1)
    return st.summary(h)


def sc_a_reseed_each() -> Dict[str, Any]:
    """(a) reset(seed=...) on every reset, nothing else given."""
    h, st = _H(), _Stats()
    _rollout(_env(EnvConfig(round_seconds=40.0)), h, st, n_resets=4, max_steps=420, act_seed=2, reseed_each=100)
    return st.summary(h)


def sc_a_ctor_seed() -> Dict[str, Any]:
    """(a) no reset seed at all: the constructor seed's stream."""
    h, st = _H(), _Stats()
    _rollout(_env(EnvConfig(round_seconds=40.0), ctor_seed=5), h, st, n_resets=4, max_steps=420, act_seed=3)
    return st.summary(h)


def sc_b_mix_pool() -> Dict[str, Any]:
    """(b) sp-v5 opponent mix, pool of 3 generated snapshots, no forced opponent, no sim_seed option."""
    h, st = _H(), _Stats()
    with _workdir("b_mix") as d:
        make_pool(d)
        _rollout(_env(_mix_cfg(d, round_seconds=8.0)), h, st, n_resets=60, max_steps=85, act_seed=4, first_seed=3)
    return st.summary(h)


def sc_b_mix_pool_simseed() -> Dict[str, Any]:
    """(b) as above but sim_seed is passed in options each reset: the eager ``integers(2**31)`` default
    argument of env.py is still drawn, so the later draws (and stochastic snapshot actions) depend on it."""
    h, st = _H(), _Stats()
    with _workdir("b_mix_ss") as d:
        make_pool(d)
        _rollout(_env(_mix_cfg(d, round_seconds=8.0)), h, st, n_resets=40, max_steps=85, act_seed=5, first_seed=4,
                 options_fn=lambda i: {"sim_seed": 1000 + i})
    return st.summary(h)


def _forced_snapshot(stochastic: bool) -> Dict[str, Any]:
    h, st = _H(), _Stats()
    with _workdir("c_snap") as d:
        pool = make_pool(d)
        env = _env(_mix_cfg(d, snapshot_stochastic=stochastic, round_seconds=20.0))
        env.set_opponent_for_next_reset(str(pool[1]))
        _rollout(env, h, st, n_resets=3, max_steps=210, act_seed=6, first_seed=2)
    return st.summary(h)


def sc_c_snapshot_stochastic_true() -> Dict[str, Any]:
    """(c) forced snapshot opponent, snapshot_stochastic=True: 4 rng.choice per decision step."""
    return _forced_snapshot(True)


def sc_c_snapshot_stochastic_false() -> Dict[str, Any]:
    """(c) forced snapshot opponent, snapshot_stochastic=False (argmax)."""
    return _forced_snapshot(False)


def _forced_scripted(kind: str, seed: int) -> Dict[str, Any]:
    h, st = _H(), _Stats()
    env = _env(EnvConfig(round_seconds=25.0))
    env.set_opponent_for_next_reset(kind)
    _rollout(env, h, st, n_resets=4, max_steps=260, act_seed=seed, first_seed=seed)
    return st.summary(h)


def sc_d_dive_low() -> Dict[str, Any]:
    """(d) forced dive_low (its own RNG: target-altitude band draw at every reset)."""
    return _forced_scripted("dive_low", 7)


def sc_d_straight() -> Dict[str, Any]:
    """forced straight (script seed still drawn from the env RNG although unused)."""
    return _forced_scripted("straight", 8)


def sc_d_a150() -> Dict[str, Any]:
    """forced a150 (script seed still drawn from the env RNG although unused)."""
    return _forced_scripted("a150", 9)


def sc_e_opening_mix_forced_straight() -> Dict[str, Any]:
    """(e) opening_mix as tests/test_opening_mix.py uses it: reset(seed=100+i, opponent=straight)."""
    h, st = _H(), _Stats()
    cfg = EnvConfig(opening_mix={"host_1008": 0.4, "offensive": 0.3, "defensive": 0.2, "head_on": 0.1})
    _rollout(_env(cfg), h, st, n_resets=24, max_steps=20, act_seed=10, reseed_each=100,
             options_fn=lambda i: {"opponent": "straight"})
    return st.summary(h)


def sc_e_opening_mix_stream() -> Dict[str, Any]:
    """(e) opening_mix plus sampled opponents (sp-v5 mix, pool): the opening draw sits between the
    script-seed draw and the sim_seed draw of the same RNG stream."""
    h, st = _H(), _Stats()
    with _workdir("e_mix") as d:
        make_pool(d)
        cfg = _mix_cfg(d, opening_mix={"host_1008": 0.4, "offensive": 0.3, "defensive": 0.2, "head_on": 0.1})
        _rollout(_env(cfg), h, st, n_resets=30, max_steps=30, act_seed=11, first_seed=100)
    return st.summary(h)


def _guard_run(guard: bool) -> Dict[str, Any]:
    """Nose-down stick so the guard really fires (guard on: the learner and snapshot opponents are flown)."""
    h, st = _H(), _Stats()
    with _workdir("f_guard") as d:
        dive_snap = diving_snapshot(d / "dive_snap.npz")  # outside the pool dir below
        (d / "pool").mkdir()
        make_pool(d / "pool")
        cfg = EnvConfig(opening_preset="arena", guard=guard, opponents=OpponentMix(snapshot_stochastic=False))
        env = _env(cfg)
        # 1) learner dives against a straight opponent (tests/test_sp5.py::test_guard_keeps_a_diving_learner_alive)
        _rollout(env, h, st, n_resets=1, max_steps=900, first_seed=1, act_fn=lambda t, r: DIVE,
                 options_fn=lambda i: {"opponent": "straight", "learner_side": "a", "sim_seed": 7})
        # 2) a diving snapshot opponent against a neutral learner (the guard also flies snapshots)
        _rollout(env, h, st, n_resets=1, max_steps=900, first_seed=1, act_fn=lambda t, r: NEUTRAL,
                 options_fn=lambda i: {"opponent": dive_snap, "learner_side": "a", "sim_seed": 7})
        # 3) both dive, learner on seat b, sim_seed from the stream
        _rollout(env, h, st, n_resets=1, max_steps=900, first_seed=2, act_fn=lambda t, r: DIVE,
                 options_fn=lambda i: {"opponent": dive_snap, "learner_side": "b"})
        # 4) random sticks, sampled opponents (generated pool), stream seeds
        gt = dict(sorted(env.guard_ticks.items()))
        env2 = _env(_mix_cfg(d / "pool", opening_preset="arena", guard=guard))
        _rollout(env2, h, st, n_resets=8, max_steps=300, act_seed=12, first_seed=5)
    return st.summary(h, guard_ticks_last_dive_episode=gt)


def sc_f_guard_on() -> Dict[str, Any]:
    """(f) guard=True, with dives that make the guard fire."""
    return _guard_run(True)


def sc_f_guard_off() -> Dict[str, Any]:
    """(f) guard=False, same rollouts (learner / opponent crash into the ground)."""
    return _guard_run(False)


def _enemy_crash(scale: float) -> Dict[str, Any]:
    h, st = _H(), _Stats()
    with _workdir("g_crash") as d:
        dive_snap = diving_snapshot(d / "dive_snap.npz")
        cfg = EnvConfig(reward=RewardConfig(enemy_crash_win_scale=scale), opening_preset="arena",
                        opponents=OpponentMix(snapshot_stochastic=False))
        env = _env(cfg)
        _rollout(env, h, st, n_resets=3, max_steps=900, first_seed=1, act_fn=lambda t, r: NEUTRAL,
                 options_fn=lambda i: {"opponent": dive_snap, "learner_side": "a" if i < 2 else "b",
                                       **({"sim_seed": 7} if i == 0 else {})})
    return st.summary(h)


def sc_g_enemy_crash_win_scale_0() -> Dict[str, Any]:
    """(g) enemy_crash_win_scale=0: the enemy's ground crash pays no win reward."""
    return _enemy_crash(0.0)


def sc_g_enemy_crash_win_scale_1() -> Dict[str, Any]:
    """(g) enemy_crash_win_scale=1 (default)."""
    return _enemy_crash(1.0)


def sc_g_pfsp0() -> Dict[str, Any]:
    """(g) pfsp_power=0 (default): history pick is ``rng.integers(len(pool))``; selfplay-only mix."""
    h, st = _H(), _Stats()
    with _workdir("g_pfsp0") as d:
        make_pool(d, seeds=(101, 102, 103, 104))
        cfg = _mix_cfg(d, mix="selfplay=1,a150=0,dive_low=0,straight=0,latest_frac=0.3,pfsp_power=0.0")
        _rollout(_env(cfg), h, st, n_resets=24, max_steps=25, act_seed=13, first_seed=6)
    return st.summary(h)


def sc_g_pfsp1() -> Dict[str, Any]:
    """pfsp_power=1 (switch on today): history pick is ``rng.choice(len, p=_pfsp_probs())``."""
    h, st = _H(), _Stats()
    with _workdir("g_pfsp1") as d:
        make_pool(d, seeds=(101, 102, 103, 104))
        cfg = _mix_cfg(d, mix="selfplay=1,a150=0,dive_low=0,straight=0,latest_frac=0.3,pfsp_power=1.0")
        env = _env(cfg)
        env.set_pfsp_stats({"snap_000000000001": (3.0, 4.0), "snap_000000000002": (0.0, 5.0),
                            "snap_000000000003": (9.0, 10.0)})
        _rollout(env, h, st, n_resets=24, max_steps=25, act_seed=14, first_seed=6)
    return st.summary(h)


def sc_h_spv5_full_env() -> Dict[str, Any]:
    """(h) the full sp-v5 EnvConfig (config.json 'env'; only pool_dir is redirected to generated snapshots;
    first part at its 300 s round, second part at 30 s)."""
    h, st = _H(), _Stats()
    cfg = spv5_env_config()
    env_sha = hashlib.sha256(canonical_json(to_jsonable(cfg)).encode()).hexdigest()
    with _workdir("h_spv5") as d:
        make_pool(d)
        cfg = dataclasses.replace(cfg, pool_dir=str(d))
        env = _env(cfg)
        env.set_progress(10_000_000)
        _rollout(env, h, st, n_resets=8, max_steps=500, act_seed=15, first_seed=7)
        # the same config with a 30 s round, so that episodes finish and their outcomes are hashed
        env = _env(dataclasses.replace(cfg, round_seconds=30.0))
        env.set_progress(10_000_000)
        _rollout(env, h, st, n_resets=8, max_steps=320, act_seed=17, first_seed=9)
    return st.summary(h, env_config_sha256=env_sha)


def sc_m_reward_all_terms() -> Dict[str, Any]:
    """Every dense reward term switched on at once (pursuit, pos_dense, prox, alt, idle, kill), mid-anneal."""
    h, st = _H(), _Stats()
    rc = RewardConfig(w_pursuit=0.02, w_pos_dense=0.1, w_prox=0.05, w_alt=0.03, alt_threshold_m=500.0,
                      w_kill=2.0, w_idle=0.02, enemy_crash_win_scale=0.5)
    env = _env(EnvConfig(reward=rc, round_seconds=30.0, learner_side="a"))
    env.set_opponent_for_next_reset("a150")
    env.set_progress(15_000_000)
    _rollout(env, h, st, n_resets=4, max_steps=320, act_seed=16, first_seed=8)
    return st.summary(h)


def sc_m_cone_time() -> Dict[str, Any]:
    """Cone time actually accrues (w_cone term, kills, collisions): head_on / defensive openings against each
    scripted opponent, neutral stick, sp-v5-style reward terms on."""
    h, st = _H(), _Stats()
    rc = RewardConfig(w_pursuit=0.02, w_pos_dense=0.1, w_idle=0.02, enemy_crash_win_scale=0.0)
    for opening in ("head_on", "defensive"):
        for kind in ("a150", "dive_low", "straight"):
            env = _env(EnvConfig(reward=rc, opening_mix={opening: 1.0}, round_seconds=60.0, learner_side="a"))
            env.set_opponent_for_next_reset(kind)
            env.set_progress(5_000_000)
            _rollout(env, h, st, n_resets=3, max_steps=600, act_seed=18, first_seed=10, act_fn=lambda t, r: NEUTRAL)
    return st.summary(h)


def sc_m_terminal_reward_table() -> Dict[str, Any]:
    """_terminal_reward / outcome dict for every (winner, reason) with fake RoundResults, three reward settings."""
    h, st = _H(), _Stats()

    def fake(winner, reason, s_l=3.0, s_e=1.0):
        sc = lambda s: types.SimpleNamespace(t_att_s=0.5 * s, s_total=1000.0 * s)  # noqa: E731
        return types.SimpleNamespace(winner=winner, reason=reason, round_time_s=12.5,
                                     scores={"a": sc(s_l), "b": sc(s_e)})

    rows = 0
    for rc in (RewardConfig(), RewardConfig(enemy_crash_win_scale=0.0, w_kill=4.0), RewardConfig(w_crash=7.0, w_collision=21.0)):
        env = _env(EnvConfig(reward=rc, opening_preset="arena", opponents=OpponentMix(snapshot_stochastic=False)))
        env.reset(seed=1, options={"opponent": "straight", "learner_side": "a", "sim_seed": 7})
        env.guard_ticks = {"a": 30, "b": 12}
        for reason in ("kill", "crash", "collision", "timeout", "void"):
            for winner in ("a", "b", None):
                for alt_l in (1500.0, 10.0):
                    for s_l, s_e in ((3.0, 1.0), (1.0, 3.0), (2.0, 2.0)):
                        env._states["a"] = types.SimpleNamespace(alt_m=alt_l)
                        env._states["b"] = types.SimpleNamespace(alt_m=20.0)
                        r, out = env._terminal_reward(fake(winner, reason, s_l, s_e))
                        h.f64(r)
                        h.outcome(out)
                        rows += 1
    st.steps = rows
    return st.summary(h)


def sc_n_holdout_agents() -> Dict[str, Any]:
    """Held-out scripted opponents (holdout.py, each with its own seeded RNG) through the opponent_agent hook."""
    from selfplay.holdout import HOLDOUT, build_holdout

    h, st = _H(), _Stats()
    env = _env(EnvConfig(round_seconds=60.0, learner_side="a"))
    for k, name in enumerate(sorted(HOLDOUT)):
        _rollout(env, h, st, n_resets=2, max_steps=300, act_seed=20 + k, first_seed=20 + k,
                 options_fn=lambda i, name=name, k=k: {"opponent_agent": build_holdout(name, seed=30 + 10 * k + i),
                                                       "opponent_name": name})
    return st.summary(h)


# ---- NumpyPolicy / actions / deployment wrappers
def sc_i_numpy_policy() -> Dict[str, Any]:
    """(i) NumpyPolicy: logits, argmax and sampled actions; save -> load round trip; .npz key list."""
    h = _H()
    rt_ok = True
    keys_all: Dict[str, List[str]] = {}
    for activation, seed in (("tanh", 41), ("relu", 42)):
        pol = make_policy(seed, hidden=(24, 16), activation=activation)
        obs = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(64, OBS_DIM)).astype(np.float32)

        def outputs(p: NumpyPolicy) -> _H:
            o = _H()
            for lg in p.logits(obs):  # batched
                o.arr(lg)
            for row in obs:
                o.arr(np.concatenate(p.logits(row)))
            for row in obs:
                o.arr(p.act(row, deterministic=True))
            r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
            for row in obs:
                o.arr(p.act(row, deterministic=False, rng=r1))
            o.arr(p.act(obs, deterministic=True))  # batched argmax shape path
            o.arr(np.asarray(r2.random(3)))
            return o

        before = outputs(pol)
        h.text(f"{activation}|{before.hex()}")
        with _workdir("i_policy") as d:
            path = d / "p.npz"
            pol.save(path)
            with np.load(path, allow_pickle=False) as z:
                keys = sorted(z.files)
                for k in keys:
                    h.text(f"{k}|{z[k].dtype.str}|{z[k].shape}")
            keys_all[activation] = keys
            h.text(json.dumps(keys))
            pol2 = NumpyPolicy.load(path)
            pol3 = load_policy(path)
        after, after3 = outputs(pol2), outputs(pol3)
        rt_ok = rt_ok and before.hex() == after.hex() == after3.hex()
        h.text(f"roundtrip|{after.hex()}")
        for p in (pol2.weights, pol2.biases):
            for a in p:
                h.arr(a)
        h.arr(pol2.act_w)
        h.arr(pol2.act_b)
        h.text(f"{pol2.activation}|{pol2.nvec}")
    return {"sha256": h.hex(), "roundtrip_identical": rt_ok, "npz_keys": keys_all}


def sc_j_actions() -> Dict[str, Any]:
    """(j) bins_to_semantic / semantic_to_surfaces / semantic_to_bins: 21 values per axis + fixed random combos."""
    h = _H()
    combos = []
    for axis in range(4):
        for v in range(N_BINS):
            b = [CENTER, CENTER, CENTER, 14]
            b[axis] = v
            combos.append(b)
    for axis in range(4):  # each axis swept with the other three at an off-centre fixed value
        for v in range(N_BINS):
            b = [3, 17, 6, 5]
            b[axis] = v
            combos.append(b)
    combos += np.random.default_rng(51).integers(0, N_BINS, size=(3000, 4)).tolist()
    n = len(combos)
    for curve in (1.5, 1.0, 2.0):
        sem = np.array([bins_to_semantic(b, curve) for b in combos], dtype=np.float64)
        h.arr(sem)
        h.arr(np.array([semantic_to_surfaces(*s) for s in sem], dtype=np.float64))
        h.arr(np.array([bins_to_surfaces(b, curve) for b in combos], dtype=np.float64))
        h.arr(np.array([semantic_to_bins(*s, curve=curve) for s in sem]))
    h.arr(np.array([bins_to_semantic(np.asarray(b, dtype=np.int64)) for b in combos], dtype=np.float64))  # ndarray input
    return {"sha256": h.hex(), "combos": n, "curves": 3}


def _icd_stream(n: int = 360):
    """A fixed stream of 26-value ICD obs: a real 60 Hz DualSim flight, with two fixed overwritten stretches
    (low and sinking; inverted) so the ground guard fires."""
    from arena.config import ArenaConfig
    from arena.sim import DualSim
    from selfplay.env import make_init_infos

    cfg = ArenaConfig(opening_preset="host_1008")
    sim = DualSim(cfg)
    pa, pb = sim.reset(seed=21)
    ia, _ = make_init_infos(sim, cfg, pa, pb)
    cmd = np.array([0.0, 0.0, 0.0, 0.7])
    stream = []
    for t in range(n):
        o = np.array(sim.icd_obs("a"), dtype=np.float64)
        if 180 <= t < 260:
            o[2], o[8] = 250.0, 80.0  # ~76 m and sinking at ~24 m/s
        if 220 <= t < 260:
            o[3] = 120.0  # inverted
        stream.append(o)
        sim.step(cmd, cmd)
    return stream, ia


def _agent_sc(builders: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
    h = _H()
    stream, ia = _icd_stream()
    guard_ticks = {}
    for name, build in builders.items():
        agent = build()
        agent.reset(0, ia)
        for o in stream:
            h.arr(agent.act(o.copy()))
        h.text(name)
        if isinstance(agent, GuardedAgent):
            guard_ticks[name] = agent.guard_ticks
    out: Dict[str, Any] = {"sha256": h.hex(), "ticks": len(stream), "agents": list(builders)}
    if guard_ticks:
        out["guard_ticks"] = guard_ticks
    return out


def sc_k_policy_agent() -> Dict[str, Any]:
    """(k) PolicyAgent (deploy wrapper without guard) on the fixed 26-value stream."""
    pol = make_policy(61)
    return _agent_sc({
        "det": lambda: PolicyAgent(pol),
        "stoch_seed9": lambda: PolicyAgent(pol, deterministic=False, seed=9),
        "curve1_round120": lambda: PolicyAgent(pol, round_seconds=120.0, action_curve=1.0, proxy_cone_deg=8.0),
    })


def sc_k_policy_agent_guarded() -> Dict[str, Any]:
    """(k) GuardedAgent(PolicyAgent) on the same stream (default and non-default GuardConfig)."""
    pol = make_policy(61)
    return _agent_sc({
        "guarded_det": lambda: GuardedAgent(PolicyAgent(pol)),
        "guarded_stoch_seed9": lambda: GuardedAgent(PolicyAgent(pol, deterministic=False, seed=9)),
        "guarded_floor120_look4": lambda: GuardedAgent(PolicyAgent(pol), GuardConfig(floor_m=120.0, look_ahead_s=4.0)),
    })


# ---- (l) short training through the official entry point
TRAIN_ARGS = ["--n-envs", "2", "--n-steps", "256", "--total-steps", "1024", "--batch-size", "256", "--n-epochs", "2",
              "--net", "64,64", "--device", "cpu", "--torch-threads", "1", "--seed", "0",
              "--snapshot-every", "256", "--save-every", "512", "--round-seconds", "20",
              "--opp-mix", SPV5_MIX, "--w-pursuit", "0.02", "--w-pos-dense", "0.1",
              "--pursuit-anneal-steps", "30000000", "--enemy-crash-win-scale", "0", "--guard"]


def _hash_npz_dir(h: _H, d: Path) -> int:
    n = 0
    for p in sorted(d.glob("*.npz")):
        h.text(p.name)
        with np.load(p, allow_pickle=False) as z:
            for k in sorted(z.files):
                h.text(k)
                h.arr(z[k])
        n += 1
    return n


def sc_l_train_short() -> Dict[str, Any]:
    """(l) selfplay/train.py end to end (SubprocVecEnv x2, PPO, callback): final policy parameters, episodes.csv
    bytes, pool snapshots. NOT hashed (wall clock / run-specific): logs/ (fps, time), throughput_sNN.json
    (seconds), config.json (run name, absolute pool path), checkpoints/*.zip bytes (zip metadata)."""
    run_rel = f"sp-v6-p0/golden_tmp/train_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    run_dir = REPO / "selfplay" / "out" / run_rel
    cmd = [sys.executable, "-B", str(HERE / "train.py"), "--run", run_rel, *TRAIN_ARGS]
    keep = os.environ.get("REGRESS_KEEP_TRAIN_RUN") == "1"
    try:
        proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=170)
        if proc.returncode != 0:
            raise RuntimeError(f"train.py failed ({proc.returncode}): {(proc.stdout + proc.stderr)[-1500:]}")
        h = _H()
        import torch
        from stable_baselines3 import PPO

        model = PPO.load(str(run_dir / "checkpoints" / "latest.zip"), device="cpu")
        sd = model.policy.state_dict()
        for k in sorted(sd):
            t = sd[k].detach().cpu().contiguous()
            h.text(f"{k}|{t.dtype}|{tuple(t.shape)}")
            h.arr(t.numpy())
        h.text(f"num_timesteps|{model.num_timesteps}")
        raw = (run_dir / "episodes.csv").read_bytes()
        h._put(b"C", raw)
        rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
        n_snap = _hash_npz_dir(h, run_dir / "pool")
        del torch
        return {"sha256": h.hex(), "episodes_csv_rows": len(rows), "episodes_csv_bytes": len(raw),
                "pool_snapshots": n_snap, "num_timesteps": int(model.num_timesteps),
                "opponents": dict(sorted(collections.Counter(r["opponent"] for r in rows).items()))}
    finally:
        if not keep:
            shutil.rmtree(run_dir, ignore_errors=True)


SCENARIOS: Dict[str, Callable[[], Dict[str, Any]]] = {  # module globals keep definition order
    n[3:]: fn for n, fn in list(globals().items()) if n.startswith("sc_") and callable(fn)
}


def compute_golden(names: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Run the scenarios (all, or the named ones) and return {name: {"sha256": ..., summary...}}."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in (names if names is not None else list(SCENARIOS)):
        if name not in SCENARIOS:
            raise KeyError(f"unknown scenario {name!r}; known: {list(SCENARIOS)}")
        t0 = time.perf_counter()
        out[name] = SCENARIOS[name]()
        print(f"  [{time.perf_counter() - t0:6.1f}s] {name}", file=sys.stderr, flush=True)
    return out


def source_hashes() -> Dict[str, str]:
    return {f"{n}.py": hashlib.sha256((HERE / f"{n}.py").read_bytes()).hexdigest() for n in SOURCES}


def _meta() -> Dict[str, Any]:
    import gymnasium
    import stable_baselines3
    import torch

    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__,
            "selfplay_sources_sha256": source_hashes(),
            "note": "2026-11-11, recorded with the pre-P0-a code. Do not re-record to make a test pass."}


def compare(golden: Dict[str, Dict[str, Any]], now: Dict[str, Dict[str, Any]], only: Optional[List[str]] = None) -> List[str]:
    names = only if only is not None else sorted(set(golden) | set(now))
    diff = []
    for n in names:
        if n not in golden or n not in now or golden[n] != now[n]:
            diff.append(n)
    return diff


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", metavar="PATH", help="compute every scenario and write the golden JSON")
    g.add_argument("--check", metavar="PATH", help="compute and compare with an existing golden JSON")
    g.add_argument("--list", action="store_true", help="list scenario names")
    ap.add_argument("--only", default="", help="--check only: comma-separated scenario names")
    args = ap.parse_args(argv)
    import selfplay.env as _env_mod

    print("selfplay.env:", _env_mod.__file__, file=sys.stderr)
    if args.list:
        print("\n".join(SCENARIOS))
        return 0
    if args.write:
        res = compute_golden()
        doc = {"_meta": _meta(), "scenarios": res}
        Path(args.write).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {len(res)} scenarios -> {args.write}")
        return 0
    golden = json.loads(Path(args.check).read_text(encoding="utf-8"))["scenarios"]
    only = [s for s in args.only.split(",") if s] or None
    now = compute_golden(only)
    diff = compare(golden, now, only)
    for n in (only or sorted(set(golden) | set(now))):
        print(("DIFF " if n in diff else "SAME ") + n)
    print(f"{len(diff)} different of {len(only or set(golden) | set(now))}")
    if diff:
        for n in diff:
            if n in golden and n in now:
                keys = sorted(k for k in set(golden[n]) | set(now[n]) if golden[n].get(k) != now[n].get(k))
                print(f"  {n}: fields differing: {keys}")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
