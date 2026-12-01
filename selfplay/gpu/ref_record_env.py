"""6c-2 B: CPU baseline of SelfPlayEnv's per-decision reward and of the scripted opponents.

    .venv/Scripts/python.exe tools/safe_run.py --mem-gb 8 --job-mem-gb 30 --timeout 3000 --label 6c2b-ref -- \
        .venv/Scripts/python.exe -B selfplay/gpu/ref_record_env.py --out selfplay/out/gpu/ref/env --workers 12

Plays fixed rounds of ``selfplay.env.SelfPlayEnv`` (unmodified; the P0-b training config read from
``selfplay/out/sp-v6-p0/p0b/armN_s0/config.json``) on the CPU and records, per 10 Hz decision step:

* the learner's observation and action (argmax of the fixed snapshot ``armN_s0`` 50M),
* the step reward and its nine parts (``REWARD_PART_NAMES``), done, the number of physics ticks,
* both aircraft's referee-frame states (``env._states``) and the referee accumulators the reward reads,
  the shaping potential ``env._phi``,
* for the scripted opponents, one physics tick per step (tick ``k % 6`` of step ``k``): the opponent's ICD
  obs, its command, its internal state before / after that tick, and branch flags; plus a hash of the
  opponent's commands over all ticks of the step.

Opponents: ``straight``, ``a150``, ``dive_low`` (selfplay/opponents.py) and the frozen snapshot
``selfplay/out/sp-v5/pool/snap_000050000000.npz`` (argmax, through the env's own "frozen" opponent kind),
``--n-per-kind`` rounds each; the learner seat alternates a / b.  The pursuit-scale curriculum
(``SelfPlayEnv.set_progress``) is driven per round in one of four stages: 0, 15M, 45M global steps, or a
ramp 29.99M + 16 / step that crosses the 30M end of the anneal inside the round.

Nothing here changes the env: per-step reward parts are captured exactly by a dict whose values report
every ``+=`` / ``-=`` increment (see ``_PartLog``); the opponent is observed through a wrapper around the
env's own opponent object.  Output: one ``<kind>.npz`` per opponent kind (episodes concatenated, offsets
in ``ep_start``) plus ``meta.json`` (per-episode outcome dicts, config, sha256 of every array file).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from selfplay.config import REWARD_PART_NAMES, OpponentMix, env_config_from_dict  # noqa: E402

CONFIG_JSON = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/config.json"
LEARNER_NPZ = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/pool/snap_000050000000.npz"
SNAP_OPP_NPZ = REPO / "selfplay/out/sp-v5/pool/snap_000050000000.npz"
KINDS = ("straight", "a150", "dive_low", "snap")
STAGES = ("p0", "p15M", "p45M", "ramp30M")
SEED_BASE = 61402000

# aircraft state columns (env._states[s]): referee frame, origin = seat a's current lat/lon
ST_COLS = ("pn", "pe", "pd", "vn", "ve", "vd", "psi", "theta", "alt_m", "g")
# referee accumulators read by the reward
ACC_COLS = ("t", "t_att_a", "t_att_b", "t_g_a", "t_g_b", "sp_a", "sp_b")
# opponent internal state columns per kind
OPP_STATE_COLS = {
    "straight": ("prev_roll_err", "prev_pitch_err", "prev_speed_err"),
    "a150": ("ground_active", "merge_active", "merge_side", "extend_ticks", "gi_tick_count", "has_last",
             "last_t", "last_vn", "last_ve", "last_vd", "acc_n", "acc_e", "acc_d"),
    "dive_low": (),
}
# a150 branch flags (bit -> tag of BfmV1 core .mode / SafetyWrapper.stats increment)
A150_MODE_BITS = (("merge_break", 0), ("fine", 1), ("coarse", 2), ("lag_range", 3), (":extend", 4),
                  ("alt_no_dive", 5), ("alt_hard_climb", 6), ("gated_gi_v33", 7))
A150_STAT_BITS = (("ground", 8), ("g_limit", 9), ("speed_floor", 10), ("speed_floor_yield", 11))


def progress_at(stage: str, k: int) -> float:
    """Global env-step count pushed into the env before decision step k of a round."""
    if stage == "p0":
        return 0.0
    if stage == "p15M":
        return 15_000_000.0
    if stage == "p45M":
        return 45_000_000.0
    if stage == "ramp30M":
        return 29_990_000.0 + 16.0 * k
    raise ValueError(stage)


def episode_plan(n_per_kind: int) -> List[Dict[str, Any]]:
    out = []
    for ki, kind in enumerate(KINDS):
        for i in range(n_per_kind):
            out.append({"index": len(out), "kind": kind, "i": i, "seed": SEED_BASE + 1000 * ki + i,
                        "learner_side": "ab"[i % 2], "stage": STAGES[(i // 2) % len(STAGES)]})
    return out


def parse_reward_override(spec: str) -> Dict[str, float]:
    """'w_prox=0.5,prox_m=400' -> {name: float} (RewardConfig fields only)."""
    from selfplay.config import RewardConfig
    names = {f.name for f in dataclasses.fields(RewardConfig)}
    out = {}
    for item in [x for x in (spec or "").split(",") if x.strip()]:
        k, v = item.split("=", 1)
        if k.strip() not in names:
            raise ValueError(f"unknown RewardConfig field {k!r}")
        out[k.strip()] = float(v)
    return out


def load_env_config(kind: str, reward_override: str = ""):
    d = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    cfg = env_config_from_dict(d["env"])
    a = d["args"]
    rc = cfg.reward
    # the P0-b command line of BRIEF-6c2 B.2, checked against the config the run itself wrote
    assert (a["w_pursuit"], a["w_pos_dense"], a["pursuit_anneal_steps"], a["enemy_crash_win_scale"]) == \
        (0.02, 0.1, 30_000_000.0, 0.5), a
    assert (rc.w_pursuit, rc.w_pos_dense, rc.pursuit_anneal_steps, rc.enemy_crash_win_scale) == \
        (0.02, 0.1, 30_000_000.0, 0.5)
    assert cfg.guard and cfg.guard_floor_m == 100.0 and cfg.guard_look_ahead_s == 5.0
    assert cfg.throttle_levels == 3 and cfg.log_reward_parts and cfg.round_seconds == 300.0
    assert cfg.opening_preset == "host_1008" and not cfg.opening_mix
    if reward_override:
        # reward-only change (the reward is pure bookkeeping: observations, actions and the round are unchanged)
        cfg = dataclasses.replace(cfg, reward=dataclasses.replace(cfg.reward, **parse_reward_override(reward_override)))
    if kind == "snap":
        # the env's own fixed-snapshot opponent kind: label "frozen:<stem>", always argmax (env.py:141-145, 195)
        cfg = dataclasses.replace(cfg, opponents=OpponentMix(selfplay=0.0, straight=0.0, a150=0.0, dive_low=0.0,
                                                             korea=0.0, frozen=1.0),
                                  frozen_path=str(SNAP_OPP_NPZ))
    return cfg


# ------------------------------------------------------------------ exact per-step reward parts
class _PartLog(dict):
    """REWARD_PART_NAMES -> running sum, as env.py keeps it; ``inc`` gets this step's increment of every
    part that env.step touched (``rp[k] += x`` -> x, ``rp[k] -= x`` -> -x), read off the operand itself,
    so it is exact (a difference of running sums would not be)."""

    def __init__(self, base: Dict[str, float]):
        super().__init__(base)
        self.inc: Dict[str, float] = {}

    def __getitem__(self, k):
        return _Probe(dict.__getitem__(self, k), self, k)


class _Probe(float):
    def __new__(cls, v, log: _PartLog, k: str):
        o = float.__new__(cls, v)
        o._log, o._k = log, k
        return o

    def _note(self, x: float) -> None:
        assert self._k not in self._log.inc, f"reward part {self._k} touched twice in one step"
        self._log.inc[self._k] = float(x)

    def __add__(self, x):
        self._note(x)
        return float.__add__(float(self), x)

    def __sub__(self, x):
        self._note(-x)
        return float.__sub__(float(self), x)


# ------------------------------------------------------------------ opponent observation
def opp_state(kind: str, agent) -> List[float]:
    if kind == "straight":
        return [agent._prev_roll_error, agent._prev_pitch_error, agent._prev_speed_error]
    if kind == "a150":
        core, st = agent._core, agent._core._state
        pr = st["gi_predictor"]
        has = pr.last_t is not None
        lv = pr.last_vel_ned if has else np.zeros(3)
        return [float(agent._wrapper._ground_active), float(st["merge_active"]), float(st["merge_side"]),
                float(st["extend_ticks"]), float(st["gi_tick_count"]), float(has), float(pr.last_t if has else 0.0),
                float(lv[0]), float(lv[1]), float(lv[2]),
                float(pr.accel_ned[0]), float(pr.accel_ned[1]), float(pr.accel_ned[2])]
    return []


class OppRecorder:
    """Wraps the env's scripted opponent (env.opp_agent): every act() is passed through unchanged; the call
    with index ``sample_j`` inside the current step is recorded in full."""

    def __init__(self, inner, kind: str):
        self.inner, self.kind = inner, kind
        self.begin_step(-1)

    def begin_step(self, sample_j: int) -> None:
        self.sample_j, self.j, self.cmds, self.rec = sample_j, 0, [], None

    def reset(self, side, init):  # never called (the env resets the inner agent before we wrap it)
        raise AssertionError("OppRecorder.reset")

    def act(self, obs):
        k = self.kind
        if self.j == self.sample_j:
            s0 = opp_state(k, self.inner)
            st0 = dict(self.inner.stats) if k == "a150" else None
        cmd = self.inner.act(obs)
        if self.j == self.sample_j:
            flags = 0
            if k == "a150":
                mode = self.inner.mode
                for tag, bit in A150_MODE_BITS:
                    if tag in mode.split("+") or (tag == ":extend" and ":extend" in mode):
                        flags |= 1 << bit
                for name, bit in A150_STAT_BITS:
                    if self.inner.stats[name] != st0[name]:
                        flags |= 1 << bit
            self.rec = {"icd": np.array(obs, dtype=np.float64), "cmd": np.array(cmd, dtype=np.float64),
                        "s0": s0, "s1": opp_state(k, self.inner), "flags": flags}
        self.cmds.append(np.asarray(cmd, dtype=np.float64))
        self.j += 1
        return cmd


class PolicyRecorder:
    """Wraps the env's snapshot opponent (env.opp_policy) to record its bins."""

    def __init__(self, inner):
        self.inner = inner
        self.throttle_levels = inner.throttle_levels
        self.last = None

    def act(self, obs, deterministic=True, rng=None):
        self.last = self.inner.act(obs, deterministic=deterministic, rng=rng)
        return self.last


def cmd_hash(cmds: List[np.ndarray]) -> int:
    """64-bit hash of a step's opponent commands (all ticks, float64 little-endian, in order)."""
    b = b"".join(np.ascontiguousarray(c, dtype="<f8").tobytes() for c in cmds)
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def _state_row(st) -> List[float]:
    return [float(st.pos_ned_m[0]), float(st.pos_ned_m[1]), float(st.pos_ned_m[2]),
            float(st.vel_ned_mps[0]), float(st.vel_ned_mps[1]), float(st.vel_ned_mps[2]),
            float(st.psi_deg), float(st.theta_deg), float(st.alt_m), float(st.g)]


def _acc_row(ref) -> List[float]:
    return [ref.t, ref._t_att["a"], ref._t_att["b"], ref._t_g["a"], ref._t_g["b"],
            ref._sum_p_dt["a"], ref._sum_p_dt["b"]]


# ------------------------------------------------------------------ one round
_ENVS: Dict[str, Any] = {}
_POL = None


def _env(kind: str, reward_override: str = ""):
    from selfplay.env import SelfPlayEnv
    key = (kind, reward_override)
    if key not in _ENVS:
        _ENVS[key] = SelfPlayEnv(load_env_config(kind, reward_override))
    return _ENVS[key]


def play(ep: Dict[str, Any]) -> Dict[str, Any]:
    global _POL
    from selfplay.policy import NumpyPolicy
    if _POL is None:
        _POL = NumpyPolicy.load(LEARNER_NPZ)
    kind = ep["kind"]
    env = _env(kind, ep.get("reward_override", ""))
    opts = {"learner_side": ep["learner_side"]}
    if kind != "snap":
        opts["opponent"] = kind
    obs, info = env.reset(seed=ep["seed"], options=opts)
    if kind == "snap":
        assert env.opp_kind == f"frozen:{SNAP_OPP_NPZ.stem}" and env._opp_argmax, env.opp_kind
        env.opp_policy = PolicyRecorder(env.opp_policy)
    else:
        assert env.opp_kind == kind and env.opp_agent is not None
        env.opp_agent = OppRecorder(env.opp_agent, kind)
    rp = _PartLog(env._rp)
    env._rp = rp
    init = {}
    inner = env.opp_agent.inner if kind != "snap" else None
    if kind == "straight":
        init = {"target_alt_ft": inner._target_alt_ft, "target_speed_kts": inner._target_speed_kts, "dt": inner._dt}
    elif kind == "dive_low":
        init = {"target_alt_m": inner.target_alt_m}
    S = [[_state_row(env._states["a"]), _state_row(env._states["b"])]]
    A = [_acc_row(env.ref)]
    PHI = [env._phi]
    rows: Dict[str, list] = {k: [] for k in ("obs", "bins", "prog", "reward", "parts", "n_ticks", "done",
                                              "opp_j", "opp_icd", "opp_cmd", "opp_s0", "opp_s1", "opp_flags",
                                              "cmd_hash", "e_bins")}
    nS = len(OPP_STATE_COLS.get(kind, ()))
    k = 0
    done = False
    outcome = None
    while not done:
        p = progress_at(ep["stage"], k)
        env.set_progress(p)
        bins = _POL.act(obs, deterministic=True)
        sample_j = k % 6
        if kind != "snap":
            env.opp_agent.begin_step(sample_j)
        rp.inc = {}
        nt_before = env.ref.t
        obs2, r, term, trunc, info = env.step(bins)
        done = bool(term or trunc)
        n_ticks = int(round((env.ref.t - nt_before) * 60.0))
        rows["obs"].append(np.asarray(obs, dtype=np.float32))
        rows["bins"].append(np.asarray(bins, dtype=np.int8))
        rows["prog"].append(p)
        rows["reward"].append(float(r))
        rows["parts"].append([rp.inc.get(n, 0.0) for n in REWARD_PART_NAMES])
        rows["n_ticks"].append(n_ticks)
        rows["done"].append(done)
        if kind != "snap":
            rec = env.opp_agent.rec
            rows["opp_j"].append(sample_j if rec is not None else -1)
            rows["opp_icd"].append(rec["icd"] if rec is not None else np.full(26, np.nan))
            rows["opp_cmd"].append(rec["cmd"] if rec is not None else np.full(4, np.nan))
            rows["opp_s0"].append(rec["s0"] if rec is not None else [np.nan] * nS)
            rows["opp_s1"].append(rec["s1"] if rec is not None else [np.nan] * nS)
            rows["opp_flags"].append(rec["flags"] if rec is not None else 0)
            rows["cmd_hash"].append(cmd_hash(env.opp_agent.cmds))
            assert len(env.opp_agent.cmds) == n_ticks
        else:
            rows["e_bins"].append(np.asarray(env.opp_policy.last, dtype=np.int8))
        S.append([_state_row(env._states["a"]), _state_row(env._states["b"])])
        A.append(_acc_row(env.ref))
        PHI.append(env._phi)
        obs = obs2
        k += 1
        if done:
            outcome = {kk: (float(v) if isinstance(v, float) else v) for kk, v in info["outcome"].items()}
    T = k
    arr = {
        "obs": np.stack(rows["obs"]), "bins": np.stack(rows["bins"]), "prog": np.asarray(rows["prog"]),
        "reward": np.asarray(rows["reward"]), "parts": np.asarray(rows["parts"], dtype=np.float64),
        "n_ticks": np.asarray(rows["n_ticks"], dtype=np.int8), "done": np.asarray(rows["done"]),
        "st": np.asarray(S, dtype=np.float64), "acc": np.asarray(A, dtype=np.float64),
        "phi": np.asarray(PHI, dtype=np.float64),
    }
    if kind != "snap":
        arr.update({"opp_j": np.asarray(rows["opp_j"], dtype=np.int8), "opp_icd": np.stack(rows["opp_icd"]),
                    "opp_cmd": np.stack(rows["opp_cmd"]),
                    "opp_s0": np.asarray(rows["opp_s0"], dtype=np.float64).reshape(T, nS),
                    "opp_s1": np.asarray(rows["opp_s1"], dtype=np.float64).reshape(T, nS),
                    "opp_flags": np.asarray(rows["opp_flags"], dtype=np.int32),
                    "cmd_hash": np.asarray(rows["cmd_hash"], dtype=np.uint64)})
    else:
        arr["e_bins"] = np.stack(rows["e_bins"])
    meta = dict(ep, T=T, sim_seed=int(env.sim_seed), learner_seat=env.L, opp_kind=env.opp_kind, init=init,
                outcome=outcome)
    return {"meta": meta, "arr": arr}


# ------------------------------------------------------------------ reading
DEFAULT_OUT = REPO / "selfplay/out/gpu/ref/env"


def load_ref(out_dir=DEFAULT_OUT, kinds=KINDS):
    """-> (meta, {kind: {array name: np.ndarray}}, {kind: [episode meta, ...]}) of a recording."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    arrs, eps = {}, {}
    for k in kinds:
        with np.load(out_dir / f"{k}.npz") as z:
            arrs[k] = {n: z[n] for n in z.files}
        eps[k] = [e for e in meta["episodes"] if e["kind"] == k]
        assert len(eps[k]) == len(arrs[k]["ep_T"]) and all(e["T"] == t for e, t in zip(eps[k], arrs[k]["ep_T"]))
    return meta, arrs, eps


# ------------------------------------------------------------------ main
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def array_digest(arrs: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrs):
        a = np.ascontiguousarray(arrs[k])
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-per-kind", type=int, default=40)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--reward-override", default="",
                    help="RewardConfig changes, e.g. 'w_prox=0.5,w_alt=0.3' (reward only; rounds are unchanged)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = [k for k in a.kinds.split(",") if k]
    parse_reward_override(a.reward_override)
    plan = [dict(e, reward_override=a.reward_override) for e in episode_plan(a.n_per_kind) if e["kind"] in kinds]
    t0 = time.time()
    res: List[Optional[Dict[str, Any]]] = [None] * len(plan)
    pos = {e["index"]: i for i, e in enumerate(plan)}
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for r in pool.imap_unordered(play, plan, chunksize=1):
            res[pos[r["meta"]["index"]]] = r
    wall = time.time() - t0
    metas, files = [], {}
    for kind in kinds:
        eps = [r for r in res if r["meta"]["kind"] == kind]
        keys = eps[0]["arr"].keys()
        cat = {k: np.concatenate([e["arr"][k] for e in eps]) for k in keys}
        T = np.asarray([e["meta"]["T"] for e in eps], dtype=np.int64)
        cat["ep_T"] = T
        cat["ep_start"] = np.concatenate([[0], np.cumsum(T)[:-1]])      # into the per-step arrays
        cat["ep_start1"] = cat["ep_start"] + np.arange(len(T))           # into st / acc / phi (T + 1 rows each)
        p = out / f"{kind}.npz"
        np.savez_compressed(p, **cat)
        files[kind] = {"file": p.name, "bytes": p.stat().st_size, "arrays_sha256": array_digest(cat),
                       "episodes": len(eps), "steps": int(T.sum())}
        metas += [e["meta"] for e in eps]
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": wall, "workers": a.workers,
            "reward_override": a.reward_override,
            "config_json": str(CONFIG_JSON.relative_to(REPO)), "learner": str(LEARNER_NPZ.relative_to(REPO)),
            "snap_opponent": str(SNAP_OPP_NPZ.relative_to(REPO)), "reward_parts": list(REWARD_PART_NAMES),
            "st_cols": list(ST_COLS), "acc_cols": list(ACC_COLS),
            "opp_state_cols": {k: list(v) for k, v in OPP_STATE_COLS.items()},
            "a150_flag_bits": dict(A150_MODE_BITS + A150_STAT_BITS), "files": files, "episodes": metas}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({"wall_s": round(wall, 1), "files": files}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
