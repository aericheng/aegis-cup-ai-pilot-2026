"""6c-3: extra CPU baseline for the training env -- a *stochastic* snapshot opponent (selfplay/env.py:329).

    .venv/Scripts/python.exe tools/safe_run.py --mem-gb 8 --job-mem-gb 30 --timeout 3000 --label 6c3-ref -- \
        .venv/Scripts/python.exe -B selfplay/gpu/ref_record_env_train.py --out selfplay/out/gpu/ref/env_train --workers 12

Same recording as ``selfplay/gpu/ref_record_env.py`` (unmodified ``SelfPlayEnv``, the P0-b config of
``armN_s0``, the learner = argmax of armN_s0 50M, four pursuit-anneal stages), with one opponent kind more:
``snapstoch`` = a snapshot of armN_s0's own pool (``SNAP_STOCH_NPZ``) forced through the env's ``.npz``
opponent path, label ``snap:<stem>``, which ``SelfPlayEnv.step`` plays *stochastically* (``snapshot_stochastic``
is True in that config; env.py:329: ``NumpyPolicy.act(o, deterministic=False, rng=env._rng)``).

Per decision step, besides everything ``ref_record_env.play`` keeps for a snapshot opponent, it records the
opponent's observation (``e_obs``, the 44 float32 features the env fed it) and the four uniforms
``numpy.random.Generator.choice`` drew for the four action axes (``e_u``): the generator state is copied
just before the call and replayed afterwards with ``random()``; the replayed generator must end in the same
state as the env's (asserted), which also shows that ``choice`` drew exactly one double per axis.
The env itself is not changed; the opponent object is wrapped, its ``act`` passes everything through.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from selfplay.config import REWARD_PART_NAMES  # noqa: E402
from selfplay.gpu import ref_record_env as RR  # noqa: E402

SNAP_STOCH_NPZ = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/pool/snap_000030000000.npz"
KIND = "snapstoch"
KIND_INDEX = 4                      # seeds SEED_BASE + 1000 * 4 + i (ref_record_env uses 0..3)
DEFAULT_OUT = REPO / "selfplay/out/gpu/ref/env_train"


class StochRecorder:
    """Wraps env.opp_policy (a NumpyPolicy): records the obs, the bins and the uniforms of every act()."""

    def __init__(self, inner):
        self.inner = inner
        self.throttle_levels = inner.throttle_levels
        self.last = self.obs = self.u = None
        self.n_det = 0

    def act(self, obs, deterministic=True, rng=None):
        if deterministic:          # never expected here (asserted by the caller)
            self.n_det += 1
            self.last = self.inner.act(obs, deterministic=True, rng=rng)
            self.obs, self.u = np.asarray(obs, dtype=np.float32), np.full(4, np.nan)
            return self.last
        st = rng.bit_generator.state
        self.last = self.inner.act(obs, deterministic=False, rng=rng)
        g2 = np.random.Generator(type(rng.bit_generator)())
        g2.bit_generator.state = st
        u = np.array([g2.random() for _ in range(len(self.last))])
        assert g2.bit_generator.state == rng.bit_generator.state, "choice() did not draw one double per axis"
        self.obs, self.u = np.asarray(obs, dtype=np.float32), u
        return self.last


def play_stoch(ep: Dict[str, Any]) -> Dict[str, Any]:
    from selfplay.policy import NumpyPolicy
    if RR._POL is None:
        RR._POL = NumpyPolicy.load(RR.LEARNER_NPZ)
    pol = RR._POL
    env = RR._env("straight")                     # the unchanged P0-b config (the opponent is forced below)
    assert env.cfg.opponents.snapshot_stochastic
    obs, info = env.reset(seed=ep["seed"], options={"learner_side": ep["learner_side"],
                                                   "opponent": str(SNAP_STOCH_NPZ)})
    assert env.opp_kind == f"snap:{SNAP_STOCH_NPZ.stem}" and not env._opp_argmax, env.opp_kind
    env.opp_policy = StochRecorder(env.opp_policy)
    rp = RR._PartLog(env._rp)
    env._rp = rp
    S = [[RR._state_row(env._states["a"]), RR._state_row(env._states["b"])]]
    A = [RR._acc_row(env.ref)]
    PHI = [env._phi]
    rows: Dict[str, list] = {k: [] for k in ("obs", "bins", "prog", "reward", "parts", "n_ticks", "done",
                                              "e_bins", "e_obs", "e_u")}
    k, done, outcome = 0, False, None
    while not done:
        p = RR.progress_at(ep["stage"], k)
        env.set_progress(p)
        bins = pol.act(obs, deterministic=True)
        rp.inc = {}
        nt_before = env.ref.t
        obs2, r, term, trunc, info = env.step(bins)
        done = bool(term or trunc)
        rows["obs"].append(np.asarray(obs, dtype=np.float32))
        rows["bins"].append(np.asarray(bins, dtype=np.int8))
        rows["prog"].append(p)
        rows["reward"].append(float(r))
        rows["parts"].append([rp.inc.get(n, 0.0) for n in REWARD_PART_NAMES])
        rows["n_ticks"].append(int(round((env.ref.t - nt_before) * 60.0)))
        rows["done"].append(done)
        rows["e_bins"].append(np.asarray(env.opp_policy.last, dtype=np.int8))
        rows["e_obs"].append(env.opp_policy.obs)
        rows["e_u"].append(env.opp_policy.u)
        S.append([RR._state_row(env._states["a"]), RR._state_row(env._states["b"])])
        A.append(RR._acc_row(env.ref))
        PHI.append(env._phi)
        obs = obs2
        k += 1
        if done:
            outcome = {kk: (float(v) if isinstance(v, float) else v) for kk, v in info["outcome"].items()}
    assert env.opp_policy.n_det == 0
    arr = {"obs": np.stack(rows["obs"]), "bins": np.stack(rows["bins"]), "prog": np.asarray(rows["prog"]),
           "reward": np.asarray(rows["reward"]), "parts": np.asarray(rows["parts"], dtype=np.float64),
           "n_ticks": np.asarray(rows["n_ticks"], dtype=np.int8), "done": np.asarray(rows["done"]),
           "st": np.asarray(S, dtype=np.float64), "acc": np.asarray(A, dtype=np.float64),
           "phi": np.asarray(PHI, dtype=np.float64), "e_bins": np.stack(rows["e_bins"]),
           "e_obs": np.stack(rows["e_obs"]), "e_u": np.stack(rows["e_u"])}
    meta = dict(ep, T=k, sim_seed=int(env.sim_seed), learner_seat=env.L, opp_kind=env.opp_kind, init={},
                outcome=outcome)
    return {"meta": meta, "arr": arr}


def episode_plan(n: int) -> List[Dict[str, Any]]:
    return [{"index": i, "kind": KIND, "i": i, "seed": RR.SEED_BASE + 1000 * KIND_INDEX + i,
             "learner_side": "ab"[i % 2], "stage": RR.STAGES[(i // 2) % len(RR.STAGES)]} for i in range(n)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = episode_plan(a.n)
    t0 = time.time()
    res: List[Optional[Dict[str, Any]]] = [None] * len(plan)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(play_stoch, plan, chunksize=1):
            res[r["meta"]["index"]] = r
    wall = time.time() - t0
    keys = res[0]["arr"].keys()
    cat = {k: np.concatenate([e["arr"][k] for e in res]) for k in keys}
    T = np.asarray([e["meta"]["T"] for e in res], dtype=np.int64)
    cat["ep_T"] = T
    cat["ep_start"] = np.concatenate([[0], np.cumsum(T)[:-1]])
    cat["ep_start1"] = cat["ep_start"] + np.arange(len(T))
    p = out / f"{KIND}.npz"
    np.savez_compressed(p, **cat)
    files = {KIND: {"file": p.name, "bytes": p.stat().st_size, "arrays_sha256": RR.array_digest(cat),
                    "episodes": len(res), "steps": int(T.sum())}}
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": wall, "workers": a.workers,
            "config_json": str(RR.CONFIG_JSON.relative_to(REPO)), "learner": str(RR.LEARNER_NPZ.relative_to(REPO)),
            "snap_opponent": str(SNAP_STOCH_NPZ.relative_to(REPO)), "reward_parts": list(REWARD_PART_NAMES),
            "st_cols": list(RR.ST_COLS), "acc_cols": list(RR.ACC_COLS), "files": files,
            "episodes": [r["meta"] for r in res]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({"wall_s": round(wall, 1), "files": files}, indent=1))
    return 0


def load_ref(out_dir=DEFAULT_OUT):
    """-> (meta, arrays, episode metas) of the snapstoch recording."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    with np.load(out_dir / f"{KIND}.npz") as z:
        arr = {n: z[n] for n in z.files}
    return meta, arr, meta["episodes"]


if __name__ == "__main__":
    raise SystemExit(main())
