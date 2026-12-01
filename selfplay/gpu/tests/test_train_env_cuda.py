"""6c-3: TrainEnv on CUDA (fast mode).

1. test_graph_equals_eager[timeout30s / crash]: the same TrainEnv run eagerly and as a replayed CUDA graph
   (same seed -> same random buffers, same learner bins), every state buffer compared bit for bit after every
   decision step.  Four opponent kinds mixed (OpponentMix of P0-b), a snapshot pool of mixed action spaces
   (8 armN_s0 snapshots, 3 throttle levels, + sp-v5 50M, 21 bins) sampled stochastically, a snapshot added
   in the middle of the run (no re-capture); 30 s rounds (every game ends by timeout and is reset >= 2 x), or
   guard off + the learner pushing over, 40 s rounds (rounds end by crashes in the middle of decision steps).
2. test_fast_cuda_vs_exact_cpu_10s: exact CPU vs fast CUDA from the same openings / opponents (identical
   random buffers), the same learner bins, 100 decision steps (10 s): the learner's observations (float64
   before the float32 cast, and the float32 obs) and rewards.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_train_env_cuda.py -q -s
Writes selfplay/out/gpu/port/train_env_parts/tests_cuda.json.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.gpu import ref_record_env as RR  # noqa: E402
from selfplay.gpu import train_env as TE  # noqa: E402
from selfplay.gpu.duel_batch import REASONS  # noqa: E402
from selfplay.gpu.duel_env import POOL_DIR, OpeningPool  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train_env import env_cfg, load_all, ref_pool  # noqa: E402

PARTS = REPO / "selfplay" / "out" / "gpu" / "port" / "train_env_parts"
SNAP_DIR = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/pool"
RESULTS = {}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed")


def _save():
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / "tests_cuda.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(RESULTS)
    p.write_text(json.dumps(old, indent=1), encoding="utf-8", newline="\n")


def _bit_diff(a, b) -> list:
    ba, bb = a.buffers(), b.buffers()
    assert list(ba) == list(bb)
    bad = []
    for k in ba:
        x, y = ba[k], bb[k]
        eq = torch.equal(x.view(torch.int64), y.view(torch.int64)) if x.dtype == torch.float64 else torch.equal(x, y)
        if not eq:
            bad.append(k)
    return bad


def _bins(gen, G, dev):
    b = torch.randint(0, 21, (G, 4), generator=gen)
    b[:, 3] %= 3
    return b.to(dev)


@cuda
@pytest.mark.parametrize("variant", ["timeout30s", "crash"])
def test_graph_equals_eager(variant):
    """timeout30s: random learner bins, guard on, 30 s rounds (every game resets >= 2 x by timeout).
    crash: guard off and the learner pushing over (pitch bin 0, roll bins 8-12), 40 s rounds -> rounds end by crashes
    (and whatever else happens) in the middle of decision steps, then are reset in the graph."""
    dev = "cuda"
    crash = variant == "crash"
    G, steps, add_at = 256, (600 if crash else 700), 300
    cfg = dataclasses.replace(env_cfg(), round_seconds=40.0 if crash else 30.0, guard=not crash)
    pool = OpeningPool.load(POOL_DIR / "pool_train_32768.npz")
    snaps = sorted(SNAP_DIR.glob("*.npz"))

    def mk():
        e = TE.TrainEnv(G, cfg, pool, device=dev, mode="fast", seed=5, snapshot_capacity=16)
        for s in snaps[:8]:
            e.add_snapshot(s)
        e.add_snapshot(RR.SNAP_OPP_NPZ)
        e.reset()
        return e

    A, B = mk(), mk()
    gen = torch.Generator().manual_seed(17)
    b0 = _bins(gen, G, dev)
    A.step(b0), B.step(b0)
    B.capture()
    first_bad, m = None, 0
    n_fin = torch.zeros(G, dtype=torch.long, device=dev)
    reasons, kinds = {}, np.zeros(4, dtype=np.int64)
    t0 = time.perf_counter()
    while m < steps:
        if m == add_at:
            for e in (A, B):
                e.add_snapshot(snaps[-1])
        b = _bins(gen, G, dev)
        if crash:
            b[:, 0] = 8 + b[:, 0] % 5
            b[:, 1] = 0
        A.step(b), B.step(b)
        m += 1
        d = A.step_done
        n_fin += d.long()
        for r in A.out["reason"][d].tolist():
            reasons[REASONS[r]] = reasons.get(REASONS[r], 0) + 1
        bad = _bit_diff(A, B)
        if bad:
            first_bad = {"step": m, "buffers": bad[:20]}
            break
    wall = time.perf_counter() - t0
    st = A.pfsp_stats()
    newest_used = int(((A.snap == len(A.snaps) - 1)).sum())
    RESULTS[f"graph_vs_eager_{variant}"] = {
        "G": G, "steps": m, "round_seconds": cfg.round_seconds, "guard": cfg.guard, "buffers": len(A.buffers()), "first_bad": first_bad,
        "min_finished_per_game": int(n_fin.min()), "mean_finished_per_game": float(n_fin.float().mean()),
        "n_finished": int(A.n_finished), "end_reasons": reasons, "resets_by_kind": A.n_reset_kind.tolist(),
        "snapshots": len(A.snaps), "snapshot_added_at_step": add_at, "games_on_added_snapshot_at_end": newest_used,
        "pfsp_games_total": float(sum(v[1] for v in st.values())), "n_invalid_total": int(A.n_invalid_total),
        "wall_s": wall}
    _save()
    assert first_bad is None
    assert int(n_fin.min()) >= (1 if crash else 2)
    assert newest_used > 0 and min(A.n_reset_kind.tolist()) > 0
    if crash:
        assert reasons.get("crash", 0) > 0 and int(A.n_finished) > reasons.get("timeout", 0)


@cuda
def test_fast_cuda_vs_exact_cpu_10s():
    episodes, _ = load_all()
    pool = ref_pool(episodes)
    G, steps = 48, 100
    cfg = env_cfg()
    envs = {}
    for name, dev, mode in (("exact", "cpu", "exact"), ("fast", "cuda", "fast")):
        e = TE.TrainEnv(G, cfg, pool, device=dev, mode=mode, auto_rand=False)
        for s in sorted(SNAP_DIR.glob("*.npz"))[-4:]:
            e.add_snapshot(s)
        e.add_snapshot(RR.SNAP_OPP_NPZ)
        envs[name] = e
    gen = torch.Generator().manual_seed(23)
    r = torch.rand((G, TE.NR), generator=gen, dtype=torch.float64)
    for e in envs.values():
        e.rand.copy_(r)
    oX, oF = envs["exact"].reset(), envs["fast"].reset()
    same_draws = all(torch.equal(getattr(envs["exact"], k), getattr(envs["fast"], k).cpu())
                     for k in ("opp_kind", "snap", "seed_i", "seat_L"))
    f64 = lambda e: e._observe_train(f32=False)[0].cpu().numpy()
    max_feat, max_rew, max_rew_rel, n_obs_f32_diff, n_obs, n_ebins_diff, n_e = 0.0, 0.0, 0.0, 0, 0, 0, 0
    per_step = []
    fX0, fF0 = f64(envs["exact"]), f64(envs["fast"])
    max_feat = float(np.abs(fX0 - fF0).max())
    for m in range(steps):
        b = _bins(gen, G, "cpu")
        r = torch.rand((G, TE.NR), generator=gen, dtype=torch.float64)
        for e in envs.values():
            e.rand.copy_(r)
            e.set_progress(1.5e7)
        oX, rX, dX, _ = envs["exact"].step(b)
        oF, rF, dF, _ = envs["fast"].step(b.cuda())
        snapg = (envs["exact"].opp_kind == TE.KIND_SNAP).numpy()
        n_e += int(snapg.sum())
        n_ebins_diff += int((envs["exact"].snap_bins.numpy() != envs["fast"].snap_bins.cpu().numpy()).any(1)[snapg].sum())
        fx, ff = f64(envs["exact"]), f64(envs["fast"])
        df = float(np.abs(fx - ff).max())
        dr = float(np.abs(rX.numpy() - rF.cpu().numpy()).max())
        drr = float((np.abs(rX.numpy() - rF.cpu().numpy()) / (np.abs(rX.numpy()) + 1e-12)).max())
        n_obs_f32_diff += int((oX.numpy() != oF.cpu().numpy()).sum())
        n_obs += oX.numel()
        max_feat, max_rew, max_rew_rel = max(max_feat, df), max(max_rew, dr), max(max_rew_rel, drr)
        per_step.append({"step": m + 1, "feat_max_abs": df, "reward_max_abs": dr,
                         "done": int(dX.sum()), "done_same": bool(torch.equal(dX, dF.cpu()))})
    f32_ulp = float(np.abs(oX.numpy().astype(np.float64) - oF.cpu().numpy().astype(np.float64)).max())
    RESULTS["fast_cuda_vs_exact_cpu_10s"] = {
        "G": G, "steps": steps, "same_draws": same_draws,
        "kinds": np.bincount(envs["exact"].opp_kind.numpy(), minlength=4).tolist(),
        "feat64_max_abs_diff": max_feat, "reward_max_abs_diff": max_rew, "reward_max_rel_diff": max_rew_rel,
        "obs32_elements_different": n_obs_f32_diff, "obs32_elements": n_obs, "obs32_last_step_max_abs": f32_ulp,
        "snapshot_decisions": n_e, "snapshot_bins_different": n_ebins_diff,
        "per_step_tail": per_step[-5:], "feat_max_by_second": [max(p["feat_max_abs"] for p in per_step[i:i + 10])
                                                               for i in range(0, steps, 10)]}
    _save()
    assert same_draws
    assert max_feat < 1e-8 and max_rew < 1e-9, RESULTS["fast_cuda_vs_exact_cpu_10s"]
