"""6c-2 (A): opening pool, masked reset, whole-decision-step CUDA graph (selfplay/gpu/duel_env.py).

1. test_pool_*: the opening pools (npz caches built by ``duel_env.py build-pool``) are bit-identical to a
   fresh row0_provider build (200 sampled aircraft of the training pool, 100 of the gate pool) and to the
   6c-1 cache (the 400 aircraft of seeds 0-199).
2. test_exact_autoreset_matches_cpu: exact, CPU, float64.  4 games with auto reset; the pool's slots are
   the 8 shortest rounds of the 400-round CPU baseline, so every game plays two rounds, the second one
   after an in-step masked reset.  Every round (all 8) must equal the CPU trace of its seed/seat from
   decision 0: features and bins of both sides, the 47-column 10 Hz sample, and the result row.
3. test_graph_equals_eager_*: fast, CUDA, float64.  The same env run eagerly and as a replayed CUDA graph,
   every state buffer compared bit for bit after every decision step, until every round has ended (and
   been reset) at least once: (a) both sides by the built-in policies with auto reset, (b) the same
   without reset (rounds freeze), (c) L's bins from outside + E policy, (d) L's bins from outside + a
   60 Hz scripted E (dive, no guard) whose rounds end by crashes in the middle of decision steps.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_duel_graph.py -q -s
Writes selfplay/out/gpu/port/duel_graph_parts/tests.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.gpu import validate_duel as V  # noqa: E402
from selfplay.gpu.duel_batch import REASONS, OpeningTable, SideSpec  # noqa: E402
from selfplay.gpu.duel_env import POOL_DIR, DuelEnv, OpeningPool, plans_for_seed, seeds_gate, _ic  # noqa: E402
from selfplay.gpu.policy_batch import PolicyBatch  # noqa: E402

PARTS = REPO / "selfplay" / "out" / "gpu" / "port" / "duel_graph_parts"
POOL_TRAIN = POOL_DIR / "pool_train_8192.npz"
POOL_GATE = POOL_DIR / "pool_gate_1100.npz"
RESULTS = {}


def _save():
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / "tests.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(RESULTS)
    p.write_text(json.dumps(old, indent=1), encoding="utf-8", newline="\n")


def _eq_np(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


# ------------------------------------------------------------------ 1. pools
def _check_fresh(pool: OpeningPool, rows: np.ndarray) -> int:
    from selfplay.gpu import row0_provider as R0
    bad = 0
    for r in rows:
        i, seat = int(r % pool.S), int(r // pool.S)
        pa, pb = plans_for_seed(int(pool.seeds[i]))
        ref = R0.build_row0(**_ic(pa if seat == 0 else pb), verify=True)
        assert set(ref) == set(pool.init)
        bad += not all(_eq_np(pool.init[k][r], ref[k]) for k in ref)
    return bad


@pytest.mark.skipif(not POOL_TRAIN.exists(), reason="training pool not built")
def test_pool_train_matches_fresh_build():
    pool = OpeningPool.load(POOL_TRAIN)
    assert pool.S == 8192 and pool.P == 16384
    rows = np.random.default_rng(62).choice(2 * pool.S, size=200, replace=False)
    t0 = time.perf_counter()
    bad = _check_fresh(pool, rows)
    RESULTS["pool_train"] = {"S": pool.S, "aircraft": 2 * pool.S, "checked": 200, "bad": bad,
                             "n_keys": len(pool.init), "wall_s": time.perf_counter() - t0,
                             "distinct_seeds": int(len(set(pool.seeds.tolist())))}
    _save()
    assert bad == 0


@pytest.mark.skipif(not POOL_GATE.exists(), reason="gate pool not built")
def test_pool_gate_matches_fresh_build_and_6c1_cache():
    pool = OpeningPool.load(POOL_GATE)
    assert pool.S == 1100 and list(pool.seeds) == seeds_gate(1100)
    # the 400 aircraft of seeds 0-199: the 6c-1 cache (Row0Provider, used by the 400-round parity)
    seeds = seeds_gate(200)
    ref = OpeningTable(cache_path=str(V.ROW0_CACHE)).for_seeds(seeds)
    rows = np.concatenate([np.arange(200), pool.S + np.arange(200)])
    bad_cache = sum(not _eq_np(pool.init[k][rows], ref[k]) for k in ref)
    # 100 fresh builds among the new seeds (indices 200-1099)
    rng = np.random.default_rng(63)
    fresh = rng.choice(np.concatenate([np.arange(200, 1100), pool.S + np.arange(200, 1100)]), size=100, replace=False)
    bad = _check_fresh(pool, fresh)
    RESULTS["pool_gate"] = {"S": pool.S, "cache_keys_bad": int(bad_cache), "fresh_checked": 100, "fresh_bad": bad}
    _save()
    assert bad_cache == 0 and bad == 0


# ------------------------------------------------------------------ 2. exact auto reset vs the CPU trace
class _Rec:
    """Records the features fed to a policy and the bins it returns."""

    def __init__(self, pol):
        self.pol, self.rows = pol, []

    def act(self, f):
        b = self.pol.act(f)
        self.rows.append((f.clone(), b.clone()))
        return b


def _result_equal(last, g, row) -> list:
    bad = []
    for key in V.RESULT_KEYS:
        ours = last[key][g]
        if key == "reason":
            ours = REASONS[int(ours)]
        elif isinstance(row[key], bool):
            ours = bool(ours)
        elif isinstance(row[key], int):
            ours = int(ours)
        else:
            ours = float(ours)
        if ours != row[key]:
            bad.append(key)
    return bad


def test_exact_autoreset_matches_cpu():
    meta, games = V.load_trace()
    order = np.argsort([g["length_s"] for g in games], kind="stable")[:8]
    chosen = [games[i] for i in order]
    seeds = sorted({g["seed"] for g in chosen})
    init = OpeningTable(cache_path=str(V.ROW0_CACHE)).for_seeds(seeds)
    table = [(seeds.index(g["seed"]), 0 if g["seat"] == "a" else 1) for g in chosen]
    pool = OpeningPool(init, seeds, slot_table=table)
    G = 4
    pL, pE = _Rec(PolicyBatch(V.SNAP_L)), _Rec(PolicyBatch(V.SNAP_E))
    env = DuelEnv(G, pool, mode="exact", side_L=SideSpec.from_npz(V.SNAP_L), side_E=SideSpec.from_npz(V.SNAP_E),
                  policy_L=pL, policy_E=pE, auto_reset=True)
    env.record = True
    env.reset(slots=[0, 1, 2, 3], next_slot=4)
    slots, dones, lasts = [], [], []
    n_fin = np.zeros(G, dtype=int)
    t0 = time.perf_counter()
    for m in range(4000):
        slots.append(env.slot.clone())
        _, _, done, last = env.step()
        dones.append(done.clone())
        lasts.append({k: v.clone() for k, v in last.items()})
        n_fin += done.numpy()
        if (n_fin >= 2).all():
            break
    wall = time.perf_counter() - t0
    assert (n_fin >= 2).all()
    seg_info, n_ok = [], 0
    for g in range(G):
        start = 0
        for m in range(len(dones)):
            if not bool(dones[m][g]):
                continue
            slot = int(slots[m][g])
            assert all(int(slots[k][g]) == slot for k in range(start, m + 1))
            row = chosen[slot]
            z = np.load(V.TRACE_DIR / f"{row['seat']}_{row['seed']}.npz")
            steps = range(start, m + 1)
            fL = np.stack([pL.rows[k][0][g].numpy() for k in steps])
            bL = np.stack([pL.rows[k][1][g].numpy() for k in steps])
            fE = np.stack([pE.rows[k][0][g].numpy() for k in steps])
            bE = np.stack([pE.rows[k][1][g].numpy() for k in steps])
            S = np.stack([env.log[k]["S"][g].numpy() for k in steps])
            info = {"game": g, "slot": slot, "seat": row["seat"], "seed": row["seed"], "start_step": start,
                    "n_dec": len(steps), "n_dec_ref": int(z["bins"].shape[0]), "after_reset": start > 0}
            info["feat_L"] = _eq_np(fL, z["feat"])
            info["feat_E"] = _eq_np(fE, z["opp_feat"])
            info["bins_L"] = _eq_np(bL, z["bins"])
            info["bins_E"] = _eq_np(bE, z["opp_bins"])
            info["S"] = _eq_np(S, z["S"])
            info["result_mismatch"] = _result_equal(lasts[m], g, row)
            info["ok"] = all(info[k] for k in ("feat_L", "feat_E", "bins_L", "bins_E", "S")) \
                and not info["result_mismatch"]
            n_ok += info["ok"]
            seg_info.append(info)
            start = m + 1
    first_two = {}
    for s in seg_info:
        first_two.setdefault(s["game"], []).append(s)
    checked = [s for g in first_two for s in first_two[g][:2]]
    RESULTS["exact_autoreset"] = {"G": G, "steps": len(dones), "wall_s": wall, "rounds_checked": len(checked),
                                  "rounds_ok": int(sum(s["ok"] for s in checked)),
                                  "rounds_after_reset": int(sum(s["after_reset"] for s in checked)),
                                  "n_invalid_total": int(env.n_invalid_total),
                                  "policy_fallback": [pL.pol.n_fallback, pE.pol.n_fallback], "segments": seg_info}
    _save()
    assert len(checked) == 8 and sorted(s["slot"] for s in checked) == list(range(8))
    assert all(s["ok"] for s in checked), [s for s in checked if not s["ok"]]
    assert int(env.n_invalid_total) == 0


# ------------------------------------------------------------------ 3. graph == eager (fast, CUDA)
def _bit_diff(a: DuelEnv, b: DuelEnv) -> list:
    ba, bb = a.buffers(), b.buffers()
    assert list(ba) == list(bb)
    bad = []
    for k in ba:
        x, y = ba[k], bb[k]
        eq = torch.equal(x.view(torch.int64), y.view(torch.int64)) if x.dtype == torch.float64 else torch.equal(x, y)
        if not eq:
            bad.append(k)
    return bad


class _DiveHook:
    """A 60 Hz scripted E (test only): full nose-down stick, full throttle; no guard -> crashes."""

    def __init__(self, env):
        self.cmd = torch.tensor([[0.0, 1.0, 0.0, 1.0]], dtype=torch.float64, device=env.device)
        self.calls = 0

    def __call__(self, duel, icd, j, live_r):
        self.calls += 1
        mask = torch.zeros(2 * duel.G, dtype=torch.bool, device=duel.device).index_fill_(0, duel.E_rows, True)
        return mask, self.cmd.expand(2 * duel.G, 4)


def _graph_vs_eager(name, G=64, round_seconds=8.05, auto_reset=True, ext_L=False, dive=False, steps=200,
                    until_all_done_plus=None):
    dev = "cuda"
    seeds = seeds_gate(200)
    pool = OpeningPool(OpeningTable(cache_path=str(V.ROW0_CACHE)).for_seeds(seeds), seeds)
    sL = SideSpec.from_npz(V.SNAP_L)
    sE = SideSpec(nvec=(21, 21, 21, 21), guard=None) if dive else SideSpec.from_npz(V.SNAP_E)

    def mk():
        e = DuelEnv(G, pool, device=dev, mode="fast", side_L=sL, side_E=sE,
                    policy_L=PolicyBatch(V.SNAP_L, dev, mode="fast"),
                    policy_E=None if dive else PolicyBatch(V.SNAP_E, dev, mode="fast"),
                    auto_reset=auto_reset, round_seconds=round_seconds, keep_terminal_obs=True)
        if dive:
            e.opponent = _DiveHook(e)
        e.reset(slots=np.arange(G) * 3 % pool.P)
        return e

    A, B = mk(), mk()
    gen = torch.Generator().manual_seed(7)
    rnd = lambda: torch.randint(0, 21, (G, 4), generator=gen).to(dev) if ext_L else None
    b0 = rnd()
    A.step(b0), B.step(b0)
    B.capture(ext_L=ext_L)
    n_fin = torch.zeros(G, dtype=torch.long, device=dev)
    reasons = {}
    first_bad, m, extra = None, 0, 0
    t0 = time.perf_counter()
    while True:
        b = rnd()
        A.step(b), B.step(b)
        m += 1
        n_fin += A.step_done.long()
        for r in A.last["reason"][A.step_done].tolist():
            reasons[REASONS[r]] = reasons.get(REASONS[r], 0) + 1
        bad = _bit_diff(A, B)
        if bad and first_bad is None:
            first_bad = {"step": m, "buffers": bad[:20]}
            break
        if until_all_done_plus is not None:
            if bool(A.done.all()):
                extra += 1
                if extra > until_all_done_plus:
                    break
        elif m >= steps:
            break
    wall = time.perf_counter() - t0
    out = {"G": G, "round_seconds": round_seconds, "auto_reset": auto_reset, "ext_L": ext_L, "dive_hook": dive,
           "steps": m, "buffers": len(A.buffers()), "first_bad": first_bad,
           "min_finished_per_game": int(n_fin.min()) if auto_reset else None,
           "all_done": bool(A.done.all()), "frozen_steps_after_all_done": extra, "end_reasons": reasons,
           "n_finished": int(A.n_finished), "wall_s": wall}
    RESULTS[f"graph_vs_eager_{name}"] = out
    _save()
    return out


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed")


@cuda
def test_graph_equals_eager_policies_autoreset():
    r = _graph_vs_eager("a_autoreset", steps=200)
    assert r["first_bad"] is None and r["min_finished_per_game"] >= 2


@cuda
def test_graph_equals_eager_policies_freeze():
    r = _graph_vs_eager("a_freeze", auto_reset=False, until_all_done_plus=10)
    assert r["first_bad"] is None and r["all_done"] and r["frozen_steps_after_all_done"] > 10


@cuda
def test_graph_equals_eager_external_bins():
    r = _graph_vs_eager("b_external_L", ext_L=True, steps=170)
    assert r["first_bad"] is None and r["min_finished_per_game"] >= 2


@cuda
def test_graph_equals_eager_scripted_dive_midstep_crash():
    r = _graph_vs_eager("b_external_L_dive_hook", ext_L=True, dive=True, round_seconds=40.0, steps=420)
    assert r["first_bad"] is None and r["min_finished_per_game"] >= 1
    assert r["end_reasons"].get("crash", 0) > 0
