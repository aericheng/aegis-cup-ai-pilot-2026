"""6b-3 closed-loop parity: F16Batch(mode="exact", CPU, float64) vs the 191 reference runs.

From row 0 (Row0Provider: replicated HostPlant build + run_ic hidden values) the
batch simulator is fed only the recorded commands; every recorded row is compared
for the 13 main states (lat, lon, h, phi, theta, psi, u, v, w, p, q, r,
n-pilot-z) plus alpha, beta, Mach, vc, surface positions, n1, n2, thrust.

Prints: share of bit-exact rows, max abs / rel error per quantity, error growth
at 1 / 10 / 60 / 300 s, first differences.  Not being bit-exact is not a
failure (BRIEF-6b3 item 3); the test fails on non-finite values, provider
mismatches or an incomplete rollout.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_closed_loop.py -q -s
(about 10 minutes on the CPU).  Writes selfplay/out/gpu/port/closed_loop_parts/rollout191__test.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.gpu import validate_closed_loop as V  # noqa: E402


@pytest.fixture(scope="module")
def result():
    res = V.part_rollout191("exact-cpu-f64", with_snapshots=False)
    V.save_part("rollout191", "test", res)
    return res


def test_provider_matches_record(result):
    p = result["provider_check"]
    assert p["n"] == 191
    assert p["row0_bit_exact"] == 191, p["bad_rows"]
    assert p["hidden_bit_exact"] == 191, p["bad_hidden"]


def test_rollout_complete_and_finite(result):
    assert result["n_runs"] == 191
    assert result["n_rows"] == 510648
    assert result["bad"] == 0
    for q, v in result["per_quantity"].items():
        assert np.isfinite(v["max_abs"]), q


def test_report(result, capsys):
    with capsys.disabled():
        print()
        print(f"bit-exact rows (all {len(V.CMP_Q)} quantities): {result['n_rows_bit_exact']}/{result['n_rows']}"
              f" = {result['bit_frac']:.6f}; runs not bit-exact: {result['n_runs_not_bit_exact']}")
        print(f"{'quantity':40s} {'bit-exact':>10s} {'max abs':>11s} {'max rel':>11s}  worst")
        for q, v in result["per_quantity"].items():
            print(f"{q:40s} {v['bit_frac']:10.6f} {v['max_abs']:11.3e} {v['max_rel']:11.3e}  {v['worst']}")
        print("growth (max over runs reaching the time):")
        for k, g in result["growth"].items():
            print(f"  {k:5s} runs={g['n_runs']:3d} pos_ft_max={g['pos_ft_max']:.3e} att_deg_max={g['att_deg_max']:.3e}"
                  f" g_rel_max={g['g_rel_max']:.3e}")
        print("first differences:", json.dumps(result["first_differences"][:5]))


# ---------------------------------------------------------------- batch semantics
def _run(sim, cmds):
    out = []
    for c in cmds:
        sim.step(c)
        out.append(torch.stack([sim.observe()[q] for q in V.CMP_Q], 1).clone())
    return torch.stack(out)


import torch  # noqa: E402

from selfplay.gpu.f16_batch import F16Batch  # noqa: E402


def test_partial_reset_and_independence():
    """reset(idx) restarts only the chosen aircraft (bit-identical to a fresh
    simulator), the others continue unchanged."""
    prov = V.provider()
    icA = [{"alt_ft": 15000.0, "psi_deg": 10.0}, {"alt_ft": 20000.0, "psi_deg": 100.0},
           {"alt_ft": 25000.0, "psi_deg": 200.0}, {"alt_ft": 30000.0, "psi_deg": 300.0}]
    icB = [{"alt_ft": 12000.0, "psi_deg": 45.0}, {"alt_ft": 18000.0, "psi_deg": 135.0}]
    g = torch.Generator().manual_seed(1)
    cmds = torch.rand((300, 4, 4), generator=g, dtype=torch.float64) * 2 - 1
    cmds[..., 3] = cmds[..., 3].abs()
    ref = F16Batch(4, mode="exact"); ref.reset(V.init_for(prov, icA))
    o_ref = _run(ref, cmds)
    sim = F16Batch(4, mode="exact"); sim.reset(V.init_for(prov, icA))
    _run(sim, cmds[:100])
    sim.reset(V.init_for(prov, icB), idx=[1, 3])
    o_sim = _run(sim, cmds[100:])
    fresh = F16Batch(2, mode="exact"); fresh.reset(V.init_for(prov, icB))
    o_fresh = _run(fresh, cmds[100:, [1, 3]])
    assert torch.equal(o_sim[:, [0, 2]], o_ref[100:, [0, 2]])
    assert torch.equal(o_sim[:, [1, 3]], o_fresh)


def test_crash_flag_freezes_without_nan():
    """An aircraft that goes below 50 m is flagged and frozen; no NaN; the
    other aircraft are bit-identical to a run without it."""
    prov = V.provider()
    ics = [{"alt_ft": 2000.0, "psi_deg": 0.0}, {"alt_ft": 15000.0, "psi_deg": 90.0}]
    dive = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.2, -0.3, 0.0, 0.7]], dtype=torch.float64)  # push over / mild
    sim = F16Batch(2, mode="exact"); sim.reset(V.init_for(prov, ics))
    solo = F16Batch(1, mode="exact"); solo.reset(V.init_for(prov, ics[1:]))
    crashed_at = None
    for k in range(1, 1201):
        sim.step(dive)
        solo.step(dive[1:])
        ob = sim.observe()
        assert torch.isfinite(torch.stack([ob[q] for q in V.CMP_Q])).all()
        if crashed_at is None and ob["crashed"][0] > 0.5:
            crashed_at = k
            frozen = {q: ob[q][0].clone() for q in V.CMP_Q}
        if crashed_at is not None:
            assert all(torch.equal(ob[q][0], frozen[q]) for q in V.CMP_Q)
        assert all(torch.equal(ob[q][1], solo.observe()[q][0]) for q in V.CMP_Q)
    assert crashed_at is not None
    assert float(frozen["position/h-sl-ft"]) * 0.3048 < 50.0
