"""6c-1 whole-round parity: DuelBatch (mode "exact", CPU, float64) against the 400 CPU trace rounds.

All 400 rounds (200 seeds x 2 seats) in ONE batch, from the opening to the end, actions chosen only by
the two policies (sp5_50M + guard vs armN_s0_50M + guard).  Per round: every decision's bins of both sides,
the features of both sides, the 47 columns of trace.py's 10 Hz sample (both aircraft's states, ATA, cone
time, guard flag, executed command, distance, relative position, intended throttle) and the result row
(result, reason, kill, crash, collision, min altitude, length, cone time, score, guard time, final
altitude) must be bit-identical.  Also: partial reset semantics (item ii of BRIEF-6c1).

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_duel_games.py -q -s   (~15 min)
Writes selfplay/out/gpu/port/duel_parts/games.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.gpu import validate_duel as V  # noqa: E402
from selfplay.gpu.duel_batch import DuelBatch, SideSpec, icd_from_obs  # noqa: E402
from selfplay.gpu.policy_batch import PolicyBatch  # noqa: E402


@pytest.fixture(scope="module")
def result():
    res = V.part_games()
    V.save_part("games", res)
    return res


def test_all_rounds_identical(result):
    assert result["n_games"] == 400
    assert result["n_invalid"] == 0
    assert result["n_whole_equal"] == 400, result["first_diffs"][:3]


def test_report(result, capsys):
    with capsys.disabled():
        print()
        keys = ("n_games", "n_whole_equal", "n_bins_equal", "n_feat_equal", "n_result_equal", "S_rows", "S_rows_bit",
                "S_cells", "S_cells_bit", "S_col_mismatch", "wall_s", "policy_fallback", "n_invalid")
        print(json.dumps({k: result[k] for k in keys}, indent=1))
        print("batch:", json.dumps(result["summary_batch"]))
        print("ref:  ", json.dumps(result["summary_ref"]))
        for d in result["first_diffs"][:10]:
            print("first diff:", json.dumps(d))


# ---------------------------------------------------------------- partial reset (BRIEF item ii / iii)
def _steps(duel, pL, pE, fL, fE, n):
    feats = []
    for _ in range(n):
        bL, bE = pL.act(fL), pE.act(fE)
        feats.append((fL.clone(), fE.clone(), bL.clone(), bE.clone()))
        fL, fE, _, _ = duel.step(bL, bE)
    return fL, fE, feats


def test_partial_reset():
    """Games 1 and 3 of a 4-game batch are restarted (other seeds, other seat) after 100 decisions.
    The restarted games must replay the CPU trace of their seeds from decision 0 (features, bins, the 10 Hz
    sample), their first observation must be the CPU HostPlant's row 0 (no stale n-pilot / Nz / fuel
    flow is read), and games 0 and 2 must continue bit-identically to an uninterrupted run."""
    meta, games = V.load_trace()
    g0 = [games[i] for i in (0, 1, 2, 3)]                       # seat a, seeds 0..3
    g1 = [games[200 + 4], games[200 + 5]]                       # seat b, seeds 4, 5
    init0, seat0 = V.openings(g0)
    init1, seat1 = V.openings(g1)
    mk = lambda: DuelBatch(4, mode="exact", side_L=SideSpec.from_npz(V.SNAP_L), side_E=SideSpec.from_npz(V.SNAP_E),
                           record=True)
    pL, pE = PolicyBatch(V.SNAP_L), PolicyBatch(V.SNAP_E)
    ref = mk()
    fL, fE = ref.reset(init0, seat0)
    _, _, f_ref = _steps(ref, pL, pE, fL, fE, 160)
    sim = mk()
    fL, fE = sim.reset(init0, seat0)
    fL, fE, _ = _steps(sim, pL, pE, fL, fE, 100)
    nlog = len(sim.log)
    fL, fE = sim.reset(init1, seat1, idx=[1, 3])
    # first observation of the restarted games = the CPU row 0 (games_full own20[0] of those rounds)
    icd = icd_from_obs(sim.sim.observe(), sim.partner).numpy()
    for gi, g in zip((1, 3), g1):
        z = np.load(V.FULL_DIR / f"{g['seat']}_{g['seed']}.npz")
        o20 = z["own20"][0]                                      # (2, 20) seats a, b
        assert np.array_equal(icd[gi, :20], np.r_[o20[0, :14], -o20[0, 14], o20[0, 15:]])
        assert np.array_equal(icd[gi + 4, :20], np.r_[o20[1, :14], -o20[1, 14], o20[1, 15:]])
    _, _, f_sim = _steps(sim, pL, pE, fL, fE, 60)
    # untouched games: identical to the uninterrupted run
    for m in range(60):
        a, b = f_sim[m], f_ref[100 + m]
        for x, y in zip(a, b):
            assert torch.equal(x[[0, 2]], y[[0, 2]])
        assert torch.equal(sim.log[nlog + m]["S"][[0, 2]], ref.log[100 + m]["S"][[0, 2]])
    # restarted games: the CPU trace of their seeds from decision 0
    for gi, g in zip((1, 3), g1):
        z = np.load(V.TRACE_DIR / f"{g['seat']}_{g['seed']}.npz")
        n = min(60, z["bins"].shape[0])
        fL_ = np.stack([f_sim[m][0][gi].numpy() for m in range(n)])
        bL_ = np.stack([f_sim[m][2][gi].numpy() for m in range(n)])
        bE_ = np.stack([f_sim[m][3][gi].numpy() for m in range(n)])
        S_ = np.stack([sim.log[nlog + m]["S"][gi].numpy() for m in range(n)])
        assert np.array_equal(fL_, z["feat"][:n])
        assert np.array_equal(bL_, z["bins"][:n]) and np.array_equal(bE_, z["opp_bins"][:n])
        assert np.array_equal(S_, z["S"][:n])
