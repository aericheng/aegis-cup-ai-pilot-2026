# -*- coding: utf-8 -*-
"""Unit tests for tools/analyze_modes.py (docs/analyze-modes.md).

Synthetic round CSVs only (no real simulation run) -- covers: mode
occupancy time-fraction summing to 1, transition counting, chattering
(A->B->A within a window) counting at an exact boundary, the 1-tick
obs/metric alignment for transition-snapshot values (docs/
diagnosis-0929b-energy.md Sec. 0), failure-attribution anchors, the
last-cone-exit mode, and an end-to-end CLI smoke test.

``tools/`` has no ``__init__.py``; loaded via
``importlib.util.spec_from_file_location`` (same convention as
tests/test_event_slicer.py / tests/test_bfm_v1.py's ``_load_eval_gate``).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "tools" / "analyze_modes.py"


def _load_analyze_modes():
    spec = importlib.util.spec_from_file_location("analyze_modes", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["analyze_modes"] = module
    spec.loader.exec_module(module)
    return module


am = _load_analyze_modes()

DT = am.ArenaConfig().dt  # 1/60 s, read from the same source the tool uses


# ---------------------------------------------------------------------------
# Round 1: transitions / chattering / 1-tick alignment / occupancy sums
# ---------------------------------------------------------------------------
# mode_a:      fine  fine  coarse coarse fine  fine  fine  coarse coarse coarse
# idx:          0     1     2      3      4     5     6     7      8      9
# segments: fine[0:2) coarse[2:4) fine[4:7) coarse[7:10)
# transitions: idx=2 fine->coarse, idx=4 coarse->fine, idx=7 fine->coarse

def _round1_frame() -> pd.DataFrame:
    n = 10
    mode = ["fine", "fine", "coarse", "coarse", "fine", "fine", "fine", "coarse", "coarse", "coarse"]
    distance_m = [1000 - 10 * i for i in range(n)]
    ta_deg = [50 - 5 * i for i in range(n)]
    aa_deg = [90 + i for i in range(n)]
    own_vt_fps = [500 + i for i in range(n)]
    own_alt_ft = [10000 + 100 * i for i in range(n)]
    g_acc = [((-1) ** i) * (1 + 0.1 * i) for i in range(n)]
    return pd.DataFrame({
        "tick": range(1, n + 1),
        "t": [i * DT for i in range(n)],
        "distance_m": distance_m,
        "mode_a": mode,
        "ta_a_deg": ta_deg,
        "aa_a_deg": aa_deg,
        "a_own_vt_fps": own_vt_fps,
        "a_own_alt_ft": own_alt_ft,
        "a_own_g_acc": g_acc,
    })


def _write_round(tmp_path: Path, cell: str, round_idx: int, df: pd.DataFrame, json_payload: dict) -> Path:
    cell_dir = tmp_path / cell
    cell_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cell_dir / f"round_{round_idx}.csv"
    df.to_csv(csv_path, index=False)
    json_path = cell_dir / f"round_{round_idx}.json"
    json_path.write_text(json.dumps(json_payload), encoding="utf-8")
    return csv_path


def test_mode_segments_basic():
    mode_arr = np.array(["fine", "fine", "coarse", "coarse", "fine", "fine", "fine", "coarse", "coarse", "coarse"])
    segs = am.mode_segments(mode_arr)
    assert segs == [("fine", 0, 2), ("coarse", 2, 4), ("fine", 4, 7), ("coarse", 7, 10)]


def test_occupancy_time_fraction_sums_to_one(tmp_path):
    df = _round1_frame()
    csv_path = _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                             {"reason": "timeout", "winner": "b",
                              "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    occ = tables["occupancy"]
    assert len(occ) == 4  # 4 segments
    total_frac = occ["duration_s"].sum() / occ["round_duration_s"].iloc[0]
    assert total_frac == pytest.approx(1.0)
    by_mode = occ.groupby("mode")["duration_s"].sum()
    assert by_mode["fine"] == pytest.approx(5 * DT)
    assert by_mode["coarse"] == pytest.approx(5 * DT)


def test_transition_count_and_1tick_alignment(tmp_path):
    df = _round1_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    trans = tables["transitions"].sort_values("idx").reset_index(drop=True)
    assert len(trans) == 3
    assert list(zip(trans["from_mode"], trans["to_mode"], trans["idx"])) == [
        ("fine", "coarse", 2), ("coarse", "fine", 4), ("fine", "coarse", 7),
    ]
    # 1-tick alignment: distance_m/ta_deg/aa_deg must come from row (idx-1),
    # own_vt_fps/own_alt_ft/own_nz_abs must come from row idx itself.
    row = trans.iloc[0]  # idx=2 transition
    assert row["distance_m"] == pytest.approx(1000 - 10 * 1)  # row[1], NOT row[2]
    assert row["ta_deg"] == pytest.approx(50 - 5 * 1)
    assert row["aa_deg"] == pytest.approx(90 + 1)
    assert row["own_vt_fps"] == pytest.approx(500 + 2)       # row[2] itself
    assert row["own_alt_ft"] == pytest.approx(10000 + 100 * 2)
    assert row["own_nz_abs"] == pytest.approx(abs((1) * (1 + 0.1 * 2)))

    row2 = trans.iloc[2]  # idx=7 transition
    assert row2["distance_m"] == pytest.approx(1000 - 10 * 6)
    assert row2["ta_deg"] == pytest.approx(50 - 5 * 6)
    assert row2["own_nz_abs"] == pytest.approx(abs((-1) * (1 + 0.1 * 7)))


def test_chattering_window_boundary(tmp_path):
    df = _round1_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    # Transitions: t0 fine->coarse@idx2, t1 coarse->fine@idx4, t2 fine->coarse@idx7.
    # elapsed(t0->t1) = 2*DT ~= 0.0333s ; elapsed(t1->t2) = 3*DT ~= 0.05s.
    # Non-overlapping scan: once (t0,t1) is counted as one round trip, t1 is
    # consumed and (t1,t2) is never re-examined -- so even though (t1,t2)
    # would *also* satisfy a wide window on its own, it must NOT also be
    # counted (that would be the old, fixed "every transition reused" bug).
    wide = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    assert len(wide["chattering"]) == 1
    wrow = wide["chattering"].iloc[0]
    assert wrow["from_mode"] == "fine" and wrow["via_mode"] == "coarse"
    assert wrow["pair"] == "coarse|fine"  # unordered pair, sorted

    mid = am.build_tables([str(tmp_path)], side="a", chatter_window_s=0.04, fail_window_s=5.0)
    assert len(mid["chattering"]) == 1
    row = mid["chattering"].iloc[0]
    assert row["from_mode"] == "fine" and row["via_mode"] == "coarse"
    assert row["elapsed_s"] == pytest.approx(2 * DT)
    # snapshot "at leave" must use the 1-tick-aligned metric row (idx-1 of the
    # first transition, i.e. row 1), same value asserted above.
    assert row["distance_m_at_leave"] == pytest.approx(1000 - 10 * 1)

    narrow = am.build_tables([str(tmp_path)], side="a", chatter_window_s=0.02, fail_window_s=5.0)
    assert len(narrow["chattering"]) == 0


def test_chattering_window_exact_equality_is_inclusive(tmp_path):
    """elapsed == window_s must still count (the comparison is ``<=``, not
    ``<``). The window value used is read back from the table itself (the
    exact same float the CSV round-trip produced for ``elapsed_s``, not an
    independently-computed ``2*DT`` -- a CSV round-trip through pandas'
    default float formatting does not preserve full bit-for-bit precision,
    so comparing against a value re-derived from arithmetic instead of the
    actual stored float would spuriously pass even with a ``<`` mutation).
    """
    df = _round1_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    # Wide window first, just to read back the exact elapsed_s float value.
    wide = am.build_tables([str(tmp_path)], side="a", chatter_window_s=10.0, fail_window_s=5.0)
    assert len(wide["chattering"]) == 1
    exact_elapsed = wide["chattering"].iloc[0]["elapsed_s"]
    assert exact_elapsed == pytest.approx(2 * DT)

    # Re-run with that *exact* float (same CSV, so the recomputed elapsed_s
    # is bit-identical) as the window -- elapsed == window must still count.
    boundary = am.build_tables([str(tmp_path)], side="a", chatter_window_s=exact_elapsed, fail_window_s=5.0)
    assert len(boundary["chattering"]) == 1
    assert boundary["chattering"].iloc[0]["elapsed_s"] == exact_elapsed


def test_chattering_is_non_overlapping_not_triple_counted(tmp_path):
    """A/B/A/B/A/B/A (7 segments, 6 transitions, perfectly alternating)
    must count as 3 non-overlapping round trips, not 5 (every adjacent
    transition pair reused -- the bug this was fixed for)."""
    n = 14
    mode = ["A", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A", "A"]
    df = pd.DataFrame({
        "t": [i * DT for i in range(n)],
        "distance_m": [1000.0] * n,
        "mode_a": mode,
        "ta_a_deg": [10.0] * n,
        "a_own_vt_fps": [500.0] * n,
        "a_own_alt_ft": [10000.0] * n,
        "a_own_g_acc": [1.0] * n,
    })
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    assert len(tables["transitions"]) == 6
    assert len(tables["chattering"]) == 3
    assert set(tables["chattering"]["pair"]) == {"A|B"}


def test_round_result_never_cone(tmp_path):
    df = _round1_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    assert tables["rounds"].iloc[0]["result"] == "never_cone"


# ---------------------------------------------------------------------------
# Round 2: cone-exit mode + failure-attribution anchors + nokill_cone result
# ---------------------------------------------------------------------------
# distance_m band (152.4-914.4m) entered at idx=2..4; ta<=1 only at idx=3,4
# -> in_cone True for idx 3,4 only -> exits before round end (n=8) at idx=4.

def _round2_frame() -> pd.DataFrame:
    n = 8
    mode = ["coarse", "coarse", "coarse", "fine", "fine", "coarse", "coarse", "coarse"]
    distance_m = [2000, 1800, 900, 700, 700, 700, 1000, 1200]
    ta_deg = [30, 20, 5, 0.5, 0.5, 2.0, 10, 10]
    own_vt_fps = [500 + i for i in range(n)]
    own_alt_ft = [9000 + 50 * i for i in range(n)]
    g_acc = [1.0 + 0.05 * i for i in range(n)]
    return pd.DataFrame({
        "tick": range(1, n + 1),
        "t": [i * DT for i in range(n)],
        "distance_m": distance_m,
        "mode_a": mode,
        "ta_a_deg": ta_deg,
        "a_own_vt_fps": own_vt_fps,
        "a_own_alt_ft": own_alt_ft,
        "a_own_g_acc": g_acc,
    })  # no aa_a_deg column on purpose: exercises the "AA absent" branch


def test_round2_no_aa_column_and_nokill_cone_result(tmp_path):
    df = _round2_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 1, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 1.5}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    assert tables["rounds"].iloc[0]["result"] == "nokill_cone"
    trans = tables["transitions"]
    assert trans["aa_deg"].isna().all()  # no aa_a_deg column -> NaN, not crash


def test_cone_exit_mode_and_failure_window_anchors(tmp_path):
    df = _round2_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 1, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 1.5}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)

    cone = tables["cone_exit"]
    assert len(cone) == 1
    # docs/diagnosis-0929b-energy.md Sec. 0 alignment: in_cone is derived
    # from the metric columns at exit_idx=4 (mode list index 4 = "fine"),
    # but the mode that is the *actual response* to that physical moment
    # is row exit_idx+1=5's mode ("coarse"), not row 4's own mode.
    assert cone.iloc[0]["mode_at_last_cone_exit"] == "coarse"
    assert bool(cone.iloc[0]["exited_before_round_end"]) is True

    fail = tables["failure_window"]
    ta_min = fail[fail["anchor_type"] == "ta_min"]
    assert ta_min["anchor_idx"].iloc[0] == 3  # first occurrence of min ta=0.5
    range_entry = fail[fail["anchor_type"] == "range_entry"]
    assert range_entry["anchor_idx"].iloc[0] == 2  # first tick distance in [152.4, 914.4]
    # fractions within one (round, anchor) group must sum to 1
    assert ta_min["frac_in_window"].sum() == pytest.approx(1.0)
    assert range_entry["frac_in_window"].sum() == pytest.approx(1.0)


def test_cone_exit_mode_fallback_when_round_ends_in_cone(tmp_path):
    """If the in-cone segment runs to the very last row (round ends while
    still in cone), there is no row (exit_idx+1) to read -- the code must
    fall back to the last row's own mode instead of indexing out of
    bounds."""
    n = 6
    df = pd.DataFrame({
        "t": [i * DT for i in range(n)],
        "distance_m": [700.0] * n,
        "mode_a": ["fine"] * n,
        "ta_a_deg": [0.3] * n,
        "a_own_vt_fps": [500.0] * n,
        "a_own_alt_ft": [10000.0] * n,
        "a_own_g_acc": [1.0] * n,
    })
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.3}, "b": {"t_att_s": 0.0}}})
    tables = am.build_tables([str(tmp_path)], side="a", chatter_window_s=1.0, fail_window_s=5.0)
    cone = tables["cone_exit"]
    assert len(cone) == 1
    assert bool(cone.iloc[0]["exited_before_round_end"]) is False
    assert cone.iloc[0]["mode_at_last_cone_exit"] == "fine"


def test_no_control_law_language_in_report(tmp_path):
    df = _round1_frame()
    _write_round(tmp_path, "candidate/opp_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    out_dir = tmp_path / "out"
    rc = am.main(["--runs", str(tmp_path), "--side", "a", "--out", str(out_dir)])
    assert rc == 0
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "本工具只做模式標籤的統計量測" in report
    for forbidden in ("建議調整", "應該改成", "建議把門檻", "建議將門檻"):
        assert forbidden not in report


def test_cli_end_to_end_round_count(tmp_path):
    df1 = _round1_frame()
    df2 = _round2_frame()
    _write_round(tmp_path, "candidate/oppA_3000ft", 0, df1,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    _write_round(tmp_path, "candidate/oppA_3000ft", 1, df2,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 1.5}, "b": {"t_att_s": 0.0}}})
    _write_round(tmp_path, "baseline/oppA_3000ft", 0, df1,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    out_dir = tmp_path / "out"
    rc = am.main(["--runs", str(tmp_path), "--side", "a", "--out", str(out_dir),
                  "--group-by", "opponent,result,variant"])
    assert rc == 0
    rounds_csv = pd.read_csv(out_dir / "rounds.csv")
    assert len(rounds_csv) == 3
    assert set(rounds_csv["variant"]) == {"candidate", "baseline"}
    for name in ("rounds", "occupancy", "transitions", "chattering", "failure_window", "cone_exit"):
        assert (out_dir / f"{name}.csv").exists()
    assert (out_dir / "report.md").exists()


def test_glob_run_dirs_resolve(tmp_path):
    df = _round1_frame()
    (tmp_path / "run_s0").mkdir()
    (tmp_path / "run_s1").mkdir()
    _write_round(tmp_path / "run_s0", "candidate/oppA_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    _write_round(tmp_path / "run_s1", "candidate/oppA_3000ft", 0, df,
                 {"reason": "timeout", "winner": "b",
                  "scores": {"a": {"t_att_s": 0.0}, "b": {"t_att_s": 0.0}}})
    refs = am.iter_round_refs([str(tmp_path / "run_s*")])
    assert len(refs) == 2


def test_missing_run_dir_raises():
    with pytest.raises(FileNotFoundError):
        am.iter_round_refs(["/no/such/directory/at/all"])
