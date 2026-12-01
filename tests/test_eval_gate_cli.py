# -*- coding: utf-8 -*-
"""tools/eval_gate.py's CLI/generalization layer added 2026-09-26:
``--opponents``/``--geometry``/``--distances`` argument parsing, the
default-opponents/default-distances grid staying byte-identical to the old
fixed 3x3 grid when those flags are omitted, and the new "an explicit
bfm_v1 opponent's B-side touchdowns are reported but do not feed the gate"
rule in ``_run_cell`` (see its own comment and the module docstring).

Split from ``tests/test_bfm_v1.py`` (which already covers ``evaluate_gate``,
the pure gate/adopt decision, with fake ``totals`` dicts) so the heavier
JSBSim-backed cases here stay grouped and easy to skip/re-run on their own.
Loaded via importlib.util, same technique as ``tests/test_bfm_v1.py`` /
``tests/test_compare_agents.py`` (``tools/`` has no ``__init__.py``).
"""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from arena.geometry import FT2M
from arena.referee import RoundResult, SideScore

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel_path: str):
    module_path = _PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_gate = _load("eval_gate_under_test", "tools/eval_gate.py")

_CRASH_ALT_FT = eval_gate.ArenaConfig().crash_alt_m / FT2M  # ~164 ft


# --------------------------------------------------------------------------
# --opponents / --distances comma-list parsing
# --------------------------------------------------------------------------


def test_parse_opponents_omitted_matches_default_tuple():
    assert eval_gate._parse_opponents(None) == eval_gate.DEFAULT_OPPONENTS
    assert eval_gate.DEFAULT_OPPONENTS == ("straight", "safe_official_sac", "self")


def test_parse_opponents_splits_and_strips():
    assert eval_gate._parse_opponents("bfm_v0, self , bfm_v1:elev_g_kp=0.2") == (
        "bfm_v0", "self", "bfm_v1:elev_g_kp=0.2",
    )


def test_parse_opponents_empty_string_raises():
    with pytest.raises(ValueError):
        eval_gate._parse_opponents("")
    with pytest.raises(ValueError):
        eval_gate._parse_opponents("  ,  ")


def test_parse_distances_omitted_matches_default_tuple():
    assert eval_gate._parse_distances(None) == eval_gate.DEFAULT_DISTANCES_FT
    assert eval_gate.DEFAULT_DISTANCES_FT == (3000.0, 6000.0, 9000.0)


def test_parse_distances_splits_to_floats():
    assert eval_gate._parse_distances("3000, 6000") == (3000.0, 6000.0)


def test_parse_distances_non_numeric_raises():
    with pytest.raises(ValueError):
        eval_gate._parse_distances("3000,not_a_number")


def test_build_arg_parser_new_flags_default_to_none():
    parser = eval_gate.build_arg_parser()
    args = parser.parse_args(["--candidate", "bfm_v0", "--out", "runs/x"])
    assert args.opponents is None
    assert args.geometry is None
    assert args.distances is None


def test_build_arg_parser_geometry_rejects_unknown_choice():
    parser = eval_gate.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--candidate", "bfm_v0", "--out", "runs/x", "--geometry", "not_a_geometry"])


# --------------------------------------------------------------------------
# run_eval() wiring: no --opponents/--distances/--geometry given -> exactly
# the old fixed 3x3 grid and meta (","--_run_cell" mocked out -- this only
# tests the grid/meta wiring, not the simulation itself, so it stays fast).
# --------------------------------------------------------------------------


def test_run_eval_defaults_reproduce_old_fixed_3x3_grid(tmp_path: Path, monkeypatch):
    seen_calls: List[tuple] = []

    def _fake_run_cell(side_spec, opponent_label, dist_ft, n_rounds, seed, score_preset, geometry, out_dir):
        seen_calls.append((side_spec, opponent_label, dist_ft, geometry))
        return {
            "rounds": n_rounds, "kill_rounds": 0, "cone_any_rounds": 0,
            "min_alt_ft": 9000.0, "max_abs_g": 1.0, "crash_rounds": 0,
            "collision_rounds": 0, "opponent_touchdown_rounds": 0,
        }

    monkeypatch.setattr(eval_gate, "_run_cell", _fake_run_cell)
    report = eval_gate.run_eval(
        candidate_spec="bfm_v0", baseline_spec="bfm_v0", rounds=10, seed=0,
        score_preset=None, out_dir=tmp_path, quick=True,
    )

    assert report["meta"]["opponents"] == ["straight", "safe_official_sac", "self"]
    assert report["meta"]["distances_ft"] == [3000.0, 6000.0, 9000.0]
    assert report["meta"]["geometry"] is None
    # 3 opponents x 3 distances x 2 sides (candidate, baseline) = 18 cells.
    assert len(seen_calls) == 18
    assert set(report["cells"]["candidate"]) == {
        f"{opp}_{int(d)}ft" for opp in eval_gate.DEFAULT_OPPONENTS for d in eval_gate.DEFAULT_DISTANCES_FT
    }
    # geometry=None passed through to every _run_cell call unchanged.
    assert all(call[3] is None for call in seen_calls)

    table = eval_gate.render_table(report)
    header_line = next(l for l in table.splitlines() if l.startswith("side"))
    assert f"{'side':<10}{'opponent':<20}{'dist_ft':>8}" in header_line


def test_run_eval_custom_opponents_and_distances_change_grid_size(tmp_path: Path, monkeypatch):
    def _fake_run_cell(side_spec, opponent_label, dist_ft, n_rounds, seed, score_preset, geometry, out_dir):
        return {
            "rounds": n_rounds, "kill_rounds": 0, "cone_any_rounds": 0,
            "min_alt_ft": 9000.0, "max_abs_g": 1.0, "crash_rounds": 0,
            "collision_rounds": 0, "opponent_touchdown_rounds": 0,
        }

    monkeypatch.setattr(eval_gate, "_run_cell", _fake_run_cell)
    report = eval_gate.run_eval(
        candidate_spec="bfm_v0", baseline_spec="bfm_v0", rounds=1, seed=0,
        score_preset=None, out_dir=tmp_path, quick=True,
        opponents=("bfm_v0", "self"), distances_ft=(3000.0,), geometry="head_on",
    )
    assert report["meta"]["opponents"] == ["bfm_v0", "self"]
    assert report["meta"]["distances_ft"] == [3000.0]
    assert report["meta"]["geometry"] == "head_on"
    # 2 opponents x 1 distance x 2 sides = 4 cells.
    assert len(report["cells"]["candidate"]) == 2
    assert set(report["cells"]["candidate"]) == {"bfm_v0_3000ft", "self_3000ft"}


# --------------------------------------------------------------------------
# render_table(): opponent column width tracks the widest opponent label,
# but stays the pre-existing fixed 20 for the (short) default opponents --
# so a no-args caller's printed table is untouched.
# --------------------------------------------------------------------------


def _fake_cell(**overrides) -> Dict[str, Any]:
    base = {
        "rounds": 1, "kill_rounds": 0, "cone_any_rounds": 0, "min_alt_ft": 9000.0,
        "max_abs_g": 1.0, "crash_rounds": 0, "collision_rounds": 0, "opponent_touchdown_rounds": 0,
    }
    base.update(overrides)
    return base


def _fake_report(opponents, distances_ft) -> Dict[str, Any]:
    cells = {
        side: {
            f"{opp}_{int(d)}ft": _fake_cell() for opp in opponents for d in distances_ft
        }
        for side in ("candidate", "baseline")
    }
    totals = {
        side: {
            "rounds": len(cells[side]), "kill_rounds": 0, "cone_any_rounds": 0,
            "min_alt_ft": 9000.0, "max_abs_g": 1.0, "crash_rounds": 0,
            "collision_rounds": 0, "opponent_touchdown_rounds": 0,
        }
        for side in ("candidate", "baseline")
    }
    return {
        "meta": {
            "candidate_spec": "candidate_spec", "baseline_spec": "baseline_spec",
            "rounds_per_cell": 1, "seed": 0, "score_preset": None, "quick": True,
            "opponents": list(opponents), "distances_ft": list(distances_ft), "geometry": None,
        },
        "cells": cells, "totals": totals,
        "gate_ok": True, "gate_reasons": [], "adopt": True, "verdict_reason": "",
    }


def test_render_table_default_opponents_header_byte_identical_to_old_fixed_width():
    report = _fake_report(("straight", "safe_official_sac", "self"), (3000.0, 6000.0, 9000.0))
    table = eval_gate.render_table(report)
    lines = table.splitlines()
    header = next(l for l in lines if l.startswith("side"))
    # Exactly the pre-2026-09-26 hardcoded format: opponent column width 20.
    expected_header = (
        f"{'side':<10}{'opponent':<20}{'dist_ft':>8}{'rounds':>7}{'kill':>6}{'cone_any':>9}"
        f"{'min_alt_ft':>12}{'max|G|':>8}{'crash':>7}{'collide':>9}"
    )
    assert header == expected_header


def test_render_table_long_opponent_spec_widens_column_without_truncating():
    long_spec = "bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3"
    report = _fake_report(("straight", long_spec), (3000.0,))
    table = eval_gate.render_table(report)
    assert long_spec in table  # not truncated by a fixed 20-char column
    lines = table.splitlines()
    header = next(l for l in lines if l.startswith("side"))
    assert len(header) > len(
        f"{'side':<10}{'opponent':<20}{'dist_ft':>8}{'rounds':>7}{'kill':>6}{'cone_any':>9}"
        f"{'min_alt_ft':>12}{'max|G|':>8}{'crash':>7}{'collide':>9}"
    )


# --------------------------------------------------------------------------
# _run_cell(): the "gate only ever sees candidate side + self's B side"
# rule -- run_match is monkeypatched to a stub CSV writer so these are fast
# (no JSBSim), isolating just the B-side accounting logic added 2026-09-26.
# --------------------------------------------------------------------------


def _write_stub_round_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ta_a_deg", "distance_m", "a_own_alt_ft", "b_own_alt_ft"])
        writer.writeheader()
        writer.writerows(rows)


def _side_score(s_kill: float = 0.0, s_total: float = 0.0) -> SideScore:
    return SideScore(
        t_att_s=0.0, t_g_s=0.0, sum_p_dt=0.0, sum_p_raw=0.0,
        attack_adv_sum=0.0, position_adv_sum=0.0,
        s_adv=s_total - s_kill, s_kill=s_kill, s_total=s_total,
    )


def _stub_run_match(rows: List[dict]):
    """Fake ``arena.match.run_match``: writes one stub ``round_0.csv`` (the
    4 columns ``_csv_round_stats``/``aggregate_side`` read -- same technique
    ``tests/test_compare_agents.py``'s ``_write_stub_round_csv`` uses) and
    returns one fake, non-crashing-per-``RoundResult.reason`` round, so only
    the CSV-altitude-based crash detection this task cares about fires."""

    def _fake(cfg, agent, opponent_agent, n_rounds, seed, out_dir):
        assert n_rounds == 1
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_stub_round_csv(Path(out_dir) / "round_0.csv", rows)
        result = RoundResult(
            winner="a", reason="timeout", round_time_s=10.0,
            scores={"a": _side_score(), "b": _side_score()},
            max_g_a=2.0, max_g_b=2.0,
        )
        return [result], None

    return _fake


# b's own altitude dips well under crash_alt_ft on both rows (so the
# one-tick extrapolation in _csv_round_stats stays below threshold too);
# a stays high throughout.
_B_CRASHES_ROWS = [
    {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": 9000.0, "b_own_alt_ft": 60.0},
    {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": 9000.0, "b_own_alt_ft": 50.0},
]
_NO_CRASH_ROWS = [
    {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": 9000.0, "b_own_alt_ft": 9000.0},
    {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": 9000.0, "b_own_alt_ft": 9000.0},
]


def _run_cell_with_stub(monkeypatch, opponent_label: str, rows: List[dict], side_spec: str = "bfm_v0",
                         out_dir: Optional[Path] = None) -> Dict[str, Any]:
    monkeypatch.setattr(eval_gate, "run_match", _stub_run_match(rows))
    return eval_gate._run_cell(
        side_spec, opponent_label, 3000.0, 1, 0, None, None, out_dir,
    )


def test_run_cell_self_opponent_b_crash_still_feeds_gate_unchanged(tmp_path, monkeypatch):
    """Regression: 'self' B-side crash accounting (pre-existing behaviour,
    2026-09-25) is untouched by the new --opponents generalization."""
    cell = _run_cell_with_stub(monkeypatch, "self", _B_CRASHES_ROWS, out_dir=tmp_path / "self")
    assert cell["crash_rounds"] == 1  # b's crash folded into the gated total
    assert cell["opponent_touchdown_rounds"] == 0  # new field: self path doesn't set it


def test_run_cell_bfm_v1_non_self_opponent_touchdown_is_informational_only(tmp_path, monkeypatch):
    """New 2026-09-26 rule: an explicit (non-'self') bfm_v1 opponent's
    B-side touchdown is reported, but must NOT feed crash_rounds (the field
    evaluate_gate's gate actually checks) -- task wording: 'gate only looks
    at candidate side + self's B side'."""
    cell = _run_cell_with_stub(monkeypatch, "bfm_v1", _B_CRASHES_ROWS, out_dir=tmp_path / "bfm_v1_opp")
    assert cell["crash_rounds"] == 0  # NOT folded into the gated total
    assert cell["opponent_touchdown_rounds"] == 1  # reported separately


def test_run_cell_non_bfm_v1_non_self_opponent_not_tracked(tmp_path, monkeypatch):
    """'Do not extend to other opponents': a plain 'straight' opponent's
    B-side crash is neither gated nor reported."""
    cell = _run_cell_with_stub(monkeypatch, "straight", _B_CRASHES_ROWS, out_dir=tmp_path / "straight_opp")
    assert cell["crash_rounds"] == 0
    assert cell["opponent_touchdown_rounds"] == 0


def test_run_cell_bfm_v1_opponent_no_crash_reports_zero(tmp_path, monkeypatch):
    cell = _run_cell_with_stub(monkeypatch, "bfm_v1", _NO_CRASH_ROWS, out_dir=tmp_path / "bfm_v1_ok")
    assert cell["crash_rounds"] == 0
    assert cell["opponent_touchdown_rounds"] == 0


# --------------------------------------------------------------------------
# End-to-end: --opponents bfm_v0 actually runs under --quick (real JSBSim,
# real bfm_v0 opponent; kept cheap with --distances a single value and
# straight-vs-straight aggressor-free candidate/baseline so bfm_v0 gets an
# early kill/crash/collision instead of running the full round_seconds).
# --------------------------------------------------------------------------


def test_main_opponents_bfm_v0_quick_runs_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "run"
    rc = eval_gate.main(
        [
            "--candidate", "straight", "--baseline", "straight",
            "--opponents", "bfm_v0", "--distances", "3000",
            "--rounds", "10", "--seed", "0", "--quick",
            "--out", str(out_dir),
        ]
    )
    assert rc in (0, 1)  # ADOPT or REJECT, both are a completed run
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "summary.txt").exists()

    import json
    report = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert report["meta"]["opponents"] == ["bfm_v0"]
    assert report["meta"]["distances_ft"] == [3000.0]
    assert set(report["cells"]["candidate"]) == {"bfm_v0_3000ft"}
    assert report["cells"]["candidate"]["bfm_v0_3000ft"]["rounds"] == 1
