"""tools/compare_agents.py: spec parsing, config-override application, and an
end-to-end smoke test (straight vs straight, short round_seconds -- the
cheapest agent combo -- per the tool's own docs/compare-agents.md example).

Loaded via importlib.util (same technique arena/sim.py and
arena/agents/official_sac.py use for standalone files) since tools/ is not
a package and the tool is meant to run as a plain script
(``python tools/compare_agents.py``), not be importable via ``import tools...``.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

from arena.geometry import FT2M
from arena.referee import RoundResult, SideScore

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_PATH = _PROJECT_ROOT / "tools" / "compare_agents.py"


def _load_compare_agents():
    spec = importlib.util.spec_from_file_location("compare_agents", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


compare_agents = _load_compare_agents()


# --------------------------------------------------------------------------
# parse_agent_spec / _coerce / _apply_overrides
# --------------------------------------------------------------------------


def test_parse_agent_spec_no_overrides():
    name, overrides = compare_agents.parse_agent_spec("bfm_v0")
    assert name == "bfm_v0"
    assert overrides == {}


def test_parse_agent_spec_with_overrides():
    name, overrides = compare_agents.parse_agent_spec("bfm_v0:standoff_m=450,g_target_max=5.5")
    assert name == "bfm_v0"
    assert overrides == {"standoff_m": "450", "g_target_max": "5.5"}


def test_parse_agent_spec_bad_override_raises():
    with pytest.raises(ValueError):
        compare_agents.parse_agent_spec("bfm_v0:not_a_kv_pair")


def test_coerce_types():
    assert compare_agents._coerce("450", float) == 450.0
    assert isinstance(compare_agents._coerce("450", float), float)
    assert compare_agents._coerce("3", int) == 3
    assert compare_agents._coerce("true", bool) is True
    assert compare_agents._coerce("false", bool) is False
    assert compare_agents._coerce("hello", str) == "hello"


def test_apply_overrides_updates_dataclass_field():
    bfm_cfg = compare_agents.BfmV0Config()
    safety_cfg = compare_agents.SafetyConfig()
    compare_agents._apply_overrides(
        {"BfmV0Config": bfm_cfg, "SafetyConfig": safety_cfg},
        {"standoff_m": "450.0", "g_hard": "7.5"},
        "bfm_v0",
    )
    assert bfm_cfg.standoff_m == 450.0
    assert safety_cfg.g_hard == 7.5


def test_apply_overrides_unknown_field_raises_with_valid_list():
    bfm_cfg = compare_agents.BfmV0Config()
    with pytest.raises(ValueError, match="unknown config field"):
        compare_agents._apply_overrides({"BfmV0Config": bfm_cfg}, {"not_a_real_field": "1"}, "bfm_v0")


def test_build_agent_bfm_v0_applies_override_end_to_end():
    agent = compare_agents.build_agent("bfm_v0:standoff_m=450.0")
    assert isinstance(agent, compare_agents.BfmV0Agent)
    # BfmV0Agent -> SafetyWrapper -> _BfmV0Core, each holding the overridden cfg.
    assert agent._wrapper.inner.cfg.standoff_m == 450.0


def test_build_agent_no_config_agent_rejects_overrides():
    with pytest.raises(ValueError, match="no overridable config dataclass"):
        compare_agents.build_agent("straight:foo=1")


def test_build_agent_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown agent"):
        compare_agents.build_agent("not_a_real_agent")


# --------------------------------------------------------------------------
# End-to-end smoke test: cheapest possible combo (straight vs straight),
# short round_seconds, 2 rounds -- per docs/compare-agents.md.
# --------------------------------------------------------------------------

_EXPECTED_AGG_FIELDS = {
    "rounds", "wins", "losses", "draws", "kill_rounds", "crash_rounds",
    "crash_rounds_reason_approx",
    "collision_rounds", "mean_final_score", "cone_env_ticks",
    "cone_env_tick_ratio", "ta_lt_1deg_tick_ratio", "ta_lt_5deg_tick_ratio",
    "min_distance_m", "min_alt_ft", "max_abs_g", "mean_t_over_glimit_s",
    "total_t_over_glimit_s",
}


def _run_smoke(out_dir: Path) -> dict:
    parser = compare_agents.build_arg_parser()
    args = parser.parse_args(
        [
            "--x", "straight",
            "--y", "straight",
            "--opponent", "straight",
            "--rounds", "2",
            "--seed", "0",
            "--round-seconds", "5.0",
            "--out", str(out_dir),
        ]
    )
    return compare_agents.run_compare(args)


def test_smoke_summary_fields_complete(tmp_path: Path):
    report = _run_smoke(tmp_path / "run1")

    assert set(report["x"].keys()) == _EXPECTED_AGG_FIELDS
    assert set(report["y"].keys()) == _EXPECTED_AGG_FIELDS
    assert report["x"]["rounds"] == 2
    assert report["y"]["rounds"] == 2
    assert len(report["rounds"]) == 2

    for side in ("x", "y"):
        for key, value in report[side].items():
            if isinstance(value, float):
                assert not math.isnan(value), f"unexpected NaN in {side}.{key}"

    summary_json_path = tmp_path / "run1" / "summary.json"
    summary_md_path = tmp_path / "run1" / "summary.md"
    assert summary_json_path.exists()
    assert summary_md_path.exists()

    on_disk: dict[str, Any] = json.loads(summary_json_path.read_text(encoding="utf-8"))
    # Normalize report through a JSON round-trip too (e.g. ArenaConfig's
    # tuple fields become lists on disk) before comparing.
    assert on_disk == json.loads(json.dumps(report))

    md_text = summary_md_path.read_text(encoding="utf-8")
    assert "## Aggregate" in md_text
    assert "## Per-round" in md_text

    # Per-round CSV/JSON logs are written under x/ and y/, same layout as
    # `python -m arena --out ...`.
    assert (tmp_path / "run1" / "x" / "round_0.json").exists()
    assert (tmp_path / "run1" / "x" / "round_0.csv").exists()
    assert (tmp_path / "run1" / "y" / "round_1.json").exists()


def test_smoke_same_seed_same_settings_is_deterministic(tmp_path: Path):
    report1 = _run_smoke(tmp_path / "runA")
    report2 = _run_smoke(tmp_path / "runB")

    assert report1["x"] == report2["x"]
    assert report1["y"] == report2["y"]
    assert report1["rounds"] == report2["rounds"]
    # X and Y are the *same* agent spec ("straight") against the same
    # opponent spec under the same seed -> their own per-round results must
    # also match each other within a single run.
    for row in report1["rounds"]:
        assert row["x"] == row["y"]


# --------------------------------------------------------------------------
# _csv_round_stats / aggregate_side: direct per-side crash detection from
# the round CSV's final-row altitude, vs. the old reason/winner
# approximation (kept only as a cross-check -- see aggregate_side's
# docstring/comment and compare_agents.py's module docstring).
# --------------------------------------------------------------------------

_CRASH_ALT_FT = compare_agents.ArenaConfig().crash_alt_m / FT2M


def _write_stub_round_csv(path: Path, rows: list) -> None:
    """A real round CSV has far more columns (see arena/logging.py's
    CsvWriter); ``_csv_round_stats`` only looks up ``ta_a_deg``,
    ``distance_m``, ``a_own_alt_ft``, ``b_own_alt_ft``, so a stub CSV with
    just those four is enough to unit-test it without running a simulation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ta_a_deg", "distance_m", "a_own_alt_ft", "b_own_alt_ft"])
        writer.writeheader()
        writer.writerows(rows)


def test_csv_round_stats_direct_crash_detection_per_side(tmp_path: Path):
    csv_path = tmp_path / "round_0.csv"
    _write_stub_round_csv(
        csv_path,
        [
            {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": 500.0, "b_own_alt_ft": 9000.0},
            # final row: a's own altitude below the crash threshold, b's well above it
            {"ta_a_deg": 0.5, "distance_m": 800.0, "a_own_alt_ft": 100.0, "b_own_alt_ft": 9000.0},
        ],
    )
    stats = compare_agents._csv_round_stats(csv_path, _CRASH_ALT_FT)
    assert stats["ticks"] == 2
    assert stats["final_a_alt_ft"] == 100.0
    assert stats["final_b_alt_ft"] == 9000.0
    assert stats["crash_a"] is True
    assert stats["crash_b"] is False


def test_csv_round_stats_extrapolates_last_tick_at_impact(tmp_path: Path):
    # Shape of runs/t9/round_0.csv: the pre-step last row is still ~3.6 ft above
    # the threshold because the sink rate at impact is several feet per tick.
    csv_path = tmp_path / "round_0.csv"
    last = _CRASH_ALT_FT + 3.6
    _write_stub_round_csv(
        csv_path,
        [
            {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": last + 8.0, "b_own_alt_ft": 16000.0},
            {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": last, "b_own_alt_ft": 16000.0},
        ],
    )
    stats = compare_agents._csv_round_stats(csv_path, _CRASH_ALT_FT)
    assert stats["crash_a"] is True
    assert stats["crash_b"] is False


def test_csv_round_stats_no_crash_when_final_alt_above_threshold(tmp_path: Path):
    csv_path = tmp_path / "round_0.csv"
    _write_stub_round_csv(
        csv_path,
        [{"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": 5000.0, "b_own_alt_ft": 5000.0}],
    )
    stats = compare_agents._csv_round_stats(csv_path, _CRASH_ALT_FT)
    assert stats["crash_a"] is False
    assert stats["crash_b"] is False


def _side_score(s_kill: float = 0.0, s_total: float = 0.0) -> SideScore:
    return SideScore(
        t_att_s=0.0, t_g_s=0.0, sum_p_dt=0.0, sum_p_raw=0.0,
        attack_adv_sum=0.0, position_adv_sum=0.0,
        s_adv=s_total - s_kill, s_kill=s_kill, s_total=s_total,
    )


def test_aggregate_side_crash_rounds_catches_simultaneous_double_crash_tiebreak(tmp_path: Path):
    """Regression for the documented gap in the old approximation
    (``reason=="crash" and winner!="a"``): when both sides crash on the same
    tick and the S_adv tiebreak still hands "a" the win, the old approx
    excludes the round (winner=="a") even though "a" itself also crashed.
    The new CSV-altitude-based ``crash_rounds`` must still count it."""
    result = RoundResult(
        winner="a", reason="crash", round_time_s=42.0,
        scores={"a": _side_score(s_total=10.0), "b": _side_score(s_total=5.0)},
    )
    csv_path = tmp_path / "round_0.csv"
    _write_stub_round_csv(
        csv_path,
        # both sides' final-row altitude is below the crash threshold
        [{"ta_a_deg": 0.2, "distance_m": 10.0, "a_own_alt_ft": 20.0, "b_own_alt_ft": 15.0}],
    )
    agg = compare_agents.aggregate_side([result], [csv_path], dt=1 / 60, crash_alt_ft=_CRASH_ALT_FT)
    assert agg["crash_rounds"] == 1, "direct CSV-altitude determination must catch the double crash"
    assert agg["crash_rounds_reason_approx"] == 0, "old approx is documented to miss exactly this case"


def test_aggregate_side_crash_rounds_agrees_with_approx_in_common_case(tmp_path: Path):
    """Common case (only "a" crashes, opponent doesn't): both methods agree,
    since this is exactly what the old approximation always handled right."""
    result = RoundResult(
        winner="b", reason="crash", round_time_s=42.0,
        scores={"a": _side_score(), "b": _side_score(s_total=5.0)},
    )
    csv_path = tmp_path / "round_0.csv"
    _write_stub_round_csv(
        csv_path,
        [{"ta_a_deg": 0.2, "distance_m": 10.0, "a_own_alt_ft": 20.0, "b_own_alt_ft": 9000.0}],
    )
    agg = compare_agents.aggregate_side([result], [csv_path], dt=1 / 60, crash_alt_ft=_CRASH_ALT_FT)
    assert agg["crash_rounds"] == 1
    assert agg["crash_rounds_reason_approx"] == 1


# --------------------------------------------------------------------------
# render_markdown: crash_rounds cross-check mismatch note.
# --------------------------------------------------------------------------


def _full_agg(**overrides: Any) -> dict:
    base: dict = {
        "rounds": 2, "wins": 1, "losses": 1, "draws": 0,
        "kill_rounds": 0, "crash_rounds": 0, "crash_rounds_reason_approx": 0,
        "collision_rounds": 0, "mean_final_score": 100.0, "cone_env_ticks": 0,
        "cone_env_tick_ratio": 0.0, "ta_lt_1deg_tick_ratio": 0.0,
        "ta_lt_5deg_tick_ratio": 0.0, "min_distance_m": 500.0, "min_alt_ft": 5000.0,
        "max_abs_g": 3.0, "mean_t_over_glimit_s": 0.0, "total_t_over_glimit_s": 0.0,
    }
    base.update(overrides)
    assert set(base.keys()) == _EXPECTED_AGG_FIELDS
    return base


def _minimal_cfg_and_args():
    parser = compare_agents.build_arg_parser()
    args = parser.parse_args(
        ["--x", "straight", "--y", "straight", "--opponent", "straight", "--rounds", "2", "--seed", "0", "--out", "unused"]
    )
    cfg = compare_agents.build_config(args)
    return args, cfg


def test_render_markdown_flags_crash_rounds_mismatch():
    args, cfg = _minimal_cfg_and_args()
    x_agg = _full_agg(crash_rounds=1, crash_rounds_reason_approx=0)
    y_agg = _full_agg(crash_rounds=0, crash_rounds_reason_approx=0)
    md = compare_agents.render_markdown(args, cfg, x_agg, y_agg, [])
    assert "交叉檢查不一致" in md
    lines = md.splitlines()
    note_line = next(line for line in lines if line.startswith("- X:"))
    assert "crash_rounds`=1" in note_line
    assert "近似=0" in note_line
    assert not any(line.startswith("- Y:") for line in lines)


def test_render_markdown_no_note_when_crash_rounds_agree():
    args, cfg = _minimal_cfg_and_args()
    x_agg = _full_agg(crash_rounds=2, crash_rounds_reason_approx=2)
    y_agg = _full_agg(crash_rounds=0, crash_rounds_reason_approx=0)
    md = compare_agents.render_markdown(args, cfg, x_agg, y_agg, [])
    assert "交叉檢查不一致" not in md


# --------------------------------------------------------------------------
# run_compare: --x/--y/--opponent specs are all parsed+built before any
# round is simulated (a bad --y must not wait for X's match to finish).
# --------------------------------------------------------------------------


def _args_for(x: str, y: str, opponent: str, out_dir: Path) -> argparse.Namespace:
    parser = compare_agents.build_arg_parser()
    return parser.parse_args(
        [
            "--x", x, "--y", y, "--opponent", opponent,
            "--rounds", "3", "--seed", "0", "--round-seconds", "5.0",
            "--out", str(out_dir),
        ]
    )


def test_run_compare_bad_y_spec_raises_before_x_match_runs(tmp_path: Path):
    out_dir = tmp_path / "run"
    args = _args_for("straight", "bfm_v0:not_a_real_field=1", "straight", out_dir)
    with pytest.raises(ValueError, match="unknown config field"):
        compare_agents.run_compare(args)
    # X's match must never have started -- no output directory/files for it.
    assert not (out_dir / "x").exists()


def test_run_compare_bad_opponent_spec_raises_before_any_match_runs(tmp_path: Path):
    out_dir = tmp_path / "run"
    args = _args_for("straight", "straight", "not_a_real_agent", out_dir)
    with pytest.raises(ValueError, match="unknown agent"):
        compare_agents.run_compare(args)
    assert not (out_dir / "x").exists()
    assert not (out_dir / "y").exists()


def test_run_compare_bad_x_spec_raises_before_any_output(tmp_path: Path):
    out_dir = tmp_path / "run"
    args = _args_for("not_a_real_agent", "straight", "straight", out_dir)
    with pytest.raises(ValueError, match="unknown agent"):
        compare_agents.run_compare(args)
    assert not out_dir.exists()
