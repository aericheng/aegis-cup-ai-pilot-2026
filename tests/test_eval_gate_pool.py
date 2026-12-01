# -*- coding: utf-8 -*-
"""tools/eval_gate_pool.py -- pools two or more existing tools/eval_gate.py
``--out`` run directories into one combined gate/paired-stats report by
re-reading each round's round_*.json/round_*.csv (no simulation re-run).

Builds a minimal, hand-crafted mini run directory tree under ``tmp_path``
(same layout ``arena.match.run_match``/eval_gate.py's ``_run_cell`` write:
``<run>/{candidate,baseline}/<opponent>_<dist>ft/round_<k>.{json,csv}``) --
only the columns/fields eval_gate_pool.py actually reads (same technique
tests/test_eval_gate_cli.py's ``_write_stub_round_csv`` uses for the .csv
side). Loaded via importlib.util (tools/ has no __init__.py).
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel_path: str):
    module_path = _PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_gate_pool = _load("eval_gate_pool_under_test", "tools/eval_gate_pool.py")


def _write_round(
    cell_dir: Path,
    idx: int,
    *,
    winner: str = "a",
    reason: str = "timeout",
    t_att_s_a: float = 0.0,
    s_kill_a: float = 0.0,
    s_total_a: float = 0.0,
    s_total_b: float = 0.0,
    max_g_a: float = 2.0,
    max_g_b: float = 2.0,
    alt_a_ft: float = 9000.0,
    alt_b_ft: float = 9000.0,
) -> None:
    """Writes one round_<idx>.json + round_<idx>.csv pair -- only the fields/
    columns eval_gate_pool.py's cell_stats_from_files() actually reads (see
    tools/compare_agents.py's _csv_round_stats for the 4 CSV columns)."""
    cell_dir.mkdir(parents=True, exist_ok=True)
    round_json = {
        "winner": winner,
        "reason": reason,
        "round_time_s": 10.0,
        "scores": {
            "a": {
                "t_att_s": t_att_s_a, "t_g_s": 0.0, "sum_p_dt": 0.0, "sum_p_raw": 0.0,
                "attack_adv_sum": 0.0, "position_adv_sum": 0.0,
                "s_adv": s_total_a - s_kill_a, "s_kill": s_kill_a, "s_total": s_total_a,
            },
            "b": {
                "t_att_s": 0.0, "t_g_s": 0.0, "sum_p_dt": 0.0, "sum_p_raw": 0.0,
                "attack_adv_sum": 0.0, "position_adv_sum": 0.0,
                "s_adv": s_total_b, "s_kill": 0.0, "s_total": s_total_b,
            },
        },
        "t_kill_s": None,
        "bounds_applied": False,
        "max_g_a": max_g_a,
        "max_g_b": max_g_b,
    }
    (cell_dir / f"round_{idx}.json").write_text(json.dumps(round_json), encoding="utf-8")

    with open(cell_dir / f"round_{idx}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ta_a_deg", "distance_m", "a_own_alt_ft", "b_own_alt_ft"])
        writer.writeheader()
        for _ in range(2):
            writer.writerow(
                {"ta_a_deg": 10.0, "distance_m": 5000.0, "a_own_alt_ft": alt_a_ft, "b_own_alt_ft": alt_b_ft}
            )


def _make_run(
    run_dir: Path,
    *,
    opponent: str = "opp",
    dist_ft: int = 3000,
    candidate_rounds,
    baseline_rounds,
    write_summary: bool = True,
    candidate_spec: str = "bfm_v1:x=1",
    baseline_spec: str = "bfm_v1",
) -> None:
    cell_key = f"{opponent}_{dist_ft}ft"
    cand_dir = run_dir / "candidate" / cell_key
    base_dir = run_dir / "baseline" / cell_key
    for idx, kwargs in enumerate(candidate_rounds):
        _write_round(cand_dir, idx, **kwargs)
    for idx, kwargs in enumerate(baseline_rounds):
        _write_round(base_dir, idx, **kwargs)
    if write_summary:
        summary = {"meta": {"candidate_spec": candidate_spec, "baseline_spec": baseline_spec}}
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


# --------------------------------------------------------------------------
# cell_stats_from_files(): direct unit test against one cell dir.
# --------------------------------------------------------------------------


def test_cell_stats_from_files_hand_computed(tmp_path):
    cell_dir = tmp_path / "candidate" / "opp_3000ft"
    _write_round(cell_dir, 0, s_kill_a=1.0, s_total_a=100.0, s_total_b=10.0, t_att_s_a=5.0)
    _write_round(cell_dir, 1, s_kill_a=0.0, s_total_a=20.0, s_total_b=5.0, t_att_s_a=0.0)

    crash_alt_ft = eval_gate_pool.eval_gate.ArenaConfig().crash_alt_m / eval_gate_pool.eval_gate.FT2M
    stats = eval_gate_pool.cell_stats_from_files(cell_dir, "opp", crash_alt_ft)

    assert stats["rounds"] == 2
    assert stats["kill_rounds"] == 1
    assert stats["cone_any_rounds"] == 1  # only round 0 has t_att_s > 0
    assert stats["crash_rounds"] == 0
    assert stats["collision_rounds"] == 0
    assert len(stats["per_round"]) == 2
    assert stats["per_round"][0] == {"kill": 1, "t_att_s": 5.0, "margin": 90.0}
    assert stats["per_round"][1] == {"kill": 0, "t_att_s": 0.0, "margin": 15.0}


def test_cell_stats_from_files_detects_crash_via_csv_altitude(tmp_path):
    cell_dir = tmp_path / "candidate" / "opp_3000ft"
    _write_round(cell_dir, 0, alt_a_ft=60.0)  # well under crash_alt_ft (~164 ft)
    crash_alt_ft = eval_gate_pool.eval_gate.ArenaConfig().crash_alt_m / eval_gate_pool.eval_gate.FT2M
    stats = eval_gate_pool.cell_stats_from_files(cell_dir, "opp", crash_alt_ft)
    assert stats["crash_rounds"] == 1


# --------------------------------------------------------------------------
# pool_runs() / main(): end-to-end on a tmp_path mini run tree.
# --------------------------------------------------------------------------


def test_pool_runs_single_dir_candidate_clearly_better_adopts(tmp_path):
    run_dir = tmp_path / "run0"
    _make_run(
        run_dir,
        candidate_rounds=[
            dict(s_kill_a=1.0, s_total_a=100.0, s_total_b=10.0, t_att_s_a=5.0),
            dict(s_kill_a=1.0, s_total_a=90.0, s_total_b=10.0, t_att_s_a=4.0),
        ],
        baseline_rounds=[
            dict(s_kill_a=0.0, s_total_a=20.0, s_total_b=10.0, t_att_s_a=1.0),
            dict(s_kill_a=0.0, s_total_a=15.0, s_total_b=10.0, t_att_s_a=0.5),
        ],
    )

    report = eval_gate_pool.pool_runs([run_dir], adopt_rule="kill_or_aux")

    assert report["totals"]["candidate"]["kill_rounds"] == 2
    assert report["totals"]["baseline"]["kill_rounds"] == 0
    assert report["totals"]["candidate"]["crash_rounds"] == 0
    assert report["totals"]["baseline"]["crash_rounds"] == 0
    assert report["gate_ok"] is True
    assert report["adopt"] is True  # plain kill rule already adopts; aux never consulted
    assert report["verdict_reason"] == ""
    assert report["paired"]["total"]["n_pairs"] == 2
    assert report["paired"]["total"]["candidate"]["kill_total"] == 2
    assert report["paired"]["total"]["baseline"]["kill_total"] == 0
    assert "opp" in report["paired"]["by_opponent"]
    assert report["meta"]["candidate_spec"] == "bfm_v1:x=1"
    assert report["meta"]["baseline_spec"] == "bfm_v1"


def test_pool_runs_pools_two_seed_dirs_additively(tmp_path):
    run0 = tmp_path / "run0"
    run1 = tmp_path / "run1"
    _make_run(
        run0,
        candidate_rounds=[dict(s_kill_a=1.0, s_total_a=100.0, s_total_b=10.0, t_att_s_a=5.0)],
        baseline_rounds=[dict(s_kill_a=1.0, s_total_a=50.0, s_total_b=10.0, t_att_s_a=2.0)],
    )
    _make_run(
        run1,
        candidate_rounds=[dict(s_kill_a=0.0, s_total_a=20.0, s_total_b=10.0, t_att_s_a=1.0)],
        baseline_rounds=[dict(s_kill_a=1.0, s_total_a=60.0, s_total_b=10.0, t_att_s_a=3.0)],
    )

    report = eval_gate_pool.pool_runs([run0, run1])

    # candidate kill total = 1 (run0) + 0 (run1) = 1; baseline = 1 + 1 = 2.
    assert report["totals"]["candidate"]["kill_rounds"] == 1
    assert report["totals"]["baseline"]["kill_rounds"] == 2
    assert report["totals"]["candidate"]["rounds"] == 2
    assert report["totals"]["baseline"]["rounds"] == 2
    assert report["paired"]["total"]["n_pairs"] == 2
    # candidate t_att_s total = 5.0 + 1.0 = 6.0; baseline = 2.0 + 3.0 = 5.0.
    assert report["paired"]["total"]["candidate"]["t_att_s_total"] == 6.0
    assert report["paired"]["total"]["baseline"]["t_att_s_total"] == 5.0


def test_pool_runs_mismatched_round_counts_pairs_only_the_shorter_and_warns(tmp_path):
    run_dir = tmp_path / "run0"
    _make_run(
        run_dir,
        candidate_rounds=[
            dict(s_kill_a=1.0, s_total_a=10.0, s_total_b=1.0, t_att_s_a=1.0),
            dict(s_kill_a=1.0, s_total_a=10.0, s_total_b=1.0, t_att_s_a=1.0),
        ],
        baseline_rounds=[
            dict(s_kill_a=0.0, s_total_a=5.0, s_total_b=1.0, t_att_s_a=0.5),
        ],
    )
    report = eval_gate_pool.pool_runs([run_dir])
    assert report["paired"]["total"]["n_pairs"] == 1
    assert any("round(s)" in w for w in report["meta"]["warnings"])


# --------------------------------------------------------------------------
# CLI main(): end-to-end, --out file, exit code.
# --------------------------------------------------------------------------


def test_main_end_to_end_writes_out_file_and_returns_adopt_exit_code(tmp_path, capsys):
    run_dir = tmp_path / "run0"
    _make_run(
        run_dir,
        candidate_rounds=[dict(s_kill_a=1.0, s_total_a=100.0, s_total_b=10.0, t_att_s_a=5.0)],
        baseline_rounds=[dict(s_kill_a=0.0, s_total_a=20.0, s_total_b=10.0, t_att_s_a=1.0)],
    )
    out_file = tmp_path / "pool_report.txt"

    rc = eval_gate_pool.main(["--runs", str(run_dir), "--out", str(out_file)])

    assert rc == 0  # candidate strictly better on kills -> ADOPT
    assert out_file.exists()
    text = out_file.read_text(encoding="utf-8")
    assert "paired round-for-round stats" in text
    assert "TOTAL" in text
    assert "ADOPT" in text

    captured = capsys.readouterr()
    assert "eval_gate_pool: pooled 1 run dir(s)" in captured.out


def test_main_nonexistent_run_dir_errors(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        eval_gate_pool.main(["--runs", str(tmp_path / "does_not_exist")])
