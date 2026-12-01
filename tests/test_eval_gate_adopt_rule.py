# -*- coding: utf-8 -*-
"""tools/eval_gate.py's evaluate_adopt_rule() -- the --adopt-rule kill_or_aux
fallback added 2026-09-29 (user decision: kill_rounds stays the primary
metric; when it's tied/behind and within bootstrap noise, fall back to a
paired-stats check on cone time (t_att_s) and score margin). evaluate_gate()
itself is never touched by this -- see evaluate_adopt_rule's own docstring
-- so tests/test_bfm_v1.py's direct evaluate_gate(totals) calls are
unaffected; this file only exercises the new wrapper.

Loaded via importlib.util, same technique tests/test_eval_gate_cli.py uses.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel_path: str):
    module_path = _PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_gate = _load("eval_gate_adopt_rule_under_test", "tools/eval_gate.py")
paired_stats = eval_gate.paired_stats


def _totals(crash=0, collision=0, max_g=7.0, kill=0):
    return {"crash_rounds": crash, "collision_rounds": collision, "max_abs_g": max_g, "kill_rounds": kill}


def _paired_total(kill_ci, t_att_ci, margin_ci, n_pairs=30) -> dict:
    """A minimal paired_stats.paired_round_stats()-shaped dict with only the
    fields evaluate_adopt_rule reads (the three CIs)."""
    return {
        "n_pairs": n_pairs,
        "kill": {"mean": 0.0, "sum": 0, "ci": list(kill_ci), "ci_level": 0.95, "n_resamples": 10000},
        "t_att_s": {"mean": 0.0, "sum": 0.0, "ci": list(t_att_ci), "ci_level": 0.95, "n_resamples": 10000},
        "margin": {"mean": 0.0, "sum": 0.0, "ci": list(margin_ci), "ci_level": 0.95, "n_resamples": 10000},
        "candidate": {"kill_total": 0, "t_att_s_total": 0.0, "margin_median": 0.0},
        "baseline": {"kill_total": 0, "t_att_s_total": 0.0, "margin_median": 0.0},
    }


# --------------------------------------------------------------------------
# adopt_rule == "kill": exactly evaluate_gate(), byte-for-byte.
# --------------------------------------------------------------------------


def test_kill_rule_matches_evaluate_gate_exactly():
    totals = {"candidate": _totals(kill=3), "baseline": _totals(kill=5)}
    direct = eval_gate.evaluate_gate(totals)
    via_wrapper = eval_gate.evaluate_adopt_rule(totals, paired_total=None, adopt_rule="kill")
    assert direct == via_wrapper


def test_kill_rule_ignores_paired_total_even_when_aux_would_pass():
    totals = {"candidate": _totals(kill=3), "baseline": _totals(kill=5)}
    paired_total = _paired_total(kill_ci=(-0.1, 0.1), t_att_ci=(1.0, 5.0), margin_ci=(10.0, 50.0))
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total, adopt_rule="kill"
    )
    assert adopt is False  # kill rule never looks at paired_total


# --------------------------------------------------------------------------
# adopt_rule == "kill_or_aux": the three verdicts from the task spec.
# --------------------------------------------------------------------------


def test_kill_or_aux_adopts_directly_when_kill_count_already_improves():
    """Kill improving is still checked first -- aux is never consulted."""
    totals = {"candidate": _totals(kill=6), "baseline": _totals(kill=4)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total=None, adopt_rule="kill_or_aux"
    )
    assert gate_ok is True
    assert adopt is True
    assert reason == ""  # unchanged from the plain-kill ADOPT case


def test_kill_or_aux_adopts_via_aux_when_kill_tied_and_aux_conditions_met():
    totals = {"candidate": _totals(kill=4), "baseline": _totals(kill=4)}
    paired_total = _paired_total(
        kill_ci=(-0.2, 0.2),      # contains 0 -> kill diff is noise
        t_att_ci=(1.5, 8.0),      # lower bound > 0
        margin_ci=(20.0, 300.0),  # lower bound > 0
    )
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total, adopt_rule="kill_or_aux"
    )
    assert gate_ok is True
    assert adopt is True
    assert reason.startswith("ADOPT (aux:")
    assert "kill diff 95% CI" in reason
    assert "t_att_s diff 95% CI" in reason
    assert "margin diff 95% CI" in reason


def test_kill_or_aux_rejects_when_kill_behind_and_aux_not_met():
    totals = {"candidate": _totals(kill=3), "baseline": _totals(kill=5)}
    # kill diff CI does NOT contain 0 (candidate clearly worse on kills too).
    paired_total = _paired_total(kill_ci=(-2.5, -0.5), t_att_ci=(1.0, 5.0), margin_ci=(10.0, 50.0))
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total, adopt_rule="kill_or_aux"
    )
    assert gate_ok is True
    assert adopt is False
    assert "aux rule not met" in reason


def test_kill_or_aux_rejects_when_kill_tied_but_t_att_ci_crosses_zero():
    totals = {"candidate": _totals(kill=4), "baseline": _totals(kill=4)}
    paired_total = _paired_total(kill_ci=(-0.2, 0.2), t_att_ci=(-1.0, 3.0), margin_ci=(20.0, 300.0))
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total, adopt_rule="kill_or_aux"
    )
    assert adopt is False
    assert "aux rule not met" in reason


def test_kill_or_aux_rejects_when_kill_tied_but_margin_ci_crosses_zero():
    totals = {"candidate": _totals(kill=4), "baseline": _totals(kill=4)}
    paired_total = _paired_total(kill_ci=(-0.2, 0.2), t_att_ci=(1.0, 5.0), margin_ci=(-10.0, 300.0))
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total, adopt_rule="kill_or_aux"
    )
    assert adopt is False
    assert "aux rule not met" in reason


def test_kill_or_aux_gate_failure_short_circuits_before_aux():
    totals = {"candidate": _totals(crash=1, kill=10), "baseline": _totals(kill=1)}
    paired_total = _paired_total(kill_ci=(-0.2, 0.2), t_att_ci=(1.0, 5.0), margin_ci=(20.0, 300.0))
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total, adopt_rule="kill_or_aux"
    )
    assert gate_ok is False
    assert adopt is False
    assert "crash_rounds=1" in reason


def test_kill_or_aux_with_no_paired_data_falls_back_to_plain_reject():
    totals = {"candidate": _totals(kill=4), "baseline": _totals(kill=4)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_adopt_rule(
        totals, paired_total=None, adopt_rule="kill_or_aux"
    )
    assert adopt is False
    assert "aux rule skipped" in reason


def test_unknown_adopt_rule_raises():
    totals = {"candidate": _totals(kill=1), "baseline": _totals(kill=4)}
    import pytest
    with pytest.raises(ValueError):
        eval_gate.evaluate_adopt_rule(totals, paired_total=None, adopt_rule="not_a_rule")


# --------------------------------------------------------------------------
# run_eval()/render_table() wiring: adopt_rule flows through to the report,
# and render_table renders the paired section + doesn't choke when a
# pre-existing-style report (no "paired" key) is passed in.
# --------------------------------------------------------------------------


def test_run_eval_default_adopt_rule_is_kill_and_report_has_paired_section(tmp_path, monkeypatch):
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
        opponents=("bfm_v0",), distances_ft=(3000.0,),
    )
    assert report["meta"]["adopt_rule"] == "kill"  # run_eval's own default, unchanged behaviour
    assert report["paired"]["total"]["n_pairs"] == 0  # no per_round from the stub _run_cell
    table = eval_gate.render_table(report)
    assert "paired round-for-round stats" in table


def test_render_table_without_paired_key_does_not_crash():
    report = {
        "meta": {
            "candidate_spec": "c", "baseline_spec": "b", "rounds_per_cell": 1, "seed": 0,
            "score_preset": None, "quick": True, "opponents": ["straight"], "distances_ft": [3000.0],
            "geometry": None,
        },
        "cells": {
            "candidate": {"straight_3000ft": {
                "rounds": 1, "kill_rounds": 0, "cone_any_rounds": 0, "min_alt_ft": 9000.0,
                "max_abs_g": 1.0, "crash_rounds": 0, "collision_rounds": 0, "opponent_touchdown_rounds": 0,
            }},
            "baseline": {"straight_3000ft": {
                "rounds": 1, "kill_rounds": 0, "cone_any_rounds": 0, "min_alt_ft": 9000.0,
                "max_abs_g": 1.0, "crash_rounds": 0, "collision_rounds": 0, "opponent_touchdown_rounds": 0,
            }},
        },
        "totals": {
            "candidate": {"rounds": 1, "kill_rounds": 0, "cone_any_rounds": 0, "min_alt_ft": 9000.0,
                          "max_abs_g": 1.0, "crash_rounds": 0, "collision_rounds": 0, "opponent_touchdown_rounds": 0},
            "baseline": {"rounds": 1, "kill_rounds": 0, "cone_any_rounds": 0, "min_alt_ft": 9000.0,
                         "max_abs_g": 1.0, "crash_rounds": 0, "collision_rounds": 0, "opponent_touchdown_rounds": 0},
        },
        "gate_ok": True, "gate_reasons": [], "adopt": True, "verdict_reason": "",
    }
    table = eval_gate.render_table(report)  # must not raise KeyError on missing "paired"
    assert "paired round-for-round stats" not in table
    assert table.splitlines()[-1] == "ADOPT"
