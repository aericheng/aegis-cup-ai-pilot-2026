# -*- coding: utf-8 -*-
"""tools/paired_stats.py -- pure round-for-round paired statistics (mean,
sum, bootstrap CI on the candidate-baseline delta, plus each side's own
kill/cone-time/margin totals) used by eval_gate.py's paired-stats section
and the --adopt-rule kill_or_aux fallback, and by tools/eval_gate_pool.py.

Loaded via importlib.util, same technique tests/test_eval_gate_cli.py uses
for eval_gate.py (tools/ has no __init__.py).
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


paired_stats = _load("paired_stats_under_test", "tools/paired_stats.py")
PairedRound = paired_stats.PairedRound


def _pair(
    opponent: str = "opp",
    cell_key: str = "opp_3000ft",
    round_index: int = 0,
    candidate_kill: int = 0,
    baseline_kill: int = 0,
    candidate_t_att_s: float = 0.0,
    baseline_t_att_s: float = 0.0,
    candidate_margin: float = 0.0,
    baseline_margin: float = 0.0,
) -> PairedRound:
    return PairedRound(
        opponent=opponent,
        cell_key=cell_key,
        round_index=round_index,
        candidate_kill=candidate_kill,
        baseline_kill=baseline_kill,
        candidate_t_att_s=candidate_t_att_s,
        baseline_t_att_s=baseline_t_att_s,
        candidate_margin=candidate_margin,
        baseline_margin=baseline_margin,
    )


# --------------------------------------------------------------------------
# Bootstrap CI: reproducibility + known small-input behaviour.
# --------------------------------------------------------------------------


def test_bootstrap_ci_reproducible_same_input_same_seed():
    deltas = [1.0, -2.0, 3.5, 0.0, -1.0, 2.0, 4.0, -3.0]
    ci_1 = paired_stats._bootstrap_ci(deltas)
    ci_2 = paired_stats._bootstrap_ci(deltas)
    assert ci_1 == ci_2


def test_bootstrap_ci_different_seed_can_differ():
    deltas = [1.0, -2.0, 3.5, 0.0, -1.0, 2.0, 4.0, -3.0]
    ci_default_seed = paired_stats._bootstrap_ci(deltas)
    ci_other_seed = paired_stats._bootstrap_ci(deltas, seed=123)
    # Not a hard guarantee for any input, but true for this one -- confirms
    # the seed actually drives the resampling instead of being ignored.
    assert ci_default_seed != ci_other_seed


def test_bootstrap_ci_all_identical_zero_is_exactly_zero_zero():
    deltas = [0.0, 0.0, 0.0, 0.0, 0.0]
    lo, hi = paired_stats._bootstrap_ci(deltas)
    assert lo == 0.0
    assert hi == 0.0


def test_bootstrap_ci_all_positive_has_positive_lower_bound():
    deltas = [1.0, 2.0, 1.5, 3.0, 0.5]
    lo, hi = paired_stats._bootstrap_ci(deltas)
    assert lo > 0.0
    assert hi > 0.0


def test_bootstrap_ci_all_negative_has_negative_upper_bound():
    deltas = [-1.0, -2.0, -1.5, -3.0, -0.5]
    lo, hi = paired_stats._bootstrap_ci(deltas)
    assert lo < 0.0
    assert hi < 0.0


def test_bootstrap_ci_empty_input_returns_nan():
    lo, hi = paired_stats._bootstrap_ci([])
    assert lo != lo  # NaN != NaN
    assert hi != hi


# --------------------------------------------------------------------------
# paired_round_stats(): totals/means/sums/medians on a hand-computable input.
# --------------------------------------------------------------------------


def test_paired_round_stats_hand_computed_totals():
    pairs: List[PairedRound] = [
        _pair(candidate_kill=1, baseline_kill=0, candidate_t_att_s=5.0, baseline_t_att_s=2.0,
              candidate_margin=90.0, baseline_margin=30.0),
        _pair(candidate_kill=0, baseline_kill=1, candidate_t_att_s=1.0, baseline_t_att_s=6.0,
              candidate_margin=15.0, baseline_margin=115.0),
        _pair(candidate_kill=0, baseline_kill=0, candidate_t_att_s=3.0, baseline_t_att_s=3.0,
              candidate_margin=20.0, baseline_margin=20.0),
    ]
    stats = paired_stats.paired_round_stats(pairs)

    assert stats["n_pairs"] == 3
    assert stats["candidate"]["kill_total"] == 1
    assert stats["baseline"]["kill_total"] == 1
    assert stats["candidate"]["t_att_s_total"] == 9.0
    assert stats["baseline"]["t_att_s_total"] == 11.0
    assert stats["candidate"]["margin_median"] == 20.0  # median of [90, 15, 20]
    assert stats["baseline"]["margin_median"] == 30.0  # median of [30, 115, 20]

    # kill deltas: [+1, -1, 0] -> mean 0, sum 0
    assert stats["kill"]["mean"] == 0.0
    assert stats["kill"]["sum"] == 0
    # t_att deltas: [+3, -5, 0] -> sum -2, mean -2/3
    assert stats["t_att_s"]["sum"] == -2.0
    assert abs(stats["t_att_s"]["mean"] - (-2.0 / 3.0)) < 1e-9
    # margin deltas: [+60, -100, 0] -> sum -40
    assert stats["margin"]["sum"] == -40.0


def test_paired_round_stats_empty_input_degrades_gracefully():
    stats = paired_stats.paired_round_stats([])
    assert stats["n_pairs"] == 0
    assert stats["candidate"]["kill_total"] == 0
    assert stats["candidate"]["t_att_s_total"] == 0
    assert stats["candidate"]["margin_median"] != stats["candidate"]["margin_median"]  # NaN
    lo, hi = stats["kill"]["ci"]
    assert lo != lo and hi != hi  # NaN


def test_paired_round_stats_is_reproducible():
    pairs = [_pair(candidate_kill=1, baseline_kill=0, candidate_t_att_s=1.0, baseline_t_att_s=0.5,
                    candidate_margin=10.0, baseline_margin=5.0) for _ in range(20)]
    stats_1 = paired_stats.paired_round_stats(pairs)
    stats_2 = paired_stats.paired_round_stats(pairs)
    assert stats_1["kill"]["ci"] == stats_2["kill"]["ci"]
    assert stats_1["t_att_s"]["ci"] == stats_2["t_att_s"]["ci"]
    assert stats_1["margin"]["ci"] == stats_2["margin"]["ci"]


# --------------------------------------------------------------------------
# group_by_opponent(): groups + preserves first-seen order.
# --------------------------------------------------------------------------


def test_group_by_opponent_groups_and_preserves_order():
    pairs = [
        _pair(opponent="b_opp", cell_key="b_opp_3000ft"),
        _pair(opponent="a_opp", cell_key="a_opp_3000ft"),
        _pair(opponent="b_opp", cell_key="b_opp_6000ft"),
    ]
    grouped = paired_stats.group_by_opponent(pairs)
    assert list(grouped.keys()) == ["b_opp", "a_opp"]  # first-seen order, not sorted
    assert len(grouped["b_opp"]) == 2
    assert len(grouped["a_opp"]) == 1
