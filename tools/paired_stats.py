# -*- coding: utf-8 -*-
"""paired_stats.py -- pure round-for-round paired statistics for eval_gate.py
and eval_gate_pool.py.

Motivation (2026-09-29 user decision): kill_rounds stays the primary adopt
metric, but each eval_gate.py cell only runs ~10 rounds per side, so a 1-2
kill difference is often within noise. When the kill count alone does not
clearly favor the candidate, two auxiliary metrics -- total time in the
attack cone (``t_att_s``) and per-round score margin (``a.s_total -
b.s_total``) -- are used as a secondary signal, backed by a bootstrap
confidence interval on the round-for-round *difference* rather than raw
per-side means, because candidate and baseline share the same seed in every
cell (see eval_gate.py's module docstring) and are therefore naturally
paired: differencing first removes the shared per-round variance (a hard
opponent round makes both sides' raw numbers move together), which is
exactly what pairs a bootstrap is for.

No simulation, no I/O -- this module only reduces an already-assembled list
of ``PairedRound`` to summary statistics, so it is usable both by
eval_gate.py (built from live ``RoundResult`` objects during a fresh run)
and eval_gate_pool.py (rebuilt by re-reading round_*.json files from one or
more existing run directories).
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

BOOTSTRAP_N_RESAMPLES = 10000
# Fixed so the same input always reproduces the same CI (task requirement).
BOOTSTRAP_SEED = 20260929
BOOTSTRAP_CI_LEVEL = 0.95


class PairedRound(NamedTuple):
    """One round-for-round pairing: candidate's round N vs baseline's round
    N in the same cell (same opponent/distance/seed -- see eval_gate.py's
    module docstring for why this pairing is valid)."""

    opponent: str
    cell_key: str
    round_index: int
    candidate_kill: int  # 0/1, same test as compare_agents.aggregate_side: s_kill > 0.0
    baseline_kill: int
    candidate_t_att_s: float
    baseline_t_att_s: float
    candidate_margin: float  # this round's a.s_total - b.s_total
    baseline_margin: float


def _bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
) -> Tuple[float, float]:
    """Percentile-method bootstrap CI on the mean of ``deltas``, resampling
    whole rounds (with replacement) ``n_resamples`` times. ``seed`` is fixed
    by the caller so the same input always reproduces the same CI. Returns
    ``(nan, nan)`` for an empty input (nothing to resample)."""
    n = len(deltas)
    if n == 0:
        return (float("nan"), float("nan"))
    arr = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    resample_means = arr[idx].mean(axis=1)
    alpha = 1.0 - ci_level
    lo = float(np.percentile(resample_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(resample_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _delta_summary(
    deltas: Sequence[float],
    *,
    n_resamples: int,
    seed: int,
    ci_level: float,
) -> Dict[str, Any]:
    n = len(deltas)
    mean = statistics.fmean(deltas) if n else float("nan")
    total = sum(deltas)
    lo, hi = _bootstrap_ci(deltas, n_resamples=n_resamples, seed=seed, ci_level=ci_level)
    return {
        "mean": mean,
        "sum": total,
        "ci": [lo, hi],
        "ci_level": ci_level,
        "n_resamples": n_resamples,
    }


def paired_round_stats(
    pairs: Sequence[PairedRound],
    *,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
) -> Dict[str, Any]:
    """Reduce a list of ``PairedRound`` to: for each of the three deltas
    (kill, t_att_s, margin) -- mean, sum, and a 95% bootstrap CI on the
    per-round difference; plus, for each side separately -- total kills,
    total cone (t_att_s) seconds, and median per-round margin. Safe to call
    with an empty ``pairs`` (returns NaN CIs / medians, 0 totals) -- callers
    that could not reconstruct any paired rounds (e.g. a monkeypatched
    ``_run_cell`` in tests that doesn't produce per-round detail) degrade
    gracefully instead of crashing.
    """
    n = len(pairs)
    kill_deltas = [p.candidate_kill - p.baseline_kill for p in pairs]
    t_att_deltas = [p.candidate_t_att_s - p.baseline_t_att_s for p in pairs]
    margin_deltas = [p.candidate_margin - p.baseline_margin for p in pairs]

    candidate_margins = [p.candidate_margin for p in pairs]
    baseline_margins = [p.baseline_margin for p in pairs]

    kwargs = dict(n_resamples=n_resamples, seed=seed, ci_level=ci_level)
    return {
        "n_pairs": n,
        "kill": _delta_summary(kill_deltas, **kwargs),
        "t_att_s": _delta_summary(t_att_deltas, **kwargs),
        "margin": _delta_summary(margin_deltas, **kwargs),
        "candidate": {
            "kill_total": sum(p.candidate_kill for p in pairs),
            "t_att_s_total": sum(p.candidate_t_att_s for p in pairs),
            "margin_median": statistics.median(candidate_margins) if candidate_margins else float("nan"),
        },
        "baseline": {
            "kill_total": sum(p.baseline_kill for p in pairs),
            "t_att_s_total": sum(p.baseline_t_att_s for p in pairs),
            "margin_median": statistics.median(baseline_margins) if baseline_margins else float("nan"),
        },
    }


def group_by_opponent(pairs: Sequence[PairedRound]) -> Dict[str, List[PairedRound]]:
    """Groups ``pairs`` by ``PairedRound.opponent``, preserving first-seen
    opponent order (dict insertion order) -- used by both eval_gate.py and
    eval_gate_pool.py to build the "one line per opponent" report section."""
    grouped: Dict[str, List[PairedRound]] = {}
    for p in pairs:
        grouped.setdefault(p.opponent, []).append(p)
    return grouped
