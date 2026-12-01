# -*- coding: utf-8 -*-
"""eval_gate.py -- fixed evaluation set + adopt/reject gate for a bfm_v1
switch combination, vs. a baseline (default bfm_v0).

Motivation: docs/bfm-v1-diagnosis.md §4's four suggestions are meant to be
validated *one at a time* (see docs/bfm-v1-scaffold.md), each in isolation,
with v0 always kept as the untouched reference. This tool answers "is this
one candidate spec safe and actually better than the baseline, on a fixed,
reproducible evaluation set" with a single pass/fail line, so the user does
not have to eyeball ``tools/compare_agents.py`` tables by hand every time.
It never touches ``arena/agents/*.py`` control logic -- like
``compare_agents.py`` (reused directly, not reimplemented -- see
``_load_compare_agents`` below), it only *runs* existing agents via
``arena.match.run_match``.

Evaluation grid (no random sampling -- every cell uses the *same* top-level
``--seed`` so candidate and baseline are paired round-for-round in every
cell exactly like ``compare_agents.py``'s X/Y, and ``--init-dist``/
``init_dist_random=False`` fixes the distance per cell instead of letting
``ArenaConfig`` draw 3k/6k/9k at random):

    opponent   in {straight, safe_official_sac, self}   (default; override with --opponents)
    init_dist  in {3000, 6000, 9000} ft                 (default; override with --distances)
    -> opponents x distances cells, each run ``--rounds`` times (``--quick``: 1)

The 3x3 defaults above are unchanged from the original fixed grid (so
no-args callers/tests see byte-identical output); ``--opponents`` (comma-
separated agent specs, same ``name``/``name:field=value,...`` syntax as
``--candidate``) and ``--distances`` (comma-separated feet) widen the grid
to any size. ``--geometry`` (2026-09-26 addition) passes through to
``ArenaConfig.init_geometry`` (default: ArenaConfig's own default,
``beam_passing``) the same way ``arena/cli.py --geometry`` does.

"self": the opponent is a *second, independent instance built from the same
agent spec as the side under test* -- i.e. candidate's "self" cell is
candidate-spec vs candidate-spec, baseline's "self" cell is baseline-spec vs
baseline-spec (not candidate vs baseline -- that comparison is what
``compare_agents.py`` is for). This is an explicit design assumption (the
task's own wording is ambiguous); see docs/bfm-v1-scaffold.md. Its B-side
safety accounting (crash/min_alt/max_g folded into the gated totals) is
unchanged. An explicit ``bfm_v1``-prefixed ``--opponents`` entry (not
"self") gets its B-side touchdowns counted into a separate, purely
informational ``opponent_touchdown_rounds`` field/total instead -- per
task wording, this must NOT feed the gate, which continues to look only at
the candidate side plus "self"'s B side (see ``_run_cell``).

Per-cell metrics (side "a", same convention as ``compare_agents.py``):
kill_rounds (cumulative >=3s in the attack cone, ``SideScore.s_kill>0``),
cone_any_rounds (any time in the cone at all, ``t_att_s>0``, same test as
``tools/regress.py``'s ``_cone_any_rounds``), min_alt_ft, max_abs_g,
crash_rounds (direct per-round CSV altitude touchdown determination,
``compare_agents.aggregate_side``'s own definition), collision_rounds
(``RoundResult.reason == "collision"``).

Gate (checked against candidate's totals across *all* grid cells only --
baseline is not gated, it is only the kill-count reference):
crash_rounds_total == 0, collision_rounds_total == 0, max_abs_g <= 9.0.

2026-11-02 policy exception (gate logic unchanged): the finals candidate
``korea_gylee20k_rg`` (RamGuardWrapper(KoreaPPOAgent), no SafetyWrapper) has
no G-limit layer, so the ``max_abs_g <= 9.0`` gate (``G_LIMIT_GATE``; there is
no command-line flag to change it) necessarily FAILs for it. Above 9 G the
rules only deduct W_G = 100 points per second (docs/arena-spec.md Q3/Q15),
not a disqualification; the adoption decision for that candidate rests on the
HOST replica and tools/compare_agents.py, not on this gate -- see
runs/korea-switch-2026-11-02/CHANGES.md.

Adopt condition: gate passes AND candidate's total kill_rounds (summed
across all cells) > baseline's total kill_rounds. Prints ``ADOPT`` or
``REJECT: <reason>`` as the final line; writes ``summary.txt``/
``summary.json`` to ``--out``; exits non-zero on REJECT.

Paired round-for-round stats + auxiliary adopt rule (2026-09-29 addition):
with only ~10 rounds per cell, a 1-2 kill difference can be noise rather
than a real improvement. ``--adopt-rule kill_or_aux`` (the default) keeps
kill_rounds as the primary metric, but when it does not clearly favor the
candidate, falls back to a bootstrap-CI check on two auxiliary,
round-for-round-paired metrics (cone time ``t_att_s`` and score margin) --
see ``tools/paired_stats.py`` and ``evaluate_adopt_rule()``. ``--adopt-rule
kill`` keeps the exact pre-2026-09-29 behaviour. The paired stats
themselves (TOTAL + one line per opponent) are always computed and reported
regardless of which rule is selected; ``tools/eval_gate_pool.py`` recomputes
the same stats by re-reading round_*.json/csv from one or more existing
``--out`` directories, for pooling separate seeds of the same grid.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena.config import ArenaConfig  # noqa: E402
from arena.geometry import FT2M  # noqa: E402
from arena.match import run_match  # noqa: E402


def _load_compare_agents():
    """Same technique ``tests/test_compare_agents.py`` uses (``tools/`` has
    no ``__init__.py``, so this is not an importable package): load
    ``compare_agents.py`` by file path and reuse its ``build_agent``/
    ``aggregate_side``/``parse_agent_spec`` directly rather than
    reimplementing agent-spec parsing or per-round CSV reduction here."""
    module_path = Path(__file__).resolve().parent / "compare_agents.py"
    spec = importlib.util.spec_from_file_location("compare_agents", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


compare_agents = _load_compare_agents()


def _load_paired_stats():
    """Same file-path-loading technique as ``_load_compare_agents`` above
    (``tools/`` has no ``__init__.py``) -- reuses ``paired_stats.py``'s pure
    ``PairedRound``/``paired_round_stats``/``group_by_opponent`` rather than
    reimplementing the bootstrap CI here."""
    module_path = Path(__file__).resolve().parent / "paired_stats.py"
    spec = importlib.util.spec_from_file_location("paired_stats", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


paired_stats = _load_paired_stats()

# 2026-09-29 user decision: kill_rounds stays the primary adopt metric; when
# it is tied/behind, --adopt-rule kill_or_aux allows ADOPT via an auxiliary
# check (cone time + score margin) *only if* the kill difference itself is
# within bootstrap noise -- see evaluate_adopt_rule() below. The final rule
# is still pending the 10/03 official weights, hence this stays opt-in
# (--adopt-rule, default kill_or_aux) rather than folded into evaluate_gate.
ADOPT_RULES: Tuple[str, ...] = ("kill", "kill_or_aux")

# 2026-09-26: these were a fixed 3x3 grid; kept as the --opponents/--distances
# defaults (so no-args callers/tests see byte-identical behaviour) but the
# grid itself is now caller-configurable -- see run_eval()/build_arg_parser().
DEFAULT_OPPONENTS: Tuple[str, ...] = ("straight", "safe_official_sac", "self")
DEFAULT_DISTANCES_FT: Tuple[float, ...] = (3000.0, 6000.0, 9000.0)
# 2026-11-02 policy exception: the finals candidate korea_gylee20k_rg has no G-limit layer and always FAILs this gate;
# over 9 G the rules only deduct W_G=100/s (docs/arena-spec.md Q3/Q15). Its adoption rests on the HOST replica and
# tools/compare_agents.py, see runs/korea-switch-2026-11-02/CHANGES.md. The gate itself is deliberately unchanged.
G_LIMIT_GATE = 9.0

_PATH_UNSAFE_CHARS = str.maketrans({c: "_" for c in ':<>"|?*\\/'})


def _sanitize_for_path(label: str) -> str:
    """Windows-safe version of a cell key used as a directory name.
    ``--opponents`` accepts arbitrary agent specs (``name:field=value,...``);
    ``:`` alone is enough to break ``Path.mkdir`` on Windows, so this is a
    no-op for the default opponent labels (plain names, no ``:``) and only
    matters for spec-style ``--opponents`` values."""
    return label.translate(_PATH_UNSAFE_CHARS)


def _cone_any_rounds(results) -> int:
    """Same test as tools/regress.py's ``_cone_any_rounds``: any time in the
    cone at all this round (not the 3s cumulative kill condition)."""
    return sum(1 for r in results if r.scores["a"].t_att_s > 0.0)


def _run_cell(
    side_spec: str,
    opponent_label: str,
    dist_ft: float,
    n_rounds: int,
    seed: Optional[int],
    score_preset: Optional[str],
    geometry: Optional[str],
    out_dir: Path,
) -> Dict[str, Any]:
    cfg = ArenaConfig() if score_preset is None else ArenaConfig(score_preset=score_preset)
    cfg.init_dist_ft = dist_ft
    cfg.init_dist_random = False  # fixed distance, no 3k/6k/9k random draw
    if geometry is not None:
        cfg.init_geometry = geometry  # else keep ArenaConfig's own default (beam_passing)

    agent = compare_agents.build_agent(side_spec)
    opponent_spec = side_spec if opponent_label == "self" else opponent_label
    opponent_agent = compare_agents.build_agent(opponent_spec)

    results, _summary = run_match(cfg, agent, opponent_agent, n_rounds=n_rounds, seed=seed, out_dir=out_dir)
    csv_paths = [out_dir / f"round_{i}.csv" for i in range(len(results))]
    crash_alt_ft = cfg.crash_alt_m / FT2M
    agg = compare_agents.aggregate_side(results, csv_paths, cfg.dt, crash_alt_ft)
    min_alt_ft = agg["min_alt_ft"]
    max_abs_g = agg["max_abs_g"]
    crash_rounds = agg["crash_rounds"]
    opponent_touchdown_rounds = 0

    if opponent_label == "self":
        # Side b is the same spec under test, so its safety outcomes count
        # against the gate too (2026-09-25: runs/eval-gate-kp022-2026-09-25
        # self_9000ft round_8 was a side-b crash the a-only aggregate missed).
        # A round where both sides crash still counts once. kill/cone_any
        # stay side-a only so candidate and baseline are counted alike.
        stats = [compare_agents._csv_round_stats(p, crash_alt_ft) for p in csv_paths]
        crash_rounds = sum(1 for s in stats if s["crash_a"] or s["crash_b"])
        min_alt_ft = min(min_alt_ft, min((_min_b_alt_ft(p) for p in csv_paths), default=float("nan")))
        max_abs_g = max(max_abs_g, max((r.max_g_b for r in results), default=0.0))
    elif compare_agents.parse_agent_spec(opponent_spec)[0] == "bfm_v1":
        # 2026-09-26 (--opponents generalization): an explicit bfm_v1
        # opponent (not "self") is also part of the "side b may touch the
        # ground" tested series, so its B-side touchdowns are reported for
        # visibility -- but, per the task's explicit "gate only looks at
        # candidate side + self's B side", this must NOT feed crash_rounds/
        # min_alt_ft/max_abs_g (those still drive evaluate_gate). Kept as a
        # separate informational field/total instead. Not extended to any
        # other opponent (straight/safe_official_sac/bfm_v0/official_sac).
        stats = [compare_agents._csv_round_stats(p, crash_alt_ft) for p in csv_paths]
        opponent_touchdown_rounds = sum(1 for s in stats if s["crash_b"])

    return {
        "rounds": agg["rounds"],
        "kill_rounds": agg["kill_rounds"],
        "cone_any_rounds": _cone_any_rounds(results),
        "min_alt_ft": min_alt_ft,
        "max_abs_g": max_abs_g,
        "crash_rounds": crash_rounds,
        "collision_rounds": agg["collision_rounds"],
        "opponent_touchdown_rounds": opponent_touchdown_rounds,
        # Per-round side-a detail for paired_stats.PairedRound (2026-09-29,
        # see run_eval's _build_paired_rounds) -- not read by evaluate_gate
        # or any pre-existing caller, only by the new paired-stats section.
        "per_round": _per_round_detail(results),
    }


def _per_round_detail(results) -> List[Dict[str, Any]]:
    """Side-a kill/cone-time/margin for each round, in round order -- the
    raw material ``run_eval`` pairs candidate against baseline round-for-
    round (same cell, same index -> same seed) to build ``PairedRound``s.
    ``kill`` uses the same ``s_kill > 0.0`` test as ``aggregate_side``'s
    ``kill_rounds``; ``margin`` is this round's ``a.s_total - b.s_total``."""
    return [
        {
            "kill": 1 if r.scores["a"].s_kill > 0.0 else 0,
            "t_att_s": r.scores["a"].t_att_s,
            "margin": r.scores["a"].s_total - r.scores["b"].s_total,
        }
        for r in results
    ]


def _min_b_alt_ft(csv_path: Path) -> float:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return min((float(row["b_own_alt_ft"]) for row in csv.DictReader(f)), default=float("nan"))


def evaluate_gate(totals: Dict[str, Dict[str, Any]]) -> Tuple[bool, bool, str, List[str]]:
    """Pure gate/adopt decision from already-aggregated totals (no
    simulation, no I/O -- unit-testable with fake data, see
    ``tests/test_bfm_v1.py``'s ADOPT/REJECT cases).

    ``totals`` -- ``{"candidate": {...}, "baseline": {...}}``, each with at
    least ``crash_rounds``/``collision_rounds``/``max_abs_g``/``kill_rounds``
    (the same shape ``run_eval``'s internal ``_totals`` produces).

    Gate is checked against ``candidate`` only (baseline is only the
    kill-count reference, never gated itself -- see module docstring).
    Adopt requires the gate to pass *and* candidate's total kill_rounds to
    exceed baseline's.

    Returns ``(gate_ok, adopt, verdict_reason, gate_reasons)``:
    ``verdict_reason`` is the REJECT explanation (empty string on ADOPT),
    ``gate_reasons`` is the possibly-empty list of individual gate failures
    (kept separate so a caller can report "gate failed for these N reasons"
    vs. "gate passed but kill count did not improve" distinctly).
    """
    candidate = totals["candidate"]
    baseline = totals["baseline"]

    gate_reasons: List[str] = []
    if candidate["crash_rounds"] != 0:
        gate_reasons.append(f"candidate crash_rounds={candidate['crash_rounds']} (must be 0)")
    if candidate["collision_rounds"] != 0:
        gate_reasons.append(f"candidate collision_rounds={candidate['collision_rounds']} (must be 0)")
    if candidate["max_abs_g"] > G_LIMIT_GATE:
        gate_reasons.append(f"candidate max|G|={candidate['max_abs_g']:.2f} (must be <= {G_LIMIT_GATE})")
    gate_ok = not gate_reasons

    adopt = False
    verdict_reason = ""
    if not gate_ok:
        verdict_reason = "; ".join(gate_reasons)
    elif candidate["kill_rounds"] <= baseline["kill_rounds"]:
        verdict_reason = (
            f"candidate kill_rounds={candidate['kill_rounds']} <= baseline kill_rounds={baseline['kill_rounds']}"
        )
    else:
        adopt = True

    return gate_ok, adopt, verdict_reason, gate_reasons


def evaluate_adopt_rule(
    totals: Dict[str, Dict[str, Any]],
    paired_total: Optional[Dict[str, Any]],
    adopt_rule: str = "kill",
) -> Tuple[bool, bool, str, List[str]]:
    """Wraps ``evaluate_gate`` unchanged (never modifies its behaviour or
    contract -- see ``tests/test_bfm_v1.py``'s direct ``evaluate_gate(totals)``
    calls, which must keep passing byte-for-byte) and, for
    ``adopt_rule == "kill_or_aux"`` only, adds a fallback: when the gate
    passes but candidate's kill_rounds does not exceed baseline's (the one
    case ``evaluate_gate`` rejects on kill count alone), ADOPT anyway if
    ``paired_total`` (a ``paired_stats.paired_round_stats()`` result, pooled
    across the whole eval) shows the kill difference itself is within
    bootstrap noise *and* both auxiliary metrics (cone time, score margin)
    have a 95% CI strictly above zero in the candidate's favor -- 2026-09-29
    user decision (kill remains the primary metric; this only covers the
    "not enough rounds to tell" case).

    ``adopt_rule == "kill"`` (the default) is exactly ``evaluate_gate``'s
    own decision, unchanged. Returns the same 4-tuple shape as
    ``evaluate_gate`` (kept at 4 elements deliberately, so this can be used
    as a drop-in in ``run_eval``/``main`` without widening the contract).
    """
    gate_ok, adopt, verdict_reason, gate_reasons = evaluate_gate(totals)
    if adopt_rule == "kill" or adopt or not gate_ok:
        return gate_ok, adopt, verdict_reason, gate_reasons
    if adopt_rule not in ADOPT_RULES:
        raise ValueError(f"unknown adopt_rule {adopt_rule!r} (choices: {ADOPT_RULES})")

    if paired_total is None or paired_total["n_pairs"] == 0:
        return gate_ok, adopt, f"{verdict_reason} (aux rule skipped: no paired rounds available)", gate_reasons

    kill_lo, kill_hi = paired_total["kill"]["ci"]
    t_att_lo, _t_att_hi = paired_total["t_att_s"]["ci"]
    margin_lo, _margin_hi = paired_total["margin"]["ci"]
    kill_is_noise = kill_lo <= 0.0 <= kill_hi
    t_att_favors_candidate = t_att_lo > 0.0
    margin_favors_candidate = margin_lo > 0.0

    ci_summary = (
        f"kill diff 95% CI=[{kill_lo:+.3f}, {kill_hi:+.3f}], "
        f"t_att_s diff 95% CI=[{t_att_lo:+.3f}, {_t_att_hi:+.3f}], "
        f"margin diff 95% CI=[{margin_lo:+.3f}, {_margin_hi:+.3f}]"
    )
    if kill_is_noise and t_att_favors_candidate and margin_favors_candidate:
        return (
            gate_ok,
            True,
            f"ADOPT (aux: kill diff within noise but t_att_s and margin both favor candidate; {ci_summary})",
            gate_reasons,
        )
    return (
        gate_ok,
        False,
        f"{verdict_reason}; aux rule not met ({ci_summary})",
        gate_reasons,
    )


def _combine_cell_totals(cell_values: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Sums/reduces one side's per-cell dicts (``_run_cell``'s return shape)
    into the same totals shape ``evaluate_gate``/``evaluate_adopt_rule``
    read. Extracted from ``run_eval``'s previous inline closure so
    ``tools/eval_gate_pool.py`` can reuse it verbatim against cells rebuilt
    from existing run directories instead of reimplementing this reduction."""
    return {
        "rounds": sum(c["rounds"] for c in cell_values),
        "kill_rounds": sum(c["kill_rounds"] for c in cell_values),
        "cone_any_rounds": sum(c["cone_any_rounds"] for c in cell_values),
        "min_alt_ft": min((c["min_alt_ft"] for c in cell_values), default=float("nan")),
        "max_abs_g": max((c["max_abs_g"] for c in cell_values), default=0.0),
        "crash_rounds": sum(c["crash_rounds"] for c in cell_values),
        "collision_rounds": sum(c["collision_rounds"] for c in cell_values),
        # informational only (see _run_cell) -- not read by evaluate_gate.
        "opponent_touchdown_rounds": sum(c["opponent_touchdown_rounds"] for c in cell_values),
    }


def _build_paired_rounds(
    cells: Dict[str, Dict[str, Dict[str, Any]]],
    opponents: Sequence[str],
    distances_ft: Sequence[float],
) -> List[Any]:
    """Round-for-round candidate/baseline pairing (see paired_stats.py's
    module docstring for why this pairing is valid): for each
    opponent/distance cell, zips candidate's and baseline's ``per_round``
    lists by index (same index -> same seed -> paired rounds). A cell
    missing ``per_round`` (e.g. a test's monkeypatched ``_run_cell`` stub
    that only returns the old aggregate-dict shape) contributes zero pairs
    instead of raising -- the paired-stats section degrades to "no data"
    rather than breaking pre-existing callers."""
    pairs: List[Any] = []
    for opponent_label in opponents:
        for dist_ft in distances_ft:
            cell_key = f"{opponent_label}_{int(dist_ft)}ft"
            cand_rounds = cells["candidate"].get(cell_key, {}).get("per_round", [])
            base_rounds = cells["baseline"].get(cell_key, {}).get("per_round", [])
            for round_index, (c, b) in enumerate(zip(cand_rounds, base_rounds)):
                pairs.append(
                    paired_stats.PairedRound(
                        opponent=opponent_label,
                        cell_key=cell_key,
                        round_index=round_index,
                        candidate_kill=c["kill"],
                        baseline_kill=b["kill"],
                        candidate_t_att_s=c["t_att_s"],
                        baseline_t_att_s=b["t_att_s"],
                        candidate_margin=c["margin"],
                        baseline_margin=b["margin"],
                    )
                )
    return pairs


def run_eval(
    candidate_spec: str,
    baseline_spec: str,
    rounds: int,
    seed: Optional[int],
    score_preset: Optional[str],
    out_dir: Path,
    quick: bool = False,
    opponents: Sequence[str] = DEFAULT_OPPONENTS,
    distances_ft: Sequence[float] = DEFAULT_DISTANCES_FT,
    geometry: Optional[str] = None,
    adopt_rule: str = "kill",
) -> Dict[str, Any]:
    n_rounds = 1 if quick else rounds
    sides = {"candidate": candidate_spec, "baseline": baseline_spec}
    cells: Dict[str, Dict[str, Dict[str, Any]]] = {"candidate": {}, "baseline": {}}

    for side_name, side_spec in sides.items():
        for opponent_label in opponents:
            for dist_ft in distances_ft:
                cell_key = f"{opponent_label}_{int(dist_ft)}ft"
                cell_dir = out_dir / side_name / _sanitize_for_path(cell_key)
                print(
                    f"[eval_gate] {side_name} ({side_spec!r}) vs {opponent_label!r} "
                    f"@ {int(dist_ft)} ft: {n_rounds} round(s), seed={seed}"
                )
                cells[side_name][cell_key] = _run_cell(
                    side_spec, opponent_label, dist_ft, n_rounds, seed, score_preset, geometry, cell_dir
                )

    totals = {
        "candidate": _combine_cell_totals(list(cells["candidate"].values())),
        "baseline": _combine_cell_totals(list(cells["baseline"].values())),
    }

    # Paired round-for-round stats (2026-09-29, see paired_stats.py's module
    # docstring) -- always computed and reported regardless of --adopt-rule
    # (only *whether the verdict uses it* depends on adopt_rule).
    all_pairs = _build_paired_rounds(cells, opponents, distances_ft)
    paired_total = paired_stats.paired_round_stats(all_pairs)
    paired_by_opponent = {
        opponent_label: paired_stats.paired_round_stats(opponent_pairs)
        for opponent_label, opponent_pairs in paired_stats.group_by_opponent(all_pairs).items()
    }

    gate_ok, adopt, verdict_reason, gate_reasons = evaluate_adopt_rule(totals, paired_total, adopt_rule)

    return {
        "meta": {
            "candidate_spec": candidate_spec,
            "baseline_spec": baseline_spec,
            "rounds_per_cell": n_rounds,
            "seed": seed,
            "score_preset": score_preset,
            "quick": quick,
            "opponents": list(opponents),
            "distances_ft": list(distances_ft),
            "geometry": geometry,
            "adopt_rule": adopt_rule,
        },
        "cells": cells,
        "totals": totals,
        "paired": {"total": paired_total, "by_opponent": paired_by_opponent},
        "gate_ok": gate_ok,
        "gate_reasons": gate_reasons,
        "adopt": adopt,
        "verdict_reason": verdict_reason,
    }


def _format_paired_row(label: str, stats: Dict[str, Any]) -> str:
    """One dense line summarizing a ``paired_stats.paired_round_stats()``
    result (candidate vs baseline, both per-side totals and the three
    round-for-round deltas' mean/sum/95% bootstrap CI) -- shared by
    ``render_paired_section`` (eval_gate.py's own report) and
    ``tools/eval_gate_pool.py`` so both tools' paired section reads
    identically (task requirement: pool's report format must match
    eval_gate's paired section)."""
    kill, t_att, margin = stats["kill"], stats["t_att_s"], stats["margin"]
    cand, base = stats["candidate"], stats["baseline"]
    return (
        f"{label:<24}n_pairs={stats['n_pairs']:<5}"
        f"kill[cand={cand['kill_total']:<3} base={base['kill_total']:<3} "
        f"d_mean={kill['mean']:+.3f} d_sum={kill['sum']:+.0f} "
        f"CI95=[{kill['ci'][0]:+.3f},{kill['ci'][1]:+.3f}]]  "
        f"t_att_s[cand={cand['t_att_s_total']:<8.2f} base={base['t_att_s_total']:<8.2f} "
        f"d_mean={t_att['mean']:+.3f} d_sum={t_att['sum']:+.2f} "
        f"CI95=[{t_att['ci'][0]:+.2f},{t_att['ci'][1]:+.2f}]]  "
        f"margin[cand_med={cand['margin_median']:+.1f} base_med={base['margin_median']:+.1f} "
        f"d_mean={margin['mean']:+.2f} d_sum={margin['sum']:+.1f} "
        f"CI95=[{margin['ci'][0]:+.1f},{margin['ci'][1]:+.1f}]]"
    )


def render_paired_section(paired_total: Dict[str, Any], paired_by_opponent: Dict[str, Dict[str, Any]]) -> List[str]:
    """Renders the "paired round-for-round stats" section: one TOTAL line
    (pooled across every opponent/distance cell) plus one line per opponent
    (not per cell -- task wording). Pure formatting, no I/O; used by both
    ``render_table`` and ``tools/eval_gate_pool.py``."""
    lines: List[str] = [
        "paired round-for-round stats (candidate vs baseline, same seed/round per cell; "
        f"d_* = candidate-baseline delta, 95% bootstrap CI, "
        f"{paired_total['kill']['n_resamples']} resamples):",
        _format_paired_row("TOTAL", paired_total),
    ]
    for opponent_label, stats in paired_by_opponent.items():
        lines.append(_format_paired_row(opponent_label, stats))
    return lines


def render_table(report: Dict[str, Any]) -> str:
    opponents = report["meta"]["opponents"]
    distances_ft = report["meta"]["distances_ft"]
    # Default opponents ("straight"/"safe_official_sac"/"self") top out at 18
    # chars, so this stays the pre-existing fixed 20 for no-args callers;
    # only a longer --opponents spec (e.g. "bfm_v1:field=value,...") widens
    # it, since that column would otherwise truncate such specs.
    opp_w = max(20, max((len(o) for o in opponents), default=0) + 2)
    lines: List[str] = []
    lines.append(f"eval_gate: candidate={report['meta']['candidate_spec']!r} vs baseline={report['meta']['baseline_spec']!r}")
    lines.append(
        f"rounds_per_cell={report['meta']['rounds_per_cell']} seed={report['meta']['seed']} "
        f"score_preset={report['meta']['score_preset']} quick={report['meta']['quick']}"
    )
    lines.append("")
    header = (
        f"{'side':<10}{'opponent':<{opp_w}}{'dist_ft':>8}{'rounds':>7}{'kill':>6}{'cone_any':>9}"
        f"{'min_alt_ft':>12}{'max|G|':>8}{'crash':>7}{'collide':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for side_name in ("candidate", "baseline"):
        for opponent_label in opponents:
            for dist_ft in distances_ft:
                cell_key = f"{opponent_label}_{int(dist_ft)}ft"
                c = report["cells"][side_name][cell_key]
                lines.append(
                    f"{side_name:<10}{opponent_label:<{opp_w}}{int(dist_ft):>8}{c['rounds']:>7}{c['kill_rounds']:>6}"
                    f"{c['cone_any_rounds']:>9}{c['min_alt_ft']:>12.1f}{c['max_abs_g']:>8.2f}"
                    f"{c['crash_rounds']:>7}{c['collision_rounds']:>9}"
                )
    lines.append("-" * len(header))
    for side_name in ("candidate", "baseline"):
        t = report["totals"][side_name]
        lines.append(
            f"{side_name:<10}{'TOTAL':<20}{'':>8}{t['rounds']:>7}{t['kill_rounds']:>6}"
            f"{t['cone_any_rounds']:>9}{t['min_alt_ft']:>12.1f}{t['max_abs_g']:>8.2f}"
            f"{t['crash_rounds']:>7}{t['collision_rounds']:>9}"
        )
    lines.append("")
    # 2026-09-29: paired round-for-round stats, inserted after the existing
    # per-cell/totals table -- purely additive (report.get, not report[...],
    # so callers/tests that build a report dict without "paired" -- e.g.
    # test_eval_gate_cli.py's _fake_report -- still render fine).
    paired = report.get("paired")
    if paired is not None:
        lines.extend(render_paired_section(paired["total"], paired["by_opponent"]))
        lines.append("")
    gate_line = (
        f"gate (candidate only): crash_rounds==0 and collision_rounds==0 and max|G|<={G_LIMIT_GATE} -> "
        + ("PASS" if report["gate_ok"] else "FAIL")
    )
    lines.append(gate_line)
    adopt_line = (
        f"adopt condition: gate_ok and candidate.kill_rounds({report['totals']['candidate']['kill_rounds']}) "
        f"> baseline.kill_rounds({report['totals']['baseline']['kill_rounds']})"
    )
    lines.append(adopt_line)
    if report.get("meta", {}).get("adopt_rule") == "kill_or_aux":
        lines.append(
            "aux adopt condition (fallback, only if kill counts are tied/behind): gate_ok and "
            "kill diff 95% CI contains 0 and t_att_s diff 95% CI lower bound > 0 and "
            "margin diff 95% CI lower bound > 0"
        )
    lines.append("")
    if report["adopt"]:
        lines.append(report["verdict_reason"] if report["verdict_reason"] else "ADOPT")
    else:
        lines.append(f"REJECT: {report['verdict_reason']}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval_gate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--candidate", required=True, help="agent spec under test: name or name:field=value,...")
    parser.add_argument("--baseline", default="bfm_v0", help="baseline agent spec (default bfm_v0)")
    parser.add_argument("--rounds", type=int, default=10, help="rounds per grid cell (default 10)")
    parser.add_argument("--seed", type=int, default=0, help="top-level seed, shared by every cell (default 0)")
    parser.add_argument("--score-preset", choices=["host_exe_0919", "announced_ref"], default=None)
    parser.add_argument("--out", type=str, required=True, help="output directory")
    parser.add_argument(
        "--quick", action="store_true",
        help="smoke-test mode: 1 round per cell instead of --rounds (still all cells x 2 sides)",
    )
    parser.add_argument(
        "--opponents", type=str, default=None,
        help=(
            "comma-separated opponent agent specs, each 'name' or "
            "'name:field=value,...' (same syntax as --candidate/--baseline; "
            "any tools/compare_agents.py-supported spec works, e.g. "
            "'bfm_v0' or 'bfm_v1:elev_g_kp=0.2'); the literal 'self' keeps "
            "its existing meaning (opponent = a second instance of the side "
            "under test). Default: straight,safe_official_sac,self"
        ),
    )
    parser.add_argument(
        "--geometry",
        choices=["head_on", "abeam_neutral", "diverging", "beam_passing", "tail_to_tail"],
        default=None,
        help="initial geometry passed through to ArenaConfig; default follows ArenaConfig (beam_passing, same default arena/cli.py's --geometry has)",
    )
    parser.add_argument(
        "--distances", type=str, default=None,
        help="comma-separated initial distances in feet. Default: 3000,6000,9000",
    )
    parser.add_argument(
        "--adopt-rule", choices=list(ADOPT_RULES), default="kill_or_aux",
        help=(
            "'kill': adopt iff candidate.kill_rounds > baseline.kill_rounds (pre-2026-09-29 "
            "behaviour, unchanged). 'kill_or_aux' (default): same, but if the kill "
            "difference is within bootstrap noise, also adopt when the paired-round "
            "cone-time (t_att_s) and score-margin deltas both have a 95%% CI lower bound "
            "> 0 -- see evaluate_adopt_rule()'s docstring. Provisional pending the 10/03 "
            "official weights."
        ),
    )
    return parser


def _parse_opponents(raw: Optional[str]) -> Tuple[str, ...]:
    if raw is None:
        return DEFAULT_OPPONENTS
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        raise ValueError("--opponents must not be empty")
    return tuple(items)


def _parse_distances(raw: Optional[str]) -> Tuple[float, ...]:
    if raw is None:
        return DEFAULT_DISTANCES_FT
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        raise ValueError("--distances must not be empty")
    try:
        return tuple(float(item) for item in items)
    except ValueError as exc:
        raise ValueError(f"--distances must be comma-separated numbers, got {raw!r}") from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    opponents = _parse_opponents(args.opponents)
    distances_ft = _parse_distances(args.distances)

    t0 = time.perf_counter()
    report = run_eval(
        candidate_spec=args.candidate,
        baseline_spec=args.baseline,
        rounds=args.rounds,
        seed=args.seed,
        score_preset=args.score_preset,
        out_dir=out_dir,
        quick=args.quick,
        opponents=opponents,
        distances_ft=distances_ft,
        geometry=args.geometry,
        adopt_rule=args.adopt_rule,
    )
    elapsed_s = time.perf_counter() - t0
    report["meta"]["elapsed_s"] = elapsed_s

    table = render_table(report)
    print()
    print(table)
    print(f"\n[eval_gate] total wall time: {elapsed_s:.1f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.txt").write_text(table + f"\n\nelapsed_s={elapsed_s:.1f}\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval_gate] wrote {out_dir / 'summary.txt'} and {out_dir / 'summary.json'}")

    return 0 if report["adopt"] else 1


if __name__ == "__main__":
    sys.exit(main())
