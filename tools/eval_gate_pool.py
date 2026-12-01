# -*- coding: utf-8 -*-
"""eval_gate_pool.py -- pool two or more existing tools/eval_gate.py ``--out``
run directories (same candidate/baseline/opponents/distances grid, different
top-level ``--seed``) into one combined gate/paired-stats report, by
re-reading each round's ``round_*.json``/``round_*.csv`` straight off disk.

Motivation: eval_gate.py's own ``--rounds`` already pairs candidate and
baseline round-for-round within one process/seed, but two *separate*
eval_gate.py invocations (e.g. ``--seed 0`` and ``--seed 1``, run
independently so they can go on different GPUs/at different times) produce
two independent ``--out`` directories with no combined view. This tool
re-derives the same per-cell gate stats and ``tools/paired_stats.py``
round-for-round pairing eval_gate.py itself computes, but from the already-
written files -- no simulation is re-run.

Directory layout expected per ``--runs`` entry (exactly what eval_gate.py's
``run_eval``/``_run_cell`` writes via ``arena.match.run_match``):

    <run>/{candidate,baseline}/<opponent>_<dist>ft/round_<k>.{csv,json}

Gate/crash/collision/max|G| determination reuses tools/compare_agents.py's
``_csv_round_stats`` (crash) and eval_gate.py's own ``_min_b_alt_ft``/
``_combine_cell_totals``/``evaluate_adopt_rule``/``render_paired_section``
directly (loaded the same file-path way eval_gate.py loads compare_agents.py
-- ``tools/`` has no ``__init__.py``) rather than reimplementing any of it;
this only adds the file-reading + cross-run pooling layer.

Never touches ``arena/`` or ``runs/`` -- read-only against both; writes only
to the optional ``--out`` file.

Usage::

    .venv/Scripts/python.exe tools/eval_gate_pool.py --runs <dir> [<dir> ...] \\
        [--adopt-rule {kill,kill_or_aux}] [--out <file>]

Exits 0 on ADOPT, 1 on REJECT (same convention as eval_gate.py's ``main``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _load_module(name: str, filename: str):
    """Same file-path-loading technique eval_gate.py uses for compare_agents.py
    (``tools/`` has no ``__init__.py``, so a normal ``import`` can't find
    sibling modules under a stable name)."""
    module_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_gate = _load_module("eval_gate_pool_dep_eval_gate", "eval_gate.py")
compare_agents = eval_gate.compare_agents  # already loaded once by eval_gate.py itself
paired_stats = eval_gate.paired_stats

_CELL_DIR_RE = re.compile(r"^(?P<opponent>.+)_(?P<dist_ft>\d+)ft$")
_ROUND_JSON_RE = re.compile(r"^round_(\d+)\.json$")


def _round_index(path: Path) -> int:
    m = _ROUND_JSON_RE.match(path.name)
    assert m is not None, f"unexpected round json filename: {path}"
    return int(m.group(1))


def _sorted_round_jsons(cell_dir: Path) -> List[Path]:
    return sorted(cell_dir.glob("round_*.json"), key=_round_index)


def _discover_cells(run_dir: Path, side: str) -> Dict[str, Path]:
    """``{cell_key: cell_dir}`` for every ``<opponent>_<dist>ft`` directory
    directly under ``<run_dir>/<side>/`` (missing side dir -> empty)."""
    side_dir = run_dir / side
    if not side_dir.is_dir():
        return {}
    return {p.name: p for p in sorted(side_dir.iterdir()) if p.is_dir()}


def _opponent_label_from_cell_key(cell_key: str) -> str:
    m = _CELL_DIR_RE.match(cell_key)
    return m.group("opponent") if m else cell_key


def cell_stats_from_files(cell_dir: Path, opponent_label: str, crash_alt_ft: float) -> Dict[str, Any]:
    """Re-derives one ``_run_cell``-shaped stats dict (including the
    ``per_round`` detail ``_build_paired_rounds`` needs) for one side's one
    cell directory, straight from its ``round_*.json``/``round_*.csv``
    files -- same fields, same crash/self/bfm_v1-opponent handling as
    eval_gate.py's own ``_run_cell`` (see its comments for why)."""
    round_paths = _sorted_round_jsons(cell_dir)
    rounds_json = [json.loads(p.read_text(encoding="utf-8")) for p in round_paths]
    csv_paths = [p.with_suffix(".csv") for p in round_paths]
    csv_stats = [compare_agents._csv_round_stats(cp, crash_alt_ft) for cp in csv_paths]

    kill_rounds = sum(1 for rj in rounds_json if rj["scores"]["a"]["s_kill"] > 0.0)
    cone_any_rounds = sum(1 for rj in rounds_json if rj["scores"]["a"]["t_att_s"] > 0.0)
    collision_rounds = sum(1 for rj in rounds_json if rj["reason"] == "collision")
    max_abs_g = max((rj["max_g_a"] for rj in rounds_json), default=0.0)
    min_alt_ft = min((s["min_alt_ft"] for s in csv_stats), default=float("nan"))
    crash_rounds = sum(1 for s in csv_stats if s["crash_a"])
    opponent_touchdown_rounds = 0

    if opponent_label == "self":
        # Same rule as eval_gate.py's _run_cell: side b is the same spec
        # under test, so its safety outcomes count against the gate too.
        crash_rounds = sum(1 for s in csv_stats if s["crash_a"] or s["crash_b"])
        b_min_alts = [eval_gate._min_b_alt_ft(cp) for cp in csv_paths]
        if b_min_alts:
            min_alt_ft = min([min_alt_ft] + b_min_alts)
        max_abs_g = max([max_abs_g] + [rj["max_g_b"] for rj in rounds_json])
    else:
        spec_name, _overrides = compare_agents.parse_agent_spec(opponent_label)
        if spec_name == "bfm_v1":
            # Informational only -- must NOT feed crash_rounds, see
            # eval_gate.py's _run_cell for the identical rule.
            opponent_touchdown_rounds = sum(1 for s in csv_stats if s["crash_b"])

    per_round = [
        {
            "kill": 1 if rj["scores"]["a"]["s_kill"] > 0.0 else 0,
            "t_att_s": rj["scores"]["a"]["t_att_s"],
            "margin": rj["scores"]["a"]["s_total"] - rj["scores"]["b"]["s_total"],
        }
        for rj in rounds_json
    ]

    return {
        "rounds": len(rounds_json),
        "kill_rounds": kill_rounds,
        "cone_any_rounds": cone_any_rounds,
        "min_alt_ft": min_alt_ft,
        "max_abs_g": max_abs_g,
        "crash_rounds": crash_rounds,
        "collision_rounds": collision_rounds,
        "opponent_touchdown_rounds": opponent_touchdown_rounds,
        "per_round": per_round,
    }


def pool_runs(run_dirs: Sequence[Path], adopt_rule: str = "kill_or_aux") -> Dict[str, Any]:
    """Reads every ``--runs`` directory's candidate/baseline cells, reduces
    each to a ``_run_cell``-shaped dict via ``cell_stats_from_files``, and
    combines all of them (``eval_gate._combine_cell_totals``) plus the
    round-for-round paired stats (``paired_stats``) exactly like
    ``eval_gate.run_eval`` does for a single run. Returns the same report
    shape ``run_eval`` returns (``meta``/``totals``/``paired``/``gate_ok``/
    ``gate_reasons``/``adopt``/``verdict_reason``), minus the per-cell
    ``cells`` table (not reconstructed here -- only the pooled totals and
    paired stats matter for this tool's purpose)."""
    crash_alt_ft = eval_gate.ArenaConfig().crash_alt_m / eval_gate.FT2M

    candidate_cell_stats: List[Dict[str, Any]] = []
    baseline_cell_stats: List[Dict[str, Any]] = []
    all_pairs: List[Any] = []
    opponents_seen: List[str] = []
    warnings: List[str] = []
    run_metas: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        summary_json = run_dir / "summary.json"
        if summary_json.exists():
            try:
                run_metas.append(json.loads(summary_json.read_text(encoding="utf-8"))["meta"])
            except (json.JSONDecodeError, KeyError):
                run_metas.append({})
        else:
            run_metas.append({})

        candidate_cells = _discover_cells(run_dir, "candidate")
        baseline_cells = _discover_cells(run_dir, "baseline")
        common_keys = sorted(set(candidate_cells) & set(baseline_cells))
        for side, cells in (("candidate", candidate_cells), ("baseline", baseline_cells)):
            for missing_key in sorted(set(cells) - set(common_keys)):
                warnings.append(f"{run_dir}: {side}/{missing_key} has no matching cell on the other side -- skipped")

        for cell_key in common_keys:
            opponent_label = _opponent_label_from_cell_key(cell_key)
            if opponent_label not in opponents_seen:
                opponents_seen.append(opponent_label)

            cand_stats = cell_stats_from_files(candidate_cells[cell_key], opponent_label, crash_alt_ft)
            base_stats = cell_stats_from_files(baseline_cells[cell_key], opponent_label, crash_alt_ft)
            candidate_cell_stats.append(cand_stats)
            baseline_cell_stats.append(base_stats)

            n_pairs = min(len(cand_stats["per_round"]), len(base_stats["per_round"]))
            if len(cand_stats["per_round"]) != len(base_stats["per_round"]):
                warnings.append(
                    f"{run_dir}/{cell_key}: candidate has {len(cand_stats['per_round'])} round(s), "
                    f"baseline has {len(base_stats['per_round'])} -- only pairing the first {n_pairs}"
                )
            for round_index in range(n_pairs):
                c = cand_stats["per_round"][round_index]
                b = base_stats["per_round"][round_index]
                all_pairs.append(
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

    totals = {
        "candidate": eval_gate._combine_cell_totals(candidate_cell_stats),
        "baseline": eval_gate._combine_cell_totals(baseline_cell_stats),
    }
    paired_total = paired_stats.paired_round_stats(all_pairs)
    paired_by_opponent = {
        opponent_label: paired_stats.paired_round_stats(opponent_pairs)
        for opponent_label, opponent_pairs in paired_stats.group_by_opponent(all_pairs).items()
    }

    gate_ok, adopt, verdict_reason, gate_reasons = eval_gate.evaluate_adopt_rule(totals, paired_total, adopt_rule)

    candidate_specs = {m.get("candidate_spec") for m in run_metas if m.get("candidate_spec")}
    baseline_specs = {m.get("baseline_spec") for m in run_metas if m.get("baseline_spec")}

    return {
        "meta": {
            "run_dirs": [str(Path(d)) for d in run_dirs],
            "candidate_spec": candidate_specs.pop() if len(candidate_specs) == 1 else sorted(candidate_specs) or None,
            "baseline_spec": baseline_specs.pop() if len(baseline_specs) == 1 else sorted(baseline_specs) or None,
            "opponents": opponents_seen,
            "adopt_rule": adopt_rule,
            "warnings": warnings,
        },
        "totals": totals,
        "paired": {"total": paired_total, "by_opponent": paired_by_opponent},
        "gate_ok": gate_ok,
        "gate_reasons": gate_reasons,
        "adopt": adopt,
        "verdict_reason": verdict_reason,
    }


def render_pool_report(report: Dict[str, Any]) -> str:
    """Same paired-section format as eval_gate.py's render_table (via the
    shared ``render_paired_section``), plus a pooled totals table and the
    same gate/adopt verdict lines -- task requirement: this tool's report
    format matches eval_gate.py's paired section."""
    lines: List[str] = []
    meta = report["meta"]
    lines.append(f"eval_gate_pool: pooled {len(meta['run_dirs'])} run dir(s):")
    for run_dir in meta["run_dirs"]:
        lines.append(f"  - {run_dir}")
    lines.append(f"candidate={meta['candidate_spec']!r} baseline={meta['baseline_spec']!r}")
    lines.append(f"opponents={meta['opponents']} adopt_rule={meta['adopt_rule']!r}")
    for warning in meta["warnings"]:
        lines.append(f"[eval_gate_pool] WARNING: {warning}")
    lines.append("")

    header = f"{'side':<10}{'rounds':>7}{'kill':>6}{'cone_any':>9}{'min_alt_ft':>12}{'max|G|':>8}{'crash':>7}{'collide':>9}"
    lines.append(header)
    lines.append("-" * len(header))
    for side_name in ("candidate", "baseline"):
        t = report["totals"][side_name]
        lines.append(
            f"{side_name:<10}{t['rounds']:>7}{t['kill_rounds']:>6}{t['cone_any_rounds']:>9}"
            f"{t['min_alt_ft']:>12.1f}{t['max_abs_g']:>8.2f}{t['crash_rounds']:>7}{t['collision_rounds']:>9}"
        )
    lines.append("-" * len(header))
    lines.append("")

    lines.extend(eval_gate.render_paired_section(report["paired"]["total"], report["paired"]["by_opponent"]))
    lines.append("")

    gate_line = (
        f"gate (candidate only): crash_rounds==0 and collision_rounds==0 and max|G|<={eval_gate.G_LIMIT_GATE} -> "
        + ("PASS" if report["gate_ok"] else "FAIL")
    )
    lines.append(gate_line)
    adopt_line = (
        f"adopt condition: gate_ok and candidate.kill_rounds({report['totals']['candidate']['kill_rounds']}) "
        f"> baseline.kill_rounds({report['totals']['baseline']['kill_rounds']})"
    )
    lines.append(adopt_line)
    if meta["adopt_rule"] == "kill_or_aux":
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
        prog="eval_gate_pool",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--runs", type=str, nargs="+", required=True,
        help="two or more tools/eval_gate.py --out directories to pool (same grid, different --seed)",
    )
    parser.add_argument(
        "--adopt-rule", choices=list(eval_gate.ADOPT_RULES), default="kill_or_aux",
        help="same meaning as eval_gate.py's --adopt-rule (default kill_or_aux)",
    )
    parser.add_argument("--out", type=str, default=None, help="write the report to this file (default: stdout only)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_dirs = [Path(d) for d in args.runs]
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            parser.error(f"--runs {run_dir} is not a directory")

    report = pool_runs(run_dirs, adopt_rule=args.adopt_rule)
    text = render_pool_report(report)
    print()
    print(text)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"\n[eval_gate_pool] wrote {out_path}")

    return 0 if report["adopt"] else 1


if __name__ == "__main__":
    sys.exit(main())
