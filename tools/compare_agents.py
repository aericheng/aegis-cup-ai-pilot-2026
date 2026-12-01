# -*- coding: utf-8 -*-
"""compare_agents.py -- A/B compare two agents (or two configs of the same
agent) against a common opponent, over an identical set of round seeds.

Motivation: the user will keep tweaking controller versions (bfm_v0 config
knobs, SafetyConfig knobs, or a whole different agent) and needs a one-shot
"is the new version actually better than the old one" answer. This tool
never touches ``arena/agents/*.py`` control logic -- it only *runs* existing
agents (via ``arena.match.run_match``, unmodified) with two different
configs/agents and diffs the results.

Usage::

    .venv/Scripts/python.exe tools/compare_agents.py \\
        --x bfm_v0 --y bfm_v0:standoff_m=450,g_target_max=5.5 \\
        --opponent straight --rounds 10 --seed 0 --out runs/compare-standoff

X and Y are each run as side "a" against a fresh instance of the same
--opponent spec as side "b", using ``run_match(cfg, agent, opponent,
n_rounds=N, seed=S, out_dir=...)`` exactly as ``python -m arena`` does, so
the same top-level seed makes X's round i and Y's round i start from the
*same* initial geometry/altitude/speed/heading draw (arena/match.py's
``SeedSequence(seed).spawn(n_rounds)`` derivation) -- they are only free to
diverge afterwards because X and Y actually fly differently. Per-round
CSV/ACMI/JSON logs land under ``<out>/x/`` and ``<out>/y/`` (same layout
``python -m arena --out ...`` already produces); this tool adds a paired
``<out>/summary.md`` + ``<out>/summary.json`` on top.

Agent spec syntax: ``name`` or ``name:field=value,field2=value2``. The
``field=value`` overrides are applied to the agent's config dataclass(es)
(see AGENT_CONFIG_CLASSES below); an agent with no config dataclass (e.g.
straight, official_sac, udp_bridge) raises a clear error if you try to
override it.

CSV note (see TASK-STATE.md "CSV 同一列 obs 欄與 metric 欄差 1 tick",
arena/match.py:70-91): within one CSV row, the ``a_*``/``b_*`` ICD obs
columns are captured *before* that tick's ``sim.step()`` while the derived
metric columns (``distance_m``, ``ta_a_deg``, ...) are computed *after* it
-- so obs and metric columns in the same row are one tick apart and must
never be cross-referenced. Every metric below is a pure single-column
reduction (min/ratio over one column in isolation), which is unaffected by
that offset; nothing here reads an obs column and a metric column from the
same row together.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Make ``import arena`` work regardless of cwd/how this script is invoked
# (plain ``python tools/compare_agents.py`` puts tools/ on sys.path, not the
# project root).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402

from arena.agents.base import Agent  # noqa: E402
from arena.agents.bfm_v0 import BfmV0Agent, BfmV0Config  # noqa: E402,F401  (tests reference these)
from arena.agents.bfm_v1 import BfmV1Agent, BfmV1Config  # noqa: E402,F401
from arena.agents.host_p2 import HostP2Agent, HostP2Config  # noqa: E402
from arena.agents.official_sac import OfficialSACAgent  # noqa: E402
from arena.agents.official_sac_1008 import OfficialSAC1008Agent  # noqa: E402
from arena.agents.safety import SafetyConfig, SafetyWrapper  # noqa: E402
from arena.agents.straight import StraightAgent  # noqa: E402
from arena.agents.targets import PRESETS as _TARGET_PRESETS, TargetAgent, TargetConfig  # noqa: E402
from arena.agents.udp_bridge import UDPBridgeAgent  # noqa: E402

# Other teams' public SAC checkpoints are not distributed with this repository
# (see NOTICE.md). Without the loader module the agents are simply not registered.
try:
    from arena.agents.third_party_sac_1008 import THIRD_PARTY_SAC_MODELS, make_third_party_sac  # noqa: E402
except ModuleNotFoundError as _exc:  # pragma: no cover - depends on what is distributed
    if not (_exc.name or "").endswith("third_party_sac_1008"):
        raise
    THIRD_PARTY_SAC_MODELS = ()
    make_third_party_sac = None
from arena.cli import build_config  # noqa: E402
from arena.config import ArenaConfig  # noqa: E402
from arena.geometry import FT2M  # noqa: E402
from arena.match import run_match  # noqa: E402
from arena.referee import RoundResult  # noqa: E402

# --------------------------------------------------------------------------
# Agent spec parsing + construction (arena/agents/*.py itself is never
# imported for its CLI wiring -- only its classes/dataclasses, to build
# agents programmatically the way arena/cli.py's AGENT_FACTORIES does for
# the no-args case).
# --------------------------------------------------------------------------


from arena.agent_spec import (  # noqa: E402  (shared with player/player_bfm.py --agent-spec)
    KOREA_BUILDERS as _KOREA_BUILDERS,
    apply_overrides as _apply_overrides,
    build_bfm_v0 as _build_bfm_v0,
    build_bfm_v1 as _build_bfm_v1,
    coerce as _coerce,
    no_config_builder as _no_config_builder,
    parse_agent_spec,
)


def _build_safe_official_sac(overrides: Dict[str, str]) -> Agent:
    safety_cfg = SafetyConfig()
    _apply_overrides({"SafetyConfig": safety_cfg}, overrides, "safe_official_sac")
    return SafetyWrapper(OfficialSACAgent(), safety_cfg)


def _build_safe_official_sac_1008(overrides: Dict[str, str]) -> Agent:
    safety_cfg = SafetyConfig()
    _apply_overrides({"SafetyConfig": safety_cfg}, overrides, "safe_official_sac_1008")
    return SafetyWrapper(OfficialSAC1008Agent(), safety_cfg)


def _build_host_p2(overrides: Dict[str, str]) -> Agent:
    """Category B opponent (docs/opponent-pool.md): reproduction of the
    official host's built-in Player2 (arena/agents/host_p2.py). Wrapped in
    SafetyWrapper like every other opponent builder here, even though the
    real build has no safety net of its own -- this is an eval-pool
    stand-in, not a literal replay of the host process."""
    bank_cfg = HostP2Config()
    safety_cfg = SafetyConfig()
    _apply_overrides({"HostP2Config": bank_cfg, "SafetyConfig": safety_cfg}, overrides, "host_p2")
    return SafetyWrapper(HostP2Agent(bank_cfg), safety_cfg)


def _third_party_sac_builder(name: str) -> Callable[[Dict[str, str]], Agent]:
    """Category D opponents (docs/opponent-pool.md): publicly released SAC
    checkpoints from other teams (arena/agents/third_party_sac_1008.py).
    Bare name = raw policy (like ``official_sac_1008``); ``safe_<name>`` wraps
    it in SafetyWrapper and accepts SafetyConfig overrides."""

    def _build_raw(overrides: Dict[str, str]) -> Agent:
        if overrides:
            raise ValueError(f"{name} takes no field overrides (use safe_{name} for SafetyConfig)")
        return make_third_party_sac(name)

    return _build_raw


def _safe_third_party_sac_builder(name: str) -> Callable[[Dict[str, str]], Agent]:
    def _build_safe(overrides: Dict[str, str]) -> Agent:
        safety_cfg = SafetyConfig()
        _apply_overrides({"SafetyConfig": safety_cfg}, overrides, f"safe_{name}")
        return SafetyWrapper(make_third_party_sac(name), safety_cfg)

    return _build_safe


def _target_builder(name: str) -> Callable[[Dict[str, str]], Agent]:
    """Category C opponents (docs/opponent-pool.md): scripted, reaction-free
    flight profiles from arena/agents/targets.py. Each named preset's
    ``TargetConfig`` is copied (never mutated in place -- PRESETS is shared
    module state) before any ``field=value`` overrides are applied, then
    wrapped in SafetyWrapper."""

    def _build(overrides: Dict[str, str]) -> Agent:
        cfg = dataclasses.replace(_TARGET_PRESETS[name])
        safety_cfg = SafetyConfig()
        _apply_overrides({"TargetConfig": cfg, "SafetyConfig": safety_cfg}, overrides, name)
        return SafetyWrapper(TargetAgent(cfg), safety_cfg)

    return _build


AGENT_BUILDERS: Dict[str, Callable[[Dict[str, str]], Agent]] = {
    "straight": _no_config_builder("straight", StraightAgent),
    "official_sac": _no_config_builder("official_sac", OfficialSACAgent),
    "official_sac_1008": _no_config_builder("official_sac_1008", OfficialSAC1008Agent),
    "udp_bridge": _no_config_builder("udp_bridge", UDPBridgeAgent),
    "bfm_v0": _build_bfm_v0,
    "bfm_v1": _build_bfm_v1,
    "safe_official_sac": _build_safe_official_sac,
    "safe_official_sac_1008": _build_safe_official_sac_1008,
    "host_p2": _build_host_p2,
    **{name: _target_builder(name) for name in _TARGET_PRESETS},
    **{name: _third_party_sac_builder(name) for name in THIRD_PARTY_SAC_MODELS},
    **{f"safe_{name}": _safe_third_party_sac_builder(name) for name in THIRD_PARTY_SAC_MODELS},
    # E 類 (docs/opponent-pool.md): Korean 1st-place PPO, numpy only.
    **_KOREA_BUILDERS,
}


def build_agent(spec: str) -> Agent:
    name, overrides = parse_agent_spec(spec)
    if name not in AGENT_BUILDERS:
        raise ValueError(f"unknown agent {name!r} (choices: {sorted(AGENT_BUILDERS)})")
    return AGENT_BUILDERS[name](overrides)


# --------------------------------------------------------------------------
# Per-round CSV metrics (only for stats the referee doesn't already
# accumulate into RoundResult/JSON -- see module docstring's CSV note).
# --------------------------------------------------------------------------


def _csv_round_stats(csv_path: Path, crash_alt_ft: float) -> Dict[str, float]:
    """Per-round CSV reduction. ``crash_a``/``crash_b`` are a *direct* per-side
    crash determination: the round's very last row's ``a_own_alt_ft`` /
    ``b_own_alt_ft`` (that side's own altitude), extrapolated one tick
    forward with the last row-to-row change, compared against
    ``crash_alt_ft`` (``ArenaConfig.crash_alt_m`` converted to feet). Both
    columns are ICD *obs* columns (never a metric column), so reading them
    from the same row stays within the module docstring's "pure single-column
    reduction" invariant -- this does not cross-reference an obs column
    against a metric column. The one caveat (see module docstring's CSV
    note): the obs columns on the terminal row are captured *before* that
    tick's ``sim.step()``, so ``crash_a``/``crash_b`` are evaluated one tick
    (``cfg.dt``, ~16 ms at 60 Hz) earlier than the post-step altitude the
    referee actually used to end the round -- close enough that this is still
    a direct per-side determination, just not bit-for-bit the referee's own
    ``state.alt_m < cfg.crash_alt_m`` check. At impact the sink rate is so
    high that the raw last row sits 1-3 m *above* the threshold in every real
    crash round in runs/ (9/9 missed), hence the one-tick extrapolation.
    """
    total = 0
    cone1 = 0
    cone5 = 0
    min_dist = float("inf")
    min_alt_ft = float("inf")
    final_a_alt_ft = float("nan")
    final_b_alt_ft = float("nan")
    prev_a_alt_ft = float("nan")
    prev_b_alt_ft = float("nan")
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            ta_a = abs(float(row["ta_a_deg"]))
            if ta_a < 1.0:
                cone1 += 1
            if ta_a < 5.0:
                cone5 += 1
            dist = float(row["distance_m"])
            if dist < min_dist:
                min_dist = dist
            alt_ft = float(row["a_own_alt_ft"])
            if alt_ft < min_alt_ft:
                min_alt_ft = alt_ft
            # Keep overwriting so these hold the *last* row's values once the
            # loop ends (cheaper than re-reading the file to seek the tail).
            prev_a_alt_ft, prev_b_alt_ft = final_a_alt_ft, final_b_alt_ft
            final_a_alt_ft = alt_ft
            final_b_alt_ft = float(row["b_own_alt_ft"])
    next_a_alt_ft = _extrapolate(prev_a_alt_ft, final_a_alt_ft)
    next_b_alt_ft = _extrapolate(prev_b_alt_ft, final_b_alt_ft)
    return {
        "ticks": total,
        "cone1_ticks": cone1,
        "cone5_ticks": cone5,
        "min_distance_m": min_dist if total else float("nan"),
        "min_alt_ft": min_alt_ft if total else float("nan"),
        "final_a_alt_ft": final_a_alt_ft,
        "final_b_alt_ft": final_b_alt_ft,
        "crash_a": bool(total) and next_a_alt_ft < crash_alt_ft,
        "crash_b": bool(total) and next_b_alt_ft < crash_alt_ft,
    }


def _extrapolate(prev: float, last: float) -> float:
    """Linear one-tick extrapolation; falls back to ``last`` without a prior row."""
    if prev != prev:  # NaN: single-row CSV
        return last
    return last + (last - prev)


# --------------------------------------------------------------------------
# Aggregation (X/Y are always side "a"; the shared --opponent is always
# side "b" -- see module docstring).
# --------------------------------------------------------------------------


def _round_seeds(seed: Optional[int], n_rounds: int) -> List[Optional[int]]:
    """Same derivation as arena/match.py run_match (base seed only, attempt
    0) -- purely for the per-round display table; pairing itself only needs
    X and Y to be called with the same top-level seed/n_rounds/cfg, which
    run_match already guarantees deterministically."""
    if n_rounds < 0:
        # numpy 1.26 does not reject a negative count: SeedSequence.spawn(-1) allocates without bound.
        raise ValueError(f"n_rounds must be >= 0, got {n_rounds}")
    if seed is None:
        return [None] * n_rounds
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_rounds)]


def _round_brief(r: RoundResult) -> Dict[str, Any]:
    score = r.scores["a"]
    return {
        "winner": r.winner,
        "reason": r.reason,
        "round_time_s": r.round_time_s,
        "s_total": score.s_total,
        "t_att_s": score.t_att_s,
        "max_g": r.max_g_a,
    }


def aggregate_side(
    results: List[RoundResult], csv_paths: List[Path], dt: float, crash_alt_ft: float
) -> Dict[str, Any]:
    n = len(results)
    wins = sum(1 for r in results if r.winner == "a")
    losses = sum(1 for r in results if r.winner == "b")
    draws = n - wins - losses
    # kill_rounds: this side's cumulative in-envelope time reached
    # cfg.kill_seconds *and* the round actually ended by that kill -- exactly
    # what referee.Referee._side_score sets s_kill > 0 for (see
    # arena/referee.py:108-125); not reconstructible from t_att_s alone
    # because a round can end by crash/collision/timeout before a kill is
    # registered even if t_att_s later would have crossed the threshold.
    kill_rounds = sum(1 for r in results if r.scores["a"].s_kill > 0.0)
    collision_rounds = sum(1 for r in results if r.reason == "collision")

    max_abs_g = max((r.max_g_a for r in results), default=0.0)
    mean_final_score = statistics.fmean([r.scores["a"].s_total for r in results]) if n else 0.0
    mean_t_g_s = statistics.fmean([r.scores["a"].t_g_s for r in results]) if n else 0.0
    total_t_g_s = sum(r.scores["a"].t_g_s for r in results)

    total_t_att_s = sum(r.scores["a"].t_att_s for r in results)
    total_round_time_s = sum(r.round_time_s for r in results)
    cone_env_tick_ratio = (total_t_att_s / total_round_time_s) if total_round_time_s else 0.0
    cone_env_ticks = round(total_t_att_s / dt) if dt else 0

    csv_stats = [_csv_round_stats(p, crash_alt_ft) for p in csv_paths]
    total_ticks = sum(s["ticks"] for s in csv_stats)
    cone1_ticks = sum(s["cone1_ticks"] for s in csv_stats)
    cone5_ticks = sum(s["cone5_ticks"] for s in csv_stats)
    min_distance_m = min((s["min_distance_m"] for s in csv_stats), default=float("nan"))
    min_alt_ft = min((s["min_alt_ft"] for s in csv_stats), default=float("nan"))

    # crash_rounds: primary determination is direct, per-side, per-round --
    # this side's own final-row altitude (_csv_round_stats' `crash_a`) below
    # cfg.crash_alt_m (converted to ft). This replaces the previous
    # reason=="crash" and winner!="a" approximation, which RoundResult's
    # single shared `reason`/`winner` forced (no per-side crash_a/crash_b
    # booleans existed at that layer) and which under-counted the rare
    # simultaneous-double-crash case where the tiebreak still picks "a" as
    # winner despite "a" having crashed too. The old approximation is kept
    # below as `crash_rounds_reason_approx`, a cross-check only -- callers
    # (render_markdown) surface a note when the two disagree.
    crash_rounds = sum(1 for s in csv_stats if s["crash_a"])
    crash_rounds_reason_approx = sum(1 for r in results if r.reason == "crash" and r.winner != "a")

    return {
        "rounds": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "kill_rounds": kill_rounds,
        "crash_rounds": crash_rounds,
        "crash_rounds_reason_approx": crash_rounds_reason_approx,
        "collision_rounds": collision_rounds,
        "mean_final_score": mean_final_score,
        "cone_env_ticks": cone_env_ticks,
        "cone_env_tick_ratio": cone_env_tick_ratio,
        "ta_lt_1deg_tick_ratio": (cone1_ticks / total_ticks) if total_ticks else float("nan"),
        "ta_lt_5deg_tick_ratio": (cone5_ticks / total_ticks) if total_ticks else float("nan"),
        "min_distance_m": min_distance_m,
        "min_alt_ft": min_alt_ft,
        "max_abs_g": max_abs_g,
        "mean_t_over_glimit_s": mean_t_g_s,
        "total_t_over_glimit_s": total_t_g_s,
    }


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_METRIC_LABELS: Tuple[Tuple[str, str, str], ...] = (
    ("rounds", "局數", "{:d}"),
    ("wins", "勝", "{:d}"),
    ("losses", "負", "{:d}"),
    ("draws", "平/void", "{:d}"),
    ("kill_rounds", "達成3秒錐內條件(kill)局數", "{:d}"),
    ("crash_rounds", "觸地局數", "{:d}"),
    ("collision_rounds", "相撞局數", "{:d}"),
    ("mean_final_score", "最終分數平均", "{:.1f}"),
    ("cone_env_ticks", "錐內(攻擊包絡)tick總數", "{:d}"),
    ("cone_env_tick_ratio", "錐內(攻擊包絡)tick比例", "{:.4f}"),
    ("ta_lt_1deg_tick_ratio", "|TA|<1° tick比例", "{:.4f}"),
    ("ta_lt_5deg_tick_ratio", "|TA|<5° tick比例", "{:.4f}"),
    ("min_distance_m", "最小距離(m)", "{:.1f}"),
    ("min_alt_ft", "最低高度(ft)", "{:.1f}"),
    ("max_abs_g", "max|G|", "{:.2f}"),
    ("mean_t_over_glimit_s", ">G限秒數(平均/局)", "{:.3f}"),
    ("total_t_over_glimit_s", ">G限秒數(總計)", "{:.3f}"),
)


def _fmt(value: Any, fmt: str) -> str:
    try:
        if value != value:  # NaN
            return "n/a"
    except TypeError:
        pass
    try:
        return fmt.format(value)
    except (ValueError, TypeError):
        return str(value)


def render_markdown(
    args: argparse.Namespace,
    cfg: ArenaConfig,
    x_agg: Dict[str, Any],
    y_agg: Dict[str, Any],
    round_rows: List[Dict[str, Any]],
) -> str:
    lines: List[str] = []
    lines.append(f"# compare_agents: X={args.x!r} vs Y={args.y!r} (opponent={args.opponent!r})")
    lines.append("")
    lines.append(
        f"rounds={args.rounds} seed={args.seed} round_seconds={cfg.round_seconds:g} "
        f"score_preset={cfg.score_preset} init_geometry={cfg.init_geometry}"
    )
    lines.append("")
    lines.append("## Aggregate (X, Y are always side \"a\" vs a fresh --opponent instance as side \"b\")")
    lines.append("")
    lines.append("| metric | X | Y |")
    lines.append("|---|---|---|")
    for key, label, fmt in _METRIC_LABELS:
        lines.append(f"| {label} | {_fmt(x_agg[key], fmt)} | {_fmt(y_agg[key], fmt)} |")
    lines.append("")
    mismatch_notes: List[str] = []
    for name, agg in (("X", x_agg), ("Y", y_agg)):
        if agg["crash_rounds"] != agg["crash_rounds_reason_approx"]:
            mismatch_notes.append(
                f"- {name}: CSV 高度直接判定 `crash_rounds`={agg['crash_rounds']}，"
                f"舊版 `reason==\"crash\" and winner!=side` 近似={agg['crash_rounds_reason_approx']}"
            )
    if mismatch_notes:
        lines.append(
            "**注意：觸地局數交叉檢查不一致**（`a_own_alt_ft`/`crash_alt_m` 直接判定 vs 舊版 "
            "reason/winner 近似；後者對「雙方同時觸地、tiebreak 仍判該側勝」的情形已知會少算，"
            "見 `aggregate_side`/`_csv_round_stats` 註解）："
        )
        lines.extend(mismatch_notes)
        lines.append("")
    lines.append("## Per-round (paired by seed: same round index -> same initial draw for X and Y)")
    lines.append("")
    lines.append("| round | seed | x_winner | x_reason | x_score | x_t_att_s | y_winner | y_reason | y_score | y_t_att_s |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in round_rows:
        x, y = row["x"], row["y"]
        lines.append(
            f"| {row['round']} | {row['seed']} | "
            f"{x['winner']} | {x['reason']} | {x['s_total']:.1f} | {x['t_att_s']:.2f} | "
            f"{y['winner']} | {y['reason']} | {y['s_total']:.1f} | {y['t_att_s']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compare_agents",
        description=(
            "A/B compare two agents (or two configs of the same agent) against a "
            "common opponent, over an identical set of round seeds."
        ),
    )
    parser.add_argument("--x", required=True, help="agent spec: name or name:field=value,field2=value2")
    parser.add_argument("--y", required=True, help="agent spec: name or name:field=value,field2=value2")
    parser.add_argument("--opponent", required=True, help="opponent agent spec (side b for both X and Y)")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--seed", type=int, default=0,
        help="top-level seed shared by X's and Y's matches so rounds pair 1:1 (default 0)",
    )
    parser.add_argument("--out", type=str, required=True, help="output directory (gets x/, y/, summary.md, summary.json)")
    # Same ArenaConfig passthrough flags/semantics as `python -m arena`
    # (reuses arena.cli.build_config unmodified -- dest names must match).
    parser.add_argument("--init-dist", type=float, default=None, help="initial distance, feet; omit to draw 3000/6000/9000 per round")
    parser.add_argument(
        "--geometry",
        choices=["head_on", "abeam_neutral", "diverging", "beam_passing", "tail_to_tail"],
        default=None,
    )
    parser.add_argument("--round-seconds", type=float, default=None)
    parser.add_argument("--score-preset", choices=["host_exe_0919", "announced_ref"], default=None)
    return parser


def run_compare(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = build_config(args)
    out_dir = Path(args.out)
    x_dir = out_dir / "x"
    y_dir = out_dir / "y"
    crash_alt_ft = cfg.crash_alt_m / FT2M

    # Parse + construct every agent spec (X, Y, and two independent
    # --opponent instances, one per side) up front, before any round is
    # simulated. A bad spec (unknown agent name, or an override field typo
    # `_apply_overrides` rejects) must surface immediately -- previously Y's
    # (and Y's --opponent instance's) build_agent() call was inline inside
    # the *second* run_match(...) call, so a typo'd --y only surfaced after
    # X's (possibly slow, many-round) match had already run to completion.
    x_agent = build_agent(args.x)
    y_agent = build_agent(args.y)
    opponent_for_x = build_agent(args.opponent)
    opponent_for_y = build_agent(args.opponent)

    print(f"[compare_agents] X={args.x!r} vs opponent={args.opponent!r}: {args.rounds} round(s), seed={args.seed}")
    x_results, _x_summary = run_match(
        cfg, x_agent, opponent_for_x, n_rounds=args.rounds, seed=args.seed, out_dir=x_dir,
    )
    print(f"[compare_agents] Y={args.y!r} vs opponent={args.opponent!r}: {args.rounds} round(s), seed={args.seed}")
    y_results, _y_summary = run_match(
        cfg, y_agent, opponent_for_y, n_rounds=args.rounds, seed=args.seed, out_dir=y_dir,
    )

    x_csv_paths = [x_dir / f"round_{i}.csv" for i in range(len(x_results))]
    y_csv_paths = [y_dir / f"round_{i}.csv" for i in range(len(y_results))]
    x_agg = aggregate_side(x_results, x_csv_paths, cfg.dt, crash_alt_ft)
    y_agg = aggregate_side(y_results, y_csv_paths, cfg.dt, crash_alt_ft)

    seeds = _round_seeds(args.seed, args.rounds)
    round_rows = [
        {"round": i, "seed": seeds[i], "x": _round_brief(x_results[i]), "y": _round_brief(y_results[i])}
        for i in range(min(len(x_results), len(y_results)))
    ]

    report = {
        "meta": {
            "x_spec": args.x,
            "y_spec": args.y,
            "opponent_spec": args.opponent,
            "rounds": args.rounds,
            "seed": args.seed,
            "cfg": dataclasses.asdict(cfg),
        },
        "x": x_agg,
        "y": y_agg,
        "rounds": round_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_markdown(args, cfg, x_agg, y_agg, round_rows), encoding="utf-8")
    print(f"[compare_agents] wrote {out_dir / 'summary.md'} and {out_dir / 'summary.json'}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    run_compare(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
