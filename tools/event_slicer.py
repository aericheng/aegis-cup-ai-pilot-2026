# -*- coding: utf-8 -*-
"""tools/event_slicer.py -- generic event-triggered slice analysis for arena
round CSVs (docs/event-slicer.md has the full write-up: event-column
convention, predicate syntax, metric definitions, example commands).

Motivation: testing our own controller against a reactive "examiner" target
(a human-written opponent that triggers a specific maneuver on a specific
geometric condition) needs more than win/loss -- it needs "what did our side
do in the N seconds right after the trigger fired". This module is pure
measurement: it never runs a match, never contains any opponent/own control
law, and never touches arena/agents/*.py. It only reads already-written
round CSVs (arena/logging.py's CsvWriter output) and slices them around
events.

Two event sources (docs/event-slicer.md "Event sources"):
  (i)  a CSV event column (``a_event``/``b_event``, or any other string
       column) -- a rising edge of "non-empty", or of "== a specific value".
  (ii) a built-in geometric predicate derived from existing CSV columns
       (``cone_entry``, ``cone_exit``, ``range_lt:<m>``,
       ``closure_gt:<mps>&range_lt:<m>``, ``ta_lt:<deg>&range_lt:<m>``,
       ``merge``).

TA/AA/distance definitions are never re-derived here -- they are read
straight from the referee's own CSV columns (``ta_a_deg``/``aa_a_deg``/...,
written by arena/match.py's ``_tick_metrics``, which calls
``arena.geometry`` exactly as ``arena.referee.Referee.step`` does), so this
tool is guaranteed to agree with the referee's own TA/AA, never a
reimplementation that could silently drift from it. ``arena.config.
ArenaConfig`` defaults supply the cone half-angle / attack-range-band
constants (``cone_entry``/``cone_exit``/"countered" use these; the custom
``ta_lt``/``range_lt``/``closure_gt`` predicates take their own
user-supplied thresholds instead, for exploratory thresholds different from
the official kill envelope).

Usage::

    .venv/Scripts/python.exe tools/event_slicer.py \\
        --runs runs/eg-cas340-0929b-s0-2026-10-04/candidate \\
        --side a --event cone_exit --windows 3,5 \\
        --out runs/analysis/cone_exit

See docs/event-slicer.md for every flag and the metric definitions.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena import geometry as geo  # noqa: E402
from arena.config import ArenaConfig  # noqa: E402

_PREDICATE_NAMES = ("cone_entry", "cone_exit", "range_lt", "closure_gt", "ta_lt", "merge", "first_merge")

# Fractions of "safety layer" mode substrings worth reporting separately
# (docs/event-slicer.md "mode fractions"). Matched as plain substrings of
# the mode_{side} column (arena/mode_label.py's "+"-joined tag string, or
# "safety:<rule>" when SafetyWrapper overrode that tick) -- not an
# exhaustive enum, just the tags the task asked to be able to see.
_MODE_TAGS = ("ground", "alt_no_dive", "alt_hard_climb", "g_limit", "speed_floor")

OVERSHOOT_RANGE_M = 1500.0
OVERSHOOT_AA_DEG = 90.0


def other_side(side: str) -> str:
    if side not in ("a", "b"):
        raise ValueError(f"side must be 'a' or 'b', got {side!r}")
    return "b" if side == "a" else "a"


# --------------------------------------------------------------------------
# Column discovery / minimal-read support
# --------------------------------------------------------------------------


def _event_is_predicate(event_spec: str) -> bool:
    head = event_spec.split(":", 1)[0].split("&", 1)[0].strip()
    return head in _PREDICATE_NAMES


def required_columns(side: str, event_spec: str) -> List[str]:
    """Minimal CSV column set needed to evaluate ``event_spec`` and every
    window metric for ``side``, used as pandas ``usecols`` so a 14 MB round
    CSV with ~90 columns doesn't have to be read in full."""
    opp = other_side(side)
    cols = {
        "tick", "t", "distance_m",
        f"ta_{side}_deg", f"ta_{opp}_deg",
        f"aa_{side}_deg", f"aa_{opp}_deg",
        f"mode_{side}", f"mode_{opp}",
        f"{side}_own_alt_ft", f"{side}_own_g_acc",
    }
    if not _event_is_predicate(event_spec):
        col = event_spec.split("=", 1)[0].strip()
        cols.add(col)
    return sorted(cols)


def load_round_csv(path: Path, side: str, event_spec: str) -> pd.DataFrame:
    """Read one round CSV, restricted to the columns this tool needs, plus a
    derived ``closure_mps`` column (see ``add_closure``)."""
    cols = required_columns(side, event_spec)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in cols if c not in header]
    if missing:
        raise ValueError(
            f"{path}: CSV is missing column(s) {missing} needed for side={side!r} "
            f"event={event_spec!r} (available columns: {header})"
        )
    # keep_default_na=False: mode_a/mode_b/a_event/b_event legitimately
    # contain "" (no mode / no event that tick, arena/logging.py). pandas'
    # default NA handling would otherwise silently turn that "" into NaN,
    # which (a) makes a plain "!= ''" non-empty check wrongly fire (NaN's
    # str() is "nan", not "") and (b) is unnecessary here since every other
    # column is always fully populated by the simulator (no real missing
    # data to represent as NaN).
    df = pd.read_csv(path, usecols=cols, keep_default_na=False)
    df = df.sort_values("tick").reset_index(drop=True)
    add_closure(df)
    return df


def add_closure(df: pd.DataFrame) -> None:
    """``closure_mps``: positive while the two aircraft are closing
    (distance shrinking), computed from consecutive ``distance_m`` samples
    divided by the tick's dt (estimated as the median ``t`` step, robust to
    the first row / any missing ticks). First row is NaN (no previous tick
    to diff against)."""
    dist = df["distance_m"].to_numpy(dtype=float)
    t = df["t"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else float("nan")
    closure = np.full(len(dist), np.nan, dtype=float)
    if len(dist) > 1 and dt > 0:
        closure[1:] = (dist[:-1] - dist[1:]) / dt
    df["closure_mps"] = closure
    df.attrs["dt"] = dt


# --------------------------------------------------------------------------
# Event detection
# --------------------------------------------------------------------------


def rising_edges(mask: pd.Series) -> List[int]:
    """Positional indices where ``mask`` goes False/NaN -> True. Index 0
    counts as an edge iff ``mask[0]`` is True (no earlier tick to compare)."""
    m = mask.fillna(False).to_numpy(dtype=bool)
    if len(m) == 0:
        return []
    prev = np.concatenate(([False], m[:-1]))
    return list(np.nonzero(m & ~prev)[0])


def falling_edges(mask: pd.Series) -> List[int]:
    """Positional indices where ``mask`` goes True -> False/NaN."""
    m = mask.fillna(False).to_numpy(dtype=bool)
    if len(m) == 0:
        return []
    prev = np.concatenate(([False], m[:-1]))
    return list(np.nonzero(~m & prev)[0])


def local_minima(distance: pd.Series) -> List[int]:
    """Positional indices of every strict local minimum of ``distance``
    (``merge`` event: "兩機錯身／首次最近距離"). A tick counts when distance
    strictly decreased into it and did not strictly decrease out of it
    (``d[i] < d[i-1] and d[i] <= d[i+1]``) -- the point where closing stops.
    Endpoints (first/last tick) are never reported (no two-sided neighbor to
    compare). Limitation: on a noisy/oscillating trace this can fire more
    than once per actual merge; see docs/event-slicer.md."""
    d = distance.to_numpy(dtype=float)
    idxs = []
    for i in range(1, len(d) - 1):
        if d[i] < d[i - 1] and d[i] <= d[i + 1]:
            idxs.append(i)
    return idxs


def in_cone_mask(df: pd.DataFrame, side: str, cfg: ArenaConfig) -> pd.Series:
    """Referee's own "in attack envelope" condition (arena/referee.py
    ``Referee.step``'s ``in_env_a``/``in_env_b``), reimplemented from the
    CSV's own ``ta_*``/``distance_m`` columns (same cone-half-angle /
    range-band constants, ``ArenaConfig`` defaults unless overridden)."""
    min_m = cfg.attack_min_range_ft * geo.FT2M
    max_m = cfg.attack_max_range_ft * geo.FT2M
    ta = df[f"ta_{side}_deg"].abs()
    return (ta <= cfg.cone_half_angle_deg) & (df["distance_m"] >= min_m) & (df["distance_m"] <= max_m)


def _parse_predicate_clauses(spec: str) -> List[Tuple[str, Optional[float]]]:
    clauses: List[Tuple[str, Optional[float]]] = []
    for part in spec.split("&"):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, val = part.split(":", 1)
            clauses.append((name.strip(), float(val)))
        else:
            clauses.append((part.strip(), None))
    return clauses


def _geometric_mask(df: pd.DataFrame, side: str, spec: str) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for name, val in _parse_predicate_clauses(spec):
        if name == "range_lt":
            mask &= df["distance_m"] < val
        elif name == "ta_lt":
            mask &= df[f"ta_{side}_deg"].abs() < val
        elif name == "closure_gt":
            mask &= df["closure_mps"] > val
        else:
            raise ValueError(f"unknown predicate clause {name!r} in event spec {spec!r}")
    return mask


def _column_event_mask(df: pd.DataFrame, spec: str) -> pd.Series:
    if "=" in spec:
        col, value = spec.split("=", 1)
        col, value = col.strip(), value.strip()
        if col not in df.columns:
            raise ValueError(f"event column {col!r} not found in CSV")
        return df[col].astype(str) == value
    col = spec.strip()
    if col not in df.columns:
        raise ValueError(f"event column {col!r} not found in CSV")
    return df[col].astype(str) != ""


_KILL_FUNNEL = None


def _kill_funnel():
    global _KILL_FUNNEL
    if _KILL_FUNNEL is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_kill_funnel", Path(__file__).with_name("kill_funnel.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kill_funnel"] = mod  # needed if it defines dataclasses
        spec.loader.exec_module(mod)
        _KILL_FUNNEL = mod
    return _KILL_FUNNEL


def shift_event_index(t: np.ndarray, event_index: int, offset_s: float) -> Optional[int]:
    """First tick at or after ``t[event_index] + offset_s``; None if the
    round ends before that (``--offset``: window [t+offset, t+offset+N])."""
    if offset_s <= 0.0:
        return event_index
    target = t[event_index] + offset_s - 1e-9
    j = int(np.searchsorted(t, target, side="left"))
    return j if j < len(t) else None


def detect_events(df: pd.DataFrame, side: str, event_spec: str, cfg: ArenaConfig) -> List[int]:
    """Return sorted positional tick indices (into ``df``, 0-based) where
    ``event_spec`` fires. See module docstring / docs/event-slicer.md for
    the full predicate grammar."""
    head = event_spec.split(":", 1)[0].split("&", 1)[0].strip()
    if head == "cone_entry":
        return rising_edges(in_cone_mask(df, side, cfg))
    if head == "cone_exit":
        return falling_edges(in_cone_mask(df, side, cfg))
    if head == "merge":
        return local_minima(df["distance_m"])
    if head == "first_merge":
        # Same definition as tools/kill_funnel.py t_merge (smoothed
        # distance, zigzag trough with >=1000 m prominence), so the two
        # tools agree on "the first merge" of a round.
        idx = _kill_funnel().find_first_merge_idx(df["distance_m"].to_numpy(dtype=float))
        return [] if idx is None else [int(idx)]
    if head in ("range_lt", "closure_gt", "ta_lt"):
        return rising_edges(_geometric_mask(df, side, event_spec))
    return rising_edges(_column_event_mask(df, event_spec))


# --------------------------------------------------------------------------
# Per-event window metrics
# --------------------------------------------------------------------------


@dataclass
class EventWindowMetrics:
    run: str
    opponent: str
    round: int
    side: str
    event_source: str
    event_index: int
    event_tick: int
    event_time_s: float
    window_s: float
    window_actual_s: float
    window_truncated: bool
    init_distance_m: float
    ta_start_deg: float
    ta_end_deg: float
    ta_max_deg: float
    ta_delta_deg: float
    cone_time_s: float
    cone_frac: float
    started_in_cone: bool
    left_cone: bool
    left_cone_time_s: float
    overshoot: bool
    overshoot_time_s: float
    countered: bool
    countered_time_s: float
    mode_ground_frac: float
    mode_alt_no_dive_frac: float
    mode_alt_hard_climb_frac: float
    mode_g_limit_frac: float
    mode_speed_floor_frac: float
    min_alt_m: float
    closure_median_mps: float
    nz_abs_max: float


def _mode_frac(series: pd.Series, tag: str) -> float:
    s = series.fillna("").astype(str)
    if len(s) == 0:
        return float("nan")
    return float(s.str.contains(tag, regex=False).mean())


def compute_window_metrics(
    df: pd.DataFrame,
    side: str,
    event_index: int,
    window_s: float,
    cfg: ArenaConfig,
    run: str,
    opponent: str,
    round_idx: int,
    event_source: str,
) -> EventWindowMetrics:
    opp = other_side(side)
    t = df["t"].to_numpy(dtype=float)
    n = len(df)
    t0 = float(t[event_index])

    i_end = event_index
    while i_end + 1 < n and t[i_end + 1] <= t0 + window_s + 1e-9:
        i_end += 1
    window_actual_s = float(t[i_end] - t0)
    window_truncated = bool(t[-1] < t0 + window_s - 1e-6)

    win = df.iloc[event_index : i_end + 1]

    ta_own = df[f"ta_{side}_deg"].to_numpy(dtype=float)
    win_ta = win[f"ta_{side}_deg"]
    ta_start = float(ta_own[event_index])
    ta_end = float(ta_own[i_end])

    cone = in_cone_mask(df, side, cfg)
    win_cone = cone.iloc[event_index : i_end + 1]
    dt = df.attrs.get("dt", float("nan"))
    cone_time_s = float(win_cone.sum() * dt) if dt == dt else float("nan")  # dt==dt False iff NaN
    cone_frac = float(win_cone.mean()) if len(win_cone) else float("nan")
    started_in_cone = bool(cone.iloc[event_index])

    left_idx = None
    if started_in_cone:
        for j in range(event_index + 1, i_end + 1):
            if not cone.iloc[j]:
                left_idx = j
                break
    left_cone = left_idx is not None
    left_cone_time_s = float(t[left_idx] - t0) if left_idx is not None else float("nan")

    aa_own = df[f"aa_{side}_deg"].to_numpy(dtype=float)
    distance = df["distance_m"].to_numpy(dtype=float)
    crossed = np.zeros(n, dtype=bool)
    crossed[1:] = (aa_own[:-1] < OVERSHOOT_AA_DEG) & (aa_own[1:] >= OVERSHOOT_AA_DEG)
    overshoot_mask = crossed & (distance < OVERSHOOT_RANGE_M)
    overshoot_idx = None
    for j in range(event_index, i_end + 1):
        if overshoot_mask[j]:
            overshoot_idx = j
            break
    overshoot = overshoot_idx is not None
    overshoot_time_s = float(t[overshoot_idx] - t0) if overshoot_idx is not None else float("nan")

    opp_cone = in_cone_mask(df, opp, cfg)
    countered_idx = None
    for j in range(event_index, i_end + 1):
        if bool(opp_cone.iloc[j]):
            countered_idx = j
            break
    countered = countered_idx is not None
    countered_time_s = float(t[countered_idx] - t0) if countered_idx is not None else float("nan")

    mode_col = win[f"mode_{side}"]
    mode_fracs = {tag: _mode_frac(mode_col, tag) for tag in _MODE_TAGS}

    alt_m = win[f"{side}_own_alt_ft"].to_numpy(dtype=float) * geo.FT2M
    min_alt_m = float(np.min(alt_m)) if len(alt_m) else float("nan")

    closure_win = win["closure_mps"].dropna()
    closure_median = float(closure_win.median()) if len(closure_win) else float("nan")

    nz = win[f"{side}_own_g_acc"].to_numpy(dtype=float)
    nz_abs_max = float(np.max(np.abs(nz))) if len(nz) else float("nan")

    return EventWindowMetrics(
        run=run, opponent=opponent, round=round_idx, side=side, event_source=event_source,
        event_index=event_index, event_tick=int(df["tick"].iloc[event_index]), event_time_s=t0,
        window_s=window_s, window_actual_s=window_actual_s, window_truncated=window_truncated,
        init_distance_m=float(distance[0]),
        ta_start_deg=ta_start, ta_end_deg=ta_end, ta_max_deg=float(win_ta.abs().max()), ta_delta_deg=ta_end - ta_start,
        cone_time_s=cone_time_s, cone_frac=cone_frac,
        started_in_cone=started_in_cone, left_cone=left_cone, left_cone_time_s=left_cone_time_s,
        overshoot=overshoot, overshoot_time_s=overshoot_time_s,
        countered=countered, countered_time_s=countered_time_s,
        mode_ground_frac=mode_fracs["ground"], mode_alt_no_dive_frac=mode_fracs["alt_no_dive"],
        mode_alt_hard_climb_frac=mode_fracs["alt_hard_climb"], mode_g_limit_frac=mode_fracs["g_limit"],
        mode_speed_floor_frac=mode_fracs["speed_floor"],
        min_alt_m=min_alt_m, closure_median_mps=closure_median, nz_abs_max=nz_abs_max,
    )


# --------------------------------------------------------------------------
# Run-directory discovery
# --------------------------------------------------------------------------

_ROUND_RE = re.compile(r"round_(\d+)\.csv$")


def iter_round_csvs(run_dirs: Sequence[str]) -> List[Tuple[str, str, int, Path]]:
    """Yield ``(run, opponent, round_idx, csv_path)`` for every
    ``round_*.csv`` found under each of ``run_dirs`` (recursively).

    ``run`` is the ``--runs`` argument string exactly as given (unambiguous
    even when two args share a basename like ".../candidate"); ``opponent``
    is the CSV's parent directory path *relative to that run dir* (e.g.
    ``"safe_official_sac_3000ft"`` when round CSVs sit one level deeper
    under a per-opponent folder, or ``""`` when they sit directly in the
    given run dir)."""
    out: List[Tuple[str, str, int, Path]] = []
    for run_arg in run_dirs:
        run_path = Path(run_arg)
        if not run_path.is_dir():
            raise FileNotFoundError(f"--runs entry is not a directory: {run_arg}")
        for csv_path in sorted(run_path.rglob("round_*.csv")):
            m = _ROUND_RE.search(csv_path.name)
            round_idx = int(m.group(1)) if m else -1
            rel_parent = csv_path.parent.relative_to(run_path)
            opponent = "" if str(rel_parent) == "." else str(rel_parent).replace("\\", "/")
            out.append((run_arg, opponent, round_idx, csv_path))
    return out


# --------------------------------------------------------------------------
# Top-level driver
# --------------------------------------------------------------------------


def build_event_table(
    run_dirs: Sequence[str],
    side: str,
    event_spec: str,
    windows_s: Sequence[float],
    cfg: Optional[ArenaConfig] = None,
    offset_s: float = 0.0,
) -> pd.DataFrame:
    """Scan every round CSV under ``run_dirs``, detect ``event_spec`` on
    ``side``, and compute window metrics for every (event, window) pair.
    Returns one row per pair (empty DataFrame, with the right columns, if no
    events fire anywhere)."""
    cfg = cfg or ArenaConfig()
    rows: List[Dict] = []
    for run, opponent, round_idx, csv_path in iter_round_csvs(run_dirs):
        df = load_round_csv(csv_path, side, event_spec)
        event_idxs = detect_events(df, side, event_spec, cfg)
        t_arr = df["t"].to_numpy(dtype=float)
        for raw_idx in event_idxs:
            event_idx = shift_event_index(t_arr, raw_idx, offset_s)
            if event_idx is None:
                continue
            for w in windows_s:
                m = compute_window_metrics(
                    df, side, event_idx, w, cfg,
                    run=run, opponent=opponent, round_idx=round_idx, event_source=event_spec,
                )
                rows.append(dataclasses_asdict_ordered(m))
    if not rows:
        return pd.DataFrame(columns=[f.name for f in EventWindowMetrics.__dataclass_fields__.values()])
    return pd.DataFrame(rows)


def dataclasses_asdict_ordered(m: EventWindowMetrics) -> Dict:
    import dataclasses

    return dataclasses.asdict(m)


_NUMERIC_METRICS = (
    "ta_start_deg", "ta_end_deg", "ta_max_deg", "ta_delta_deg",
    "cone_time_s", "cone_frac", "left_cone_time_s", "overshoot_time_s", "countered_time_s",
    "mode_ground_frac", "mode_alt_no_dive_frac", "mode_alt_hard_climb_frac",
    "mode_g_limit_frac", "mode_speed_floor_frac",
    "min_alt_m", "closure_median_mps", "nz_abs_max", "window_actual_s",
)
_BOOL_METRICS = ("started_in_cone", "left_cone", "overshoot", "countered", "window_truncated")


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.{nd}g}"


def summarize_markdown(df_events: pd.DataFrame, window_s: float, group_by: Optional[str] = None) -> str:
    """One markdown table of median/p25/p75 (numeric) or proportion (bool)
    per metric, for the events whose ``window_s`` matches, optionally one
    table per ``group_by`` value (e.g. ``"opponent"``) plus an overall row."""
    sub = df_events[df_events["window_s"] == window_s]
    lines = [f"### window = {window_s:g} s (n = {len(sub)} events)", ""]
    if len(sub) == 0:
        lines.append("_no events_")
        return "\n".join(lines)

    groups: List[Tuple[str, pd.DataFrame]] = [("ALL", sub)]
    if group_by and group_by in sub.columns:
        for key, g in sub.groupby(group_by):
            groups.append((str(key), g))

    header = ["metric"] + [f"{name} (n={len(g)})" for name, g in groups]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for metric in _NUMERIC_METRICS:
        row = [metric]
        for _, g in groups:
            vals = g[metric].dropna()
            if len(vals) == 0:
                row.append("n/a")
            else:
                row.append(
                    f"{_fmt(vals.median())} (p25={_fmt(vals.quantile(0.25))}, p75={_fmt(vals.quantile(0.75))})"
                )
        lines.append("| " + " | ".join(row) + " |")
    for metric in _BOOL_METRICS:
        row = [metric + " (prop.)"]
        for _, g in groups:
            vals = g[metric]
            row.append(_fmt(float(vals.mean())) if len(vals) else "n/a")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="one or more run directories (searched recursively for round_*.csv)")
    p.add_argument("--side", choices=("a", "b"), default="a", help="which side is '我方' (default: a)")
    p.add_argument("--event", required=True, help="event source: a CSV column (optionally '=value'), or a built-in predicate (see docs/event-slicer.md)")
    p.add_argument("--windows", default="3,5,10", help="comma-separated window lengths in seconds (default: 3,5,10)")
    p.add_argument("--out", required=True, help="output directory (events.csv + summary.md written here)")
    p.add_argument("--offset", type=float, default=0.0, help="start each window this many seconds after the event (window = [t+offset, t+offset+N]); default 0")
    p.add_argument("--group-by", default="opponent", choices=("opponent", "run", "none"), help="grouping dimension for the markdown summary (default: opponent)")
    args = p.parse_args(argv)

    windows = [float(x) for x in args.windows.split(",") if x.strip()]
    cfg = ArenaConfig()

    df_events = build_event_table(args.runs, args.side, args.event, windows, cfg, offset_s=args.offset)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_csv = out_dir / "events.csv"
    df_events.to_csv(events_csv, index=False)

    group_by = None if args.group_by == "none" else args.group_by
    md_lines = [
        f"# event-slicer: `{args.event}` (side={args.side}, offset={args.offset:g} s)",
        "",
        f"runs: {', '.join(args.runs)}",
        "",
        f"total events: {len(df_events[df_events['window_s'] == windows[0]]) if len(df_events) else 0}",
        "",
    ]
    for w in windows:
        md_lines.append(summarize_markdown(df_events, w, group_by=group_by))
        md_lines.append("")
    summary_md = out_dir / "summary.md"
    summary_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"events: {len(df_events)} rows -> {events_csv}")
    print(f"summary -> {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
