# -*- coding: utf-8 -*-
"""tools/analyze_modes.py -- mode-switch diagnostic statistics for arena round
CSVs (docs/analyze-modes.md has the full write-up).

Motivation: our rule-based agent (``arena/agents/bfm_v1.py``, named preset
``V1_BASE_0929b``) tags every tick with a mode label (``self.mode`` ->
CSV columns ``mode_a``/``mode_b``, see ``docs/bfm-v1-scaffold.md`` for the
label vocabulary). When a human tunes the mode-switch thresholds inside that
agent, they need data on how the labels actually behaved (time share, dwell
time, how often it flips back and forth, what the geometry looked like at
each switch) -- not just win/loss. This module is pure measurement: it never
runs a match and never contains, suggests, or tunes any control law or
threshold value. It only reads already-written round CSVs (``arena/
logging.py``'s ``CsvWriter`` output) and ``round_*.json`` result files, and
computes statistics.

Reused, not reimplemented (``tools/kill_funnel.py``):
``classify_round`` (kill / nokill_cone / never_cone, side-"a"-literal, see
that module's own docstring) and ``find_segments`` (contiguous True-runs of
a boolean mask, used here for the in-cone mask).

1-tick obs/metric offset (docs/diagnosis-0929b-energy.md Sec. 0): a CSV row
``i``'s ``a_*``/``b_*`` *obs* columns (incl. ``mode_a``/``mode_b``, the
decision) describe the state *before* that tick's action was applied; the
same row's referee *metric* columns (``distance_m``, ``ta_a_deg``, ...)
describe the state *after* the action was applied and the sim stepped. So
row ``i+1``'s obs/mode is the actual response to row ``i``'s metric state
(row ``i+1``'s obs is read from the same post-step state that produced row
``i``'s metrics). Consequently, for "the state at the physical moment mode
first became M, first appearing at row ``idx``": own-aircraft obs columns
(``{side}_own_vt_fps`` / ``_alt_ft`` / ``_g_acc``) are read at row ``idx``
(they are the pre-step input that led to this decision), while referee
metric columns (``distance_m`` / ``ta_{side}_deg`` / ``aa_{side}_deg``) are
read at row ``idx - 1`` (the post-step state of the *previous* tick, which
is the same physical instant). See ``compute_round_tables`` /
``_TRANSITION_METRIC_COLS`` below.

Usage::

    .venv/Scripts/python.exe tools/analyze_modes.py \\
        --runs runs/mx-0929b-self-s0-2026-10-04 \\
        --side a \\
        --out runs/analysis-modes-2026-10-04/self

See docs/analyze-modes.md for every flag and output-column definition.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena.config import ArenaConfig  # noqa: E402
from tools.kill_funnel import classify_round, find_segments  # noqa: E402

FT_TO_M = 0.3048
FPS_TO_KTS = 0.5924838012959  # 1 ft/s in knots (same constant as tools/kill_funnel.py)

_ROUND_RE = re.compile(r"round_(\d+)\.csv$")
_OPP_DIST_RE = re.compile(r"^(?P<opp>.+)_(?P<dist>\d+)ft$")
_NONE_MODE = "(none)"  # display label for an empty mode_{side} string


# ---------------------------------------------------------------------------
# round discovery
# ---------------------------------------------------------------------------

def _resolve_run_dirs(run_args: Sequence[str]) -> List[Tuple[str, Path]]:
    """Each ``--runs`` entry is either a literal directory, or a glob
    pattern expanded with ``glob.glob``. Returns ``(label, path)`` pairs;
    ``label`` is the exact argument string for a literal directory, or the
    matched path string for a glob (mirrors ``tools/event_slicer.py``'s
    ``iter_round_csvs`` "run" field, generalised to the glob case it does
    not support)."""
    out: List[Tuple[str, Path]] = []
    for run_arg in run_args:
        direct = Path(run_arg)
        if direct.is_dir():
            out.append((run_arg, direct))
            continue
        matches = sorted(p for p in glob.glob(run_arg) if Path(p).is_dir())
        if not matches:
            raise FileNotFoundError(f"--runs entry is not a directory and matched no glob: {run_arg}")
        out.extend((m, Path(m)) for m in matches)
    return out


def iter_round_refs(run_args: Sequence[str]) -> List[Dict]:
    """Yield one dict per ``round_*.csv`` found (recursively) under each
    resolved ``--runs`` directory, paired with its sibling ``round_*.json``.

    Path layout assumed (matches ``tools/eval_gate.py`` / ``tools/
    kill_funnel.py``'s own documented structure):
    ``<run_root>/[candidate|baseline/]<opponent>_<dist>ft/round_<r>.csv``.
    The ``candidate``/``baseline`` layer is optional (event_slicer-style
    callers may pass a directory that already points *inside* one variant).
    """
    refs: List[Dict] = []
    for run_label, run_root in _resolve_run_dirs(run_args):
        for csv_path in sorted(run_root.rglob("round_*.csv")):
            json_path = csv_path.with_suffix(".json")
            if not json_path.exists():
                raise FileNotFoundError(f"missing sibling round json: {json_path}")
            m = _ROUND_RE.search(csv_path.name)
            round_idx = int(m.group(1)) if m else -1
            rel_parts = csv_path.parent.relative_to(run_root).parts
            if rel_parts and rel_parts[0] in ("candidate", "baseline"):
                variant = rel_parts[0]
                opp_dist_part = rel_parts[1] if len(rel_parts) > 1 else ""
            else:
                variant = ""
                opp_dist_part = rel_parts[-1] if rel_parts else ""
            dm = _OPP_DIST_RE.match(opp_dist_part)
            if dm:
                opponent, dist_ft = dm.group("opp"), int(dm.group("dist"))
            else:
                opponent, dist_ft = opp_dist_part, None
            round_key = f"{run_label}|{variant}|{opp_dist_part}|r{round_idx}"
            refs.append(dict(
                run=run_label, variant=variant, opponent=opponent, dist_ft=dist_ft,
                round_idx=round_idx, csv_path=csv_path, json_path=json_path, round_key=round_key,
            ))
    return refs


# ---------------------------------------------------------------------------
# per-round loading
# ---------------------------------------------------------------------------

def load_round_frame(csv_path: Path, side: str) -> pd.DataFrame:
    """Read one round CSV and return a side-normalised frame with columns
    ``t``, ``distance_m``, ``mode`` (``mode_{side}``, empty string filled in
    as ``""``, never NaN), ``ta_deg``, ``aa_deg`` (NaN column if the CSV has
    no ``aa_{side}_deg``), ``own_vt_fps``, ``own_alt_ft``, ``own_nz_abs``."""
    header = pd.read_csv(csv_path, nrows=0).columns
    required = ["t", "distance_m", f"mode_{side}", f"ta_{side}_deg",
                f"{side}_own_vt_fps", f"{side}_own_alt_ft", f"{side}_own_g_acc"]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"{csv_path}: missing required column(s) {missing}")
    aa_col = f"aa_{side}_deg"
    has_aa = aa_col in header
    usecols = required + ([aa_col] if has_aa else [])
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    out = pd.DataFrame({
        "t": df["t"].to_numpy(dtype=float),
        "distance_m": df["distance_m"].to_numpy(dtype=float),
        "mode": df[f"mode_{side}"].fillna("").astype(str).to_numpy(),
        "ta_deg": df[f"ta_{side}_deg"].to_numpy(dtype=float),
        "aa_deg": df[aa_col].to_numpy(dtype=float) if has_aa else np.full(len(df), np.nan),
        "own_vt_fps": df[f"{side}_own_vt_fps"].to_numpy(dtype=float),
        "own_alt_ft": df[f"{side}_own_alt_ft"].to_numpy(dtype=float),
        "own_nz_abs": df[f"{side}_own_g_acc"].abs().to_numpy(dtype=float),
    })
    return out


# ---------------------------------------------------------------------------
# mode segmentation (new utility: contiguous equal-value runs of a string
# array -- generic, not specific to any geometric/control definition)
# ---------------------------------------------------------------------------

def mode_segments(mode_values: np.ndarray) -> List[Tuple[str, int, int]]:
    """Contiguous runs of an identical ``mode`` value -> list of
    ``(mode, start_idx, end_idx)`` with ``end_idx`` exclusive, in order."""
    n = len(mode_values)
    if n == 0:
        return []
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = mode_values[1:] != mode_values[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)
    return [(mode_values[s], int(s), int(e)) for s, e in zip(starts, ends)]


# ---------------------------------------------------------------------------
# per-round tables: occupancy / dwell, transitions, chattering
# ---------------------------------------------------------------------------

def compute_round_tables(meta: Dict, df: pd.DataFrame, cfg: ArenaConfig,
                          chatter_window_s: float) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Returns ``(occupancy_rows, transition_rows, chatter_rows)`` for one
    round. ``meta`` is merged into every output row."""
    n = len(df)
    dt = cfg.dt
    round_duration_s = n * dt
    t = df["t"].to_numpy()
    mode_arr = df["mode"].to_numpy()
    segs = mode_segments(mode_arr)

    occ_rows: List[Dict] = []
    for mode, s, e in segs:
        n_ticks = e - s
        occ_rows.append(dict(
            **meta, mode=(mode if mode else _NONE_MODE),
            n_ticks=n_ticks, duration_s=n_ticks * dt, round_duration_s=round_duration_s,
        ))

    trans_rows: List[Dict] = []
    for k in range(1, len(segs)):
        from_mode, _, _ = segs[k - 1]
        to_mode, idx, _ = segs[k]
        metric_idx = idx - 1  # see module docstring: 1-tick obs/metric alignment
        trans_rows.append(dict(
            **meta, transition_order=k, idx=idx, t=float(t[idx]),
            from_mode=(from_mode if from_mode else _NONE_MODE),
            to_mode=(to_mode if to_mode else _NONE_MODE),
            distance_m=float(df["distance_m"].iat[metric_idx]),
            ta_deg=float(df["ta_deg"].iat[metric_idx]),
            aa_deg=float(df["aa_deg"].iat[metric_idx]),
            own_vt_fps=float(df["own_vt_fps"].iat[idx]),
            own_vt_kts=float(df["own_vt_fps"].iat[idx]) * FPS_TO_KTS,
            own_alt_ft=float(df["own_alt_ft"].iat[idx]),
            own_nz_abs=float(df["own_nz_abs"].iat[idx]),
        ))

    # Non-overlapping scan: once an X->Y->X round trip is counted, resume
    # scanning *after* the consumed pair (the returning transition becomes
    # the last thing "used up" -- the next candidate pair starts at the
    # transition following it), so a long A/B/A/B/... alternation is not
    # counted once per adjacent pair (that double/triple-counts every
    # transition). k indexes trans_rows (0-based) here.
    chatter_rows: List[Dict] = []
    k = 1
    while k < len(trans_rows):
        prev, cur = trans_rows[k - 1], trans_rows[k]
        # A -> B (prev) then B -> A (cur): round trip back to the mode we left.
        if prev["from_mode"] == cur["to_mode"] and prev["to_mode"] == cur["from_mode"]:
            elapsed = cur["t"] - prev["t"]
            if elapsed <= chatter_window_s:
                pair = "|".join(sorted((prev["from_mode"], prev["to_mode"])))
                chatter_rows.append(dict(
                    **meta, from_mode=prev["from_mode"], via_mode=prev["to_mode"], pair=pair,
                    t_leave=prev["t"], t_return=cur["t"], elapsed_s=elapsed,
                    distance_m_at_leave=prev["distance_m"], ta_deg_at_leave=prev["ta_deg"],
                    distance_m_at_return=cur["distance_m"], ta_deg_at_return=cur["ta_deg"],
                ))
                k += 2  # consume both transitions of this round trip; don't re-match them
                continue
        k += 1

    return occ_rows, trans_rows, chatter_rows


# ---------------------------------------------------------------------------
# failure attribution
# ---------------------------------------------------------------------------

def _append_window_modes(rows: List[Dict], meta: Dict, df: pd.DataFrame, anchor_type: str,
                          anchor_idx: int, window_ticks: int) -> None:
    n = len(df)
    lo = max(0, anchor_idx - window_ticks)
    hi = min(n, anchor_idx + window_ticks + 1)
    window_modes = df["mode"].iloc[lo:hi]
    total = len(window_modes)
    anchor_t = float(df["t"].iat[anchor_idx])
    for mode, cnt in window_modes.value_counts().items():
        rows.append(dict(
            **meta, anchor_type=anchor_type, anchor_t=anchor_t, anchor_idx=int(anchor_idx),
            window_n_ticks=total, mode=(mode if mode else _NONE_MODE),
            n_ticks_in_window=int(cnt), frac_in_window=(cnt / total) if total else float("nan"),
        ))


def compute_failure_attribution(meta: Dict, df: pd.DataFrame, result: str, cfg: ArenaConfig,
                                 window_s: float) -> Tuple[List[Dict], List[Dict]]:
    """``(fail_window_rows, cone_exit_rows)`` for one round.

    ``fail_window_rows`` (only for non-kill rounds, per task spec): mode
    composition in the ``+/- window_s`` seconds around (a) the TA-minimum
    tick and (b) the first tick entering the 500-3000 ft range band. This
    uses the raw (unshifted) ``mode`` column over a multi-second window, so
    the single-tick obs/metric offset is immaterial here (see module
    docstring; it only matters for single-tick snapshots).

    ``cone_exit_rows`` (every round, not just non-kill, since "last cone
    exit" is a well-defined question regardless of outcome): the mode at
    the last tick the round was ever inside the attack cone, plus whether
    the round ended while still inside it (no actual "exit" to report).
    """
    n = len(df)
    fps = 1.0 / cfg.dt
    window_ticks = max(1, round(window_s * fps))

    min_m = cfg.attack_min_range_ft * FT_TO_M
    max_m = cfg.attack_max_range_ft * FT_TO_M
    in_band = (df["distance_m"] >= min_m) & (df["distance_m"] <= max_m)
    in_cone = in_band & (df["ta_deg"] <= cfg.cone_half_angle_deg)

    fail_rows: List[Dict] = []
    if result != "kill":
        ta_min_idx = int(np.argmin(df["ta_deg"].to_numpy()))
        _append_window_modes(fail_rows, meta, df, "ta_min", ta_min_idx, window_ticks)

        band_idxs = np.flatnonzero(in_band.to_numpy())
        if band_idxs.size:
            _append_window_modes(fail_rows, meta, df, "range_entry", int(band_idxs[0]), window_ticks)
        else:
            fail_rows.append(dict(
                **meta, anchor_type="range_entry", anchor_t=float("nan"), anchor_idx=-1,
                window_n_ticks=0, mode="(anchor_not_reached)", n_ticks_in_window=0, frac_in_window=1.0,
            ))

    cone_rows: List[Dict] = []
    segs = find_segments(in_cone.to_numpy())
    if segs:
        last_s, last_e = segs[-1]
        exit_idx = last_e - 1  # last tick the metric columns still show "in cone"
        exited = last_e < n
        # docs/diagnosis-0929b-energy.md Sec. 0: in_cone is derived from the
        # referee *metric* columns at row exit_idx (post-step state); the
        # mode that is the *actual response* to that physical moment is row
        # exit_idx + 1's mode_{side} (same alignment as transition snapshots
        # above, just the other direction -- metric at i, mode at i+1).
        # Edge case: if the round ends exactly while still in cone
        # (not exited), there is no row i+1 to read; fall back to the last
        # row's own mode (no shift possible).
        mode_idx = exit_idx + 1 if exited else exit_idx
        cone_rows.append(dict(
            **meta, n_cone_segments=len(segs),
            last_cone_exit_t=float(df["t"].iat[exit_idx]),
            exited_before_round_end=bool(exited),
            mode_at_last_cone_exit=(df["mode"].iat[mode_idx] or _NONE_MODE),
        ))

    return fail_rows, cone_rows


# ---------------------------------------------------------------------------
# top-level driver
# ---------------------------------------------------------------------------

def build_tables(run_args: Sequence[str], side: str, chatter_window_s: float,
                  fail_window_s: float, cfg: Optional[ArenaConfig] = None) -> Dict[str, pd.DataFrame]:
    """Scan every round CSV under ``run_args``, compute every table, return
    a dict of DataFrames (``rounds``, ``occupancy``, ``transitions``,
    ``chattering``, ``failure_window``, ``cone_exit``)."""
    cfg = cfg or ArenaConfig()
    refs = iter_round_refs(run_args)

    rounds_rows: List[Dict] = []
    occ_rows: List[Dict] = []
    trans_rows: List[Dict] = []
    chatter_rows: List[Dict] = []
    fail_rows: List[Dict] = []
    cone_rows: List[Dict] = []

    for ref in refs:
        j = json.loads(ref["json_path"].read_text(encoding="utf-8"))
        result = classify_round(j)
        df = load_round_frame(ref["csv_path"], side)
        meta = dict(
            run=ref["run"], variant=ref["variant"], opponent=ref["opponent"],
            dist_ft=ref["dist_ft"], round_idx=ref["round_idx"], round_key=ref["round_key"],
            side=side, result=result,
        )
        r_occ, r_trans, r_chatter = compute_round_tables(meta, df, cfg, chatter_window_s)
        r_fail, r_cone = compute_failure_attribution(meta, df, result, cfg, fail_window_s)
        occ_rows.extend(r_occ)
        trans_rows.extend(r_trans)
        chatter_rows.extend(r_chatter)
        fail_rows.extend(r_fail)
        cone_rows.extend(r_cone)
        rounds_rows.append(dict(
            **meta, n_ticks=len(df), round_duration_s=len(df) * cfg.dt,
            n_segments=len(mode_segments(df["mode"].to_numpy())),
            n_transitions=len(r_trans), n_chatter=len(r_chatter),
            reason=j.get("reason"), winner=j.get("winner"),
        ))

    def _mk(rows: List[Dict], cols: List[str]) -> pd.DataFrame:
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)

    return {
        "rounds": _mk(rounds_rows, ["run", "variant", "opponent", "dist_ft", "round_idx"]),
        "occupancy": _mk(occ_rows, ["run", "opponent", "round_idx", "mode", "duration_s"]),
        "transitions": _mk(trans_rows, ["run", "opponent", "round_idx", "from_mode", "to_mode"]),
        "chattering": _mk(chatter_rows, ["run", "opponent", "round_idx", "from_mode", "via_mode", "pair"]),
        "failure_window": _mk(fail_rows, ["run", "opponent", "round_idx", "anchor_type", "mode"]),
        "cone_exit": _mk(cone_rows, ["run", "opponent", "round_idx", "mode_at_last_cone_exit"]),
    }


# ---------------------------------------------------------------------------
# markdown report
# ---------------------------------------------------------------------------

def _fmt(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{nd}g}"


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _groups(df: pd.DataFrame, group_cols: List[str]) -> List[Tuple[str, pd.DataFrame]]:
    groups: List[Tuple[str, pd.DataFrame]] = [("ALL", df)]
    cols = [c for c in group_cols if c in df.columns]
    if cols and len(df):
        for key, g in df.groupby(cols, dropna=False):
            label = key if isinstance(key, str) else "/".join(str(k) for k in key)
            groups.append((label, g))
    return groups


_VARIANT_ORDER = ["candidate", "baseline"]


def _by_variant(df: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    """Split a table by ``variant`` (candidate/baseline are different agent
    specs -- bfm_v1 "V1_BASE_0929b" vs. bfm_v0 -- so their mode statistics
    must not be pooled into one combined table). Returns one
    ``(label, subframe)`` per distinct variant value present, candidate
    before baseline, any other value sorted after. If the table has no
    ``variant`` column or every row's ``variant`` is empty/absent, returns
    a single ``("ALL", df)`` entry (nothing to split)."""
    if "variant" not in df.columns or df.empty:
        return [("ALL", df)]
    present = [v for v in df["variant"].unique().tolist()]
    if len(present) == 1 and not present[0]:
        return [("ALL", df)]
    ordered = [v for v in _VARIANT_ORDER if v in present]
    ordered += sorted(v for v in present if v not in _VARIANT_ORDER)
    return [((v if v else "(no variant)"), df[df["variant"] == v]) for v in ordered]


def _occupancy_table(occ: pd.DataFrame, top_k: int) -> str:
    if occ.empty:
        return "_no data_"
    by_mode = occ.groupby("mode").agg(
        duration_s=("duration_s", "sum"), n_entries=("mode", "size"),
    )
    # total round time = sum of each distinct round's duration (every round
    # contributes its round_duration_s once, not once per mode segment)
    round_durs = occ.drop_duplicates("round_key")[["round_key", "round_duration_s"]]
    total_duration = round_durs["round_duration_s"].sum()
    dwell = occ.groupby("mode")["duration_s"].agg(
        dwell_median_s="median",
        dwell_p10_s=lambda s: s.quantile(0.10),
        dwell_p90_s=lambda s: s.quantile(0.90),
    )
    tab = by_mode.join(dwell).sort_values("duration_s", ascending=False).head(top_k)
    rows = []
    for mode, r in tab.iterrows():
        frac = r["duration_s"] / total_duration if total_duration else float("nan")
        rows.append([mode, _fmt(frac), int(r["n_entries"]), _fmt(r["dwell_median_s"]),
                     _fmt(r["dwell_p10_s"]), _fmt(r["dwell_p90_s"])])
    return md_table(["mode", "time_frac", "n_entries", "dwell_median_s", "dwell_p10_s", "dwell_p90_s"], rows)


def _transition_matrix_table(trans: pd.DataFrame, top_k: int) -> str:
    if trans.empty:
        return "_no data_"
    counts = trans.groupby(["from_mode", "to_mode"]).size().sort_values(ascending=False).head(top_k)
    rows = [[f, t, int(n)] for (f, t), n in counts.items()]
    return md_table(["from_mode", "to_mode", "count"], rows)


def _snapshot_table(trans: pd.DataFrame, top_k: int) -> str:
    if trans.empty:
        return "_no data_"
    metric_cols = ["distance_m", "ta_deg", "aa_deg", "own_vt_fps", "own_alt_ft", "own_nz_abs"]
    counts = trans.groupby(["from_mode", "to_mode"]).size().sort_values(ascending=False)
    top_pairs = counts.head(top_k).index
    rows = []
    for f, t in top_pairs:
        g = trans[(trans["from_mode"] == f) & (trans["to_mode"] == t)]
        cells = [f"{f} -> {t}", int(len(g))]
        for col in metric_cols:
            vals = g[col].dropna()
            if len(vals) == 0:
                cells.append("n/a")
            else:
                cells.append(f"{_fmt(vals.median())} (p10={_fmt(vals.quantile(0.10))}, p90={_fmt(vals.quantile(0.90))})")
        rows.append(cells)
    return md_table(["transition", "n"] + metric_cols, rows)


def _chattering_table(chatter: pd.DataFrame, top_k: int) -> str:
    """One row per *unordered* mode pair -- a leave-A-via-B round trip and a
    leave-B-via-A round trip are the same phenomenon (chattering between A
    and B), so they are merged here (grouped by the ``pair`` column, a
    sorted ``"A|B"`` key) rather than kept as two directional rows."""
    if chatter.empty:
        return "_no chattering events_"
    counts = chatter.groupby("pair").size().sort_values(ascending=False).head(top_k)
    rows = []
    for pair, n in counts.items():
        g = chatter[chatter["pair"] == pair]
        label = pair.replace("|", " <-> ")
        rows.append([
            label, int(n),
            _fmt(g["elapsed_s"].median()),
            _fmt(g["distance_m_at_leave"].median()),
            _fmt(g["ta_deg_at_leave"].median()),
        ])
    return md_table(["from <-> via", "n_events", "elapsed_median_s", "distance_m_median_at_leave", "ta_deg_median_at_leave"], rows)


def _failure_window_table(fail: pd.DataFrame, anchor_type: str, top_k: int) -> str:
    sub = fail[fail["anchor_type"] == anchor_type]
    if sub.empty:
        return "_no non-kill rounds reached this anchor_"
    n_rounds = sub["round_key"].nunique()
    agg = sub.groupby("mode")["frac_in_window"].agg(mean_frac="mean", n_rounds="count").sort_values("mean_frac", ascending=False).head(top_k)
    rows = [[mode, _fmt(r["mean_frac"]), int(r["n_rounds"])] for mode, r in agg.iterrows()]
    return f"(n_rounds with this anchor = {n_rounds})\n\n" + md_table(["mode", "mean_frac_in_window", "n_round_mode_pairs"], rows)


def _cone_exit_table(cone: pd.DataFrame) -> str:
    if cone.empty:
        return "_no round ever entered the attack cone_"
    counts = cone["mode_at_last_cone_exit"].value_counts()
    rows = [[mode, int(n)] for mode, n in counts.items()]
    still_in = int(cone["exited_before_round_end"].eq(False).sum())
    return (md_table(["mode_at_last_cone_exit", "n_rounds"], rows) +
            f"\n\n({still_in} round(s) were still inside the cone when the round ended -- "
            f"no actual exit to report for those)")


def build_markdown(tables: Dict[str, pd.DataFrame], args) -> str:
    lines = [
        "# analyze_modes 報告",
        "",
        "本工具只做模式標籤的統計量測，**不包含、也不建議任何控制律或模式切換門檻的修改**；"
        "門檻數值如何調整由使用者自行判斷。",
        "",
        f"- side = `{args.side}`（我方）",
        f"- runs = {', '.join(args.runs)}",
        f"- chatter_window_s = {args.chatter_window_s:g}",
        f"- fail_window_s = {args.fail_window_s:g}",
        f"- rounds processed = {len(tables['rounds'])}",
        "",
    ]

    lines += ["## 1. 模式時間占比與停留時間（依 variant 分開統計，前 {} 名）".format(args.top_k), ""]
    for label, g in _by_variant(tables["occupancy"]):
        lines += [f"### variant = {label}", "", _occupancy_table(g, args.top_k), ""]

    lines += ["## 2. 模式轉移矩陣（次數，依 variant 分開統計，前 {} 名）".format(args.top_k), ""]
    for label, g in _by_variant(tables["transitions"]):
        lines += [f"### variant = {label}", "", _transition_matrix_table(g, args.top_k), ""]

    lines += [f"## 3. 來回跳動（chattering，不重疊計數，window={args.chatter_window_s:g}s，"
              f"依 variant 分開統計，前 {args.top_k} 名；方向互逆的兩種轉移已合併為同一個無序對）", ""]
    for label, g in _by_variant(tables["chattering"]):
        lines += [f"### variant = {label}", "", _chattering_table(g, args.top_k), ""]

    lines += [f"## 4. 轉移當下狀態快照（前 {args.top_k} 名轉移對；"
              "distance_m/ta_deg/aa_deg 取轉移前一 tick 的 referee metric，"
              "own_vt_fps/own_alt_ft/own_nz_abs 取轉移當下 tick 的 obs，兩者是同一個物理瞬間，"
              "見本檔 module docstring 的 1-tick 對齊規則）", "",
              _snapshot_table(tables["transitions"], args.top_k), ""]

    lines += ["## 5. 失敗歸因（僅非擊殺回合）", "",
              f"### 5a. TA 最小時刻前後 {args.fail_window_s:g}s 模式占比", "",
              _failure_window_table(tables["failure_window"], "ta_min", args.top_k), "",
              f"### 5b. 首次進入 500-3000ft 射程帶前後 {args.fail_window_s:g}s 模式占比", "",
              _failure_window_table(tables["failure_window"], "range_entry", args.top_k), "",
              "### 5c. 每局最後一次離開攻擊錐時所處的模式（全部回合，含擊殺局）", "",
              _cone_exit_table(tables["cone_exit"]), ""]

    group_cols = [c for c in args.group_by if c != "none"]
    if group_cols:
        lines += ["## 6. 分組（{}）".format(" x ".join(group_cols)), ""]
        rounds = tables["rounds"]
        if not rounds.empty:
            cross = rounds.groupby(group_cols).size().rename("n_rounds").reset_index()
            rows = [[*(str(cross.loc[i, c]) for c in group_cols), int(cross.loc[i, "n_rounds"])]
                    for i in cross.index]
            lines += ["### 回合數分佈", "", md_table(group_cols + ["n_rounds"], rows), ""]
        for label, g_occ in _groups(tables["occupancy"], group_cols):
            if label == "ALL":
                continue
            lines += [f"### 模式時間占比 -- {label}", "", _occupancy_table(g_occ, args.top_k), ""]
        for label, g_trans in _groups(tables["transitions"], group_cols):
            if label == "ALL":
                continue
            lines += [f"### chattering 相關轉移矩陣節選 -- {label}", "", _transition_matrix_table(g_trans, args.top_k), ""]

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True,
                    help="one or more run directories (or glob patterns), searched recursively for round_*.csv")
    p.add_argument("--side", choices=("a", "b"), default="a",
                    help="which side is '我方' (default: a -- the candidate/baseline agent under test in "
                         "eval_gate's own convention is always side a, regardless of candidate/ or baseline/ subdir)")
    p.add_argument("--chatter-window-s", type=float, default=1.0,
                    help="A->B->A within this many seconds counts as chattering (default: 1.0)")
    p.add_argument("--fail-window-s", type=float, default=5.0,
                    help="+/- N seconds window around each failure-attribution anchor (default: 5.0)")
    p.add_argument("--out", required=True, help="output directory (CSVs + report.md written here)")
    p.add_argument("--group-by", default="opponent,result",
                    help="comma-separated grouping dims for section 6, any of "
                         "opponent,result,run,variant,none (default: opponent,result)")
    p.add_argument("--top-k", type=int, default=15, help="max rows shown per markdown table (default: 15)")
    args = p.parse_args(argv)
    args.group_by = [c.strip() for c in args.group_by.split(",") if c.strip()]

    cfg = ArenaConfig()
    tables = build_tables(args.runs, args.side, args.chatter_window_s, args.fail_window_s, cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)

    report_md = out_dir / "report.md"
    report_md.write_text(build_markdown(tables, args), encoding="utf-8")

    n_rounds = len(tables["rounds"])
    n_chatter = len(tables["chattering"])
    print(f"rounds processed: {n_rounds}")
    print(f"transitions: {len(tables['transitions'])}, chattering events: {n_chatter}")
    print(f"wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
