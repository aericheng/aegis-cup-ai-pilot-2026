"""Cone-exit trajectory plots (視覺化，讀 tools/analyze_cone_exit.py 的
``exits.csv`` 輸出，重跑逐 tick CSV，畫出每次出錐前後各 ``--window-s`` 秒的
機頭-目標幾何與控制輸出，讓人肉眼判斷滾轉/俯仰耦合)。

Read-only over ``analyze_cone_exit.py`` / its ``exits.csv`` and the round
CSVs it points at (``<run>/candidate/<cell>/<round>.csv``); this module does
not modify either. Reuses ``analyze_cone_exit.tick_features``/``in_cone``/
``CONE_DEG`` (loaded by file path -- ``tools/`` has no ``__init__.py``, same
technique ``tools/eval_gate.py`` uses for ``compare_agents.py``) so the
az/el/target_g reconstruction here is bit-identical to the analysis that
picked these exits, not a re-derivation that could silently drift from it.

Per run, the candidate's ``BfmV1Config`` (needed for ``fine_target_g`` and
``compute_geometry``'s ``fine_track_deg``) is rebuilt from that run's own
``summary.json``/``summary.txt`` candidate spec via
``arena.agent_spec.build_light_agent`` -- *not* a fresh ``BfmV1Config()`` --
because a candidate spec can override fields like ``fine_track_deg`` that
this module has no other way to recover.

Honesty note (also in the CLI's final print): az/el here are reconstructed
from the logged obs the same way ``analyze_cone_exit.py`` does, not read
from the referee directly; ``docs/cone-exit-analysis.md`` reports a median
~0.07 deg mismatch between this recomputed TA and the referee's own
``ta_a_deg`` column (which panel (b) plots directly, unmodified).

Usage:
  python tools/plot_cone_exits.py \
      --exits runs/analysis-cone-exit-2026-09-28/exits.csv \
      --out runs/plots-cone-exit-2026-09-29
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")  # noqa: E402 -- headless, must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena.agent_spec import build_light_agent  # noqa: E402


def _load_analyze_cone_exit():
    """Same technique ``tools/eval_gate.py`` uses for ``compare_agents.py``
    (``tools/`` has no ``__init__.py``): load ``analyze_cone_exit.py`` by
    file path and reuse its ``tick_features``/``in_cone``/``CONE_DEG``
    directly rather than re-deriving the geometry reconstruction here."""
    module_path = Path(__file__).resolve().parent / "analyze_cone_exit.py"
    spec = importlib.util.spec_from_file_location("analyze_cone_exit", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ace = _load_analyze_cone_exit()

TICK_HZ = 60.0
CONE_DEG = ace.CONE_DEG
DEFAULT_WINDOW_S = 1.0
DEFAULT_MAX_EXITS = 12
OVERVIEW_PRE_S = 0.5  # fixed window for the az-el overlay overview, independent of --window-s

# "tick" is the 0-based row index into the round CSV (same as exits.csv);
# "csv_tick" is that row's own CSV "tick" column value (row index + 1).
_INDEX_FIELDS = ["filename", "run", "cell", "round", "tick", "csv_tick", "primary", "killed_round", "crossed"]


# ---------------------------------------------------------------------------
# per-run/round data loading (cached)
# ---------------------------------------------------------------------------


def _round_csv_path(row: Dict[str, str]) -> Path:
    return Path(row["run"], "candidate", row["cell"], row["round"] + ".csv")


def _get_round_rows(row: Dict[str, str], cache: Dict[Tuple[str, str, str], List[dict]]) -> List[dict]:
    key = (row["run"], row["cell"], row["round"])
    if key not in cache:
        with open(_round_csv_path(row), newline="") as fh:
            cache[key] = list(csv.DictReader(fh))
    return cache[key]


def _load_candidate_spec(run: str) -> str:
    summary_json = Path(run) / "summary.json"
    if summary_json.exists():
        meta = json.loads(summary_json.read_text(encoding="utf-8"))
        return meta["meta"]["candidate_spec"]
    summary_txt = Path(run) / "summary.txt"
    text = summary_txt.read_text(encoding="utf-8")
    m = re.search(r"candidate='([^']*)'", text)
    if not m:
        raise ValueError(f"cannot find candidate spec in {summary_txt} (no summary.json either)")
    return m.group(1)


def _get_cfg(run: str, cache: Dict[str, Any]) -> Any:
    if run not in cache:
        spec_str = _load_candidate_spec(run)
        agent = build_light_agent(spec_str)
        cache[run] = agent._core.cfg
    return cache[run]


# ---------------------------------------------------------------------------
# deterministic stratified sampling (no randomness)
# ---------------------------------------------------------------------------


def _sort_key(row: Dict[str, str]) -> Tuple[str, str, str, int]:
    return (row["run"], row["cell"], row["round"], int(row["tick"]))


def _stratified_alloc(category_counts: Dict[str, int], total: int) -> Dict[str, int]:
    """>=1 per category (if ``total`` allows), remainder apportioned by
    largest-remainder method on each category's own count, capped at that
    category's size. Deterministic: category order and every tie-break is
    alphabetical on the category name, never insertion order or random."""
    cats = sorted(category_counts)
    counts = {c: category_counts[c] for c in cats}
    grand_total = sum(counts.values())
    if total <= 0 or grand_total == 0:
        return {c: 0 for c in cats}
    if total >= grand_total:
        return dict(counts)
    n_cats = len(cats)
    if total <= n_cats:
        order = sorted(cats, key=lambda c: (-counts[c], c))
        return {c: (1 if c in set(order[:total]) else 0) for c in cats}

    alloc = {c: 1 for c in cats}
    remaining = total - n_cats
    shares = {c: (remaining * counts[c], grand_total) for c in cats}  # exact fraction num/den
    floor_extra = {c: shares[c][0] // shares[c][1] for c in cats}
    extra = {c: min(floor_extra[c], counts[c] - 1) for c in cats}
    leftover = remaining - sum(extra.values())
    # largest fractional remainder first, ties broken alphabetically
    remainder_order = sorted(
        cats, key=lambda c: (-(shares[c][0] - floor_extra[c] * shares[c][1]) / shares[c][1], c)
    )
    # Sweep remainder_order repeatedly, handing out one slot per category per
    # pass (skipping categories already at their count cap), until leftover
    # is exhausted. Bounded by leftover + n_cats passes -- each pass places
    # at least 1 as long as any category still has headroom, and total
    # headroom (grand_total - n_cats) always covers `remaining` here (the
    # total >= grand_total case is handled by the early return above), so
    # this always terminates well inside that bound.
    for _ in range(leftover + n_cats):
        if leftover <= 0:
            break
        for c in remainder_order:
            if leftover <= 0:
                break
            if alloc[c] + extra[c] < counts[c]:
                extra[c] += 1
                leftover -= 1
    for c in cats:
        alloc[c] += extra[c]
    return alloc


def _equidistant_indices(n: int, k: int) -> List[int]:
    """``k`` indices into ``range(n)``, evenly spaced, fixed (no randomness).
    Endpoints included when ``k>1``; ``k==1`` picks the middle element."""
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n // 2]
    idxs: List[int] = []
    seen = set()
    for i in range(k):
        idx = round(i * (n - 1) / (k - 1))
        if idx in seen:
            for delta in range(1, n):
                found = None
                for cand in (idx + delta, idx - delta):
                    if 0 <= cand < n and cand not in seen:
                        found = cand
                        break
                if found is not None:
                    idx = found
                    break
        seen.add(idx)
        idxs.append(idx)
    return sorted(idxs)


def select_default(non_kill_rows: List[Dict[str, str]], max_total: int) -> List[Dict[str, str]]:
    by_cat: Dict[str, List[Dict[str, str]]] = {}
    for r in non_kill_rows:
        by_cat.setdefault(r["primary"], []).append(r)
    for cat in by_cat:
        by_cat[cat].sort(key=_sort_key)
    counts = {cat: len(rows) for cat, rows in by_cat.items()}
    alloc = _stratified_alloc(counts, max_total)
    selected: List[Dict[str, str]] = []
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        for idx in _equidistant_indices(len(rows), alloc.get(cat, 0)):
            selected.append(rows[idx])
    selected.sort(key=_sort_key)
    return selected


# ---------------------------------------------------------------------------
# per-tick feature window (shared by single-exit plots and the overviews)
# ---------------------------------------------------------------------------


def compute_window(rows: List[dict], cfg: Any, i: int, pre_ticks: int, post_ticks: int) -> Dict[str, Any]:
    n = len(rows)
    lo = max(0, i - pre_ticks)
    hi = min(n - 1, i + post_ticks)
    idxs = list(range(lo, hi + 1))
    m = len(idxs)
    t = np.array([(j - i) / TICK_HZ for j in idxs])
    az = np.empty(m); el = np.empty(m)
    ta_ref = np.empty(m); nz = np.empty(m); tgt_g = np.empty(m)
    ail = np.empty(m); pull = np.empty(m)
    q_dps = np.empty(m); p_dps = np.empty(m); roll_deg = np.empty(m)
    b_nz = np.empty(m)
    in_cone = np.empty(m, dtype=bool)
    for k, j in enumerate(idxs):
        row = rows[j]
        f = ace.tick_features(row, cfg)
        az[k] = f["az"]; el[k] = f["el"]
        ta_ref[k] = f["ta_ref"]
        nz[k] = f["nz"]; tgt_g[k] = f["tgt_g"]
        ail[k] = f["ail"]; pull[k] = -f["elev"]  # pull_cmd = elevator * ELEVATOR_PULL_SIGN(-1)
        q_dps[k] = math.degrees(float(row["a_own_q_radps"]))
        p_dps[k] = math.degrees(float(row["a_own_p_radps"]))
        roll_deg[k] = float(row["a_own_roll_deg"])
        b_nz[k] = float(row["b_own_g_acc"])
        in_cone[k] = ace.in_cone(row)
    return {
        "t": t, "az": az, "el": el, "ta_ref": ta_ref, "nz": nz, "tgt_g": tgt_g,
        "ail": ail, "pull": pull, "q_dps": q_dps, "p_dps": p_dps, "roll_deg": roll_deg,
        "b_nz": b_nz, "in_cone": in_cone, "exit_local_idx": i - lo,
    }


def _shade_in_cone(ax, t: np.ndarray, in_cone: np.ndarray) -> None:
    n = len(in_cone)
    k = 0
    while k < n:
        if in_cone[k]:
            k0 = k
            while k < n and in_cone[k]:
                k += 1
            ax.axvspan(t[k0], t[k - 1], color="tab:blue", alpha=0.12, lw=0)
        else:
            k += 1


# ---------------------------------------------------------------------------
# filenames
# ---------------------------------------------------------------------------


def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _out_filename(row: Dict[str, str]) -> str:
    run_slug = _sanitize(Path(row["run"]).name)
    return (
        f"{run_slug}__{_sanitize(row['cell'])}__{_sanitize(row['round'])}"
        f"__t{_sanitize(row['tick'])}__{_sanitize(row['primary'])}.png"
    )


# ---------------------------------------------------------------------------
# single-exit plot
# ---------------------------------------------------------------------------


def plot_single_exit(row: Dict[str, str], rows: List[dict], cfg: Any, window_ticks: int, out_path: Path) -> None:
    i = int(row["tick"])
    w = compute_window(rows, cfg, i, window_ticks, window_ticks)
    ek = w["exit_local_idx"]

    fig, ((ax_geo, ax_ta), (ax_rates, ax_cmd)) = plt.subplots(2, 2, figsize=(13, 10))

    # (a) az-el trajectory, colored by time
    ax_geo.plot(w["az"], w["el"], color="0.6", lw=1.0, alpha=0.6, zorder=2)
    sc = ax_geo.scatter(w["az"], w["el"], c=w["t"], cmap="viridis", s=20, zorder=3)
    cbar = fig.colorbar(sc, ax=ax_geo)
    cbar.set_label("t (s)")
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    ax_geo.plot(
        CONE_DEG * np.cos(theta), CONE_DEG * np.sin(theta),
        "k--", lw=1.2, label=f"{CONE_DEG:g} deg cone", zorder=1,
    )
    ax_geo.scatter([w["az"][0]], [w["el"][0]], marker="s", s=80, color="tab:green",
                   edgecolor="black", zorder=4, label="start")
    ax_geo.scatter([w["az"][ek]], [w["el"][ek]], marker="X", s=140, color="tab:red",
                   edgecolor="black", zorder=5, label="exit (t=0)")
    ax_geo.scatter([w["az"][-1]], [w["el"][-1]], marker="D", s=80, color="tab:purple",
                   edgecolor="black", zorder=4, label="end")
    pts_abs_max = float(np.max(np.abs(np.concatenate([w["az"], w["el"]])))) if len(w["az"]) else 0.0
    lim = max(3.0, 1.1 * pts_abs_max)
    ax_geo.set_xlim(-lim, lim)
    ax_geo.set_ylim(-lim, lim)
    ax_geo.set_aspect("equal", adjustable="box")
    ax_geo.axhline(0.0, color="0.85", lw=0.6, zorder=0)
    ax_geo.axvline(0.0, color="0.85", lw=0.6, zorder=0)
    ax_geo.set_xlabel("az (deg, + = right of nose)")
    ax_geo.set_ylabel("el (deg, + = above nose)")
    ax_geo.set_title("target az-el, body frame (reconstructed from obs)")
    ax_geo.legend(loc="upper right", fontsize=8)

    # (b) referee TA vs time, cone-in shaded
    ax_ta.plot(w["t"], w["ta_ref"], color="tab:blue", lw=1.5, label="TA (referee, ta_a_deg)")
    ax_ta.axhline(CONE_DEG, color="k", ls="--", lw=1, label=f"{CONE_DEG:g} deg ref")
    ax_ta.axvline(0.0, color="tab:red", lw=1, ls=":")
    _shade_in_cone(ax_ta, w["t"], w["in_cone"])
    ax_ta.set_xlabel("t (s)")
    ax_ta.set_ylabel("TA (deg)")
    ax_ta.set_title("track angle (shaded = in cone)")
    ax_ta.legend(loc="upper right", fontsize=8)

    # (c) q, p, roll
    ax_rates.plot(w["t"], w["q_dps"], color="tab:orange", label="q (deg/s)")
    ax_rates.plot(w["t"], w["p_dps"], color="tab:green", label="p (deg/s)")
    ax_rates.axhline(0.0, color="0.85", lw=0.6)
    ax_rates.axvline(0.0, color="tab:red", lw=1, ls=":")
    ax_rates.set_xlabel("t (s)")
    ax_rates.set_ylabel("rate (deg/s)")
    ax_roll = ax_rates.twinx()
    ax_roll.plot(w["t"], w["roll_deg"], color="tab:purple", alpha=0.8, label="roll (deg)")
    ax_roll.set_ylabel("roll (deg)")
    lines1, labels1 = ax_rates.get_legend_handles_labels()
    lines2, labels2 = ax_roll.get_legend_handles_labels()
    ax_rates.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    ax_rates.set_title("body rates q/p and roll angle")

    # (d) commands and g
    ax_cmd.plot(w["t"], w["pull"], color="tab:red", label="pull_cmd = -elevator (+ = pull)")
    ax_cmd.plot(w["t"], w["ail"], color="tab:blue", label="aileron")
    ax_cmd.plot(w["t"], w["nz"], color="tab:green", label="own nz (g)")
    ax_cmd.plot(w["t"], w["tgt_g"], color="tab:green", ls="--", label="target g")
    ax_cmd.plot(w["t"], w["b_nz"], color="0.4", label="enemy nz (g)")
    ax_cmd.axhline(0.0, color="0.85", lw=0.6)
    ax_cmd.axvline(0.0, color="tab:red", lw=1, ls=":")
    ax_cmd.set_xlabel("t (s)")
    ax_cmd.set_ylabel("command / g")
    ax_cmd.set_title("elevator/aileron commands and g")
    ax_cmd.legend(loc="upper right", fontsize=7)

    mode_at_exit = rows[i]["mode_a"]
    fig.suptitle(
        f"run={row['run']}  cell={row['cell']}  round={row['round']}  tick={i}\n"
        f"primary={row['primary']}  killed_round={row['killed_round']}  mode_a(exit)={mode_at_exit}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# overview plots
# ---------------------------------------------------------------------------


def _non_kill_crossed(all_rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [r for r in all_rows if r["killed_round"] == "False" and r["crossed"] == "True"]


def plot_overview_az_el(
    all_rows: List[Dict[str, str]],
    rows_cache: Dict[Tuple[str, str, str], List[dict]],
    cfg_cache: Dict[str, Any],
    out_path: Path,
) -> int:
    subset = _non_kill_crossed(all_rows)
    pre_ticks = round(OVERVIEW_PRE_S * TICK_HZ)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    max_abs = CONE_DEG
    n_plotted = 0
    for row in subset:
        rows = _get_round_rows(row, rows_cache)
        cfg = _get_cfg(row["run"], cfg_cache)
        i = int(row["tick"])
        w = compute_window(rows, cfg, i, pre_ticks, 0)
        if len(w["az"]) == 0:
            continue
        ax.plot(w["az"], w["el"], color="tab:blue", alpha=0.15, lw=1.0)
        ax.plot(w["az"][-1], w["el"][-1], "rx", ms=4, alpha=0.5, zorder=4)
        max_abs = max(max_abs, float(np.max(np.abs(np.concatenate([w["az"], w["el"]])))))
        n_plotted += 1
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    ax.plot(
        CONE_DEG * np.cos(theta), CONE_DEG * np.sin(theta),
        "k--", lw=1.5, label=f"{CONE_DEG:g} deg cone", zorder=5,
    )
    lim = max(3.0, 1.1 * max_abs)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0.0, color="0.85", lw=0.6)
    ax.axvline(0.0, color="0.85", lw=0.6)
    ax.set_xlabel("az (deg, + = right of nose)")
    ax.set_ylabel("el (deg, + = above nose)")
    ax.set_title(
        f"pre-exit az-el trajectories, t in [-{OVERVIEW_PRE_S:g}s, 0], n={n_plotted}\n"
        f"non-kill rounds, crossed==True; red x = exit (t=0)"
    )
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return n_plotted


def plot_overview_rates(
    all_rows: List[Dict[str, str]],
    rows_cache: Dict[Tuple[str, str, str], List[dict]],
    cfg_cache: Dict[str, Any],
    window_ticks: int,
    out_path: Path,
) -> int:
    subset = _non_kill_crossed(all_rows)
    offsets = list(range(-window_ticks, window_ticks + 1))
    q_by_offset: Dict[int, List[float]] = {o: [] for o in offsets}
    pull_by_offset: Dict[int, List[float]] = {o: [] for o in offsets}
    for row in subset:
        rows = _get_round_rows(row, rows_cache)
        cfg = _get_cfg(row["run"], cfg_cache)
        i = int(row["tick"])
        n = len(rows)
        for o in offsets:
            j = i + o
            if 0 <= j < n:
                f = ace.tick_features(rows[j], cfg)
                q_by_offset[o].append(math.degrees(float(rows[j]["a_own_q_radps"])))
                pull_by_offset[o].append(-f["elev"])

    t = np.array([o / TICK_HZ for o in offsets])

    def _stats(d: Dict[int, List[float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        med = np.array([np.median(d[o]) if d[o] else np.nan for o in offsets])
        p25 = np.array([np.percentile(d[o], 25) if d[o] else np.nan for o in offsets])
        p75 = np.array([np.percentile(d[o], 75) if d[o] else np.nan for o in offsets])
        return med, p25, p75

    q_med, q_p25, q_p75 = _stats(q_by_offset)
    pull_med, pull_p25, pull_p75 = _stats(pull_by_offset)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8.5), sharex=True)
    ax1.plot(t, q_med, color="tab:orange", label="median q (deg/s)")
    ax1.fill_between(t, q_p25, q_p75, color="tab:orange", alpha=0.25, label="25-75 pct")
    ax1.axvline(0.0, color="tab:red", lw=1, ls=":")
    ax1.axhline(0.0, color="0.85", lw=0.6)
    ax1.set_ylabel("q (deg/s)")
    ax1.set_title(f"q around exit (t=0), n={len(subset)} non-kill crossed exits")
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(t, pull_med, color="tab:red", label="median pull_cmd (+ = pull)")
    ax2.fill_between(t, pull_p25, pull_p75, color="tab:red", alpha=0.25, label="25-75 pct")
    ax2.axvline(0.0, color="tab:red", lw=1, ls=":")
    ax2.axhline(0.0, color="0.85", lw=0.6)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("pull_cmd")
    ax2.set_title("pull_cmd around exit (t=0)")
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return len(subset)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exits", required=True, help="exits.csv produced by tools/analyze_cone_exit.py")
    ap.add_argument("--out", required=True, help="output directory for PNGs + index.csv")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="plot every exit in --exits, no sampling")
    group.add_argument(
        "--max", type=int, default=DEFAULT_MAX_EXITS,
        help=f"max exits to sample (default {DEFAULT_MAX_EXITS}), stratified by primary class",
    )
    ap.add_argument(
        "--window-s", type=float, default=DEFAULT_WINDOW_S,
        help=f"single-exit plot window, +/- seconds around the exit tick (default {DEFAULT_WINDOW_S:g})",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    with open(args.exits, newline="") as fh:
        all_rows = list(csv.DictReader(fh))
    if not all_rows:
        raise SystemExit(f"no exits found in {args.exits}")

    if args.all:
        selected = sorted(all_rows, key=_sort_key)
    else:
        non_kill = [r for r in all_rows if r["killed_round"] == "False"]
        selected = select_default(non_kill, args.max)

    window_ticks = max(1, round(args.window_s * TICK_HZ))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows_cache: Dict[Tuple[str, str, str], List[dict]] = {}
    cfg_cache: Dict[str, Any] = {}

    index_rows = []
    for row in selected:
        rows = _get_round_rows(row, rows_cache)
        cfg = _get_cfg(row["run"], cfg_cache)
        fname = _out_filename(row)
        plot_single_exit(row, rows, cfg, window_ticks, out / fname)
        index_row = {k: row[k] for k in _INDEX_FIELDS if k not in ("filename", "csv_tick")}
        index_row["filename"] = fname
        index_row["csv_tick"] = rows[int(row["tick"])]["tick"]
        index_rows.append(index_row)

    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_INDEX_FIELDS)
        w.writeheader()
        for r in index_rows:
            w.writerow({k: r[k] for k in _INDEX_FIELDS})

    n_az_el = plot_overview_az_el(all_rows, rows_cache, cfg_cache, out / "overview_az_el.png")
    n_rates = plot_overview_rates(all_rows, rows_cache, cfg_cache, window_ticks, out / "overview_rates.png")

    print(
        f"wrote {len(selected)} single-exit plots + index.csv to {out}\n"
        f"overview_az_el.png: n={n_az_el} non-kill crossed exits\n"
        f"overview_rates.png: n={n_rates} non-kill crossed exits\n"
        f"NOTE: az/el are reconstructed from logged obs, not the referee's own TA; "
        f"docs/cone-exit-analysis.md reports a median ~0.07 deg mismatch vs. ta_a_deg."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
