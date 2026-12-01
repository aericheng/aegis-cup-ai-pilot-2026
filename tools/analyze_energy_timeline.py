"""tools/analyze_energy_timeline.py -- energy (speed) depletion timeline
around first_merge, for examiner-style sustained-turn targets.

Motivation (docs/turn-and-peer-diagnosis-2026-10-04.md Q1): against a
constant-G, hold-altitude turning target (e.g. turn_r4g), win/loss alone
doesn't say *when* our own speed collapses -- right at the first merge, or
gradually during a prolonged tail chase. This is pure measurement: it never
runs a match and never contains any opponent/own control law, only reads
already-written round CSVs (arena/logging.py's CsvWriter output).

Reuses the exact same "first merge" operational definition as
tools/kill_funnel.py / tools/event_slicer.py's ``first_merge`` predicate
(``find_first_merge_idx``: smoothed-distance zigzag trough with >=1000 m
prominence) so all three tools agree on t_merge for a given round. Falls
back to the round's global distance minimum (flagged in the output) for the
rare round where no qualifying merge is found.

Usage::

    .venv/Scripts/python.exe tools/analyze_energy_timeline.py \\
        --group V1_BASE_0929b runs/mx-0929b-turn_r4g-s0-2026-10-04/candidate \\
        --group bfm_v0 runs/mx-0929b-turn_r4g-s0-2026-10-04/baseline \\
        --speed-threshold-mps 160 --bin-s 20 \\
        --out <out-dir>

Writes, per invocation: ``<out>/timeline.csv`` (one row per round x bin),
``<out>/threshold.csv`` (one row per round: first vt_a<threshold crossing),
and ``<out>/summary.md`` (aggregated tables, one per group).

Units: CSV speeds are in ft/s (FPS2MPS = 0.3048 per arena/geometry.py
FT2M); this tool converts to m/s for all reported speeds. Altitude/G/TA/
mode columns are read as-is from the CSV (referee-computed, see
docs/event-slicer.md).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

FPS2MPS = 0.3048  # arena/geometry.py FT2M; vt/vc columns are ft/s, not m/s.

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_KILL_FUNNEL = None


def _kill_funnel():
    """Lazy-load tools/kill_funnel.py as a module (same pattern as
    tools/event_slicer.py's ``_kill_funnel()``), purely to reuse
    ``find_first_merge_idx`` without re-implementing the zigzag/prominence
    logic a second time."""
    global _KILL_FUNNEL
    if _KILL_FUNNEL is None:
        spec = importlib.util.spec_from_file_location("_kill_funnel", Path(__file__).with_name("kill_funnel.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kill_funnel"] = mod
        spec.loader.exec_module(mod)
        _KILL_FUNNEL = mod
    return _KILL_FUNNEL


REQUIRED_COLS = [
    "tick", "t", "distance_m",
    "a_own_vt_fps", "b_own_vt_fps", "a_throttle", "a_own_g_acc",
    "ta_a_deg", "mode_a",
]


def pct(xs: List[float], q: float) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    if not xs:
        return float("nan")
    return float(np.percentile(np.asarray(xs, dtype=float), q * 100.0))


def med(xs: List[float]) -> float:
    return pct(xs, 0.5)


def find_round_files(run_dir: Path):
    for csv_path in sorted(run_dir.rglob("round_*.csv")):
        yield csv_path


def process_round(csv_path: Path, group: str, run_dir_label: str, bin_s: float, speed_threshold_mps: float,
                   timeline_rows: list, threshold_rows: list) -> None:
    opponent = csv_path.parent.name
    round_num = int("".join(ch for ch in csv_path.stem.split("_")[-1] if ch.isdigit()) or -1)

    df = pd.read_csv(csv_path, usecols=REQUIRED_COLS, low_memory=False)
    df["mode_a"] = df["mode_a"].fillna("")
    t = df["t"].to_numpy(dtype=float)
    distance_m = df["distance_m"].to_numpy(dtype=float)
    vt_a_mps = df["a_own_vt_fps"].to_numpy(dtype=float) * FPS2MPS
    vt_b_mps = df["b_own_vt_fps"].to_numpy(dtype=float) * FPS2MPS
    throttle_a = df["a_throttle"].to_numpy(dtype=float)
    nz_abs_a = np.abs(df["a_own_g_acc"].to_numpy(dtype=float))
    speed_floor = df["mode_a"].str.contains("speed_floor", regex=False).to_numpy()

    merge_idx = _kill_funnel().find_first_merge_idx(distance_m)
    fallback = merge_idx is None
    if fallback:
        merge_idx = int(np.argmin(distance_m))
    t_merge = float(t[merge_idx])
    t_end = float(t[-1])

    def bin_stats(mask: np.ndarray, label: str, bin_start_s: Optional[float], bin_end_s: Optional[float]) -> dict:
        n = int(mask.sum())
        row = dict(
            run=str(run_dir_label), group=group, opponent=opponent, round=round_num,
            bin=label, bin_start_rel_s=bin_start_s, bin_end_rel_s=bin_end_s,
            n_ticks=n, fallback_merge=fallback,
            vt_a_mps_median=med(vt_a_mps[mask].tolist()) if n else float("nan"),
            vt_b_mps_median=med(vt_b_mps[mask].tolist()) if n else float("nan"),
            throttle_a_median=med(throttle_a[mask].tolist()) if n else float("nan"),
            nz_abs_a_median=med(nz_abs_a[mask].tolist()) if n else float("nan"),
            distance_m_median=med(distance_m[mask].tolist()) if n else float("nan"),
            speed_floor_frac=float(speed_floor[mask].mean()) if n else float("nan"),
        )
        return row

    pre_mask = t < t_merge
    timeline_rows.append(bin_stats(pre_mask, "pre_merge", None, 0.0))

    k = 0
    while True:
        bin_lo = t_merge + k * bin_s
        bin_hi = t_merge + (k + 1) * bin_s
        if bin_lo > t_end + 1e-9:
            break
        mask = (t >= bin_lo) & (t < bin_hi)
        timeline_rows.append(bin_stats(mask, f"post_merge_bin{k}", k * bin_s, (k + 1) * bin_s))
        k += 1

    below = np.flatnonzero(vt_a_mps < speed_threshold_mps)
    if below.size:
        idx = int(below[0])
        threshold_rows.append(dict(
            run=str(run_dir_label), group=group, opponent=opponent, round=round_num,
            crossed=True, fallback_merge=fallback,
            cross_t_s=float(t[idx]), t_merge_s=t_merge,
            cross_rel_to_merge_s=float(t[idx]) - t_merge,
            distance_m_at_cross=float(distance_m[idx]),
            ta_a_deg_at_cross=float(df["ta_a_deg"].to_numpy(dtype=float)[idx]),
            vt_a_mps_at_cross=float(vt_a_mps[idx]),
            mode_a_at_cross=str(df["mode_a"].to_numpy()[idx]),
        ))
    else:
        threshold_rows.append(dict(
            run=str(run_dir_label), group=group, opponent=opponent, round=round_num,
            crossed=False, fallback_merge=fallback,
            cross_t_s=float("nan"), t_merge_s=t_merge, cross_rel_to_merge_s=float("nan"),
            distance_m_at_cross=float("nan"), ta_a_deg_at_cross=float("nan"),
            vt_a_mps_at_cross=float("nan"), mode_a_at_cross="",
        ))


def write_summary(timeline_df: pd.DataFrame, threshold_df: pd.DataFrame, out_dir: Path) -> None:
    lines = ["# analyze_energy_timeline.py summary\n"]
    for group in sorted(timeline_df["group"].unique()):
        g = timeline_df[timeline_df.group == group]
        n_rounds = g.groupby(["run", "opponent", "round"]).ngroups
        lines.append(f"\n## group={group}  (n_rounds={n_rounds})\n")
        lines.append("| bin | n_rounds_with_data | vt_a median(m/s) | vt_a p25 | vt_a p75 | "
                      "vt_b median(m/s) | throttle_a median | \\|nz_a\\| median | distance_m median | "
                      "speed_floor_frac median |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        bin_order = ["pre_merge"] + [f"post_merge_bin{k}" for k in range(0, 20)]
        for b in bin_order:
            gb = g[g.bin == b]
            if gb.empty:
                continue
            vt_a_vals = gb["vt_a_mps_median"].dropna().tolist()
            if not vt_a_vals:
                continue
            lines.append(
                f"| {b} | {len(vt_a_vals)} | {med(vt_a_vals):.1f} | {pct(vt_a_vals,0.25):.1f} | {pct(vt_a_vals,0.75):.1f} | "
                f"{med(gb['vt_b_mps_median'].dropna().tolist()):.1f} | "
                f"{med(gb['throttle_a_median'].dropna().tolist()):.3f} | "
                f"{med(gb['nz_abs_a_median'].dropna().tolist()):.3f} | "
                f"{med(gb['distance_m_median'].dropna().tolist()):.1f} | "
                f"{med(gb['speed_floor_frac'].dropna().tolist()):.3f} |"
            )
        tg = threshold_df[threshold_df.group == group]
        n_total = len(tg)
        n_crossed = int(tg["crossed"].sum())
        lines.append(f"\n`vt_a < threshold` crossing: {n_crossed}/{n_total} rounds crossed at least once.\n")
        if n_crossed:
            crossed = tg[tg.crossed]
            rel = crossed["cross_rel_to_merge_s"].tolist()
            lines.append(f"- cross time relative to first_merge (s): median={med(rel):.2f}  "
                         f"p25={pct(rel,0.25):.2f}  p75={pct(rel,0.75):.2f}")
            lines.append(f"- distance_m at cross: median={med(crossed['distance_m_at_cross'].tolist()):.1f}")
            lines.append(f"- ta_a_deg at cross: median={med(crossed['ta_a_deg_at_cross'].tolist()):.2f}")
            top_modes = crossed["mode_a_at_cross"].replace("", "(none)").value_counts().head(3)
            lines.append("- mode_a at cross (top 3): " + ", ".join(f"{m!r}={c}" for m, c in top_modes.items()))
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", action="append", required=True,
                     metavar=("LABEL", "DIR"), help="--group LABEL DIR [DIR ...] (repeatable)")
    ap.add_argument("--bin-s", type=float, default=20.0)
    ap.add_argument("--speed-threshold-mps", type=float, default=160.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    timeline_rows: list = []
    threshold_rows: list = []

    for group_spec in args.group:
        label, dirs = group_spec[0], group_spec[1:]
        if not dirs:
            raise SystemExit(f"--group {label} needs at least one directory")
        for d in dirs:
            run_dir = Path(d)
            if not run_dir.exists():
                raise SystemExit(f"directory not found: {run_dir}")
            files = list(find_round_files(run_dir))
            if not files:
                raise SystemExit(f"no round_*.csv found under {run_dir}")
            for csv_path in files:
                process_round(csv_path, label, d, args.bin_s, args.speed_threshold_mps,
                              timeline_rows, threshold_rows)

    timeline_df = pd.DataFrame(timeline_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    timeline_df.to_csv(out_dir / "timeline.csv", index=False)
    threshold_df.to_csv(out_dir / "threshold.csv", index=False)
    write_summary(timeline_df, threshold_df, out_dir)
    print(f"wrote {out_dir / 'timeline.csv'}, {out_dir / 'threshold.csv'}, {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
