"""tools/analyze_ta_band.py -- TA-binned elevator/G/mode stats while inside
the attack distance band, for examiner-style targets where our side gets
into range but can't point at the target (e.g. turn_r6g).

Motivation (docs/turn-and-peer-diagnosis-2026-10-04.md Q2): when the target
aspect (TA) stays large while we are already within the kill distance band,
is our own control law pulling to its limit (elevator near saturation / nz
near the safety G cap) and simply failing to close TA, or is it not pulling
hard at all? Pure measurement -- no opponent/own control law here, only
reads already-written round CSVs (arena/logging.py's CsvWriter output).

Definitions (all taken verbatim from arena/config.py / arena/agents/*.py,
never re-derived):
- Attack distance band: 152.4 m <= distance_m <= 914.4 m (ArenaConfig
  attack_min_range_ft/attack_max_range_ft = 500/3000 ft; angle-independent,
  same constant tools/kill_funnel.py and tools/diagnose_inrange_0929b.py
  use).
- Elevator sign convention (arena/agents/directions.py ELEVATOR_PULL_SIGN =
  -1.0): a MORE NEGATIVE a_elevator command is a harder pull (nose up, more
  G); +1 is full push, -1 is full pull. This script reports elevator as-is
  (raw signed column) -- read "p10" as "closer to full pull" and "p90" as
  "closer to full push" for this signed convention, and also reports the
  fraction of ticks with a_elevator <= -0.9 (near full pull) directly so
  sign confusion cannot hide the saturation answer.
- nz convention (a_own_g_acc, obs[14], host ICD): positive while pulling,
  ~+1 in level flight. SafetyWrapper's own G-limit rule (arena/agents/
  safety.py SafetyConfig) starts scaling elevator down once |nz| > g_soft
  (7.0) and fully chokes it by g_hard (8.5); referee's hard G-limit
  (arena/config.py ArenaConfig.g_limit) is 9.0.
- Safety rule intervention: mode_a containing the substring "g_limit" or
  "speed_floor" (arena/mode_label.py's "safety:<rule>" tag), counted as a
  plain substring match of the mode_a column, same convention as
  docs/event-slicer.md's mode_*_frac metrics.

Pooling convention: bin time-share and all percentile/median stats pool
ticks across every round in the group (not a per-round-then-averaged
statistic) -- the same convention tools/diagnose_inrange_0929b.py's "Q1: TA
bin time share (within in-band)" table uses, so numbers here are directly
comparable to that precedent and to docs/opponent-matrix-2026-10-04.md.

Usage::

    .venv/Scripts/python.exe tools/analyze_ta_band.py \\
        --group V1_BASE_0929b runs/mx-0929b-turn_r6g-s0-2026-10-04/candidate \\
        --group bfm_v0 runs/mx-0929b-turn_r6g-s0-2026-10-04/baseline \\
        --out <out-dir>

Writes ``<out>/ticks_pooled_summary.csv`` (one row per group x TA-bin) and
``<out>/summary.md`` (markdown tables + the top-line in-band time fraction
used by docs/opponent-matrix-2026-10-04.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

FPS2MPS = 0.3048  # arena/geometry.py FT2M

BAND_MIN_M_DEFAULT = 152.4
BAND_MAX_M_DEFAULT = 914.4

TA_BIN_EDGES = [0.0, 5.0, 30.0, 60.0, 90.0, 180.0]
TA_BIN_LABELS = ["<=5", "5-30", "30-60", "60-90", ">90"]

REQUIRED_COLS = [
    "t", "distance_m", "ta_a_deg", "a_elevator", "a_own_g_acc",
    "a_own_vt_fps", "a_own_roll_deg", "mode_a",
]


def pct(arr: np.ndarray, q: float) -> float:
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, q * 100.0))


def ta_bin_of(ta: np.ndarray) -> np.ndarray:
    # right-closed bins except the first (<=5 is closed on both sides by construction)
    idx = np.digitize(ta, TA_BIN_EDGES[1:-1], right=True)
    return idx  # 0..4 -> TA_BIN_LABELS


def find_round_files(run_dir: Path):
    return sorted(run_dir.rglob("round_*.csv"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", action="append", required=True,
                     metavar=("LABEL", "DIR"), help="--group LABEL DIR [DIR ...] (repeatable)")
    ap.add_argument("--band-min-m", type=float, default=BAND_MIN_M_DEFAULT)
    ap.add_argument("--band-max-m", type=float, default=BAND_MAX_M_DEFAULT)
    ap.add_argument("--sustained-inband-frac", type=float, default=0.10,
                     help="round-level in-band time fraction threshold used to split rounds into "
                          "'sustained entry' vs 'brief clip' for the round-level TA median breakdown "
                          "(default 0.10; does not affect the pooled-tick tables)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_round_rows: List[dict] = []
    pooled = {}  # (group,) -> dict of concatenated arrays
    pooled_binned = {}  # (group, bin_label) -> dict of arrays

    for group_spec in args.group:
        label, dirs = group_spec[0], group_spec[1:]
        if not dirs:
            raise SystemExit(f"--group {label} needs at least one directory")

        all_ticks = 0
        inband_ticks = 0
        all_ta_inband: List[np.ndarray] = []
        bin_arrays = {b: {"elevator": [], "nz_abs": [], "vt_mps": [], "roll_abs": [], "mode": []} for b in TA_BIN_LABELS}
        bin_counts = {b: 0 for b in TA_BIN_LABELS}
        safety_counts = {b: {"g_limit": 0, "speed_floor": 0, "any_safety": 0} for b in TA_BIN_LABELS}

        for d in dirs:
            run_dir = Path(d)
            if not run_dir.exists():
                raise SystemExit(f"directory not found: {run_dir}")
            files = find_round_files(run_dir)
            if not files:
                raise SystemExit(f"no round_*.csv found under {run_dir}")
            for csv_path in files:
                df = pd.read_csv(csv_path, usecols=REQUIRED_COLS, low_memory=False)
                df["mode_a"] = df["mode_a"].fillna("")
                distance_m = df["distance_m"].to_numpy(dtype=float)
                ta_a = df["ta_a_deg"].to_numpy(dtype=float)
                mask_band = (distance_m >= args.band_min_m) & (distance_m <= args.band_max_m)

                n = len(df)
                all_ticks += n
                inband_ticks += int(mask_band.sum())

                per_round_rows.append(dict(
                    group=label, opponent=csv_path.parent.name, round=csv_path.stem,
                    n_ticks=n, n_inband=int(mask_band.sum()),
                    inband_frac=float(mask_band.mean()),
                    ta_inband_median=float(np.median(ta_a[mask_band])) if mask_band.any() else float("nan"),
                ))

                if not mask_band.any():
                    continue
                all_ta_inband.append(ta_a[mask_band])

                elevator = df["a_elevator"].to_numpy(dtype=float)
                nz_abs = np.abs(df["a_own_g_acc"].to_numpy(dtype=float))
                vt_mps = df["a_own_vt_fps"].to_numpy(dtype=float) * FPS2MPS
                roll_abs = np.abs(df["a_own_roll_deg"].to_numpy(dtype=float))
                mode_a = df["mode_a"].to_numpy()
                is_g_limit = df["mode_a"].str.contains("g_limit", regex=False).to_numpy()
                is_speed_floor = df["mode_a"].str.contains("speed_floor", regex=False).to_numpy()
                is_any_safety = df["mode_a"].str.startswith("safety:").to_numpy()

                bins_idx = ta_bin_of(ta_a)
                for bi, label_b in enumerate(TA_BIN_LABELS):
                    m = mask_band & (bins_idx == bi)
                    cnt = int(m.sum())
                    if cnt == 0:
                        continue
                    bin_counts[label_b] += cnt
                    bin_arrays[label_b]["elevator"].append(elevator[m])
                    bin_arrays[label_b]["nz_abs"].append(nz_abs[m])
                    bin_arrays[label_b]["vt_mps"].append(vt_mps[m])
                    bin_arrays[label_b]["roll_abs"].append(roll_abs[m])
                    bin_arrays[label_b]["mode"].append(mode_a[m])
                    safety_counts[label_b]["g_limit"] += int(is_g_limit[m].sum())
                    safety_counts[label_b]["speed_floor"] += int(is_speed_floor[m].sum())
                    safety_counts[label_b]["any_safety"] += int(is_any_safety[m].sum())

        pooled[label] = dict(all_ticks=all_ticks, inband_ticks=inband_ticks,
                              ta_inband=np.concatenate(all_ta_inband) if all_ta_inband else np.array([]))
        for b in TA_BIN_LABELS:
            pooled_binned[(label, b)] = dict(
                n=bin_counts[b],
                elevator=np.concatenate(bin_arrays[b]["elevator"]) if bin_arrays[b]["elevator"] else np.array([]),
                nz_abs=np.concatenate(bin_arrays[b]["nz_abs"]) if bin_arrays[b]["nz_abs"] else np.array([]),
                vt_mps=np.concatenate(bin_arrays[b]["vt_mps"]) if bin_arrays[b]["vt_mps"] else np.array([]),
                roll_abs=np.concatenate(bin_arrays[b]["roll_abs"]) if bin_arrays[b]["roll_abs"] else np.array([]),
                mode=np.concatenate(bin_arrays[b]["mode"]) if bin_arrays[b]["mode"] else np.array([]),
                safety=safety_counts[b],
            )

    per_round_df = pd.DataFrame(per_round_rows)
    per_round_df.to_csv(out_dir / "per_round.csv", index=False)

    # Round-level TA aggregation (median of each round's own in-band TA
    # median, then median across rounds) -- the convention
    # docs/opponent-matrix-2026-10-04.md's "帶內 TA 中位數" column uses,
    # which differs from (and can differ a lot from) the pooled-tick
    # convention below whenever rounds split into two very different
    # populations (e.g. most rounds barely clip the band at bad TA while a
    # minority get a long, well-aimed entry) -- see summary.md for both,
    # labelled, so neither reader is left guessing which was used.
    round_level = {}
    for label in pooled:
        sub = per_round_df[(per_round_df.group == label) & per_round_df.ta_inband_median.notna()]
        round_level[label] = dict(
            n_rounds_with_inband=len(sub),
            ta_median_of_round_medians=float(sub["ta_inband_median"].median()) if len(sub) else float("nan"),
        )
        sustained = sub[sub.inband_frac >= args.sustained_inband_frac]
        brief = sub[sub.inband_frac < args.sustained_inband_frac]
        round_level[label]["sustained"] = dict(
            n=len(sustained),
            ta_median=float(sustained["ta_inband_median"].median()) if len(sustained) else float("nan"),
            inband_frac_median=float(sustained["inband_frac"].median()) if len(sustained) else float("nan"),
        )
        round_level[label]["brief"] = dict(
            n=len(brief),
            ta_median=float(brief["ta_inband_median"].median()) if len(brief) else float("nan"),
            inband_frac_median=float(brief["inband_frac"].median()) if len(brief) else float("nan"),
        )

    # pooled bin summary csv
    rows = []
    for label in pooled:
        for b in TA_BIN_LABELS:
            d = pooled_binned[(label, b)]
            n = d["n"]
            rows.append(dict(
                group=label, ta_bin=b, n_ticks=n,
                pct_of_inband_time=100.0 * n / pooled[label]["inband_ticks"] if pooled[label]["inband_ticks"] else float("nan"),
                elevator_median=float(np.median(d["elevator"])) if n else float("nan"),
                elevator_p10=pct(d["elevator"], 0.10) if n else float("nan"),
                elevator_p90=pct(d["elevator"], 0.90) if n else float("nan"),
                frac_elevator_le_m0p9=float((d["elevator"] <= -0.9).mean()) if n else float("nan"),
                nz_abs_median=float(np.median(d["nz_abs"])) if n else float("nan"),
                nz_abs_p90=pct(d["nz_abs"], 0.90) if n else float("nan"),
                vt_mps_median=float(np.median(d["vt_mps"])) if n else float("nan"),
                roll_abs_median=float(np.median(d["roll_abs"])) if n else float("nan"),
                g_limit_frac=d["safety"]["g_limit"] / n if n else float("nan"),
                speed_floor_frac=d["safety"]["speed_floor"] / n if n else float("nan"),
                any_safety_frac=d["safety"]["any_safety"] / n if n else float("nan"),
            ))
    bin_df = pd.DataFrame(rows)
    bin_df.to_csv(out_dir / "ticks_pooled_summary.csv", index=False)

    # markdown
    lines = ["# analyze_ta_band.py summary\n"]
    lines.append(f"Band = distance_m in [{args.band_min_m}, {args.band_max_m}].\n")
    for label in pooled:
        all_ticks = pooled[label]["all_ticks"]
        inband_ticks = pooled[label]["inband_ticks"]
        overall_inband_frac = 100.0 * inband_ticks / all_ticks if all_ticks else float("nan")
        ta_inband = pooled[label]["ta_inband"]
        ta_median = float(np.median(ta_inband)) if ta_inband.size else float("nan")
        lines.append(f"\n## group={label}\n")
        lines.append(f"- overall in-band time (of ALL ticks, all rounds pooled): {overall_inband_frac:.1f}%  "
                     f"(n_inband={inband_ticks}, n_all={all_ticks})")
        lines.append(f"- TA within band, POOLED-TICK median (every in-band tick weighted equally): {ta_median:.1f} deg")
        rl = round_level[label]
        lines.append(f"- TA within band, ROUND-LEVEL median (median of each round's own in-band-TA median, "
                     f"every round weighted equally -- matches docs/opponent-matrix-2026-10-04.md's convention): "
                     f"{rl['ta_median_of_round_medians']:.1f} deg (n_rounds_with_inband={rl['n_rounds_with_inband']})")
        lines.append(f"  - sustained entry (round in-band time fraction >= {args.sustained_inband_frac:.2f}): "
                     f"n={rl['sustained']['n']}, TA median={rl['sustained']['ta_median']:.1f} deg, "
                     f"in-band frac median={rl['sustained']['inband_frac_median']:.3f}")
        lines.append(f"  - brief clip (round in-band time fraction < {args.sustained_inband_frac:.2f}): "
                     f"n={rl['brief']['n']}, TA median={rl['brief']['ta_median']:.1f} deg, "
                     f"in-band frac median={rl['brief']['inband_frac_median']:.3f}\n")
        lines.append("| TA bin | % of in-band time | n ticks | elevator median | elevator p10 | elevator p90 | "
                     "frac elev<=-0.9 | \\|nz\\| median | \\|nz\\| p90 | vt median(m/s) | \\|roll\\| median | "
                     "g_limit frac | speed_floor frac | any safety frac | top-3 mode_a |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for b in TA_BIN_LABELS:
            d = pooled_binned[(label, b)]
            n = d["n"]
            if n == 0:
                lines.append(f"| {b} | 0.0% | 0 | - | - | - | - | - | - | - | - | - | - | - | - |")
                continue
            modes = pd.Series(d["mode"]).replace("", "(none)").value_counts().head(3)
            mode_str = "; ".join(f"{m}={c}" for m, c in modes.items())
            row = bin_df[(bin_df.group == label) & (bin_df.ta_bin == b)].iloc[0]
            lines.append(
                f"| {b} | {row.pct_of_inband_time:.1f}% | {n} | {row.elevator_median:.3f} | {row.elevator_p10:.3f} | "
                f"{row.elevator_p90:.3f} | {row.frac_elevator_le_m0p9:.3f} | {row.nz_abs_median:.3f} | "
                f"{row.nz_abs_p90:.3f} | {row.vt_mps_median:.1f} | {row.roll_abs_median:.1f} | "
                f"{row.g_limit_frac:.3f} | {row.speed_floor_frac:.3f} | {row.any_safety_frac:.3f} | {mode_str} |"
            )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir / 'per_round.csv'}, {out_dir / 'ticks_pooled_summary.csv'}, {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
