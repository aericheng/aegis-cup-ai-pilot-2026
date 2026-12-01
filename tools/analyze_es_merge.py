"""tools/analyze_es_merge.py -- specific-energy (Es) timeline around first_merge.

Pure measurement (never runs a match, contains no control law). Answers:
before the first merge, is the speed our side loses traded into altitude
(Es roughly conserved) or actually lost (Es drops)?

    Es [m] = h + v^2 / (2 g)    h = own altitude, v = own true airspeed (vt)

Same first-merge definition as tools/kill_funnel.py / analyze_energy_timeline.py
(``find_first_merge_idx``). Rounds with no qualifying merge are skipped and
counted. Side ``a`` is read (the agent under test in an eval_gate
candidate/ or baseline/ directory).

Usage::

    .venv/Scripts/python.exe tools/analyze_es_merge.py \\
        --group V1_BASE_0929b "runs/mx-0929b-turn_*-s0-2026-10-04/candidate" \\
        --group bfm_v0 "runs/mx-0929b-turn_*-s0-2026-10-04/baseline" \\
        --out runs/analysis-es-merge-2026-10-04
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FT2M = 0.3048
G0 = 9.80665
REL_TIMES_S = [-60.0, -40.0, -20.0, -10.0, 0.0, 10.0, 20.0, 40.0]
COLS = ["t", "distance_m", "a_own_alt_ft", "a_own_vt_fps", "a_throttle", "a_own_g_acc"]


def _kill_funnel():
    spec = importlib.util.spec_from_file_location("_kill_funnel", Path(__file__).with_name("kill_funnel.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_kill_funnel"] = mod
    spec.loader.exec_module(mod)
    return mod


def process_round(csv_path: Path, group: str, kf) -> dict | None:
    df = pd.read_csv(csv_path, usecols=COLS, low_memory=False)
    t = df["t"].to_numpy(float)
    h = df["a_own_alt_ft"].to_numpy(float) * FT2M
    v = df["a_own_vt_fps"].to_numpy(float) * FT2M
    es = h + v * v / (2.0 * G0)
    merge_idx = kf.find_first_merge_idx(df["distance_m"].to_numpy(float))
    if merge_idx is None:
        return None
    t_m = t[merge_idx]
    row = dict(group=group, opponent=csv_path.parent.name, round=csv_path.stem,
               run=str(csv_path.parent.parent.parent.name), t_merge_s=t_m)
    for rel in [None] + REL_TIMES_S:
        tag = "start" if rel is None else f"{rel:+.0f}s"
        idx = 0 if rel is None else int(np.searchsorted(t, t_m + rel))
        if idx >= len(t) or (rel is not None and t_m + rel < t[0]):
            row[f"h_{tag}"] = row[f"v_{tag}"] = row[f"es_{tag}"] = row[f"d_{tag}"] = np.nan
            continue
        row[f"h_{tag}"], row[f"v_{tag}"], row[f"es_{tag}"] = h[idx], v[idx], es[idx]
        row[f"d_{tag}"] = df["distance_m"].iat[idx]
    pre = t < t_m
    row["throttle_pre_med"] = float(np.median(df["a_throttle"].to_numpy(float)[pre])) if pre.any() else np.nan
    row["nz_abs_pre_med"] = float(np.median(np.abs(df["a_own_g_acc"].to_numpy(float)[pre]))) if pre.any() else np.nan
    # start -> merge decomposition: altitude term vs kinetic term of dEs
    row["d_h_start_to_merge"] = row["h_+0s"] - row["h_start"]
    row["d_ke_start_to_merge"] = (row["v_+0s"] ** 2 - row["v_start"] ** 2) / (2.0 * G0)
    row["d_es_start_to_merge"] = row["es_+0s"] - row["es_start"]
    row["d_es_merge_to_+20s"] = row["es_+20s"] - row["es_+0s"]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs=2, action="append", required=True, metavar=("NAME", "RUN_GLOB"))
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--opp-regex", default=r"mx-0929b-(.+)-s\d",
        help="regex (one capture group) used to pull the opponent name out of each run "
             "directory's name, matched against the *grandparent* dir of each round_*.csv "
             "(i.e. the run root, e.g. 'mx-0929b-turn_r4g-s0-2026-10-04' or "
             "'mpv2-turn_r4g-s0-2026-10-04'). Default is the original mx-0929b-<opp>-s<seed> "
             "pattern (unchanged behavior for every pre-existing caller); pass e.g. "
             "'mpv2-(.+)-s\\d' for runs named 'mpv2-<opp>-s0-...'.",
    )
    args = ap.parse_args()
    kf = _kill_funnel()
    rows, skipped = [], 0
    for name, pattern in args.group:
        for run_dir in sorted(glob.glob(pattern)):
            for csv_path in sorted(Path(run_dir).rglob("round_*.csv")):
                r = process_round(csv_path, name, kf)
                if r is None:
                    skipped += 1
                else:
                    rows.append(r)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["opp"] = df["run"].str.extract(args.opp_regex)[0]
    df.to_csv(out / "rounds.csv", index=False)

    tags = ["start"] + [f"{r:+.0f}s" for r in REL_TIMES_S]
    lines = ["# Es timeline around first_merge (median over rounds; m, m/s)", "",
             f"rounds={len(df)} skipped_no_merge={skipped}", ""]
    for (grp, opp), sub in df.groupby(["group", "opp"]):
        lines.append(f"## {grp} vs {opp} (n={len(sub)})")
        lines.append("| point | h (m) | v (m/s) | Es (m) | dist (m) |")
        lines.append("|---|---|---|---|---|")
        for tag in tags:
            lines.append(f"| {tag} | {sub[f'h_{tag}'].median():.0f} | {sub[f'v_{tag}'].median():.1f} | "
                         f"{sub[f'es_{tag}'].median():.0f} | {sub[f'd_{tag}'].median():.0f} |")
        lines.append("")
        lines.append(f"start->merge: dh={sub['d_h_start_to_merge'].median():+.0f} m, "
                     f"dKE/g={sub['d_ke_start_to_merge'].median():+.0f} m, "
                     f"dEs={sub['d_es_start_to_merge'].median():+.0f} m "
                     f"(rounds with dEs<0: {(sub['d_es_start_to_merge'] < 0).mean():.0%}); "
                     f"-20s->merge dEs={(sub['es_+0s'] - sub['es_-20s']).median():+.0f} m; "
                     f"merge->+20s dEs={sub['d_es_merge_to_+20s'].median():+.0f} m; "
                     f"pre-merge throttle med={sub['throttle_pre_med'].median():.2f}, |nz| med={sub['nz_abs_pre_med'].median():.2f}")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
