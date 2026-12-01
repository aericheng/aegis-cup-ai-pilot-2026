"""tools/analyze_win_loss_breakdown.py -- split a round_*.json/csv set into
"we lost" (winner==b) vs "we won" (winner==a) groups and compare score
components, altitude, TA-based positional dominance, distance and safety
intervention. Pure measurement -- no control law, no match running; only
reads already-written round CSVs/JSONs (arena/logging.py output).

Motivation (docs/turn-and-peer-diagnosis-2026-10-04.md Q3): against a
"peer" opponent (same-family reactive agent, e.g. bfm_v0) where no kill
happens and the round is decided by the official_1003 advantage score at
timeout, is a loss mainly a position-advantage deficit, a G-penalty
deficit, an attack-time deficit, altitude disadvantage, or being held in
the defensive position (opponent's TA on us small) for longer than we hold
ours on them?

Score fields come straight from each round_*.json's ``scores.a``/``scores.b``
(official_1003 weights, see docs/opponent-matrix-2026-10-04.md); this tool
does not recompute or reinterpret them. ``sum_p_raw == attack_adv_sum +
position_adv_sum`` always holds in this dataset (both t_att_s/t_g_s are 0
whenever no continuous cone time accumulated, i.e. no kill), so a positive
``delta_attack_adv`` + ``delta_position_adv`` reproduces the ``s_total``
margin exactly; this script reports both components separately per the
task's question.

TA convention: ``ta_a_deg`` is the angle between our nose and the straight
line to the opponent (small = we are pointing at them); ``ta_b_deg`` is the
same from the opponent's nose (small = they are pointing at us). "We are
being targeted" == ta_b_deg small; "we are targeting them" == ta_a_deg
small (docs/event-slicer.md / arena/referee.py geometry, not re-derived
here).

Usage::

    .venv/Scripts/python.exe tools/analyze_win_loss_breakdown.py \\
        --runs runs/mx-0929b-bfm_v0-s0-2026-10-04/candidate \\
        --ta-threshold-deg 30 \\
        --out <out-dir>

Writes ``<out>/rounds.csv`` (one row per round, all raw + derived metrics)
and ``<out>/summary.md`` (win vs loss group comparison table).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

FT2M = 0.3048

CSV_COLS = ["distance_m", "ta_a_deg", "ta_b_deg", "a_own_alt_ft", "b_own_alt_ft", "mode_a"]

SCORE_FIELDS = ["t_att_s", "t_g_s", "sum_p_dt", "sum_p_raw", "attack_adv_sum", "position_adv_sum", "s_adv", "s_kill", "s_total"]


def find_round_pairs(run_dir: Path):
    for csv_path in sorted(run_dir.rglob("round_*.csv")):
        json_path = csv_path.with_suffix(".json")
        if json_path.exists():
            yield csv_path, json_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory containing <opponent>_<dist>ft/round_*.{csv,json} (searched recursively)")
    ap.add_argument("--ta-threshold-deg", type=float, default=30.0,
                     help="TA threshold (deg) for the 'being targeted' / 'targeting' time-share metrics (default 30)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.runs)
    pairs = list(find_round_pairs(run_dir))
    if not pairs:
        raise SystemExit(f"no round_*.csv/.json pairs found under {run_dir}")

    rows: List[dict] = []
    for csv_path, json_path in pairs:
        j = json.loads(json_path.read_text(encoding="utf-8"))
        winner = j["winner"]
        scores_a = j["scores"]["a"]
        scores_b = j["scores"]["b"]

        df = pd.read_csv(csv_path, usecols=CSV_COLS, low_memory=False)
        df["mode_a"] = df["mode_a"].fillna("")
        alt_diff_m = (df["a_own_alt_ft"].to_numpy(dtype=float) - df["b_own_alt_ft"].to_numpy(dtype=float)) * FT2M
        is_safety = df["mode_a"].str.startswith("safety:").to_numpy()
        ta_a = df["ta_a_deg"].to_numpy(dtype=float)
        ta_b = df["ta_b_deg"].to_numpy(dtype=float)
        distance_m = df["distance_m"].to_numpy(dtype=float)

        row = dict(
            opponent=csv_path.parent.name, round=csv_path.stem,
            winner=winner, reason=j.get("reason"), result=("loss" if winner == "b" else "win"),
            round_time_s=j.get("round_time_s"),
            max_g_a=j.get("max_g_a"), max_g_b=j.get("max_g_b"),
            alt_diff_m_mean=float(np.mean(alt_diff_m)),
            distance_m_mean=float(np.mean(distance_m)),
            frac_ta_b_lt_thresh=float((ta_b < args.ta_threshold_deg).mean()),
            frac_ta_a_lt_thresh=float((ta_a < args.ta_threshold_deg).mean()),
            safety_frac=float(is_safety.mean()),
        )
        for f in SCORE_FIELDS:
            row[f"a_{f}"] = scores_a[f]
            row[f"b_{f}"] = scores_b[f]
        row["delta_s_total_b_minus_a"] = scores_b["s_total"] - scores_a["s_total"]
        row["delta_attack_adv_b_minus_a"] = scores_b["attack_adv_sum"] - scores_a["attack_adv_sum"]
        row["delta_position_adv_b_minus_a"] = scores_b["position_adv_sum"] - scores_a["position_adv_sum"]
        rows.append(row)

    rounds_df = pd.DataFrame(rows)
    rounds_df.to_csv(out_dir / "rounds.csv", index=False)

    lines = ["# analyze_win_loss_breakdown.py summary\n", f"runs: {run_dir}\n",
              f"TA threshold for targeted/targeting time-share: {args.ta_threshold_deg} deg\n"]
    n_total = len(rounds_df)
    n_loss = int((rounds_df.result == "loss").sum())
    n_win = int((rounds_df.result == "win").sum())
    lines.append(f"n_total={n_total}  n_win(winner=a)={n_win}  n_loss(winner=b)={n_total - n_win}\n")

    def grp_stat(col: str, agg: str = "mean") -> str:
        g = rounds_df.groupby("result")[col]
        vals = g.mean() if agg == "mean" else g.median()
        return " / ".join(f"{k}={vals.get(k, float('nan')):.2f}" for k in ("win", "loss"))

    lines.append("| metric | win (n={0}) | loss (n={1}) | loss-win |".format(n_win, n_total - n_win))
    lines.append("|---|---|---|---|")
    metrics = [
        ("alt_diff_m_mean (a-b, +=we are higher)", "alt_diff_m_mean"),
        ("distance_m_mean", "distance_m_mean"),
        (f"frac ta_b<{args.ta_threshold_deg:.0f} (we are being targeted)", "frac_ta_b_lt_thresh"),
        (f"frac ta_a<{args.ta_threshold_deg:.0f} (we are targeting)", "frac_ta_a_lt_thresh"),
        ("safety_frac (any safety: mode_a)", "safety_frac"),
        ("a_attack_adv_sum", "a_attack_adv_sum"),
        ("b_attack_adv_sum", "b_attack_adv_sum"),
        ("delta_attack_adv_b_minus_a", "delta_attack_adv_b_minus_a"),
        ("a_position_adv_sum", "a_position_adv_sum"),
        ("b_position_adv_sum", "b_position_adv_sum"),
        ("delta_position_adv_b_minus_a", "delta_position_adv_b_minus_a"),
        ("a_s_total", "a_s_total"),
        ("b_s_total", "b_s_total"),
        ("delta_s_total_b_minus_a", "delta_s_total_b_minus_a"),
        ("max_g_a", "max_g_a"),
        ("max_g_b", "max_g_b"),
    ]
    for label, col in metrics:
        win_v = rounds_df.loc[rounds_df.result == "win", col].mean()
        loss_v = rounds_df.loc[rounds_df.result == "loss", col].mean()
        lines.append(f"| {label} | {win_v:.2f} | {loss_v:.2f} | {loss_v - win_v:+.2f} |")

    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir / 'rounds.csv'}, {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
