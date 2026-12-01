"""Cone-exit cause analysis (出錐死因分析), read-only over eval_gate runs.

For every cone exit (cone at tick i-1, not at tick i) of side A against
safe_official_sac, look at the 0.5 s (30 ticks) before the exit and the 0.5 s
after it, reconstruct side A's controller geometry from the logged obs
(``compute_geometry`` with the default BfmV1Config -- only lead_time_s and
fine_track_deg matter there, and V1_BASE_0926 leaves both at default), and
tag the exit with symptom flags plus one primary class.

Cone = referee rule: ta_a_deg <= 1.0 and 152.4 <= distance_m <= 914.4.

Body-frame error of the *actual* enemy position (what the referee's TA
measures): az = atan2(y_b, x_b) (+ = right of nose), el = atan2(-z_b, x_b)
(+ = above nose, i.e. in the direction a positive-G pull moves the nose).

Usage:
  python tools/analyze_cone_exit.py \
      --runs runs/eg-base0925-merge_lag_fix-2026-09-25 runs/eg-base0925-merge_lag_fix-seed1-2026-09-25 \
      --out runs/analysis-cone-exit-2026-09-26
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from arena.agents.bfm_v1 import BfmV1Config, _ned_to_body, compute_geometry
from arena.sim import OBS_ICD_KEY_NAMES

PRE = 30   # ticks before exit (0.5 s)
POST = 30  # ticks after exit (0.5 s)
CONE_DEG = 1.0
MIN_M, MAX_M = 152.4, 914.4
AIL_DEAD = 0.1          # |aileron| below this does not count as a sign
OSC_AIL_FLIPS = 2       # >= this many aileron sign flips in PRE -> oscillation flag
ELEV_SAT = 0.95         # elevator <= -ELEV_SAT (pull, ELEVATOR_PULL_SIGN=-1) counts as saturated pull
G_SHORT = 0.3           # nz below target_g by more than this counts as G shortfall
ROLL_ALIGNED_DEG = 20.0  # |roll_error| <= this counts as "wings aligned with target"


def in_cone(row: dict) -> bool:
    d = float(row["distance_m"])
    return float(row["ta_a_deg"]) <= CONE_DEG and MIN_M <= d <= MAX_M


def fine_target_g(cfg: BfmV1Config, ta: float) -> float:
    if ta < cfg.fine_track_deg:
        return cfg.g_target_fine_min + (ta / cfg.fine_track_deg) * (cfg.g_target_fine_max - cfg.g_target_fine_min)
    frac = min(1.0, (ta - cfg.fine_track_deg) / (cfg.elev_full_deg - cfg.fine_track_deg))
    return cfg.g_target_fine_max + frac * (cfg.g_target_max - cfg.g_target_fine_max)


def tick_features(row: dict, cfg: BfmV1Config) -> dict:
    obs = np.array([float(row["a_" + k]) for k in OBS_ICD_KEY_NAMES])
    g = compute_geometry(obs, cfg)
    b = _ned_to_body(g.los_actual_ned, float(obs[5]), float(obs[4]), float(obs[3]))
    az = math.degrees(math.atan2(b[1], b[0]))
    el = math.degrees(math.atan2(-b[2], b[0]))
    ta = g.off_boresight_actual_deg
    return {
        "ta": ta,
        "ta_ref": float(row["ta_a_deg"]),
        "az": az,
        "el": el,
        "roll_err": g.roll_error_deg,
        "nz": float(obs[14]),
        "tgt_g": fine_target_g(cfg, ta),
        "ail": float(row["a_aileron"]),
        "elev": float(row["a_elevator"]),
        "p": float(obs[9]),
        "mode": row["mode_a"],
    }


def sign_flips(vals, dead):
    s = [1 if v > dead else -1 if v < -dead else 0 for v in vals]
    s = [x for x in s if x != 0]
    return sum(1 for a, b in zip(s, s[1:]) if a != b)


def classify(pre: list[dict], ex: dict, post: list[dict]) -> dict:
    ail_flips = sign_flips([t["ail"] for t in pre], AIL_DEAD)
    az_flips = sign_flips([t["az"] for t in pre], 0.05)
    el_flips = sign_flips([t["el"] for t in pre], 0.05)
    # error vector reversal: direction at exit vs direction 0.5 s earlier
    a0 = math.atan2(pre[0]["el"], pre[0]["az"])
    a1 = math.atan2(ex["el"], ex["az"])
    dir_change = abs(math.degrees(math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))))
    min_ta_pre = min(t["ta"] for t in pre)
    chatter = ail_flips >= OSC_AIL_FLIPS
    crossed = dir_change > 90.0 and min_ta_pre < 0.5

    last = pre[-10:] + [ex]
    vertical_above = ex["el"] > 0 and abs(ex["el"]) >= abs(ex["az"])
    vertical_below = ex["el"] < 0 and abs(ex["el"]) >= abs(ex["az"])
    lateral = abs(ex["az"]) > abs(ex["el"])
    roll_aligned = abs(ex["roll_err"]) <= ROLL_ALIGNED_DEG
    g_short = statistics.mean(t["tgt_g"] - t["nz"] for t in last) > G_SHORT
    elev_sat = any(t["elev"] <= -ELEV_SAT for t in last)
    post_ta = [t["ta"] for t in post]
    stuck = bool(post_ta) and sum(1 for x in post_ta if 1.0 < x <= 3.0) >= 0.8 * len(post_ta)
    reenter = any(x <= CONE_DEG for x in post_ta)
    lag = vertical_above and roll_aligned and (g_short or elev_sat)
    safety = any(t["mode"].startswith("safety:") for t in last)

    if safety:
        primary = "safety_override"
    elif chatter:
        primary = "aileron_chatter"
    elif crossed:
        primary = "crossed_through_center"
    elif lag:
        primary = "g_starvation"
    elif vertical_below:
        primary = "target_below_nose"
    elif lateral:
        primary = "lateral_drift_no_osc"
    else:
        primary = "vertical_above_other"
    return {
        "primary": primary,
        "chatter": chatter, "crossed": crossed, "lag": lag, "stuck": stuck, "reenter_0p5s": reenter,
        "ail_flips": ail_flips, "az_flips": az_flips, "el_flips": el_flips,
        "dir_change_deg": dir_change, "min_ta_pre": min_ta_pre,
        "start_az": pre[0]["az"], "start_el": pre[0]["el"], "start_ta": pre[0]["ta"],
        "exit_az": ex["az"], "exit_el": ex["el"], "exit_roll_err": ex["roll_err"],
        "roll_aligned": roll_aligned, "g_short": g_short, "elev_sat": elev_sat,
        "vertical_above": vertical_above, "vertical_below": vertical_below, "lateral": lateral,
        "mean_nz_last": statistics.mean(t["nz"] for t in last),
        "mean_tgt_g_last": statistics.mean(t["tgt_g"] for t in last),
        "ta_rate_exit_dps": (ex["ta"] - pre[-6]["ta"]) / (5 / 60.0),
        "exit_mode": ex["mode"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--opponent", default="safe_official_sac")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = BfmV1Config()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exits = []
    max_ta_mismatch = 0.0
    ta_diffs = []
    for run in args.runs:
        for cell in sorted(Path(run, "candidate").glob(f"{args.opponent}_*ft")):
            for csv_path in sorted(cell.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1])):
                rows = list(csv.DictReader(open(csv_path, newline="")))
                meta = json.loads(csv_path.with_suffix(".json").read_text())
                killed = meta.get("t_kill_s") is not None and meta.get("winner") == "a"
                cone = [in_cone(r) for r in rows]
                for i in range(1, len(rows)):
                    if not (cone[i - 1] and not cone[i]):
                        continue
                    if i - PRE < 0:
                        continue
                    feats = [tick_features(rows[j], cfg) for j in range(i - PRE, min(len(rows), i + POST + 1))]
                    for f in feats:
                        max_ta_mismatch = max(max_ta_mismatch, abs(f["ta"] - f["ta_ref"]))
                        ta_diffs.append(abs(f["ta"] - f["ta_ref"]))
                    pre, ex, post = feats[:PRE], feats[PRE], feats[PRE + 1:]
                    c = classify(pre, ex, post)
                    c.update({"run": run, "cell": cell.name, "round": csv_path.stem, "tick": i, "killed_round": killed})
                    exits.append(c)

    with open(out / "exits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(exits[0].keys()))
        w.writeheader()
        w.writerows(exits)

    def summarize(sub):
        n = len(sub)
        res = {"n_exits": n}
        if not n:
            return res
        prim = {}
        for e in sub:
            prim[e["primary"]] = prim.get(e["primary"], 0) + 1
        res["primary"] = {k: [v, round(100 * v / n, 1)] for k, v in sorted(prim.items(), key=lambda kv: -kv[1])}
        for flag in ("chatter", "crossed", "lag", "stuck", "reenter_0p5s", "roll_aligned", "g_short", "elev_sat",
                     "vertical_above", "vertical_below", "lateral"):
            k = sum(1 for e in sub if e[flag])
            res["flag_" + flag] = [k, round(100 * k / n, 1)]
        for key in ("ail_flips", "az_flips", "el_flips", "dir_change_deg", "exit_roll_err",
                    "mean_nz_last", "mean_tgt_g_last", "ta_rate_exit_dps"):
            vals = sorted(abs(e[key]) if key == "exit_roll_err" else e[key] for e in sub)
            res["median_" + key] = round(statistics.median(vals), 3)
            res["p90_" + key] = round(vals[int(0.9 * (len(vals) - 1))], 3)
        return res

    summary = {
        "runs": args.runs,
        "opponent": args.opponent,
        "rounds_seen": len({(e["run"], e["cell"], e["round"]) for e in exits}),
        "max_ta_recompute_minus_referee_deg": round(max_ta_mismatch, 4),
        "median_ta_recompute_minus_referee_deg": round(statistics.median(ta_diffs), 4),
        "p99_ta_recompute_minus_referee_deg": round(sorted(ta_diffs)[int(0.99 * (len(ta_diffs) - 1))], 4),
        "all": summarize(exits),
        "non_kill_rounds": summarize([e for e in exits if not e["killed_round"]]),
        "kill_rounds": summarize([e for e in exits if e["killed_round"]]),
        "thresholds": {"PRE": PRE, "POST": POST, "AIL_DEAD": AIL_DEAD, "OSC_AIL_FLIPS": OSC_AIL_FLIPS,
                       "ELEV_SAT": ELEV_SAT, "G_SHORT": G_SHORT, "ROLL_ALIGNED_DEG": ROLL_ALIGNED_DEG},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
