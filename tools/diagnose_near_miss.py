"""Near-miss diagnosis: where does side-a time go relative to the attack cone?

Per tick (side a = our agent), buckets:
  cone      t_att_a_s increased this tick (referee's own cone flag)
  far       distance > 914.4 m (3000 ft)
  close     distance < 152.4 m (500 ft)
  near      in range, TA in (1, 5] deg, not cone
  mid       in range, TA in (5, 30]
  wide      in range, TA > 30
For "near" ticks the line-of-sight is expressed in our body frame (3-2-1 DCM,
x nose / y right / z down) and split into
  el = atan2(-z, x)  (+ = enemy above the nose in the lift plane: nose lags in pull)
  az = atan2(y, x)   (+ = enemy right of the nose)
Positions: flat-earth NED from lat/lon (ranges here are < 1 km).

Usage: python tools/diagnose_near_miss.py --runs runs/eval-gi2-1004 --out <dir>
  reads <runs>-<opp>/{candidate,baseline}/<opp>_<dist>ft/round_<r>.csv
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

OPPS = ("bfm_v0 climb_spiral dive_spiral host_p2 official_sac rl_v1 rl_v2 rl_v3 self speed_cycle "
        "turn_l2g turn_l4g turn_r2g turn_r4g turn_r6g vertical_s weave_p16 weave_p8").split()
DISTS = (3000, 6000, 9000)
R_EARTH = 6371000.0
COLS = ["a_own_lat_deg", "a_own_lon_deg", "a_own_alt_ft", "a_own_roll_deg", "a_own_pitch_deg", "a_own_yaw_deg",
        "a_enemy_lat_deg", "a_enemy_lon_deg", "a_enemy_alt_ft", "a_own_vt_fps", "a_elevator", "a_own_g_acc",
        "distance_m", "ta_a_deg", "aa_a_deg", "t_att_a_s", "mode_a"]
BUCKETS = ("cone", "far", "close", "near", "mid", "wide")


def body_los(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat0 = np.radians(d.a_own_lat_deg.to_numpy())
    n = np.radians(d.a_enemy_lat_deg.to_numpy() - d.a_own_lat_deg.to_numpy()) * R_EARTH
    e = np.radians(d.a_enemy_lon_deg.to_numpy() - d.a_own_lon_deg.to_numpy()) * R_EARTH * np.cos(lat0)
    dn = -(d.a_enemy_alt_ft.to_numpy() - d.a_own_alt_ft.to_numpy()) * 0.3048
    psi, th, ph = (np.radians(d[c].to_numpy()) for c in ("a_own_yaw_deg", "a_own_pitch_deg", "a_own_roll_deg"))
    cps, sps, ct, st, cph, sph = np.cos(psi), np.sin(psi), np.cos(th), np.sin(th), np.cos(ph), np.sin(ph)
    # rows of R = Rx(phi) Ry(theta) Rz(psi)
    x = ct * cps * n + ct * sps * e - st * dn
    y = (sph * st * cps - cph * sps) * n + (sph * st * sps + cph * cps) * e + sph * ct * dn
    z = (cph * st * cps + sph * sps) * n + (cph * st * sps - sph * cps) * e + cph * ct * dn
    return x, y, z


def one(args):
    path, opp, side, dist, rnd = args
    d = pd.read_csv(path, usecols=COLS)
    rng = d.distance_m.to_numpy()
    ta = d.ta_a_deg.to_numpy()
    cone = np.r_[0.0, np.diff(d.t_att_a_s.to_numpy())] > 0
    b = np.full(len(d), "wide", dtype=object)
    inr = (rng >= 152.4) & (rng <= 914.4)
    b[inr & (ta <= 30)] = "mid"
    b[inr & (ta <= 5)] = "near"
    b[rng > 914.4] = "far"
    b[rng < 152.4] = "close"
    b[cone] = "cone"
    x, y, z = body_los(d)
    el = np.degrees(np.arctan2(-z, x))
    az = np.degrees(np.arctan2(y, x))
    ta_body = np.degrees(np.arctan2(np.hypot(y, z), x))
    near = b == "near"
    mode = d.mode_a.astype(str)
    out = {"opp": opp, "side": side, "dist": dist, "round": rnd, "n": len(d),
           "ta_check_med_abs": float(np.median(np.abs(ta_body - ta))),
           **{f"n_{k}": int((b == k).sum()) for k in BUCKETS},
           "near_el": el[near].tolist()[::6], "near_az": az[near].tolist()[::6],
           "near_elev_cmd": d.a_elevator.to_numpy()[near].tolist()[::6],
           "near_g": d.a_own_g_acc.to_numpy()[near].tolist()[::6],
           "near_aa": d.aa_a_deg.to_numpy()[near].tolist()[::6],
           "near_safety": int(mode[near].str.contains("speed_floor|ground|g_limit").sum()),
           "near_gi": int(mode[near].str.contains("geometric_intercept").sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/eval-gi2-1004")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    for opp in OPPS:
        for side in ("candidate", "baseline"):
            for dist in DISTS:
                for r in range(10):
                    p = Path(f"{a.runs}-{opp}") / side / f"{opp}_{dist}ft" / f"round_{r}.csv"
                    jobs.append((str(p), opp, side, dist, r))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_round.json").write_text(json.dumps(res), encoding="utf-8")
    print("rounds", len(res), "->", out / "per_round.json")


if __name__ == "__main__":
    main()
