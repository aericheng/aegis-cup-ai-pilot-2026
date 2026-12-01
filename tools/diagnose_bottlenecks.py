"""Two diagnoses on an eval_gate matrix (side a = our agent), observation only.

A. Fine-mode steady-state error test. In fine mode (TA < fine_track_deg=3)
   bfm_v1 sets target_g = 1.3 + TA/3*1.2 (bfm_v1.py:856-863) and the elevator
   is 0.3*(nz - target_g) (:898) with g_loop_v3's fade below 1.5 deg and pitch
   damping (:461-466). Hypothesis: the G needed to keep the nose on the target
   (G_needed) exceeds 1.3, so tracking settles at TA_eq = 3*(G_needed-1.3)/1.2.
   G_needed per tick = |(V * dLOS_hat/dt - g_vec) projected perpendicular to the
   LOS| / g  (load factor that turns the nose at the LOS rotation rate),
   LOS derivative by central difference over +-3 ticks.
   Uses only clean fine ticks: mode_a starts with "fine", no extend /
   geometric_intercept / alt guard / safety label, range 152-914 m. TA and
   range are recomputed from the same row's obs (the referee's ta_a_deg /
   distance_m are one tick later). Part B uses the referee columns (1-tick
   shift is negligible against its 914 m / 30 deg thresholds).

B. Far-time (> 914.4 m) breakdown: closing vs opening (range rate from
   distance_m), pointing (TA < 30) or not, own throttle, own minus enemy speed,
   safety / guard labels.

Usage: python tools/diagnose_bottlenecks.py --runs runs/eval-gi2-1004 --out runs/analysis-bottlenecks-2026-10-04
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
G0 = 9.80665
FT = 0.3048
COLS = ["t", "a_own_roll_deg", "a_own_pitch_deg", "a_own_yaw_deg", "a_own_lat_deg", "a_own_lon_deg", "a_own_alt_ft", "a_own_vn_fps", "a_own_ve_fps", "a_own_vd_fps",
        "a_own_vt_fps", "a_own_g_acc", "a_own_q_radps", "a_enemy_lat_deg", "a_enemy_lon_deg", "a_enemy_alt_ft",
        "b_own_vt_fps", "a_elevator", "a_throttle", "distance_m", "ta_a_deg", "aa_a_deg", "mode_a"]
DIRTY = "extend|geometric_intercept|alt_no_dive|alt_hard_climb|speed_floor|ground|g_limit|merge_break|lag_range"


def one(args):
    path, opp, side, dist, rnd = args
    d = pd.read_csv(path, usecols=COLS)
    lat0 = np.radians(d.a_own_lat_deg.to_numpy())
    los = np.c_[np.radians(d.a_enemy_lat_deg - d.a_own_lat_deg) * R_EARTH,
                np.radians(d.a_enemy_lon_deg - d.a_own_lon_deg) * R_EARTH * np.cos(lat0),
                -(d.a_enemy_alt_ft - d.a_own_alt_ft).to_numpy() * FT]
    rng = np.linalg.norm(los, axis=1)
    u = los / np.maximum(rng, 1e-6)[:, None]
    k = 3
    dudt = np.zeros_like(u)
    dudt[k:-k] = (u[2 * k:] - u[:-2 * k]) / (2 * k / 60.0)
    v = d.a_own_vt_fps.to_numpy() * FT
    a_req = v[:, None] * dudt - np.array([0.0, 0.0, G0])
    a_perp = a_req - (a_req * u).sum(1)[:, None] * u
    g_needed = np.linalg.norm(a_perp, axis=1) / G0
    ta = d.ta_a_deg.to_numpy()
    mode = d.mode_a.astype(str)
    clean_fine = (mode.str.startswith("fine") & ~mode.str.contains(DIRTY)).to_numpy()
    # Part A pairs TA with nz/elevator, so TA and range come from the same
    # row's obs (ta_a_deg / distance_m are written one tick later, after
    # sim.step(); see arena/match.py).
    from diagnose_near_miss import body_los
    xb, yb, zb = body_los(d)
    ta_obs = np.degrees(np.arctan2(np.hypot(yb, zb), xb))
    inr = (rng >= 152.4) & (rng <= 914.4)
    sel = clean_fine & inr
    sel[:k] = False
    sel[-k:] = False
    idx = np.flatnonzero(sel)[::6]
    A = {"ta": ta_obs[idx].tolist(), "g_needed": g_needed[idx].tolist(), "nz": d.a_own_g_acc.to_numpy()[idx].tolist(),
         "target_g": (1.3 + ta_obs[idx] / 3.0 * 1.2).tolist(), "elev": d.a_elevator.to_numpy()[idx].tolist()}

    far = (d.distance_m > 914.4).to_numpy()
    rr = np.gradient(d.distance_m.to_numpy(), d.t.to_numpy())  # m/s, + = opening
    point = ta < 30
    thr = d.a_throttle.to_numpy()
    dv = (d.a_own_vt_fps - d.b_own_vt_fps).to_numpy() * FT
    guard = mode.str.contains("speed_floor|ground|g_limit|alt_no_dive|alt_hard_climb").to_numpy()
    mb = mode.str.contains("merge_break|extend").to_numpy()
    cats = {
        "far_point_closing": far & point & (rr < 0),
        "far_point_opening": far & point & (rr >= 0),
        "far_notpoint_closing": far & ~point & (rr < 0),
        "far_notpoint_opening": far & ~point & (rr >= 0),
    }
    B = {f"n_{c}": int(m.sum()) for c, m in cats.items()}
    B["n_far"] = int(far.sum())
    B["n"] = len(d)
    for c, m in cats.items():
        B[f"{c}_thr_full"] = int((m & (thr >= 0.99)).sum())
        B[f"{c}_guard"] = int((m & guard).sum())
        B[f"{c}_mb"] = int((m & mb).sum())
        B[f"{c}_gi"] = int((m & mode.str.contains("geometric_intercept").to_numpy()).sum())
        B[f"{c}_dv"] = dv[m][::30].tolist()
        B[f"{c}_thr"] = thr[m][::30].tolist()
        B[f"{c}_rr"] = rr[m][::30].tolist()
        B[f"{c}_aa"] = d.aa_a_deg.to_numpy()[m][::30].tolist()
    return {"opp": opp, "side": side, "dist": dist, "round": rnd, "A": A, "B": B}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/eval-gi2-1004")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(str(Path(f"{a.runs}-{o}") / s / f"{o}_{dd}ft" / f"round_{r}.csv"), o, s, dd, r)
            for o in OPPS for s in ("candidate", "baseline") for dd in DISTS for r in range(10)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_round.json").write_text(json.dumps(res), encoding="utf-8")
    print("rounds", len(res), "->", out / "per_round.json")


if __name__ == "__main__":
    main()
