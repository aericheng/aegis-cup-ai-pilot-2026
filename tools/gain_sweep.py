"""Gain sweep for the fine-mode G loop: run a few fixed scenarios for each
value of one config field and report loop-behaviour metrics. Measurement
only -- which gains to use is the user's call.

Typical P-only sweep (g_loop_v3 off = plain P, no fade, no damping):
  python tools/gain_sweep.py --param elev_g_kp=0.3,0.6,1,2,4,8 \
      --base "V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True,g_loop_v3=False" \
      --out runs/sweep-kp-2026-10-04

Each (value, scenario) runs ``--rounds`` rounds (seed, seed+1, ...) of the
candidate spec vs the scenario's opponent at a fixed start distance, writing
round CSV/JSON under <out>/<param>=<value>/<opp>_<dist>ft/.

Timing: in round CSVs the referee columns (ta_a_deg, distance_m) are
computed after sim.step(), one tick later than the obs columns (a_own_*,
a_enemy_*) and the action/mode written on the same row (arena/match.py).
So TA and range here are recomputed from the same row's obs (body-frame
LOS), which matches the previous row's ta_a_deg to ~2e-4 deg.

Metrics (side a), over clean fine ticks = mode_a starts with "fine", no
extend / geometric_intercept / alt guard / safety / merge_break / lag_range
label, obs range 152-914 m (where target_g = g_target_fine_min + TA/fine_track_deg
* (g_target_fine_max - g_target_fine_min), read from the built config):
  e = nz - target_g           bias (median), "e>0" share, zero crossings / s
  el (signed lift-plane aim error, + = target above the nose; body-frame LOS)
                              median, zero crossings / s, std
  az (signed lateral aim error, + = target right of the nose)
                              median |az|, std, zero crossings / s
  TA                          median, share <= 1 deg
  elevator saturation share (|elev| >= 0.99)
  aileron saturation share (|aileron| >= 0.99), in fine ticks and whole round
  rudder: saturation share (|rudder| >= 0.99) and mean |rudder|, in fine ticks
  roll_error (deg) as bfm_v1 computes it (compute_geometry on the row's obs;
                              merge_lag extend excluded by the filter):
                              median, std, share with |roll_error| > 45 deg
  effective roll kp in fine = roll_kp_fine + (TA/fine_track_deg)*(roll_kp - roll_kp_fine)
                              (the act() blend), median
Whole-round: max nz, share of ticks under safety:g_limit, kills, mean t_att,
own crash / collision rounds.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

DIRTY = "extend|geometric_intercept|alt_no_dive|alt_hard_climb|safety|merge_break|lag_range"
DEFAULT_SCENARIOS = "host_p2:9000,turn_r2g:6000,weave_p8:6000"
COLS = ["a_own_lat_deg", "a_own_lon_deg", "a_own_alt_ft", "a_own_roll_deg", "a_own_pitch_deg", "a_own_yaw_deg",
        "a_enemy_lat_deg", "a_enemy_lon_deg", "a_enemy_alt_ft", "a_own_g_acc", "a_elevator", "a_aileron", "a_rudder",
        "distance_m", "ta_a_deg", "mode_a"]


def spec_for(base: str, param: str, value: str) -> str:
    return f"{base}{',' if ':' in base else ':'}{param}={value}"


def run_job(job):
    spec, opp, dist, rounds, seed, round_s, out_dir = job
    import compare_agents
    from arena.config import ArenaConfig
    from arena.match import run_match

    cfg = ArenaConfig()
    cfg.init_dist_ft = float(dist)
    cfg.init_dist_random = False
    if round_s:
        cfg.round_seconds = float(round_s)
    a = compare_agents.build_agent(spec)
    b = compare_agents.build_agent(spec if opp == "self" else opp)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    run_match(cfg, a, b, n_rounds=rounds, seed=seed, out_dir=Path(out_dir))
    return out_dir


def crossings_per_s(x: np.ndarray, seg_id: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    s = np.sign(x)
    same_seg = seg_id[1:] == seg_id[:-1]
    flips = ((s[1:] * s[:-1]) < 0) & same_seg
    return float(flips.sum() / (same_seg.sum() / 60.0)) if same_seg.sum() else float("nan")


def metrics(out_dir: Path, rounds: int, cfg) -> dict:
    from diagnose_near_miss import body_los
    from arena.agents.bfm_v1 import compute_geometry
    from arena.sim import OBS_ICD_KEY_NAMES

    g0, g1, ftd = cfg.g_target_fine_min, cfg.g_target_fine_max, cfg.fine_track_deg
    obs_cols = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
    E, EL, AZ, TA, ELEV, SEG, AIL, RE, KPE, RUD = [], [], [], [], [], [], [], [], [], []
    ail_sat_all = 0
    max_nz, glim, n_all, kills, tatt, own_loss = 0.0, 0, 0, 0, [], 0
    seg_base = 0
    for r in range(rounds):
        d = pd.read_csv(out_dir / f"round_{r}.csv", usecols=sorted(set(COLS) | set(obs_cols)))
        ail_sat_all += int((d.a_aileron.abs() >= 0.99).sum())
        j = json.loads((out_dir / f"round_{r}.json").read_text(encoding="utf-8"))
        kills += int(j["reason"] == "kill" and j["winner"] == "a")
        own_loss += int(j["reason"] == "crash" and j["winner"] == "b") + int(j["reason"] == "collision")
        tatt.append(j["scores"]["a"]["t_att_s"])
        mode = d.mode_a.astype(str)
        n_all += len(d)
        max_nz = max(max_nz, float(d.a_own_g_acc.max()))
        glim += int(mode.str.contains("g_limit").sum())
        xa, ya, za = body_los(d)
        rng_obs = np.sqrt(xa ** 2 + ya ** 2 + za ** 2)
        ta_obs = np.degrees(np.arctan2(np.hypot(ya, za), xa))
        ok = (mode.str.startswith("fine") & ~mode.str.contains(DIRTY)).to_numpy() & (rng_obs >= 152.4) & (rng_obs <= 914.4)
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        seg = np.cumsum(np.r_[1, np.diff(idx) > 1]) + seg_base
        seg_base = seg[-1] + 1
        ta = ta_obs[idx]
        e = d.a_own_g_acc.to_numpy()[idx] - (g0 + ta / ftd * (g1 - g0))
        x, y, z = xa[idx], ya[idx], za[idx]
        E.append(e)
        EL.append(np.degrees(np.arctan2(-z, x)))
        AZ.append(np.degrees(np.arctan2(y, x)))
        TA.append(ta)
        ELEV.append(d.a_elevator.to_numpy()[idx])
        AIL.append(d.a_aileron.to_numpy()[idx])
        RUD.append(d.a_rudder.to_numpy()[idx])
        obs_arr = d[obs_cols].to_numpy(dtype=np.float64)[idx]
        RE.append(np.array([compute_geometry(o, cfg).roll_error_deg for o in obs_arr]))
        KPE.append(cfg.roll_kp_fine + (ta / ftd) * (cfg.roll_kp - cfg.roll_kp_fine))
        SEG.append(seg)
    out = {"kills": kills, "rounds": rounds, "t_att_mean": float(np.mean(tatt)), "own_crash_or_collision": own_loss,
           "max_nz": max_nz, "g_limit_share": glim / max(1, n_all), "ail_sat_all": ail_sat_all / max(1, n_all)}
    if E:
        e, el, az, ta, elev, seg, ail, re, kpe, rud = (np.concatenate(v) for v in (E, EL, AZ, TA, ELEV, SEG, AIL, RE, KPE, RUD))
        out.update({"fine_s": len(e) / 60.0, "e_med": float(np.median(e)), "e_pos_share": float(np.mean(e > 0)),
                    "e_cross_hz": crossings_per_s(e, seg), "el_med": float(np.median(el)),
                    "el_std": float(np.std(el)), "el_cross_hz": crossings_per_s(el, seg),
                    "az_abs_med": float(np.median(np.abs(az))), "az_std": float(np.std(az)),
                    "az_cross_hz": crossings_per_s(az, seg),
                    "ta_med": float(np.median(ta)), "ta_le1": float(np.mean(ta <= 1.0)),
                    "elev_sat": float(np.mean(np.abs(elev) >= 0.99)),
                    "ail_sat": float(np.mean(np.abs(ail) >= 0.99)), "re_med": float(np.median(re)),
                    "re_std": float(np.std(re)), "re_gt45": float(np.mean(np.abs(re) > 45.0)),
                    "roll_kp_eff_med": float(np.median(kpe)),
                    "rud_sat": float(np.mean(np.abs(rud) >= 0.99)), "rud_abs_mean": float(np.mean(np.abs(rud)))})
    else:
        out["fine_s"] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True,g_loop_v3=False")
    ap.add_argument("--param", required=True, help="field=v1,v2,...")
    ap.add_argument("--scenarios", default=DEFAULT_SCENARIOS, help="opp:dist_ft,...")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round-seconds", type=float, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true", help="skip running, recompute metrics from <out>")
    a = ap.parse_args()

    from arena.agent_spec import build_light_agent

    param, raw = a.param.split("=", 1)
    values = [v.strip() for v in raw.split(",") if v.strip()]
    scen = [(s.split(":")[0], int(s.split(":")[1])) for s in a.scenarios.split(",")]
    out = Path(a.out)
    jobs, keys = [], []
    for v in values:
        spec = spec_for(a.base, param, v)
        for opp, dist in scen:
            od = out / f"{param}={v}" / f"{opp}_{dist}ft"
            jobs.append((spec, opp, dist, a.rounds, a.seed, a.round_seconds, str(od)))
            keys.append((v, opp, dist, spec, od))
    if not a.report_only:
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(run_job, jobs))

    rows = []
    for v, opp, dist, spec, od in keys:
        m = metrics(od, a.rounds, build_light_agent(spec)._core.cfg)
        rows.append({"value": v, "opp": opp, "dist": dist, "spec": spec, **m})
    (out / "sweep.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    f = lambda x, s="{:.2f}": (s.format(x) if isinstance(x, (int, float)) and np.isfinite(x) else "—")  # noqa: E731
    lines = [f"# gain sweep `{param}`\n", f"base: `{a.base}`；每格 {a.rounds} 局、seed {a.seed} 起\n",
             "| 情境 | " + param + " | fine 秒數 | e 中位 (G) | e>0 比例 | e 過零/s | el 中位 (°) | el std | el 過零/s | \|az\| 中位 | az std | az 過零/s | TA 中位 | TA≤1° | 舵面飽和 | 副翼飽和(fine) | 副翼飽和(全局) | roll_err 中位 | roll_err std | \|roll_err\|>45° | 有效 roll kp | 方向舵飽和(fine) | \|rudder\| 平均 | max nz | g_limit | 擊殺 | t_att 平均 | 我方墜毀/相撞 |",
             "|" + "---|" * 28]
    for r in sorted(rows, key=lambda r: (r["opp"], r["dist"], float(r["value"]))):
        lines.append(f"| {r['opp']} {r['dist']}ft | {r['value']} | {f(r['fine_s'], '{:.1f}')} | {f(r.get('e_med'), '{:+.2f}')} | "
                     f"{f(r.get('e_pos_share'), '{:.0%}')} | {f(r.get('e_cross_hz'))} | {f(r.get('el_med'), '{:+.2f}')} | "
                     f"{f(r.get('el_std'))} | {f(r.get('el_cross_hz'))} | {f(r.get('az_abs_med'))} | {f(r.get('az_std'))} | "
                     f"{f(r.get('az_cross_hz'))} | {f(r.get('ta_med'))} | {f(r.get('ta_le1'), '{:.0%}')} | "
                     f"{f(r.get('elev_sat'), '{:.0%}')} | {f(r.get('ail_sat'), '{:.0%}')} | {f(r['ail_sat_all'], '{:.0%}')} | "
                     f"{f(r.get('re_med'), '{:+.1f}')} | {f(r.get('re_std'), '{:.1f}')} | {f(r.get('re_gt45'), '{:.0%}')} | "
                     f"{f(r.get('roll_kp_eff_med'), '{:.4f}')} | {f(r.get('rud_sat'), '{:.0%}')} | {f(r.get('rud_abs_mean'))} | {f(r['max_nz'])} | {f(r['g_limit_share'], '{:.1%}')} | "
                     f"{r['kills']}/{r['rounds']} | {f(r['t_att_mean'])} | {r['own_crash_or_collision']} |")
    (out / "sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
