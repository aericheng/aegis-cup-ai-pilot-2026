"""Batch A trim v2: a clean level trim at CAS 200 kt, and the 200 kt energy
data re-measured on it (physics measurement, NOT a competition controller;
TASK-STATE.md section 12 item 7; task list
docs/cloud-handoff-trim-v2-2026-10-09.md).

Why (v1 root cause, measured; docs/batch-a-trim-v2-2026-10-09.md §2): v1
(tools/batch_a_longitudinal.py, f6c3844, unchanged) holds the flight path
with tools/energy_probe.py's GammaController at its defaults (kp 0.08,
ki 0.015, kd_q 0.02, integral_limit_deg_s 8.0). At 200 kt the level-flight
elevator needs about 0.19 of pull; the integral can give at most
0.015 x 8 = 0.12, and in v1's trims it sits at the limit 100 % of the last
5 s, so the rest comes from a standing flight-path error of about -0.86 deg
(the P term): the aircraft sinks 1.8-2.1 m/s, and the CAS-only convergence
test of v1 does not see it. The same saturation shows in v1's sweeps below
about 240 kt (the idle sweep's last two bins, the accelerations' first two).

What v2 changes (and only this):

  1. GammaController built with integral_limit_deg_s = V2_INTEGRAL_LIMIT_DEG_S
     (24 deg*s: 0.36 of pull, about twice what 200 kt needs). Every other
     gain, the slew limit, the roll loop and the throttle PI are v1's. The
     controller class is used unchanged through its constructor; nothing is
     monkeypatched.
  2. The trim converges only when, over the last TRIM_WINDOW_S, the CAS
     holds (v1's tests), the mean flight-path angle and the mean climb rate
     are within V2_GAMMA_TOL_DEG and V2_HDOT_TOL_MPS, and the integral is not
     at its limit (V2_TRIM_INTEGRAL_SAT_MAX of the window at most).
  3. Acceptance, fixed BEFORE the formal runs (the open-loop check: the
     trim throttle held V2 TRIM_CHECK_S): |dh| <= V2_CHECK_DH_TOL_M and
     |Ps| <= V2_CHECK_PS_TOL_MPS. Reference: v1's 340 / 500 kt residuals
     are |Ps| <= 0.64 m/s and |dh| <= 0.14 m; v1 at 200 kt is -18 to -22 m,
     Ps -2.4 to -2.9 m/s. Each cell is reported pass / fail against these;
     a fail is reported as is, the thresholds are not moved afterwards.

Scope (handoff §2): at 3249 / 4500 / 5905 m, CAS 200 kt: trim + open-loop
check, throttle steps 0 / 0.25 / 0.5 / 0.75 / 1.0 (12 s, rebuilt and
re-trimmed each), the accelerations from 200 kt at throttle 1.0 and 0.5 to
500 kt, and the idle deceleration 500 -> 200 kt (its low bins were affected
too). Regression: trim + open-loop check at 340 / 500 kt (no steps or
sweeps). Same CAS cap (500 kt + 1 %) and floor as v1.

Plant and output (Freeze Gate C): --plant, --fuel-mode, --gear-mode, --out
required, no defaults; an existing non-empty --out is refused
(tools/probe_plant.py prepare_out_dir); run_manifest.json records the tool
and every imported project module with sha256, git state, platform, argv,
settings, controller parameters and a label ("Windows" / "Linux replication
/ non-canonical"). --perturb-elevator adds a constant to the first tick's
elevator command of every flight (the platform sensitivity twin).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena import host_plant  # noqa: E402
from arena.agents import directions  # noqa: E402
from tools import batch_a_longitudinal as v1  # noqa: E402
from tools import energy_probe  # noqa: E402
from tools import probe_plant  # noqa: E402
from tools.energy_probe import GammaController, RollController  # noqa: E402
from tools.probe_plant import (  # noqa: E402
    PlantSpec, RunManifest, add_plant_arguments, aircraft_model, announce, file_sha256, physics_summary_lines,
    prepare_out_dir, require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

SIM_HZ = v1.SIM_HZ
DT = v1.DT

# ---- v2 changes (module docstring) -------------------------------------
V2_INTEGRAL_LIMIT_DEG_S = 24.0
V2_GAMMA_TOL_DEG = 0.1
V2_HDOT_TOL_MPS = 0.2
V2_TRIM_INTEGRAL_SAT_MAX = 0.0  # fraction of the window at the integral limit
# acceptance of the open-loop check, fixed before the formal runs
V2_CHECK_DH_TOL_M = 2.0
V2_CHECK_PS_TOL_MPS = 0.7

# ---- unchanged from v1 ---------------------------------------------------
ALTITUDES_M = v1.ALTITUDES_M
CELL_CAS_KT = 200.0
REGRESSION_CAS_KT = (340.0, 500.0)
STEP_THROTTLES = v1.STEP_THROTTLES
SWEEPS = v1.SWEEPS  # accel_maxab / accel_mil from 200 kt, decel_idle from 500 kt
PARTS = ("trim", "steps", "sweeps", "regression")

PERTURB_ELEVATOR = 0.0

# The project modules this tool runs (recorded with sha256 in run_manifest.json).
IMPORTED_MODULES = {
    "tools/batch_a_longitudinal.py": v1, "tools/energy_probe.py": energy_probe,
    "tools/probe_plant.py": probe_plant, "arena/host_plant.py": host_plant,
    "arena/agents/directions.py": directions,
}


def gamma_controller() -> GammaController:
    """v1's GammaController with only the integral limit raised."""
    return GammaController(integral_limit_deg_s=V2_INTEGRAL_LIMIT_DEG_S)


class Flight(v1.Flight):
    """v1's Flight (same CSV, same loops) with the v2 GammaController, the
    integral recorded per tick (``I`` in each row), and this tool's
    perturbation."""

    def __init__(self, spec: PlantSpec, alt_m: float, ic_v_kts: float, csv_path: Path) -> None:
        super().__init__(spec, alt_m, ic_v_kts, csv_path)
        self.gamma = gamma_controller()

    def step(self, throttle: float) -> Dict[str, float]:
        pre = self.rows[-1] if self.rows else v1.read_state(self.plant)
        aileron = self.roll.compute(pre["phi_deg"], pre["p_radps"])
        elevator = self.gamma.compute(0.0 - pre["gamma_deg"], pre["q_radps"], DT)
        if self.tick == 0:
            elevator += PERTURB_ELEVATOR
        self.plant.step(aileron, elevator, 0.0, throttle)
        self.t += DT
        self.tick += 1
        row = v1.read_state(self.plant)
        row.update(t_s=self.t, throttle_cmd=throttle, elevator_cmd=elevator, aileron_cmd=aileron,
                   I=self.gamma.integral)
        self.rows.append(row)
        if self.tick % v1.LOG_EVERY_N_TICKS == 0:
            self._csv.writerow([row[c] for c in v1.CSV_COLUMNS])
        return row


def _hdot(rows) -> float:
    return v1._slope([r["t_s"] for r in rows], [r["h_m"] for r in rows])


def window_converged(w: Sequence[Dict[str, float]], cas_kt: float) -> Dict[str, Any]:
    """v2's convergence test on one window (pure: unit-tested)."""
    cas_err = max(abs(r["cas_kt"] - cas_kt) for r in w)
    cas_rate = v1._slope([r["t_s"] for r in w], [r["cas_kt"] for r in w])
    gamma = sum(r["gamma_deg"] for r in w) / len(w)
    hdot = _hdot(w)
    sat = sum(1 for r in w if abs(r["I"]) >= V2_INTEGRAL_LIMIT_DEG_S - 1e-9) / len(w)
    checks = {
        "cas": cas_err <= v1.TRIM_CAS_TOL_KT, "cas_rate": abs(cas_rate) <= v1.TRIM_CAS_RATE_TOL_KT_S,
        "gamma": abs(gamma) <= V2_GAMMA_TOL_DEG, "hdot": abs(hdot) <= V2_HDOT_TOL_MPS,
        "integral": sat <= V2_TRIM_INTEGRAL_SAT_MAX,
    }
    return {"ok": all(checks.values()), "checks": checks, "cas_err_max_kt": cas_err, "cas_rate_kt_s": cas_rate,
            "gamma_mean_deg": gamma, "hdot_mps": hdot, "integral_sat_frac": sat}


def check_acceptance(check: Dict[str, Any]) -> Dict[str, Any]:
    """The open-loop check against the thresholds fixed before the runs (pure)."""
    dh, ps = check.get("dh_m"), check.get("ps_mps")
    ok_dh = dh is not None and abs(dh) <= V2_CHECK_DH_TOL_M
    ok_ps = ps is not None and abs(ps) <= V2_CHECK_PS_TOL_MPS
    return {"pass": ok_dh and ok_ps, "dh_ok": ok_dh, "ps_ok": ok_ps, "dh_tol_m": V2_CHECK_DH_TOL_M,
            "ps_tol_mps": V2_CHECK_PS_TOL_MPS}


def trim(flight: Flight, cas_kt: float) -> Dict[str, Any]:
    """v1's trim (throttle PI on CAS, the flight-path and roll loops, the
    same times) with v2's convergence test; then the open-loop check."""
    integral = 0.0
    t_start = flight.t
    converged, stop, last = False, None, None
    win_n = int(round(v1.TRIM_WINDOW_S * SIM_HZ))
    while flight.t - t_start < v1.TRIM_MAX_S:
        row = flight.rows[-1] if flight.rows else v1.read_state(flight.plant)
        err = cas_kt - row["cas_kt"]
        integral = max(-200.0, min(200.0, integral + err * DT))
        th = max(0.0, min(1.0, v1.TRIM_TH0 + v1.TRIM_KP_PER_KT * err + v1.TRIM_KI_PER_KT_S * integral))
        row = flight.step(th)
        stop = v1._off_limits(row)
        if stop:
            break
        if flight.t - t_start >= v1.TRIM_MIN_S and len(flight.rows) >= win_n:
            last = window_converged(flight.rows[-win_n:], cas_kt)
            if last["ok"]:
                converged = True
                break
    w = flight.rows[-win_n:]
    th_trim = sum(r["throttle_cmd"] for r in w) / len(w)
    closed = v1.window_stats(w)
    res: Dict[str, Any] = {
        "cas_target_kt": cas_kt, "converged": converged, "stopped": stop, "trim_time_s": flight.t - t_start,
        "throttle": th_trim, "throttle_saturated": th_trim >= 0.999 or th_trim <= 0.001,
        "convergence": last or window_converged(w, cas_kt), "closed_loop_window": closed,
        "alpha_deg": closed.get("alpha_deg_mean"),
        "theta_deg": sum(r["theta_deg"] for r in w) / len(w),
        "elevator_cmd": sum(r["elevator_cmd"] for r in w) / len(w),
        "elevator_pos_deg": sum(r["elevator_pos_deg"] for r in w) / len(w),
        "integral_deg_s": w[-1]["I"],
        "thrust_lbf": closed.get("thrust_lbf_mean"),
        "fuel_flow_pps": sum(r["fuel_flow_pps"] for r in w) / len(w),
        "n2_pct": sum(r["n2_pct"] for r in w) / len(w),
        "mach": closed.get("mach_mean"), "tas_mps": closed.get("tas_mps_mean"),
        "qbar_pa": sum(r["qbar_pa"] for r in w) / len(w), "weight_lb": closed.get("weight_lb"),
    }
    if stop is None:
        n0 = len(flight.rows)
        for _ in range(int(round(v1.TRIM_CHECK_S * SIM_HZ))):
            stop = v1._off_limits(flight.step(th_trim))
            if stop:
                break
        chk = v1.window_stats(flight.rows[n0:])
        chk["hdot_mps"] = _hdot(flight.rows[n0:])
        chk["integral_sat_frac"] = sum(1 for r in flight.rows[n0:]
                                       if abs(r["I"]) >= V2_INTEGRAL_LIMIT_DEG_S - 1e-9) / (len(flight.rows) - n0)
        res["open_loop_check"] = chk
        res["open_loop_stopped"] = stop
        res["acceptance"] = check_acceptance(chk)
    return res


def _new_flight(spec, alt, cas, out_dir, name, models):
    ic = v1.calibrate_ic(spec, alt, cas)
    fl = Flight(spec, alt, ic["ic_v_kts"], out_dir / "csv" / f"{name}.csv")
    models.append(fl.model)
    return fl, ic


def throttle_step(spec, alt, cas, throttle, out_dir, models) -> Dict[str, Any]:
    """v1's throttle_step on the v2 trim."""
    name = f"step_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}"
    fl, _ = _new_flight(spec, alt, cas, out_dir, name, models)
    try:
        tr = trim(fl, cas)
        res: Dict[str, Any] = {"segment": name, "throttle": throttle, "trim_throttle": tr["throttle"],
                               "trim_converged": tr["converged"]}
        if tr.get("stopped") or tr.get("open_loop_stopped"):
            res["skipped"] = f"trim left the envelope: {tr.get('stopped') or tr.get('open_loop_stopped')}"
            return res
        t0, thrust0, n0 = fl.t, fl.rows[-1]["thrust_lbf"], len(fl.rows)
        stop = None
        for _ in range(int(round(v1.STEP_S * SIM_HZ))):
            stop = v1._off_limits(fl.step(throttle))
            if stop:
                break
        rows = fl.rows[n0:]
        thrust_f = sum(r["thrust_lbf"] for r in rows[-SIM_HZ:]) / min(len(rows), SIM_HZ)
        res.update(stopped=stop, flown_s=fl.t - t0, thrust0_lbf=thrust0, thrust_final_lbf=thrust_f,
                   n2_final_pct=rows[-1]["n2_pct"], fuel_flow_final_pps=rows[-1]["fuel_flow_pps"],
                   dh_step_m=rows[-1]["h_m"] - rows[0]["h_m"], cas_final_kt=rows[-1]["cas_kt"])
        if abs(thrust_f - thrust0) > 50.0:
            for frac in (0.1, 0.63, 0.9):
                res[f"thrust_t{int(frac * 100)}_s"] = v1._crossing_time(rows, t0, thrust0, thrust_f, frac)
        res["windows"] = {f"{a:g}-{b:g}s": v1.window_stats(v1._rows_between(rows, t0 + a + DT, t0 + b))
                          for a, b in v1.STEP_PS_WINDOWS_S}
        return res
    finally:
        fl.close()


def sweep(spec, alt, name, cas_start, throttle, cas_end, max_s, out_dir, models) -> Dict[str, Any]:
    """v1's sweep on the v2 trim, plus the integral-limit fraction per bin."""
    seg = f"sweep_{int(alt)}m_{name}"
    fl, _ = _new_flight(spec, alt, cas_start, out_dir, seg, models)
    try:
        tr = trim(fl, cas_start)
        res: Dict[str, Any] = {"segment": seg, "throttle": throttle, "cas_start_kt": cas_start,
                               "cas_end_target_kt": cas_end, "trim_throttle": tr["throttle"],
                               "trim_converged": tr["converged"]}
        if tr.get("stopped") or tr.get("open_loop_stopped"):
            res["skipped"] = f"trim left the envelope: {tr.get('stopped') or tr.get('open_loop_stopped')}"
            return res
        rising = cas_end > cas_start
        t0, n0 = fl.t, len(fl.rows)
        stop, reached = None, False
        while fl.t - t0 < max_s:
            row = fl.step(throttle)
            if (row["cas_kt"] >= cas_end) if rising else (row["cas_kt"] <= cas_end):
                reached = True
                break
            stop = v1._off_limits(row)
            if stop:
                break
        rows = fl.rows[n0:]
        res.update(stopped=stop, reached_end=reached, flown_s=fl.t - t0, cas_final_kt=rows[-1]["cas_kt"],
                   dh_total_m=rows[-1]["h_m"] - rows[0]["h_m"],
                   gamma_rms_deg=v1.window_stats(rows)["gamma_rms_deg"])
        bins = []
        lo = cas_start if rising else cas_end
        hi = cas_end if rising else cas_start
        edge = lo
        while edge < hi - 1e-9:
            b0, b1 = edge, min(edge + v1.SWEEP_BIN_KT, hi)
            i0 = next((i for i, r in enumerate(rows) if b0 <= r["cas_kt"] < b1), None)
            if i0 is not None:
                run = []
                for r in rows[i0:]:
                    if b0 <= r["cas_kt"] < b1:
                        run.append(r)
                    else:
                        break
                if len(run) >= 6:
                    st = v1.window_stats(run)
                    st.update(bin_kt=[b0, b1], gamma_mean_deg=sum(r["gamma_deg"] for r in run) / len(run),
                              integral_sat_frac=sum(1 for r in run if abs(r["I"]) >= V2_INTEGRAL_LIMIT_DEG_S - 1e-9)
                              / len(run))
                    bins.append(st)
            edge = b1
        res["bins"] = bins
        res["tas_bands"] = {}
        for band_sweep, label, v_from, v_to in v1.TAS_BANDS:
            if band_sweep != name:
                continue
            up = v_to > v_from
            i0 = next((i for i, r in enumerate(rows) if (r["tas_mps"] >= v_from if up else r["tas_mps"] <= v_from)),
                      None)
            i1 = None if i0 is None else next(
                (i for i in range(i0, len(rows)) if (rows[i]["tas_mps"] >= v_to if up else rows[i]["tas_mps"] <= v_to)),
                None)
            if i0 is None or i1 is None or i1 == i0:
                res["tas_bands"][label] = None
                continue
            a, b = rows[i0], rows[i1]
            dt = b["t_s"] - a["t_s"]
            ea = a["h_m"] * v1.G_MPS2 + 0.5 * a["tas_mps"] ** 2
            eb = b["h_m"] * v1.G_MPS2 + 0.5 * b["tas_mps"] ** 2
            res["tas_bands"][label] = {
                "dt_s": dt, "dv_dt_mps2": (b["tas_mps"] - a["tas_mps"]) / dt,
                "energy_corrected_mps2": (eb - ea) / (0.5 * (a["tas_mps"] + b["tas_mps"]) * dt),
                "alt_drift_m": b["h_m"] - a["h_m"], "cas_kt_from": a["cas_kt"], "weight_lb": a["weight_lb"],
            }
        return res
    finally:
        fl.close()


def trim_cell(spec, alt, cas, out_dir, models) -> Dict[str, Any]:
    fl, ic = _new_flight(spec, alt, cas, out_dir, f"trim_{int(alt)}m_{int(cas)}kt", models)
    try:
        return {"alt_m": alt, "cas_kt": cas, "ic": ic, "trim": trim(fl, cas)}
    finally:
        fl.close()


# --------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="batch_a_trim_v2.py", allow_abbrev=False,
        description="Batch A trim v2: the CAS 200 kt level trim with v1's GammaController integral limit raised "
                    "and a flight-path convergence test; the 200 kt steps and sweeps re-measured on it; 340 / 500 "
                    "kt trim as a regression check. Plant, fuel mode, gear mode and output directory are required.",
    )
    add_plant_arguments(ap)
    ap.add_argument("--altitudes-m", type=float, nargs="+", default=list(ALTITUDES_M))
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--perturb-elevator", type=float, default=0.0,
                    help="sensitivity twin: added to the first tick's elevator command of every flight "
                         "(|x| <= 1e-6; 0 = none)")
    return ap


def _label(platform: str) -> str:
    return "Windows" if platform == "win32" else "Linux replication / non-canonical"


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if any(a not in ALTITUDES_M for a in args.altitudes_m):
        ap.error(f"--altitudes-m must be among v1's {ALTITUDES_M} (no new grid points)")
    if not abs(args.perturb_elevator) <= 1e-6:
        ap.error("--perturb-elevator must be within [-1e-6, 1e-6]")
    global PERTURB_ELEVATOR
    PERTURB_ELEVATOR = args.perturb_elevator
    spec = spec_from_args(args)
    manifest = RunManifest(tool_file=__file__, argv=sys.argv[1:] if argv is None else argv, spec=spec,
                           sim_hz=SIM_HZ)
    out_dir = prepare_out_dir(args.out, manifest)
    announce("batch_a_trim_v2", spec, out_dir)
    manifest.update(
        label=_label(sys.platform),
        imported_modules={rel: file_sha256(mod.__file__) for rel, mod in IMPORTED_MODULES.items()},
        ic={"lat_deg": v1.LAT_DEG, "lon_deg": v1.LON_DEG, "psi_deg": v1.PSI_DEG,
            "calibration": "tools/batch_a_longitudinal.py calibrate_ic"},
        settings={
            "label": _label(sys.platform), "platform": sys.platform, "altitudes_m": args.altitudes_m,
            "parts": args.parts, "cell_cas_kt": CELL_CAS_KT, "regression_cas_kt": REGRESSION_CAS_KT,
            "step_throttles": STEP_THROTTLES,
            "sweeps": [dict(zip(("name", "cas_start_kt", "throttle", "cas_end_kt", "max_s"), s)) for s in SWEEPS],
            "v1_trim": {"kp_per_kt": v1.TRIM_KP_PER_KT, "ki_per_kt_s": v1.TRIM_KI_PER_KT_S, "th0": v1.TRIM_TH0,
                        "max_s": v1.TRIM_MAX_S, "min_s": v1.TRIM_MIN_S, "window_s": v1.TRIM_WINDOW_S,
                        "cas_tol_kt": v1.TRIM_CAS_TOL_KT, "cas_rate_tol_kt_s": v1.TRIM_CAS_RATE_TOL_KT_S,
                        "check_s": v1.TRIM_CHECK_S},
            "v2_changes": {"integral_limit_deg_s": V2_INTEGRAL_LIMIT_DEG_S, "gamma_tol_deg": V2_GAMMA_TOL_DEG,
                           "hdot_tol_mps": V2_HDOT_TOL_MPS, "trim_integral_sat_max": V2_TRIM_INTEGRAL_SAT_MAX},
            "acceptance": {"check_dh_tol_m": V2_CHECK_DH_TOL_M, "check_ps_tol_mps": V2_CHECK_PS_TOL_MPS},
            "cas_cap_kt": v1.CAS_CAP_KT, "cas_floor_kt": v1.CAS_FLOOR_KT, "perturb_elevator": PERTURB_ELEVATOR,
        },
        controller_gains={"roll": asdict(RollController()), "gamma": asdict(gamma_controller()),
                          "gamma_v1_default": asdict(GammaController())},
    )
    try:
        _run(spec, args, out_dir, manifest)
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def _run(spec, args, out_dir: Path, manifest: RunManifest) -> None:
    require_claimed_out_dir(out_dir)
    models: List[Dict[str, Any]] = []
    res: Dict[str, Any] = {"label": manifest.data["label"], "plant": spec.plant, "cells": [], "steps": [],
                           "sweeps": [], "regression": []}
    for alt in args.altitudes_m:
        if "trim" in args.parts:
            c = trim_cell(spec, alt, CELL_CAS_KT, out_dir, models)
            res["cells"].append(c)
            t = c["trim"]
            print(f"[trim {alt:g} m 200 kt] conv={t['converged']} th={t['throttle']:.4f} "
                  f"check dh={t.get('open_loop_check', {}).get('dh_m', float('nan')):+.2f} "
                  f"Ps={t.get('open_loop_check', {}).get('ps_mps', float('nan')):+.3f} "
                  f"pass={t.get('acceptance', {}).get('pass')}")
        if "steps" in args.parts:
            for th in STEP_THROTTLES:
                s = throttle_step(spec, alt, CELL_CAS_KT, th, out_dir, models)
                s["alt_m"] = alt
                res["steps"].append(s)
        if "sweeps" in args.parts:
            for name, c0, th, c1, mx in SWEEPS:
                sw = sweep(spec, alt, name, c0, th, c1, mx, out_dir, models)
                sw["alt_m"] = alt
                res["sweeps"].append(sw)
        if "regression" in args.parts:
            for cas in REGRESSION_CAS_KT:
                res["regression"].append(trim_cell(spec, alt, cas, out_dir, models))
    model = same_aircraft_model(models)
    manifest.update(aircraft_model=model)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    (out_dir / "summary.txt").write_text("\n".join(summary_lines(spec, model, manifest, res)) + "\n",
                                         encoding="utf-8")
    print(f"Wrote {out_dir / 'results.json'} and summary.txt")


_f = v1._f


def _trim_row(c) -> str:
    t = c["trim"]
    ol = t.get("open_loop_check", {})
    cv = t["convergence"]
    acc = t.get("acceptance", {})
    return " | ".join([
        f"{c['alt_m']:g}", f"{c['cas_kt']:g}", "yes" if t["converged"] else "NO", _f(t["trim_time_s"], "{:.1f}"),
        _f(t["throttle"], "{:.4f}"), _f(t["alpha_deg"]), _f(t["elevator_cmd"], "{:+.4f}"),
        _f(t["integral_deg_s"], "{:.2f}"), _f(cv["gamma_mean_deg"], "{:+.3f}"), _f(cv["hdot_mps"], "{:+.3f}"),
        _f(ol.get("dh_m"), "{:+.2f}"), _f(ol.get("ps_mps"), "{:+.3f}"), _f(ol.get("hdot_mps"), "{:+.3f}"),
        "PASS" if acc.get("pass") else "FAIL"]) + (f"  stopped: {t['stopped']}" if t.get("stopped") else "")


def summary_lines(spec, model, manifest, res) -> List[str]:
    L = [f"batch_a_trim_v2.py summary -- {manifest.data['started_at'][:10]} -- {res['label']}",
         f"plant={spec.plant} fuel_mode={spec.fuel_mode} gear_mode={spec.gear_mode}; v1 + GammaController "
         f"integral limit {V2_INTEGRAL_LIMIT_DEG_S:g} deg*s; trim converges on CAS and on |gamma| <= "
         f"{V2_GAMMA_TOL_DEG:g} deg, |hdot| <= {V2_HDOT_TOL_MPS:g} m/s, integral not at its limit; acceptance of "
         f"the 10 s open-loop check: |dh| <= {V2_CHECK_DH_TOL_M:g} m and |Ps| <= {V2_CHECK_PS_TOL_MPS:g} m/s",
         "", "--- 1. Trim at 200 kt + open-loop check ---",
         "alt_m | cas_kt | conv | trim_s | throttle | alpha_deg | elevator_cmd | integral | gamma_mean (last 5 s) | "
         "hdot (last 5 s) | check dh_m | check Ps | check hdot | acceptance"]
    L += [_trim_row(c) for c in res["cells"]]
    L += ["", "--- 2. Regression: trim + open-loop check at 340 / 500 kt ---", L[4]]
    L += [_trim_row(c) for c in res["regression"]]
    L += ["", "--- 3. Throttle steps from the 200 kt trim (12 s) ---",
          "alt_m | th_trim -> th | thrust0 -> thrust_end lbf | t63 | t90 s | Ps 0-2 | Ps 1-4 | Ps 8-12 | "
          "dh_m 0-12 | note"]
    for s in res["steps"]:
        if "skipped" in s:
            L.append(f"{s['alt_m']:g} | th {s['throttle']:.2f} | SKIPPED: {s['skipped']}")
            continue
        w = s["windows"]
        L.append(" | ".join([
            f"{s['alt_m']:g}", f"{s['trim_throttle']:.4f} -> {s['throttle']:.2f}",
            f"{s['thrust0_lbf']:.0f} -> {s['thrust_final_lbf']:.0f}", _f(s.get("thrust_t63_s"), "{:.2f}"),
            _f(s.get("thrust_t90_s"), "{:.2f}"), _f(w["0-2s"].get("ps_mps"), "{:+.2f}"),
            _f(w["1-4s"].get("ps_mps"), "{:+.2f}"), _f(w["8-12s"].get("ps_mps"), "{:+.2f}"),
            _f(s.get("dh_step_m"), "{:+.1f}"), s["stopped"] or ""]))
    L += ["", "--- 4. Sweeps: Ps [m/s] and dV/dt [m/s^2] per 20 kt CAS bin (first pass) ---"]
    for sw in res["sweeps"]:
        head = f"[{sw['alt_m']:g} m {sw['segment'].split('_', 2)[2]}] throttle {sw['throttle']:.2f}"
        if "skipped" in sw:
            L.append(head + f": SKIPPED {sw['skipped']}")
            continue
        L.append(head + f": reached={sw['reached_end']} in {sw['flown_s']:.1f} s, dh {sw['dh_total_m']:+.1f} m, "
                        f"gamma RMS {sw['gamma_rms_deg']:.3f} deg" + (f", stopped: {sw['stopped']}" if sw["stopped"] else ""))
        L.append("    bin_kt | Ps | dV/dt | gamma_mean | dh_m | integral-limit frac")
        for b in sw["bins"]:
            L.append(f"    {b['bin_kt'][0]:g}-{b['bin_kt'][1]:g} | {b['ps_mps']:+.2f} | {b['dv_dt_mps2']:+.3f} | "
                     f"{b['gamma_mean_deg']:+.3f} | {b['dh_m']:+.1f} | {b['integral_sat_frac']:.2f}")
        for label, band in sw["tas_bands"].items():
            L.append(f"    TAS band {label}: " + ("not crossed" if band is None else
                     f"dV/dt {band['dv_dt_mps2']:+.3f}, energy-corrected {band['energy_corrected_mps2']:+.3f} m/s^2, "
                     f"alt drift {band['alt_drift_m']:+.1f} m"))
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


if __name__ == "__main__":
    main()
