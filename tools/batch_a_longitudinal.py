"""Batch A controlled-plant measurement: longitudinal and energy (physics
measurement, NOT a competition controller).

One aircraft, wings level, flight-path angle held at 0 deg by the probe's
own pitch loop (``tools/energy_probe.py``'s ``GammaController`` and
``RollController``, imported unchanged). On a grid of altitude x CAS cells
(default 3249 / 4500 / 5905 m x 200 / 340 / 500 kt) it measures:

  trim        the throttle that holds the cell's CAS in level flight
              (throttle PI loop, then the found throttle held fixed for an
              open-loop check), with alpha, elevator, thrust, fuel flow;
  steps       from the trimmed state, the throttle stepped to each of
              0 / 0.25 / 0.5 / 0.75 / 1.0 and held STEP_S s: thrust
              response (t10/t63/t90 of the thrust change), N2, and the
              specific excess power Ps over fixed windows;
  sweeps      per altitude: from a trimmed 200 kt, throttle 1.0 (max AB)
              and 0.5 (MIL) up to CAS_SWEEP_TOP_KT; from a trimmed 500 kt,
              throttle 0 (idle) down to CAS_SWEEP_BOTTOM_KT. Ps and dV/dt
              per 20 kt CAS bin, and three TAS bands (240->250 m/s at full
              throttle, 250->240 and 240->230 m/s at idle) comparable with
              docs/physics-fuel-gear-impact-2026-10-05.md §3.2.

Ps = d(h + V^2/2g)/dt (V = TAS), the least-squares slope over the window:
it does not depend on how well the pitch loop holds the altitude, so it is
the primary result; dV/dt is reported next to it with the window's height
change and gamma RMS so the level-flight quality is visible.

Batch A's CAS ceiling is 500 kt (TASK-STATE.md, "Claude's 5 additions"
no. 4; 650 kt sits in the 52-61 kPa band where the old probe oscillated and
belongs to Batch D). Every segment stops the first tick the CAS exceeds
CAS_CAP_KT (500 kt + 1 % for trim noise) and records that it was capped;
no segment is flown beyond it.

Plant and output (Freeze Gate C; ``tools/probe_plant.py``): ``--plant``,
``--fuel-mode``, ``--gear-mode`` and ``--out`` are required, no defaults;
the run writes ``run_manifest.json``. New measurements:

  --plant host_exact --fuel-mode host_full --gear-mode host_up --out runs/<new dir>

``--plant official_fdm --fuel-mode host_full --gear-mode host_up`` builds
the 10-05 ``MatchFdm``/``DualSim`` aircraft, only to cross-check that the
10-05 data carry over (TASK-STATE.md addition 3); it is not a new
measurement. Every cell's ic/vc-kts is calibrated on the plant itself
until the built aircraft's ``velocities/vc-kts`` is within CAL_TOL_KT of
the cell's CAS, so both plants start at the same measured CAS even though
ic/vc-kts means different things on them.

Outputs: ``csv/<segment>.csv`` (10 Hz; gitignored), ``results.json`` (every
number in summary.txt and more), ``summary.txt``, ``run_manifest.json``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena.host_plant import HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG  # noqa: E402
from tools.energy_probe import GammaController, RollController  # noqa: E402
from tools.probe_plant import (  # noqa: E402
    HOST_SIM_HZ, PlantSpec, RunManifest, add_plant_arguments, aircraft_model, announce, build_probe_plant,
    physics_summary_lines, prepare_out_dir, require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
FT2M = 0.3048
G_MPS2 = 9.80665
PSF_TO_PA = 47.880258
SIM_HZ = HOST_SIM_HZ  # 60
DT = 1.0 / SIM_HZ
LOG_EVERY_N_TICKS = SIM_HZ // 10  # CSV at 10 Hz

LAT_DEG = HOST_P1_IC_LAT_DEG  # the 10/08 HOST's P1 ic position
LON_DEG = HOST_P1_IC_LON_DEG
PSI_DEG = 0.0

ALTITUDES_M: Tuple[float, ...] = (3249.0, 4500.0, 5905.0)
CELL_CAS_KT: Tuple[float, ...] = (200.0, 340.0, 500.0)
STEP_THROTTLES: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

CAS_LIMIT_KT = 500.0  # Batch A ceiling (TASK-STATE.md addition 4)
CAS_CAP_KT = CAS_LIMIT_KT * 1.01  # hard stop of every segment
CAS_FLOOR_KT = 150.0  # below this a segment stops too (low speed is Batch C)
CAS_SWEEP_TOP_KT = CAS_LIMIT_KT
CAS_SWEEP_BOTTOM_KT = 200.0

CAL_TOL_KT = 0.05
CAL_MAX_ITERS = 8

# Trim: throttle PI on CAS (kt) with gamma = 0 held by the pitch loop.
TRIM_KP_PER_KT = 0.02
TRIM_KI_PER_KT_S = 0.004
TRIM_TH0 = 0.4
TRIM_MAX_S = 150.0
TRIM_MIN_S = 20.0
TRIM_WINDOW_S = 5.0
TRIM_CAS_TOL_KT = 0.5
TRIM_CAS_RATE_TOL_KT_S = 0.05
TRIM_CHECK_S = 10.0

STEP_S = 12.0
STEP_PS_WINDOWS_S: Tuple[Tuple[float, float], ...] = ((0.0, 2.0), (1.0, 4.0), (8.0, 12.0))

SWEEPS: Tuple[Tuple[str, float, float, float, float], ...] = (
    # name, start CAS, throttle, end CAS, max seconds
    ("accel_maxab", 200.0, 1.0, CAS_SWEEP_TOP_KT, 180.0),
    ("accel_mil", 200.0, 0.5, CAS_SWEEP_TOP_KT, 300.0),
    ("decel_idle", 500.0, 0.0, CAS_SWEEP_BOTTOM_KT, 300.0),
)
SWEEP_BIN_KT = 20.0
# docs/physics-fuel-gear-impact-2026-10-05.md §3.2 (TAS m/s bands)
TAS_BANDS: Tuple[Tuple[str, str, float, float], ...] = (
    ("accel_maxab", "full 240->250", 240.0, 250.0),
    ("decel_idle", "idle 250->240", 250.0, 240.0),
    ("decel_idle", "idle 240->230", 240.0, 230.0),
)


# --------------------------------------------------------------------------
# Plant helpers
# --------------------------------------------------------------------------
# Sensitivity probe (--perturb-elevator): added to the elevator command on
# the first tick of every flight. HostPlant is bit-exact to the HOST on
# Windows only (on Linux the replay tests miss by 1e-13..1e-17, last bits);
# 1e-12 puts a difference of that size into the state within a second (the
# ic inputs cannot: JSBSim absorbs even a 1024-ULP change of ic/h-sl-ft or
# ic/vc-kts). A number that moves under it at its printed precision is
# platform-sensitive.
PERTURB_ELEVATOR = 0.0


def _build(spec: PlantSpec, alt_m: float, ic_v_kts: float):
    return build_probe_plant(spec, lat_deg=LAT_DEG, lon_deg=LON_DEG, alt_ft=alt_m / FT2M, psi_deg=PSI_DEG,
                             ic_v_kts=ic_v_kts, sim_hz=SIM_HZ)


def calibrate_ic(spec: PlantSpec, alt_m: float, cas_kt: float) -> Dict[str, Any]:
    """The ic/vc-kts whose built aircraft reads ``velocities/vc-kts`` within
    CAL_TOL_KT of ``cas_kt`` (secant, every iterate measured on a plant)."""
    log = []
    x, prev = cas_kt, None
    for i in range(CAL_MAX_ITERS):
        measured = _build(spec, alt_m, x).fdm["velocities/vc-kts"]
        err = cas_kt - measured
        log.append({"iter": i, "ic_v_kts": x, "measured_cas_kt": measured, "error_kt": err})
        if abs(err) <= CAL_TOL_KT:
            return {"ic_v_kts": x, "measured_cas_kt": measured, "iterations": log}
        slope = 1.0
        if prev is not None and measured != prev[1]:
            s = (x - prev[0]) / (measured - prev[1])
            if s > 0.0:
                slope = s
        prev = (x, measured)
        x = x + err * slope
    raise RuntimeError(f"no ic/vc-kts within {CAL_TOL_KT} kt of CAS {cas_kt} kt at {alt_m} m: {log}")


def read_state(plant) -> Dict[str, float]:
    f = plant.fdm
    vn, ve, vd = (f[f"velocities/v-{d}-fps"] * FT2M for d in ("north", "east", "down"))
    return {
        "h_m": f["position/h-sl-meters"],
        "tas_mps": f["velocities/vt-fps"] * FT2M,
        "cas_kt": f["velocities/vc-kts"],
        "mach": f["velocities/mach"],
        "qbar_pa": f["aero/qbar-psf"] * PSF_TO_PA,
        "gamma_deg": math.degrees(math.atan2(-vd, math.hypot(vn, ve))),
        "alpha_deg": f["aero/alpha-deg"],
        "theta_deg": f["attitude/theta-deg"],
        "phi_deg": f["attitude/phi-deg"],
        "p_radps": f["velocities/p-rad_sec"],
        "q_radps": f["velocities/q-rad_sec"],
        "nz_g": -f["accelerations/n-pilot-z-norm"],  # arena internal convention (+1 level)
        "elevator_pos_deg": math.degrees(f["fcs/elevator-pos-rad"]),
        "throttle_pos": f["fcs/throttle-pos-norm"],
        "thrust_lbf": f["propulsion/engine/thrust-lbs"],
        "n2_pct": f["propulsion/engine/n2"],
        "fuel_flow_pps": f["propulsion/engine/fuel-flow-rate-pps"],
        "weight_lb": f["inertia/weight-lbs"],
    }


CSV_COLUMNS = ("t_s", "throttle_cmd", "elevator_cmd", "aileron_cmd", "h_m", "tas_mps", "cas_kt", "mach",
               "qbar_pa", "gamma_deg", "alpha_deg", "theta_deg", "phi_deg", "nz_g", "elevator_pos_deg",
               "throttle_pos", "thrust_lbf", "n2_pct", "fuel_flow_pps", "weight_lb")


class Flight:
    """One plant flown level and wings level; every tick is kept in memory
    (``rows``) and every 6th written to the segment CSV."""

    def __init__(self, spec: PlantSpec, alt_m: float, ic_v_kts: float, csv_path: Path) -> None:
        require_claimed_out_dir(csv_path)
        self.plant = _build(spec, alt_m, ic_v_kts)
        self.model = aircraft_model(self.plant.fdm)
        self.roll = RollController()
        self.gamma = GammaController()
        self.t = 0.0
        self.tick = 0
        self.rows: List[Dict[str, float]] = []
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(csv_path, "x", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(CSV_COLUMNS)
        self.csv_path = csv_path

    def step(self, throttle: float) -> Dict[str, float]:
        pre = read_state(self.plant)
        aileron = self.roll.compute(pre["phi_deg"], pre["p_radps"])
        elevator = self.gamma.compute(0.0 - pre["gamma_deg"], pre["q_radps"], DT)
        if self.tick == 0:
            elevator += PERTURB_ELEVATOR
        self.plant.step(aileron, elevator, 0.0, throttle)
        self.t += DT
        self.tick += 1
        row = read_state(self.plant)
        row.update(t_s=self.t, throttle_cmd=throttle, elevator_cmd=elevator, aileron_cmd=aileron)
        self.rows.append(row)
        if self.tick % LOG_EVERY_N_TICKS == 0:
            self._csv.writerow([row[c] for c in CSV_COLUMNS])
        return row

    def close(self) -> None:
        self._file.close()


# --------------------------------------------------------------------------
# Window statistics
# --------------------------------------------------------------------------
def _slope(ts: Sequence[float], ys: Sequence[float]) -> float:
    n = len(ts)
    if n < 2:
        return float("nan")
    mt, my = sum(ts) / n, sum(ys) / n
    sxx = sum((t - mt) ** 2 for t in ts)
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / sxx if sxx > 0 else float("nan")


def window_stats(rows: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Ps, dV/dt and the level-flight quality over ``rows`` (one window)."""
    if len(rows) < 2:
        return {"n": len(rows)}
    ts = [r["t_s"] for r in rows]
    es = [r["h_m"] + r["tas_mps"] ** 2 / (2.0 * G_MPS2) for r in rows]
    return {
        "n": len(rows),
        "t0_s": ts[0], "t1_s": ts[-1],
        "ps_mps": _slope(ts, es),
        "dv_dt_mps2": _slope(ts, [r["tas_mps"] for r in rows]),
        "dcas_dt_kt_s": _slope(ts, [r["cas_kt"] for r in rows]),
        "cas_kt_start": rows[0]["cas_kt"], "cas_kt_end": rows[-1]["cas_kt"],
        "tas_mps_mean": sum(r["tas_mps"] for r in rows) / len(rows),
        "mach_mean": sum(r["mach"] for r in rows) / len(rows),
        "dh_m": rows[-1]["h_m"] - rows[0]["h_m"],
        "gamma_rms_deg": math.sqrt(sum(r["gamma_deg"] ** 2 for r in rows) / len(rows)),
        "thrust_lbf_mean": sum(r["thrust_lbf"] for r in rows) / len(rows),
        "alpha_deg_mean": sum(r["alpha_deg"] for r in rows) / len(rows),
        "nz_g_min": min(r["nz_g"] for r in rows), "nz_g_max": max(r["nz_g"] for r in rows),
        "weight_lb": rows[-1]["weight_lb"],
    }


def _rows_between(rows: Sequence[Dict[str, float]], t0: float, t1: float) -> List[Dict[str, float]]:
    return [r for r in rows if t0 - 1e-9 <= r["t_s"] <= t1 + 1e-9]


def _off_limits(row: Dict[str, float]) -> Optional[str]:
    if row["cas_kt"] > CAS_CAP_KT:
        return f"CAS {row['cas_kt']:.1f} kt > cap {CAS_CAP_KT:.0f} kt"
    if row["cas_kt"] < CAS_FLOOR_KT:
        return f"CAS {row['cas_kt']:.1f} kt < floor {CAS_FLOOR_KT:.0f} kt"
    return None


# --------------------------------------------------------------------------
# Trim
# --------------------------------------------------------------------------
def trim(flight: Flight, cas_kt: float) -> Dict[str, Any]:
    """Throttle PI on CAS until the last TRIM_WINDOW_S hold the CAS within
    TRIM_CAS_TOL_KT and its rate within TRIM_CAS_RATE_TOL_KT_S; then the
    window's mean throttle held fixed for TRIM_CHECK_S (open-loop check).
    Leaves ``flight`` at the end of the check."""
    integral = 0.0
    th = TRIM_TH0
    t_start = flight.t
    converged = False
    stop = None
    win_n = int(round(TRIM_WINDOW_S * SIM_HZ))
    while flight.t - t_start < TRIM_MAX_S:
        row = flight.rows[-1] if flight.rows else read_state(flight.plant)
        err = cas_kt - row["cas_kt"]
        integral = max(-200.0, min(200.0, integral + err * DT))
        th = max(0.0, min(1.0, TRIM_TH0 + TRIM_KP_PER_KT * err + TRIM_KI_PER_KT_S * integral))
        row = flight.step(th)
        stop = _off_limits(row)
        if stop:
            break
        if flight.t - t_start >= TRIM_MIN_S and len(flight.rows) >= win_n:
            w = flight.rows[-win_n:]
            ws = window_stats(w)
            if (max(abs(r["cas_kt"] - cas_kt) for r in w) <= TRIM_CAS_TOL_KT
                    and abs(ws["dcas_dt_kt_s"]) <= TRIM_CAS_RATE_TOL_KT_S):
                converged = True
                break
    w = flight.rows[-win_n:]
    th_trim = sum(r["throttle_cmd"] for r in w) / len(w)
    closed = window_stats(w)
    result: Dict[str, Any] = {
        "cas_target_kt": cas_kt, "converged": converged, "stopped": stop,
        "trim_time_s": flight.t - t_start, "throttle": th_trim,
        "throttle_saturated": th_trim >= 0.999 or th_trim <= 0.001,
        "closed_loop_window": closed,
        "alpha_deg": closed.get("alpha_deg_mean"),
        "theta_deg": sum(r["theta_deg"] for r in w) / len(w),
        "elevator_pos_deg": sum(r["elevator_pos_deg"] for r in w) / len(w),
        "thrust_lbf": closed.get("thrust_lbf_mean"),
        "fuel_flow_pps": sum(r["fuel_flow_pps"] for r in w) / len(w),
        "n2_pct": sum(r["n2_pct"] for r in w) / len(w),
        "mach": closed.get("mach_mean"), "tas_mps": closed.get("tas_mps_mean"),
        "qbar_pa": sum(r["qbar_pa"] for r in w) / len(w),
        "weight_lb": closed.get("weight_lb"),
    }
    if stop is None:
        n0 = len(flight.rows)
        for _ in range(int(round(TRIM_CHECK_S * SIM_HZ))):
            stop = _off_limits(flight.step(th_trim))
            if stop:
                break
        result["open_loop_check"] = window_stats(flight.rows[n0:])
        result["open_loop_stopped"] = stop
    return result


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def _crossing_time(rows, t0, y0, y1, frac) -> Optional[float]:
    level = y0 + frac * (y1 - y0)
    rising = y1 > y0
    for r in rows:
        if (r["thrust_lbf"] >= level) if rising else (r["thrust_lbf"] <= level):
            return r["t_s"] - t0
    return None


def throttle_step(spec, alt_m, cas_kt, ic, throttle, out_dir) -> Dict[str, Any]:
    name = f"step_{int(alt_m)}m_{int(cas_kt)}kt_th{throttle:.2f}"
    fl = Flight(spec, alt_m, ic["ic_v_kts"], out_dir / "csv" / f"{name}.csv")
    try:
        tr = trim(fl, cas_kt)
        res: Dict[str, Any] = {"segment": name, "throttle": throttle, "trim_throttle": tr["throttle"],
                               "trim_converged": tr["converged"], "model": fl.model}
        if tr.get("stopped") or tr.get("open_loop_stopped"):
            res["skipped"] = f"trim left the Batch A envelope: {tr.get('stopped') or tr.get('open_loop_stopped')}"
            return res
        t0 = fl.t
        thrust0 = fl.rows[-1]["thrust_lbf"]
        n0 = len(fl.rows)
        stop = None
        for _ in range(int(round(STEP_S * SIM_HZ))):
            stop = _off_limits(fl.step(throttle))
            if stop:
                break
        rows = fl.rows[n0:]
        thrust_f = sum(r["thrust_lbf"] for r in rows[-SIM_HZ:]) / min(len(rows), SIM_HZ)
        res.update(stopped=stop, flown_s=fl.t - t0, thrust0_lbf=thrust0, thrust_final_lbf=thrust_f,
                   n2_final_pct=rows[-1]["n2_pct"], fuel_flow_final_pps=rows[-1]["fuel_flow_pps"],
                   dh_step_m=rows[-1]["h_m"] - rows[0]["h_m"], cas_final_kt=rows[-1]["cas_kt"])
        if abs(thrust_f - thrust0) > 50.0:
            for frac in (0.1, 0.63, 0.9):
                res[f"thrust_t{int(frac * 100)}_s"] = _crossing_time(rows, t0, thrust0, thrust_f, frac)
        res["windows"] = {f"{a:g}-{b:g}s": window_stats(_rows_between(rows, t0 + a + DT, t0 + b))
                          for a, b in STEP_PS_WINDOWS_S}
        return res
    finally:
        fl.close()


def sweep(spec, alt_m, name, cas_start, throttle, cas_end, max_s, ic, out_dir) -> Dict[str, Any]:
    seg = f"sweep_{int(alt_m)}m_{name}"
    fl = Flight(spec, alt_m, ic["ic_v_kts"], out_dir / "csv" / f"{seg}.csv")
    try:
        tr = trim(fl, cas_start)
        res: Dict[str, Any] = {"segment": seg, "throttle": throttle, "cas_start_kt": cas_start,
                               "cas_end_target_kt": cas_end, "trim_throttle": tr["throttle"],
                               "trim_converged": tr["converged"], "model": fl.model}
        if tr.get("stopped") or tr.get("open_loop_stopped"):
            res["skipped"] = f"trim left the Batch A envelope: {tr.get('stopped') or tr.get('open_loop_stopped')}"
            return res
        rising = cas_end > cas_start
        t0, n0 = fl.t, len(fl.rows)
        stop, reached = None, False
        while fl.t - t0 < max_s:
            row = fl.step(throttle)
            if (row["cas_kt"] >= cas_end) if rising else (row["cas_kt"] <= cas_end):
                reached = True
                break
            stop = _off_limits(row)
            if stop:
                break
        rows = fl.rows[n0:]
        res.update(stopped=stop, reached_end=reached, flown_s=fl.t - t0, cas_final_kt=rows[-1]["cas_kt"],
                   dh_total_m=rows[-1]["h_m"] - rows[0]["h_m"],
                   gamma_rms_deg=window_stats(rows)["gamma_rms_deg"])
        bins = []
        lo = cas_start if rising else cas_end
        hi = cas_end if rising else cas_start
        edge = lo
        while edge < hi - 1e-9:
            b0, b1 = edge, min(edge + SWEEP_BIN_KT, hi)
            sel = [r for r in rows if b0 <= r["cas_kt"] < b1]
            # first contiguous pass through the bin only
            if sel:
                i0 = rows.index(sel[0])
                run = []
                for r in rows[i0:]:
                    if b0 <= r["cas_kt"] < b1:
                        run.append(r)
                    else:
                        break
                if len(run) >= 6:
                    st = window_stats(run)
                    st.update(bin_kt=[b0, b1])
                    bins.append(st)
            edge = b1
        res["bins"] = bins
        res["tas_bands"] = {}
        for band_sweep, label, v_from, v_to in TAS_BANDS:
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
            ea = a["h_m"] * G_MPS2 + 0.5 * a["tas_mps"] ** 2
            eb = b["h_m"] * G_MPS2 + 0.5 * b["tas_mps"] ** 2
            res["tas_bands"][label] = {
                "dt_s": dt, "dv_dt_mps2": (b["tas_mps"] - a["tas_mps"]) / dt,
                "energy_corrected_mps2": (eb - ea) / (0.5 * (a["tas_mps"] + b["tas_mps"]) * dt),
                "alt_drift_m": b["h_m"] - a["h_m"], "cas_kt_from": a["cas_kt"], "weight_lb": a["weight_lb"],
            }
        return res
    finally:
        fl.close()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="batch_a_longitudinal.py", allow_abbrev=False,
        description="Batch A controlled-plant measurement (longitudinal and energy): trim, throttle steps and "
                    "speed sweeps on an altitude x CAS grid, CAS capped at 500 kt. Plant, fuel mode, gear "
                    "mode and output directory are required (Freeze Gate C).",
    )
    add_plant_arguments(ap)
    ap.add_argument("--altitudes-m", type=float, nargs="+", default=list(ALTITUDES_M))
    ap.add_argument("--cas-kt", type=float, nargs="+", default=list(CELL_CAS_KT))
    ap.add_argument("--perturb-elevator", type=float, default=0.0,
                    help="sensitivity probe: added to the first tick's elevator command of every flight "
                         "(|x| <= 1e-6; 0 = none)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if any(c > CAS_LIMIT_KT or c < CAS_SWEEP_BOTTOM_KT for c in args.cas_kt):
        ap.error(f"--cas-kt must be within [{CAS_SWEEP_BOTTOM_KT:g}, {CAS_LIMIT_KT:g}] kt (Batch A)")
    if any(not 50.0 <= a <= 12000.0 for a in args.altitudes_m):
        ap.error("--altitudes-m must be within [50, 12000] m")
    if len(args.altitudes_m) * len(args.cas_kt) > 30:
        ap.error("grid larger than 30 cells: expand in stages (TASK-STATE.md)")
    if not abs(args.perturb_elevator) <= 1e-6:
        ap.error("--perturb-elevator must be within [-1e-6, 1e-6]")
    global PERTURB_ELEVATOR
    PERTURB_ELEVATOR = args.perturb_elevator
    spec = spec_from_args(args)
    manifest = RunManifest(tool_file=__file__, argv=sys.argv[1:] if argv is None else argv, spec=spec,
                           sim_hz=SIM_HZ)
    out_dir = prepare_out_dir(args.out, manifest)
    announce("batch_a_longitudinal", spec, out_dir)
    manifest.update(
        ic={"lat_deg": LAT_DEG, "lon_deg": LON_DEG, "psi_deg": PSI_DEG,
            "ic_v_kts_meaning": spec.physics(SIM_HZ)["ic_vc_kts"],
            "calibration": f"secant on the plant until velocities/vc-kts is within {CAL_TOL_KT} kt of the CAS"},
        settings={
            "altitudes_m": args.altitudes_m, "cell_cas_kt": args.cas_kt, "step_throttles": STEP_THROTTLES,
            "cas_limit_kt": CAS_LIMIT_KT, "cas_cap_kt": CAS_CAP_KT, "cas_floor_kt": CAS_FLOOR_KT,
            "trim": {"kp_per_kt": TRIM_KP_PER_KT, "ki_per_kt_s": TRIM_KI_PER_KT_S, "th0": TRIM_TH0,
                     "max_s": TRIM_MAX_S, "min_s": TRIM_MIN_S, "window_s": TRIM_WINDOW_S,
                     "cas_tol_kt": TRIM_CAS_TOL_KT, "cas_rate_tol_kt_s": TRIM_CAS_RATE_TOL_KT_S,
                     "check_s": TRIM_CHECK_S},
            "step_s": STEP_S, "step_ps_windows_s": STEP_PS_WINDOWS_S,
            "sweeps": [dict(zip(("name", "cas_start_kt", "throttle", "cas_end_kt", "max_s"), s)) for s in SWEEPS],
            "sweep_bin_kt": SWEEP_BIN_KT, "tas_bands": TAS_BANDS, "csv_hz": SIM_HZ // LOG_EVERY_N_TICKS,
            "rudder_cmd": 0.0, "gamma_target_deg": 0.0, "perturb_elevator": PERTURB_ELEVATOR,
            "platform": sys.platform,
        },
        controller_gains={"roll": asdict(RollController()), "gamma": asdict(GammaController())},
    )
    try:
        _run(spec, args, out_dir, manifest)
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def _f(x, fmt="{:.3f}") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def _run(spec: PlantSpec, args, out_dir: Path, manifest: RunManifest) -> None:
    require_claimed_out_dir(out_dir)
    models = []
    cal: Dict[str, Any] = {}
    cells: List[Dict[str, Any]] = []
    sweeps: List[Dict[str, Any]] = []

    def ic_for(alt, cas):
        key = f"{alt:g}m_{cas:g}kt"
        if key not in cal:
            cal[key] = calibrate_ic(spec, alt, cas)
        return cal[key]

    for alt in args.altitudes_m:
        for cas in args.cas_kt:
            ic = ic_for(alt, cas)
            fl = Flight(spec, alt, ic["ic_v_kts"], out_dir / "csv" / f"trim_{int(alt)}m_{int(cas)}kt.csv")
            try:
                tr = trim(fl, cas)
            finally:
                fl.close()
            models.append(fl.model)
            steps = [throttle_step(spec, alt, cas, ic, th, out_dir) for th in STEP_THROTTLES]
            models.extend(s["model"] for s in steps)
            cells.append({"alt_m": alt, "cas_kt": cas, "ic": ic, "trim": tr,
                          "steps": [{k: v for k, v in s.items() if k != "model"} for s in steps]})
            print(f"[cell {alt:g} m {cas:g} kt] trim throttle={tr['throttle']:.4f} converged={tr['converged']} "
                  f"alpha={_f(tr['alpha_deg'])} thrust={_f(tr['thrust_lbf'], '{:.0f}')}")
        for name, c0, th, c1, max_s in SWEEPS:
            sw = sweep(spec, alt, name, c0, th, c1, max_s, ic_for(alt, c0), out_dir)
            models.append(sw.pop("model"))
            sw["alt_m"] = alt
            sweeps.append(sw)
            print(f"[sweep {alt:g} m {name}] reached={sw.get('reached_end')} flown={_f(sw.get('flown_s'), '{:.1f}')} s "
                  f"stopped={sw.get('stopped')}")
    model = same_aircraft_model(models)
    manifest.update(aircraft_model=model)
    results = {"plant": spec.plant, "fuel_mode": spec.fuel_mode, "gear_mode": spec.gear_mode,
               "calibration": cal, "cells": cells, "sweeps": sweeps}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n", encoding="utf-8")
    (out_dir / "summary.txt").write_text("\n".join(summary_lines(spec, model, manifest, cells, sweeps)) + "\n",
                                         encoding="utf-8")
    print(f"Wrote {out_dir / 'results.json'} and summary.txt")


def summary_lines(spec, model, manifest, cells, sweeps) -> List[str]:
    L = [f"batch_a_longitudinal.py summary -- {manifest.data['started_at'][:10]}",
         f"plant={spec.plant} fuel_mode={spec.fuel_mode} gear_mode={spec.gear_mode}; level flight (gamma 0) "
         f"wings level; Ps = d(h + V^2/2g)/dt [m/s]; CAS cap {CAS_CAP_KT:.0f} kt",
         "",
         "--- 1. Level trim (throttle PI on CAS, then the throttle held fixed 10 s) ---",
         "alt_m | cas_kt | conv | trim_s | throttle | alpha_deg | theta_deg | elev_deg | thrust_lbf | "
         "fuel_pps | n2_pct | mach | qbar_kPa | check_Ps | check_dCAS_kt_s | check_dh_m"]
    for c in cells:
        t = c["trim"]
        ol = t.get("open_loop_check", {})
        L.append(" | ".join([
            f"{c['alt_m']:g}", f"{c['cas_kt']:g}", "yes" if t["converged"] else "NO", _f(t["trim_time_s"], "{:.1f}"),
            _f(t["throttle"], "{:.4f}"), _f(t["alpha_deg"]), _f(t["theta_deg"]), _f(t["elevator_pos_deg"]),
            _f(t["thrust_lbf"], "{:.0f}"), _f(t["fuel_flow_pps"]), _f(t["n2_pct"], "{:.1f}"), _f(t["mach"], "{:.4f}"),
            _f(t["qbar_pa"] / 1000.0, "{:.2f}"), _f(ol.get("ps_mps")), _f(ol.get("dcas_dt_kt_s"), "{:.4f}"),
            _f(ol.get("dh_m"), "{:.2f}")]) + (f"  stopped: {t['stopped']}" if t.get("stopped") else ""))
    L += ["", "--- 2. Throttle steps from trim (12 s; Ps windows after the step) ---",
          "alt_m | cas_kt | th_trim -> th | thrust0 -> thrust_end lbf | t10 | t63 | t90 s | Ps 0-2 | Ps 1-4 | "
          "Ps 8-12 | dCAS/dt 1-4 kt/s | dh_m 0-12 | flown_s | note"]
    for c in cells:
        for s in c["steps"]:
            if "skipped" in s:
                L.append(f"{c['alt_m']:g} | {c['cas_kt']:g} | th {s['throttle']:.2f} | SKIPPED: {s['skipped']}")
                continue
            w = s["windows"]
            L.append(" | ".join([
                f"{c['alt_m']:g}", f"{c['cas_kt']:g}", f"{s['trim_throttle']:.3f} -> {s['throttle']:.2f}",
                f"{s['thrust0_lbf']:.0f} -> {s['thrust_final_lbf']:.0f}",
                _f(s.get("thrust_t10_s"), "{:.2f}"), _f(s.get("thrust_t63_s"), "{:.2f}"),
                _f(s.get("thrust_t90_s"), "{:.2f}"),
                _f(w["0-2s"].get("ps_mps"), "{:+.2f}"), _f(w["1-4s"].get("ps_mps"), "{:+.2f}"),
                _f(w["8-12s"].get("ps_mps"), "{:+.2f}"), _f(w["1-4s"].get("dcas_dt_kt_s"), "{:+.2f}"),
                _f(s.get("dh_step_m"), "{:+.1f}"),
                _f(s["flown_s"], "{:.2f}"), s["stopped"] or ""]))
    L += ["", "--- 3. Speed sweeps: Ps [m/s] and dV/dt [m/s^2] per 20 kt CAS bin (first pass) ---"]
    for sw in sweeps:
        head = (f"[{sw['alt_m']:g} m {sw['segment'].split('_', 2)[2]}] throttle {sw['throttle']:.2f}, "
                f"{sw['cas_start_kt']:g} -> {sw['cas_end_target_kt']:g} kt")
        if "skipped" in sw:
            L.append(head + f": SKIPPED {sw['skipped']}")
            continue
        L.append(head + f": reached={sw['reached_end']} in {sw['flown_s']:.1f} s, final CAS {sw['cas_final_kt']:.1f}"
                        f", dh {sw['dh_total_m']:+.1f} m, gamma RMS {sw['gamma_rms_deg']:.3f} deg"
                        + (f", stopped: {sw['stopped']}" if sw["stopped"] else ""))
        L.append("    bin_kt | Ps | dV/dt | mach | dh_m | gamma_rms | nz range")
        for b in sw["bins"]:
            L.append(f"    {b['bin_kt'][0]:g}-{b['bin_kt'][1]:g} | {b['ps_mps']:+.2f} | {b['dv_dt_mps2']:+.3f} | "
                     f"{b['mach_mean']:.3f} | {b['dh_m']:+.1f} | {b['gamma_rms_deg']:.3f} | "
                     f"{b['nz_g_min']:.2f}..{b['nz_g_max']:.2f}")
        for label, band in sw["tas_bands"].items():
            if band is None:
                L.append(f"    TAS band {label}: not crossed")
            else:
                L.append(f"    TAS band {label} m/s: dV/dt {band['dv_dt_mps2']:+.3f}, energy-corrected "
                         f"{band['energy_corrected_mps2']:+.3f} m/s^2 over {band['dt_s']:.2f} s, alt drift "
                         f"{band['alt_drift_m']:+.1f} m, weight {band['weight_lb']:.0f} lb")
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


if __name__ == "__main__":
    main()
