"""Single-aircraft flight-mechanics probe (physics measurement, NOT a
competition controller): how much true-airspeed change a JSBSim F-16
actually gets from holding a fixed flight-path angle (gamma) for 15 s near
transonic speed, vs. the no-drag "height change -> energy" estimate.

Plant and output (Freeze Gate C, 2026-10-09; ``tools/probe_plant.py``):
every run names them, there are no defaults --

  --plant host_exact      arena/host_plant.py ``HostPlant``, the 10/08 HOST's
                          build and step order: every new measurement;
  --plant official_fdm    the official jsbsimFdm.py ``JsbsimFdm`` that
                          arena/sim.py's ``DualSim`` drives, built as this
                          tool built it before 2026-10-09: reproduces old
                          results only (stdout, summary.txt and
                          run_manifest.json say "reproduce-legacy");
  --fuel-mode, --gear-mode  ``arena.config.FuelMode`` / ``GearMode``;
  --out DIR               a new (or empty) directory, relative to the
                          current directory, claimed exclusively by
                          ``probe_plant.prepare_out_dir``; an existing
                          non-empty one, or one inside a protected
                          historical results folder
                          (``probe_plant.PROTECTED_RESULT_DIRS``), is
                          refused, so no result is ever overwritten.
                          ``run_group`` and the rest write only into such a
                          claimed, still running directory.

Same aircraft ('f16': summary.txt names the f16.xml actually loaded and its
sha256), same sim frequency (60 Hz, ``arena.config.ArenaConfig.sim_hz``
default), same fcs command order (aileron/elevator/rudder/throttle), and
the same elevator pull-sign convention arena/agents/directions.py measured
(``ELEVATOR_PULL_SIGN``). One aircraft only (no second aircraft -- the task
only needs one).

Output: 5 per-run CSVs (10 Hz), ``summary.txt`` (ending with a "--- physics
---" block) and ``run_manifest.json``.

Reproduce the stored results (tests/test_measurement_tools.py pins both
against the tracked summaries):

  runs/energy-probe-2026-10-01/, runs/physics-fuel-gear-2026-10-05/energy_legacy/:
      --plant official_fdm --fuel-mode legacy_fdm --gear-mode legacy_fdm
  runs/physics-fuel-gear-2026-10-05/energy_host/ (remeasure.py MatchFdm):
      --plant official_fdm --fuel-mode host_full --gear-mode host_up

New measurement: ``.venv/Scripts/python.exe tools/energy_probe.py --plant
host_exact --fuel-mode host_full --gear-mode host_up --out runs/<new dir>``
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN  # noqa: E402
from tools.probe_plant import (  # noqa: E402
    PlantSpec, RunManifest, add_plant_arguments, aircraft_model, announce, build_probe_plant,
    physics_summary_lines, prepare_out_dir, require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
FT2M = 0.3048
G_MPS2 = 9.80665
SIM_HZ = 60  # arena/config.py ArenaConfig.sim_hz default (R20)
DT = 1.0 / SIM_HZ
LOG_HZ = 10
LOG_EVERY_N_TICKS = SIM_HZ // LOG_HZ  # 6

ORIGIN_LAT_DEG = 25.328313  # same origin arena/sim.py uses for side A
ORIGIN_LON_DEG = 121.216911
INIT_HEADING_DEG = 0.0  # "航向任意"
INIT_ALT_M = 3300.0
INIT_ALT_FT = INIT_ALT_M / FT2M
TARGET_TAS_MPS = 281.0

SETTLE_S = 5.0  # stabilize at gamma=0, wings level, before timing anything
RAMP_S = 3.0  # linear gamma-target ramp duration for a smooth transition
HOLD_S = 15.0  # the measured window, timed from when gamma first reaches target
GAMMA_TOL_DEG = 0.5
MAX_TRANSITION_S = 12.0  # safety cap so a non-converging run still terminates
MIN_TRANSITION_CHECK_S = 0.2  # ignore trivial "already there" at t=0 for ramped groups

# Same quadratic CAS(kts)-from-desired-TAS(m/s) calibration arena/sim.py's
# _tas_mps_to_cas_kts documents (re-declared here, not imported, since that
# name is private to arena.sim and this script only needs it as a cheap
# initial guess -- see calibrate_cas_kts() below, which then *measures* and
# refines it directly against a real plant instead of trusting the fit,
# since this probe's target TAS (281 m/s) sits 1 m/s past that fit's
# documented 200-280 m/s range). The fit describes the official_fdm IC
# order (ic/vc-kts written before the altitude) only.
_CAS_QUAD_A = -5.34697261e-04
_CAS_QUAD_B = 2.43384412e00
_CAS_QUAD_C = -2.61195836e00

# ISA troposphere, the same constants as arena/sim.py's _cas_kts_to_tas_mps
# (re-declared for the same reason as the fit above): the host_exact
# calibration's initial guess, see _isa_cas_kts_for_tas().
_MPS_PER_KT = 1.68781 * FT2M
_ISA_P0_PA = 101325.0
_ISA_T0_K = 288.15
_ISA_LAPSE_K_PER_M = 0.0065
_ISA_A0_MPS = 340.294
_ISA_R = 287.053
_ISA_G = 9.80665

CALIBRATION_METHOD_BY_PLANT = {
    "official_fdm": "secant refine of arena/sim.py's quadratic TAS->CAS fit",
    "host_exact": "ISA CAS at the probe altitude as the initial guess, then a two-point secant on the plant",
}


class CalibrationError(RuntimeError):
    """The ic/vc-kts calibration did not reach the target TAS."""


def _cas_kts_guess(tas_mps: float) -> float:
    return _CAS_QUAD_A * tas_mps * tas_mps + _CAS_QUAD_B * tas_mps + _CAS_QUAD_C


def _isa_cas_kts_for_tas(tas_mps: float, alt_ft: float) -> float:
    """ISA true -> calibrated airspeed (kt) at ``alt_ft``: the exact inverse
    of arena/sim.py's ``_cas_kts_to_tas_mps``, which matches JSBSim's IC
    solver when the altitude is written before ic/vc-kts -- the host_exact
    order."""
    h_m = alt_ft * FT2M
    t_k = _ISA_T0_K - _ISA_LAPSE_K_PER_M * h_m
    p_pa = _ISA_P0_PA * (t_k / _ISA_T0_K) ** (_ISA_G / (_ISA_LAPSE_K_PER_M * _ISA_R))
    a_mps = math.sqrt(1.4 * _ISA_R * t_k)
    mach = tas_mps / a_mps
    qc_pa = p_pa * ((1.0 + 0.2 * mach * mach) ** 3.5 - 1.0)
    vc_mps = _ISA_A0_MPS * math.sqrt(5.0 * ((qc_pa / _ISA_P0_PA + 1.0) ** (2.0 / 7.0) - 1.0))
    return vc_mps / _MPS_PER_KT


def _build_plant(spec: PlantSpec, cas_kts: float):
    """One plant at the probe's fixed init lat/lon/alt/heading."""
    return build_probe_plant(
        spec, lat_deg=ORIGIN_LAT_DEG, lon_deg=ORIGIN_LON_DEG, alt_ft=INIT_ALT_FT,
        psi_deg=INIT_HEADING_DEG, ic_v_kts=cas_kts, sim_hz=SIM_HZ,
    )


def _measure_actual_tas_mps(spec: PlantSpec, cas_kts: float) -> float:
    """Build a throwaway plant at the probe's fixed init lat/lon/alt/heading
    and return the resulting true airspeed (m/s) immediately after
    construction (both plants' build already runs one frame) -- same
    measurement style arena/sim.py's calibration note describes."""
    plant = _build_plant(spec, cas_kts)
    return plant.fdm["velocities/vt-fps"] * FT2M


def calibrate_cas_kts(spec: PlantSpec, target_tas_mps: float, tol_mps: float = 0.05, max_iters: int = 6,
                      measure: Optional[Callable[[float], float]] = None) -> Dict:
    """Find the ic/vc-kts value that makes the plant's actual TAS, right
    after it is built, land within ``tol_mps`` of ``target_tas_mps`` at this
    probe's fixed altitude/location. Every iterate is measured on a real
    plant (``measure``, default ``_measure_actual_tas_mps``); the returned
    cas_kts is always one that was measured, and no convergence within
    ``max_iters`` raises CalibrationError. Returns a log dict for
    summary.txt and run_manifest.json (so the calibration is auditable,
    not just trusted).

    official_fdm: the method of every run before 2026-10-09, step for step
    (so the old results reproduce, as far as tests/test_measurement_tools.py
    compares them): the quadratic fit's guess,
    every correction sized by that fit's slope at the target.
    host_exact: the fit describes the official IC order only; with the
    altitude written first, ic/vc-kts is the CAS at the altitude, so the
    initial guess is the ISA CAS for the target TAS and the iteration a
    two-point secant (its first step sized by the ISA slope)."""
    if measure is None:
        def measure(cas_kts: float) -> float:
            return _measure_actual_tas_mps(spec, cas_kts)

    method = CALIBRATION_METHOD_BY_PLANT[spec.plant]
    log: List[Dict] = []
    if spec.plant == "official_fdm":
        cas = _cas_kts_guess(target_tas_mps)
        # local derivative of the quadratic fit, d(CAS)/d(TAS) at target --
        # used only to size the correction step, not as the final answer.
        local_slope = 2.0 * _CAS_QUAD_A * target_tas_mps + _CAS_QUAD_B
        for i in range(max_iters):
            measured = measure(cas)
            err = target_tas_mps - measured
            log.append({"iter": i, "cas_kts": cas, "measured_tas_mps": measured, "error_mps": err})
            if abs(err) <= tol_mps:
                return {"method": method, "cas_kts": cas, "measured_tas_mps": measured, "iterations": log}
            cas = cas + err * local_slope
    else:
        cas = _isa_cas_kts_for_tas(target_tas_mps, INIT_ALT_FT)
        slope = _isa_cas_kts_for_tas(target_tas_mps + 0.5, INIT_ALT_FT) - _isa_cas_kts_for_tas(
            target_tas_mps - 0.5, INIT_ALT_FT)
        prev = None
        for i in range(max_iters):
            measured = measure(cas)
            err = target_tas_mps - measured
            log.append({"iter": i, "cas_kts": cas, "measured_tas_mps": measured, "error_mps": err})
            if abs(err) <= tol_mps:
                return {"method": method, "cas_kts": cas, "measured_tas_mps": measured, "iterations": log}
            if prev is not None and measured != prev[1]:
                secant = (cas - prev[0]) / (measured - prev[1])
                if secant > 0.0:  # TAS rises with CAS; keep the last good slope otherwise
                    slope = secant
            prev = (cas, measured)
            cas = cas + err * slope
    raise CalibrationError(
        f"{spec.plant}: no ic/vc-kts within {tol_mps} m/s of TAS {target_tas_mps} m/s after {max_iters} "
        f"measured iterations ({method}): {log}"
    )


# --------------------------------------------------------------------------
# Controllers
# --------------------------------------------------------------------------
@dataclass
class RollController:
    """Wings-level hold, P on roll angle + rate damping. Gains copied
    verbatim from arena/agents/bfm_v0.py's validated roll_kp/roll_kd (same
    aircraft, same sign convention via AILERON_ROLL_SIGN) rather than
    re-tuned from scratch."""

    kp: float = 1.0 / 90.0
    kd: float = 0.15

    def compute(self, phi_deg: float, p_radps: float) -> float:
        roll_error_deg = 0.0 - phi_deg
        cmd = AILERON_ROLL_SIGN * self.kp * roll_error_deg - self.kd * p_radps
        return max(-1.0, min(1.0, cmd))


@dataclass
class GammaController:
    """PD-with-rate-damping + small anti-windup integral on flight-path
    angle error, output elevator. Rate term uses pitch rate q (not a
    finite-differenced gamma derivative, which is noisy at 60 Hz) as the
    damping feedback -- same design pattern as RollController/bfm_v0's
    roll loop, just on the pitch axis.

    Gains were tuned empirically against this exact aircraft/flight
    condition: a first pass at kp=0.05/kd_q=0.6 limit-cycled (elevator
    chattering +/-1 every tick, q swinging +/-30 deg/s, gamma RMS error
    >3 deg even for the level/gamma=0 group) -- a 60 Hz discrete loop with
    that much rate gain on this aircraft's fast short-period pitch mode is
    past its stability margin. These lower gains plus a per-tick slew
    limit on the output (mimicking a finite actuator rate and killing any
    residual single-tick bang-bang) were re-measured to hold gamma cleanly;
    see runs/energy-probe-2026-10-01/summary.txt for the resulting g0
    (level) RMS error."""

    kp: float = 0.08
    ki: float = 0.015
    kd_q: float = 0.02
    integral_limit_deg_s: float = 8.0
    max_cmd_step_per_tick: float = 0.04
    integral: float = field(default=0.0, init=False)
    prev_cmd: float = field(default=0.0, init=False)

    def compute(self, gamma_err_deg: float, q_radps: float, dt: float) -> float:
        self.integral = max(-self.integral_limit_deg_s,
                             min(self.integral_limit_deg_s, self.integral + gamma_err_deg * dt))
        q_degps = math.degrees(q_radps)
        pull = self.kp * gamma_err_deg + self.ki * self.integral - self.kd_q * q_degps
        cmd = ELEVATOR_PULL_SIGN * pull
        cmd = max(-1.0, min(1.0, cmd))
        # Slew-rate limit: avoid single-tick bang-bang swings regardless of
        # instantaneous gain, same role a finite actuator rate would play.
        cmd = max(self.prev_cmd - self.max_cmd_step_per_tick,
                  min(self.prev_cmd + self.max_cmd_step_per_tick, cmd))
        self.prev_cmd = cmd
        return cmd


# --------------------------------------------------------------------------
# Per-tick state read
# --------------------------------------------------------------------------
def read_state(fdm) -> Dict:
    """``fdm`` is a plant from ``tools.probe_plant.build_probe_plant`` (any
    object whose ``.fdm`` is the jsbsim.FGFDMExec)."""
    vn = fdm.fdm["velocities/v-north-fps"] * FT2M
    ve = fdm.fdm["velocities/v-east-fps"] * FT2M
    vd = fdm.fdm["velocities/v-down-fps"] * FT2M
    gamma_deg = math.degrees(math.atan2(-vd, math.hypot(vn, ve)))
    try:
        thrust_lbf = fdm.fdm["propulsion/engine/thrust-lbs"]
    except Exception:
        thrust_lbf = float("nan")
    return {
        "h_m": fdm.fdm["position/h-sl-meters"],
        "vt_mps": fdm.fdm["velocities/vt-fps"] * FT2M,
        "mach": fdm.fdm["velocities/mach"],
        "gamma_deg": gamma_deg,
        "alpha_deg": fdm.fdm["aero/alpha-deg"],
        "phi_deg": fdm.fdm["attitude/phi-deg"],
        "p_radps": fdm.fdm["velocities/p-rad_sec"],
        "q_radps": fdm.fdm["velocities/q-rad_sec"],
        # The arena's internal G convention (~+1 level, more + while pulling):
        # the raw JSBSim property negated. The 10/08 HOST sends the raw value.
        "nz_g": -fdm.fdm["accelerations/n-pilot-z-norm"],
        "elevator_pos_deg": math.degrees(fdm.fdm["fcs/elevator-pos-rad"]),
        "thrust_lbf": thrust_lbf,
    }


# --------------------------------------------------------------------------
# One group run
# --------------------------------------------------------------------------
@dataclass
class GroupResult:
    label: str
    gamma_target_deg: float
    csv_path: Path
    stabilized_t_s: float
    stabilized_vt_mps: float
    stabilized_mach: float
    stabilized_h_m: float
    transition_time_s: float
    transition_timed_out: bool
    max_nz_g_transition: float
    hold_start_state: Dict
    hold_end_state: Dict
    hold_v0_mps: float
    hold_v0_mach: float
    hold_v_end_mps: float
    hold_v_end_mach: float
    delta_v_mps: float
    avg_accel_mps2: float
    delta_h_m: float
    delta_E_m: float
    gamma_rms_err_deg: float
    gamma_max_abs_err_deg: float
    gamma_sign_changes: int
    max_alpha_deg: float
    max_nz_g: float
    elevator_sat_frac_hold: float
    mach_max_process: float
    ideal_delta_v_mps: float
    delta_v_over_ideal_ratio: float
    mach_gt_095_ticks: int
    mach_gt_095_alpha_range: Optional[tuple]
    mach_gt_095_nz_range: Optional[tuple]
    aircraft_model: Dict  # the model file this group's plant loaded (probe_plant.aircraft_model)


def run_group(label: str, gamma_target_deg: float, cas_kts: float, *, spec: PlantSpec,
              out_dir: Path) -> GroupResult:
    """Fly one group and write ``<out_dir>/<label>.csv``. ``out_dir`` must
    be claimed by ``probe_plant.prepare_out_dir()`` in this process and
    still running: otherwise ``probe_plant.OutDirNotClaimedError`` before
    any plant is built or anything written."""
    require_claimed_out_dir(out_dir)
    plant = _build_plant(spec, cas_kts)
    model = aircraft_model(plant.fdm)

    roll_ctrl = RollController()
    gamma_ctrl = GammaController()

    csv_path = out_dir / f"{label}.csv"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow([
        "t_s", "phase", "gamma_target_deg", "h_m", "vt_mps", "mach", "gamma_deg", "alpha_deg",
        "nz_g", "elevator_cmd", "elevator_pos_deg", "aileron_cmd", "throttle_cmd", "thrust_lbf",
        "phi_deg", "p_radps", "q_radps",
    ])

    t = 0.0
    tick = 0

    def step_one(gamma_target: float, phase: str, log: bool) -> Dict:
        nonlocal t, tick
        pre = read_state(plant)
        aileron = roll_ctrl.compute(pre["phi_deg"], pre["p_radps"])
        elevator = gamma_ctrl.compute(gamma_target - pre["gamma_deg"], pre["q_radps"], DT)
        plant.step(aileron, elevator, 0.0, 1.0)
        t += DT
        tick += 1
        post = read_state(plant)
        post["elevator_cmd"] = elevator
        post["aileron_cmd"] = aileron
        if log and tick % LOG_EVERY_N_TICKS == 0:
            writer.writerow([
                round(t, 4), phase, gamma_target, post["h_m"], post["vt_mps"], post["mach"],
                post["gamma_deg"], post["alpha_deg"], post["nz_g"], elevator, post["elevator_pos_deg"],
                aileron, 1.0, post["thrust_lbf"], post["phi_deg"], post["p_radps"], post["q_radps"],
            ])
        return post

    # Phase 0: settle at gamma=0, wings level.
    last = None
    while t < SETTLE_S - 1e-9:
        last = step_one(0.0, "settle", log=True)
    stabilized = last
    stabilized_t = t

    # Phase 1: ramp gamma target 0 -> gamma_target_deg over RAMP_S, until
    # |gamma-target|<=GAMMA_TOL_DEG (or MAX_TRANSITION_S safety cap).
    transition_start_t = t
    max_nz_transition = abs(stabilized["nz_g"])
    max_alpha_transition = stabilized["alpha_deg"]
    mach_max_transition = stabilized["mach"]
    timed_out = False
    while True:
        elapsed = t - transition_start_t
        if gamma_target_deg == 0.0:
            gt = 0.0
        else:
            gt = gamma_target_deg * min(1.0, elapsed / RAMP_S) if elapsed > 0 else 0.0
        st = step_one(gt, "transition", log=True)
        max_nz_transition = max(max_nz_transition, abs(st["nz_g"]))
        max_alpha_transition = max(max_alpha_transition, st["alpha_deg"])
        mach_max_transition = max(mach_max_transition, st["mach"])
        elapsed = t - transition_start_t
        if abs(st["gamma_deg"] - gamma_target_deg) <= GAMMA_TOL_DEG and elapsed >= MIN_TRANSITION_CHECK_S:
            break
        if elapsed >= MAX_TRANSITION_S:
            timed_out = True
            break
    reached_t = t
    transition_time = reached_t - transition_start_t
    hold_start_state = st

    # Phase 2: hold exactly HOLD_S seconds at gamma_target_deg.
    hold_start_t = t
    err_sq_sum = 0.0
    n_hold = 0
    max_alpha_hold = hold_start_state["alpha_deg"]
    max_nz_hold = abs(hold_start_state["nz_g"])
    mach_max_hold = hold_start_state["mach"]
    max_abs_err = abs(hold_start_state["gamma_deg"] - gamma_target_deg)
    elev_sat_ticks = 0
    elev_ticks = 0
    sign_changes = 0
    prev_err_sign = None
    mach_gt_095_alphas: List[float] = []
    mach_gt_095_nzs: List[float] = []
    mach_gt_095_ticks = 0

    while t - hold_start_t < HOLD_S - 1e-9:
        st = step_one(gamma_target_deg, "hold", log=True)
        err = st["gamma_deg"] - gamma_target_deg
        err_sq_sum += err * err
        n_hold += 1
        max_abs_err = max(max_abs_err, abs(err))
        max_alpha_hold = max(max_alpha_hold, st["alpha_deg"])
        max_nz_hold = max(max_nz_hold, abs(st["nz_g"]))
        mach_max_hold = max(mach_max_hold, st["mach"])
        elev_ticks += 1
        if abs(st["elevator_cmd"]) >= 0.95:
            elev_sat_ticks += 1
        sign = 1 if err > 0.01 else (-1 if err < -0.01 else 0)
        if sign != 0:
            if prev_err_sign is not None and sign != prev_err_sign:
                sign_changes += 1
            prev_err_sign = sign
        if st["mach"] > 0.95:
            mach_gt_095_ticks += 1
            mach_gt_095_alphas.append(st["alpha_deg"])
            mach_gt_095_nzs.append(abs(st["nz_g"]))

    hold_end_state = st
    csv_file.close()

    gamma_rms = math.sqrt(err_sq_sum / n_hold) if n_hold else float("nan")
    v0 = hold_start_state["vt_mps"]
    v_end = hold_end_state["vt_mps"]
    delta_v = v_end - v0
    h0 = hold_start_state["h_m"]
    h_end = hold_end_state["h_m"]
    delta_h = h_end - h0
    E0 = h0 + v0 * v0 / (2.0 * G_MPS2)
    E_end = h_end + v_end * v_end / (2.0 * G_MPS2)
    ideal_v_sq = v0 * v0 - 2.0 * G_MPS2 * delta_h
    ideal_delta_v = (math.sqrt(ideal_v_sq) if ideal_v_sq >= 0 else -math.sqrt(-ideal_v_sq)) - v0
    ratio = delta_v / ideal_delta_v if abs(ideal_delta_v) > 1e-6 else float("nan")

    return GroupResult(
        label=label,
        gamma_target_deg=gamma_target_deg,
        csv_path=csv_path,
        stabilized_t_s=stabilized_t,
        stabilized_vt_mps=stabilized["vt_mps"],
        stabilized_mach=stabilized["mach"],
        stabilized_h_m=stabilized["h_m"],
        transition_time_s=transition_time,
        transition_timed_out=timed_out,
        max_nz_g_transition=max_nz_transition,
        hold_start_state=hold_start_state,
        hold_end_state=hold_end_state,
        hold_v0_mps=v0,
        hold_v0_mach=hold_start_state["mach"],
        hold_v_end_mps=v_end,
        hold_v_end_mach=hold_end_state["mach"],
        delta_v_mps=delta_v,
        avg_accel_mps2=delta_v / HOLD_S,
        delta_h_m=delta_h,
        delta_E_m=E_end - E0,
        gamma_rms_err_deg=gamma_rms,
        gamma_max_abs_err_deg=max_abs_err,
        gamma_sign_changes=sign_changes,
        max_alpha_deg=max(max_alpha_transition, max_alpha_hold),
        max_nz_g=max(max_nz_transition, max_nz_hold),
        elevator_sat_frac_hold=(elev_sat_ticks / elev_ticks if elev_ticks else float("nan")),
        mach_max_process=max(mach_max_transition, mach_max_hold),
        ideal_delta_v_mps=ideal_delta_v,
        delta_v_over_ideal_ratio=ratio,
        mach_gt_095_ticks=mach_gt_095_ticks,
        mach_gt_095_alpha_range=(
            (min(mach_gt_095_alphas), max(mach_gt_095_alphas)) if mach_gt_095_alphas else None
        ),
        mach_gt_095_nz_range=(
            (min(mach_gt_095_nzs), max(mach_gt_095_nzs)) if mach_gt_095_nzs else None
        ),
        aircraft_model=model,
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
GROUPS = [
    ("g0_level_0deg", 0.0),
    ("g1_dive_5deg", -5.0),
    ("g2_dive_10deg", -10.0),
    ("g3_climb_4p5deg", 4.5),
    ("g4_dive_15deg", -15.0),
]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="energy_probe.py", allow_abbrev=False,
        description="Single-aircraft energy probe: hold gamma 0/-5/-10/+4.5/-15 deg for 15 s at 3300 m, "
                    "281 m/s TAS, full throttle. Plant, fuel mode, gear mode and output directory are "
                    "required (Freeze Gate C).",
    )
    add_plant_arguments(ap)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    spec = spec_from_args(args)
    manifest = RunManifest(tool_file=__file__, argv=sys.argv[1:] if argv is None else argv, spec=spec,
                           sim_hz=SIM_HZ)
    out_dir = prepare_out_dir(args.out, manifest)
    announce("energy_probe", spec, out_dir)
    manifest.update(
        ic={
            "lat_deg": ORIGIN_LAT_DEG, "lon_deg": ORIGIN_LON_DEG, "alt_m": INIT_ALT_M, "alt_ft": INIT_ALT_FT,
            "psi_deg": INIT_HEADING_DEG, "target_tas_mps": TARGET_TAS_MPS,
            "ic_v_kts": None,  # set by the calibration
            "ic_v_kts_meaning": spec.physics(SIM_HZ)["ic_vc_kts"],
        },
        settings={
            "groups": [{"label": label, "gamma_target_deg": gamma} for label, gamma in GROUPS],
            "settle_s": SETTLE_S, "ramp_s": RAMP_S, "hold_s": HOLD_S, "gamma_tol_deg": GAMMA_TOL_DEG,
            "max_transition_s": MAX_TRANSITION_S, "min_transition_check_s": MIN_TRANSITION_CHECK_S,
            "log_hz": LOG_HZ, "throttle_cmd": 1.0, "rudder_cmd": 0.0,
        },
        calibration=None,
        controller_gains={"roll": asdict(RollController()), "gamma": asdict(GammaController())},
    )
    try:
        _run(spec, out_dir, manifest)
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def _run(spec: PlantSpec, out_dir: Path, manifest: RunManifest) -> None:
    require_claimed_out_dir(out_dir)  # writes the group CSVs and summary.txt
    calib = calibrate_cas_kts(spec, TARGET_TAS_MPS)
    cas_kts = calib["cas_kts"]
    manifest.update(calibration=calib, ic={**manifest.data["ic"], "ic_v_kts": cas_kts})

    results: List[GroupResult] = []
    for label, gamma_target in GROUPS:
        r = run_group(label, gamma_target, cas_kts, spec=spec, out_dir=out_dir)
        results.append(r)
        print(f"[{label}] gamma_target={gamma_target:+.1f} deg  "
              f"v0={r.hold_v0_mps:.2f} m/s (M{r.hold_v0_mach:.3f})  "
              f"v_end={r.hold_v_end_mps:.2f} m/s (M{r.hold_v_end_mach:.3f})  "
              f"dv={r.delta_v_mps:+.2f}  dh={r.delta_h_m:+.1f} m  "
              f"gamma_rms_err={r.gamma_rms_err_deg:.3f} deg")
    model = same_aircraft_model(r.aircraft_model for r in results)
    manifest.update(aircraft_model=model)

    level = next(r for r in results if r.gamma_target_deg == 0.0)

    lines: List[str] = []
    lines.append(f"energy_probe.py run summary -- {manifest.data['started_at'][:10]}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Aircraft: {model['name']} ({model['path']}, sha256 {model['sha256']}), sim_hz={SIM_HZ}")
    lines.append(f"Init: alt={INIT_ALT_M} m ({INIT_ALT_FT:.1f} ft), target TAS={TARGET_TAS_MPS} m/s, "
                 f"heading={INIT_HEADING_DEG} deg, lat/lon=({ORIGIN_LAT_DEG},{ORIGIN_LON_DEG})")
    lines.append("")
    lines.append(f"--- CAS(kts) calibration ({calib['method']}) ---")
    for it in calib["iterations"]:
        lines.append(f"  iter {it['iter']}: cas_kts={it['cas_kts']:.4f} -> measured TAS={it['measured_tas_mps']:.4f} m/s  "
                      f"(error={it['error_mps']:+.4f} m/s)")
    lines.append(f"  final cas_kts used for all 5 groups: {cas_kts:.4f} kts -> measured TAS {calib['measured_tas_mps']:.4f} m/s")
    lines.append("")
    lines.append("--- Per-group settle (5 s @ gamma=0 before timing starts) ---")
    for r in results:
        lines.append(f"  {r.label}: stabilized t={r.stabilized_t_s:.2f}s  "
                      f"v={r.stabilized_vt_mps:.2f} m/s (M{r.stabilized_mach:.3f})  h={r.stabilized_h_m:.1f} m")
    lines.append("")
    lines.append("--- Transition (0 deg -> target gamma, ramp {:.1f}s) ---".format(RAMP_S))
    for r in results:
        to_flag = " TIMED OUT" if r.transition_timed_out else ""
        lines.append(f"  {r.label}: transition_time={r.transition_time_s:.3f}s{to_flag}  "
                      f"max|nz| during transition={r.max_nz_g_transition:.3f} g")
    lines.append("")
    lines.append("--- 15 s hold-window report table ---")
    header = ("label | gamma_target_deg | v0_mps | M0 | v15_mps | M15 | delta_v_mps | avg_accel_mps2 | "
              "delta_h_m | delta_E_m | gamma_rms_deg | gamma_maxerr_deg | max_alpha_deg | max_nz_g | "
              "elev_sat_frac | mach_max | ideal_dv_mps | dv_over_ideal | net_gain_vs_level_mps | "
              "transition_s | total_time_s | v_at_total_time_mps")
    lines.append(header)
    for r in results:
        total_time = r.transition_time_s + HOLD_S
        net_gain = r.delta_v_mps - level.delta_v_mps
        lines.append(
            f"{r.label} | {r.gamma_target_deg:+.1f} | {r.hold_v0_mps:.3f} | {r.hold_v0_mach:.4f} | "
            f"{r.hold_v_end_mps:.3f} | {r.hold_v_end_mach:.4f} | {r.delta_v_mps:+.3f} | {r.avg_accel_mps2:+.4f} | "
            f"{r.delta_h_m:+.2f} | {r.delta_E_m:+.3f} | {r.gamma_rms_err_deg:.4f} | {r.gamma_max_abs_err_deg:.4f} | "
            f"{r.max_alpha_deg:.3f} | {r.max_nz_g:.3f} | {r.elevator_sat_frac_hold:.4f} | {r.mach_max_process:.4f} | "
            f"{r.ideal_delta_v_mps:+.3f} | {r.delta_v_over_ideal_ratio:.4f} | {net_gain:+.3f} | "
            f"{r.transition_time_s:.3f} | {total_time:.3f} | {r.hold_v_end_mps:.3f}"
        )
    lines.append("")
    lines.append("--- Anomaly checks (observed values + the fixed threshold used; no causal claims) ---")
    for r in results:
        lines.append(f"  {r.label}:")
        lines.append(f"    gamma tracking: RMS err={r.gamma_rms_err_deg:.4f} deg, max|err|={r.gamma_max_abs_err_deg:.4f} deg, "
                      f"sign changes in hold window={r.gamma_sign_changes} "
                      f"({'>10 -> possible oscillation' if r.gamma_sign_changes > 10 else 'below 10, no oscillation flag'})")
        lines.append(f"    transition: {'TIMED OUT after ' + f'{MAX_TRANSITION_S:.0f}s' if r.transition_timed_out else f'converged in {r.transition_time_s:.3f}s'}")
        lines.append(f"    elevator saturation (|cmd|>=0.95) fraction of hold window: {r.elevator_sat_frac_hold:.4f}"
                      + (" -- saturated AND gamma_rms>1.0deg simultaneously" if r.elevator_sat_frac_hold > 0.5 and r.gamma_rms_err_deg > 1.0 else ""))
        if r.mach_gt_095_ticks > 0:
            a_lo, a_hi = r.mach_gt_095_alpha_range
            n_lo, n_hi = r.mach_gt_095_nz_range
            lines.append(f"    ticks with Mach>0.95 in hold window: {r.mach_gt_095_ticks} "
                         f"(alpha range {a_lo:.3f}..{a_hi:.3f} deg, |nz| range {n_lo:.3f}..{n_hi:.3f} g)")
        else:
            lines.append(f"    ticks with Mach>0.95 in hold window: 0 (never reached M0.95 in this group's 15 s hold)")
        lines.append(f"    peak Mach reached (transition+hold): {r.mach_max_process:.4f}")
    lines.append("")
    lines.append("--- Acceptance check 2: level group (g0) gamma RMS < 0.5 deg AND |delta_h| < 50 m over 15 s ---")
    lines.append(f"  gamma_rms_err_deg = {level.gamma_rms_err_deg:.4f}  (threshold < 0.5) "
                 f"-> {'PASS' if level.gamma_rms_err_deg < 0.5 else 'FAIL'}")
    lines.append(f"  |delta_h_m| = {abs(level.delta_h_m):.3f}  (threshold < 50) "
                 f"-> {'PASS' if abs(level.delta_h_m) < 50.0 else 'FAIL'}")
    lines.append("")
    lines.append("--- Acceptance check 3 (sanity): dive groups' measured delta_v should not exceed the "
                 "no-drag/no-thrust ideal delta_v (exceeding it would indicate a measurement error) ---")
    for r in results:
        if r.gamma_target_deg < 0:
            exceeds = abs(r.delta_v_mps) > abs(r.ideal_delta_v_mps) and (r.delta_v_mps > 0) == (r.ideal_delta_v_mps > 0)
            lines.append(f"  {r.label}: measured delta_v={r.delta_v_mps:+.3f} m/s vs ideal (no-drag, no-thrust) "
                         f"delta_v={r.ideal_delta_v_mps:+.3f} m/s, ratio={r.delta_v_over_ideal_ratio:.4f} "
                         f"-> {'EXCEEDS ideal (NOTE: throttle=1.0 full afterburner the whole run adds energy this ideal formula excludes -- see note below)' if exceeds else 'within ideal bound'}")
    lines.append("  Note: 'ideal delta_v' here is pure height-change -> kinetic-energy conversion with NO drag "
                 "AND no thrust (matches the background estimate's method: 281 m/s / -500 m -> +17 m/s). This run "
                 "commands throttle=1.0 (full/afterburner) for the entire 20 s (ramp+hold), so thrust energy input "
                 "is NOT excluded from the measured delta_v the way it is excluded from this ideal baseline -- a "
                 "dive group's measured delta_v exceeding this particular ideal is therefore an expected outcome "
                 "of full-throttle flight, not necessarily a measurement bug; see g0 (level, delta_h~0) for the "
                 "thrust-only contribution at this flight condition.")
    lines.append("")
    lines.append(f"CSV files (10 Hz, {out_dir}):")
    for r in results:
        lines.append(f"  {r.csv_path.name}")
    lines.extend(physics_summary_lines(spec, model, SIM_HZ))

    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
