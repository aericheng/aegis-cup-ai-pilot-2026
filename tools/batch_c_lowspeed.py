"""Batch C controlled-plant measurement: low speed and ground safety
(physics measurement, NOT a competition controller; nothing here changes
or tunes SafetyWrapper -- its floor_m 600, ground_pull_g 8, min_speed_kt
180 are only the reference points the experiments are placed around).

Adaptive grids (bisection / stop-on-limit), never a Cartesian sweep:

  C1 minimum level speed   per altitude (600 / 3249 / 5905 m): bisection on
                           the lowest CAS from which wings-level, flight-path-0
                           flight holds for C1_HOLD_S without losing more than
                           C1_MAX_SINK_M at max AB (throttle 1.0) and at MIL
                           (0.5) -- accelerating counts, and so does reaching
                           the CAS cap while level; and an idle
                           deceleration from 220 kt with the same hold,
                           recording where the alpha limit is reached and
                           where the flight path can no longer be held
                           (stall onset);
  C1 roll authority        full-aileron step at the max-AB minimum speed
                           and +10 / +20 / +40 kt: peak roll rate, time to
                           30 deg bank, departure flags;
  C2 pull-up altitude loss from level flight at 4500 m, a 0 g push-over to a
                           dive angle, then full aft stick (wings held
                           level): altitude lost until the flight path is
                           back to 0. Entry CAS 250 / 350 / 450 kt x throttle
                           1.0 / 0, dive angles -15, -30, -45, -60 deg taken
                           in order and stopped at the first that hits the
                           CAS cap; plus 90 / 180 deg bank at 350 kt, -30 deg
                           (roll wings level and pull together);
  C3 600 m floor           the same push-over and dive, started high enough
                           (the push-over's altitude cost measured first from
                           4500 m, plus C3_HOLD_MARGIN_M) that the dive is
                           held only briefly before the 600 m floor; then full
                           aft stick: bisection on the dive angle for the
                           boundary where the lowest altitude is 50 m (the
                           crash altitude), per entry CAS and throttle;
  C3b 50 m neighbourhood   at the steepest C3 dive testable within the CAS
                           cap, bisection on the pull altitude for a lowest
                           altitude of 50 m: the minimum pull altitude, with
                           a flown recovery just above and a crash just
                           below it.

Every segment stops early (and says so) above CAS 505 kt (Batch A/B cap;
high-q is Batch D) or |nz| > 12 g or below 0 m. Altitudes are
position/h-sl-meters; the terrain under the HOST P1 position is checked to
be sea level (h-agl == h-sl) and recorded.

Plant and output (Freeze Gate C): --plant, --fuel-mode, --gear-mode, --out
required; run_manifest.json. Platform (freeze manifest "平台範圍"): a Linux
run is a cross-platform replication, not the canonical record; check it
with --perturb-elevator 1e-12.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN  # noqa: E402
from tools import batch_a_longitudinal as ba  # noqa: E402
from tools import batch_b_handling as bb  # noqa: E402
from tools.probe_plant import (  # noqa: E402
    RunManifest, add_plant_arguments, announce, file_sha256, physics_summary_lines, prepare_out_dir,
    require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

SIM_HZ = ba.SIM_HZ
DT = ba.DT
FT2M = ba.FT2M

# SafetyWrapper reference points (arena/agents/safety.py SafetyConfig; read, never changed)
SAFETY_FLOOR_M = 600.0
CRASH_ALT_M = 50.0  # referee crash altitude (arena/config.py crash_alt_m; HOST: first tick below 50 m)

C1_ALTITUDES_M: Tuple[float, ...] = (600.0, 3249.0, 5905.0)
C1_THROTTLES: Tuple[float, ...] = (1.0, 0.5)
C1_LO_KT, C1_HI_KT, C1_TOL_KT = 90.0, 240.0, 2.0
C1_HOLD_S = 10.0
C1_MAX_SINK_M = 30.0
C1_DECEL_START_KT = 220.0
C1_DECEL_MAX_S = 120.0
C1_ROLL_OFFSETS_KT: Tuple[float, ...] = (0.0, 10.0, 20.0, 40.0)

C2_START_ALT_M = 4500.0
C2_ENTRY_CAS_KT: Tuple[float, ...] = (250.0, 350.0, 450.0)
C2_THROTTLES: Tuple[float, ...] = (1.0, 0.0)
C2_DIVES_DEG: Tuple[float, ...] = (-15.0, -30.0, -45.0, -60.0)
C2_BANKED: Tuple[Tuple[float, float, float, float], ...] = ((350.0, 0.0, -30.0, 90.0), (350.0, 0.0, -30.0, 180.0))

C3_HOLD_MARGIN_M = 60.0  # dive held for about this much height before the 600 m floor
C3_ENTRY_CAS_KT: Tuple[float, ...] = (250.0, 350.0, 450.0)
C3_THROTTLES: Tuple[float, ...] = (1.0, 0.0)
C3_DIVE_LO_DEG, C3_DIVE_HI_DEG, C3_DIVE_TOL_DEG = -5.0, -80.0, 0.5

PUSH_NZ_G = 0.0
PULL_MAX_S = 30.0
NZ_ABORT_G = 12.0
CAS_CAP_KT = ba.CAS_CAP_KT
DEPART_BETA_DEG = 5.0
DEPART_P_DEGPS = 60.0

PERTURB_ELEVATOR = 0.0


def _abort(row) -> Optional[str]:
    if row["cas_kt"] > CAS_CAP_KT:
        return f"CAS {row['cas_kt']:.1f} kt > cap {CAS_CAP_KT:.0f} kt"
    if abs(row["nz_g"]) > NZ_ABORT_G:
        return f"|nz| {row['nz_g']:.2f} g > {NZ_ABORT_G:g} g"
    if row["h_m"] < 0.0:
        return "below 0 m"
    return None


class Flight(bb.HFlight):
    """bb.HFlight with this tool's perturbation."""

    def raw(self, aileron, elevator, rudder, throttle):
        if self.tick == 0:
            elevator += PERTURB_ELEVATOR - bb.PERTURB_ELEVATOR  # bb adds its own (0 here)
        return super().raw(aileron, elevator, rudder, throttle)


_MODELS: List[Dict[str, Any]] = []


def _flight(spec, alt_m, cas_kt, out_dir, name) -> Tuple[Flight, Dict[str, Any]]:
    ic = ba.calibrate_ic(spec, alt_m, cas_kt)
    fl = Flight(spec, alt_m, ic["ic_v_kts"], out_dir / "csv" / f"{name}.csv")
    _MODELS.append(fl.model)
    return fl, ic


class NzLoop:
    """Elevator PI on nz (Batch B's gains), slew-limited."""

    def __init__(self, elevator0: float) -> None:
        self.pull = ELEVATOR_PULL_SIGN * elevator0
        self.integral = 0.0
        self.elev = elevator0

    def __call__(self, nz_target: float, nz: float) -> float:
        err = nz_target - nz
        self.integral = max(-5.0, min(5.0, self.integral + err * DT))
        want = ELEVATOR_PULL_SIGN * (self.pull + bb.NZ_KP * err + bb.NZ_KI * self.integral)
        self.elev = max(self.elev - bb.NZ_SLEW, min(self.elev + bb.NZ_SLEW, max(-1.0, min(1.0, want))))
        return self.elev


C1_SETTLE_S = 1.5
LEVEL_K_GAMMA = 0.15  # nz per deg of flight-path error (outer loop of the level controller)


class LevelController:
    """Level, wings-level flight for low speed: nz command 1 + K*(0 - gamma)
    (clamped to [0, 3] g) into the nz PI loop (``NzLoop``), wings held by
    the probe's roll loop. Batch A's gamma loop is not used here: its
    integral limit cannot supply the elevator high alpha needs (its 200 kt
    trim is approximate, Batch A §3.2)."""

    def __init__(self, fl: "Flight") -> None:
        self.loop = NzLoop(0.0)

    def __call__(self, row):
        nz_t = max(0.0, min(3.0, 1.0 + LEVEL_K_GAMMA * (0.0 - row["gamma_deg"])))
        return _wings_level(row), self.loop(nz_t, row["nz_g"])


def _level_hold(fl: "Flight", throttle: float, seconds: float, ctrl: Optional[LevelController] = None,
                stop_below_m: Optional[float] = None):
    ctrl = ctrl or LevelController(fl)
    t0, n0, stop = fl.t, len(fl.rows), None
    while fl.t - t0 < seconds - 1e-9:
        ail, elev = ctrl(fl.state())
        row = fl.raw(ail, elev, 0.0, throttle)
        stop = _abort(row) or (f"below {stop_below_m:g} m" if stop_below_m is not None and row["h_m"] < stop_below_m
                               else None)
        if stop:
            break
    return fl.rows[n0:], stop, ctrl


# --------------------------------------------------------------------------
# C1
# --------------------------------------------------------------------------
def level_feasible(spec, alt, cas, throttle, out_dir) -> Dict[str, Any]:
    """Built at ``cas``; the level controller settles C1_SETTLE_S (the
    HostPlant ic starts at alpha 0, so a slow aircraft first sinks while
    the lift builds), then holds C1_HOLD_S. Feasible when, over the hold,
    the altitude never drops more than C1_MAX_SINK_M below its start, the
    CAS never falls more than 2 kt below its start, and |phi| < 10 deg (a
    CAS-cap stop counts as feasible: level and accelerating). The speed
    reported is the CAS at the start of the hold."""
    name = f"c1_level_{int(alt)}m_{cas:.2f}kt_th{throttle:.2f}"
    fl, ic = _flight(spec, alt, cas, out_dir, name)
    try:
        settle, stop, ctrl = _level_hold(fl, throttle, C1_SETTLE_S)
        if stop:
            return {"ic_cas_kt": cas, "feasible": False, "stopped": f"settle: {stop}"}
        rows, stop, _ = _level_hold(fl, throttle, C1_HOLD_S, ctrl)
        h0, c0 = rows[0]["h_m"], rows[0]["cas_kt"]
        sink = h0 - min(r["h_m"] for r in rows)
        ok = ((stop is None or stop.startswith("CAS")) and sink <= C1_MAX_SINK_M
              and min(r["cas_kt"] for r in rows) >= c0 - 2.0 and max(abs(r["phi_deg"]) for r in rows) < 10.0)
        return {"ic_cas_kt": cas, "hold_cas_kt": c0, "feasible": ok, "stopped": stop,
                "settle_sink_m": settle[0]["h_m"] - min(r["h_m"] for r in settle),
                "max_sink_m": sink, "cas_min_kt": min(r["cas_kt"] for r in rows), "cas_end_kt": rows[-1]["cas_kt"],
                "alpha_max_deg": max(r["alpha_deg"] for r in rows), "dh_m": rows[-1]["h_m"] - h0,
                "elevator_sat_frac": sum(1 for r in rows if abs(r["elevator_cmd"]) >= 0.999) / len(rows)}
    finally:
        fl.close()


def min_level_speed(spec, alt, throttle, out_dir) -> Dict[str, Any]:
    """Bisection on the ic CAS (C1_TOL_KT) for the lowest feasible hold."""
    lo, hi = C1_LO_KT, C1_HI_KT
    trials = [level_feasible(spec, alt, hi, throttle, out_dir)]
    base = {"alt_m": alt, "throttle": throttle}
    if not trials[-1]["feasible"]:
        return {**base, "v_min_kt": None, "note": f"not feasible at {hi} kt", "trials": trials}
    trials.append(level_feasible(spec, alt, lo, throttle, out_dir))
    if trials[-1]["feasible"]:
        return {**base, "v_min_kt": None, "note": f"feasible already at ic {lo} kt", "trials": trials}
    while hi - lo > C1_TOL_KT:
        mid = 0.5 * (lo + hi)
        trials.append(level_feasible(spec, alt, mid, throttle, out_dir))
        if trials[-1]["feasible"]:
            hi = mid
        else:
            lo = mid
    ok = next(t for t in trials if t["ic_cas_kt"] == hi and t["feasible"])
    bad = next(t for t in trials if t["ic_cas_kt"] == lo and not t["feasible"])
    return {**base, "v_min_kt": ok["hold_cas_kt"], "v_min_ic_kt": hi, "infeasible_ic_kt": lo,
            "infeasible_hold_cas_kt": bad.get("hold_cas_kt"), "alpha_max_at_v_min_deg": ok["alpha_max_deg"],
            "infeasible_reason": bad.get("stopped") or f"sink {bad.get('max_sink_m', float('nan')):.0f} m",
            "trials": trials}


def idle_decel(spec, alt, out_dir) -> Dict[str, Any]:
    """From level flight at C1_DECEL_START_KT (settled C1_SETTLE_S plus 5 s
    at the trim-ish MIL-free throttle 0.3), idle with the level controller
    until C1_DECEL_MAX_S or 50 m: where the alpha limit is reached (alpha
    within 0.5 deg of the run's max) and where the flight path is lost
    (gamma < -2 deg for 1 s) -- the power-off stall onset."""
    name = f"c1_idle_{int(alt)}m"
    fl, ic = _flight(spec, alt, C1_DECEL_START_KT, out_dir, name)
    try:
        _, _, ctrl = _level_hold(fl, 0.3, C1_SETTLE_S + 5.0)
        n0, t0 = len(fl.rows), fl.t
        rows, stop, _ = _level_hold(fl, 0.0, C1_DECEL_MAX_S, ctrl, stop_below_m=CRASH_ALT_M)
        a_max = max(r["alpha_deg"] for r in rows)
        at_limit = next((r for r in rows if r["alpha_deg"] >= a_max - 0.5), None)
        lost, run = None, 0
        for r in rows:
            run = run + 1 if r["gamma_deg"] < -2.0 else 0
            if run >= SIM_HZ:
                lost = r
                break
        dep = next((r for r in rows if abs(r["beta_deg"]) > DEPART_BETA_DEG or abs(r["p_degps"]) > DEPART_P_DEGPS),
                   None)
        return {
            "alt_m": alt, "cas_at_idle_kt": rows[0]["cas_kt"], "stopped": stop, "flown_s": fl.t - t0,
            "alpha_max_deg": a_max, "cas_min_kt": min(r["cas_kt"] for r in rows),
            "alpha_limit_cas_kt": at_limit["cas_kt"] if at_limit else None,
            "alpha_limit_t_s": at_limit["t_s"] - t0 if at_limit else None,
            "path_lost_cas_kt": lost["cas_kt"] if lost else None, "path_lost_t_s": lost["t_s"] - t0 if lost else None,
            "path_lost_alpha_deg": lost["alpha_deg"] if lost else None,
            "departure": ({"t_s": dep["t_s"] - t0, "cas_kt": dep["cas_kt"], "beta_deg": dep["beta_deg"],
                           "p_degps": dep["p_degps"]} if dep else None),
            "phi_max_abs_deg": max(abs(r["phi_deg"]) for r in rows),
            "dh_m": rows[-1]["h_m"] - rows[0]["h_m"],
            "sink_end_mps": -rows[-1]["tas_mps"] * math.sin(math.radians(rows[-1]["gamma_deg"])),
        }
    finally:
        fl.close()


def roll_authority(spec, alt, ic_cas, out_dir) -> Dict[str, Any]:
    """Built at ``ic_cas``, the level controller settles C1_SETTLE_S at max
    AB, then full aileron (elevator frozen) for up to 3 s; the CAS reported
    is the one at the step."""
    name = f"c1_roll_{int(alt)}m_{ic_cas:.2f}kt"
    fl, _ = _flight(spec, alt, ic_cas, out_dir, name)
    try:
        _level_hold(fl, 1.0, C1_SETTLE_S)
        elev = fl.rows[-1]["elevator_cmd"]
        t0, phi0, n0 = fl.t, fl.rows[-1]["phi_deg"], len(fl.rows)
        t30, stop = None, None
        while fl.t - t0 < 3.0 - 1e-9:
            row = fl.raw(1.0, elev, 0.0, 1.0)
            if t30 is None and abs(row["phi_deg"] - phi0) >= 30.0:
                t30 = fl.t - t0
            stop = _abort(row)
            if stop:
                break
        rows = fl.rows[n0:]
        return {"ic_cas_kt": ic_cas, "cas_at_step_kt": rows[0]["cas_kt"], "stopped": stop,
                "p_peak_degps": max(r["p_degps"] for r in rows), "t_bank30_s": t30,
                "beta_max_abs_deg": max(abs(r["beta_deg"]) for r in rows),
                "alpha_max_deg": max(r["alpha_deg"] for r in rows), "dh_m": rows[-1]["h_m"] - rows[0]["h_m"]}
    finally:
        fl.close()


# --------------------------------------------------------------------------
# C2 / C3: push-over, dive, full aft stick
# --------------------------------------------------------------------------
def _wings_level(row) -> float:
    return bb._wings_level_aileron(row)


def dive_pull(spec, *, start_alt, entry_cas, throttle, dive_deg, bank_deg=0.0, pull_at_alt=None,
              out_dir, name) -> Dict[str, Any]:
    """Level 1 s at the entry CAS (throttle as given), 0 g push-over until
    the flight path reaches ``dive_deg``, then hold that dive (nz loop on
    cos(dive) plus a flight-path correction) -- until ``pull_at_alt`` if
    given, else no hold -- roll to ``bank_deg`` if non-zero, then full aft
    stick with the wings rolled level (full aileron toward level while
    |bank| > 90 deg, the probe's roll loop below) until the flight path is
    back to 0 or PULL_MAX_S."""
    fl, ic = _flight(spec, start_alt, entry_cas, out_dir, name)
    try:
        _level_hold(fl, throttle, 1.0)
        loop = NzLoop(fl.rows[-1]["elevator_cmd"])
        stop, phase = None, "push"
        t_phase = fl.t
        pull_row = None
        while fl.t - t_phase < 120.0:
            row = fl.rows[-1]
            if phase == "push":
                if row["gamma_deg"] <= dive_deg:
                    phase = "hold" if pull_at_alt is not None else ("bank" if bank_deg else "pull")
                    t_bank = fl.t
                    continue
                elev = loop(PUSH_NZ_G, row["nz_g"])
                ail = _wings_level(row)
            elif phase == "hold":
                if row["h_m"] <= pull_at_alt:
                    phase = "pull"
                    continue
                target = math.cos(math.radians(dive_deg)) + 0.2 * (dive_deg - row["gamma_deg"])
                elev = loop(target, row["nz_g"])
                ail = _wings_level(row)
            elif phase == "bank":
                if abs(row["phi_deg"]) >= abs(bank_deg) - 2.0 or fl.t - t_bank > 4.0:
                    phase = "pull"
                    continue
                elev = loop(math.cos(math.radians(dive_deg)), row["nz_g"])
                ail = AILERON_ROLL_SIGN * 1.0
            else:  # pull
                if pull_row is None:
                    pull_row = row
                    t_pull = fl.t
                if row["gamma_deg"] >= 0.0 and fl.t > t_pull:
                    break
                if fl.t - t_pull > PULL_MAX_S:
                    break
                elev = ELEVATOR_PULL_SIGN * 1.0
                phi = row["phi_deg"]
                ail = (-AILERON_ROLL_SIGN * math.copysign(1.0, phi)) if abs(phi) > 90.0 else _wings_level(row)
            row = fl.raw(ail, elev, 0.0, throttle)
            stop = _abort(row)
            if stop:
                break
        res: Dict[str, Any] = {"name": name, "entry_cas_kt": entry_cas, "throttle": throttle, "dive_deg": dive_deg,
                               "bank_deg": bank_deg, "pull_at_alt_m": pull_at_alt, "stopped": stop,
                               "terrain_agl_minus_sl_m": (fl.plant.fdm["position/h-agl-ft"] * FT2M
                                                          - fl.plant.fdm["position/h-sl-meters"])}
        if pull_row is None:
            res.update(reached_pull=False, phase_at_stop=phase)
            return res
        prow = [r for r in fl.rows if r["t_s"] >= pull_row["t_s"]]
        low = min(prow, key=lambda r: r["h_m"])
        res.update(
            reached_pull=True, recovered=prow[-1]["gamma_deg"] >= 0.0 and stop is None,
            pull_start_h_m=pull_row["h_m"], pull_start_cas_kt=pull_row["cas_kt"],
            pull_start_gamma_deg=pull_row["gamma_deg"], pull_start_phi_deg=pull_row["phi_deg"],
            pull_start_sink_mps=-pull_row["tas_mps"] * math.sin(math.radians(pull_row["gamma_deg"])),
            h_min_m=low["h_m"], alt_loss_m=pull_row["h_m"] - low["h_m"], t_to_level_s=prow[-1]["t_s"] - pull_row["t_s"],
            nz_max_g=max(r["nz_g"] for r in prow), nz_mean_g=sum(r["nz_g"] for r in prow) / len(prow),
            alpha_max_deg=max(r["alpha_deg"] for r in prow), cas_max_kt=max(r["cas_kt"] for r in prow),
            cas_end_kt=prow[-1]["cas_kt"], below_crash=low["h_m"] < CRASH_ALT_M,
        )
        return res
    finally:
        fl.close()


def c3_boundary(spec, entry_cas, throttle, out_dir) -> Dict[str, Any]:
    """Bisection on the dive angle for h_min = CRASH_ALT_M with the pull
    starting at the SAFETY_FLOOR_M floor. A trial capped before the pull is
    'not testable' and narrows the range from the steep side."""
    def trial(dive):
        tag = f"c3_{int(entry_cas)}kt_th{throttle:.2f}_dive{dive:+.2f}"
        probe = dive_pull(spec, start_alt=C2_START_ALT_M, entry_cas=entry_cas, throttle=throttle, dive_deg=dive,
                          out_dir=out_dir, name=tag + "_probe")
        if not probe.get("reached_pull"):
            r = {**probe, "dive_deg": dive, "note": "push-over probe did not reach the dive"}
            trials.append(r)
            return r
        start = SAFETY_FLOOR_M + (C2_START_ALT_M - probe["pull_start_h_m"]) + C3_HOLD_MARGIN_M
        r = dive_pull(spec, start_alt=start, entry_cas=entry_cas, throttle=throttle, dive_deg=dive,
                      pull_at_alt=SAFETY_FLOOR_M, out_dir=out_dir, name=tag)
        r["start_alt_m"] = start
        r["probe_push_loss_m"] = C2_START_ALT_M - probe["pull_start_h_m"]
        trials.append(r)
        return r

    trials: List[Dict[str, Any]] = []
    shallow, steep = C3_DIVE_LO_DEG, C3_DIVE_HI_DEG
    r = trial(shallow)
    if not r.get("reached_pull") or r["below_crash"]:
        return {"entry_cas_kt": entry_cas, "throttle": throttle, "boundary": None,
                "note": "the shallowest dive is already not safe / not testable", "trials": trials}
    r = trial(steep)
    if r.get("reached_pull") and not r["below_crash"] and r["stopped"] is None:
        return {"entry_cas_kt": entry_cas, "throttle": throttle, "boundary": f"steeper than {steep}",
                "trials": trials}
    while abs(steep - shallow) > C3_DIVE_TOL_DEG:
        mid = 0.5 * (shallow + steep)
        r = trial(mid)
        if r.get("reached_pull") and not r["below_crash"] and r["stopped"] is None:
            shallow = mid
        else:
            steep = mid
    safe = [t for t in trials if t["dive_deg"] == shallow][-1]
    unsafe = [t for t in trials if t["dive_deg"] == steep][-1]
    return {"entry_cas_kt": entry_cas, "throttle": throttle, "boundary_safe_dive_deg": shallow,
            "boundary_unsafe_dive_deg": steep, "safe_trial": safe, "unsafe_trial": unsafe,
            "unsafe_reason": ("below 50 m" if unsafe.get("below_crash") else
                              unsafe.get("stopped") or ("no pull" if not unsafe.get("reached_pull") else "?")),
            "trials": trials}


C3B_PULL_TOL_M = 2.0
C3B_DIVE_BACKOFF_DEG = 3.0  # shallower than the cap-limited C3 dive, so the pull stays below the cap


def c3b_min_pull_alt(spec, entry_cas, throttle, dive, push_loss, out_dir) -> Dict[str, Any]:
    """At C3B_DIVE_BACKOFF_DEG shallower than the steepest C3 dive testable
    within the CAS cap, bisection on the pull altitude in [CRASH_ALT_M, SAFETY_FLOOR_M] for a
    lowest altitude of exactly CRASH_ALT_M: the minimum pull altitude and a
    flown safe / unsafe pair either side of it (the 50 m neighbourhood)."""
    trials: List[Dict[str, Any]] = []

    def trial(h_pull):
        r = dive_pull(spec, start_alt=h_pull + push_loss + C3_HOLD_MARGIN_M, entry_cas=entry_cas, throttle=throttle,
                      dive_deg=dive, pull_at_alt=h_pull, out_dir=out_dir,
                      name=f"c3b_{int(entry_cas)}kt_th{throttle:.2f}_dive{dive:+.2f}_pull{h_pull:.1f}")
        r["pull_alt_target_m"] = h_pull
        trials.append(r)
        if not r.get("reached_pull") or (r["stopped"] and r["stopped"].startswith("CAS")):
            raise _Untestable(f"pull altitude {h_pull:.1f} m: {r.get('stopped')}")
        return r["stopped"] is None and not r["below_crash"]

    lo, hi = CRASH_ALT_M, SAFETY_FLOOR_M
    try:
        if not trial(hi):
            return {"entry_cas_kt": entry_cas, "throttle": throttle, "dive_deg": dive, "note": "unsafe at the floor",
                    "trials": trials}
        while hi - lo > C3B_PULL_TOL_M:
            mid = 0.5 * (lo + hi)
            if trial(mid):
                hi = mid
            else:
                lo = mid
    except _Untestable as exc:
        return {"entry_cas_kt": entry_cas, "throttle": throttle, "dive_deg": dive,
                "note": f"not testable within the CAS cap: {exc}", "trials": trials}
    safe = [t for t in trials if t["pull_alt_target_m"] == hi][-1]
    unsafe = [t for t in trials if t["pull_alt_target_m"] == lo]
    return {"entry_cas_kt": entry_cas, "throttle": throttle, "dive_deg": dive, "min_pull_alt_m": hi,
            "unsafe_pull_alt_m": lo, "safe_trial": safe, "unsafe_trial": unsafe[-1] if unsafe else None,
            "trials": trials}


class _Untestable(Exception):
    """A C3b trial hit the CAS cap: the bisection cannot continue."""


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="batch_c_lowspeed.py", allow_abbrev=False,
        description="Batch C controlled-plant measurement (low speed and ground safety): minimum level "
                    "speed, idle stall onset, roll authority near it, pull-up altitude loss and the 600 m "
                    "floor / 50 m boundary. Adaptive grids. Plant, fuel mode, gear mode and output "
                    "directory are required (Freeze Gate C).",
    )
    add_plant_arguments(ap)
    ap.add_argument("--parts", nargs="+", choices=("c1", "c2", "c3"), default=["c1", "c2", "c3"])
    ap.add_argument("--perturb-elevator", type=float, default=0.0,
                    help="sensitivity probe: added to the first tick's elevator command of every flight "
                         "(|x| <= 1e-6; 0 = none)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not abs(args.perturb_elevator) <= 1e-6:
        ap.error("--perturb-elevator must be within [-1e-6, 1e-6]")
    global PERTURB_ELEVATOR
    PERTURB_ELEVATOR = args.perturb_elevator
    _MODELS.clear()
    spec = spec_from_args(args)
    manifest = RunManifest(tool_file=__file__, argv=sys.argv[1:] if argv is None else argv, spec=spec,
                           sim_hz=SIM_HZ)
    out_dir = prepare_out_dir(args.out, manifest)
    announce("batch_c_lowspeed", spec, out_dir)
    manifest.update(
        ic={"lat_deg": ba.LAT_DEG, "lon_deg": ba.LON_DEG, "psi_deg": ba.PSI_DEG,
            "calibration": "tools/batch_a_longitudinal.py calibrate_ic", "trim": "tools/batch_a_longitudinal.py trim",
            "batch_a_module_sha256": file_sha256(ba.__file__), "batch_b_module_sha256": file_sha256(bb.__file__)},
        settings={
            "parts": args.parts, "label": "Linux replication / non-canonical" if sys.platform != "win32" else
            "Windows", "platform": sys.platform, "perturb_elevator": PERTURB_ELEVATOR,
            "safety_reference": {"floor_m": SAFETY_FLOOR_M, "crash_alt_m": CRASH_ALT_M,
                                 "note": "SafetyWrapper constants are read, not changed"},
            "c1": {"altitudes_m": C1_ALTITUDES_M, "throttles": C1_THROTTLES, "lo_hi_tol_kt": [C1_LO_KT, C1_HI_KT,
                   C1_TOL_KT], "hold_s": C1_HOLD_S, "max_sink_m": C1_MAX_SINK_M, "decel_start_kt": C1_DECEL_START_KT,
                   "decel_max_s": C1_DECEL_MAX_S, "roll_offsets_kt": C1_ROLL_OFFSETS_KT},
            "c2": {"start_alt_m": C2_START_ALT_M, "entry_cas_kt": C2_ENTRY_CAS_KT, "throttles": C2_THROTTLES,
                   "dives_deg": C2_DIVES_DEG, "banked": C2_BANKED},
            "c3": {"hold_margin_m": C3_HOLD_MARGIN_M, "probe_start_alt_m": C2_START_ALT_M, "entry_cas_kt": C3_ENTRY_CAS_KT, "throttles": C3_THROTTLES,
                   "dive_lo_hi_tol_deg": [C3_DIVE_LO_DEG, C3_DIVE_HI_DEG, C3_DIVE_TOL_DEG],
                   "c3b_pull_tol_m": C3B_PULL_TOL_M, "c3b_dive_backoff_deg": C3B_DIVE_BACKOFF_DEG},
            "c1_settle_s": C1_SETTLE_S, "level_k_gamma": LEVEL_K_GAMMA, "push_nz_g": PUSH_NZ_G, "pull_max_s": PULL_MAX_S, "nz_abort_g": NZ_ABORT_G, "cas_cap_kt": CAS_CAP_KT,
            "departure_flags": {"beta_deg": DEPART_BETA_DEG, "p_degps": DEPART_P_DEGPS},
        },
    )
    try:
        _run(spec, args, out_dir, manifest)
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def _run(spec, args, out_dir: Path, manifest: RunManifest) -> None:
    require_claimed_out_dir(out_dir)
    res: Dict[str, Any] = {"label": manifest.data["settings"]["label"], "plant": spec.plant}
    if "c1" in args.parts:
        c1 = {"min_level": [], "idle_decel": [], "roll": []}
        for alt in C1_ALTITUDES_M:
            for th in C1_THROTTLES:
                m = min_level_speed(spec, alt, th, out_dir)
                c1["min_level"].append(m)
                print(f"[c1 {alt:g} m th {th}] v_min {m['v_min_kt']}")
            c1["idle_decel"].append(idle_decel(spec, alt, out_dir))
            m1 = next(m for m in c1["min_level"] if m["alt_m"] == alt and m["throttle"] == 1.0)
            if m1.get("v_min_ic_kt") is not None:
                c1["roll"].append({"alt_m": alt, "v_min_kt": m1["v_min_kt"], "steps": [
                    roll_authority(spec, alt, m1["v_min_ic_kt"] + d, out_dir) for d in C1_ROLL_OFFSETS_KT]})
        res["c1"] = c1
    if "c2" in args.parts:
        c2 = []
        for cas in C2_ENTRY_CAS_KT:
            for th in C2_THROTTLES:
                for dive in C2_DIVES_DEG:
                    r = dive_pull(spec, start_alt=C2_START_ALT_M, entry_cas=cas, throttle=th, dive_deg=dive,
                                  out_dir=out_dir, name=f"c2_{int(cas)}kt_th{th:.2f}_dive{dive:+.0f}")
                    c2.append(r)
                    if r["stopped"]:
                        break  # steeper only goes faster
        for cas, th, dive, bank in C2_BANKED:
            c2.append(dive_pull(spec, start_alt=C2_START_ALT_M, entry_cas=cas, throttle=th, dive_deg=dive,
                                bank_deg=bank, out_dir=out_dir,
                                name=f"c2_{int(cas)}kt_th{th:.2f}_dive{dive:+.0f}_bank{bank:.0f}"))
        print(f"[c2] {len(c2)} pull-ups")
        res["c2"] = c2
    if "c3" in args.parts:
        c3 = []
        for cas in C3_ENTRY_CAS_KT:
            for th in C3_THROTTLES:
                b = c3_boundary(spec, cas, th, out_dir)
                c3.append(b)
                print(f"[c3 {cas:g} kt th {th}] safe {b.get('boundary_safe_dive_deg', b.get('boundary'))} / "
                      f"unsafe {b.get('boundary_unsafe_dive_deg')} ({b.get('unsafe_reason')})")
        res["c3"] = c3
        c3b = []
        for b in c3:
            if "boundary_safe_dive_deg" not in b:
                continue
            st = b["safe_trial"]
            dive_b = b["boundary_safe_dive_deg"] + C3B_DIVE_BACKOFF_DEG
            probe = dive_pull(spec, start_alt=C2_START_ALT_M, entry_cas=b["entry_cas_kt"], throttle=b["throttle"],
                              dive_deg=dive_b, out_dir=out_dir,
                              name=f"c3b_{int(b['entry_cas_kt'])}kt_th{b['throttle']:.2f}_dive{dive_b:+.2f}_probe")
            if not probe.get("reached_pull"):
                c3b.append({"entry_cas_kt": b["entry_cas_kt"], "throttle": b["throttle"], "dive_deg": dive_b,
                            "note": f"push-over probe: {probe.get('stopped')}", "trials": [probe]})
                continue
            c3b.append(c3b_min_pull_alt(spec, b["entry_cas_kt"], b["throttle"], dive_b,
                                        C2_START_ALT_M - probe["pull_start_h_m"], out_dir))
            x = c3b[-1]
            print(f"[c3b {x['entry_cas_kt']:g} kt th {x['throttle']}] min pull alt {x.get('min_pull_alt_m')}")
        res["c3b"] = c3b
    model = same_aircraft_model(_MODELS)
    manifest.update(aircraft_model=model)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    (out_dir / "summary.txt").write_text("\n".join(summary_lines(spec, model, manifest, res)) + "\n",
                                         encoding="utf-8")
    print(f"Wrote {out_dir / 'results.json'} and summary.txt")


_f = bb._f


def summary_lines(spec, model, manifest, res) -> List[str]:
    L = [f"batch_c_lowspeed.py summary -- {manifest.data['started_at'][:10]} -- {res['label']}",
         f"plant={spec.plant} fuel_mode={spec.fuel_mode} gear_mode={spec.gear_mode}; altitudes h-sl (terrain at "
         "sea level, checked); nz = arena internal convention; SafetyWrapper constants read only"]
    if "c1" in res:
        L += ["", f"--- C1 minimum level speed (level controller; {C1_SETTLE_S:g} s settle, then {C1_HOLD_S:g} s with "
              f"sink <= {C1_MAX_SINK_M:g} m; bisection on the ic CAS, {C1_TOL_KT:g} kt) ---",
              "alt_m | throttle | v_min: CAS at the hold start (ic) | first infeasible: CAS (ic), reason | "
              "alpha_max at v_min | trials"]
        for m in res["c1"]["min_level"]:
            if m.get("v_min_kt") is None:
                L.append(f"{m['alt_m']:g} | {m['throttle']:.2f} | {m.get('note')} | | | {len(m['trials'])}")
                continue
            L.append(f"{m['alt_m']:g} | {m['throttle']:.2f} | {m['v_min_kt']:.1f} ({m['v_min_ic_kt']:.1f}) | "
                     f"{_f(m['infeasible_hold_cas_kt'], '{:.1f}')} ({m['infeasible_ic_kt']:.1f}), "
                     f"{m['infeasible_reason']} | {m['alpha_max_at_v_min_deg']:.1f} | {len(m['trials'])}")
        L += ["", "--- C1 idle deceleration from 220 kt, level controller (power-off stall onset) ---",
              "alt_m | alpha_max | alpha-limit at CAS (t) | flight path lost at CAS (t, alpha) | CAS min | "
              "departure | phi_max_abs | dh_m | note"]
        for d in res["c1"]["idle_decel"]:
            dep = d["departure"]
            L.append(f"{d['alt_m']:g} | {d['alpha_max_deg']:.1f} | {_f(d['alpha_limit_cas_kt'], '{:.1f}')} "
                     f"({_f(d['alpha_limit_t_s'], '{:.1f}')} s) | {_f(d['path_lost_cas_kt'], '{:.1f}')} "
                     f"({_f(d['path_lost_t_s'], '{:.1f}')} s, {_f(d['path_lost_alpha_deg'], '{:.1f}')} deg) | "
                     f"{d['cas_min_kt']:.1f} | "
                     + (f"t {dep['t_s']:.1f} s CAS {dep['cas_kt']:.1f} beta {dep['beta_deg']:+.1f} p {dep['p_degps']:+.1f}"
                        if dep else "none")
                     + f" | {d['phi_max_abs_deg']:.1f} | {d['dh_m']:+.0f} | {d['stopped'] or ''}")
        L += ["", "--- C1 roll authority near the max-AB minimum speed (full aileron 3 s) ---",
              "alt_m | CAS | p_peak_degps | t_bank30_s | beta_max_abs | alpha_max | dh_m | note"]
        for r in res["c1"]["roll"]:
            for s in r["steps"]:
                L.append(f"{r['alt_m']:g} | {s['cas_at_step_kt']:.1f} | {s['p_peak_degps']:.1f} | "
                         f"{_f(s['t_bank30_s'])} | {s['beta_max_abs_deg']:.2f} | {s['alpha_max_deg']:.1f} | "
                         f"{s['dh_m']:+.0f} | {s['stopped'] or ''}")
    if "c2" in res:
        L += ["", "--- C2 pull-up altitude loss (0 g push-over to the dive angle, then full aft stick, wings "
              "rolled level; until gamma >= 0) ---",
              "entry CAS | throttle | dive | bank | pull at h_m | CAS at pull | sink at pull m/s | altitude lost m | "
              "t to level s | nz max | alpha max | CAS max | note"]
        for r in res["c2"]:
            head = f"{r['entry_cas_kt']:g} | {r['throttle']:.2f} | {r['dive_deg']:+.0f} | {r['bank_deg']:.0f}"
            if not r.get("reached_pull"):
                L.append(head + f" | no pull ({r.get('phase_at_stop')}): {r['stopped']}")
                continue
            L.append(head + f" | {r['pull_start_h_m']:.0f} | {r['pull_start_cas_kt']:.1f} | {r['pull_start_sink_mps']:.1f}"
                     f" | {r['alt_loss_m']:.1f} | {r['t_to_level_s']:.2f} | {r['nz_max_g']:.2f} | "
                     f"{r['alpha_max_deg']:.1f} | {r['cas_max_kt']:.1f} | {r['stopped'] or ''}")
    if "c3" in res:
        L += ["", f"--- C3 pull at the {SAFETY_FLOOR_M:g} m floor: dive-angle boundary for a lowest altitude of "
              f"{CRASH_ALT_M:g} m (bisection, {C3_DIVE_TOL_DEG} deg) ---",
              "entry CAS | throttle | safe dive (h_min, CAS/sink at pull) | unsafe dive (h_min or reason) | trials"]
        for b in res["c3"]:
            if "boundary_safe_dive_deg" not in b:
                L.append(f"{b['entry_cas_kt']:g} | {b['throttle']:.2f} | {b.get('boundary')} {b.get('note', '')} | "
                         f"| {len(b['trials'])}")
                continue
            s, u = b["safe_trial"], b["unsafe_trial"]
            L.append(f"{b['entry_cas_kt']:g} | {b['throttle']:.2f} | {b['boundary_safe_dive_deg']:+.2f} deg "
                     f"(h_min {s['h_min_m']:.1f} m, {s['pull_start_cas_kt']:.0f} kt / {s['pull_start_sink_mps']:.0f} "
                     f"m/s) | {b['boundary_unsafe_dive_deg']:+.2f} deg ("
                     + (f"h_min {u['h_min_m']:.1f} m" if u.get("reached_pull") and u["stopped"] is None else
                        b["unsafe_reason"]) + f") | {len(b['trials'])}")
    if "c3b" in res:
        L += ["", f"--- C3b minimum pull altitude for a lowest altitude of {CRASH_ALT_M:g} m, {C3B_DIVE_BACKOFF_DEG:g} deg shallower "
              f"than the steepest C3 dive testable within the CAS cap (bisection, {C3B_PULL_TOL_M:g} m) ---",
              "entry CAS | throttle | dive | min pull alt m (h_min, CAS at pull, sink) | unsafe pull alt m (h_min) | "
              "altitude lost m | nz max | trials"]
        for x in res["c3b"]:
            if "min_pull_alt_m" not in x:
                L.append(f"{x['entry_cas_kt']:g} | {x['throttle']:.2f} | {x['dive_deg']:+.2f} | {x.get('note')}")
                continue
            sft, u = x["safe_trial"], x["unsafe_trial"]
            L.append(f"{x['entry_cas_kt']:g} | {x['throttle']:.2f} | {x['dive_deg']:+.2f} | {x['min_pull_alt_m']:.1f} "
                     f"({sft['h_min_m']:.1f}, {sft['pull_start_cas_kt']:.0f} kt, {sft['pull_start_sink_mps']:.0f} m/s) | "
                     f"{x['unsafe_pull_alt_m']:.1f} ("
                     + (f"{u['h_min_m']:.1f}" if u and u.get("reached_pull") else "-")
                     + f") | {sft['alt_loss_m']:.1f} | {sft['nz_max_g']:.2f} | {len(x['trials'])}")
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


if __name__ == "__main__":
    main()
