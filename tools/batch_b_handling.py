"""Batch B controlled-plant measurement: handling (physics measurement, NOT a
competition controller).

On the Batch A grid (3249 / 4500 / 5905 m x CAS 200 / 340 / 500 kt; CAS
capped at 500 kt, high-q is Batch D) every experiment starts from a level
trim found exactly as Batch A finds it (``tools/batch_a_longitudinal.py``'s
``calibrate_ic`` and ``trim``, imported unchanged), then:

  B1 elevator   from the trim elevator, a pull step of 0.1 / 0.25 / 0.5 /
                1.0 and a push step of 0.25 (normalised command, pull
                direction ``ELEVATOR_PULL_SIGN``), 3 s, wings held level,
                throttle at trim: peak and quasi-steady nz, nz rise time,
                peak pitch rate and alpha;
  B2 aileron    aileron step +0.25 / +0.5 / +1.0 / -1.0 (elevator and
                throttle at trim), until |bank| reaches 90 deg or 3 s: peak
                roll rate, its rise time, time to 45 and 90 deg of bank;
  B3 rudder     rudder step +0.25 / +0.5 / +1.0 / -1.0, 3 s, wings held
                level: peak and quasi-steady sideslip, peak yaw rate;
  B4 turns      at throttle 1.0 (max AB) and 0.5 (MIL): a banked turn at
                load factor n = 2..9 (bank acos(1/n), nz held by a PI loop on
                the elevator; n ramped in at the trim throttle, then the test
                throttle for the settle and the window), Ps over a 1.5 s
                window: the sustained load factor (Ps = 0, interpolated) and
                its turn rate. The n sweep stops at the first n not reached
                (the highest n reached is then the instantaneous limit at
                that speed; B1's full pull gives it too). The window's mean
                CAS is reported: the points of one sweep are not at exactly
                the same speed.

nz is the arena's internal G convention (+1 level, more positive pulling):
the raw ``accelerations/n-pilot-z-norm`` negated. Ps = d(h + V^2/2g)/dt.

Every segment stops early (and says so) if CAS leaves [150, 505] kt or nz
exceeds NZ_ABORT_G; nothing is flown above 505 kt CAS.

Plant and output (Freeze Gate C): ``--plant``, ``--fuel-mode``,
``--gear-mode``, ``--out`` required, no defaults; ``run_manifest.json``
written. Platform (freeze manifest, "平台範圍"): the canonical record is a
Windows run; a Linux run is a cross-platform replication, checked with
``--perturb-elevator`` (1e-12 on every flight's first tick).
"""
from __future__ import annotations

import argparse
import csv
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
from tools.energy_probe import GammaController, RollController  # noqa: E402
from tools.probe_plant import (  # noqa: E402
    PlantSpec, RunManifest, add_plant_arguments, aircraft_model, announce, physics_summary_lines,
    prepare_out_dir, require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

SIM_HZ = ba.SIM_HZ
DT = ba.DT
G_MPS2 = ba.G_MPS2

ALTITUDES_M = ba.ALTITUDES_M
CELL_CAS_KT = ba.CELL_CAS_KT
CAS_LIMIT_KT = ba.CAS_LIMIT_KT

ELEVATOR_STEPS: Tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, -0.25)  # + pull, - push
AILERON_STEPS: Tuple[float, ...] = (0.25, 0.5, 1.0, -1.0)
RUDDER_STEPS: Tuple[float, ...] = (0.25, 0.5, 1.0, -1.0)
TURN_THROTTLES: Tuple[float, ...] = (1.0, 0.5)
TURN_LOAD_FACTORS: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)

STEP_S = 3.0
ROLL_STOP_BANK_DEG = 90.0
NZ_ABORT_G = 12.0

# B4 turn: n ramps 1 -> n over TURN_RAMP_S, settles TURN_SETTLE_S, measured
# over TURN_WINDOW_S. "Reached" when the window's mean nz is at least
# n - TURN_REACH_TOL_G (an overshoot counts) and the elevator is saturated
# less than half the window; Ps is then interpolated on the measured mean
# nz, not on n.
TURN_RAMP_S = 2.0  # at the trim throttle, so the speed stays near the cell's CAS
TURN_SETTLE_S = 1.5  # at the test throttle (MIL spool-up t90 is about 0.8-1.0 s, Batch A)
TURN_WINDOW_S = 1.5
TURN_REACH_TOL_G = 0.2
NZ_KP = 0.05  # elevator pull per g of nz error
NZ_KI = 0.4  # elevator pull per g*s
NZ_SLEW = 0.04  # max elevator change per tick
ROLL_KP = RollController().kp  # the probe's validated roll gains, toward a bank target
ROLL_KD = RollController().kd

PERTURB_ELEVATOR = 0.0

CSV_COLUMNS = ("t_s", "aileron_cmd", "elevator_cmd", "rudder_cmd", "throttle_cmd", "h_m", "tas_mps", "cas_kt",
               "mach", "qbar_pa", "gamma_deg", "alpha_deg", "beta_deg", "theta_deg", "phi_deg", "psi_deg",
               "p_degps", "q_degps", "r_degps", "nz_g", "elevator_pos_deg", "thrust_lbf", "weight_lb")


def read_state(plant) -> Dict[str, float]:
    row = ba.read_state(plant)
    f = plant.fdm
    row.update(
        beta_deg=f["aero/beta-deg"], psi_deg=f["attitude/psi-deg"],
        p_degps=math.degrees(row["p_radps"]), q_degps=math.degrees(row["q_radps"]),
        r_degps=math.degrees(f["velocities/r-rad_sec"]),
    )
    return row


class HFlight:
    """One plant. ``step(throttle)`` flies Batch A's level / wings-level
    loops (what ``ba.trim`` needs); ``raw(...)`` writes the four commands
    as given. Every tick is kept (``rows``); every 6th goes to the CSV."""

    def __init__(self, spec: PlantSpec, alt_m: float, ic_v_kts: float, csv_path: Path) -> None:
        require_claimed_out_dir(csv_path)
        self.plant = ba._build(spec, alt_m, ic_v_kts)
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

    def state(self) -> Dict[str, float]:
        return self.rows[-1] if self.rows else read_state(self.plant)

    def step(self, throttle: float) -> Dict[str, float]:
        pre = self.state()
        aileron = self.roll.compute(pre["phi_deg"], pre["p_radps"])
        elevator = self.gamma.compute(0.0 - pre["gamma_deg"], pre["q_radps"], DT)
        return self.raw(aileron, elevator, 0.0, throttle)

    def raw(self, aileron: float, elevator: float, rudder: float, throttle: float) -> Dict[str, float]:
        if self.tick == 0:
            elevator += PERTURB_ELEVATOR
        self.plant.step(aileron, elevator, rudder, throttle)
        self.t += DT
        self.tick += 1
        row = read_state(self.plant)
        row.update(t_s=self.t, aileron_cmd=aileron, elevator_cmd=elevator, rudder_cmd=rudder,
                   throttle_cmd=throttle)
        self.rows.append(row)
        if self.tick % ba.LOG_EVERY_N_TICKS == 0:
            self._csv.writerow([row[c] for c in CSV_COLUMNS])
        return row

    def close(self) -> None:
        self._file.close()


def _abort(row: Dict[str, float]) -> Optional[str]:
    stop = ba._off_limits(row)
    if stop:
        return stop
    if abs(row["nz_g"]) > NZ_ABORT_G:
        return f"|nz| {row['nz_g']:.2f} g > {NZ_ABORT_G:g} g"
    return None


def _wings_level_aileron(row) -> float:
    return max(-1.0, min(1.0, AILERON_ROLL_SIGN * ROLL_KP * (0.0 - row["phi_deg"]) - ROLL_KD * row["p_radps"]))


def _bank_aileron(row, phi_target_deg: float) -> float:
    return max(-1.0, min(1.0, AILERON_ROLL_SIGN * ROLL_KP * (phi_target_deg - row["phi_deg"])
                         - ROLL_KD * row["p_radps"]))


def _mean(rows, key) -> float:
    return sum(r[key] for r in rows) / len(rows) if rows else float("nan")


def _rise_time(rows, t0, key, y0, y1, frac=0.63) -> Optional[float]:
    if abs(y1 - y0) < 1e-6:
        return None
    level = y0 + frac * (y1 - y0)
    up = y1 > y0
    for r in rows:
        if (r[key] >= level) if up else (r[key] <= level):
            return r["t_s"] - t0
    return None


_MODELS: List[Dict[str, Any]] = []  # the model every plant of this run loaded (aircraft_model)


class Trimmed:
    """A fresh plant at the cell, trimmed (Batch A trim); ``None`` fields
    when the trim left the envelope."""

    def __init__(self, spec, alt, cas, ic, out_dir, name):
        self.fl = HFlight(spec, alt, ic["ic_v_kts"], out_dir / "csv" / f"{name}.csv")
        _MODELS.append(self.fl.model)
        self.trim = ba.trim(self.fl, cas)
        last = self.fl.rows[-1]
        self.ok = not (self.trim.get("stopped") or self.trim.get("open_loop_stopped"))
        self.elevator = last["elevator_cmd"]
        self.throttle = self.trim["throttle"]


def _base(tr: Trimmed, name: str, **kw) -> Dict[str, Any]:
    res = {"segment": name, "trim_throttle": tr.throttle, "trim_elevator_cmd": tr.elevator,
           "trim_converged": tr.trim["converged"], **kw}
    if not tr.ok:
        res["skipped"] = "trim left the envelope"
    return res


def elevator_step(spec, alt, cas, ic, delta, out_dir) -> Dict[str, Any]:
    name = f"b1_{int(alt)}m_{int(cas)}kt_elev{delta:+.2f}"
    tr = Trimmed(spec, alt, cas, ic, out_dir, name)
    try:
        res = _base(tr, name, pull=delta)
        if not tr.ok:
            return res
        fl = tr.fl
        t0, nz0, n0 = fl.t, fl.state()["nz_g"], len(fl.rows)
        elev = max(-1.0, min(1.0, tr.elevator + ELEVATOR_PULL_SIGN * delta))
        stop = None
        while fl.t - t0 < STEP_S - 1e-9:
            row = fl.raw(_wings_level_aileron(fl.state()), elev, 0.0, tr.throttle)
            stop = _abort(row)
            if stop:
                break
        rows = fl.rows[n0:]
        late = [r for r in rows if r["t_s"] - t0 >= 1.5]
        nz_ext = max(rows, key=lambda r: r["nz_g"] * (1 if delta > 0 else -1))
        q_ext = max(rows, key=lambda r: r["q_degps"] * (1 if delta > 0 else -1))
        nz_late = _mean(late, "nz_g")
        res.update(
            elevator_cmd=elev, elevator_saturated=abs(elev) >= 1.0, stopped=stop, flown_s=fl.t - t0,
            nz0_g=nz0, nz_peak_g=nz_ext["nz_g"], nz_peak_t_s=nz_ext["t_s"] - t0, nz_1p5_3s_g=nz_late,
            nz_t63_s=_rise_time(rows, t0, "nz_g", nz0, nz_late) if late else None,
            q_peak_degps=q_ext["q_degps"], alpha_max_deg=max(r["alpha_deg"] for r in rows),
            alpha_min_deg=min(r["alpha_deg"] for r in rows),
            cas_end_kt=rows[-1]["cas_kt"], dh_m=rows[-1]["h_m"] - rows[0]["h_m"],
        )
        return res
    finally:
        tr.fl.close()


def aileron_step(spec, alt, cas, ic, delta, out_dir) -> Dict[str, Any]:
    name = f"b2_{int(alt)}m_{int(cas)}kt_ail{delta:+.2f}"
    tr = Trimmed(spec, alt, cas, ic, out_dir, name)
    try:
        res = _base(tr, name, aileron=delta)
        if not tr.ok:
            return res
        fl = tr.fl
        t0, phi0, n0 = fl.t, fl.state()["phi_deg"], len(fl.rows)
        stop, t45, t90 = None, None, None
        while fl.t - t0 < STEP_S - 1e-9:
            row = fl.raw(delta, tr.elevator, 0.0, tr.throttle)
            bank = abs(row["phi_deg"] - phi0)
            if t45 is None and bank >= 45.0:
                t45 = fl.t - t0
            if bank >= ROLL_STOP_BANK_DEG:
                t90 = fl.t - t0
                break
            stop = _abort(row)
            if stop:
                break
        rows = fl.rows[n0:]
        sgn = 1.0 if delta > 0 else -1.0
        p_pk = max(rows, key=lambda r: sgn * r["p_degps"])
        res.update(
            stopped=stop, flown_s=fl.t - t0, p_peak_degps=p_pk["p_degps"], p_peak_t_s=p_pk["t_s"] - t0,
            p_t63_s=_rise_time(rows, t0, "p_degps", 0.0, p_pk["p_degps"]),
            t_bank45_s=t45, t_bank90_s=t90, phi_end_deg=rows[-1]["phi_deg"],
            beta_max_abs_deg=max(abs(r["beta_deg"]) for r in rows),
            nz_min_g=min(r["nz_g"] for r in rows), nz_max_g=max(r["nz_g"] for r in rows),
        )
        return res
    finally:
        tr.fl.close()


def rudder_step(spec, alt, cas, ic, delta, out_dir) -> Dict[str, Any]:
    name = f"b3_{int(alt)}m_{int(cas)}kt_rud{delta:+.2f}"
    tr = Trimmed(spec, alt, cas, ic, out_dir, name)
    try:
        res = _base(tr, name, rudder=delta)
        if not tr.ok:
            return res
        fl = tr.fl
        t0, n0 = fl.t, len(fl.rows)
        stop = None
        while fl.t - t0 < STEP_S - 1e-9:
            row = fl.raw(_wings_level_aileron(fl.state()), tr.elevator, delta, tr.throttle)
            stop = _abort(row)
            if stop:
                break
        rows = fl.rows[n0:]
        late = [r for r in rows if r["t_s"] - t0 >= 2.0]
        b_pk = max(rows, key=lambda r: abs(r["beta_deg"]))
        r_pk = max(rows, key=lambda r: abs(r["r_degps"]))
        res.update(
            stopped=stop, flown_s=fl.t - t0, beta_peak_deg=b_pk["beta_deg"], beta_peak_t_s=b_pk["t_s"] - t0,
            beta_2_3s_deg=_mean(late, "beta_deg"), r_peak_degps=r_pk["r_degps"], r_2_3s_degps=_mean(late, "r_degps"),
            phi_max_abs_deg=max(abs(r["phi_deg"]) for r in rows),
            aileron_max_abs=max(abs(r["aileron_cmd"]) for r in rows),
            dpsi_deg=_wrap(rows[-1]["psi_deg"] - rows[0]["psi_deg"]),
        )
        return res
    finally:
        tr.fl.close()


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def turn(spec, alt, cas, ic, throttle, n, out_dir) -> Dict[str, Any]:
    name = f"b4_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}_n{n:g}"
    tr = Trimmed(spec, alt, cas, ic, out_dir, name)
    try:
        res = _base(tr, name, throttle=throttle, n_target=n)
        if not tr.ok:
            return res
        fl = tr.fl
        t0 = fl.t
        pull = ELEVATOR_PULL_SIGN * tr.elevator  # the trim elevator, in pull units
        integral = 0.0
        elev = tr.elevator
        stop = None
        total = TURN_RAMP_S + TURN_SETTLE_S + TURN_WINDOW_S
        n_win0 = None
        while fl.t - t0 < total - 1e-9:
            el = fl.t - t0
            n_t = 1.0 + (n - 1.0) * min(1.0, el / TURN_RAMP_S)
            phi_t = math.degrees(math.acos(1.0 / n_t))
            row = fl.state()
            err = n_t - row["nz_g"]
            integral = max(-5.0, min(5.0, integral + err * DT))
            want = ELEVATOR_PULL_SIGN * (pull + NZ_KP * err + NZ_KI * integral)
            elev = max(elev - NZ_SLEW, min(elev + NZ_SLEW, max(-1.0, min(1.0, want))))
            if n_win0 is None and el >= TURN_RAMP_S + TURN_SETTLE_S - 1e-9:
                n_win0 = len(fl.rows)
            th_now = tr.throttle if el < TURN_RAMP_S - 1e-9 else throttle
            row = fl.raw(_bank_aileron(row, phi_t), elev, 0.0, th_now)
            stop = _abort(row)
            if stop:
                break
        w = fl.rows[n_win0:] if n_win0 is not None else []
        if stop or len(w) < 6:
            res.update(stopped=stop, flown_s=fl.t - t0, reached=False)
            return res
        ws = ba.window_stats(w)
        nz_mean = _mean(w, "nz_g")
        psi = [w[0]["psi_deg"]]
        for prev, r in zip(w, w[1:]):
            psi.append(psi[-1] + _wrap(r["psi_deg"] - prev["psi_deg"]))
        turn_rate = ba._slope([r["t_s"] for r in w], psi)
        res.update(
            stopped=None, flown_s=fl.t - t0,
            reached=(nz_mean >= n - TURN_REACH_TOL_G
                     and sum(1 for r in w if abs(r["elevator_cmd"]) >= 0.999) < 0.5 * len(w)),
            nz_mean_g=nz_mean, nz_std_g=math.sqrt(sum((r["nz_g"] - nz_mean) ** 2 for r in w) / len(w)),
            ps_mps=ws["ps_mps"], dcas_dt_kt_s=ws["dcas_dt_kt_s"], cas_mean_kt=_mean(w, "cas_kt"),
            tas_mean_mps=ws["tas_mps_mean"], gamma_mean_deg=_mean(w, "gamma_deg"), phi_mean_deg=_mean(w, "phi_deg"),
            alpha_mean_deg=_mean(w, "alpha_deg"), alpha_max_deg=max(r["alpha_deg"] for r in w),
            turn_rate_degps=turn_rate,
            elevator_saturated_frac=sum(1 for r in w if abs(r["elevator_cmd"]) >= 0.999) / len(w),
        )
        return res
    finally:
        tr.fl.close()


def sustained(turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The load factor where Ps crosses 0, linear in the measured mean nz
    between the two reached turns around the crossing, with its turn rate
    and CAS; the highest mean nz reached; and the highest mean nz flown at
    all (a turn not reached is limited by the elevator / the FCS alpha
    limit, so that value is the instantaneous limit at that speed)."""
    pts = sorted(((t["nz_mean_g"], t) for t in turns if t.get("reached")), key=lambda p: p[0])
    flown = [t for t in turns if "nz_mean_g" in t]
    out: Dict[str, Any] = {
        "nz_reached_max": max((n for n, _ in pts), default=None),
        "nz_flown_max": max((t["nz_mean_g"] for t in flown), default=None),
        "limited": any(not t["reached"] for t in flown),
    }
    for (n1, a), (n2, b) in zip(pts, pts[1:]):
        if a["ps_mps"] >= 0.0 > b["ps_mps"]:
            f = a["ps_mps"] / (a["ps_mps"] - b["ps_mps"])
            out["n_sustained"] = n1 + f * (n2 - n1)
            out["turn_rate_degps"] = a["turn_rate_degps"] + f * (b["turn_rate_degps"] - a["turn_rate_degps"])
            out["cas_kt"] = a["cas_mean_kt"] + f * (b["cas_mean_kt"] - a["cas_mean_kt"])
            return out
    if pts and all(t["ps_mps"] >= 0.0 for _, t in pts):
        out["n_sustained"] = f">={pts[-1][0]:.2f} (Ps >= 0 up to the highest n reached)"
    elif pts and pts[0][1]["ps_mps"] < 0.0:
        out["n_sustained"] = f"<{pts[0][0]:.2f} (Ps < 0 at the lowest n reached)"
    else:
        out["n_sustained"] = "no turn reached"
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="batch_b_handling.py", allow_abbrev=False,
        description="Batch B controlled-plant measurement (handling): elevator, aileron and rudder steps and "
                    "banked turns from a level trim on an altitude x CAS grid, CAS capped at 500 kt. Plant, "
                    "fuel mode, gear mode and output directory are required (Freeze Gate C).",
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
    if any(c > CAS_LIMIT_KT or c < ba.CAS_SWEEP_BOTTOM_KT for c in args.cas_kt):
        ap.error(f"--cas-kt must be within [{ba.CAS_SWEEP_BOTTOM_KT:g}, {CAS_LIMIT_KT:g}] kt (Batch B, as Batch A)")
    if any(not 3000.0 <= a <= 12000.0 for a in args.altitudes_m):
        ap.error("--altitudes-m must be within [3000, 12000] m (50 / 600 m belong to Batch C)")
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
    announce("batch_b_handling", spec, out_dir)
    manifest.update(
        ic={"lat_deg": ba.LAT_DEG, "lon_deg": ba.LON_DEG, "psi_deg": ba.PSI_DEG,
            "ic_v_kts_meaning": spec.physics(SIM_HZ)["ic_vc_kts"],
            "calibration": f"tools/batch_a_longitudinal.py calibrate_ic (within {ba.CAL_TOL_KT} kt CAS)",
            "trim": "tools/batch_a_longitudinal.py trim (unchanged)",
            "batch_a_module_sha256": ba_sha256()},
        settings={
            "altitudes_m": args.altitudes_m, "cell_cas_kt": args.cas_kt, "elevator_steps": ELEVATOR_STEPS,
            "aileron_steps": AILERON_STEPS, "rudder_steps": RUDDER_STEPS, "turn_throttles": TURN_THROTTLES,
            "turn_load_factors": TURN_LOAD_FACTORS, "step_s": STEP_S, "roll_stop_bank_deg": ROLL_STOP_BANK_DEG,
            "nz_abort_g": NZ_ABORT_G, "cas_cap_kt": ba.CAS_CAP_KT, "cas_floor_kt": ba.CAS_FLOOR_KT,
            "turn": {"ramp_s": TURN_RAMP_S, "settle_s": TURN_SETTLE_S, "window_s": TURN_WINDOW_S,
                     "reach_tol_g": TURN_REACH_TOL_G, "nz_kp": NZ_KP, "nz_ki": NZ_KI, "nz_slew": NZ_SLEW,
                     "roll_kp": ROLL_KP, "roll_kd": ROLL_KD},
            "elevator_pull_sign": ELEVATOR_PULL_SIGN, "aileron_roll_sign": AILERON_ROLL_SIGN,
            "perturb_elevator": PERTURB_ELEVATOR, "platform": sys.platform,
        },
    )
    try:
        _run(spec, args, out_dir, manifest)
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def ba_sha256() -> str:
    from tools.probe_plant import file_sha256
    return file_sha256(ba.__file__)


def _run(spec, args, out_dir: Path, manifest: RunManifest) -> None:
    require_claimed_out_dir(out_dir)
    models: List[Dict[str, Any]] = []
    cells: List[Dict[str, Any]] = []
    for alt in args.altitudes_m:
        for cas in args.cas_kt:
            ic = ba.calibrate_ic(spec, alt, cas)
            cell: Dict[str, Any] = {"alt_m": alt, "cas_kt": cas, "ic": ic}
            cell["elevator"] = [elevator_step(spec, alt, cas, ic, d, out_dir) for d in ELEVATOR_STEPS]
            cell["aileron"] = [aileron_step(spec, alt, cas, ic, d, out_dir) for d in AILERON_STEPS]
            cell["rudder"] = [rudder_step(spec, alt, cas, ic, d, out_dir) for d in RUDDER_STEPS]
            cell["turns"] = {}
            cell["sustained"] = {}
            for th in TURN_THROTTLES:
                ts = []
                for n in TURN_LOAD_FACTORS:
                    ts.append(turn(spec, alt, cas, ic, th, n, out_dir))
                    # a cap stop while accelerating is not a limit: more n, more drag
                    if not ts[-1].get("reached") and not str(ts[-1].get("stopped") or "").startswith("CAS"):
                        break
                cell["turns"][f"{th:.2f}"] = ts
                cell["sustained"][f"{th:.2f}"] = sustained(ts)
            cells.append(cell)
            s1 = cell["sustained"]["1.00"]
            print(f"[cell {alt:g} m {cas:g} kt] full-pull nz peak {cell['elevator'][3].get('nz_peak_g', float('nan')):.2f} g, "
                  f"p peak {cell['aileron'][2].get('p_peak_degps', float('nan')):.1f} deg/s, sustained n (AB) "
                  f"{s1.get('n_sustained')}")
    model = same_aircraft_model(_MODELS)
    manifest.update(aircraft_model=model)
    (out_dir / "results.json").write_text(json.dumps({"plant": spec.plant, "fuel_mode": spec.fuel_mode,
                                                      "gear_mode": spec.gear_mode, "cells": cells},
                                                     indent=1, default=float) + "\n", encoding="utf-8")
    (out_dir / "summary.txt").write_text("\n".join(summary_lines(spec, model, manifest, cells)) + "\n",
                                         encoding="utf-8")
    print(f"Wrote {out_dir / 'results.json'} and summary.txt")


def _f(x, fmt="{:.2f}") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (fmt.format(x) if not isinstance(x, str) else x)


def summary_lines(spec, model, manifest, cells) -> List[str]:
    L = [f"batch_b_handling.py summary -- {manifest.data['started_at'][:10]}",
         f"plant={spec.plant} fuel_mode={spec.fuel_mode} gear_mode={spec.gear_mode}; every experiment from a "
         "level trim (Batch A); nz = arena internal convention (+1 level); CAS cap "
         f"{ba.CAS_CAP_KT:.0f} kt, |nz| abort {NZ_ABORT_G:g} g",
         "", "--- B1 elevator steps (3 s; + pull, - push; wings held level, throttle at trim) ---",
         "alt_m | cas_kt | step | elev_cmd | nz_peak | t_peak_s | nz_1.5-3s | nz_t63_s | q_peak_degps | "
         "alpha_max | alpha_min | cas_end | dh_m | note"]
    for c in cells:
        for s in c["elevator"]:
            if "skipped" in s:
                L.append(f"{c['alt_m']:g} | {c['cas_kt']:g} | {s['pull']:+.2f} | SKIPPED: {s['skipped']}")
                continue
            L.append(" | ".join([f"{c['alt_m']:g}", f"{c['cas_kt']:g}", f"{s['pull']:+.2f}", f"{s['elevator_cmd']:+.3f}",
                                 _f(s["nz_peak_g"]), _f(s["nz_peak_t_s"]), _f(s["nz_1p5_3s_g"]), _f(s["nz_t63_s"]),
                                 _f(s["q_peak_degps"], "{:+.1f}"), _f(s["alpha_max_deg"], "{:.1f}"),
                                 _f(s["alpha_min_deg"], "{:.1f}"), _f(s["cas_end_kt"], "{:.1f}"),
                                 _f(s["dh_m"], "{:+.1f}"), s["stopped"] or ""]))
    L += ["", "--- B2 aileron steps (elevator and throttle at trim; until |bank| 90 deg or 3 s) ---",
          "alt_m | cas_kt | step | p_peak_degps | t_peak_s | p_t63_s | t_bank45_s | t_bank90_s | beta_max_abs | "
          "nz range | note"]
    for c in cells:
        for s in c["aileron"]:
            if "skipped" in s:
                L.append(f"{c['alt_m']:g} | {c['cas_kt']:g} | {s['aileron']:+.2f} | SKIPPED")
                continue
            L.append(" | ".join([f"{c['alt_m']:g}", f"{c['cas_kt']:g}", f"{s['aileron']:+.2f}",
                                 _f(s["p_peak_degps"], "{:+.1f}"), _f(s["p_peak_t_s"]), _f(s["p_t63_s"]),
                                 _f(s["t_bank45_s"]), _f(s["t_bank90_s"]), _f(s["beta_max_abs_deg"]),
                                 f"{s['nz_min_g']:.2f}..{s['nz_max_g']:.2f}", s["stopped"] or ""]))
    L += ["", "--- B3 rudder steps (3 s; wings held level by the roll loop) ---",
          "alt_m | cas_kt | step | beta_peak_deg | t_peak_s | beta_2-3s | r_peak_degps | r_2-3s | dpsi_deg | "
          "phi_max_abs | aileron_max_abs | note"]
    for c in cells:
        for s in c["rudder"]:
            if "skipped" in s:
                L.append(f"{c['alt_m']:g} | {c['cas_kt']:g} | {s['rudder']:+.2f} | SKIPPED")
                continue
            L.append(" | ".join([f"{c['alt_m']:g}", f"{c['cas_kt']:g}", f"{s['rudder']:+.2f}",
                                 _f(s["beta_peak_deg"], "{:+.2f}"), _f(s["beta_peak_t_s"]),
                                 _f(s["beta_2_3s_deg"], "{:+.2f}"), _f(s["r_peak_degps"], "{:+.2f}"),
                                 _f(s["r_2_3s_degps"], "{:+.2f}"), _f(s["dpsi_deg"], "{:+.2f}"),
                                 _f(s["phi_max_abs_deg"]), _f(s["aileron_max_abs"]), s["stopped"] or ""]))
    L += ["", "--- B4 banked turns (bank acos(1/n), nz held by a PI loop; Ps over the 1.5 s window; the sweep "
          "stops at the first n not reached, a CAS-cap stop excepted) ---",
          "alt_m | cas_kt | throttle | n | reached | nz_mean | nz_std | Ps | dCAS/dt kt/s | cas_mean | "
          "turn_rate_degps | alpha_mean | elev_sat_frac"]
    for c in cells:
        for th, ts in c["turns"].items():
            for s in ts:
                if "skipped" in s:
                    L.append(f"{c['alt_m']:g} | {c['cas_kt']:g} | {th} | {s['n_target']:g} | SKIPPED")
                    continue
                if s.get("stopped"):
                    L.append(f"{c['alt_m']:g} | {c['cas_kt']:g} | {th} | {s['n_target']:g} | stopped: {s['stopped']}")
                    continue
                L.append(" | ".join([f"{c['alt_m']:g}", f"{c['cas_kt']:g}", th, f"{s['n_target']:g}",
                                     "yes" if s["reached"] else "NO", _f(s["nz_mean_g"]), _f(s["nz_std_g"], "{:.3f}"),
                                     _f(s["ps_mps"], "{:+.1f}"), _f(s["dcas_dt_kt_s"], "{:+.2f}"),
                                     _f(s["cas_mean_kt"], "{:.1f}"), _f(s["turn_rate_degps"], "{:.2f}"),
                                     _f(s["alpha_mean_deg"], "{:.1f}"), _f(s["elevator_saturated_frac"], "{:.2f}")]))
    L += ["", "--- B4 summary: sustained load factor (Ps = 0) and highest n reached ---",
          "alt_m | cas_kt | throttle | n_sustained | turn_rate_degps | cas_kt_at_it | nz_reached_max | "
          "nz_flown_max (instantaneous if limited) | limited"]
    for c in cells:
        for th, s in c["sustained"].items():
            ns = s.get("n_sustained")
            L.append(" | ".join([f"{c['alt_m']:g}", f"{c['cas_kt']:g}", th, _f(ns), _f(s.get("turn_rate_degps")),
                                 _f(s.get("cas_kt"), "{:.0f}"), _f(s.get("nz_reached_max")),
                                 _f(s.get("nz_flown_max")), "yes" if s["limited"] else "no"]))
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


if __name__ == "__main__":
    main()
