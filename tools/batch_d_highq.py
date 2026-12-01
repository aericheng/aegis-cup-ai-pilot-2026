"""Batch D tooling: high-q, over-G boundary and speed ceiling (physics
measurement, NOT a competition controller).

**Formal Batch D measurements run on Windows only** (freeze manifest
"平台範圍"; user decision 2026-10-09): on any other platform this tool
refuses everything but ``--smoke`` (short low-q runs at 350 kt, throttle
0.3, checked to stay <= 30 kPa and <= 420 kt, that exercise the code path). Off-Windows output is labelled non-canonical.

Experiments (``--experiment``):

  open_loop  THE FIRST formal measurement. Built directly at (altitude,
             CAS) -- at high q the level-flight alpha is near the ic's 0, so
             the start is close to trim -- the nz loop settles SETTLE_S, then
             the stick is FROZEN at the elevator it reached (fixed stick:
             JSBSim's FCS still in the loop, the probe's controller out of
             it), throttle fixed, wings held by nothing (aileron 0). An
             optional elevator doublet (+d for DOUBLET_S, -d for DOUBLET_S)
             excites the short period. Over OPEN_LOOP_S: nz and pitch-rate
             oscillation amplitude per window, growth ratio, frequency and a
             log-decrement damping estimate, classified damped / sustained /
             growing. If the 52-61 kPa oscillation the 10-05 probes saw is
             the aircraft's, it shows here with no controller in the loop;
             if it damps, it was the probe.
  envelope   Full-aft-stick steps across q: the high-q nz envelope. Per
             (altitude, CAS) one pull segment: the same settle as open_loop,
             then the stick steps to full aft (ELEVATOR_PULL_SIGN * 1) and
             holds PULL_HOLD_S, aileron on the wings-level loop (Batch B's
             B1 step), throttle fixed. Peak nz and its time, the 1.5-3 s mean
             nz, pitch rate, alpha, elevator surface, and the ticks over the
             9 G line by the organizer's rule: |nz| > OVERG_G on a 60 Hz
             tick (docs/arena-spec.md:125; open_loop's over_g_ticks keeps
             its own nz >= OVERG_G), with the nz of the first one (its
             sign: a crossing on the pull side or on the push side).
  overg      The smallest pull step reaching OVERG_G (the HOST's 9 G line:
             at least one tick over it, as in envelope) per (altitude, CAS).
             A step is ``delta`` stick units from the elevator the settle
             reached, in the pull direction, clamped to full aft (Batch B's
             B1 convention), flown as in envelope. Every
             coarse step k / OVERG_COARSE (k = 1..OVERG_COARSE) is flown --
             the nz-vs-step curve, with two checks: whether every coarse
             step above the first one reaching OVERG_G reaches it too, and
             the largest fall of the peak nz between coarse steps -- then
             OVERG_REFINE bisection steps inside the first coarse interval
             that reached OVERG_G narrow it to (lo, hi] of width
             1 / (OVERG_COARSE * 2**OVERG_REFINE). Every reading is "within
             the PULL_HOLD_S hold"; a peak on the hold's last tick is
             flagged (nz may have gone on rising).
  settle     Only the settle the other experiments start with, per
             (altitude, CAS): no fixed-stick or pull phase after it (D3a
             measures the qsched settle itself with it). Records the
             settle's residual (settle_metrics), the stick it reached and
             where it took the aircraft (settle_path_metrics: CAS at its end
             and the drift from the ic's measured CAS, qbar and Mach at its
             end, gamma at its end, the lowest nz, the height change).
  ceiling    Level acceleration at a fixed throttle with the q-scheduled
             loop, from 500 kt: the level speed ceiling (the runner: D3 C3,
             docs/batch-d-ceiling-c3-2026-10-12.md; it needs --settle qsched
             and takes no --doublets). Per (altitude, CAS) one segment from
             a fresh plant (ceiling), one loop from tick 0: qsched_step with
             QSCHED_CEILING on the last row, the wings-level aileron loop,
             rudder 0, the run's throttle; the elevator sent is the loop's
             command, plus ELEVATOR_PULL_SIGN * ceiling_doublet(tick - 210)
             from tick CEILING_ENGAGE_TICK on. Its first 210 ticks are the
             qsched settle bit for bit. The stops are decided row by row
             (CeilingMonitor: a non-finite nz, h, CAS, gamma, qbar, TAS or u
             stops first, then S4 > S1 > S2 > S3 on the same row) and the C0
             scans re-read the whole record after the flight: they must
             agree, else the run fails. The whole segment's 60 Hz record
             goes to SETTLE_CSV_DIR/<segment>.csv (the settle CSV's
             columns). Fixed in D3 C0 and used as they are: from tick
             CEILING_ENGAGE_TICK (the settle's end) nz_ref = clip(1 +
             CEILING_K_GAMMA * (0 - gamma deg), 0, 3); Ps from the energy
             height h + V^2 / (2 g) per CEILING_PS_BIN_KT CAS bin (ps_bins,
             from ps_start_index); and the stop conditions (pure detectors,
             unit-tested on synthetic signals):
               S1 oscillation (s1_oscillation): 60 Hz nz minus its trailing
                  1 s mean, 1 s windows (not overlapping), peak-to-peak >=
                  CEILING_S1_P2P_G in CEILING_S1_WINDOWS consecutive windows;
                  a CEILING_DOUBLET doublet every CEILING_DOUBLET_PERIOD_S
                  (DOUBLET_S each side, ceiling_doublet) keeps it excited;
               S2 thrust limit (s2_thrust_limit): a_eq = g * Ps / V over the
                  trailing CEILING_AEQ_WINDOW_S below CEILING_DVDT (m/s^2);
                  the first a_eq below CEILING_DVDT_NOTE is recorded;
               S3 the time limit CEILING_MAX_S (--smoke: SMOKE_CEILING_S);
               S4 abort, not a result (s4_abort): _abort's limits, |u|
                  touching the loop's u_max, and after CEILING_ABORT_AFTER_S
                  |h - h0| > CEILING_DH_ABORT_M or |gamma| >
                  CEILING_GAMMA_ABORT_DEG.

Every segment is a fresh plant that starts with the same settle and records
the settle's residual (settle_metrics; its last SETTLE_TAIL_S is the state
the stick freezes or the pull starts from; the ceiling records it over its
first QSCHED_SETTLE_TICKS rows). Whether a cell's settle
converged is a reading rule of the run's pre-registration, not decided
here: the tool flies every cell the same way. ``--settle`` picks the settle
(module setting SETTLE_MODE, reset by every main()):

  fixed   (default) _settle: the nz PI loop to 1 g (Batch B's gains) for
          SETTLE_S, the start D1, D2 and D4 flew. This path's flying,
          results, settings, segment names and summaries are what they were
          before D3 C0 (the pre-registration re-runs prove it bit for bit).
  qsched  _settle_qsched (D3 C0, docs/batch-d-d3-c0-2026-10-11.md):
          QSCHED_SETTLE_S of qsched_step with QSCHED_D3 from the ic -- pilot
          nz averaged over the last 6 ticks (the first reading fills the
          buffer) into an integral-only loop, ki = 0.4 * min(1, (65 kPa /
          qbar)^3) on the integrand (qbar of the same row), |u| <= 0.2,
          elevator = ELEVATOR_PULL_SIGN * u slewed 0.04 per tick within
          +-1, the gamma term off -- wings level, rudder 0, throttle fixed,
          _abort and the tick-0 perturbation as in fixed. Every segment
          also writes the settle's 60 Hz CSV (SETTLE_CSV_DIR/<segment>.csv:
          the plant row and the controller's inputs and state on every
          settle tick; the csv/ CSV keeps every 6th tick) and records
          settle_path and settle_qsched (its gate_pass is for reference
          only: the pre-registration's R1 decides; the gate constants are
          in the settings). Same segment names as fixed. The ceiling runs
          in this mode only (its loop is this settle's, carried on).

Every segment stops early (and says so) at |nz| > NZ_ABORT_G, below
CRASH_ALT_M or above CAS_HARD_CAP_KT.

Plant and output (Freeze Gate C): --plant, --fuel-mode, --gear-mode, --out
required; run_manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from arena.agents.directions import ELEVATOR_PULL_SIGN  # noqa: E402
from tools import batch_a_longitudinal as ba  # noqa: E402
from tools import batch_b_handling as bb  # noqa: E402
from tools.probe_plant import (  # noqa: E402
    RunManifest, add_plant_arguments, announce, file_sha256, physics_summary_lines, prepare_out_dir,
    require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

SIM_HZ = ba.SIM_HZ
DT = ba.DT
EXPERIMENTS = ("open_loop", "envelope", "overg", "settle", "ceiling")
IMPLEMENTED = ("open_loop", "envelope", "overg", "settle", "ceiling")
PULL_EXPERIMENTS = ("envelope", "overg")

# Formal grid defaults (Windows): the q band the 10-05 probes oscillated in
# (52-61 kPa) and around it, up to the 970 kt the arena has seen.
FORMAL_ALTITUDES_M: Tuple[float, ...] = (3249.0, 6000.0, 8000.0)
FORMAL_CAS_KT: Tuple[float, ...] = (500.0, 600.0, 650.0, 700.0, 750.0, 800.0, 850.0, 900.0, 970.0)
SMOKE_ALTITUDE_M = 4500.0
SMOKE_CAS_KT = 350.0
SMOKE_THROTTLE = 0.3  # about level-flight thrust: keeps the smoke run low-q (max AB would accelerate)
SMOKE_CAS_LIMIT_KT = 400.0
SMOKE_QBAR_LIMIT_PA = 30000.0

SETTLE_S = 2.0
SETTLE_TAIL_S = 0.6  # settle_metrics' tail, the D1 analysis' time window (at 60 Hz): the state the stick freezes / the pull starts from
OPEN_LOOP_S = 20.0
SMOKE_OPEN_LOOP_S = 5.0
DOUBLET_S = 0.2
DEFAULT_DOUBLETS: Tuple[float, ...] = (0.0, 0.05)
WINDOWS_S: Tuple[Tuple[float, float], ...] = ((0.0, 5.0), (5.0, 10.0), (10.0, 20.0))
GROWING_RATIO = 2.0
DAMPED_RATIO = 0.5

OVERG_G = 9.0
PULL_HOLD_S = 3.0  # Batch B's STEP_S
PULL_LATE_FROM_S = 1.5  # Batch B's nz_1p5_3s_g window: from 1.5 s to the end of the hold
OVERG_COARSE = 8  # coarse steps k / 8 stick units, k = 1..8
OVERG_REFINE = 4  # bisection steps inside the first coarse interval reaching OVERG_G: width 1 / 128
NZ_ABORT_G = 15.0
CRASH_ALT_M = 50.0
CAS_HARD_CAP_KT = 1000.0
PERTURB_ELEVATOR = 0.0

# --settle: the module setting the two settle call sites (open_loop, pull) and the settle experiment dispatch
# on; main() sets it on every call (as PERTURB_ELEVATOR), so one run's mode never leaks into the next.
SETTLE_MODES: Tuple[str, ...] = ("fixed", "qsched")
SETTLE_MODE = "fixed"

# The q-scheduled settle (--settle qsched). D3 C0 (docs/batch-d-d3-c0-2026-10-11.md; proposal
# docs/batch-d-d3-proposal-2026-10-11.md section 1; the user's decision, TASK-STATE.md "10-11 04:40 使用者定案：
# D3 設計"): written in one commit with the R1 gate constants and the ceiling's gamma term and stop conditions,
# before any qsched run at a D3 cell, and never tuned on a run.
QSCHED_SETTLE_S = 3.5  # Q2: 3 tau_fs + 2 tau_cl + 0.6 s, rounded up to 0.5 s (proposal 1.2)
QSCHED_SETTLE_TICKS = int(round(QSCHED_SETTLE_S * SIM_HZ))  # 210 ticks
SETTLE_CSV_DIR = "csv60"  # qsched: the settle's 60 Hz CSV, <out>/csv60/<segment>.csv
SETTLE_CSV_CONTROLLER_COLUMNS: Tuple[str, ...] = (
    "ctl_tick", "ctl_in_nz_g", "ctl_in_qbar_pa", "ctl_in_gamma_deg", "ctl_nz_ma_g", "ctl_ki", "ctl_nz_ref_g",
    "ctl_u", "ctl_elevator_cmd")
# R1, the settle gate (D2's inclusion standard, carried into the qsched settings): a run passes when the settle
# flew all QSCHED_SETTLE_TICKS ticks without a stop and its residual over the last GATE_TAIL_TICKS ticks, every
# 60 Hz tick (settle_metrics' nz_dev_tail_g, not the 10 Hz CSV), is at or below GATE_NZ_DEV_G; a cell converges
# when its main, 1e-12 and 1e-6 runs all pass. The tool's gate_pass is per run and for reference only.
GATE_NZ_DEV_G = 0.15
GATE_TAIL_TICKS = int(round(SETTLE_TAIL_S * SIM_HZ))  # 36

# The ceiling (proposal section 5; Q5, Q6). Fixed here in C0; the ceiling's runner and pre-registration come
# later and change none of these.
CEILING_K_GAMMA = 0.15  # g per deg of flight-path error: Batch C's LEVEL_K_GAMMA (tools/batch_c_lowspeed.py)
CEILING_ENGAGE_TICK = QSCHED_SETTLE_TICKS  # the gamma term engages when the settle ends: tick 210
CEILING_S1_WINDOW_TICKS = SIM_HZ  # S1: 1 s windows, not overlapping, of nz minus its trailing 1 s mean
CEILING_S1_P2P_G = 0.05  # S1: peak-to-peak at or above it ...
CEILING_S1_WINDOWS = 3  # ... in 3 consecutive windows stops the run
CEILING_DOUBLET = 1e-4  # S1's excitation (stick units, pull side first, DOUBLET_S each side) ...
CEILING_DOUBLET_PERIOD_S = 2.0  # ... every 2 s from the engagement
CEILING_AEQ_WINDOW_S = 10.0  # S2: a_eq = g * Ps / V over the trailing 10 s, evaluated every whole second
CEILING_DVDT = 0.01  # m/s^2: S2 stops when a_eq falls below it (10-04 precedent: 10 s mean TAS change < 0.1 m/s)
CEILING_DVDT_NOTE = 0.05  # m/s^2: the first a_eq below it is recorded, not a stop
CEILING_PS_BIN_KT = 10.0  # Ps per 10 kt CAS bin
CEILING_PS_START_G = 0.15  # Ps and S2 start at the first 36-tick window from the engagement within it of nz_ref
CEILING_MAX_S = 600.0  # S3: the time limit, seconds since the ic
CEILING_ABORT_AFTER_S = 10.0  # S4: the height and gamma limits apply from t_s > 10 s
CEILING_DH_ABORT_M = 150.0  # S4: |h - h0| above it
CEILING_GAMMA_ABORT_DEG = 1.0  # S4: |gamma| above it


class QschedConfig(NamedTuple):
    """The constants of qsched_step (D3 C0)."""
    ki0: float = 0.4  # stick per g*s at and below q_ref_pa: Batch B's NZ_KI, the D1 / D2 settle's ki
    q_ref_pa: float = 65000.0  # the highest qbar with a recorded converged settle (D1 3,249 m / 650 kt, 64.99 kPa)
    exponent: int = 3  # ki = ki0 * min(1, (q_ref_pa / qbar) ** exponent)
    ma_ticks: int = 6  # pilot nz averaged over the last 6 ticks: the 60 Hz average's first zero is 10 Hz
    u_max: float = 0.2  # the integral u (stick units) within +-u_max: 3 x the largest recorded trim, rounded up
    slew: float = 0.04  # largest command change per tick: Batch B's NZ_SLEW
    out_max: float = 1.0  # the command within +-out_max
    k_gamma: float = 0.0  # g per deg of flight-path error in nz_ref (D3: 0; the ceiling: CEILING_K_GAMMA)
    gamma_from_tick: int = CEILING_ENGAGE_TICK  # the gamma term acts from this tick on
    nz_ref_min_g: float = 0.0  # nz_ref within [0, 3] g, as Batch C's level controller
    nz_ref_max_g: float = 3.0
    dt: float = DT


QSCHED_D3 = QschedConfig()  # the settle: k_gamma 0, nz_ref 1 on every tick
QSCHED_CEILING = QschedConfig(k_gamma=CEILING_K_GAMMA)  # the ceiling: the same, plus the gamma term from tick 210

# The ceiling's runner (D3 C3, docs/batch-d-ceiling-c3-2026-10-12.md): written after D3a and D3b, before any
# ceiling run at a ceiling cell. It adds what the runner needs and changes none of the C0 constants above.
SMOKE_CEILING_S = 60.0  # --smoke: the ceiling's time limit in place of CEILING_MAX_S (S3; 10 % of it, >= 30 s)
CEILING_STOP_ORDER: Tuple[str, ...] = ("non-finite", "S4", "S1", "S2", "S3")  # several on one row: the first is it
CEILING_GUARD_FIELDS: Tuple[str, ...] = ("nz_g", "h_m", "cas_kt", "gamma_deg", "qbar_pa", "tas_mps")  # and the u
CEILING_DESCRIPTIVE_G: Tuple[float, ...] = (0.05, 0.15)  # S1's descriptive quantity (proposal section 5, :161)


class NotCanonicalPlatform(SystemExit):
    pass


# --------------------------------------------------------------------------
# Oscillation analysis (pure; unit-tested on synthetic signals)
# --------------------------------------------------------------------------
def half_cycle_amplitudes(t: Sequence[float], x: Sequence[float]) -> Tuple[List[float], List[float]]:
    """The signal minus its mean, cut at zero crossings: each half cycle's
    peak |value| and the time of that peak. The first and last (partial)
    half cycles and any below 1e-3 of the largest are dropped."""
    if len(x) < 3:
        return [], []
    m = sum(x) / len(x)
    y = [v - m for v in x]
    amps, times, best, best_t, sign = [], [], 0.0, None, None
    for ti, v in zip(t, y):
        s = v > 0
        if sign is None:
            sign = s
        if s != sign:
            if best_t is not None:
                amps.append(best)
                times.append(best_t)
            best, best_t, sign = 0.0, None, s
        if abs(v) > best:
            best, best_t = abs(v), ti
    if best_t is not None:
        amps.append(best)
        times.append(best_t)
    # the first and the last half cycle are cut by the window: partial
    amps, times = amps[1:-1], times[1:-1]
    floor = 1e-3 * max(amps) if amps else 0.0
    keep = [(a, tt) for a, tt in zip(amps, times) if a > floor]
    return [a for a, _ in keep], [tt for _, tt in keep]


def oscillation(t: Sequence[float], x: Sequence[float]) -> Dict[str, Any]:
    """Frequency (from half-cycle peak spacing), growth ratio (last three
    half-cycle amplitudes over the first three), log-decrement damping
    ratio (mean over successive full cycles) and a class."""
    amps, times = half_cycle_amplitudes(t, x)
    out: Dict[str, Any] = {"half_cycles": len(amps)}
    if len(amps) < 4:
        out["class"] = "no oscillation" if (not amps or max(amps) < 1e-6) else "too few cycles"
        out["amp_max"] = max(amps) if amps else 0.0
        return out
    span = times[-1] - times[0]
    freq = (len(amps) - 1) / (2.0 * span) if span > 0 else float("nan")
    first, last = sum(amps[:3]) / 3.0, sum(amps[-3:]) / 3.0
    ratio = last / first if first > 0 else float("inf")
    decs = [math.log(amps[i] / amps[i + 2]) for i in range(len(amps) - 2) if amps[i] > 0 and amps[i + 2] > 0]
    delta = sum(decs) / len(decs) if decs else float("nan")
    zeta = delta / math.sqrt(4.0 * math.pi ** 2 + delta ** 2) if decs else float("nan")
    cls = "growing" if ratio > GROWING_RATIO else ("damped" if ratio < DAMPED_RATIO else "sustained")
    out.update(freq_hz=freq, growth_ratio=ratio, log_decrement=delta, damping_ratio=zeta, amp_first=first,
               amp_last=last, amp_max=max(amps), **{"class": cls})
    return out


# --------------------------------------------------------------------------
# The q-scheduled loop (pure; golden vectors and a control-law replay test it)
# --------------------------------------------------------------------------
def qsched_init() -> Dict[str, Any]:
    """qsched_step's state before the first tick: the buffer empty, u 0 and the command 0 (as _settle's
    loop_elev)."""
    return {"tick": 0, "buf": (), "u": 0.0, "elev": 0.0}


def qsched_step(state: Dict[str, Any], row: Dict[str, float], cfg: QschedConfig) -> Dict[str, Any]:
    """One tick of the q-scheduled nz loop. Pure: returns the next state and leaves ``state`` as it was.

    ``row`` is the last plant row (fl.state(): the previous tick's row; on the first tick the ic). In order:
      1. the buffer keeps the last cfg.ma_ticks pilot nz readings (row["nz_g"], the quantity the R1 gate
         reads); on the first tick (empty buffer) the first reading fills every slot;
      2. nz_ma = (((((b0 + b1) + b2) + b3) + b4) + b5) / ma_ticks, b0 the oldest, added left to right;
      3. ki = ki0 if qbar <= q_ref_pa, else ki0 * (q_ref_pa / qbar) ** exponent, qbar = row["qbar_pa"] of the
         same row: ki0 * min(1, (q_ref_pa / qbar) ** exponent) for qbar > 0, and never above ki0;
      4. nz_ref = 1.0 before tick cfg.gamma_from_tick; from it clip(1 + k_gamma * (0 - row["gamma_deg"]),
         nz_ref_min_g, nz_ref_max_g) (1.0 when k_gamma is 0);
      5. u = clip(u + ki * (nz_ref - nz_ma) * dt, -u_max, u_max): integral only (kp 0), the schedule
         multiplies the integrand, so a change of qbar never makes the command jump;
      6. elev = clip(clip(ELEVATOR_PULL_SIGN * u, -out_max, out_max), elev - slew, elev + slew).
    Returns {"tick": the next tick, "buf", "u", "elev": this tick's command, "nz_ma", "ki", "nz_ref"}."""
    nz = row["nz_g"]
    buf = (nz,) * cfg.ma_ticks if not state["buf"] else state["buf"][1:] + (nz,)
    total = buf[0]
    for v in buf[1:]:
        total += v
    nz_ma = total / cfg.ma_ticks
    qbar = row["qbar_pa"]
    ki = cfg.ki0 if qbar <= cfg.q_ref_pa else cfg.ki0 * (cfg.q_ref_pa / qbar) ** cfg.exponent
    tick = state["tick"]
    nz_ref = 1.0
    if tick >= cfg.gamma_from_tick:
        nz_ref = max(cfg.nz_ref_min_g, min(cfg.nz_ref_max_g, 1.0 + cfg.k_gamma * (0.0 - row["gamma_deg"])))
    u = max(-cfg.u_max, min(cfg.u_max, state["u"] + ki * (nz_ref - nz_ma) * cfg.dt))
    want = ELEVATOR_PULL_SIGN * u
    prev = state["elev"]
    elev = max(prev - cfg.slew, min(prev + cfg.slew, max(-cfg.out_max, min(cfg.out_max, want))))
    return {"tick": tick + 1, "buf": buf, "u": u, "elev": elev, "nz_ma": nz_ma, "ki": ki, "nz_ref": nz_ref}


def qsched_gate_pass(rows: Sequence[Dict[str, float]], stopped: Optional[str]) -> bool:
    """R1 on one run, for reference only (the pre-registration's R1 decides, over the main, 1e-12 and 1e-6
    runs), from the settle's 60 Hz rows (rows[i] is tick i + 1) and its stop reason: the settle flew all
    QSCHED_SETTLE_TICKS ticks without a stop, the nz of every one of its last GATE_TAIL_TICKS rows is a finite
    float, and their max |nz - 1| (settle_metrics' nz_dev_tail_g) is at or below GATE_NZ_DEV_G. Every tail
    value is checked because max() skips a NaN that is not its first item: settle_metrics' nz_dev_tail_g alone
    can read finite with a NaN inside the tail."""
    if stopped or len(rows) != QSCHED_SETTLE_TICKS:
        return False
    tail = [r["nz_g"] for r in rows[-GATE_TAIL_TICKS:]]
    return (all(isinstance(v, float) and math.isfinite(v) for v in tail)
            and max(abs(v - 1.0) for v in tail) <= GATE_NZ_DEV_G)


def settle_path_metrics(rows: Sequence[Dict[str, float]], cas0_kt: float) -> Dict[str, Any]:
    """Where the settle took the aircraft, from its 60 Hz rows (rows[i] is tick i + 1) and ``cas0_kt``, the CAS
    the ic calibration read on the built aircraft (measured_cas0_kt): CAS at the settle's last row and its drift
    from cas0_kt, qbar, Mach and the flight-path angle there, the lowest nz over the settle and the height
    change from its first to its last row."""
    if not rows:
        return {"ticks": 0}
    end = rows[-1]
    return {"cas_end_kt": end["cas_kt"], "cas_drift_kt": end["cas_kt"] - cas0_kt,
            "qbar_end_kpa": end["qbar_pa"] / 1000.0, "mach_end": end["mach"], "gamma_end_deg": end["gamma_deg"],
            "nz_min_g": min(r["nz_g"] for r in rows), "dh_m": end["h_m"] - rows[0]["h_m"]}


# --------------------------------------------------------------------------
# The ceiling's stop conditions and Ps (pure; fixed in D3 C0, unit-tested on
# synthetic signals; the ceiling runner comes later and uses them as they are)
# --------------------------------------------------------------------------
def ceiling_doublet(k: int) -> float:
    """S1's excitation k ticks after the gamma term engaged (k = tick - CEILING_ENGAGE_TICK): +CEILING_DOUBLET
    for DOUBLET_S, -CEILING_DOUBLET for DOUBLET_S, then 0, every CEILING_DOUBLET_PERIOD_S; 0 before the
    engagement. Stick units in the pull direction: the runner adds ELEVATOR_PULL_SIGN * this to the loop's
    command, as open_loop's doublet."""
    if k < 0:
        return 0.0
    side = int(round(DOUBLET_S * SIM_HZ))
    phase = k % int(round(CEILING_DOUBLET_PERIOD_S * SIM_HZ))
    return CEILING_DOUBLET if phase < side else (-CEILING_DOUBLET if phase < 2 * side else 0.0)


def s1_window_p2p(nz: Sequence[float], w0: int) -> float:
    """S1's reading of the 1 s window starting at index w0 of 60 Hz pilot nz: each tick's nz minus the mean of
    the CEILING_S1_WINDOW_TICKS ticks before it, peak to peak over the window's CEILING_S1_WINDOW_TICKS ticks.
    Needs w0 >= CEILING_S1_WINDOW_TICKS and the whole window in ``nz``."""
    n = CEILING_S1_WINDOW_TICKS
    if w0 < n or w0 + n > len(nz):
        raise ValueError(f"S1 window at {w0} needs {n} ticks before it and {n} in it ({len(nz)} ticks)")
    d = [nz[k] - sum(nz[k - n:k]) / n for k in range(w0, w0 + n)]
    return max(d) - min(d)


def s1_oscillation(nz: Sequence[float], start: int) -> Dict[str, Any]:
    """S1 (oscillation) over 60 Hz pilot nz: consecutive 1 s windows (not overlapping) from index ``start``
    (the engagement, CEILING_ENGAGE_TICK in the ceiling run), each read by s1_window_p2p; S1 stops at the end of
    the first run of CEILING_S1_WINDOWS consecutive windows each >= CEILING_S1_P2P_G. ``onset`` is the index of
    that run's first tick (its t, CAS, qbar and Mach are S1's reading), ``stop_index`` the run's last tick;
    both None when it never stops. ``p2p`` lists the windows read (up to the stop)."""
    n = CEILING_S1_WINDOW_TICKS
    p2p: List[float] = []
    run = 0
    for w0 in range(start, len(nz) - n + 1, n):
        p2p.append(s1_window_p2p(nz, w0))
        run = run + 1 if p2p[-1] >= CEILING_S1_P2P_G else 0
        if run == CEILING_S1_WINDOWS:
            return {"stop": True, "onset": w0 - (CEILING_S1_WINDOWS - 1) * n, "stop_index": w0 + n - 1, "p2p": p2p}
    return {"stop": False, "onset": None, "stop_index": None, "p2p": p2p}


def a_eq(rows: Sequence[Dict[str, float]]) -> float:
    """The equivalent level acceleration over ``rows`` (one window, m/s^2): G_MPS2 * Ps / V, Ps the least-squares
    slope of the energy height h + V^2 / (2 g) (batch_a window_stats' ps_mps, tools/batch_a_longitudinal.py),
    V the window's mean TAS."""
    st = ba.window_stats(rows)
    return ba.G_MPS2 * st["ps_mps"] / st["tas_mps_mean"]


def s2_thrust_limit(rows: Sequence[Dict[str, float]], start: int) -> Dict[str, Any]:
    """S2 (thrust limit) over 60 Hz rows from index ``start`` (ps_start_index): a_eq over the trailing
    CEILING_AEQ_WINDOW_S, evaluated at the end of every whole second from start + CEILING_AEQ_WINDOW_S on.
    ``note_index``: the first evaluation with a_eq < CEILING_DVDT_NOTE (recorded, not a stop); ``stop_index``:
    the first with a_eq < CEILING_DVDT, where S2 stops. Both are the window's last row, None when not reached;
    ``a_eq`` lists (index, a_eq) of every evaluation up to the stop."""
    w = int(round(CEILING_AEQ_WINDOW_S * SIM_HZ))
    out: Dict[str, Any] = {"note_index": None, "stop_index": None, "a_eq": []}
    for end in range(start + w - 1, len(rows), SIM_HZ):
        a = a_eq(rows[end - w + 1:end + 1])
        out["a_eq"].append((end, a))
        if out["note_index"] is None and a < CEILING_DVDT_NOTE:
            out["note_index"] = end
        if a < CEILING_DVDT:
            out["stop_index"] = end
            break
    return out


def ps_start_index(nz: Sequence[float], nz_ref: Sequence[float], engage: int) -> Optional[int]:
    """Where Ps (ps_bins) and S2 start: the first index k >= ``engage`` whose GATE_TAIL_TICKS-tick window
    (k - 35 .. k; it may reach back into the settle) has max |nz - nz_ref| <= CEILING_PS_START_G; None when no
    window does. ``nz_ref`` is qsched_step's nz_ref on each tick (1.0 in the settle)."""
    n = GATE_TAIL_TICKS
    for k in range(max(engage, n - 1), len(nz)):
        if max(abs(nz[i] - nz_ref[i]) for i in range(k - n + 1, k + 1)) <= CEILING_PS_START_G:
            return k
    return None


def ps_bins(rows: Sequence[Dict[str, float]], start: int) -> List[Dict[str, Any]]:
    """Ps per CEILING_PS_BIN_KT bin of CAS (edges on multiples of it) over the 60 Hz rows from index ``start``:
    for each bin the first contiguous pass through it (at least 6 rows, as Batch A's sweep), batch_a's
    window_stats over that pass (ps_mps: the slope of h + V^2 / (2 g)) with ``bin_kt`` and ``a_eq_mps2``."""
    rows = list(rows[start:])
    if not rows:
        return []
    b = CEILING_PS_BIN_KT
    edge, top = math.floor(min(r["cas_kt"] for r in rows) / b) * b, max(r["cas_kt"] for r in rows)
    bins = []
    while edge <= top:
        b0, b1 = edge, edge + b
        i0 = next((i for i, r in enumerate(rows) if b0 <= r["cas_kt"] < b1), None)
        if i0 is not None:
            run = []
            for r in rows[i0:]:
                if not b0 <= r["cas_kt"] < b1:
                    break
                run.append(r)
            if len(run) >= 6:
                st = ba.window_stats(run)
                st.update(bin_kt=[b0, b1], a_eq_mps2=ba.G_MPS2 * st["ps_mps"] / st["tas_mps_mean"])
                bins.append(st)
        edge = b1
    return bins


def s4_abort(row: Dict[str, float], u: float, h0_m: float, cfg: QschedConfig = QSCHED_CEILING) -> Optional[str]:
    """S4 (abort: not a ceiling result) on one row of the ceiling run, row["t_s"] the time since the ic and
    ``u`` the loop's integral after that tick: _abort's limits (|nz| > NZ_ABORT_G, below CRASH_ALT_M, above
    CAS_HARD_CAP_KT); |u| touching cfg.u_max; for t_s > CEILING_ABORT_AFTER_S, |h - h0_m| > CEILING_DH_ABORT_M
    (h0_m: the cell's altitude) or |gamma| > CEILING_GAMMA_ABORT_DEG. Returns the reason or None."""
    stop = _abort(row)
    if stop:
        return stop
    if abs(u) >= cfg.u_max:
        return f"|u| {abs(u):.4f} touched {cfg.u_max:g}"
    if row["t_s"] > CEILING_ABORT_AFTER_S:
        dh = row["h_m"] - h0_m
        if abs(dh) > CEILING_DH_ABORT_M:
            return f"|h - h0| {abs(dh):.1f} m > {CEILING_DH_ABORT_M:g} m after {CEILING_ABORT_AFTER_S:g} s"
        if abs(row["gamma_deg"]) > CEILING_GAMMA_ABORT_DEG:
            return (f"|gamma| {abs(row['gamma_deg']):.3f} deg > {CEILING_GAMMA_ABORT_DEG:g} deg after "
                    f"{CEILING_ABORT_AFTER_S:g} s")
    return None


# --------------------------------------------------------------------------
# The ceiling's stops decided row by row (D3 C3; pure: unit-tested on synthetic
# signals against the C0 scans above, which it calls piece by piece)
# --------------------------------------------------------------------------
def _is_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def ceiling_nonfinite(row: Dict[str, float], u: float) -> List[str]:
    """The runner's non-finite guard (D3 C3; not one of C0's stop conditions): the CEILING_GUARD_FIELDS of ``row``
    whose value is not a finite number, then "u" when the loop's integral is not. These are what S1-S4 read (nz,
    h, CAS, gamma, qbar, TAS, u); abs(NaN) > 15 is False, so s4_abort alone lets a NaN through."""
    bad = [k for k in CEILING_GUARD_FIELDS if not _is_finite(row[k])]
    if not _is_finite(u):
        bad.append("u")
    return bad


def _same(a: Any, b: Any) -> bool:
    """Exact equality for the monitor / scan check: floats bit for bit in value (NaN equals NaN, -0.0 is not 0.0),
    lists and tuples item by item, dicts key by key, anything else by type and ==."""
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


class CeilingMonitor:
    """The ceiling's stop conditions, decided row by row while the segment flies (D3 C3). Pure: it keeps what
    push() is given and calls only the C0 pieces (s4_abort, s1_window_p2p, a_eq) on it; nothing is built, flown
    or written. ``h0_m``: the cell's altitude (S4); ``max_ticks``: S3's limit in rows.

    push(row, nz_ref, u) takes rows[i], the plant row after tick i (i: the number of rows pushed before it), the
    nz_ref tick i's qsched_step used (log[i]["ctl_nz_ref_g"]) and u, its integral after tick i. Every row runs
    all of these, also the row another one stops on, so the record equals the C0 scans over the same rows:
      non-finite  ceiling_nonfinite(row, u) is not empty;
      S4          s4_abort(row, u, h0_m);
      S1          row i completes a window, w0 = i - 59 >= engage with (w0 - engage) % 60 == 0: its
                  s1_window_p2p(nz, w0) is appended; CEILING_S1_WINDOWS consecutive windows >= CEILING_S1_P2P_G
                  stop, onset = the first one's w0 (s1_oscillation(nz, engage));
      Ps start    while there is none and i >= engage: max |nz - nz_ref| over i - 35 .. i <= CEILING_PS_START_G
                  makes i the start p (ps_start_index(nz, nz_ref, engage));
      S2          with a start p, at i = p + 599 + 60 j: a_eq(rows[i - 599 .. i]) is appended; the first one below
                  CEILING_DVDT_NOTE is the note, the first below CEILING_DVDT stops (s2_thrust_limit(rows, p));
      S3          i = max_ticks - 1.
    The run stops on the first row where any of them trips: ``reason`` is the first of CEILING_STOP_ORDER among
    them, ``triggered`` lists them all in that order as (condition, detail). Per row O(1), apart from the Ps
    start's 36-row window (until it is found) and, once a second, S1's window (60 x 60 terms) and S2's a_eq (600
    rows): the C0 scans called on the growing record every row would cost O(n^2)."""

    def __init__(self, h0_m: float, max_ticks: int, engage: int = CEILING_ENGAGE_TICK) -> None:
        if max_ticks < 1:
            raise ValueError(f"max_ticks {max_ticks} < 1")
        self.h0_m, self.max_ticks, self.engage = h0_m, max_ticks, engage
        self.rows: List[Dict[str, float]] = []
        self.nz: List[float] = []
        self.nz_ref: List[float] = []
        self.s1_p2p: List[float] = []
        self.s1_run = 0
        self.s1_onset: Optional[int] = None
        self.s1_stop_index: Optional[int] = None
        self.ps_start: Optional[int] = None
        self.s2_a_eq: List[Tuple[int, float]] = []
        self.s2_note_index: Optional[int] = None
        self.s2_stop_index: Optional[int] = None
        self.stop_index: Optional[int] = None
        self.reason: Optional[str] = None
        self.triggered: List[Tuple[str, str]] = []

    def push(self, row: Dict[str, float], nz_ref: float, u: float) -> Optional[str]:
        """Row i; returns the stop reason when the run stops on it, else None. Nothing is pushed after a stop."""
        if self.stop_index is not None:
            raise RuntimeError(f"CeilingMonitor.push after the stop on row {self.stop_index}")
        i = len(self.rows)
        self.rows.append(row)
        self.nz.append(row["nz_g"])
        self.nz_ref.append(nz_ref)
        hits: List[Tuple[str, str]] = []
        bad = ceiling_nonfinite(row, u)
        if bad:
            hits.append(("non-finite", "not finite: " + ", ".join(bad)))
        s4 = s4_abort(row, u, self.h0_m)
        if s4:
            hits.append(("S4", s4))
        n = CEILING_S1_WINDOW_TICKS
        w0 = i - n + 1
        if w0 >= self.engage and (w0 - self.engage) % n == 0:
            self.s1_p2p.append(s1_window_p2p(self.nz, w0))
            self.s1_run = self.s1_run + 1 if self.s1_p2p[-1] >= CEILING_S1_P2P_G else 0
            if self.s1_run == CEILING_S1_WINDOWS:
                self.s1_onset, self.s1_stop_index = w0 - (CEILING_S1_WINDOWS - 1) * n, i
                hits.append(("S1", f"peak-to-peak >= {CEILING_S1_P2P_G:g} g in {CEILING_S1_WINDOWS} consecutive "
                                   f"1 s windows from row {self.s1_onset}"))
        m = GATE_TAIL_TICKS
        if self.ps_start is None and i >= max(self.engage, m - 1):
            if max(abs(self.nz[j] - self.nz_ref[j]) for j in range(i - m + 1, i + 1)) <= CEILING_PS_START_G:
                self.ps_start = i
        w, p = int(round(CEILING_AEQ_WINDOW_S * SIM_HZ)), self.ps_start
        if p is not None and i >= p + w - 1 and (i - (p + w - 1)) % SIM_HZ == 0:
            a = a_eq(self.rows[i - w + 1:i + 1])
            self.s2_a_eq.append((i, a))
            if self.s2_note_index is None and a < CEILING_DVDT_NOTE:
                self.s2_note_index = i
            if a < CEILING_DVDT:
                self.s2_stop_index = i
                hits.append(("S2", f"a_eq {a:.6f} m/s^2 < {CEILING_DVDT:g} m/s^2 over the last "
                                   f"{CEILING_AEQ_WINDOW_S:g} s"))
        if i == self.max_ticks - 1:
            hits.append(("S3", f"the time limit, {self.max_ticks} rows ({self.max_ticks / SIM_HZ:g} s)"))
        if not hits:
            return None
        self.triggered = sorted(hits, key=lambda h: CEILING_STOP_ORDER.index(h[0]))
        self.stop_index, self.reason = i, self.triggered[0][0]
        return self.reason


class CeilingScanMismatch(RuntimeError):
    """The ceiling's row-by-row stops and the C0 scans over the whole record disagree: a tool error, the run
    fails."""


def ceiling_rescan(rows: Sequence[Dict[str, float]], nz_ref: Sequence[float], us: Sequence[float],
                   h0_m: float) -> Dict[str, Any]:
    """The C0 scans over a ceiling segment's whole 60 Hz record (rows[i] the plant row after tick i, nz_ref[i] and
    us[i] that tick's nz_ref and u), run once after the flight: s1_oscillation(nz, CEILING_ENGAGE_TICK),
    ps_start_index(nz, nz_ref, CEILING_ENGAGE_TICK), s2_thrust_limit(rows, p) from that start p (None without
    one), and the first row where the non-finite guard or s4_abort(rows[i], us[i], h0_m) trips (None: none)."""
    nz = [r["nz_g"] for r in rows]
    p = ps_start_index(nz, nz_ref, CEILING_ENGAGE_TICK)
    return {"s1": s1_oscillation(nz, CEILING_ENGAGE_TICK), "ps_start": p,
            "s2": s2_thrust_limit(rows, p) if p is not None else None,
            "first_nonfinite": next((i for i, (r, u) in enumerate(zip(rows, us)) if ceiling_nonfinite(r, u)), None),
            "first_s4": next((i for i, (r, u) in enumerate(zip(rows, us)) if s4_abort(r, u, h0_m)), None)}


def ceiling_mismatches(mon: CeilingMonitor, scans: Dict[str, Any]) -> List[str]:
    """Where the monitor's record differs from ceiling_rescan's over the rows it saw (empty: they agree): it
    stopped on the last row; S1's windows, onset and stop row; the Ps start; S2's evaluations, note and stop row;
    the conditions that tripped on the stop row (the scans say which: the guard's and S4's first rows, S1's and
    S2's stop rows are the last row, S3 when the last row is max_ticks - 1) and the reason, their first."""
    out: List[str] = []

    def check(what: str, mine: Any, scan: Any) -> None:
        if not _same(mine, scan):
            out.append(f"{what}: monitor {mine!r}, scan {scan!r}")

    last = len(mon.rows) - 1
    s1 = scans["s1"]
    s2 = scans["s2"] if scans["s2"] is not None else {"note_index": None, "stop_index": None, "a_eq": []}
    check("stop row", mon.stop_index, last)
    check("S1 p2p", mon.s1_p2p, s1["p2p"])
    check("S1 onset", mon.s1_onset, s1["onset"])
    check("S1 stop row", mon.s1_stop_index, s1["stop_index"])
    check("Ps start", mon.ps_start, scans["ps_start"])
    check("S2 a_eq", mon.s2_a_eq, s2["a_eq"])
    check("S2 note row", mon.s2_note_index, s2["note_index"])
    check("S2 stop row", mon.s2_stop_index, s2["stop_index"])
    for what, first in (("first non-finite row", scans["first_nonfinite"]), ("first S4 row", scans["first_s4"])):
        if first is not None:
            check(what, last, first)  # the monitor stopped on the last row: the scan's first trip must be that row
    want = [c for c, hit in (("non-finite", scans["first_nonfinite"] is not None),
                             ("S4", scans["first_s4"] is not None), ("S1", s1["stop"]),
                             ("S2", s2["stop_index"] is not None), ("S3", last == mon.max_ticks - 1)) if hit]
    check("triggered", [c for c, _ in mon.triggered], want)
    check("reason", mon.reason, want[0] if want else None)
    return out


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
class Flight(bb.HFlight):
    def raw(self, aileron, elevator, rudder, throttle):
        if self.tick == 0:
            elevator += PERTURB_ELEVATOR - bb.PERTURB_ELEVATOR
        return super().raw(aileron, elevator, rudder, throttle)


_MODELS: List[Dict[str, Any]] = []


def _abort(row) -> Optional[str]:
    if abs(row["nz_g"]) > NZ_ABORT_G:
        return f"|nz| {row['nz_g']:.2f} g > {NZ_ABORT_G:g} g"
    if row["h_m"] < CRASH_ALT_M:
        return f"below {CRASH_ALT_M:g} m"
    if row["cas_kt"] > CAS_HARD_CAP_KT:
        return f"CAS {row['cas_kt']:.1f} kt > {CAS_HARD_CAP_KT:g} kt"
    return None


def _build(spec, alt, cas, out_dir, name) -> Tuple[Flight, Dict[str, Any]]:
    ic = ba.calibrate_ic(spec, alt, cas)
    fl = Flight(spec, alt, ic["ic_v_kts"], out_dir / "csv" / f"{name}.csv")
    _MODELS.append(fl.model)
    return fl, ic


def _settle(fl: Flight, throttle: float) -> Tuple[float, Optional[str]]:
    """The start every experiment shares: from the ic, the nz loop to 1 g
    with the wings level for SETTLE_S. Returns the elevator it reached and
    the abort reason (None when it ran the whole SETTLE_S)."""
    loop_elev = 0.0
    integral = 0.0
    stop = None
    while fl.t < SETTLE_S - 1e-9:  # nz loop to 1 g, wings level
        row = fl.state()
        err = 1.0 - row["nz_g"]
        integral = max(-5.0, min(5.0, integral + err * DT))
        want = ELEVATOR_PULL_SIGN * (bb.NZ_KP * err + bb.NZ_KI * integral)
        loop_elev = max(loop_elev - bb.NZ_SLEW, min(loop_elev + bb.NZ_SLEW, max(-1.0, min(1.0, want))))
        row = fl.raw(bb._wings_level_aileron(row), loop_elev, 0.0, throttle)
        stop = _abort(row)
        if stop:
            break
    return loop_elev, stop


def _settle_qsched(fl: Flight, throttle: float) -> Tuple[float, Optional[str]]:
    """--settle qsched (D3 C0): the q-scheduled start, in place of _settle, with its signature and return.
    From the ic, QSCHED_SETTLE_TICKS ticks (QSCHED_SETTLE_S): qsched_step with QSCHED_D3 on the last row, the
    wings level, rudder 0, the run's throttle, _abort after every tick (and the tick-0 perturbation in
    Flight.raw), as _settle. Returns the last command (the elevator the settle reached) and the abort reason
    (None when it ran every tick). The controller's per-tick record (inputs and state) is left in
    ``fl.qsched_log`` for _qsched_settle_record."""
    state = qsched_init()
    log: List[Dict[str, Any]] = []
    stop = None
    for k in range(QSCHED_SETTLE_TICKS):
        row = fl.state()
        state = qsched_step(state, row, QSCHED_D3)
        log.append({"ctl_tick": k, "ctl_in_nz_g": row["nz_g"], "ctl_in_qbar_pa": row["qbar_pa"],
                    "ctl_in_gamma_deg": row["gamma_deg"], "ctl_nz_ma_g": state["nz_ma"], "ctl_ki": state["ki"],
                    "ctl_nz_ref_g": state["nz_ref"], "ctl_u": state["u"], "ctl_elevator_cmd": state["elev"]})
        row = fl.raw(bb._wings_level_aileron(row), state["elev"], 0.0, throttle)
        stop = _abort(row)
        if stop:
            break
    fl.qsched_log = log
    return state["elev"], stop


def write_settle_csv(path: Path, rows: Sequence[Dict[str, float]], log: Sequence[Dict[str, Any]]) -> None:
    """The settle's 60 Hz CSV: one line per settle tick, the plant row after the tick (Batch B's CSV columns,
    as the csv/ CSV) and then the controller's record of that tick (SETTLE_CSV_CONTROLLER_COLUMNS: its inputs,
    read from the row before, and its state). Written once, into the run's claimed output directory."""
    require_claimed_out_dir(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(bb.CSV_COLUMNS + SETTLE_CSV_CONTROLLER_COLUMNS)
        for row, c in zip(rows, log):
            w.writerow([row[k] for k in bb.CSV_COLUMNS] + [c[k] for k in SETTLE_CSV_CONTROLLER_COLUMNS])


def _qsched_settle_record(fl: Flight, stopped: Optional[str], out_dir: Path, name: str) -> Dict[str, Any]:
    """qsched only, right after _settle_qsched: writes the settle's 60 Hz CSV (SETTLE_CSV_DIR/<name>.csv) and
    returns the segment's ``settle_qsched``: that CSV's path relative to the run, gate_pass (qsched_gate_pass,
    for reference only), the largest |u|, the ticks with |u| at the clamp and the ticks the slew limited."""
    log = fl.qsched_log
    rows = fl.rows[:len(log)]
    rel = f"{SETTLE_CSV_DIR}/{name}.csv"
    write_settle_csv(out_dir / SETTLE_CSV_DIR / f"{name}.csv", rows, log)
    c = QSCHED_D3
    return {"csv60": rel, "gate_pass": qsched_gate_pass(rows, stopped),
            "u_abs_max": max(abs(e["ctl_u"]) for e in log) if log else None,
            "u_clamp_ticks": sum(1 for e in log if abs(e["ctl_u"]) >= c.u_max),
            "slew_limited_ticks": sum(1 for e in log if e["ctl_elevator_cmd"] != max(
                -c.out_max, min(c.out_max, ELEVATOR_PULL_SIGN * e["ctl_u"])))}


def settle_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """The settle's residual from its rows (rows[i] is tick i + 1): max
    |nz - 1| over the whole settle and over its last SETTLE_TAIL_S (the
    tail), and over the tail the elevator command's peak-to-peak and the
    max |pitch rate|. The tail spans the D1 analysis' window (t in (1.4,
    2.0] s for a full settle) but takes every 60 Hz tick, so nz_dev_tail_g
    >= the D1 numbers; nz_dev_tail_10hz_g takes only the tail's CSV ticks
    (tick % LOG_EVERY_N_TICKS == 0: ticks 90, 96, ..., 120), as D1 did."""
    if not rows:
        return {"ticks": 0}
    first = max(0, len(rows) - int(round(SETTLE_TAIL_S * SIM_HZ)))
    tail = rows[first:]
    csv_tail = [r for i, r in enumerate(rows) if i >= first and (i + 1) % ba.LOG_EVERY_N_TICKS == 0]
    return {"ticks": len(rows), "nz_end_g": rows[-1]["nz_g"],
            "nz_dev_max_g": max(abs(r["nz_g"] - 1.0) for r in rows),
            "nz_dev_tail_g": max(abs(r["nz_g"] - 1.0) for r in tail),
            "nz_dev_tail_10hz_g": max(abs(r["nz_g"] - 1.0) for r in csv_tail) if csv_tail else None,
            "elevator_p2p_tail": max(r["elevator_cmd"] for r in tail) - min(r["elevator_cmd"] for r in tail),
            "q_abs_max_tail_degps": max(abs(r["q_degps"]) for r in tail)}


def open_loop(spec, alt, cas, throttle, doublet, duration, out_dir) -> Dict[str, Any]:
    name = f"d_open_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}_dbl{doublet:.3f}"
    fl, ic = _build(spec, alt, cas, out_dir, name)
    try:
        loop_elev, stop = (_settle_qsched if SETTLE_MODE == "qsched" else _settle)(fl, throttle)
        res: Dict[str, Any] = {"alt_m": alt, "cas_kt": cas, "measured_cas0_kt": ic["measured_cas_kt"],
                               "throttle": throttle, "doublet": doublet}
        if SETTLE_MODE == "qsched":
            res.update(settle_path=settle_path_metrics(fl.rows, ic["measured_cas_kt"]),
                       settle_qsched=_qsched_settle_record(fl, stop, out_dir, name))
        if stop:
            res.update(stopped=f"settle: {stop}", settle=settle_metrics(fl.rows))
            return res
        frozen = loop_elev
        t0, n0 = fl.t, len(fl.rows)
        while fl.t - t0 < duration - 1e-9:
            el = fl.t - t0
            d = doublet if 1.0 <= el < 1.0 + DOUBLET_S else (-doublet if 1.0 + DOUBLET_S <= el < 1.0 + 2 * DOUBLET_S
                                                            else 0.0)
            row = fl.raw(0.0, frozen + ELEVATOR_PULL_SIGN * d, 0.0, throttle)
            stop = _abort(row)
            if stop:
                break
        rows = fl.rows[n0:]
        res.update(stopped=stop, frozen_elevator_cmd=frozen, flown_s=fl.t - t0,
                   qbar0_kpa=rows[0]["qbar_pa"] / 1000.0, mach0=rows[0]["mach"],
                   qbar_max_kpa=max(r["qbar_pa"] for r in rows) / 1000.0,
                   cas_end_kt=rows[-1]["cas_kt"], dh_m=rows[-1]["h_m"] - rows[0]["h_m"],
                   nz_min_g=min(r["nz_g"] for r in rows), nz_max_g=max(r["nz_g"] for r in rows),
                   phi_max_abs_deg=max(abs(r["phi_deg"]) for r in rows),
                   over_g_ticks=sum(1 for r in rows if r["nz_g"] >= OVERG_G))
        exc_end = 1.0 + 2 * DOUBLET_S if doublet else 0.0
        post = [r for r in rows if r["t_s"] - t0 >= exc_end]
        res["nz_osc"] = oscillation([r["t_s"] for r in post], [r["nz_g"] for r in post])
        res["q_osc"] = oscillation([r["t_s"] for r in post], [r["q_degps"] for r in post])
        res["windows"] = {}
        for a, b in WINDOWS_S:
            w = [r for r in rows if a <= r["t_s"] - t0 < b]
            if len(w) >= 2:
                res["windows"][f"{a:g}-{b:g}s"] = {
                    "nz_p2p_g": max(r["nz_g"] for r in w) - min(r["nz_g"] for r in w),
                    "q_p2p_degps": max(r["q_degps"] for r in w) - min(r["q_degps"] for r in w),
                    "cas_mean_kt": sum(r["cas_kt"] for r in w) / len(w),
                    "qbar_mean_kpa": sum(r["qbar_pa"] for r in w) / len(w) / 1000.0}
        res["settle"] = settle_metrics(fl.rows[:n0])
        return res
    finally:
        fl.close()


def pull(spec, alt, cas, throttle, delta, out_dir, name) -> Dict[str, Any]:
    """One pull segment: a fresh plant at (alt, CAS), the settle, then the
    stick steps to the elevator the settle reached plus ``delta`` stick
    units in the pull direction, clamped to full aft (``delta`` None: full
    aft), and holds PULL_HOLD_S with the aileron on the wings-level loop and
    the throttle fixed."""
    fl, ic = _build(spec, alt, cas, out_dir, name)
    try:
        settled, stop = (_settle_qsched if SETTLE_MODE == "qsched" else _settle)(fl, throttle)
        res: Dict[str, Any] = {"segment": name, "alt_m": alt, "cas_kt": cas,
                               "measured_cas0_kt": ic["measured_cas_kt"], "throttle": throttle, "delta": delta,
                               "settle": settle_metrics(fl.rows)}
        if SETTLE_MODE == "qsched":
            res.update(settle_path=settle_path_metrics(fl.rows, ic["measured_cas_kt"]),
                       settle_qsched=_qsched_settle_record(fl, stop, out_dir, name))
        if stop:
            res.update(stopped=f"settle: {stop}")
            return res
        full = ELEVATOR_PULL_SIGN * 1.0
        cmd = full if delta is None else max(-1.0, min(1.0, settled + ELEVATOR_PULL_SIGN * delta))
        t0, nz0, n0 = fl.t, fl.state()["nz_g"], len(fl.rows)
        while fl.t - t0 < PULL_HOLD_S - 1e-9:
            row = fl.raw(bb._wings_level_aileron(fl.state()), cmd, 0.0, throttle)
            stop = _abort(row)
            if stop:
                break
        res.update(stopped=stop, settled_elevator_cmd=settled, elevator_cmd=cmd, full_aft=cmd == full,
                   flown_s=fl.t - t0, nz0_g=nz0, **hold_metrics(fl.rows[n0:], t0))
        return res
    finally:
        fl.close()


def hold_metrics(rows: Sequence[Dict[str, float]], t0: float) -> Dict[str, Any]:
    """A pull's hold from its 60 Hz rows (``t0``: the time the hold started).
    The peak is the first maximum of nz; ``peak_at_hold_end``: it is the last
    row, i.e. nz was still at its highest when the hold ended (or stopped).
    The 9 G line by the organizer's rule: a tick counts when |nz| > OVERG_G
    (docs/arena-spec.md:125); ``reached``: at least one such tick;
    ``first_over9_nz_g``: nz on the first one (negative: the line was first
    crossed on the push side, not by the pull)."""
    peak = max(rows, key=lambda r: r["nz_g"])
    over = [r for r in rows if abs(r["nz_g"]) > OVERG_G]
    late = [r for r in rows if r["t_s"] - t0 >= PULL_LATE_FROM_S]
    return dict(
        qbar0_kpa=rows[0]["qbar_pa"] / 1000.0, mach0=rows[0]["mach"], cas0_kt=rows[0]["cas_kt"],
        nz_peak_g=peak["nz_g"], nz_peak_t_s=peak["t_s"] - t0, peak_at_hold_end=peak is rows[-1],
        nz_min_g=min(r["nz_g"] for r in rows), reached=bool(over), over9_ticks=len(over),
        first_over9_t_s=over[0]["t_s"] - t0 if over else None, first_over9_nz_g=over[0]["nz_g"] if over else None,
        nz_1p5_3s_g=bb._mean(late, "nz_g") if late else None, nz_end_g=rows[-1]["nz_g"],
        q_peak_degps=max(r["q_degps"] for r in rows), alpha_max_deg=max(r["alpha_deg"] for r in rows),
        elevator_pos_min_deg=min(r["elevator_pos_deg"] for r in rows),
        elevator_pos_max_deg=max(r["elevator_pos_deg"] for r in rows),
        cas_at_peak_kt=peak["cas_kt"], qbar_at_peak_kpa=peak["qbar_pa"] / 1000.0, mach_at_peak=peak["mach"],
        cas_end_kt=rows[-1]["cas_kt"], dh_m=rows[-1]["h_m"] - rows[0]["h_m"],
        phi_max_abs_deg=max(abs(r["phi_deg"]) for r in rows))


def envelope(spec, alt, cas, throttle, out_dir) -> Dict[str, Any]:
    return pull(spec, alt, cas, throttle, None, out_dir, f"d_env_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}")


def settle_only(spec, alt, cas, throttle, out_dir) -> Dict[str, Any]:
    """--experiment settle: one segment that flies only the settle (SETTLE_MODE's: _settle or _settle_qsched)
    from a fresh plant at (alt, CAS), nothing after it. Records the settle's residual (settle_metrics), the
    elevator it reached (settled_elevator_cmd) and settle_path_metrics; qsched adds settle_qsched and the
    settle's 60 Hz CSV. ``stopped`` is "settle: <reason>" when the settle aborted, else None."""
    name = f"d_settle_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}"
    fl, ic = _build(spec, alt, cas, out_dir, name)
    try:
        settled, stop = (_settle_qsched if SETTLE_MODE == "qsched" else _settle)(fl, throttle)
        res: Dict[str, Any] = {"segment": name, "alt_m": alt, "cas_kt": cas, "measured_cas0_kt": ic["measured_cas_kt"],
                               "throttle": throttle, "stopped": f"settle: {stop}" if stop else None,
                               "settled_elevator_cmd": settled, "settle": settle_metrics(fl.rows),
                               "settle_path": settle_path_metrics(fl.rows, ic["measured_cas_kt"])}
        if SETTLE_MODE == "qsched":
            res["settle_qsched"] = _qsched_settle_record(fl, stop, out_dir, name)
        return res
    finally:
        fl.close()


def _settle_stopped(seg: Dict[str, Any]) -> bool:
    return str(seg.get("stopped") or "").startswith("settle")


def _undetermined(seg: Dict[str, Any]) -> Optional[str]:
    """Why a pull segment cannot say whether it reached OVERG_G (None: it
    can): its settle stopped, or its hold stopped for another reason than
    |nz| > NZ_ABORT_G (below CRASH_ALT_M, above CAS_HARD_CAP_KT) before any
    tick over the 9 G line."""
    stop = str(seg.get("stopped") or "")
    if stop.startswith("settle"):
        return "settle stopped"
    if stop and not stop.startswith("|nz|") and not seg.get("reached"):
        return "hold stopped"
    return None


def overg_search(measure: Callable[[float, str], Dict[str, Any]]) -> Dict[str, Any]:
    """The smallest pull step reaching OVERG_G, given ``measure(delta, tag)``
    (one pull segment; its ``reached``: a tick over the 9 G line). Every
    coarse step k / OVERG_COARSE is flown, k = 1..OVERG_COARSE, then
    OVERG_REFINE bisection steps inside the first coarse interval that
    reached OVERG_G. The answer is (lo, hi]: hi reached OVERG_G and lo did
    not (lo 0 is the settled 1 g, not flown).

    ``reached_monotone`` (None when no coarse step reached): False when a
    coarse step above the first one reaching OVERG_G does not reach it; the
    bisection still runs in the first such interval. ``coarse_peak_drop_g``:
    the largest fall of the peak nz between consecutive coarse steps whose
    holds both ran the whole PULL_HOLD_S (0: no such fall; a hold stopped at
    |nz| > NZ_ABORT_G keeps only the tick that crossed it, not its peak).
    A segment that cannot tell (_undetermined) ends the search with that
    status; in the bisection the last (lo, hi] that held is kept."""
    out: Dict[str, Any] = {"coarse": [], "refine": [], "first_coarse_k": None, "reached_monotone": None,
                           "coarse_peak_drop_g": None, "lo": None, "hi": None}
    for k in range(1, OVERG_COARSE + 1):
        seg = measure(k / OVERG_COARSE, f"c{k:02d}")
        out["coarse"].append(seg)
        why = _undetermined(seg)
        if why:
            out["status"] = why
            return out
    out["coarse_peak_drop_g"] = max([0.0] + [a["nz_peak_g"] - b["nz_peak_g"] for a, b in
                                             zip(out["coarse"], out["coarse"][1:])
                                             if not a.get("stopped") and not b.get("stopped")])
    reached = [bool(seg["reached"]) for seg in out["coarse"]]
    if True not in reached:
        out["status"] = "not reached"
        return out
    first = reached.index(True)
    lo, hi = first / OVERG_COARSE, (first + 1) / OVERG_COARSE
    out.update(first_coarse_k=first + 1, reached_monotone=all(reached[first:]), lo=lo, hi=hi)
    for j in range(OVERG_REFINE):
        mid = 0.5 * (lo + hi)
        seg = measure(mid, f"r{j + 1:02d}")
        out["refine"].append(seg)
        why = _undetermined(seg)
        if why:
            out["status"] = f"{why} in the bisection"
            return out
        if seg["reached"]:
            hi = mid
        else:
            lo = mid
        out.update(lo=lo, hi=hi)
    out["status"] = "reached"
    return out


def overg(spec, alt, cas, throttle, out_dir) -> Dict[str, Any]:
    base = f"d_overg_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}"
    res: Dict[str, Any] = {"alt_m": alt, "cas_kt": cas, "throttle": throttle}
    res.update(overg_search(lambda delta, tag: pull(spec, alt, cas, throttle, delta, out_dir, f"{base}_{tag}")))
    segs = res["coarse"] + res["refine"]
    first = segs[0]
    # every segment re-flies the same settle from the same ic: it must come out identical (None: one segment only)
    res["settle_reproduced"] = (None if len(segs) < 2 else
                                all(s["settle"] == first["settle"] and
                                    s.get("settled_elevator_cmd") == first.get("settled_elevator_cmd") for s in segs))
    res["settle"] = first["settle"]
    for key in ("measured_cas0_kt", "settled_elevator_cmd", "qbar0_kpa", "mach0"):
        res[key] = first.get(key)
    return res


def _ceiling_point(rows: Sequence[Dict[str, float]], i: Optional[int],
                   keys: Sequence[str] = ("t_s", "cas_kt", "qbar_kpa", "mach")) -> Optional[Dict[str, Any]]:
    """Row i of a ceiling record as {"index": i, then ``keys``} (qbar_kpa: qbar_pa / 1000); None when i is None."""
    if i is None:
        return None
    r = rows[i]
    out: Dict[str, Any] = {"index": i}
    for k in keys:
        out[k] = r["qbar_pa"] / 1000.0 if k == "qbar_kpa" else r[k]
    return out


def _nanmax(values) -> float:
    """max() that a NaN cannot hide in (max() skips a NaN that is not its first item): NaN when any value is."""
    vals = list(values)
    return float("nan") if any(v != v for v in vals) else max(vals)


def ceiling_nz_ref_dev(rows: Sequence[Dict[str, float]], nz_ref: Sequence[float],
                       start: Optional[int]) -> Optional[Dict[str, Any]]:
    """S1's descriptive quantity (proposal section 5, docs/batch-d-d3-proposal-2026-10-11.md:161; recorded, not a
    stop condition): w(k) = max |nz - nz_ref| over the GATE_TAIL_TICKS rows k - 35 .. k (the Ps start's window,
    ps_start_index), NaN when the window holds a NaN (_nanmax: only the stop row can hold one), for every k from
    ``start`` (the Ps start) to the last row. ``at_ps_start_g``: w(start), at or below CEILING_PS_START_G by the Ps
    start's definition, or NaN (a Ps start on a stop row whose nz is NaN: ps_start_index's max() skips a NaN on the
    window's last row). ``over``, one entry per g of CEILING_DESCRIPTIVE_G:
      at_ps_start_over  w(start) > g: ``first`` is then the Ps start itself and tells nothing of a later rise (how
                        that reads is the pre-registration's);
      first             the first k >= start with w(k) > g (strictly over: the Ps start's <= turned around);
      first_upcross     the first k > start with w(k - 1) <= g < w(k): the first rise over g from at or below it,
                        ``first``'s row unless at_ps_start_over;
    ``first`` and ``first_upcross`` as their row's index, t, CAS, qbar and Mach, None when there is no such row.
    None without a Ps start."""
    if start is None:
        return None
    m = GATE_TAIL_TICKS
    d = [abs(r["nz_g"] - x) for r, x in zip(rows, nz_ref)]
    w0 = _nanmax(d[start - m + 1:start + 1])
    first: Dict[float, Optional[int]] = {g: None for g in CEILING_DESCRIPTIVE_G}
    up: Dict[float, Optional[int]] = {g: None for g in CEILING_DESCRIPTIVE_G}
    prev = w0
    for k in range(start, len(rows)):
        w = w0 if k == start else _nanmax(d[k - m + 1:k + 1])
        for g in CEILING_DESCRIPTIVE_G:
            if w > g:
                if first[g] is None:
                    first[g] = k
                if up[g] is None and k > start and prev <= g:
                    up[g] = k
        prev = w
        if all(v is not None for v in up.values()):  # first[g] <= up[g]: every one is found
            break
    return {"window_rows": m, "at_ps_start_g": w0,
            "over": [{"g": g, "at_ps_start_over": w0 > g, "first": _ceiling_point(rows, first[g]),
                      "first_upcross": _ceiling_point(rows, up[g])} for g in CEILING_DESCRIPTIVE_G]}


def ceiling_path_metrics(rows: Sequence[Dict[str, float]], log: Sequence[Dict[str, Any]], h0_m: float,
                         start: Optional[int]) -> Dict[str, Any]:
    """Where a ceiling segment took the aircraft and what its loop did, from its rows (rows[i] after tick i) and
    the controller's records (log[i], tick i's): the largest |u|; the ticks with |u| at the clamp and the ticks
    the slew limited (as _qsched_settle_record); over the rows with t_s > CEILING_ABORT_AFTER_S (S4's) the
    largest |h - h0_m| and |gamma| (None without such rows); from ``start`` (the Ps start) the largest |nz -
    nz_ref| on one row (None without a start); the last row's CAS and h, the height change from the first row to
    the last, and the largest qbar and CAS (the smoke guard's). A maximum is NaN when any value it covers is."""
    c = QSCHED_CEILING
    after = [r for r in rows if r["t_s"] > CEILING_ABORT_AFTER_S]
    return {
        "u_abs_max": _nanmax(abs(e["ctl_u"]) for e in log),
        "u_clamp_ticks": sum(1 for e in log if abs(e["ctl_u"]) >= c.u_max),
        "slew_limited_ticks": sum(1 for e in log if e["ctl_elevator_cmd"] != max(
            -c.out_max, min(c.out_max, ELEVATOR_PULL_SIGN * e["ctl_u"]))),
        "h_dev_abs_max_after_m": _nanmax(abs(r["h_m"] - h0_m) for r in after) if after else None,
        "gamma_abs_max_after_deg": _nanmax(abs(r["gamma_deg"]) for r in after) if after else None,
        "nz_ref_dev_abs_max_from_ps_g": None if start is None else _nanmax(
            abs(r["nz_g"] - e["ctl_nz_ref_g"]) for r, e in zip(rows[start:], log[start:])),
        "cas_end_kt": rows[-1]["cas_kt"], "h_end_m": rows[-1]["h_m"], "dh_m": rows[-1]["h_m"] - rows[0]["h_m"],
        "qbar_max_kpa": _nanmax(r["qbar_pa"] for r in rows) / 1000.0,
        "cas_max_kt": _nanmax(r["cas_kt"] for r in rows)}


def ceiling_ps_bins_end(rows: Sequence[Dict[str, float]], start: int) -> int:
    """The end of the rows ps_bins reads (rows[start:end]): the first row from ``start`` whose CAS is not a finite
    value within [0, CAS_HARD_CAP_KT], else len(rows). The guard stops on the first non-finite CAS and S4 on the
    first one above CAS_HARD_CAP_KT, so such a row is the stop row unless its CAS is finite and below 0, where
    neither stops (a calibrated airspeed never is): a segment with no such row gives all its rows, ps_bins(rows,
    start). ps_bins (C0) takes its bin edges from the CAS range: an inf there would never end, a NaN on its first
    row raises."""
    return next((i for i in range(start, len(rows))
                 if not (_is_finite(rows[i]["cas_kt"]) and 0.0 <= rows[i]["cas_kt"] <= CAS_HARD_CAP_KT)), len(rows))


def ceiling(spec, alt, cas, throttle, max_s, out_dir) -> Dict[str, Any]:
    """--experiment ceiling (D3 C3, docs/batch-d-ceiling-c3-2026-10-12.md): the level speed ceiling at one (alt,
    CAS), one segment from a fresh plant, at most ``max_s`` (S3). One loop from tick 0; every tick k, in order:
    row = fl.state() (the last plant row; on tick 0 the ic); state = qsched_step(state, row, QSCHED_CEILING); the
    controller's record of the tick, with _settle_qsched's keys; the elevator sent, state["elev"] itself before
    CEILING_ENGAGE_TICK (nothing is added: x + 0.0 would turn -0.0 into +0.0) and state["elev"] +
    ELEVATOR_PULL_SIGN * ceiling_doublet(k - CEILING_ENGAGE_TICK) from it; fl.raw(bb._wings_level_aileron(row),
    that elevator, rudder 0, the run's throttle), Flight.raw adding the tick-0 perturbation; CeilingMonitor.push
    on the new row decides the stops. QSCHED_CEILING differs from QSCHED_D3 only in k_gamma, which acts from tick
    210, so ticks 0-209 are _settle_qsched's bit for bit. After the flight the whole record goes to
    SETTLE_CSV_DIR/<segment>.csv (write_settle_csv) and the C0 scans re-read it (ceiling_rescan): a disagreement
    with the monitor raises CeilingScanMismatch (a tool error: the run fails), the CSV already written."""
    name = f"d_ceil_{int(alt)}m_{int(cas)}kt_th{throttle:.2f}"
    fl, ic = _build(spec, alt, cas, out_dir, name)
    try:
        max_ticks = int(round(max_s * SIM_HZ))
        mon = CeilingMonitor(alt, max_ticks)
        state = qsched_init()
        log: List[Dict[str, Any]] = []
        k = 0
        while True:
            row = fl.state()
            state = qsched_step(state, row, QSCHED_CEILING)
            log.append({"ctl_tick": k, "ctl_in_nz_g": row["nz_g"], "ctl_in_qbar_pa": row["qbar_pa"],
                        "ctl_in_gamma_deg": row["gamma_deg"], "ctl_nz_ma_g": state["nz_ma"], "ctl_ki": state["ki"],
                        "ctl_nz_ref_g": state["nz_ref"], "ctl_u": state["u"], "ctl_elevator_cmd": state["elev"]})
            elev = state["elev"] if k < CEILING_ENGAGE_TICK else (
                state["elev"] + ELEVATOR_PULL_SIGN * ceiling_doublet(k - CEILING_ENGAGE_TICK))
            row = fl.raw(bb._wings_level_aileron(row), elev, 0.0, throttle)
            k += 1
            if mon.push(row, state["nz_ref"], state["u"]) is not None:
                break
        rows = fl.rows
        rel = f"{SETTLE_CSV_DIR}/{name}.csv"
        write_settle_csv(out_dir / SETTLE_CSV_DIR / f"{name}.csv", rows, log)
        if not len(rows) == len(log) == len(mon.rows) == k:
            raise CeilingScanMismatch(f"{name}: {len(rows)} rows, {len(log)} records, {len(mon.rows)} monitored, "
                                      f"{k} ticks")
        nz_ref = [e["ctl_nz_ref_g"] for e in log]
        bad = ceiling_mismatches(mon, ceiling_rescan(rows, nz_ref, [e["ctl_u"] for e in log], alt))
        if bad:
            raise CeilingScanMismatch(f"{name}: the row-by-row stops and the C0 scans disagree: " + "; ".join(bad))
        p = mon.ps_start
        end = None if p is None else ceiling_ps_bins_end(rows, p)
        settle_rows = rows[:QSCHED_SETTLE_TICKS]
        return {
            "segment": name, "alt_m": alt, "cas_kt": cas, "measured_cas0_kt": ic["measured_cas_kt"],
            "throttle": throttle, "max_s": max_s, "max_ticks": max_ticks, "ticks": len(rows), "flown_s": fl.t,
            "stop": dict(reason=mon.reason, triggered=[{"condition": c, "detail": d} for c, d in mon.triggered],
                         **_ceiling_point(rows, mon.stop_index,
                                          ("t_s", "cas_kt", "qbar_kpa", "mach", "h_m", "tas_mps"))),
            "s1": {"stop": mon.s1_stop_index is not None, "onset": _ceiling_point(rows, mon.s1_onset),
                   "stop_index": mon.s1_stop_index, "p2p": list(mon.s1_p2p)},
            "ps_start": _ceiling_point(rows, p, ("t_s", "cas_kt")),
            "s2": {"note": _ceiling_point(rows, mon.s2_note_index, ("t_s", "cas_kt")),
                   "stop": _ceiling_point(rows, mon.s2_stop_index, ("t_s", "cas_kt")),
                   "a_eq": [[i, a] for i, a in mon.s2_a_eq]},
            "ps_bins": None if p is None else ps_bins(rows[:end], p),
            "ps_bins_rows": None if p is None else [p, end - 1],
            "nz_ref_dev": ceiling_nz_ref_dev(rows, nz_ref, p),
            "settle": settle_metrics(settle_rows),
            "settle_path": settle_path_metrics(settle_rows, ic["measured_cas_kt"]),
            "settle_gate_pass": qsched_gate_pass(
                settle_rows, mon.reason if mon.stop_index < QSCHED_SETTLE_TICKS else None),
            "path": ceiling_path_metrics(rows, log, alt, p),
            "csv60": rel}
    finally:
        fl.close()


def not_yet(name: str) -> None:
    raise SystemExit(f"batch_d_highq.py: --experiment {name} is scaffolded for later: its runner is not written yet "
                     f"(implemented: {', '.join(IMPLEMENTED)})")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="batch_d_highq.py", allow_abbrev=False,
        description="Batch D tooling (high-q, over-G, ceiling). Formal runs on Windows only; elsewhere only "
                    "--smoke (low q). Plant, fuel mode, gear mode and output directory are required.",
    )
    add_plant_arguments(ap)
    ap.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    ap.add_argument("--smoke", action="store_true",
                    help=f"short low-q runs ({SMOKE_ALTITUDE_M:g} m, {SMOKE_CAS_KT:g} kt, throttle {SMOKE_THROTTLE:g}; "
                         f"open_loop {SMOKE_OPEN_LOOP_S:g} s with the --doublets given, envelope / overg their "
                         f"{PULL_HOLD_S:g} s pulls, settle only the settle: {SETTLE_S:g} s fixed or "
                         f"{QSCHED_SETTLE_S:g} s qsched, ceiling at most {SMOKE_CEILING_S:g} s in place of "
                         f"{CEILING_MAX_S:g} s): the only mode allowed off Windows")
    ap.add_argument("--altitudes-m", type=float, nargs="+", default=list(FORMAL_ALTITUDES_M))
    ap.add_argument("--cas-kt", type=float, nargs="+", default=list(FORMAL_CAS_KT))
    ap.add_argument("--throttles", type=float, nargs="+", default=[1.0])
    ap.add_argument("--doublets", type=float, nargs="+", default=None,
                    help=f"open_loop only (default {' '.join(f'{d:g}' for d in DEFAULT_DOUBLETS)})")
    ap.add_argument("--perturb-elevator", type=float, default=0.0)
    ap.add_argument("--settle", choices=SETTLE_MODES, default="fixed",
                    help="the settle every segment starts with: fixed (default; _settle, the 2 s nz PI loop D1, D2 "
                         "and D4 flew) or qsched (_settle_qsched, the 3.5 s q-scheduled loop of D3 C0; also writes "
                         "the settle's 60 Hz CSV). --experiment ceiling needs qsched: its loop is that settle's, "
                         "carried on with the gamma term from tick 210, and its 60 Hz CSV covers the whole segment")
    return ap


def _smoke_guard(r: Dict[str, Any]) -> None:
    if "qbar0_kpa" not in r:
        raise RuntimeError(f"smoke run stopped in the settle: {r.get('stopped')}")
    if r["qbar0_kpa"] * 1000.0 > SMOKE_QBAR_LIMIT_PA or r["cas_end_kt"] > SMOKE_CAS_LIMIT_KT + 20.0:
        raise RuntimeError(f"smoke run left the low-q band: {r['qbar0_kpa']:.1f} kPa, {r['cas_end_kt']:.1f} kt")


def _smoke_guard_settle(r: Dict[str, Any]) -> None:
    if r.get("stopped"):
        raise RuntimeError(f"smoke run stopped in the settle: {r['stopped']}")
    p = r["settle_path"]
    if p["qbar_end_kpa"] * 1000.0 > SMOKE_QBAR_LIMIT_PA or p["cas_end_kt"] > SMOKE_CAS_LIMIT_KT + 20.0:
        raise RuntimeError(f"smoke run left the low-q band: {p['qbar_end_kpa']:.1f} kPa, {p['cas_end_kt']:.1f} kt")


def _smoke_guard_ceiling(r: Dict[str, Any]) -> None:
    """--smoke ceiling: the whole segment stayed in the low-q band, every row's qbar <= SMOKE_QBAR_LIMIT_PA and CAS
    <= SMOKE_CAS_LIMIT_KT + 20 kt (the other smoke guards' 420 kt); a NaN maximum fails it too."""
    p = r["path"]
    if not (p["qbar_max_kpa"] * 1000.0 <= SMOKE_QBAR_LIMIT_PA and p["cas_max_kt"] <= SMOKE_CAS_LIMIT_KT + 20.0):
        raise RuntimeError(f"smoke run left the low-q band: up to {p['qbar_max_kpa']:.1f} kPa, "
                           f"{p['cas_max_kt']:.1f} kt")


def main(argv: Optional[Sequence[str]] = None, platform: Optional[str] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    platform = platform or sys.platform
    if args.experiment not in IMPLEMENTED:
        not_yet(args.experiment)
    if platform != "win32" and not args.smoke:
        ap.error("formal Batch D measurements run on Windows only (freeze manifest 平台範圍); off Windows only "
                 "--smoke is allowed")
    pulls = args.experiment in PULL_EXPERIMENTS
    settle_exp = args.experiment == "settle"
    ceiling_exp = args.experiment == "ceiling"
    if ceiling_exp and args.settle != "qsched":
        ap.error("--experiment ceiling flies the q-scheduled loop (qsched_step with QSCHED_CEILING) from tick 0: "
                 "it needs --settle qsched")
    if (pulls or settle_exp or ceiling_exp) and args.doublets is not None:
        ap.error("--doublets applies to open_loop only")
    if not pulls and not settle_exp and not ceiling_exp and args.doublets is None:
        args.doublets = list(DEFAULT_DOUBLETS)
    if args.smoke:
        alts, cases, dur = [SMOKE_ALTITUDE_M], [SMOKE_CAS_KT], SMOKE_OPEN_LOOP_S
        args.throttles = [SMOKE_THROTTLE]
    else:
        alts, cases, dur = args.altitudes_m, args.cas_kt, OPEN_LOOP_S
    max_s = SMOKE_CEILING_S if args.smoke else CEILING_MAX_S  # the ceiling's time limit (S3)
    if any(not 1000.0 <= a <= 12000.0 for a in alts):
        ap.error("--altitudes-m must be within [1000, 12000] m")
    if any(not 200.0 <= c <= 970.0 for c in cases):
        ap.error("--cas-kt must be within [200, 970] kt")
    if any(not 0.0 <= t <= 1.0 for t in args.throttles) or any(not 0.0 <= d <= 0.3 for d in args.doublets or []):
        ap.error("--throttles within [0, 1], --doublets within [0, 0.3]")
    n = len(alts) * len(cases) * len(args.throttles) * (1 if pulls or settle_exp or ceiling_exp else len(args.doublets))
    if n > 120:
        ap.error(f"{n} runs > 120: expand in stages")
    if not abs(args.perturb_elevator) <= 1e-6:
        ap.error("--perturb-elevator must be within [-1e-6, 1e-6]")
    global PERTURB_ELEVATOR, SETTLE_MODE
    PERTURB_ELEVATOR = args.perturb_elevator
    SETTLE_MODE = args.settle
    _MODELS.clear()
    spec = spec_from_args(args)
    manifest = RunManifest(tool_file=__file__, argv=sys.argv[1:] if argv is None else argv, spec=spec,
                           sim_hz=SIM_HZ)
    out_dir = prepare_out_dir(args.out, manifest)
    announce("batch_d_highq", spec, out_dir)
    label = "Windows" if platform == "win32" else "Linux smoke / non-canonical"
    if args.smoke:
        label += " (smoke)"
    settings: Dict[str, Any] = {
        "experiment": args.experiment, "smoke": args.smoke, "label": label, "platform": platform,
        "altitudes_m": alts, "cas_kt": cases, "throttles": args.throttles}
    if pulls:
        settings.update({
            "settle_s": SETTLE_S, "settle_tail_s": SETTLE_TAIL_S, "pull_hold_s": PULL_HOLD_S,
            "pull_late_from_s": PULL_LATE_FROM_S, "pull_aileron": "wings-level loop (Batch B B1)",
            "over9_rule": "|nz| > overg_g on a 60 Hz tick (organizer; docs/arena-spec.md:125)",
            "pull_command": ("full aft (elevator_pull_sign * 1)" if args.experiment == "envelope" else
                             "settled elevator + elevator_pull_sign * delta, clamped to [-1, 1]")})
        if args.experiment == "overg":
            settings.update({"overg_coarse": OVERG_COARSE, "overg_refine": OVERG_REFINE,
                             "overg_step_resolution": 1.0 / (OVERG_COARSE * 2 ** OVERG_REFINE)})
    elif settle_exp:
        settings.update({"settle_s": SETTLE_S, "settle_tail_s": SETTLE_TAIL_S})
    elif ceiling_exp:
        settings.update({"settle_tail_s": SETTLE_TAIL_S})
    else:
        settings.update({
            "doublets": args.doublets, "settle_s": SETTLE_S, "settle_tail_s": SETTLE_TAIL_S, "open_loop_s": dur,
            "doublet_s": DOUBLET_S, "windows_s": WINDOWS_S, "growing_ratio": GROWING_RATIO,
            "damped_ratio": DAMPED_RATIO})
    settings.update({
        "overg_g": OVERG_G, "nz_abort_g": NZ_ABORT_G, "cas_hard_cap_kt": CAS_HARD_CAP_KT,
        "perturb_elevator": PERTURB_ELEVATOR, "batch_a_module_sha256": file_sha256(ba.__file__),
        "batch_b_module_sha256": file_sha256(bb.__file__)})
    if SETTLE_MODE == "qsched":
        settings.update(qsched_settings())
    if ceiling_exp:
        settings.update(ceiling_settings(max_s))
    manifest.update(settings=settings)
    try:
        require_claimed_out_dir(out_dir)
        runs = []
        for alt in alts:
            for cas in cases:
                for th in args.throttles:
                    if args.experiment == "envelope":
                        r = envelope(spec, alt, cas, th, out_dir)
                        runs.append(r)
                        if args.smoke:
                            _smoke_guard(r)
                        print(f"[{alt:g} m {cas:g} kt th {th}] q0 {r.get('qbar0_kpa', float('nan')):.1f} kPa "
                              f"nz peak {r.get('nz_peak_g', float('nan')):.2f} g "
                              f"settle tail {r['settle'].get('nz_dev_tail_g', float('nan')):.3f} g "
                              f"stopped={r.get('stopped')}")
                        continue
                    if args.experiment == "overg":
                        r = overg(spec, alt, cas, th, out_dir)
                        runs.append(r)
                        if args.smoke:
                            for seg in r["coarse"] + r["refine"]:
                                _smoke_guard(seg)
                        print(f"[{alt:g} m {cas:g} kt th {th}] q0 {r.get('qbar0_kpa') or float('nan'):.1f} kPa "
                              f"{r['status']} step ({r['lo']}, {r['hi']}] reached_monotone={r['reached_monotone']} "
                              f"hold stops {sum(1 for s in r['coarse'] + r['refine'] if s.get('stopped') and not _settle_stopped(s))} "
                              f"settle tail {r['settle'].get('nz_dev_tail_g', float('nan')):.3f} g")
                        continue
                    if settle_exp:
                        r = settle_only(spec, alt, cas, th, out_dir)
                        runs.append(r)
                        if args.smoke:
                            _smoke_guard_settle(r)
                        gate = (f"gate_pass={r['settle_qsched']['gate_pass']} (reference only) "
                                if "settle_qsched" in r else "")
                        print(f"[{alt:g} m {cas:g} kt th {th}] settle {r['settle'].get('ticks')} ticks, "
                              f"tail {r['settle'].get('nz_dev_tail_g', float('nan')):.4f} g, settled elev "
                              f"{r['settled_elevator_cmd']:+.4f}, CAS drift "
                              f"{r['settle_path'].get('cas_drift_kt', float('nan')):+.2f} kt {gate}"
                              f"stopped={r.get('stopped')}")
                        continue
                    if ceiling_exp:
                        r = ceiling(spec, alt, cas, th, max_s, out_dir)
                        runs.append(r)
                        if args.smoke:
                            _smoke_guard_ceiling(r)
                        st, onset = r["stop"], r["s1"]["onset"]
                        print(f"[{alt:g} m {cas:g} kt th {th}] ceiling: {st['reason']} "
                              f"({' '.join(t['condition'] for t in st['triggered'])}) on row {st['index']}, "
                              f"t {st['t_s']:.2f} s, CAS {st['cas_kt']:.1f} kt, qbar {st['qbar_kpa']:.1f} kPa, "
                              f"M {st['mach']:.3f}; S1 onset "
                              f"{'-' if onset is None else format(onset['cas_kt'], '.1f') + ' kt'}, Ps start "
                              f"{'-' if r['ps_start'] is None else r['ps_start']['index']}")
                        continue
                    for d in args.doublets:
                        r = open_loop(spec, alt, cas, th, d, dur, out_dir)
                        runs.append(r)
                        if args.smoke:
                            _smoke_guard(r)
                        print(f"[{alt:g} m {cas:g} kt th {th} dbl {d}] q0 {r.get('qbar0_kpa', float('nan')):.1f} kPa "
                              f"nz {r.get('nz_osc', {}).get('class')} stopped={r.get('stopped')}")
        model = same_aircraft_model(_MODELS)
        manifest.update(aircraft_model=model)
        (out_dir / "results.json").write_text(json.dumps({"label": label, "runs": runs}, indent=1, default=float)
                                              + "\n", encoding="utf-8")
        if settle_exp:
            lines = settle_summary_lines(spec, model, manifest, label, runs)
        elif ceiling_exp:
            lines = ceiling_summary_lines(spec, model, manifest, label, runs)
        else:
            lines = (pull_summary_lines(spec, model, manifest, label, args.experiment, runs) if pulls
                     else summary_lines(spec, model, manifest, label, runs))
        (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def summary_lines(spec, model, manifest, label, runs) -> List[str]:
    f = bb._f
    L = [f"batch_d_highq.py open_loop summary -- {manifest.data['started_at'][:10]} -- {label}",
         "fixed stick after a 2 s nz-loop settle (FCS in the loop, probe controller out); aileron 0; nz = arena "
         "internal convention", "",
         "alt_m | CAS | throttle | doublet | q0 kPa | M0 | nz class (growth, freq Hz, zeta) | q class | "
         "nz p2p 0-5 / 5-10 / 10-20 s | nz range | over-9g ticks | CAS end | note"]
    if SETTLE_MODE == "qsched":
        L[1:2] = [f"fixed stick after the {QSCHED_SETTLE_S:g} s q-scheduled settle (--settle qsched; FCS in the loop, "
                  "probe controller out); aileron 0; nz = arena internal convention", qsched_settle_text()]
    for r in runs:
        if r.get("stopped", "") and str(r["stopped"]).startswith("settle"):
            L.append(f"{r['alt_m']:g} | {r['cas_kt']:g} | {r['throttle']:.2f} | {r['doublet']:.3f} | {r['stopped']}")
            continue
        n, q, w = r["nz_osc"], r["q_osc"], r["windows"]
        L.append(" | ".join([
            f"{r['alt_m']:g}", f"{r['cas_kt']:g}", f"{r['throttle']:.2f}", f"{r['doublet']:.3f}",
            f"{r['qbar0_kpa']:.1f}", f"{r['mach0']:.3f}",
            f"{n['class']} ({f(n.get('growth_ratio'))}, {f(n.get('freq_hz'))}, {f(n.get('damping_ratio'), '{:.3f}')})",
            q["class"], " / ".join(f(w.get(k, {}).get("nz_p2p_g")) for k in ("0-5s", "5-10s", "10-20s")),
            f"{r['nz_min_g']:.2f}..{r['nz_max_g']:.2f}", str(r["over_g_ticks"]), f"{r['cas_end_kt']:.1f}",
            r["stopped"] or ""]))
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


def pull_summary_lines(spec, model, manifest, label, experiment, runs) -> List[str]:
    f = bb._f
    stick = ("full aft stick" if experiment == "envelope"
             else "the settled elevator + delta stick units in the pull direction, clamped to full aft")
    L = [f"batch_d_highq.py {experiment} summary -- {manifest.data['started_at'][:10]} -- {label}",
         f"settle: the {SETTLE_S:g} s nz loop to 1 g from the ic, as open_loop; settle |nz-1| = max over its last "
         f"{SETTLE_TAIL_S:g} s / over all of it (60 Hz). Whether a cell's settle converged is the run's "
         "pre-registration reading rule, not this tool's.",
         f"pull: {stick}, held {PULL_HOLD_S:g} s, aileron on the wings-level loop, throttle fixed; nz = arena "
         f"internal convention; over-{OVERG_G:g}g ticks count |nz| > {OVERG_G:g} at 60 Hz (the organizer's rule)",
         ""]
    if SETTLE_MODE == "qsched":
        L[1] = qsched_settle_text()

    def head(r) -> List[str]:
        s = r["settle"]
        return [f"{r['alt_m']:g}", f"{r['cas_kt']:g}", f"{r['throttle']:.2f}", f(r.get("qbar0_kpa"), "{:.1f}"),
                f(r.get("mach0"), "{:.3f}"),
                f"{f(s.get('nz_dev_tail_g'), '{:.3f}')} / {f(s.get('nz_dev_max_g'), '{:.3f}')}",
                f(r.get("settled_elevator_cmd"), "{:+.4f}")]

    def push_first(s) -> bool:  # the 9 G line was first crossed on the push side
        return (s.get("first_over9_nz_g") or 0.0) < -OVERG_G

    if experiment == "envelope":
        L.append("alt_m | CAS | throttle | q0 kPa | M0 | settle |nz-1| tail / all | settled elev | nz peak (t s) | "
                 "nz 1.5-3 s | over-9g ticks | q peak deg/s | alpha max deg | elev pos deg | CAS end | dh m | note")
        for r in runs:
            if _settle_stopped(r):
                L.append(" | ".join(head(r) + [r["stopped"]]))
                continue
            note = "; ".join(x for x in (r["stopped"], "peak on the last hold tick" if r["peak_at_hold_end"] else "",
                                         f"first over-9g tick at nz {r['first_over9_nz_g']:.2f}" if push_first(r)
                                         else "") if x)
            L.append(" | ".join(head(r) + [
                f"{r['nz_peak_g']:.2f} ({r['nz_peak_t_s']:.2f})", f(r["nz_1p5_3s_g"]), str(r["over9_ticks"]),
                f"{r['q_peak_degps']:.1f}", f"{r['alpha_max_deg']:.1f}",
                f"{r['elevator_pos_min_deg']:.1f}..{r['elevator_pos_max_deg']:.1f}", f"{r['cas_end_kt']:.1f}",
                f"{r['dh_m']:.0f}", note]))
    else:
        L.append(f"alt_m | CAS | throttle | q0 kPa | M0 | settle |nz-1| tail / all | settled elev | nz peak at "
                 f"delta k/{OVERG_COARSE}, k = 1..{OVERG_COARSE} | status | first coarse k | delta (lo, hi] | "
                 "reached monotone | coarse peak drop g | top step full aft | peak on the last hold tick | "
                 f"first over-9g tick at nz < -{OVERG_G:g} | stopped in the hold | settle reproduced")
        for r in runs:
            segs = r["coarse"] + r["refine"]
            peaks = " ".join(f(c.get("nz_peak_g")) for c in r["coarse"])
            top = r["coarse"][-1].get("full_aft") if len(r["coarse"]) == OVERG_COARSE else None
            L.append(" | ".join(head(r) + [
                peaks, r["status"], f(r["first_coarse_k"], "{:d}"),
                f"({f(r['lo'], '{:.7f}')}, {f(r['hi'], '{:.7f}')}]", f(r["reached_monotone"], "{}"),
                f(r["coarse_peak_drop_g"], "{:.3f}"), f(top, "{}"),
                " ".join(s["segment"][-3:] for s in segs if s.get("peak_at_hold_end")) or "-",
                " ".join(s["segment"][-3:] for s in segs if push_first(s)) or "-",
                " ".join(f"{s['segment'][-3:]} ({s['stopped']})" for s in segs
                         if s.get("stopped") and not _settle_stopped(s)) or "-",
                f(r["settle_reproduced"], "{}")]))
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


def qsched_settle_text() -> str:
    """The summaries' description of the qsched settle (in place of the fixed settle's)."""
    c = QSCHED_D3
    return (f"settle (--settle qsched, D3 C0): {QSCHED_SETTLE_S:g} s ({QSCHED_SETTLE_TICKS} ticks) of the q-scheduled "
            f"nz loop from the ic: pilot nz averaged over the last {c.ma_ticks} ticks (the first reading fills the "
            f"buffer), integral only, ki = {c.ki0:g} * min(1, ({c.q_ref_pa / 1000.0:g} kPa / qbar)^{c.exponent}) on "
            f"the integrand, |u| <= {c.u_max:g}, elevator = elevator_pull_sign * u slewed {c.slew:g} per tick within "
            f"+-{c.out_max:g}, the gamma term off (k_gamma {c.k_gamma:g}); wings level, rudder 0, throttle fixed. "
            f"settle |nz-1| = max over its last {SETTLE_TAIL_S:g} s / over all of it (60 Hz). gate_pass in "
            f"results.json (all {QSCHED_SETTLE_TICKS} ticks flown and |nz-1| over the last {GATE_TAIL_TICKS} ticks <= "
            f"{GATE_NZ_DEV_G:g} g, per run) is for reference only: the run's pre-registration reading rule decides.")


def qsched_settings() -> Dict[str, Any]:
    """The settings every --settle qsched run adds (a fixed run has none of these keys; settle_s becomes the
    qsched settle's length): the loop and its constants, the ceiling's gamma gain and the R1 gate's constants."""
    c = QSCHED_D3
    return {
        "settle_mode": "qsched", "settle_s": QSCHED_SETTLE_S, "settle_ticks": QSCHED_SETTLE_TICKS,
        "settle_law": ("u <- clip(u + ki(qbar) * (nz_ref - nz_ma) * dt, -u_max, u_max); elevator <- clip(clip("
                       "elevator_pull_sign * u, -out_max, out_max), previous - slew, previous + slew); nz_ma: the "
                       "mean of the last ma_ticks pilot nz, the first reading filling the buffer; ki(qbar) = ki0 * "
                       "min(1, (q_ref / qbar)^exponent), qbar of the same row; kp 0; nz_ref = clip(1 + k_gamma * "
                       "(0 - gamma_deg), 0, 3) from tick gamma_from_tick, 1 before"),
        "qsched_ki0": c.ki0, "qsched_q_ref_pa": c.q_ref_pa, "qsched_exponent": c.exponent, "qsched_kp": 0.0,
        "qsched_ma_ticks": c.ma_ticks, "qsched_ma_start": "the first reading fills the buffer",
        "qsched_u_max": c.u_max, "qsched_slew_per_tick": c.slew, "qsched_out_max": c.out_max,
        "qsched_k_gamma": c.k_gamma, "qsched_gamma_from_tick": c.gamma_from_tick,
        "qsched_nz_ref_clip_g": [c.nz_ref_min_g, c.nz_ref_max_g], "ceiling_k_gamma": QSCHED_CEILING.k_gamma,
        "settle_aileron": "wings-level loop (Batch B B1)", "settle_rudder": 0.0,
        "settle_csv60": f"{SETTLE_CSV_DIR}/<segment>.csv: every settle tick, the plant row and the controller's "
                        "inputs and state",
        "gate_nz_dev_g": GATE_NZ_DEV_G, "gate_tail_ticks": GATE_TAIL_TICKS, "gate_settle_ticks": QSCHED_SETTLE_TICKS,
        "gate_samples": "every 60 Hz tick (settle nz_dev_tail_g), not the 10 Hz CSV",
        "gate_runs": "main, 1e-12 and 1e-6: all three runs pass",
        "gate_pass_note": "results' gate_pass is per run and for reference only; the pre-registration's R1 decides",
    }


def settle_summary_lines(spec, model, manifest, label, runs) -> List[str]:
    f = bb._f
    qs = SETTLE_MODE == "qsched"
    L = [f"batch_d_highq.py settle summary -- {manifest.data['started_at'][:10]} -- {label}",
         qsched_settle_text() if qs else
         (f"settle (--settle fixed): the {SETTLE_S:g} s nz loop to 1 g from the ic, as open_loop, envelope and overg; "
          f"settle |nz-1| = max over its last {SETTLE_TAIL_S:g} s / over all of it (60 Hz)."),
         "only the settle is flown (no fixed-stick or pull phase after it); CAS drift = CAS at the settle's end - "
         "the ic's measured CAS; nz = arena internal convention", "",
         "alt_m | CAS | throttle | settle ticks | settle |nz-1| tail / all | settled elev | CAS end | CAS drift kt | "
         "qbar end kPa | M end | gamma end deg | nz min | dh m | "
         + ("gate_pass (reference only) | max |u| | " if qs else "") + "note"]
    for r in runs:
        s, p = r["settle"], r["settle_path"]
        cols = [f"{r['alt_m']:g}", f"{r['cas_kt']:g}", f"{r['throttle']:.2f}", str(s.get("ticks")),
                f"{f(s.get('nz_dev_tail_g'), '{:.4f}')} / {f(s.get('nz_dev_max_g'), '{:.4f}')}",
                f(r.get("settled_elevator_cmd"), "{:+.4f}"), f(p.get("cas_end_kt"), "{:.1f}"),
                f(p.get("cas_drift_kt"), "{:+.2f}"), f(p.get("qbar_end_kpa"), "{:.1f}"), f(p.get("mach_end"), "{:.3f}"),
                f(p.get("gamma_end_deg"), "{:+.3f}"), f(p.get("nz_min_g"), "{:.3f}"), f(p.get("dh_m"), "{:+.1f}")]
        if qs:
            q = r.get("settle_qsched") or {}
            cols += [f(q.get("gate_pass"), "{}"), f(q.get("u_abs_max"), "{:.4f}")]
        L.append(" | ".join(cols + [r.get("stopped") or ""]))
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


CEILING_DOUBLET_WHERE = (
    "added to qsched_step's command after its slew and +-out_max clamp: the elevator sent is the loop's command "
    "itself before tick ceiling_engage_tick (nothing added: x + 0.0 would turn -0.0 into +0.0) and the command + "
    "elevator_pull_sign * ceiling_doublet(tick - ceiling_engage_tick) from it (+ceiling_doublet for "
    "ceiling_doublet_side_s, then -ceiling_doublet as long, pull side first, every ceiling_doublet_period_s); the "
    "loop's u and command never see it; Flight.raw adds the tick-0 perturbation (perturb_elevator)")
CEILING_NONFINITE_GUARD = (
    "the runner's own, not a C0 stop condition: the run stops on the first row where any of ceiling_guard_fields "
    "(nz_g, h_m, cas_kt, gamma_deg, qbar_pa, tas_mps of the row, and the loop's u after that tick) is not a finite "
    "number (abs(NaN) > 15 is False: s4_abort alone lets a NaN through); how such a stop counts is the "
    "pre-registration's")


def ceiling_text() -> str:
    """The ceiling summary's description of what follows the settle (qsched_settle_text describes ticks 0-209)."""
    c = QSCHED_CEILING
    return (f"ceiling (D3 C3): the same loop carried on, QSCHED_CEILING: from tick {CEILING_ENGAGE_TICK} nz_ref = "
            f"clip(1 + {c.k_gamma:g} * (0 - gamma deg), {c.nz_ref_min_g:g}, {c.nz_ref_max_g:g}); from tick "
            f"{CEILING_ENGAGE_TICK} a {CEILING_DOUBLET:g} doublet ({DOUBLET_S:g} s each side, pull first) every "
            f"{CEILING_DOUBLET_PERIOD_S:g} s added to the command after its slew. Stops, decided row by row and "
            f"checked against the C0 scans after the flight: non-finite (nz, h, CAS, gamma, qbar, TAS or u: the "
            f"runner's guard); S4 abort (|nz| > {NZ_ABORT_G:g} g, below {CRASH_ALT_M:g} m, CAS > {CAS_HARD_CAP_KT:g} "
            f"kt, |u| at {c.u_max:g}, after {CEILING_ABORT_AFTER_S:g} s |h - h0| > {CEILING_DH_ABORT_M:g} m or "
            f"|gamma| > {CEILING_GAMMA_ABORT_DEG:g} deg); S1 (nz minus its trailing 1 s mean, peak to peak >= "
            f"{CEILING_S1_P2P_G:g} g in {CEILING_S1_WINDOWS} consecutive 1 s windows from tick "
            f"{CEILING_ENGAGE_TICK}; onset = the first window's start); S2 (a_eq = g Ps / V over "
            f"{CEILING_AEQ_WINDOW_S:g} s < {CEILING_DVDT:g} m/s^2, every second from {CEILING_AEQ_WINDOW_S:g} s after "
            f"the Ps start; the first < {CEILING_DVDT_NOTE:g} m/s^2 is the note); S3 (the time limit). Several on "
            f"one row: the first of {' > '.join(CEILING_STOP_ORDER)}, all of them listed. S4 and non-finite stops "
            "are not ceiling results; how each stop counts is the pre-registration's.")


def ceiling_settings(max_s: float) -> Dict[str, Any]:
    """The settings a ceiling run adds after qsched_settings() (which describe its first QSCHED_SETTLE_TICKS ticks,
    the settle, as in D3a): every CEILING_* constant (ceiling_k_gamma is qsched_settings' own key, the same value),
    QSCHED_CEILING, the run's time limit (max_s), CRASH_ALT_M (S4's height limit through _abort; its other two,
    nz_abort_g and cas_hard_cap_kt, are in every run's settings), where the doublet goes, the stop order, the
    non-finite guard and what the record holds. No other experiment has any of these keys."""
    c = QSCHED_CEILING
    return {
        "ceiling_loop": ("qsched_step with qsched_ceiling from tick 0 on the last plant row (settle_law; k_gamma "
                         f"{c.k_gamma:g} from tick {c.gamma_from_tick}), wings-level aileron loop, rudder 0, the "
                         "run's throttle; ticks 0 .. settle_ticks - 1 are the qsched settle bit for bit (the qsched_* "
                         "keys describe them; k_gamma acts from tick gamma_from_tick only)"),
        "qsched_ceiling": dict(c._asdict()),
        "max_s": max_s, "max_ticks": int(round(max_s * SIM_HZ)), "smoke_ceiling_s": SMOKE_CEILING_S,
        "ceiling_k_gamma": CEILING_K_GAMMA, "ceiling_engage_tick": CEILING_ENGAGE_TICK,
        "ceiling_s1_window_ticks": CEILING_S1_WINDOW_TICKS, "ceiling_s1_p2p_g": CEILING_S1_P2P_G,
        "ceiling_s1_windows": CEILING_S1_WINDOWS, "ceiling_doublet": CEILING_DOUBLET,
        "ceiling_doublet_period_s": CEILING_DOUBLET_PERIOD_S, "ceiling_doublet_side_s": DOUBLET_S,
        "ceiling_aeq_window_s": CEILING_AEQ_WINDOW_S, "ceiling_dvdt": CEILING_DVDT,
        "ceiling_dvdt_note": CEILING_DVDT_NOTE, "ceiling_dvdt_unit": "m/s^2", "ceiling_ps_bin_kt": CEILING_PS_BIN_KT,
        "ceiling_ps_start_g": CEILING_PS_START_G, "ceiling_max_s": CEILING_MAX_S,
        "ceiling_abort_after_s": CEILING_ABORT_AFTER_S, "ceiling_dh_abort_m": CEILING_DH_ABORT_M,
        "ceiling_gamma_abort_deg": CEILING_GAMMA_ABORT_DEG, "crash_alt_m": CRASH_ALT_M,
        "ceiling_stop_order": list(CEILING_STOP_ORDER),
        "ceiling_guard_fields": list(CEILING_GUARD_FIELDS) + ["u"],
        "ceiling_descriptive_g": list(CEILING_DESCRIPTIVE_G),
        "ceiling_doublet_where": CEILING_DOUBLET_WHERE, "ceiling_nonfinite_guard": CEILING_NONFINITE_GUARD,
        "ceiling_stops": ("decided row by row while flying (CeilingMonitor: S1 windows from ceiling_engage_tick, the "
                          "Ps start, S2 every second from the Ps start + ceiling_aeq_window_s, S4 and the guard on "
                          "every row, S3 on row max_ticks - 1); after the flight the C0 scans (s1_oscillation, "
                          "ps_start_index, s2_thrust_limit, s4_abort per row) re-read the whole record and must "
                          "agree, else the run fails"),
        "ceiling_descriptive": ("nz_ref_dev: w(k) = max |nz - nz_ref| over rows k - 35 .. k (NaN when one of them "
                                "is); from the Ps start, for each ceiling_descriptive_g: first, the first k with "
                                "w(k) > g; first_upcross, the first k after the start with w(k - 1) <= g < w(k); "
                                "at_ps_start_over, w(start) > g (first is then the Ps start itself); not a stop"),
        "ceiling_ps_bins_rows": ("ps_bins over rows from the Ps start up to the first row whose CAS is not finite "
                                 "within [0, cas_hard_cap_kt] (the guard and S4 stop on such a row unless its CAS is "
                                 "finite and below 0): ps_bins_rows"),
        "ceiling_csv60": (f"{SETTLE_CSV_DIR}/<segment>.csv: every tick of the segment, the plant row and the "
                          "controller's record (the settle CSV's columns)"),
    }


def ceiling_summary_lines(spec, model, manifest, label, runs) -> List[str]:
    f = bb._f

    def at(p, more=False) -> str:
        if p is None:
            return "-"
        return f"{p['cas_kt']:.1f} ({p['t_s']:.2f} s" + (
            f", {p['qbar_kpa']:.1f} kPa, M {p['mach']:.3f})" if more else ")")

    L = [f"batch_d_highq.py ceiling summary -- {manifest.data['started_at'][:10]} -- {label}",
         qsched_settle_text(), ceiling_text(),
         f"a_eq note: the first a_eq < {CEILING_DVDT_NOTE:g} m/s^2; nz = arena internal convention", "",
         "alt_m | CAS | throttle | limit s | rows | stop | all triggered | stop CAS kt | stop t s | stop qbar kPa | "
         "stop M | S1 onset CAS kt (t s, qbar kPa, M) | a_eq note CAS kt (t s) | S2 stop CAS kt (t s) | Ps start CAS "
         "kt (t s) | settle |nz-1| tail | max |u| | max |h-h0| / max |gamma| after 10 s | stop detail"]
    for r in runs:
        st, path = r["stop"], r["path"]
        L.append(" | ".join([
            f"{r['alt_m']:g}", f"{r['cas_kt']:g}", f"{r['throttle']:.2f}", f"{r['max_s']:g}", str(r["ticks"]),
            st["reason"], " ".join(t["condition"] for t in st["triggered"]), f(st["cas_kt"], "{:.1f}"),
            f(st["t_s"], "{:.2f}"), f(st["qbar_kpa"], "{:.1f}"), f(st["mach"], "{:.3f}"), at(r["s1"]["onset"], True),
            at(r["s2"]["note"]), at(r["s2"]["stop"]), at(r["ps_start"]), f(r["settle"].get("nz_dev_tail_g"), "{:.4f}"),
            f(path["u_abs_max"], "{:.4f}"),
            f"{f(path['h_dev_abs_max_after_m'], '{:.1f}')} / {f(path['gamma_abs_max_after_deg'], '{:.3f}')}",
            "; ".join(t["detail"] for t in st["triggered"])]))
    L.extend(physics_summary_lines(spec, model, SIM_HZ))
    return L


if __name__ == "__main__":
    main()
