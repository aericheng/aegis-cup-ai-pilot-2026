"""6b-1 reference recorder: drive one HostPlant (arena/host_plant.py, unmodified)
with a controlled command sequence and record, at EVERY physical step (60 Hz),
every readable JSBSim property under the prefixes position/ velocities/
attitude/ accelerations/ aero/ forces/ moments/ fcs/ propulsion/ inertia/
atmosphere/ metrics/ simulation/ (plus a few extras, see EXTRA_NAMES and the
f16.xml flight_control component names).

Output npz (np.load(..., allow_pickle=False)):
    cols  (C,)   str   property names (+ "in/..." and "derived/..." columns)
    X     (N+1,C) float64  row 0 = state after HostPlant construction
                     (run_ic() + HostPlant's own first run() + the
                     active_engine / set-running writes), before any command;
                     row k>=1 = values read AFTER the k-th fdm.run().
    cmd   (N+1,4) float64  aileron, elevator, rudder, throttle written
                     before the run() that produced row k; row 0 = NaN
                     (no command yet).
    meta  0-d str  JSON: seed, initial conditions, jsbsim version, f16.xml
                     sha256, HostPlant settings, profile, stop reason, X sha256.

Clean-room: only arena/host_plant.py (+ arena/config.py via its import), the
installed jsbsim package and numpy are used.

Usage (repo root):
    .venv/Scripts/python.exe -B selfplay/gpu/ref_record.py --seed 1 --n-steps 1800 \
        --profile zero --init-alt-ft 20000 --init-heading-deg 0 --out some.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import jsbsim  # noqa: E402

from arena.host_plant import (  # noqa: E402
    DT_S,
    FULL_TANK_WRITES,
    HOST_IC_VC_KTS,
    HOST_P1_IC_LAT_DEG,
    HOST_P1_IC_LON_DEG,
    HostPlant,
    f16_xml_path,
    f16_xml_sha256,
    jsbsim_version,
)

FT_PER_M = 1.0 / 0.3048
STOP_ALT_M = 65.0  # stop recording before the aircraft gets lower than 60 m

PREFIXES = (
    "position/", "velocities/", "attitude/", "accelerations/", "aero/", "forces/",
    "moments/", "fcs/", "propulsion/", "inertia/", "atmosphere/", "metrics/", "simulation/",
)
# Extra property names outside the prefixes that matter for the f16 model.
EXTRA_NAMES = (
    "flight-path/gamma-rad", "flight-path/gamma-deg", "flight-path/psi-gt-rad",
    "inertial/sea-level-radius_ft", "gear/gear-pos-norm", "systems/stall-warn-norm", "CDdHT",
)
# In-prefix names that are configuration / flags, not physics.
EXCLUDE_NAMES = {
    "simulation/randomseed": "random seed flag, not physics",
    "atmosphere/randomseed": "random seed flag, not physics",
    "simulation/jsbsim-debug": "debug flag",
    "simulation/pause": "run-control flag",
    "simulation/terminate": "run-control flag",
}
AXES = {"ail": 0, "elev": 1, "rud": 2}
DERIVED = ("derived/aug-cmd", "derived/aug-active")


# --------------------------------------------------------------------------
# property discovery
# --------------------------------------------------------------------------
def parse_catalog(text: str):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.endswith(")") is False:
            continue
        name, _, flags = line.rpartition(" (")
        out.append((name, flags.rstrip(")")))
    return out


def flight_control_names():
    """Every named flight_control component of f16.xml (the pid/summer/switch
    ... nodes), in file order."""
    root = ET.parse(f16_xml_path()).getroot()
    names = []
    for ch in root.find("flight_control").findall("channel"):
        for comp in ch:
            nm = comp.get("name")
            if nm:
                names.append(nm if "/" in nm else "fcs/" + nm)
    return names


def discover(fdm):
    """Return (cols, excluded) where excluded = list of (name, reason)."""
    cat = parse_catalog(fdm.query_property_catalog(""))
    cols, excluded, seen = [], [], set()

    def try_add(name, why_not_prefix=None):
        if name in seen:
            return
        seen.add(name)
        try:
            v = fdm[name]
            v = float(v)
        except Exception as exc:  # noqa: BLE001
            excluded.append((name, f"read error: {type(exc).__name__}"))
            return
        if not math.isfinite(v):
            excluded.append((name, f"non-finite at row 0 ({v})"))
            return
        cols.append(name)

    for name, flags in cat:
        if not name.startswith(PREFIXES):
            continue
        if "R" not in flags:
            excluded.append((name, "write-only"))
            seen.add(name)
            continue
        if name in EXCLUDE_NAMES:
            excluded.append((name, EXCLUDE_NAMES[name]))
            seen.add(name)
            continue
        try_add(name)
    for name in EXTRA_NAMES:
        try_add(name)
    for name in flight_control_names():
        try_add(name)
    return cols, excluded


# --------------------------------------------------------------------------
# command profiles (deterministic given the seed)
# --------------------------------------------------------------------------
def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Obs:
    """Cheap state read for closed-loop profiles."""

    def __init__(self, fdm):
        self.f = fdm

    @property
    def alt(self):
        return self.f["position/h-sl-ft"]

    @property
    def mach(self):
        return self.f["velocities/mach"]

    @property
    def alpha(self):
        return self.f["aero/alpha-deg"]

    @property
    def gamma(self):
        return self.f["flight-path/gamma-deg"]

    @property
    def phi(self):
        return self.f["attitude/phi-deg"]

    @property
    def hdot(self):
        return self.f["velocities/h-dot-fps"]


class Floor:
    """Sticky pull-out recovery so a profile can fly low without hitting the
    ground: wings level first, then full pull + full throttle."""

    def __init__(self, floor_ft):
        self.floor = floor_ft
        self.active = False

    def __call__(self, o: Obs):
        alt, hd, phi = o.alt, o.hdot, o.phi
        margin = (hd * hd) / (2.0 * 110.0) if hd < 0 else 0.0
        if not self.active and alt - 1.5 * margin < self.floor:
            self.active = True
        if self.active and hd > 0 and alt > self.floor + 250.0:
            self.active = False
        if not self.active:
            return None
        a = clip(-0.04 * ((phi + 180.0) % 360.0 - 180.0), -1.0, 1.0)
        e = -1.0 if abs(phi) < 50.0 else 0.0
        return (a, e, 0.0, 1.0)


class Zero:
    def __call__(self, k, o):
        return (0.0, 0.0, 0.0, 0.0)


class Hold:
    def __init__(self, vals):
        self.v = tuple(vals)

    def __call__(self, k, o):
        return self.v


class Step:
    """baseline throttle; one axis steps to amp at t0 for dur seconds."""

    def __init__(self, axis, amp, dur, thr=0.4, t0=1.0):
        self.i, self.amp, self.dur, self.thr, self.t0 = AXES[axis], amp, dur, thr, t0

    def __call__(self, k, o):
        t = (k - 1) * DT_S
        c = [0.0, 0.0, 0.0, self.thr]
        if self.t0 <= t < self.t0 + self.dur:
            c[self.i] = self.amp
        return tuple(c)


class Square:
    """+amp for half a period, -amp for half a period, starting at t0."""

    def __init__(self, axis, amp, period, thr=0.4, t0=1.0):
        self.i, self.amp, self.p, self.thr, self.t0 = AXES[axis], amp, period, thr, t0

    def __call__(self, k, o):
        t = (k - 1) * DT_S
        c = [0.0, 0.0, 0.0, self.thr]
        if t >= self.t0:
            ph = ((t - self.t0) % self.p) / self.p
            c[self.i] = self.amp if ph < 0.5 else -self.amp
        return tuple(c)


class Sched:
    """Piecewise-constant schedule of (t_start_s, (a,e,r,t))."""

    def __init__(self, table):
        self.table = sorted(table, key=lambda x: x[0])

    def __call__(self, k, o):
        t = (k - 1) * DT_S
        cur = self.table[0][1]
        for ts, c in self.table:
            if t >= ts:
                cur = c
        return cur


def thr_sequence():
    """0 -> 1 -> 0, afterburner band (throttle cmd > 0.5 gives pos > 1), idle,
    and values straddling the 0.5 threshold."""
    seq = [
        (0.0, 0.0), (3.0, 1.0), (13.0, 0.0), (19.0, 0.5), (23.0, 0.52),
        (27.0, 0.48), (31.0, 0.75), (35.0, 0.3), (39.0, 1.0), (43.0, 0.49),
        (46.0, 0.51), (49.0, 0.0), (53.0, 1.0), (57.0, 0.25),
    ]
    return Sched([(t, (0.0, 0.0, 0.0, v)) for t, v in seq])


class Rand:
    """(d) piecewise-constant random: every 0.2-2 s all four commands are
    redrawn; surfaces include full travel (+-1), throttle includes 0 and 1.
    Optional floor (ft) enables Floor recovery."""

    def __init__(self, rng, n_steps, floor_ft=None):
        n = n_steps + 1
        cmds = np.zeros((n, 4))
        k = 0
        while k < n:
            seg = int(round(rng.uniform(0.2, 2.0) * 60))
            c = np.empty(4)
            for j in range(3):
                u = rng.random()
                c[j] = rng.choice([-1.0, 1.0]) if u < 0.25 else (0.0 if u < 0.30 else rng.uniform(-1, 1))
            u = rng.random()
            c[3] = 1.0 if u < 0.2 else 0.0 if u < 0.3 else rng.uniform(0, 1)
            cmds[k:k + seg] = c
            k += seg
        self.cmds = cmds
        self.floor = Floor(floor_ft) if floor_ft is not None else None

    def __call__(self, k, o):
        if self.floor is not None:
            r = self.floor(o)
            if r is not None:
                return r
        return tuple(self.cmds[k])


class RandThr:
    """random throttle levels (held 0.5-3 s) with wings-level / level-ish pitch hold."""

    def __init__(self, rng, n_steps):
        n = n_steps + 1
        v = np.zeros(n)
        k = 0
        while k < n:
            seg = int(round(rng.uniform(0.5, 3.0) * 60))
            u = rng.random()
            val = 1.0 if u < 0.15 else 0.0 if u < 0.3 else rng.choice([0.49, 0.5, 0.51]) if u < 0.4 else rng.uniform(0, 1)
            v[k:k + seg] = val
            k += seg
        self.v = v
        self.floor = Floor(6000.0)

    def __call__(self, k, o):
        r = self.floor(o)
        if r is not None:
            return r
        a = clip(-0.03 * o.phi, -1, 1)
        e = clip(0.06 * (o.gamma - 0.0), -1, 1)  # hold gamma ~ 0 (negative elevator = pitch up)
        return (a, e, 0.0, float(self.v[k]))


def gamma_hold(o, gamma_t, phi_t=0.0, kp=0.08, kphi=0.025):
    e = clip(kp * (o.gamma - gamma_t), -1.0, 1.0)  # gamma too low -> e<0 -> pull
    a = clip(kphi * (phi_t - o.phi), -1.0, 1.0)
    return a, e


class Pull:
    """(e) sustained pull to high alpha. Optional pre-phase: hold the initial
    altitude at full throttle until mach > m_min. Then full back stick (bank
    held at `bank` deg) at throttle thr until alpha > 22 deg for hold_s
    seconds (or the Floor says pull out), then recover: wings level, gamma
    hold 0, throttle 0.45."""

    def __init__(self, thr, hold_s, bank=0.0, floor_ft=3000.0, m_min=0.0):
        self.thr, self.hold, self.bank, self.m_min = thr, hold_s, bank, m_min
        self.t_hi = None
        self.phase = -1 if m_min > 0 else 0
        self.fl = Floor(floor_ft)
        self.alt0 = None

    def __call__(self, k, o):
        t = (k - 1) * DT_S
        if self.alt0 is None:
            self.alt0 = o.alt
        if self.phase == -1:
            if o.mach > self.m_min or t > 90.0:
                self.phase = 0
            else:
                gt = clip(0.02 * (self.alt0 - o.alt), -10.0, 10.0)
                a, e = gamma_hold(o, gt)
                return (a, e, 0.0, 1.0)
        if self.phase == 0 and t < 1.0 and self.m_min == 0:
            return (0.0, 0.0, 0.0, self.thr)
        r = self.fl(o)
        if r is not None and self.phase == 0:
            self.phase = 1
        if self.phase == 0:
            if o.alpha > 22.0 and self.t_hi is None:
                self.t_hi = t
            if self.t_hi is not None and t - self.t_hi > self.hold:
                self.phase = 1
            a = clip(0.03 * (self.bank - o.phi), -1, 1)
            return (a, -1.0, 0.0, self.thr)
        if r is not None:
            return r
        a, e = gamma_hold(o, 0.0)
        return (a, e, 0.0, 0.45)


class Dive:
    """(f) dive: throttle 1 (AB), track gamma_t until mach > m_hi or alt <
    floor, then pull out to level and hold level 3 s."""

    def __init__(self, gamma_t, m_hi=0.95, floor_ft=4000.0, thr=1.0):
        self.g, self.m_hi, self.floor, self.thr = gamma_t, m_hi, floor_ft, thr
        self.phase = 0
        self.t_rec = None

    def __call__(self, k, o):
        t = (k - 1) * DT_S
        if self.phase == 0:
            if o.mach > self.m_hi or o.alt < self.floor + 1.2 * max(0.0, -o.hdot) ** 2 / 220.0:
                self.phase, self.t_rec = 1, t
            a, e = gamma_hold(o, self.g if t > 1.0 else o.gamma)
            return (a, e, 0.0, self.thr)
        a, e = gamma_hold(o, 0.0)
        return (a, e, 0.0, 0.45 if t - self.t_rec > 3.0 else 1.0)


class Climb:
    """(f) zoom climb: throttle 0 (or thr), track gamma_t until mach < m_lo
    (or alpha > 25), then nose over to gamma -10 for 4 s and level."""

    def __init__(self, gamma_t, m_lo=0.35, thr=0.0):
        self.g, self.m_lo, self.thr = gamma_t, m_lo, thr
        self.phase = 0
        self.t_rec = None

    def __call__(self, k, o):
        t = (k - 1) * DT_S
        if self.phase == 0:
            if o.mach < self.m_lo:
                self.phase, self.t_rec = 1, t
            a, e = gamma_hold(o, self.g if t > 1.0 else o.gamma, kp=0.05)
            return (a, e, 0.0, self.thr)
        a, e = gamma_hold(o, -15.0 if t - self.t_rec < 6.0 else 0.0)
        return (a, e, 0.0, 0.45)


class LowAlt:
    """(g) low-altitude flying: hold alt_hold_ft with a gamma loop, random
    throttle mode, random bank changes, short pulls. Floor recovery as safety
    net (60 m stop in the recorder is the hard guard)."""

    def __init__(self, rng, n_steps, alt_hold_ft, thr_mode):
        self.hold, self.mode = alt_hold_ft, thr_mode
        n = n_steps + 1
        # bank target and pull bursts, piecewise constant 1.5-5 s
        self.bank = np.zeros(n)
        self.pull = np.zeros(n)
        self.thr = np.zeros(n)
        for arr, lo, hi in ((self.bank, 1.5, 5.0), (self.pull, 2.0, 6.0), (self.thr, 2.0, 6.0)):
            k = 0
            while k < n:
                seg = int(round(rng.uniform(lo, hi) * 60))
                if arr is self.bank:
                    val = rng.uniform(-70, 70) if rng.random() < 0.7 else 0.0
                elif arr is self.pull:
                    val = rng.uniform(0.3, 1.0) if rng.random() < 0.25 else 0.0
                else:
                    val = rng.uniform(0.0, 1.0)
                arr[k:k + seg] = val
                k += seg
        self.fl = Floor(300.0)

    def __call__(self, k, o):
        r = self.fl(o)
        if r is not None:
            return r
        gt = clip(0.015 * (self.hold - o.alt), -15.0, 15.0)
        phi_t = float(self.bank[k])
        a, e = gamma_hold(o, gt, phi_t)
        # lift compensation in the turn
        c = math.cos(math.radians(min(abs(o.phi), 75.0)))
        e -= 0.25 * (1.0 / c - 1.0)
        e -= float(self.pull[k])
        e = clip(e, -1.0, 1.0)
        if self.mode == "idle":
            t = 0.0
        elif self.mode == "mil":
            t = 0.45
        elif self.mode == "ab":
            t = 1.0
        else:
            t = float(self.thr[k])
        return (a, e, 0.0, t)


def parse_profile(spec: str, rng, n_steps: int):
    p = spec.split(":")
    name, a = p[0], p[1:]
    if name == "zero":
        return Zero()
    if name == "hold":  # hold:a,e,r,t
        return Hold([float(x) for x in a[0].split(",")])
    if name == "step":  # step:axis:amp:dur[:thr]
        return Step(a[0], float(a[1]), float(a[2]), float(a[3]) if len(a) > 3 else 0.4)
    if name == "square":  # square:axis:amp:period[:thr]
        return Square(a[0], float(a[1]), float(a[2]), float(a[3]) if len(a) > 3 else 0.4)
    if name == "thrseq":
        return thr_sequence()
    if name == "thrrand":
        return RandThr(rng, n_steps)
    if name == "rand":  # rand[:floor_ft]
        return Rand(rng, n_steps, float(a[0]) if a else None)
    if name == "pull":  # pull:thr:hold_s[:bank_deg[:floor_ft[:m_min]]]
        return Pull(float(a[0]), float(a[1]), float(a[2]) if len(a) > 2 else 0.0,
                    float(a[3]) if len(a) > 3 else 3000.0, float(a[4]) if len(a) > 4 else 0.0)
    if name == "dive":  # dive:gamma[:m_hi[:floor_ft]]
        return Dive(float(a[0]), float(a[1]) if len(a) > 1 else 0.95, float(a[2]) if len(a) > 2 else 4000.0)
    if name == "climb":  # climb:gamma[:m_lo[:thr]]
        return Climb(float(a[0]), float(a[1]) if len(a) > 1 else 0.35, float(a[2]) if len(a) > 2 else 0.0)
    if name == "lowalt":  # lowalt:hold_ft:mode(idle|mil|ab|rand)
        return LowAlt(rng, n_steps, float(a[0]), a[1] if len(a) > 1 else "rand")
    raise SystemExit(f"unknown profile {spec!r}")


# --------------------------------------------------------------------------
# recording
# --------------------------------------------------------------------------
def build_plant(lat, lon, alt, psi, vc):
    return HostPlant(
        lat_deg=lat, lon_deg=lon, alt_ft=alt, psi_deg=psi,
        fuel_mode="host_full", gear_mode="host_up", vc_kts=vc,
    )


def record(args):
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    plant = build_plant(HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG, args.init_alt_ft,
                        args.init_heading_deg, args.init_vc_kts)
    fdm = plant.fdm
    prop_cols, excluded = discover(fdm)
    cols = prop_cols + [f"in/tank{i}-write-lbs" for i in range(4)] + list(DERIVED)
    nprop = len(prop_cols)
    ncol = len(cols)
    names_arr = np.array(cols)
    tank_vals = [v for _, v in FULL_TANK_WRITES]
    thr_pos_idx = prop_cols.index("fcs/throttle-pos-norm")

    rng = np.random.default_rng(args.seed)
    prof = parse_profile(args.profile, rng, args.n_steps)
    obs = Obs(fdm)

    X = np.empty((args.n_steps + 1, ncol), dtype=np.float64)
    cmd = np.full((args.n_steps + 1, 4), np.nan, dtype=np.float64)

    def read_row(i, tanks):
        row = X[i]
        for j in range(nprop):
            row[j] = fdm[prop_cols[j]]
        row[nprop:nprop + 4] = tanks
        tp = row[thr_pos_idx]
        row[nprop + 4] = max(tp - 1.0, 0.0)
        row[nprop + 5] = 1.0 if tp > 1.0 else 0.0

    # row 0: after HostPlant's own first run(); tanks were written (full) by it
    read_row(0, tank_vals)
    stop = "n_steps reached"
    n_done = 0
    for k in range(1, args.n_steps + 1):
        if obs.alt / FT_PER_M < STOP_ALT_M:
            stop = f"alt < {STOP_ALT_M} m before step {k}"
            break
        c = prof(k, obs)
        if not all(math.isfinite(x) for x in c):
            stop = "non-finite command"
            break
        c = (clip(c[0], -1.0, 1.0), clip(c[1], -1.0, 1.0), clip(c[2], -1.0, 1.0), clip(c[3], 0.0, 1.0))
        cmd[k] = c
        plant.step(*c)
        read_row(k, tank_vals)
        n_done = k
        if not np.isfinite(X[k, :nprop]).all():
            stop = f"non-finite state at step {k}"
            break
    X = np.ascontiguousarray(X[: n_done + 1])
    cmd = np.ascontiguousarray(cmd[: n_done + 1])

    x_sha = hashlib.sha256(X.tobytes()).hexdigest()
    meta = {
        "seed": args.seed,
        "profile": args.profile,
        "n_steps_requested": args.n_steps,
        "n_steps_recorded": n_done,
        "stop_reason": stop,
        "init": {
            "lat_deg": HOST_P1_IC_LAT_DEG, "lon_deg": HOST_P1_IC_LON_DEG,
            "alt_ft": args.init_alt_ft, "psi_deg": args.init_heading_deg, "vc_kts": args.init_vc_kts,
            "theta_deg": 0.0, "phi_deg": 0.0,
        },
        "jsbsim_version": jsbsim_version(),
        "f16_xml_sha256": f16_xml_sha256(),
        "hostplant": {"fuel_mode": "host_full", "gear_mode": "host_up", "dt_s": DT_S,
                      "default_vc_kts": HOST_IC_VC_KTS},
        "row0": "after HostPlant construction (run_ic + first run + active_engine/set-running writes); no command yet",
        "cmd_layout": "cmd[k] = (aileron, elevator, rudder, throttle) written before the run() giving X[k]; cmd[0] = NaN",
        "n_prop_cols": nprop,
        "n_cols": ncol,
        "excluded": excluded,
        "X_sha256": x_sha,
        "argv": sys.argv[1:],
    }
    np.savez_compressed(out, cols=names_arr, X=X, cmd=cmd, meta=np.array(json.dumps(meta)))
    print(f"{out.name}: steps={n_done} cols={ncol} stop={stop!r} X_sha256={x_sha}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-steps", type=int, required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--init-alt-ft", type=float, required=True)
    ap.add_argument("--init-heading-deg", type=float, default=0.0)
    ap.add_argument("--init-vc-kts", type=float, default=HOST_IC_VC_KTS,
                    help="HostPlant vc_kts argument (default: the HOST's 340)")
    ap.add_argument("--out", required=True)
    return record(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
