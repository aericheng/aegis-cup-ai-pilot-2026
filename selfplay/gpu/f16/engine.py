"""f16 single turbine engine (propulsion), batched PyTorch float64 port.

Algorithms follow JSBSim 1.3.1 (LGPL 2.1):
  src/models/propulsion/FGTurbine.cpp / FGTurbine.h  (Calculate, Run, Off, SpinUp,
      Start, Stall, Seize, Trim, Seek, FGSpoolUp, FGSimplifiedTSFC)
  src/models/propulsion/FGEngine.cpp, FGThruster.cpp/.h (direct thruster)
  src/models/propulsion/FGForce.cpp (GetBodyForces, custom transform)
  src/models/FGPropulsion.cpp (Run, ConsumeFuel, InitRunning, GetSteadyState)
  src/models/FGMassBalance.cpp (StructuralToBody)
  src/math/FGTable.cpp (2D table lookup, clamped; reproduced operation by operation)

Tables, engine constants and thruster geometry are parsed at run time from the
installed jsbsim package (engine/F100-PW-229.xml, aircraft/f16/f16.xml).

Interface (pure function, explicit state)::

    params = load_params(device)
    state0, out0 = initial_state(params, inputs0)      # == row 0 of a HostPlant record
    state1, out1 = step(params, state0, inputs)         # == row k from row k-1, dt = 1/60

``inputs`` is a dict of [B] float64 tensors, all THIS step's values (same row as the
output, see report section "execution order"):
    throttle_pos   fcs/throttle-pos-norm
    mach           velocities/mach
    density_alt    atmosphere/density-altitude (ft)
    density_ratio  atmosphere/sigma
    temperature    atmosphere/T-R (Rankine)
    qbar           aero/qbar-psf
    cg_x, cg_y, cg_z   inertia/cg-x-in, -y-in, -z-in (structural frame, inches)
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, NamedTuple, Tuple

import torch

from . import num

DT_DEFAULT = 1.0 / 60.0  # FGFDMExec dT (set_dt(1/60)); Propulsion rate 1 -> TotalDeltaT = dT
INCHTOFT = 1.0 / 12.0    # FGJSBBase.h:304

# phase codes (FGTurbine.h enum phase)
P_OFF, P_RUN, P_SPINUP, P_START, P_STALL, P_SEIZE, P_TRIM = 0, 1, 2, 3, 4, 5, 6


def _jsbsim_root() -> Path:
    import jsbsim
    return Path(jsbsim.get_default_root_dir())


# --------------------------------------------------------------------------- tables
class Table2D:
    """FGTable 2-D (tt2D) lookup, operation order copied from FGTable.cpp:626-657.
    Keys outside the table are clamped (cFactor/rFactor constrained to [0,1])."""

    def __init__(self, row_hdr, col_hdr, vals, device, dtype=torch.float64):
        self.rh = torch.tensor(row_hdr, dtype=dtype, device=device)
        self.ch = torch.tensor(col_hdr, dtype=dtype, device=device)
        self.v = torch.tensor(vals, dtype=dtype, device=device)
        self.nR = len(row_hdr)
        self.nC = len(col_hdr)

    @staticmethod
    def _axis(hdr, key, n):
        # while(Data[c] < key && c < n) c++  starting at c=2 (1-based)  ->  j in [1, n-1]
        j = torch.searchsorted(hdr, key.contiguous(), right=False)
        j = j.clamp(1, n - 1)
        x0 = hdr[j - 1]
        span = hdr[j] - x0
        f = ((key - x0) / span).clamp(0.0, 1.0)
        return j, f

    def __call__(self, row_key, col_key):
        c, cf = self._axis(self.ch, col_key, self.nC)
        r, rf = self._axis(self.rh, row_key, self.nR)
        col1 = rf * self.v[r, c - 1] + (1.0 - rf) * self.v[r - 1, c - 1]
        col2 = rf * self.v[r, c] + (1.0 - rf) * self.v[r - 1, c]
        return cf * (col2 - col1) + col1


def _parse_table(fn_el, device, dtype=torch.float64):
    tab = fn_el.find("table")
    row_var = col_var = None
    for iv in tab.findall("independentVar"):
        if iv.get("lookup") == "row":
            row_var = iv.text.strip()
        elif iv.get("lookup") == "column":
            col_var = iv.text.strip()
    assert row_var == "velocities/mach" and col_var == "atmosphere/density-altitude", (row_var, col_var)
    rows = [ln.split() for ln in tab.find("tableData").text.strip().splitlines() if ln.strip()]
    col_hdr = [float(x) for x in rows[0]]
    row_hdr = [float(r[0]) for r in rows[1:]]
    vals = [[float(x) for x in r[1:]] for r in rows[1:]]
    return Table2D(row_hdr, col_hdr, vals, device, dtype)


# --------------------------------------------------------------------------- params
@dataclass
class EngineParams:
    device: torch.device
    mil_thrust: float
    max_thrust: float
    bypass_ratio: float
    bleed: float
    tsfc: float
    atsfc: float
    idle_n1: float
    idle_n2: float
    max_n1: float
    max_n2: float
    ignition_n1: float
    ignition_n2: float
    n1_spinup: float
    n2_spinup: float
    n1_start_rate: float
    n2_start_rate: float
    n1_spindown: float
    n2_spindown: float
    augmented: int
    augmethod: int
    idle_ff: float
    idle_tab: Table2D
    mil_tab: Table2D
    aug_tab: Table2D
    # thruster (FGThruster / FGForce)
    thr_loc_in: Tuple[float, float, float]
    mT: torch.Tensor  # 3x3 custom transform (FGForce::UpdateCustomTransformMatrix)
    fuel_density: float  # lbs/gal for fuel-flow-rate-gph
    spool_delay: Dict[str, float]


def load_params(device="cpu", dtype=torch.float64) -> EngineParams:
    device = torch.device(device)
    root = _jsbsim_root()
    eng = ET.parse(root / "engine" / "F100-PW-229.xml").getroot()
    f16 = ET.parse(root / "aircraft" / "f16" / "f16.xml").getroot()

    def num(tag, default):
        e = eng.find(tag)
        return float(e.text) if e is not None else default

    tabs = {f.get("name"): _parse_table(f, device, dtype) for f in eng.findall("function")}
    mil = num("milthrust", 10000.0)
    bpr = num("bypassratio", 0.0)

    prop = f16.find("propulsion")
    thr = prop.find("engine").find("thruster")
    loc = thr.find("location")
    assert loc.get("unit") == "IN"
    xyz = tuple(float(loc.find(k).text) for k in ("x", "y", "z"))
    ori = thr.find("orient")
    assert ori.get("unit") == "DEG"
    d2r = math.pi / 180.0
    roll, pitch, yaw = (float(ori.find(k).text) * d2r for k in ("roll", "pitch", "yaw"))
    cp, sp, cr, sr, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll), math.cos(yaw), math.sin(yaw)
    srsp, crcy, crsy = sr * sp, cr * cy, cr * sy
    mT = torch.tensor([[cp * cy, srsp * cy - crsy, crcy * sp + sr * sy],
                       [cp * sy, srsp * sy + crcy, crsy * sp - sr * cy],
                       [-sp, sr * cp, cr * cp]], dtype=dtype, device=device)
    # fuel density: FGPropulsion::Load takes the (last) fuel tank density; default tank density 6.6 lb/gal
    dens = 6.6
    for t in prop.findall("tank"):
        if t.find("density") is not None:
            dens = float(t.find("density").text)

    return EngineParams(
        device=device, mil_thrust=mil, max_thrust=num("maxthrust", 10000.0), bypass_ratio=bpr,
        bleed=num("bleed", 0.0), tsfc=num("tsfc", 0.8), atsfc=num("atsfc", 1.7),
        idle_n1=num("idlen1", 30.0), idle_n2=num("idlen2", 60.0),
        max_n1=num("maxn1", 100.0), max_n2=num("maxn2", 100.0),
        ignition_n1=num("ignitionn1", 5.21), ignition_n2=num("ignitionn2", 25.18),
        n1_spinup=num("n1spinup", 1.0), n2_spinup=num("n2spinup", 3.0),
        n1_start_rate=num("n1startrate", 1.4), n2_start_rate=num("n2startrate", 2.0),
        n1_spindown=num("n1spindown", 2.0), n2_spindown=num("n2spindown", 2.0),
        augmented=int(num("augmented", 0)), augmethod=int(num("augmethod", 0)),
        idle_ff=math.pow(mil, 0.2) * 107.0,
        idle_tab=tabs["IdleThrust"], mil_tab=tabs["MilThrust"], aug_tab=tabs["AugThrust"],
        thr_loc_in=xyz, mT=mT, fuel_density=dens,
        # FGSpoolUp: delay = factor * 90.0 / (BPR + 3.0)   (FGTurbine.h:330)
        spool_delay={"N1up": 1.0 * 90.0 / (bpr + 3.0), "N1dn": 2.4 * 90.0 / (bpr + 3.0),
                     "N2up": 1.0 * 90.0 / (bpr + 3.0), "N2dn": 3.0 * 90.0 / (bpr + 3.0)},
    )


# --------------------------------------------------------------------------- state
class EngineState(NamedTuple):
    """Hidden + visible engine state, each a [B] tensor (bool/int where noted).

    n1, n2, fuel_used  : have properties (propulsion/engine/n1, n2, fuel-used-lbs)
    n2norm             : FGTurbine::N2norm member; = (n2 - IdleN2)/N2_factor of the last Run()
    ff_pph             : FGTurbine::FuelFlow_pph (property fuel-flow-rate-pps = ff_pph/3600, except row 0)
    tsfc_corr          : correctedTSFC (property propulsion/engine/tsfc)
    augmentation       : FGTurbine::Augmentation member (bool)
    phase              : int64, P_* codes
    running, starter, cutoff, starved, stalled, seized : bool flags
    """
    n1: torch.Tensor
    n2: torch.Tensor
    n2norm: torch.Tensor
    ff_pph: torch.Tensor
    tsfc_corr: torch.Tensor
    fuel_used: torch.Tensor
    augmentation: torch.Tensor
    phase: torch.Tensor
    running: torch.Tensor
    starter: torch.Tensor
    cutoff: torch.Tensor
    starved: torch.Tensor
    stalled: torch.Tensor
    seized: torch.Tensor


def _seek(v, target, accel, decel, dt):
    """FGTurbine::Seek (FGTurbine.cpp:~298)."""
    dn = v - dt * decel
    dn = torch.where(dn < target, target, dn)
    up = v + dt * accel
    up = torch.where(up > target, target, up)
    return torch.where(v > target, dn, torch.where(v < target, up, v))


def _spool(p, which, n2norm, density_ratio):
    """FGSpoolUp::GetValue (FGTurbine.h:332-336)."""
    n = torch.clamp(n2norm + 0.1, max=1.0)
    om = 1.0 - n
    return num.sdiv(p.spool_delay[which], 1 + 3 * om * om * om + (1 - density_ratio))


def _tsfc(p, temperature, n2norm):
    """FGSimplifiedTSFC::GetValue (FGTurbine.h:350-354)."""
    om = 1 - n2norm
    return p.tsfc * num.sqrt(temperature / 389.7) * (0.84 + om * om)


def _lookups(p, inp):
    mach, dalt = inp["mach"], inp["density_alt"]
    return p.idle_tab(mach, dalt), p.mil_tab(mach, dalt), p.aug_tab(mach, dalt)


def _thruster(p, thrust, inp):
    """FGThruster::Calculate + FGForce::GetBodyForces (direct thruster, reverser angle 0)."""
    T = math.cos(0.0) * thrust
    z = torch.zeros_like(T)
    # vFb = mT * (T,0,0)
    fx = p.mT[0, 0] * T + p.mT[0, 1] * z + p.mT[0, 2] * z
    fy = p.mT[1, 0] * T + p.mT[1, 1] * z + p.mT[1, 2] * z
    fz = p.mT[2, 0] * T + p.mT[2, 1] * z + p.mT[2, 2] * z
    # vDXYZ = StructuralToBody(acting location) (FGMassBalance.cpp:363)
    lx, ly, lz = p.thr_loc_in
    dx = INCHTOFT * (inp["cg_x"] - lx)
    dy = INCHTOFT * (ly - inp["cg_y"])
    dz = INCHTOFT * (inp["cg_z"] - lz)
    # vM = vMn(=0) + vDXYZ x vFb (FGColumnVector3 operator*)
    mx = dy * fz - dz * fy
    my = dz * fx - dx * fz
    mz = dx * fy - dy * fx
    return T, (fx, fy, fz), (mx, my, mz)


# --------------------------------------------------------------------------- initial state
def initial_state(p: EngineParams, inp: Dict[str, torch.Tensor], dt: float = DT_DEFAULT):
    """Engine state right after HostPlant construction (row 0 of a record).

    Sequence (see report): RunIC (dT=0 -> phase Trim) ; starter_cmd=1 ; first run() ->
    Trim->Off->SpinUp ; active_engine/set-running=-1 -> FGPropulsion::InitRunning ->
    SetEngineRunning (throttle=1, N1/N2=idle, Calculate, phase=Run) -> GetSteadyState()
    iterates Calculate() with TotalDeltaT=0.5 (phase Start -> Run) until thrust is steady,
    with ThrottlePos = 1 and the inputs of the first run().  The fixed point is
    N1 = N2 = Max, N2norm = 1, FuelFlow_pph = max(thrust*tsfc, IdleFF), no augmentation.
    FuelFlowRate (fuel-flow-rate-pps) stays 0 and fuel used is 0 (CalcFuelNeed was never called
    after the steady-state loop; ConsumeFuel is skipped in trim status)."""
    B = inp["mach"].shape[0]
    dev = inp["mach"].device
    dty = inp["mach"].dtype
    f = lambda v: torch.full((B,), v, dtype=dty, device=dev)
    z = torch.zeros(B, dtype=dty, device=dev)
    n1 = f(p.idle_n1 + 1.0 * (p.max_n1 - p.idle_n1))
    n2 = f(p.idle_n2 + 1.0 * (p.max_n2 - p.idle_n2))
    n2norm = (n2 - p.idle_n2) / (p.max_n2 - p.idle_n2)
    idle_l, mil_l, aug_l = _lookups(p, inp)
    idlet = p.mil_thrust * idle_l
    milt = (p.mil_thrust - idlet) * mil_l
    thrust = idlet + (milt * n2norm * n2norm)
    tsfc = _tsfc(p, inp["temperature"], n2norm)
    ff = thrust * tsfc
    ff = torch.where(ff < p.idle_ff, torch.full_like(ff, p.idle_ff), ff)
    thrust = thrust * (1.0 - p.bleed)
    tb = lambda v: torch.full((B,), v, dtype=torch.bool, device=dev)
    st = EngineState(n1=n1, n2=n2, n2norm=n2norm, ff_pph=ff, tsfc_corr=tsfc, fuel_used=z,
                     augmentation=tb(False), phase=torch.full((B,), P_RUN, dtype=torch.int64, device=dev),
                     running=tb(True), starter=tb(False), cutoff=tb(False), starved=tb(False),
                     stalled=tb(False), seized=tb(False))
    out = _outputs(p, st, thrust, inp, jnp_ff_rate=z, aug_cmd=z)
    return st, out


def _outputs(p, st, thrust, inp, jnp_ff_rate, aug_cmd):
    T, F, M = _thruster(p, thrust, inp)
    idle_l, mil_l, aug_l = _lookups(p, inp)
    return {
        "n1": st.n1, "n2": st.n2, "thrust": T,
        "fuel_flow_pps": jnp_ff_rate,
        "fuel_flow_gph": jnp_ff_rate * 3600 / p.fuel_density,
        "fuel_used": st.fuel_used,
        "idle_thrust_fn": idle_l, "mil_thrust_fn": mil_l, "aug_thrust_fn": aug_l,
        "tsfc": st.tsfc_corr, "atsfc": torch.full_like(T, p.atsfc),
        "max_n1": torch.full_like(T, p.max_n1), "max_n2": torch.full_like(T, p.max_n2),
        "stalled": st.stalled.to(T.dtype), "seized": st.seized.to(T.dtype),
        "aug_cmd": aug_cmd, "aug_active": (inp["throttle_pos"] > 1.0).to(T.dtype),
        "fbx": F[0], "fby": F[1], "fbz": F[2],
        "mx": M[0], "my": M[1], "mz": M[2],
    }


# --------------------------------------------------------------------------- step
def step(p: EngineParams, st: EngineState, inp: Dict[str, torch.Tensor], dt: float = DT_DEFAULT):
    """One FGPropulsion::Run() for the single F100 engine (Calculate + ConsumeFuel).

    Tanks are assumed to hold fuel above the unusable amount (host_full writes them full
    every step), so Starved is always False here: ConsumeFuel sets it False after Calculate
    and CalcFuelNeed runs every step.  `st.starved` is still honoured inside Calculate
    (it carries the value ConsumeFuel set in the previous step)."""
    tp_in = inp["throttle_pos"]
    qbar, dr, T_r = inp["qbar"], inp["density_ratio"], inp["temperature"]
    n1f = p.max_n1 - p.idle_n1
    n2f = p.max_n2 - p.idle_n2

    # --- FGTurbine::Calculate prologue
    aug_cmd = torch.where(tp_in > 1.0, tp_in - 1.0, torch.zeros_like(tp_in))
    tp = torch.where(tp_in > 1.0, tp_in - aug_cmd, tp_in)

    phase, running, starter, cutoff = st.phase, st.running, st.starter, st.cutoff
    n1, n2, n2norm, ff, tsfc_c, aug = st.n1, st.n2, st.n2norm, st.ff_pph, st.tsfc_corr, st.augmentation
    stalled, seized, starved = st.stalled, st.seized, st.starved
    trim_now = (dt == 0)

    # trim finished: Running && !Starved -> Run (N1/N2 set from throttle) else Off
    fin = (phase == P_TRIM) & (not trim_now)
    to_run = fin & running & ~starved
    to_off = fin & ~(running & ~starved)
    n2 = torch.where(to_run, p.idle_n2 + tp * n2f, n2)
    n1 = torch.where(to_run, p.idle_n1 + tp * n1f, n1)
    phase = torch.where(to_run, torch.full_like(phase, P_RUN), phase)
    cutoff = torch.where(to_run, torch.zeros_like(cutoff), cutoff)
    phase = torch.where(to_off, torch.full_like(phase, P_OFF), phase)
    cutoff = torch.where(to_off, torch.ones_like(cutoff), cutoff)

    phase = torch.where(~running & cutoff & starter & (phase == P_OFF), torch.full_like(phase, P_SPINUP), phase)
    phase = torch.where((starter | (qbar > 30.0)) & ~running & ~cutoff & (n2 > 15.0), torch.full_like(phase, P_START), phase)
    phase = torch.where(cutoff & (phase != P_SPINUP), torch.full_like(phase, P_OFF), phase)
    if trim_now:
        phase = torch.full_like(phase, P_TRIM)
    phase = torch.where(starved, torch.full_like(phase, P_OFF), phase)
    phase = torch.where(stalled, torch.full_like(phase, P_STALL), phase)
    phase = torch.where(seized, torch.full_like(phase, P_SEIZE), phase)

    idle_l, mil_l, aug_l = _lookups(p, inp)
    idlet = p.mil_thrust * idle_l
    milt = (p.mil_thrust - idlet) * mil_l
    zero = torch.zeros_like(tp)
    one = torch.ones_like(tp)

    # ---- phase Off
    o_ff = _seek(ff, zero, torch.full_like(ff, 1000.0), torch.full_like(ff, 10000.0), dt)
    o_n1 = _seek(n1, qbar / 10.0, n1 / 2.0 + 0.1, n1 / p.n1_spindown, dt)
    o_n2 = _seek(n2, qbar / 15.0, n2 / 2.0 + 0.1, n2 / p.n2_spindown, dt)

    # ---- phase Run
    N2up = _spool(p, "N2up", n2norm, dr)
    N2dn = _spool(p, "N2dn", n2norm, dr)
    N1up = _spool(p, "N1up", n2norm, dr)
    N1dn = _spool(p, "N1dn", n2norm, dr)
    r_n2 = _seek(n2, p.idle_n2 + tp * n2f, N2up, N2dn, dt)
    r_n1 = _seek(n1, p.idle_n1 + tp * n1f, N1up, N1dn, dt)
    r_n2norm = (r_n2 - p.idle_n2) / n2f
    thr = idlet + (milt * r_n2norm * r_n2norm)
    r_tsfc = _tsfc(p, T_r, r_n2norm)
    r_tsfc = torch.where(aug, tsfc_c, r_tsfc)  # only updated when !Augmentation (previous step's flag)
    ff_na = _seek(ff, thr * r_tsfc, torch.full_like(ff, 1000.0), torch.full_like(ff, 10000.0), dt)
    ff_na = torch.where(ff_na < p.idle_ff, torch.full_like(ff_na, p.idle_ff), ff_na)
    r_ff = torch.where(aug, ff, ff_na)
    thr = torch.where(aug, thr, thr * (1.0 - p.bleed))
    r_aug = aug
    if p.augmethod == 1:
        r_aug = (tp > 0.99) & (r_n2 > 97.0)
    if p.augmented == 1 and p.augmethod < 2:
        t_aug = aug_l * p.max_thrust
        use = r_aug
        thr = torch.where(use, t_aug, thr)
        ff_a = _seek(r_ff, thr * p.atsfc, torch.full_like(ff, 5000.0), torch.full_like(ff, 10000.0), dt)
        r_ff = torch.where(use, ff_a, r_ff)
    if p.augmethod == 2:
        has = aug_cmd > 0.0
        tdiff = (p.max_thrust * aug_l) - thr
        thr_a = thr + (tdiff * torch.clamp(aug_cmd, max=1.0))
        ff_a = _seek(r_ff, thr_a * p.atsfc, torch.full_like(ff, 5000.0), torch.full_like(ff, 10000.0), dt)
        thr = torch.where(has, thr_a, thr)
        r_ff = torch.where(has, ff_a, r_ff)
        r_aug = has
    r_phase = torch.full_like(phase, P_RUN)
    r_phase = torch.where(cutoff | starved, torch.full_like(phase, P_OFF), r_phase)

    # ---- phase SpinUp
    s_n2 = _seek(n2, torch.full_like(n2, p.ignition_n2), torch.full_like(n2, p.n2_spinup), n2 / 2.0, dt)
    s_n1 = _seek(n1, torch.full_like(n1, p.ignition_n1), torch.full_like(n1, p.n1_spinup), n1 / 2.0, dt)
    s_phase = torch.where(~starter, torch.full_like(phase, P_OFF), torch.full_like(phase, P_SPINUP))

    # ---- phase Start
    can = (n2 > 15.0) & ~starved
    lo = n2 < p.idle_n2
    st_n2 = _seek(n2, torch.full_like(n2, p.idle_n2), torch.full_like(n2, p.n2_start_rate), n2 / 2.0, dt)
    st_n1 = _seek(n1, torch.full_like(n1, p.idle_n1), torch.full_like(n1, p.n1_start_rate), n1 / 2.0, dt)
    cond_lo = can & lo
    st_n2o = torch.where(cond_lo, st_n2, n2)
    st_n1o = torch.where(cond_lo, st_n1, n1)
    st_ff = torch.where(cond_lo, p.idle_ff * st_n2 / p.idle_n2, ff)
    abort = cond_lo & ~starter & (qbar < 30.0)
    st_phase = torch.full_like(phase, P_START)
    st_phase = torch.where(abort, torch.full_like(phase, P_OFF), st_phase)
    st_phase = torch.where(can & ~lo, torch.full_like(phase, P_RUN), st_phase)
    st_phase = torch.where(~can, torch.full_like(phase, P_OFF), st_phase)
    st_running = torch.where(can & ~lo, torch.ones_like(running), running)
    st_starter = torch.where(can & ~lo | ~can, torch.zeros_like(starter), starter)

    # ---- phase Stall
    sl_ff = torch.full_like(ff, p.idle_ff)
    sl_n1 = _seek(n1, qbar / 10.0, zero, n1 / 10.0, dt)
    sl_n2 = _seek(n2, qbar / 15.0, zero, n2 / 10.0, dt)
    clr = tp < 0.01
    sl_phase = torch.where(clr, torch.full_like(phase, P_RUN), torch.full_like(phase, P_STALL))
    sl_stalled = torch.where(clr, torch.zeros_like(stalled), stalled)

    # ---- phase Seize
    z_n2 = torch.zeros_like(n2)
    z_n1 = _seek(n1, qbar / 20.0, zero, n1 / 15.0, dt)
    z_ff = torch.where(cutoff, zero, torch.full_like(ff, p.idle_ff))

    # ---- phase Trim (thrust only)
    t_n2 = p.idle_n2 + tp * n2f
    t_n2norm = (t_n2 - p.idle_n2) / n2f
    t_thr = (idlet + (milt * t_n2norm * t_n2norm)) * (1.0 - p.bleed)
    if p.augmethod == 2:
        t_thr = torch.where(aug_cmd > 0.0, t_thr + ((p.max_thrust * aug_l) - t_thr) * torch.clamp(aug_cmd, max=1.0), t_thr)

    def sel(default, **kw):
        out = default
        for code, val in kw.items():
            out = torch.where(phase == int(code[1:]), val, out)
        return out

    new_n1 = sel(n1, p0=o_n1, p1=r_n1, p2=s_n1, p3=st_n1o, p4=sl_n1, p5=z_n1)
    new_n2 = sel(n2, p0=o_n2, p1=r_n2, p2=s_n2, p3=st_n2o, p4=sl_n2, p5=z_n2)
    new_ff = sel(ff, p0=o_ff, p1=r_ff, p2=zero, p3=st_ff, p4=sl_ff, p5=z_ff)
    new_n2norm = sel(n2norm, p1=r_n2norm)
    new_tsfc = sel(tsfc_c, p1=r_tsfc)
    new_aug = sel(aug, p0=torch.zeros_like(aug), p1=r_aug)
    new_running = sel(running, p0=torch.zeros_like(running), p1=torch.ones_like(running),
                      p2=torch.zeros_like(running), p3=st_running, p5=torch.zeros_like(running))
    new_starter = sel(starter, p1=torch.zeros_like(starter), p3=st_starter)
    new_phase = sel(phase, p1=r_phase, p2=s_phase, p3=st_phase, p4=sl_phase)
    new_stalled = sel(stalled, p4=sl_stalled)
    thrust = sel(zero, p1=thr, p6=t_thr)

    # ConsumeFuel (FGPropulsion.cpp:~150): tanks full -> Starved = False; CalcFuelNeed
    ff_rate = new_ff / 3600.0
    expended = ff_rate * dt
    new_fuel_used = st.fuel_used + expended

    new = EngineState(n1=new_n1, n2=new_n2, n2norm=new_n2norm, ff_pph=new_ff, tsfc_corr=new_tsfc,
                      fuel_used=new_fuel_used, augmentation=new_aug, phase=new_phase,
                      running=new_running, starter=new_starter, cutoff=cutoff,
                      starved=torch.zeros_like(starved), stalled=new_stalled, seized=seized)
    return new, _outputs(p, new, thrust, inp, jnp_ff_rate=ff_rate, aug_cmd=aug_cmd)


def inputs_from_record(cols, X, device="cpu"):
    """Build the engine `inputs` dict (all rows) from a record array X [N, ncols]."""
    idx = {c: i for i, c in enumerate(cols)}
    g = lambda n: torch.as_tensor(X[:, idx[n]], dtype=torch.float64, device=device)
    return {
        "throttle_pos": g("fcs/throttle-pos-norm"), "mach": g("velocities/mach"),
        "density_alt": g("atmosphere/density-altitude"), "density_ratio": g("atmosphere/sigma"),
        "temperature": g("atmosphere/T-R"), "qbar": g("aero/qbar-psf"),
        "cg_x": g("inertia/cg-x-in"), "cg_y": g("inertia/cg-y-in"), "cg_z": g("inertia/cg-z-in"),
    }
