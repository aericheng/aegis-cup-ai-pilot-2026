"""HOST-exact plant builder: one JSBSim F-16 built and stepped exactly the
way the 10/08 official HOST builds and steps its aircraft.

This is THE plant for new measurements (Freeze Gate B/C, TASK-STATE.md):
every new measurement builds its aircraft with ``HostPlant`` and states the
plant, ``fuel_mode`` and ``gear_mode`` explicitly -- both are required
keyword arguments with no default. A measurement tool must also record
``jsbsim_version()`` and ``f16_xml_sha256()`` in its output (Freeze Gate
C): the plant is HOST-exact only under the pins ``JSBSIM_VERSION`` and
``F16_XML_SHA256``. The first ``HostPlant`` built in a process compares
the two with the pins and, on a mismatch, warns once (RuntimeWarning)
instead of raising; tests/test_host_physics_replay.py is the hard gate.

``arena.sim.DualSim`` is not HOST-exact at the opening
(docs/host-parity-runtime-2026-10-08.md §5.6): it builds each aircraft with
the official ``jsbsimFdm.py``, which writes ``ic/vc-kts`` before the
position and altitude and runs the first ``run()`` before DualSim retracts
the gear or fills the tanks; DualSim also puts P2 on the right abeam (the
HOST: left) and places it with an equirectangular rather than an
ellipsoidal distance. DualSim and ArenaConfig are unchanged by this module;
whether to align them is decision (11).

Provenance: a clean extraction of ``_build_once()`` and ``step()`` in
``runs/host-parity-2026-10-08/replay_host.py`` (variant "new"), with one
change since 2026-10-09: the order of the ic writes (below). Fed the
HOST's applied P1 commands, that sequence reproduces the HOST Record CSV
bit for bit -- 13 state columns on every row, 2570/2570 (r01-gsign) and
1719/1719 (r10-overg try3) under JSBSim 1.3.1 (the two ``replay_out.txt``;
report §2 C, §5.1). The script stays unchanged because its committed
outputs came from it, and they are for two openings on which either order
reproduces the HOST bit for bit.

The ic write order (2026-10-09): the HOST writes ``ic/vc-kts`` LAST, and
``ic/psi-true-deg`` before ``ic/theta-deg`` and ``ic/phi-deg``. Of all 120
orders of the five ic items (lat/lon/h as one block, vc, psi, theta, phi),
exactly 8 reproduce the 20 own-aircraft fields of all 27 committed HOST
INIT packets bit for bit, and every one of them has that shape; the data
cannot tell those 8 apart
(runs/opening-parity-2026-10-09/step0/p2_placement_table.txt:94-106;
docs/opening-parity-2026-10-09.md §3). This module writes lat, lon, h,
psi, theta, phi, vc: the official jsbsimFdm.py order with vc moved to the
end, one of the 8 and the only one also checked against the 25 first
steps below. replay_host.py's order -- this module's until 2026-10-09:
lat, lon, h, vc, psi, theta, phi -- was only partially exact: 7/27 INIT
packets (step0:104) and 7/25 one-step replays of a Record CSV's first row
(step0:280), the same 7 openings, r01-gsign and r10 try3 among them. At
the opening the misses are in the last bits of the velocities, body
rates, g, alpha and beta (velocities at most 5.7e-13 ft/s apart,
step0:46-72); one step later the attitudes miss too (step0:280). Enough
to break a bit-for-bit replay.
``tests/test_host_physics_replay.py`` proves this module bit-exact on the
20 own-aircraft fields of all 27 INIT packets, on the first row of all 25
committed Record CSVs and on the two full replays above.

Build order (the order of the writes matters)::

    FGFDMExec(None), set_debug_level(0), load_model("f16"), set_dt(1/60)
    ic/lat-gc-deg, ic/long-gc-deg, ic/h-sl-ft    position/altitude FIRST
    ic/psi-true-deg, ic/theta-deg = 0, ic/phi-deg = 0
    ic/vc-kts                                     LAST: the calibrated speed
    run_ic()
    propulsion/starter_cmd = 1
    gear_mode "host_up":   the five gear properties = 0
    propulsion/refuel = 1
    fuel_mode "host_full": the four tanks full
    run()                                         the first run()
    propulsion/active_engine = True, propulsion/set-running = -1

Every ``HostPlant.step()``: the four commands, then (fuel_mode "host_full")
the four tanks full again, then ``run()``.

Scope: only Player1 has been replayed bit for bit. The HOST starts P1 at a
fixed ic lat/lon (``HOST_P1_IC_LAT_DEG``/``HOST_P1_IC_LON_DEG``) with an
integer altitude (ft) and heading (deg); where P2 starts (left abeam,
3000/6000/9000 ft) is for the caller to compute. This module never imports
the official ``AirCombat_Train_Test`` code (``arena.sim`` does, so it is
not imported here either).
"""
from __future__ import annotations

import hashlib
import math
import numbers
import warnings
from pathlib import Path
from typing import NamedTuple, Tuple, get_args

import jsbsim

from arena.config import FuelMode, GearMode

# The modes are arena/config.py's FuelMode / GearMode (Q21 / Q22), defined
# there only, so a tool can pass ArenaConfig.fuel_mode / .gear_mode straight
# through and the allowed values cannot drift apart.
FUEL_MODES: Tuple[str, ...] = get_args(FuelMode)
GEAR_MODES: Tuple[str, ...] = get_args(GearMode)

# The JSBSim the HOST runs. The 10/08 HOST exe is a Nuitka onefile bundling
# JSBSim 1.3.1, and its payload's f16.xml has this sha256: the same file the
# pip jsbsim 1.3.1 package ships, not AirCombat_Train_Test/aircraft/f16/
# f16.xml (b620d39e...) (docs/package-diff-2026-10-08.md:144-147).
# FGFDMExec(None) loads the package's copy, and with it the replay of the
# HOST Record CSVs is bit-exact.
JSBSIM_VERSION = "1.3.1"
F16_XML_SHA256 = "78edd90534338204913c35ed50d7c222eecac1b83c454c73ad70bf6d4907ea2f"
AIRCRAFT = "f16"

# 60 Hz: the HOST's Setting.txt RUN_FPS: 60 (report §1); replay_host.py
# set_dt(1 / 60).
DT_S = 1.0 / 60.0

# Player1's ic lat/lon on the 10/08 HOST: the same value in every INIT,
# solved bit-exactly from the INIT packets of r01 and r03 (replay_host.py
# P1_ORIGIN; report §5.1). These are the ic/* inputs, not the INIT packet's
# lat/lon: the packet is the state after the first run().
HOST_P1_IC_LAT_DEG = 25.32828342360086
HOST_P1_IC_LON_DEG = 121.21690255898146

# R4: 340 kt calibrated, written last: after the altitude (measured CAS
# 339.91-339.93 kt; written before it, as the official jsbsimFdm.py does,
# the same 340 gives about 230 kt CAS at 14,146 ft -- report §2 C, §5.1),
# and after the attitude (the HOST's order; module docstring).
HOST_IC_VC_KTS = 340.0

# Q21: the f16 model's four tank capacities, written before the first run()
# and again before every run() under fuel_mode "host_full" (replay_host.py
# TANKS; report §5.1, fuel row).
FULL_TANK_WRITES: Tuple[Tuple[str, float], ...] = (
    ("propulsion/tank[0]/contents-lbs", 3486.0),
    ("propulsion/tank[1]/contents-lbs", 3486.0),
    ("propulsion/tank[2]/contents-lbs", 2991.0),
    ("propulsion/tank[3]/contents-lbs", 2991.0),
)

# Q22: the organiser's five gear writes, in their order, before the first
# run() under gear_mode "host_up" (replay_host.py GEAR; report §5.1).
GEAR_UP_WRITES: Tuple[Tuple[str, float], ...] = (
    ("gear/gear-cmd-norm", 0.0),
    ("gear/gear-pos-norm", 0.0),
    ("gear/unit[0]/pos-norm", 0.0),
    ("gear/unit[1]/pos-norm", 0.0),
    ("gear/unit[2]/pos-norm", 0.0),
)

# The four player commands, in CMD-packet order (replay_host.py CMD_PROPS).
COMMAND_PROPS: Tuple[str, ...] = (
    "fcs/aileron-cmd-norm",
    "fcs/elevator-cmd-norm",
    "fcs/rudder-cmd-norm",
    "fcs/throttle-cmd-norm",
)


def jsbsim_version() -> str:
    """Version of the jsbsim package this process runs (pin: JSBSIM_VERSION)."""
    return jsbsim.__version__


def f16_xml_path() -> Path:
    """The f16.xml a HostPlant loads. FGFDMExec(None) roots JSBSim at the
    package's own data directory, so load_model("f16") reads
    <jsbsim.get_default_root_dir()>/aircraft/f16/f16.xml."""
    return Path(jsbsim.get_default_root_dir()) / "aircraft" / AIRCRAFT / f"{AIRCRAFT}.xml"


def f16_xml_sha256() -> str:
    """sha256 of ``f16_xml_path()`` (pin: F16_XML_SHA256)."""
    return hashlib.sha256(f16_xml_path().read_bytes()).hexdigest()


# Set by the first HostPlant construction in this process, so every later
# construction skips the pin check (_warn_once_if_unpinned).
_pins_checked = False


def _pin_mismatches() -> Tuple[str, ...]:
    """Why this process's JSBSim is not the HOST's: ``jsbsim_version()``
    against JSBSIM_VERSION, ``f16_xml_sha256()`` against F16_XML_SHA256.
    Empty when both pins hold."""
    problems = []
    version = jsbsim_version()
    if version != JSBSIM_VERSION:
        problems.append(f"jsbsim {version} is not the HOST's {JSBSIM_VERSION}")
    path = f16_xml_path()
    try:
        sha = f16_xml_sha256()
    except OSError as exc:
        problems.append(f"cannot hash {path}: {exc}")
    else:
        if sha != F16_XML_SHA256:
            problems.append(f"{path} has sha256 {sha}, not the HOST payload's {F16_XML_SHA256}")
    return tuple(problems)


def _warn_once_if_unpinned() -> None:
    """The first call in this process (the first HostPlant construction)
    compares the two pins and, on a mismatch, emits one RuntimeWarning;
    every later call returns at once. It never raises: the tests are the
    hard gate."""
    global _pins_checked
    if _pins_checked:
        return
    _pins_checked = True
    problems = _pin_mismatches()
    if problems:
        warnings.warn(
            "HostPlant is proven HOST-exact only under the pinned JSBSim and f16.xml "
            "(tests/test_host_physics_replay.py): " + "; ".join(problems),
            RuntimeWarning,
            stacklevel=3,  # the line that constructs the HostPlant
        )


def _is_real(value: object) -> bool:
    """An int, float or numpy real scalar (numbers.Real), but not a bool:
    float(True) would silently be 1.0."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class HostIC(NamedTuple):
    """The initial-condition inputs as written to ic/* (deg, ft, kt CAS)."""

    lat_deg: float
    lon_deg: float
    alt_ft: float
    psi_deg: float
    vc_kts: float


class HostPlant:
    """One HOST-exact F-16 (a JSBSim ``FGFDMExec``), built on construction.

    Every argument is keyword-only. The five initial conditions must be real
    numbers (int, float or a numpy real scalar): a bool or a non-number
    raises TypeError, a non-finite value ValueError. ``fuel_mode`` and
    ``gear_mode`` have no default (Freeze Gate C), and an unknown value
    raises ValueError:

    - ``fuel_mode="host_full"``: the four tanks full before the first run()
      and again before every run() -- the 10/08 HOST. ``"legacy_fdm"``: the
      refuel flag only, the model's default fuel (the pre-10/08 HOST and
      the official jsbsimFdm.py).
    - ``gear_mode="host_up"``: the five gear properties = 0 before the first
      run() -- the 10/08 HOST. ``"legacy_fdm"``: the model default, gear down.

    Advance the aircraft with ``step()`` only: it is the one place that
    writes the commands and, under "host_full", locks the tanks before
    ``run()``. Read state from ``plant.fdm[...]``; calling
    ``plant.fdm.run()`` directly skips the tank lock and the plant is no
    longer the HOST's (tests/test_host_physics_replay.py measures by how
    much).

    Example (the HOST's P1 in r01-gsign)::

        plant = HostPlant(lat_deg=HOST_P1_IC_LAT_DEG, lon_deg=HOST_P1_IC_LON_DEG,
                          alt_ft=14146.0, psi_deg=232.0,
                          fuel_mode="host_full", gear_mode="host_up")
        plant.step(aileron, elevator, rudder, throttle)
        g_raw = plant.fdm["accelerations/n-pilot-z-norm"]  # HOST sign: level about -1
    """

    def __init__(
        self,
        *,
        lat_deg: float,
        lon_deg: float,
        alt_ft: float,
        psi_deg: float,
        fuel_mode: FuelMode,
        gear_mode: GearMode,
        vc_kts: float = HOST_IC_VC_KTS,
    ) -> None:
        if fuel_mode not in FUEL_MODES:
            raise ValueError(f"unknown fuel_mode: {fuel_mode!r} (expected one of {FUEL_MODES})")
        if gear_mode not in GEAR_MODES:
            raise ValueError(f"unknown gear_mode: {gear_mode!r} (expected one of {GEAR_MODES})")
        given = {"lat_deg": lat_deg, "lon_deg": lon_deg, "alt_ft": alt_ft, "psi_deg": psi_deg, "vc_kts": vc_kts}
        not_real = {name: value for name, value in given.items() if not _is_real(value)}
        if not_real:
            raise TypeError(
                "initial condition(s) must be real numbers (int, float or a numpy real scalar; not bool): "
                + ", ".join(f"{name}={value!r} ({type(value).__name__})" for name, value in not_real.items())
            )
        ic = HostIC(**{name: float(value) for name, value in given.items()})
        bad = [name for name, value in ic._asdict().items() if not math.isfinite(value)]
        if bad:
            raise ValueError(f"non-finite initial condition(s): {bad} in {ic}")
        self._fuel_mode = fuel_mode
        self._gear_mode = gear_mode
        self._ic = ic
        # Fixed for the life of the plant: step() never re-reads a mode.
        self._lock_tanks = fuel_mode == "host_full"
        _warn_once_if_unpinned()  # the first plant built in this process only
        self._fdm = _build(ic, gear_up=gear_mode == "host_up", tanks_full=self._lock_tanks)

    @property
    def fdm(self) -> jsbsim.FGFDMExec:
        return self._fdm

    @property
    def fuel_mode(self) -> str:
        return self._fuel_mode

    @property
    def gear_mode(self) -> str:
        return self._gear_mode

    @property
    def ic(self) -> HostIC:
        return self._ic

    def step(self, aileron: float, elevator: float, rudder: float, throttle: float) -> bool:
        """One 60 Hz HOST step: write the four commands as given (this plant
        does not clip or rate-limit them -- pass what the HOST applies, e.g.
        a Record CSV's player1_*_cmd), lock the tanks full under
        "host_full", then run() once. Returns run()'s result."""
        fdm = self._fdm
        for prop, value in zip(COMMAND_PROPS, (aileron, elevator, rudder, throttle)):
            fdm[prop] = value
        if self._lock_tanks:
            for prop, lbs in FULL_TANK_WRITES:
                fdm[prop] = lbs
        return fdm.run()

    def __repr__(self) -> str:
        return f"HostPlant(fuel_mode={self._fuel_mode!r}, gear_mode={self._gear_mode!r}, ic={self._ic})"


def _build(ic: HostIC, *, gear_up: bool, tanks_full: bool) -> jsbsim.FGFDMExec:
    """replay_host.py ``_build_once()``, write for write, except that
    ic/vc-kts is written last, the HOST's order (see the module docstring
    for the order)."""
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    if not fdm.load_model(AIRCRAFT):
        raise RuntimeError(f"JSBSim could not load {AIRCRAFT!r} under {fdm.get_root_dir()}")
    fdm.set_dt(DT_S)
    fdm["ic/lat-gc-deg"] = ic.lat_deg
    fdm["ic/long-gc-deg"] = ic.lon_deg
    fdm["ic/h-sl-ft"] = ic.alt_ft
    fdm["ic/psi-true-deg"] = ic.psi_deg
    fdm["ic/theta-deg"] = 0.0
    fdm["ic/phi-deg"] = 0.0
    fdm["ic/vc-kts"] = ic.vc_kts  # LAST (the HOST's order): the CAS at the altitude above
    if not fdm.run_ic():
        raise RuntimeError(f"JSBSim run_ic() failed for {ic}")
    fdm["propulsion/starter_cmd"] = 1
    if gear_up:
        for prop, value in GEAR_UP_WRITES:
            fdm[prop] = value
    fdm["propulsion/refuel"] = 1
    if tanks_full:
        for prop, lbs in FULL_TANK_WRITES:
            fdm[prop] = lbs
    fdm.run()  # the first run(): gear and fuel are already set as the HOST sets them
    fdm["propulsion/active_engine"] = True
    fdm["propulsion/set-running"] = -1
    return fdm
