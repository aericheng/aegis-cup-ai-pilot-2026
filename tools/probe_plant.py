"""Shared plumbing of the single-aircraft plant-measurement tools
``tools/energy_probe.py`` and ``tools/diagnose_speed_ceiling.py`` (Freeze
Gate C, TASK-STATE.md): every measurement names its plant, fuel mode, gear
mode and output directory, never writes into an existing result, and
records how it was made.

- ``add_plant_arguments()``: four required flags, no defaults --
  ``--plant {host_exact,official_fdm}``, ``--fuel-mode`` / ``--gear-mode``
  (choices: ``arena.config.FuelMode`` / ``GearMode``) and ``--out``.
- ``prepare_out_dir()``: the first thing a tool does after parsing. It
  refuses (exit 2, nothing written) an ``--out`` that is or lies inside a
  protected historical results folder (``PROTECTED_RESULT_DIRS``; a new
  sub-folder that does not exist yet included), a path that is not a
  directory, and a non-empty directory. Otherwise it creates a missing
  directory with ``mkdir(exist_ok=False)`` and claims the directory by
  creating ``run_manifest.json`` (status "running") in exclusive mode
  ("x"); losing either creation to a concurrent run is refused the same
  way. So the same ``--out`` cannot be used twice: a later run finds it
  non-empty, a concurrent one loses an exclusive creation (only emptying
  the directory by hand makes it usable again).
- ``require_claimed_out_dir()``: every function that writes into an output
  directory calls it first. It raises ``OutDirNotClaimedError`` unless the
  directory was claimed by ``prepare_out_dir()`` in this process and its
  ``run_manifest.json`` still says status "running".
- ``build_probe_plant()``: one aircraft from the named plant, with
  ``.fdm`` (the ``jsbsim.FGFDMExec``) and ``.step(aileron, elevator,
  rudder, throttle)``.
- ``RunManifest``: ``<out>/run_manifest.json``; the tool closes it with
  ``finish()`` (status "complete", wall clock, every output file and its
  sha256) or ``fail()``. A closed manifest is the run's final record:
  ``update()``, ``finish()`` and ``fail()`` on it raise
  ``ManifestClosedError`` and leave run_manifest.json as it is. Its git
  block has two dirty flags: tools/ and arena/ (``dirty_tools_arena``),
  and the whole repository except the untracked entries under runs/
  (``dirty_repo``; the rule: ``GIT_DIRTY_REPO_RULE``).

The two plants:

``host_exact``: ``arena.host_plant.HostPlant``, the 10/08 HOST's build and
step order (the ic writes: position and altitude, heading and attitude,
then ic/vc-kts LAST -- ``HOST_EXACT_IC_WRITE_ORDER``; gear and tanks
written before the first run(); every step writes the commands, locks the
tanks under "host_full", runs). THE plant for new measurements.

``official_fdm``: ``arena.sim.Fdm`` (the official jsbsimFdm.py
``JsbsimFdm``) built exactly as the two tools built it before 2026-10-09:
ic/vc-kts before the position and altitude, and the constructor's first
run() with the model's default fuel and the gear down. gear_mode "host_up"
retracts the gear right after the constructor, fuel_mode "host_full" fills
the tanks before every step's run() -- what ``DualSim`` and
runs/physics-fuel-gear-2026-10-05/remeasure.py's ``MatchFdm`` do. It
exists to reproduce old results (purpose "reproduce-legacy"):

  10-01 energy, 10-04 ceiling, 10-05 energy_legacy / ceiling_legacy:
      --plant official_fdm --fuel-mode legacy_fdm --gear-mode legacy_fdm
  10-05 energy_host / ceiling_host (remeasure.py MatchFdm):
      --plant official_fdm --fuel-mode host_full --gear-mode host_up
  new measurements:
      --plant host_exact --fuel-mode host_full --gear-mode host_up

tests/test_measurement_tools.py checks the two reproductions against the
tracked 10-05 results: the energy summary.txt text at its printed
precision and one ceiling cell, not the per-tick CSVs (``OfficialFdmPlant``
says exactly what is compared).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, NoReturn, Optional, Sequence, Set, Tuple, Union, get_args

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jsbsim  # noqa: E402
import numpy  # noqa: E402
import pandas  # noqa: E402

from arena import host_plant  # noqa: E402
from arena.config import FuelMode, GearMode  # noqa: E402
from arena.host_plant import HostPlant  # noqa: E402
from arena.paths import AIRCOMBAT_DIR  # noqa: E402

PLANTS: Tuple[str, ...] = ("host_exact", "official_fdm")
# The mode names are arena/config.py's, defined there only (Q21 / Q22).
FUEL_MODES: Tuple[str, ...] = get_args(FuelMode)
GEAR_MODES: Tuple[str, ...] = get_args(GearMode)

PURPOSE_BY_PLANT: Dict[str, str] = {
    "host_exact": "new measurement",
    "official_fdm": "reproduce-legacy (not a new measurement)",
}

MANIFEST_NAME = "run_manifest.json"

# Historical results no run may write into: --out may be neither one of these
# folders nor anything inside it, not even a new sub-folder that does not exist
# yet (prepare_out_dir()). Relative to PROJECT_ROOT, resolved when checked.
# runs/physics-fuel-gear-2026-10-05/remeasure.py refused its two stored folders
# (the first two here) the same way.
PROTECTED_RESULT_DIRS: Tuple[str, ...] = (
    "runs/energy-probe-2026-10-01",  # the 10-01 energy probe
    "runs/diagnosis-speed-ceiling-2026-10-04",  # the 10-04 ceiling table and far-range analysis
    "runs/physics-fuel-gear-2026-10-05",  # the 10-05 anchors tests/test_measurement_tools.py pins
    "runs/host-parity-2026-10-08",  # the 10/08 HOST runtime evidence
    "runs/host-kill-2026-10-09",  # the 10/09 HOST kill records
)

# HostPlant runs at the HOST's fixed rate (arena/host_plant.py DT_S: 60 Hz).
HOST_SIM_HZ = round(1.0 / host_plant.DT_S)

# The seven ic writes of a HostPlant build, in arena/host_plant.py's order:
# the position and altitude, the heading and the (level) attitude, then
# ic/vc-kts LAST. That is the HOST's shape, "vc last, psi before theta and
# phi": the 8 of the 120 orders of the five ic items (lat/lon/h as one
# block, vc, psi, theta, phi) that make P1 bit-exact on all 20 fields of
# all 27 committed HOST INIT packets all have it
# (runs/opening-parity-2026-10-09/step0/p2_placement_table.txt:94-106).
# arena/host_plant.py has no constant for this order (it is the sequence of
# writes in its _build()), so it is spelled out here, and
# tests/test_measurement_tools.py records the calls and writes a HostPlant
# build actually makes and checks this tuple and HOST_EXACT_BUILD_ORDER
# against them: the stated order cannot drift from the plant's again.
HOST_EXACT_IC_WRITE_ORDER: Tuple[str, ...] = (
    "ic/lat-gc-deg", "ic/long-gc-deg", "ic/h-sl-ft",
    "ic/psi-true-deg", "ic/theta-deg", "ic/phi-deg",
    "ic/vc-kts",
)
# The ic writes HostPlant always makes with a fixed value (the level attitude).
_HOST_EXACT_FIXED_IC = {"ic/theta-deg": "0", "ic/phi-deg": "0"}


def _host_exact_build_order() -> str:
    """Every call and write of a HostPlant build, in arena/host_plant.py's
    order (``PlantSpec.physics()["ic_order"]`` for host_exact); the ic
    writes come from HOST_EXACT_IC_WRITE_ORDER."""
    *first, last = HOST_EXACT_IC_WRITE_ORDER
    ic = ", ".join(f"{prop} = {_HOST_EXACT_FIXED_IC[prop]}" if prop in _HOST_EXACT_FIXED_IC else prop
                   for prop in first)
    return (
        "arena/host_plant.py, the 10/08 HOST's order: "
        f"FGFDMExec(None), set_debug_level(0), load_model({host_plant.AIRCRAFT!r}), set_dt(1/{HOST_SIM_HZ}); "
        f"{ic}, then {last} LAST; run_ic(); propulsion/starter_cmd = 1; the gear writes (gear_mode); "
        "propulsion/refuel = 1; the tank writes (fuel_mode); the first run(); "
        "propulsion/active_engine = True, propulsion/set-running = -1"
    )


HOST_EXACT_BUILD_ORDER = _host_exact_build_order()

_THIS_FILE = Path(__file__).resolve()
HOST_PLANT_FILE = Path(host_plant.__file__).resolve()
OFFICIAL_FDM_FILE = AIRCOMBAT_DIR / "envs" / "jsbsimEnv" / "jsbsimFdm.py"
ARENA_SIM_FILE = PROJECT_ROOT / "arena" / "sim.py"

G_CONVENTION = (
    "nz_g = -accelerations/n-pilot-z-norm: the arena's internal G convention, about +1 in level "
    "flight and more positive while pulling. The raw JSBSim property (what the 10/08 HOST sends) "
    "has the opposite sign."
)


# --------------------------------------------------------------------------
# Plant spec: plant + fuel mode + gear mode
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PlantSpec:
    """The plant, fuel mode and gear mode of one measurement run. No
    defaults; an unknown value raises ValueError."""

    plant: str
    fuel_mode: str
    gear_mode: str

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("plant", self.plant, PLANTS),
            ("fuel_mode", self.fuel_mode, FUEL_MODES),
            ("gear_mode", self.gear_mode, GEAR_MODES),
        ):
            if value not in allowed:
                raise ValueError(f"unknown {name}: {value!r} (expected one of {allowed})")

    @property
    def purpose(self) -> str:
        return PURPOSE_BY_PLANT[self.plant]

    def physics(self, sim_hz: int) -> Dict[str, Any]:
        """How this spec builds and steps the aircraft, in words (for
        run_manifest.json and the tools' summaries)."""
        tanks = "/".join(f"{lbs:g}" for _, lbs in host_plant.FULL_TANK_WRITES)
        legacy_fuel = ("legacy_fdm: never written -- propulsion/refuel = 1 only: the model's default "
                       "3,000 lb, topped up by JSBSim during the run (arena/config.py fuel_mode)")
        legacy_gear = "legacy_fdm: never written -- the model default, gear down for the whole run"
        if self.plant == "host_exact":
            physics = {
                "ic_order": HOST_EXACT_BUILD_ORDER,
                "ic_vc_kts": ("written LAST of the ic writes, after the altitude and the attitude (the 10/08 "
                              "HOST's order): the calibrated airspeed (CAS) at the start altitude"),
                "gear": ("host_up: the five gear properties written 0 BEFORE the first run() (in the build)"
                         if self.gear_mode == "host_up" else legacy_gear),
                "fuel": (f"host_full: the four tanks written full ({tanks} lb) BEFORE the first run() and "
                         "again before every step's run()" if self.fuel_mode == "host_full" else legacy_fuel),
                "step": ("HostPlant.step(): the four commands (aileron, elevator, rudder, throttle), then the "
                         "tanks full (host_full), then run()"),
                "implementation": _file_record(HOST_PLANT_FILE),
            }
        else:
            physics = {
                "ic_order": (
                    "official jsbsimFdm.py JsbsimFdm, built with the working directory AirCombat_Train_Test/: "
                    f"FGFDMExec(None), set_debug_level(0), load_model('f16'), set_dt(1/{sim_hz}); ic/vc-kts "
                    "FIRST, then ic/lat-gc-deg, ic/long-gc-deg, ic/h-sl-ft; ic/psi-true-deg, ic/theta-deg, "
                    "ic/phi-deg; run_ic(); propulsion/starter_cmd = 1; propulsion/refuel = 1; the first run(); "
                    "propulsion/active_engine = True, propulsion/set-running = -1; after the constructor, the "
                    "gear writes (gear_mode)"
                ),
                "ic_vc_kts": ("written before the altitude (jsbsimFdm.py:67): not the CAS at the start "
                              "altitude. The calibration note above arena/sim.py's "
                              "_CAS_KTS_FROM_TAS_MPS_QUAD_A measured the resulting TAS to depend on this "
                              "value alone, not on the altitude, for 440-660 kt at 8,000-22,000 ft only; "
                              "outside that range this is an assumption, not a measurement"),
                "gear": ("host_up: the five gear properties written 0 right AFTER the constructor, i.e. after "
                         "the first run() (arena.sim.retract_gear, as DualSim.reset and remeasure.py MatchFdm)"
                         if self.gear_mode == "host_up" else legacy_gear),
                "fuel": (f"host_full: the four tanks written full ({tanks} lb) before every step's run(), from "
                         "the first step() on; the constructor's first run() has the model's default 3,000 lb "
                         "and empty external tanks (arena.sim.fill_tanks, as DualSim.step and remeasure.py "
                         "MatchFdm)" if self.fuel_mode == "host_full" else legacy_fuel),
                "step": ("JsbsimFdm.sendAction([aileron, elevator, rudder, throttle]), then arena.sim.fill_tanks "
                         "(host_full), then JsbsimFdm.step() (one run())"),
                "implementation": _file_record(OFFICIAL_FDM_FILE),
                "mode_helpers": _file_record(ARENA_SIM_FILE),
            }
        return physics


def spec_from_args(args: argparse.Namespace) -> PlantSpec:
    return PlantSpec(plant=args.plant, fuel_mode=args.fuel_mode, gear_mode=args.gear_mode)


def add_plant_arguments(parser: argparse.ArgumentParser, *, out_aliases: Sequence[str] = ()) -> None:
    """The four flags every plant-measurement tool requires (no defaults:
    a missing or unknown value makes argparse exit 2)."""
    group = parser.add_argument_group("plant and output (required, no defaults; Freeze Gate C)")
    group.add_argument(
        "--plant", required=True, choices=PLANTS,
        help="host_exact: arena/host_plant.py HostPlant, the 10/08 HOST's build and step order -- every new "
             "measurement. official_fdm: the official jsbsimFdm.py as these tools built it before 2026-10-09 "
             "-- reproduces old results only",
    )
    group.add_argument(
        "--fuel-mode", required=True, choices=FUEL_MODES,
        help="arena.config.FuelMode. host_full: the four tanks kept full (10/08 HOST); legacy_fdm: the refuel "
             "flag only, the model's default fuel",
    )
    group.add_argument(
        "--gear-mode", required=True, choices=GEAR_MODES,
        help="arena.config.GearMode. host_up: gear retracted (10/08 HOST); legacy_fdm: the model default, "
             "gear down",
    )
    group.add_argument(
        "--out", *out_aliases, dest="out", required=True, metavar="DIR",
        help="output directory, relative to the current directory; it must not exist yet or be empty, and "
             "must not be or lie inside a protected historical results folder ("
             + ", ".join(PROTECTED_RESULT_DIRS) + "). The run claims it exclusively; nothing is ever "
             "overwritten",
    )


def announce(tool: str, spec: PlantSpec, out_dir: Path) -> None:
    """Print the plant, the modes, the purpose and the output directory."""
    print(f"[{tool}] plant={spec.plant} fuel_mode={spec.fuel_mode} gear_mode={spec.gear_mode}")
    print(f"[{tool}] purpose: {spec.purpose}")
    print(f"[{tool}] out: {out_dir}")


def physics_summary_lines(spec: PlantSpec, model: Dict[str, Any], sim_hz: int) -> List[str]:
    """The "--- physics ---" block a tool appends to its text summary
    (run_manifest.json has the same facts and more)."""
    physics = spec.physics(sim_hz)
    gate_a = "yes" if model["equals_freeze_gate_a"] else f"NO, the pin is {model['freeze_gate_a_sha256']}"
    lines = [
        "",
        "--- physics ---",
        f"  plant: {spec.plant}  (purpose: {spec.purpose})",
        f"  fuel_mode {physics['fuel']}",
        f"  gear_mode {physics['gear']}",
        f"  build order: {physics['ic_order']}",
        f"  ic/vc-kts: {physics['ic_vc_kts']}",
        f"  step: {physics['step']}",
        f"  plant implementation: {physics['implementation']['path']} "
        f"(sha256 {physics['implementation']['sha256']})",
    ]
    if "mode_helpers" in physics:
        lines.append(f"  gear/fuel helpers: {physics['mode_helpers']['path']} "
                     f"(sha256 {physics['mode_helpers']['sha256']})")
    lines += [
        f"  aircraft model: {model['path']} (sha256 {model['sha256']}; Freeze Gate A f16.xml: {gate_a})",
        f"  jsbsim {jsbsim.__version__}, sim_hz={sim_hz}, dt=1/{sim_hz} s",
        f"  G convention: {G_CONVENTION}",
        f"  full record: {MANIFEST_NAME}",
    ]
    return lines


# --------------------------------------------------------------------------
# Plants
# --------------------------------------------------------------------------
@contextlib.contextmanager
def _chdir(path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


class OfficialFdmPlant:
    """``arena.sim.Fdm`` (the official jsbsimFdm.py ``JsbsimFdm``), built
    with the working directory AirCombat_Train_Test/ exactly as the tools
    built it before 2026-10-09, and stepped like ``DualSim``: gear_mode
    "host_up" retracts the gear right after the constructor (after its
    first run()), fuel_mode "host_full" fills the tanks before every
    step's run(). With the host modes it is meant to do what remeasure.py's
    ``MatchFdm`` did, with the legacy modes what the plain ``Fdm`` did.

    What tests/test_measurement_tools.py compares with the tracked 10-05
    results (runs/physics-fuel-gear-2026-10-05), and nothing more:

    - energy_probe's summary.txt as text, line for line over the anchor's
      79 lines, i.e. every number at the precision the summary prints it,
      except the masked lines 1-3 and 74 (the title date, the project
      root, the aircraft line, the CSV directory) -- against
      energy_legacy / energy_host;
    - one ceiling cell, 3000 m with the "low" start (250 kt): its
      ceiling_raw_per_ic.csv values, every column but csv_path, equal to
      the anchor's as pandas reads them back with
      float_precision="round_trip", and again after one CSV write and
      read -- against ceiling_legacy / ceiling_host.

    The per-tick CSVs (energy_probe's group CSVs, ceiling_raw/*.csv) are
    not compared, so this is no bit-for-bit claim about the trajectories."""

    def __init__(self, *, lat_deg: float, lon_deg: float, alt_ft: float, psi_deg: float,
                 ic_v_kts: float, sim_hz: int, fuel_mode: str, gear_mode: str) -> None:
        # Imported here: the official code is loaded only when this plant is
        # asked for (arena.sim loads jsbsimFdm.py on import).
        from arena.sim import Fdm, fill_tanks, retract_gear

        with _chdir(AIRCOMBAT_DIR):
            official = Fdm(
                fdm_id=1, fdm_ic_v=ic_v_kts, fdm_ic_lat=lat_deg, fdm_ic_long=lon_deg,
                fdm_ic_h=alt_ft, fdm_ic_psi=psi_deg, fdm_freq=sim_hz,
            )
            if gear_mode == "host_up":
                retract_gear(official)
        self._official = official
        self._fill_tanks = fill_tanks
        self._fuel_mode = fuel_mode
        self._gear_mode = gear_mode
        # Fixed for the life of the plant, like DualSim's per-round lock.
        self._lock_tanks = fuel_mode == "host_full"

    @property
    def fdm(self) -> jsbsim.FGFDMExec:
        return self._official.fdm

    @property
    def fuel_mode(self) -> str:
        return self._fuel_mode

    @property
    def gear_mode(self) -> str:
        return self._gear_mode

    def step(self, aileron: float, elevator: float, rudder: float, throttle: float) -> None:
        self._official.sendAction([aileron, elevator, rudder, throttle])
        if self._lock_tanks:
            self._fill_tanks(self._official)
        self._official.step()

    def __repr__(self) -> str:
        return f"OfficialFdmPlant(fuel_mode={self._fuel_mode!r}, gear_mode={self._gear_mode!r})"


ProbePlant = Union[HostPlant, OfficialFdmPlant]


def build_probe_plant(spec: PlantSpec, *, lat_deg: float, lon_deg: float, alt_ft: float, psi_deg: float,
                      ic_v_kts: float, sim_hz: int = HOST_SIM_HZ) -> ProbePlant:
    """One aircraft from ``spec.plant`` with the spec's fuel and gear modes,
    built (one run() done) and ready for ``step()``. ``ic_v_kts`` is written
    to ic/vc-kts; what it means depends on the plant (``PlantSpec.physics``:
    the CAS at ``alt_ft`` for host_exact, the official vc-first value for
    official_fdm)."""
    if spec.plant == "host_exact":
        if sim_hz != HOST_SIM_HZ:
            raise ValueError(f"host_exact runs at the HOST's {HOST_SIM_HZ} Hz only, not {sim_hz} Hz")
        return HostPlant(
            lat_deg=lat_deg, lon_deg=lon_deg, alt_ft=alt_ft, psi_deg=psi_deg,
            fuel_mode=spec.fuel_mode, gear_mode=spec.gear_mode, vc_kts=ic_v_kts,
        )
    return OfficialFdmPlant(
        lat_deg=lat_deg, lon_deg=lon_deg, alt_ft=alt_ft, psi_deg=psi_deg, ic_v_kts=ic_v_kts,
        sim_hz=sim_hz, fuel_mode=spec.fuel_mode, gear_mode=spec.gear_mode,
    )


def aircraft_model(fdm: jsbsim.FGFDMExec) -> Dict[str, Any]:
    """The model file this FGFDMExec actually loaded (the lookup of
    runs/physics-fuel-gear-2026-10-05/probe_model_path.py) and its sha256,
    against the Freeze Gate A pin ``arena.host_plant.F16_XML_SHA256``."""
    name = fdm.get_model_name()
    path = (Path(str(fdm.get_full_aircraft_path())) / f"{name}.xml").resolve()
    sha = file_sha256(path)
    return {
        "name": name,
        "path": str(path),
        "sha256": sha,
        "freeze_gate_a_sha256": host_plant.F16_XML_SHA256,
        "equals_freeze_gate_a": sha == host_plant.F16_XML_SHA256,
        "jsbsim_root_dir": str(Path(str(fdm.get_root_dir())).resolve()),
    }


def same_aircraft_model(models: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """The one aircraft model every plant of a run loaded; RuntimeError if
    they differ (or if there are none)."""
    distinct = {json.dumps(model, sort_keys=True): model for model in models}
    if len(distinct) != 1:
        raise RuntimeError(f"expected every plant to load one aircraft model, got {list(distinct.values())}")
    return next(iter(distinct.values()))


# --------------------------------------------------------------------------
# Output directory + run_manifest.json
# --------------------------------------------------------------------------
def file_sha256(path: Union[str, Path]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _project_path(path: Path) -> str:
    """``path`` relative to the project root (posix), or absolute outside it."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _file_record(path: Path) -> Dict[str, Optional[str]]:
    try:
        sha: Optional[str] = file_sha256(path)
    except OSError:
        sha = None  # e.g. AirCombat_Train_Test/ not unpacked; the plant cannot be built then either
    return {"path": _project_path(path), "sha256": sha}


# The untracked entries git_state() does not count towards dirty_repo: run
# outputs live under runs/ untracked, so some are always present.
UNTRACKED_NOT_COUNTED_UNDER = "runs/"

GIT_DIRTY_REPO_RULE = (
    "dirty_repo: true when `git status --porcelain -z --untracked-files=normal` over the whole repository "
    f"lists any entry other than an untracked entry ('??') whose path starts with "
    f"{UNTRACKED_NOT_COUNTED_UNDER!r}. Untracked run outputs under {UNTRACKED_NOT_COUNTED_UNDER} are always "
    "present, so they are not counted (untracked_runs_entries_not_counted says how many there were); a "
    f"change to a tracked file under {UNTRACKED_NOT_COUNTED_UNDER} and an untracked file anywhere else are "
    "counted. Files git ignores (.gitignore) are never listed. status_repo: the counted entries."
)


def _porcelain_z_entries(output: str) -> List[Tuple[str, str, Optional[str]]]:
    """``git status --porcelain -z`` (format v1) output as (XY, path,
    original path or None) entries. -z quotes no path and separates fields
    with NUL; a rename or copy (R or C in XY) is followed by one more field,
    its original path."""
    fields = output.split("\0")
    entries: List[Tuple[str, str, Optional[str]]] = []
    i = 0
    while i < len(fields):
        field = fields[i]
        i += 1
        if not field:
            continue  # the empty string after the last NUL
        xy, path = field[:2], field[3:]
        original = None
        if "R" in xy or "C" in xy:
            original = fields[i] if i < len(fields) else ""
            i += 1
        entries.append((xy, path, original))
    return entries


def git_state() -> Dict[str, Any]:
    """git HEAD and two dirty flags.

    - ``dirty_tools_arena``: whether tools/ or arena/ differ from HEAD
      (untracked files included), as ``git status --porcelain -- tools
      arena`` reports; ``status_tools_arena`` holds its lines.
    - ``dirty_repo``: whether the whole repository differs from HEAD, by
      GIT_DIRTY_REPO_RULE (recorded with it as ``dirty_repo_rule``): every
      ``git status`` entry counts except an untracked one under runs/,
      where run outputs always lie untracked. ``status_repo`` holds the
      counted entries ("XY path", "XY original -> path" for a rename or a
      copy), ``untracked_runs_entries_not_counted`` how many untracked
      runs/ entries were left out.

    A tools/ or arena/ change is always a repository change too. If git
    cannot be run, ``head`` is None and ``error`` says why."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=60)

    try:
        head = git("rev-parse", "HEAD")
        status = git("status", "--porcelain", "--", "tools", "arena")
        repo_status = git("status", "--porcelain", "-z", "--untracked-files=normal")
    except (OSError, subprocess.SubprocessError) as exc:
        return {"head": None, "error": f"{type(exc).__name__}: {exc}"}
    if head.returncode != 0 or status.returncode != 0 or repo_status.returncode != 0:
        return {"head": None, "error": (head.stderr + status.stderr + repo_status.stderr).strip()}
    lines = [line for line in status.stdout.splitlines() if line.strip()]
    entries = _porcelain_z_entries(repo_status.stdout)
    counted = [(xy, path, original) for xy, path, original in entries
               if not (xy == "??" and path.startswith(UNTRACKED_NOT_COUNTED_UNDER))]
    return {
        "head": head.stdout.strip(),
        "dirty_tools_arena": bool(lines),
        "status_tools_arena": lines,
        "dirty_repo": bool(counted),
        "status_repo": [f"{xy} {original} -> {path}" if original is not None else f"{xy} {path}"
                        for xy, path, original in counted],
        "untracked_runs_entries_not_counted": len(entries) - len(counted),
        "dirty_repo_rule": GIT_DIRTY_REPO_RULE,
    }


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(value: Any) -> Any:
    if isinstance(value, numpy.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {value!r} ({type(value).__name__})")


class ManifestClosedError(RuntimeError):
    """``update()``, ``finish()`` or ``fail()`` on a ``RunManifest`` that
    ``finish()`` or ``fail()`` has already closed: a closed
    run_manifest.json is the run's final record and is never rewritten."""


class RunManifest:
    """``<out>/run_manifest.json``: what ran (tool and its sha256, argv,
    versions, git state), on which plant (plant, modes, build order, the
    implementation file and the f16.xml actually loaded, both with sha256),
    how (the tool's IC, settings, calibration, controller gains), when, and
    what it wrote.

    ``prepare_out_dir()`` creates it first, in exclusive mode, through
    ``start()`` (status "running"): that creation is the run's claim on the
    directory. The tool adds its fields with ``update()`` and closes it with
    ``finish()`` (status "complete", wall clock, every output file with its
    sha256) or ``fail()`` (status "failed" and the error). A run that died
    without either still says "running".

    Closing is final: once ``finish()`` or ``fail()`` has written the
    record, ``update()``, ``finish()`` and ``fail()`` raise
    ``ManifestClosedError`` and change nothing, neither run_manifest.json
    nor ``data``. ``data`` takes new fields only after run_manifest.json
    was written with them, and the manifest counts as closed only then: a
    close that raised (e.g. while listing the outputs, before anything was
    written) leaves it open and unchanged, so ``fail()`` can still close
    it."""

    def __init__(self, *, tool_file: Union[str, Path], argv: Sequence[str], spec: PlantSpec,
                 sim_hz: int) -> None:
        tool_file = Path(tool_file).resolve()
        self.path: Optional[Path] = None
        self._t0: Optional[float] = None
        self._closed = False
        self.data: Dict[str, Any] = {
            "status": "not started",
            "tool": _project_path(tool_file),
            "tool_sha256": file_sha256(tool_file),
            "shared_module": _project_path(_THIS_FILE),
            "shared_module_sha256": file_sha256(_THIS_FILE),
            "argv": [str(arg) for arg in argv],
            "python_executable": sys.executable,
            "cwd": os.getcwd(),
            "out": None,
            "versions": {
                "python": sys.version,
                "jsbsim": jsbsim.__version__,
                "numpy": numpy.__version__,
                "pandas": pandas.__version__,
            },
            "plant": spec.plant,
            "fuel_mode": spec.fuel_mode,
            "gear_mode": spec.gear_mode,
            "purpose": spec.purpose,
            "physics": spec.physics(sim_hz),
            "aircraft_model": None,  # set by the tool from the plants it built
            "git": git_state(),
            "sim_hz": sim_hz,
            "dt_s": 1.0 / sim_hz,
            "g_convention": G_CONVENTION,
            "started_at": None,
            "finished_at": None,
            "wall_clock_s": None,
            "outputs": None,
        }

    @property
    def tool_name(self) -> str:
        return Path(self.data["tool"]).name

    @property
    def closed(self) -> bool:
        """True once ``finish()`` or ``fail()`` has written the final record."""
        return self._closed

    def start(self, out_dir: Path) -> None:
        """Claim ``out_dir``: create ``run_manifest.json`` in it in exclusive
        mode ("x") with status "running". If the file exists already
        (another run claimed the directory first) this raises
        FileExistsError and changes nothing, on disk or in this object.
        Called by ``prepare_out_dir()``."""
        if self.path is not None:
            raise RuntimeError(f"RunManifest.start() was already called ({self.path})")
        path = out_dir / MANIFEST_NAME
        t0 = time.perf_counter()
        fields = {"status": "running", "out": str(out_dir), "started_at": _now()}
        text = _manifest_text({**self.data, **fields})
        with open(path, "x", encoding="utf-8") as f:
            f.write(text)
        self.data.update(fields)
        self.path, self._t0 = path, t0

    def update(self, **fields: Any) -> None:
        """Add or replace top-level fields and, once started, rewrite
        run_manifest.json with them. ManifestClosedError once closed."""
        self._refuse_if_closed("update")
        if self.path is not None:
            self._write({**self.data, **fields})
        self.data.update(fields)

    def finish(self) -> None:
        """Close the record: status "complete", the wall clock and every
        output file with its sha256. ManifestClosedError once closed."""
        self._close("finish", "complete")

    def fail(self, exc: BaseException) -> None:
        """Close the record: status "failed" and ``exc``; nothing to close
        if the run never started. ManifestClosedError once closed."""
        self._refuse_if_closed("fail")
        if self.path is not None:
            self._close("fail", "failed", error=f"{type(exc).__name__}: {exc}")

    def _refuse_if_closed(self, method: str) -> None:
        if self._closed:
            raise ManifestClosedError(
                f"RunManifest.{method}() on a closed manifest: {self.path} was closed with status "
                f"{self.data['status']!r} at {self.data['finished_at']} and is the run's final record, "
                "never rewritten")

    def _close(self, method: str, status: str, **fields: Any) -> None:
        self._refuse_if_closed(method)
        if self.path is None or self._t0 is None:
            raise RuntimeError("RunManifest.start() (prepare_out_dir) was never called")
        closing = dict(
            status=status, finished_at=_now(), wall_clock_s=round(time.perf_counter() - self._t0, 3),
            outputs=_list_outputs(self.path.parent), **fields,
        )
        self._write({**self.data, **closing})
        self.data.update(closing)
        self._closed = True

    def _write(self, data: Dict[str, Any]) -> None:
        """Rewrite the run_manifest.json ``start()`` created with ``data``;
        only an open manifest is ever written."""
        assert self.path is not None and not self._closed
        self.path.write_text(_manifest_text(data), encoding="utf-8")


def _manifest_text(data: Dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n"


def _list_outputs(out_dir: Path) -> List[Dict[str, Any]]:
    manifest = out_dir / MANIFEST_NAME
    files = sorted((p for p in out_dir.rglob("*") if p.is_file() and p != manifest),
                   key=lambda p: p.relative_to(out_dir).as_posix())
    return [
        {"path": p.relative_to(out_dir).as_posix(), "bytes": p.stat().st_size, "sha256": file_sha256(p)}
        for p in files
    ]


class OutDirNotClaimedError(RuntimeError):
    """A writer was given an output path that is not inside a directory
    claimed by ``prepare_out_dir()`` in this process, or whose
    run_manifest.json does not say status "running"."""


# Every output directory prepare_out_dir() claimed in this process (resolved).
_CLAIMED_OUT_DIRS: Set[Path] = set()


def protected_results_root(path: Union[str, Path]) -> Optional[Path]:
    """The protected historical results folder (``PROTECTED_RESULT_DIRS``,
    resolved against ``PROJECT_ROOT``) that ``path`` is or lies inside, or
    None. ``path`` need not exist; a relative one is relative to the current
    directory."""
    path = Path(path).resolve()
    for rel in PROTECTED_RESULT_DIRS:
        root = (PROJECT_ROOT / rel).resolve()
        if path == root or root in path.parents:
            return root
    return None


def require_claimed_out_dir(path: Union[str, Path]) -> Path:
    """Every function that writes into a run's output directory calls this
    first, with that directory or a path inside it, and gets the claimed
    directory back. It raises ``OutDirNotClaimedError`` -- before anything
    is written -- unless the directory was claimed by ``prepare_out_dir()``
    in this process and its run_manifest.json still says status "running":
    no writer can add files to an old result, to another process's run, or
    to a run already closed by ``finish()`` / ``fail()``."""
    target = Path(path).resolve()
    claimed = next((p for p in (target, *target.parents) if p in _CLAIMED_OUT_DIRS), None)
    if claimed is None:
        raise OutDirNotClaimedError(
            f"{target} is not inside an output directory claimed by tools.probe_plant.prepare_out_dir() in "
            "this process; a measurement writes only into a new or empty --out it claimed itself, so no "
            "result is ever overwritten")
    manifest_path = claimed / MANIFEST_NAME
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OutDirNotClaimedError(
            f"{manifest_path} cannot be read ({type(exc).__name__}: {exc}); a measurement writes only into "
            "an output directory whose run_manifest.json says status \"running\"") from exc
    status = data.get("status") if isinstance(data, dict) else None
    if status != "running":
        raise OutDirNotClaimedError(
            f"{manifest_path} has status {status!r}, not \"running\": that run was closed (finish() or "
            f"fail()) or its manifest replaced, so nothing more is written into {claimed}")
    return claimed


def _refuse(manifest: RunManifest, message: str) -> NoReturn:
    print(f"{manifest.tool_name}: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def prepare_out_dir(out: Union[str, Path], manifest: RunManifest) -> Path:
    """Claim the run's output directory and return it (resolved). A
    relative ``out`` is relative to the current directory.

    Refused -- message on stderr, exit 2, nothing written: an ``out`` that
    is or lies inside a protected historical results folder
    (``PROTECTED_RESULT_DIRS``; also a sub-folder that does not exist yet),
    an existing path that is not a directory, and an existing directory
    with any entry in it (hidden ones included).

    Otherwise a missing directory is created with ``mkdir(parents=True,
    exist_ok=False)`` and the directory is claimed by creating
    ``run_manifest.json`` (status "running") in exclusive mode ("x",
    ``RunManifest.start()``). A run that loses either creation to a
    concurrent one -- the directory, or its run_manifest.json, appeared
    after the checks above -- is refused the same way and leaves both
    alone. So two runs never share an ``--out``, one after the other or at
    the same time (unless the directory is emptied by hand in between).

    The claimed directory is registered for this process; the tools'
    writers accept no other (``require_claimed_out_dir()``)."""
    path = Path(out).resolve()
    protected = protected_results_root(path)
    if protected is not None:
        _refuse(manifest, f"--out {path} is inside the protected historical results folder {protected} "
                          "(PROTECTED_RESULT_DIRS in tools/probe_plant.py); nothing is ever written there, "
                          "not even a new sub-folder: choose an --out outside it")
    if path.is_dir():
        entries = sorted(entry.name for entry in path.iterdir())
        if entries:
            _refuse(manifest, f"--out {path} is not empty ({len(entries)} entries, e.g. {entries[0]!r}); "
                              "every run writes into a new or empty directory, so no result is overwritten")
    elif path.exists():
        _refuse(manifest, f"--out {path} exists and is not a directory")
    else:
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            _refuse(manifest, f"--out {path} appeared after the check (another run or process created it "
                              "first); it was left as it is and nothing was written")
        except OSError as exc:
            _refuse(manifest, f"cannot create --out {path}: {exc}")
    try:
        manifest.start(path)
    except FileExistsError:
        _refuse(manifest, f"--out {path} was claimed by another run first (its {MANIFEST_NAME} appeared after "
                          "the check); it was left as it is and no file was written")
    except OSError as exc:
        _refuse(manifest, f"cannot claim --out {path} by creating {MANIFEST_NAME}: {exc}")
    _CLAIMED_OUT_DIRS.add(path)
    return path
