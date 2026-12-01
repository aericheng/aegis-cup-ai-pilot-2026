"""Freeze Gate C (TASK-STATE.md): the plant-measurement tools name their
plant, fuel mode, gear mode and output directory, never overwrite an old
result, and still reproduce the tracked 10-05 results as far as these tests
compare them: energy_probe's summary.txt as text, i.e. every number at the
precision the summary prints it (all but the masked lines,
SUMMARY_MASKED_LINES), and one ceiling cell (3000 m, the "low" start) of
ceiling_raw_per_ic.csv, value for value as a round-trip CSV read gives
them. The per-tick CSVs (the energy group CSVs, ceiling_raw/) are not
compared.

Tools under test: tools/energy_probe.py, tools/diagnose_speed_ceiling.py and
their shared tools/probe_plant.py. Run from the repository root
(``python -m pytest tests/test_measurement_tools.py``): the tools are
imported as ``tools.<name>``, the name diagnose_speed_ceiling.py itself
imports energy_probe under, so a monkeypatch on one module object reaches
both.

T1 required flags; T2 prepare_out_dir (non-empty directories, the protected
historical results folders, the exclusive claim and the races it closes);
T3 removed names and the files a run writes; T4 the energy summary vs the
tracked energy_legacy / energy_host; T5 one ceiling cell vs the tracked
ceiling_legacy / ceiling_host; T6 when each plant applies gear and fuel,
and the host_exact build order the manifest states vs the writes a
HostPlant build makes; T7 run_manifest.json (complete, the git block's two
dirty flags, never rewritten once closed); T8 the CAS calibration; T9 the
writers write only into an output directory claimed in this process and
still running. The anchors are tracked files: a missing anchor FAILS, it
never skips.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import io
import json
import math
import os
import pathlib
import re
import subprocess
import threading
from dataclasses import asdict
from pathlib import Path
from typing import get_args

import jsbsim
import numpy
import pandas as pd
import pytest

from arena import host_plant
from arena.config import FuelMode, GearMode
from arena.host_plant import F16_XML_SHA256, FULL_TANK_WRITES, GEAR_UP_WRITES, HostPlant
from arena.sim import _cas_kts_to_tas_mps
from tools import diagnose_speed_ceiling, energy_probe, probe_plant

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANCHOR_DIR = PROJECT_ROOT / "runs" / "physics-fuel-gear-2026-10-05"

# 10-01 energy / 10-04 ceiling / 10-05 *_legacy
LEGACY = probe_plant.PlantSpec(plant="official_fdm", fuel_mode="legacy_fdm", gear_mode="legacy_fdm")
# 10-05 *_host (remeasure.py MatchFdm)
MATCH = probe_plant.PlantSpec(plant="official_fdm", fuel_mode="host_full", gear_mode="host_up")
# new measurements
HOST = probe_plant.PlantSpec(plant="host_exact", fuel_mode="host_full", gear_mode="host_up")
HOST_LEGACY_MODES = probe_plant.PlantSpec(plant="host_exact", fuel_mode="legacy_fdm", gear_mode="legacy_fdm")

PURPOSE_NEW = "purpose: new measurement"
PURPOSE_REPRODUCE = "purpose: reproduce-legacy (not a new measurement)"

TOOLS = {"energy_probe": energy_probe, "diagnose_speed_ceiling": diagnose_speed_ceiling}

ENERGY_FILES = sorted(
    [f"{label}.csv" for label, _ in energy_probe.GROUPS] + ["summary.txt", "run_manifest.json"]
)
ENERGY_CSV_HEADER = (
    "t_s,phase,gamma_target_deg,h_m,vt_mps,mach,gamma_deg,alpha_deg,nz_g,elevator_cmd,elevator_pos_deg,"
    "aileron_cmd,throttle_cmd,thrust_lbf,phi_deg,p_radps,q_radps"
)
CEILING_ONLY_FILES = sorted([
    "ceiling_raw/alt3000m_cashigh.csv", "ceiling_raw/alt3000m_caslow.csv", "ceiling_raw_per_ic.csv",
    "ceiling_table.csv", "run_manifest.json",
])
# 1-based summary.txt lines that legitimately differ from the anchors: the
# title date, the project root, the aircraft line, the CSV directory.
SUMMARY_MASKED_LINES = {1, 2, 3, 74}
ANCHOR_SUMMARY_LINES = 79

MANIFEST_KEYS = {
    "status", "tool", "tool_sha256", "shared_module", "shared_module_sha256", "argv", "python_executable",
    "cwd", "out", "versions", "plant", "fuel_mode", "gear_mode", "purpose", "physics", "aircraft_model", "git",
    "sim_hz", "dt_s", "ic", "settings", "calibration", "controller_gains", "g_convention", "started_at",
    "finished_at", "wall_clock_s", "outputs",
}
PHYSICS_KEYS = {"ic_order", "ic_vc_kts", "gear", "fuel", "step", "implementation"}

GEAR_PROPS = [prop for prop, _ in GEAR_UP_WRITES]
TANK_PROPS = [prop for prop, _ in FULL_TANK_WRITES]
FULL_TANKS = [lbs for _, lbs in FULL_TANK_WRITES]


def _flags(spec: probe_plant.PlantSpec) -> list:
    return ["--plant", spec.plant, "--fuel-mode", spec.fuel_mode, "--gear-mode", spec.gear_mode]


def _argv(tool_name: str, out: Path, *, drop: str = "", replace: tuple = ()) -> list:
    flags = {"--plant": "host_exact", "--fuel-mode": "host_full", "--gear-mode": "host_up", "--out": str(out)}
    if replace:
        flags[replace[0]] = replace[1]
    argv = [part for flag, value in flags.items() if flag != drop for part in (flag, value)]
    if tool_name == "diagnose_speed_ceiling":
        argv.append("--ceiling-only")  # keeps the Stage 2 checks out of the way
    return argv


def _exit_code(tool, argv: list) -> int:
    with pytest.raises(SystemExit) as exc:
        tool.main(argv)
    return exc.value.code


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (_sha256(p) if p.is_file() else "<dir>")
            for p in sorted(root.rglob("*"))}


def _files(root: Path) -> list:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _manifest(out: Path) -> dict:
    return json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def _manifest_template(spec: probe_plant.PlantSpec) -> probe_plant.RunManifest:
    return probe_plant.RunManifest(tool_file=energy_probe.__file__, argv=["--test"], spec=spec, sim_hz=60)


def _test_manifest(spec: probe_plant.PlantSpec = HOST) -> probe_plant.RunManifest:
    """A fresh, unstarted RunManifest (a copy: git runs once per spec, not per call)."""
    return copy.deepcopy(_manifest_template(spec))


def _claim(out: Path, spec: probe_plant.PlantSpec = HOST) -> Path:
    """``out`` claimed by prepare_out_dir in this process, its run still running."""
    return probe_plant.prepare_out_dir(out, _test_manifest(spec))


@pytest.fixture(scope="module")
def energy_runs(tmp_path_factory):
    """One full energy_probe run per plant spec: {spec: (out_dir, stdout)}."""
    runs = {}
    for spec in (LEGACY, MATCH, HOST):
        out = tmp_path_factory.mktemp("energy") / "run"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            energy_probe.main(_flags(spec) + ["--out", str(out)])
        runs[spec] = (out, stdout.getvalue())
    return runs


@pytest.fixture(scope="module")
def ceiling_run(tmp_path_factory):
    """diagnose_speed_ceiling --ceiling-only on host_exact, shrunk to one
    altitude (3000 m) and 30 s per run: (out_dir, stdout)."""
    patch = pytest.MonkeyPatch()
    patch.setattr(diagnose_speed_ceiling, "CEILING_ALTS_M", [3000])
    patch.setattr(diagnose_speed_ceiling, "CEILING_RUN_S", 30.0)
    out = tmp_path_factory.mktemp("ceiling") / "run"
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            diagnose_speed_ceiling.main(_flags(HOST) + ["--ceiling-only", "--out", str(out)])
    finally:
        patch.undo()
    return out, stdout.getvalue()


# --------------------------------------------------------------------------
# T1: required flags, no defaults, choices from arena.config
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tool_name", sorted(TOOLS))
@pytest.mark.parametrize("missing", ["--plant", "--fuel-mode", "--gear-mode", "--out"])
def test_t1_every_flag_is_required(tool_name, missing, tmp_path, capsys):
    out = tmp_path / "out"
    assert _exit_code(TOOLS[tool_name], _argv(tool_name, out, drop=missing)) == 2
    err = capsys.readouterr().err
    assert "the following arguments are required" in err and missing in err
    assert not out.exists()


@pytest.mark.parametrize("tool_name", sorted(TOOLS))
@pytest.mark.parametrize("flag, bad", [
    ("--plant", "dualsim"), ("--plant", "HOST_EXACT"), ("--plant", ""),
    ("--fuel-mode", "full"), ("--fuel-mode", "host_up"),
    ("--gear-mode", "down"), ("--gear-mode", "host_full"),
])
def test_t1_unknown_choice_is_refused(tool_name, flag, bad, tmp_path, capsys):
    out = tmp_path / "out"
    assert _exit_code(TOOLS[tool_name], _argv(tool_name, out, replace=(flag, bad))) == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("tool_name", sorted(TOOLS))
def test_t1_no_arguments_at_all_exits_2(tool_name, capsys):
    # P8: a bare ``python tools/energy_probe.py`` no longer overwrites runs/energy-probe-2026-10-01
    assert _exit_code(TOOLS[tool_name], []) == 2
    assert "the following arguments are required" in capsys.readouterr().err


@pytest.mark.parametrize("tool_name", sorted(TOOLS))
def test_t1_choices_come_from_arena_config_and_nothing_has_a_default(tool_name):
    actions = {action.dest: action for action in TOOLS[tool_name].build_arg_parser()._actions}
    assert tuple(actions["plant"].choices) == ("host_exact", "official_fdm")
    assert tuple(actions["fuel_mode"].choices) == get_args(FuelMode)
    assert tuple(actions["gear_mode"].choices) == get_args(GearMode)
    for dest in ("plant", "fuel_mode", "gear_mode", "out"):
        assert actions[dest].required and actions[dest].default is None, dest
    expected_out = ["--out", "--out-dir"] if tool_name == "diagnose_speed_ceiling" else ["--out"]
    assert actions["out"].option_strings == expected_out


def test_t1_plant_spec_refuses_unknown_values():
    for kwargs in ({"plant": "dualsim"}, {"fuel_mode": "full"}, {"gear_mode": "down"}):
        with pytest.raises(ValueError, match="unknown"):
            probe_plant.PlantSpec(**{"plant": "host_exact", "fuel_mode": "host_full", "gear_mode": "host_up",
                                     **kwargs})


# --------------------------------------------------------------------------
# T2: prepare_out_dir never writes into an existing result
# --------------------------------------------------------------------------
@pytest.mark.parametrize("entry", ["result.csv", ".hidden", "empty_subdir/"])
def test_t2_non_empty_directory_is_refused_and_left_untouched(entry, tmp_path, capsys):
    out = tmp_path / "stored_result"
    out.mkdir()
    if entry.endswith("/"):
        (out / entry.rstrip("/")).mkdir()
    else:
        (out / entry).write_bytes(b"stored result\n")
    before = _snapshot(out)
    with pytest.raises(SystemExit) as exc:
        probe_plant.prepare_out_dir(out, _test_manifest())
    assert exc.value.code == 2
    assert _snapshot(out) == before  # same entries, same sha256, no run_manifest.json
    assert "is not empty" in capsys.readouterr().err


def test_t2_a_path_that_is_not_a_directory_is_refused(tmp_path, capsys):
    out = tmp_path / "out"
    out.write_bytes(b"not a directory\n")
    before = _sha256(out)
    with pytest.raises(SystemExit) as exc:
        probe_plant.prepare_out_dir(out, _test_manifest())
    assert exc.value.code == 2
    assert out.is_file() and _sha256(out) == before
    assert "not a directory" in capsys.readouterr().err


def test_t2_new_or_empty_directory_gets_a_running_manifest_at_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = probe_plant.prepare_out_dir(Path("rel") / "new", _test_manifest())  # relative to the cwd
    assert out == (tmp_path / "rel" / "new").resolve()
    assert _files(out) == ["run_manifest.json"]
    data = _manifest(out)
    assert data["status"] == "running" and data["out"] == str(out) and data["started_at"]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert probe_plant.prepare_out_dir(empty, _test_manifest()) == empty.resolve()
    assert _manifest(empty)["status"] == "running"
    # the manifest written at once makes either directory unusable for another run
    for used in (out, empty):
        with pytest.raises(SystemExit) as exc:
            probe_plant.prepare_out_dir(used, _test_manifest())
        assert exc.value.code == 2
        # and both stay claimed by the first run, for its writers (T9)
        assert probe_plant.require_claimed_out_dir(used) == used.resolve()


@pytest.mark.parametrize("tool_name", sorted(TOOLS))
def test_t2_tools_refuse_a_non_empty_out_before_building_any_plant(tool_name, tmp_path, monkeypatch):
    def no_plant(*args, **kwargs):
        raise AssertionError("a plant was built although --out was refused")

    monkeypatch.setattr(TOOLS[tool_name], "build_probe_plant", no_plant)
    out = tmp_path / "stored_result"
    out.mkdir()
    (out / "summary.txt").write_bytes(b"10-01 result\n")
    before = _snapshot(out)
    assert _exit_code(TOOLS[tool_name], _argv(tool_name, out)) == 2
    assert _snapshot(out) == before


# The historical results the tools must never write into, not even into a
# new sub-folder (PROTECTED_RESULT_DIRS may grow; these stay).
HISTORICAL_RESULTS = (
    "runs/energy-probe-2026-10-01", "runs/diagnosis-speed-ceiling-2026-10-04",
    "runs/physics-fuel-gear-2026-10-05", "runs/host-parity-2026-10-08", "runs/host-kill-2026-10-09",
)
PROTECTED_MESSAGE = "is inside the protected historical results folder"


def _forbid_mkdir(monkeypatch) -> None:
    """From here on, creating any directory fails the test: AssertionError,
    not an OSError, so prepare_out_dir cannot turn it into a refusal."""
    def forbidden(*args, **kwargs):
        raise AssertionError(f"a directory was about to be created: {args}")

    monkeypatch.setattr(pathlib.Path, "mkdir", forbidden)
    monkeypatch.setattr(os, "mkdir", forbidden)


def _fake_project(tmp_path: Path, monkeypatch) -> Path:
    """probe_plant.PROJECT_ROOT -> <tmp_path>/project, which holds every
    protected folder with one stored file, and an empty sub-folder in the
    10/09 one."""
    root = (tmp_path / "project").resolve()
    for rel in probe_plant.PROTECTED_RESULT_DIRS:
        (root / rel).mkdir(parents=True)
        (root / rel / "stored.txt").write_bytes(b"stored result\n")
    (root / "runs" / "host-kill-2026-10-09" / "empty_subdir").mkdir()
    monkeypatch.setattr(probe_plant, "PROJECT_ROOT", root)
    return root


def test_t2_the_historical_results_folders_are_protected():
    assert set(HISTORICAL_RESULTS) <= set(probe_plant.PROTECTED_RESULT_DIRS)
    for rel in HISTORICAL_RESULTS:
        root = (PROJECT_ROOT / rel).resolve()
        for path in (root, root / "new-run", root / "new" / "deeper"):
            assert probe_plant.protected_results_root(path) == root, path
    # inside means inside: not the parent, not a name that only shares the prefix
    runs = PROJECT_ROOT / "runs"
    for path in (runs, runs / "host-kill-2026-10-09-rerun", runs / "host-kill-2026-10-0", runs / "new-run"):
        assert probe_plant.protected_results_root(path) is None, path


@pytest.mark.parametrize("rel", HISTORICAL_RESULTS)
def test_t2_out_in_a_real_historical_folder_is_refused_before_anything_is_created(rel, monkeypatch, capsys):
    manifest = _test_manifest()
    root = (PROJECT_ROOT / rel).resolve()
    _forbid_mkdir(monkeypatch)  # a missing refusal fails here instead of writing into the stored result
    for out in (root, root / "t2-new-run", root / "t2-new" / "deeper"):
        with pytest.raises(SystemExit) as exc:
            probe_plant.prepare_out_dir(out, manifest)
        assert exc.value.code == 2, out
        err = capsys.readouterr().err
        assert PROTECTED_MESSAGE in err and str(root) in err, err
    assert not (root / "t2-new-run").exists() and not (root / "t2-new").exists()
    assert manifest.path is None  # never started: no run_manifest.json anywhere


def test_t2_out_inside_a_protected_folder_is_refused_even_if_new_or_empty(tmp_path, monkeypatch, capsys):
    manifest, sibling_manifest = _test_manifest(), _test_manifest()
    root = _fake_project(tmp_path, monkeypatch)
    kill = root / "runs" / "host-kill-2026-10-09"
    outs = [
        kill,  # the folder itself
        kill / "new-run",  # a new sub-folder
        kill / "new" / "deeper",  # a new sub-sub-folder
        kill / "empty_subdir",  # an existing, empty sub-folder
        root / "runs" / "nowhere" / ".." / "host-kill-2026-10-09" / "new-run",  # resolved first
    ] + [root / rel / "new-run" for rel in probe_plant.PROTECTED_RESULT_DIRS]
    if os.name == "nt":  # NTFS: the same folder in another letter case
        outs.append(root / "RUNS" / "Host-Kill-2026-10-09" / "new-run")
    before = _snapshot(root)
    for out in outs:
        with pytest.raises(SystemExit) as exc:
            probe_plant.prepare_out_dir(out, manifest)
        assert exc.value.code == 2, out
        assert PROTECTED_MESSAGE in capsys.readouterr().err, out
    assert _snapshot(root) == before  # nothing created, nothing written; empty_subdir is still empty
    assert manifest.path is None
    # a sibling that only shares the folder name's prefix is an ordinary new --out
    sibling = root / "runs" / "host-kill-2026-10-09-rerun"
    assert probe_plant.prepare_out_dir(sibling, sibling_manifest) == sibling
    assert _files(sibling) == ["run_manifest.json"]


@pytest.mark.parametrize("tool_name", sorted(TOOLS))
def test_t2_tools_refuse_an_out_inside_a_protected_folder_before_building_any_plant(
        tool_name, tmp_path, monkeypatch, capsys):
    def no_plant(*args, **kwargs):
        raise AssertionError("a plant was built although --out was refused")

    monkeypatch.setattr(TOOLS[tool_name], "build_probe_plant", no_plant)
    root = _fake_project(tmp_path, monkeypatch)
    before = _snapshot(root)
    out = root / "runs" / "energy-probe-2026-10-01" / "rerun"
    assert _exit_code(TOOLS[tool_name], _argv(tool_name, out)) == 2
    assert PROTECTED_MESSAGE in capsys.readouterr().err
    assert _snapshot(root) == before


def test_t2_the_claim_creates_run_manifest_json_exclusively(tmp_path):
    theirs = b"another run's run_manifest.json\n"
    (tmp_path / "run_manifest.json").write_bytes(theirs)
    manifest = _test_manifest()
    with pytest.raises(FileExistsError):
        manifest.start(tmp_path)
    assert (tmp_path / "run_manifest.json").read_bytes() == theirs
    assert manifest.path is None and manifest.data["status"] == "not started"


def test_t2_a_new_out_created_first_by_another_run_is_refused_and_left_alone(tmp_path, monkeypatch, capsys):
    manifest = _test_manifest()
    out = (tmp_path / "out").resolve()
    theirs = b'{"status": "running", "argv": ["the other run"]}\n'
    real_mkdir = pathlib.Path.mkdir

    def other_run_first(self, *args, **kwargs):
        if self == out:  # between this run's check and its mkdir, the other run creates and claims out
            real_mkdir(self)
            (self / "run_manifest.json").write_bytes(theirs)
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "mkdir", other_run_first)
    with pytest.raises(SystemExit) as exc:
        probe_plant.prepare_out_dir(out, manifest)
    monkeypatch.undo()
    assert exc.value.code == 2
    assert "appeared after the check" in capsys.readouterr().err
    assert _files(out) == ["run_manifest.json"] and (out / "run_manifest.json").read_bytes() == theirs
    assert manifest.path is None
    with pytest.raises(probe_plant.OutDirNotClaimedError, match="not inside an output directory claimed"):
        probe_plant.require_claimed_out_dir(out)


def test_t2_an_empty_out_claimed_first_by_another_run_is_refused_and_left_alone(tmp_path, monkeypatch, capsys):
    manifest = _test_manifest()
    out = (tmp_path / "empty").resolve()
    out.mkdir()
    theirs = b'{"status": "running", "argv": ["the other run"]}\n'
    real_iterdir = pathlib.Path.iterdir

    def other_run_claims_right_after_the_check(self):
        entries = list(real_iterdir(self))  # what the emptiness check sees: nothing
        if self == out:
            (out / "run_manifest.json").write_bytes(theirs)
        return iter(entries)

    monkeypatch.setattr(pathlib.Path, "iterdir", other_run_claims_right_after_the_check)
    with pytest.raises(SystemExit) as exc:
        probe_plant.prepare_out_dir(out, manifest)
    monkeypatch.undo()
    assert exc.value.code == 2
    assert "claimed by another run first" in capsys.readouterr().err
    assert _files(out) == ["run_manifest.json"] and (out / "run_manifest.json").read_bytes() == theirs
    assert manifest.path is None
    with pytest.raises(probe_plant.OutDirNotClaimedError, match="not inside an output directory claimed"):
        probe_plant.require_claimed_out_dir(out)


@pytest.mark.parametrize("existing", [False, True], ids=["new-dir", "empty-dir"])
def test_t2_concurrent_claims_of_one_out_have_exactly_one_winner(existing, tmp_path):
    contenders = 8
    for attempt in range(10):
        out = (tmp_path / f"out{attempt}").resolve()
        if existing:
            out.mkdir()
        manifests = [_test_manifest() for _ in range(contenders)]
        for i, manifest in enumerate(manifests):
            manifest.data["argv"] = [f"contender {i}"]
        barrier = threading.Barrier(contenders)
        results = [None] * contenders

        def contend(i):
            barrier.wait(timeout=60)
            try:
                probe_plant.prepare_out_dir(out, manifests[i])
                results[i] = "claimed"
            except SystemExit as exc:
                results[i] = exc.code

        threads = [threading.Thread(target=contend, args=(i,)) for i in range(contenders)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert results.count("claimed") == 1 and results.count(2) == contenders - 1, (attempt, results)
        winner = results.index("claimed")
        assert _files(out) == ["run_manifest.json"]
        assert _manifest(out)["argv"] == [f"contender {winner}"]  # the winner's manifest, untouched
        assert probe_plant.require_claimed_out_dir(out) == out


# --------------------------------------------------------------------------
# T3: no hard-wired output, no official Fdm name, only the expected files
# --------------------------------------------------------------------------
def test_t3_hard_wired_output_and_official_fdm_name_are_gone():
    assert not hasattr(energy_probe, "OUT_DIR")
    assert not hasattr(energy_probe, "Fdm")
    # remeasure.py's ``assert tool.Fdm is Fdm`` now fails loudly instead of a silent no-op monkeypatch
    assert not hasattr(diagnose_speed_ceiling, "Fdm")
    assert not hasattr(diagnose_speed_ceiling, "load_or_build_ceiling_table")


def test_t3_force_ceiling_is_gone(tmp_path, capsys):
    out = tmp_path / "out"
    argv = _argv("diagnose_speed_ceiling", out) + ["--force-ceiling"]
    assert _exit_code(diagnose_speed_ceiling, argv) == 2
    assert "unrecognized arguments: --force-ceiling" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("spec", [HOST, MATCH, HOST_LEGACY_MODES])
def test_t3_stage2_runs_on_the_10_04_plant_only(spec, tmp_path, capsys):
    out = tmp_path / "out"
    assert _exit_code(diagnose_speed_ceiling, _flags(spec) + ["--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "Stage 2" in err and "--ceiling-only" in err
    assert not out.exists()


def test_t3_stage2_inputs_are_checked_before_out_is_created(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(diagnose_speed_ceiling, "PROJECT_ROOT", tmp_path / "no_inputs_here")
    out = tmp_path / "out"
    assert _exit_code(diagnose_speed_ceiling, _flags(LEGACY) + ["--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "Stage 2 inputs not found" in err and "eg-cas340-0929b-s0-2026-10-04" in err
    assert not out.exists()


def test_t3_energy_run_writes_exactly_its_files(energy_runs):
    for out, _ in energy_runs.values():
        assert _files(out) == ENERGY_FILES
        for label, _ in energy_probe.GROUPS:
            with open(out / f"{label}.csv", encoding="utf-8") as f:
                assert f.readline().strip() == ENERGY_CSV_HEADER


def test_t3_ceiling_only_run_writes_exactly_its_files(ceiling_run):
    out, stdout = ceiling_run
    assert _files(out) == CEILING_ONLY_FILES
    anchor = ANCHOR_DIR / "ceiling_legacy" / "ceiling_raw_per_ic.csv"
    assert anchor.is_file(), f"tracked anchor missing: {anchor}"
    header = (out / "ceiling_raw_per_ic.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == anchor.read_text(encoding="utf-8").splitlines()[0]  # the 10-04 columns, nothing added
    assert PURPOSE_NEW in stdout


# --------------------------------------------------------------------------
# T4: the energy summary reproduces the tracked 10-05 anchors
# --------------------------------------------------------------------------
@pytest.mark.parametrize("anchor_name, spec", [("energy_legacy", LEGACY), ("energy_host", MATCH)])
def test_t4_energy_summary_reproduces_the_tracked_anchor(energy_runs, anchor_name, spec):
    anchor_path = ANCHOR_DIR / anchor_name / "summary.txt"
    assert anchor_path.is_file(), f"tracked anchor missing: {anchor_path}"
    anchor = anchor_path.read_text(encoding="utf-8").splitlines()
    assert len(anchor) == ANCHOR_SUMMARY_LINES
    out, stdout = energy_runs[spec]
    new = (out / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert len(new) > ANCHOR_SUMMARY_LINES
    for number, (want, got) in enumerate(zip(anchor, new), start=1):
        if number not in SUMMARY_MASKED_LINES:
            assert got == want, f"summary.txt line {number} differs from {anchor_path}"
    # the masked lines carry this run's facts
    manifest = _manifest(out)
    model = manifest["aircraft_model"]
    assert new[0] == f"energy_probe.py run summary -- {manifest['started_at'][:10]}"
    assert new[1] == f"Project root: {PROJECT_ROOT}"
    assert new[2] == f"Aircraft: f16 ({model['path']}, sha256 {model['sha256']}), sim_hz=60"
    assert new[73] == f"CSV files (10 Hz, {manifest['out']}):"
    # after the anchor's lines: the physics block only
    assert new[ANCHOR_SUMMARY_LINES:ANCHOR_SUMMARY_LINES + 3] == [
        "", "--- physics ---", f"  plant: official_fdm  ({PURPOSE_REPRODUCE})",
    ]
    block = "\n".join(new[ANCHOR_SUMMARY_LINES:])
    assert f"fuel_mode {spec.fuel_mode}:" in block and f"gear_mode {spec.gear_mode}:" in block
    assert model["sha256"] in block
    assert PURPOSE_REPRODUCE in stdout


def test_t4_host_exact_summary_says_new_measurement(energy_runs):
    out, stdout = energy_runs[HOST]
    new = (out / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert new[5] == f"--- CAS(kts) calibration ({energy_probe.CALIBRATION_METHOD_BY_PLANT['host_exact']}) ---"
    assert f"  plant: host_exact  ({PURPOSE_NEW})" in new
    assert PURPOSE_NEW in stdout and PURPOSE_REPRODUCE not in stdout


# --------------------------------------------------------------------------
# T5: one ceiling cell reproduces the tracked 10-05 anchors
# --------------------------------------------------------------------------
def _same_value(got, want) -> bool:
    if isinstance(want, float) and math.isnan(want):
        return isinstance(got, float) and math.isnan(got)
    return got == want


@pytest.mark.parametrize("anchor_name, spec", [("ceiling_legacy", LEGACY), ("ceiling_host", MATCH)])
def test_t5_one_ceiling_cell_reproduces_the_tracked_anchor(tmp_path, anchor_name, spec):
    anchor_path = ANCHOR_DIR / anchor_name / "ceiling_raw_per_ic.csv"
    assert anchor_path.is_file(), f"tracked anchor missing: {anchor_path}"
    # csv_path held the 10-05 scratchpad path: dropped before comparing
    anchor = pd.read_csv(anchor_path, float_precision="round_trip").drop(columns=["csv_path"])
    row = anchor[(anchor["alt_m"] == 3000) & (anchor["ic_label"] == "low")]
    assert len(row) == 1
    want = {key: (value.item() if isinstance(value, numpy.generic) else value)
            for key, value in row.iloc[0].to_dict().items()}

    out = _claim(tmp_path / "out", spec)  # the writers accept a claimed, running out_dir only (T9)
    rec = diagnose_speed_ceiling.measure_ceiling_at_altitude(
        3000, diagnose_speed_ceiling.CEILING_INIT_CAS_LOW_KT, diagnose_speed_ceiling.CEILING_RUN_S,
        out / "alt3000m_caslow.csv", spec=spec,
    )
    for key in diagnose_speed_ceiling.PLANT_LOG_KEYS + ("csv_path",):
        rec.pop(key)
    rec["ic_label"] = "low"  # what run_ceiling_sweep adds
    assert list(rec) == list(want)  # the same columns in the same order
    mismatched = {key: (rec[key], want[key]) for key in want if not _same_value(rec[key], want[key])}
    assert not mismatched, f"differs from {anchor_path}: {mismatched}"

    # and through the CSV writer run_ceiling_sweep uses, read back exactly
    path = tmp_path / "cell.csv"
    pd.DataFrame([rec]).to_csv(path, index=False)
    got = pd.read_csv(path, float_precision="round_trip").iloc[0].to_dict()
    assert all(_same_value(got[key], want[key]) for key in want)


# --------------------------------------------------------------------------
# T6: when each plant applies the gear and the fuel
# --------------------------------------------------------------------------
def _plant(spec: probe_plant.PlantSpec):
    return probe_plant.build_probe_plant(
        spec, lat_deg=energy_probe.ORIGIN_LAT_DEG, lon_deg=energy_probe.ORIGIN_LON_DEG,
        alt_ft=energy_probe.INIT_ALT_FT, psi_deg=0.0, ic_v_kts=340.0,
    )


@pytest.mark.parametrize("spec", [HOST, HOST_LEGACY_MODES])
def test_t6_host_exact_is_a_host_plant_with_the_modes_passed_explicitly(spec):
    plant = _plant(spec)
    assert isinstance(plant, HostPlant)
    assert (plant.fuel_mode, plant.gear_mode) == (spec.fuel_mode, spec.gear_mode)


def test_t6_host_exact_sets_gear_and_tanks_before_the_first_run():
    plant = _plant(HOST)  # built (one run() done), never stepped
    assert [plant.fdm[prop] for prop in GEAR_PROPS] == [0.0] * 5
    assert [plant.fdm[prop] for prop in TANK_PROPS] == pytest.approx(FULL_TANKS, abs=1.0)


def test_t6_official_fdm_retracts_after_the_constructor_and_fills_from_the_first_step():
    plant = _plant(MATCH)
    assert [plant.fdm[prop] for prop in GEAR_PROPS] == [0.0] * 5
    # the constructor's run() had the model's default fuel: the external tank is still empty
    assert plant.fdm["propulsion/tank[2]/contents-lbs"] < 10.0
    plant.step(0.0, 0.0, 0.0, 1.0)
    assert [plant.fdm[prop] for prop in TANK_PROPS] == pytest.approx(FULL_TANKS, abs=1.0)


@pytest.mark.parametrize("spec", [LEGACY, HOST_LEGACY_MODES])
def test_t6_legacy_modes_leave_the_gear_down_and_the_tanks_unlocked(spec):
    plant = _plant(spec)
    plant.step(0.0, 0.0, 0.0, 1.0)
    assert [plant.fdm[prop] for prop in GEAR_PROPS] == [1.0] * 5
    assert plant.fdm["propulsion/tank[2]/contents-lbs"] < 10.0


def test_t6_host_exact_runs_at_60_hz_only():
    with pytest.raises(ValueError, match="60 Hz"):
        probe_plant.build_probe_plant(HOST, lat_deg=25.3, lon_deg=121.2, alt_ft=10000.0, psi_deg=0.0,
                                      ic_v_kts=340.0, sim_hz=120)


class _RecordingFdm:
    """The FGFDMExec a HostPlant builds, wrapped: every property write
    (prop, value) and every method call ("name(", args) goes into ``log``
    in order, then on to a real FGFDMExec."""

    def __init__(self, log: list, root) -> None:
        self._log = log
        log.append(("FGFDMExec(", (root,)))
        self._fdm = jsbsim.FGFDMExec(root)

    def __setitem__(self, prop, value):
        self._log.append((prop, value))
        self._fdm[prop] = value

    def __getitem__(self, prop):
        return self._fdm[prop]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        method = getattr(self._fdm, name)

        def call(*args, **kwargs):
            self._log.append((f"{name}(", args))
            return method(*args, **kwargs)

        return call


class _JsbsimRecordingBuilds:
    """arena.host_plant's ``jsbsim`` during one test: the real module, except
    that FGFDMExec() returns a _RecordingFdm."""

    def __init__(self, log: list) -> None:
        self._log = log

    def FGFDMExec(self, root):  # noqa: N802 -- jsbsim's name
        return _RecordingFdm(self._log, root)

    def __getattr__(self, name):
        return getattr(jsbsim, name)


_GEAR_STEP, _TANK_STEP = "the gear writes", "the tank writes"
# The steps a build-order text names: a property (ic/..., propulsion/...), a
# call (a name followed by "("), or one of the two groups of writes.
_BUILD_STEP = re.compile(r"\b(?:ic|propulsion)/[\w\-]+|\b\w+\(|the gear writes|the tank writes")


def _recorded_steps(log: list) -> list:
    """A recorded build in the build-order text's terms: the five gear
    writes are one step, and so are the four tank writes."""
    groups = {**{prop: _GEAR_STEP for prop in GEAR_PROPS}, **{prop: _TANK_STEP for prop in TANK_PROPS}}
    steps = []
    for name, _ in log:
        step = groups.get(name, name)
        if not (step in (_GEAR_STEP, _TANK_STEP) and steps and steps[-1] == step):
            steps.append(step)
    return steps


@pytest.mark.parametrize("spec", [HOST, HOST_LEGACY_MODES])
def test_t6_host_exact_build_order_is_what_host_plant_does(spec, monkeypatch):
    """physics["ic_order"] (run_manifest.json, summary.txt) names every call
    and write of a HostPlant build in the order arena/host_plant.py makes
    them, and its ic writes are HOST_EXACT_IC_WRITE_ORDER: lat, lon, h, psi,
    theta, phi, then vc LAST. host_plant has no constant for that order, so
    this records the writes instead: neither text can drift from the plant."""
    log: list = []
    monkeypatch.setattr(host_plant, "jsbsim", _JsbsimRecordingBuilds(log))
    ic = {"lat_deg": 25.125, "lon_deg": 121.375, "alt_ft": 10123.0, "psi_deg": 37.0, "ic_v_kts": 333.0}
    plant = probe_plant.build_probe_plant(spec, **ic)
    assert isinstance(plant, HostPlant) and isinstance(plant.fdm, _RecordingFdm)

    ic_writes = [(name, value) for name, value in log if name.startswith("ic/")]
    assert tuple(name for name, _ in ic_writes) == probe_plant.HOST_EXACT_IC_WRITE_ORDER == (
        "ic/lat-gc-deg", "ic/long-gc-deg", "ic/h-sl-ft", "ic/psi-true-deg", "ic/theta-deg", "ic/phi-deg",
        "ic/vc-kts",
    )
    assert dict(ic_writes) == {
        "ic/lat-gc-deg": ic["lat_deg"], "ic/long-gc-deg": ic["lon_deg"], "ic/h-sl-ft": ic["alt_ft"],
        "ic/psi-true-deg": ic["psi_deg"], "ic/theta-deg": 0.0, "ic/phi-deg": 0.0, "ic/vc-kts": ic["ic_v_kts"],
    }

    text = spec.physics(probe_plant.HOST_SIM_HZ)["ic_order"]
    assert text == probe_plant.HOST_EXACT_BUILD_ORDER
    assert "ic/theta-deg = 0, ic/phi-deg = 0, then ic/vc-kts LAST;" in text
    # the text names the gear and tank writes as groups, made only under host_up / host_full
    absent = ({_GEAR_STEP} if spec.gear_mode != "host_up" else set()) | (
        {_TANK_STEP} if spec.fuel_mode != "host_full" else set())
    named = [step for step in _BUILD_STEP.findall(text) if step not in absent]
    assert _recorded_steps(log) == named, f"arena/host_plant.py builds: {log}"


# --------------------------------------------------------------------------
# T7: run_manifest.json
# --------------------------------------------------------------------------
def _check_manifest(out: Path, spec: probe_plant.PlantSpec, tool) -> dict:
    m = _manifest(out)
    assert not MANIFEST_KEYS - set(m), f"missing: {sorted(MANIFEST_KEYS - set(m))}"
    assert not [key for key in MANIFEST_KEYS if m[key] is None]
    assert m["status"] == "complete"
    assert Path(m["out"]) == out.resolve()
    tool_file = Path(tool.__file__).resolve()
    assert m["tool"] == tool_file.relative_to(PROJECT_ROOT).as_posix()
    assert m["tool_sha256"] == _sha256(tool_file)
    assert m["shared_module"] == "tools/probe_plant.py"
    assert m["shared_module_sha256"] == _sha256(PROJECT_ROOT / "tools" / "probe_plant.py")
    assert (m["plant"], m["fuel_mode"], m["gear_mode"]) == (spec.plant, spec.fuel_mode, spec.gear_mode)
    assert m["purpose"] == spec.purpose
    assert m["versions"]["jsbsim"] == jsbsim.__version__
    assert m["versions"]["numpy"] == numpy.__version__ and m["versions"]["pandas"] == pd.__version__
    assert PHYSICS_KEYS <= set(m["physics"])
    implementation = m["physics"]["implementation"]
    assert implementation["sha256"] == _sha256(PROJECT_ROOT / implementation["path"])
    expected_impl = "arena/host_plant.py" if spec.plant == "host_exact" else (
        "AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py")
    assert implementation["path"] == expected_impl
    model = m["aircraft_model"]
    model_path = Path(model["path"])
    assert model_path.is_file() and model["sha256"] == _sha256(model_path)
    assert Path(jsbsim.__file__).resolve().parent in model_path.resolve().parents  # the package's copy
    assert model["equals_freeze_gate_a"] == (model["sha256"] == F16_XML_SHA256)
    git = m["git"]
    assert re.fullmatch(r"[0-9a-f]{40}", git["head"])
    assert isinstance(git["dirty_tools_arena"], bool) and isinstance(git["dirty_repo"], bool)
    assert git["dirty_repo_rule"] == probe_plant.GIT_DIRTY_REPO_RULE
    assert git["dirty_repo"] == bool(git["status_repo"])
    assert not [entry for entry in git["status_repo"] if entry.startswith("?? runs/")]
    assert git["dirty_repo"] or not git["dirty_tools_arena"]  # a tools/ or arena/ change is a repo change
    assert m["sim_hz"] == 60 and m["dt_s"] == 1.0 / 60.0
    assert "n-pilot-z-norm" in m["g_convention"]
    assert m["controller_gains"] == {
        "roll": asdict(energy_probe.RollController()), "gamma": asdict(energy_probe.GammaController()),
    }
    assert m["started_at"] <= m["finished_at"] and m["wall_clock_s"] >= 0.0
    files = [f for f in _files(out) if f != "run_manifest.json"]
    assert [entry["path"] for entry in m["outputs"]] == files
    for entry in m["outputs"]:
        assert entry["sha256"] == _sha256(out / entry["path"])
    return m


@pytest.mark.parametrize("spec", [LEGACY, MATCH, HOST])
def test_t7_energy_run_manifest_is_complete(energy_runs, spec):
    out, _ = energy_runs[spec]
    m = _check_manifest(out, spec, energy_probe)
    assert m["ic"]["ic_v_kts"] == m["calibration"]["cas_kts"]
    assert m["calibration"]["method"] == energy_probe.CALIBRATION_METHOD_BY_PLANT[spec.plant]


def test_t7_ceiling_run_manifest_is_complete(ceiling_run):
    out, _ = ceiling_run
    m = _check_manifest(out, HOST, diagnose_speed_ceiling)
    assert m["stages"] == "1 (--ceiling-only)"
    assert "true CAS at each altitude" in m["ic"]["init_cas_meaning"]
    log = {entry["ic_label"]: entry for entry in m["plant_log"]}
    assert sorted(log) == ["high", "low"]
    for label, entry in log.items():
        assert entry["alt_m"] == 3000 and "aircraft_model" not in entry
        # host_exact: the start is the CAS at 3000 m, i.e. the ISA TAS for that CAS
        ft = 3000 / 0.3048
        assert entry["initial_vt_mps"] == pytest.approx(_cas_kts_to_tas_mps(entry["init_cas_kt"], ft), abs=0.5)


@pytest.mark.parametrize("close, status", [("finish", "complete"), ("fail", "failed")])
def test_t7_a_closed_manifest_is_never_rewritten(close, status, tmp_path):
    manifest = _test_manifest()
    out = probe_plant.prepare_out_dir(tmp_path / "out", manifest)
    (out / "result.csv").write_bytes(b"a,b\n1,2\n")
    if close == "finish":
        manifest.finish()
    else:
        manifest.fail(RuntimeError("the run's error"))
    path = out / "run_manifest.json"
    record, data = path.read_bytes(), copy.deepcopy(manifest.data)
    assert manifest.closed and json.loads(record)["status"] == status
    # every late call below would write a different record if it wrote at all: a new field, an
    # outputs list with late.csv in it, a new status or error
    (out / "late.csv").write_bytes(b"written after the close\n")
    late_calls = {
        "update": lambda: manifest.update(late_field=True),
        "finish": manifest.finish,
        "fail": lambda: manifest.fail(RuntimeError("a later error")),
    }
    for name, call in late_calls.items():
        with pytest.raises(probe_plant.ManifestClosedError,
                           match=rf"RunManifest\.{name}\(\) on a closed manifest: .* with status '{status}'"):
            call()
        assert path.read_bytes() == record, name
        assert manifest.data == data and manifest.closed, name
    assert [entry["path"] for entry in json.loads(record)["outputs"]] == ["result.csv"]


def test_t7_a_close_that_raised_leaves_the_manifest_open(tmp_path, monkeypatch):
    manifest = _test_manifest()
    out = probe_plant.prepare_out_dir(tmp_path / "out", manifest)
    running = (out / "run_manifest.json").read_bytes()

    def unlistable(out_dir):
        raise OSError("the outputs cannot be listed")

    monkeypatch.setattr(probe_plant, "_list_outputs", unlistable)
    with pytest.raises(OSError, match="cannot be listed"):
        manifest.finish()
    assert not manifest.closed and manifest.data["status"] == "running"
    assert (out / "run_manifest.json").read_bytes() == running
    monkeypatch.undo()
    manifest.fail(OSError("the outputs cannot be listed"))  # what the tools do with an exception
    assert manifest.closed and _manifest(out)["status"] == "failed"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, encoding="utf-8", errors="replace",
                            timeout=60)
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result.stdout


@pytest.fixture
def scratch_repo(tmp_path, monkeypatch) -> Path:
    """A throwaway git repository with tools/, arena/, runs/ and docs/ files
    committed, made probe_plant's PROJECT_ROOT (git_state() runs git
    there). The user's and the system's git config are kept out, so no
    hook, signing or fsmonitor setting reaches it."""
    empty_config = tmp_path / "empty.gitconfig"
    empty_config.write_bytes(b"")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT"):
        monkeypatch.delenv(name, raising=False)
    repo = (tmp_path / "repo").resolve()
    for rel in ("tools/tool.py", "arena/plant.py", "runs/old-run/result.csv", "docs/note.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(f"{rel}\n".encode())
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=scratch", "-c", "user.email=scratch@example.invalid", "commit", "-q", "-m", "scratch")
    monkeypatch.setattr(probe_plant, "PROJECT_ROOT", repo)
    return repo


def test_t7_git_block_counts_every_change_but_untracked_entries_under_runs(scratch_repo):
    repo = scratch_repo
    clean = probe_plant.git_state()
    assert re.fullmatch(r"[0-9a-f]{40}", clean["head"]), clean
    assert clean["dirty_repo_rule"] == probe_plant.GIT_DIRTY_REPO_RULE
    assert (clean["dirty_repo"], clean["status_repo"], clean["untracked_runs_entries_not_counted"]) == (False, [], 0)
    assert (clean["dirty_tools_arena"], clean["status_tools_arena"]) == (False, [])

    # untracked run outputs under runs/ are not counted: a new run folder, a loose file, and a
    # name git quotes and escapes unless -z
    (repo / "runs" / "new-run").mkdir()
    (repo / "runs" / "new-run" / "result.csv").write_bytes(b"1\n")
    (repo / "runs" / "loose.log").write_bytes(b"1\n")
    (repo / "runs" / "old-run" / "結果 2.csv").write_bytes(b"1\n")
    state = probe_plant.git_state()
    assert (state["dirty_repo"], state["status_repo"], state["untracked_runs_entries_not_counted"]) == (False, [], 3)

    # a change to a tracked file under runs/ is counted
    (repo / "runs" / "old-run" / "result.csv").write_bytes(b"changed\n")
    state = probe_plant.git_state()
    assert (state["dirty_repo"], state["status_repo"]) == (True, [" M runs/old-run/result.csv"])
    assert not state["dirty_tools_arena"]
    _git(repo, "checkout", "--", "runs/old-run/result.csv")

    # so is an untracked file anywhere else; a staged rename is one entry (-z gives it two paths)
    (repo / "docs" / "draft.md").write_bytes(b"draft\n")
    _git(repo, "mv", "docs/note.md", "docs/renamed.md")
    state = probe_plant.git_state()
    assert (state["dirty_repo"], state["status_repo"]) == (
        True, ["R  docs/note.md -> docs/renamed.md", "?? docs/draft.md"])
    assert not state["dirty_tools_arena"] and state["untracked_runs_entries_not_counted"] == 3

    # a tools/ change sets both flags
    (repo / "tools" / "tool.py").write_bytes(b"changed\n")
    state = probe_plant.git_state()
    assert (state["dirty_tools_arena"], state["status_tools_arena"]) == (True, [" M tools/tool.py"])
    assert state["status_repo"] == ["R  docs/note.md -> docs/renamed.md", " M tools/tool.py", "?? docs/draft.md"]


def test_t7_porcelain_z_entries_take_the_second_path_of_a_rename_or_copy():
    output = "R  new.py\0old.py\0 M tools/a.py\0C  copy.py\0orig.py\0 R wt-new.py\0wt-old.py\0?? runs/x/\0"
    assert probe_plant._porcelain_z_entries(output) == [
        ("R ", "new.py", "old.py"), (" M", "tools/a.py", None), ("C ", "copy.py", "orig.py"),
        (" R", "wt-new.py", "wt-old.py"), ("??", "runs/x/", None),
    ]
    assert probe_plant._porcelain_z_entries("") == []


# --------------------------------------------------------------------------
# T8: the CAS calibration
# --------------------------------------------------------------------------
@pytest.mark.parametrize("spec", [LEGACY, MATCH, HOST])
def test_t8_a_calibration_that_never_converges_raises(spec):
    calls = []

    def stuck(cas_kts):
        calls.append(cas_kts)
        return energy_probe.TARGET_TAS_MPS + 1.0

    with pytest.raises(energy_probe.CalibrationError):
        energy_probe.calibrate_cas_kts(spec, energy_probe.TARGET_TAS_MPS, measure=stuck)
    assert len(calls) == 6


@pytest.mark.parametrize("spec", [LEGACY, HOST])
def test_t8_the_returned_cas_kts_is_one_that_was_measured(spec):
    def linear(cas_kts):  # neither method's own slope
        return 200.0 + 0.5 * (cas_kts - 400.0)

    calib = energy_probe.calibrate_cas_kts(spec, energy_probe.TARGET_TAS_MPS, measure=linear)
    assert abs(calib["measured_tas_mps"] - energy_probe.TARGET_TAS_MPS) <= 0.05
    assert calib["iterations"][-1]["cas_kts"] == calib["cas_kts"]
    assert linear(calib["cas_kts"]) == calib["measured_tas_mps"]


def test_t8_host_exact_calibration_converges_on_the_real_plant(energy_runs):
    out, _ = energy_runs[HOST]
    calib = _manifest(out)["calibration"]
    assert abs(calib["measured_tas_mps"] - energy_probe.TARGET_TAS_MPS) <= 0.05
    assert calib["iterations"][-1]["cas_kts"] == calib["cas_kts"]
    # the returned value, measured again on a fresh plant: the same TAS, bit for bit
    assert energy_probe._measure_actual_tas_mps(HOST, calib["cas_kts"]) == calib["measured_tas_mps"]


@pytest.mark.parametrize("alt_ft", [0.0, energy_probe.INIT_ALT_FT, 20000.0, 35000.0])
@pytest.mark.parametrize("tas_mps", [150.0, 281.0, 420.0])
def test_t8_isa_guess_is_the_inverse_of_arena_sim(alt_ft, tas_mps):
    cas_kts = energy_probe._isa_cas_kts_for_tas(tas_mps, alt_ft)
    assert _cas_kts_to_tas_mps(cas_kts, alt_ft) == pytest.approx(tas_mps, abs=1e-9)


# --------------------------------------------------------------------------
# T9: the writers write only into an out_dir claimed in this process and
# still running
# --------------------------------------------------------------------------
class _PlantBuilt(Exception):
    """Raised by the patched build_probe_plant: the writer got past its out_dir check."""


def _no_plants(monkeypatch, exc_type=AssertionError) -> None:
    def build(*args, **kwargs):
        raise exc_type("a plant was built")

    for tool in TOOLS.values():
        monkeypatch.setattr(tool, "build_probe_plant", build)


def _category_arrays() -> dict:
    return {cat: {field: numpy.array([0.5, 1.0]) for field in diagnose_speed_ceiling.POOL_FIELDS}
            for cat in diagnose_speed_ceiling.CATEGORIES}


def _round_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"category": cat, "t_round_s": 10.0, "t_far_s": 5.0, "frac_far": 0.5, "t_closure_le0_s": 1.0,
         "frac_closure_le0_within_far": 0.2, "es_trend_slope_mps": 0.1}
        for cat in diagnose_speed_ceiling.CATEGORIES
    ])


def _ceiling_table() -> pd.DataFrame:
    return pd.DataFrame({"alt_m": [200, 14000], "v_max_mps": [300.0, 400.0]})


# Every function of the two tools that writes into an out_dir, called on ``out``.
WRITERS = {
    "energy_probe.run_group": lambda out: energy_probe.run_group(
        "g0_level_0deg", 0.0, 340.0, spec=HOST, out_dir=out),
    "energy_probe._run": lambda out: energy_probe._run(HOST, out, _test_manifest()),
    "diagnose_speed_ceiling.measure_ceiling_at_altitude": lambda out: (
        diagnose_speed_ceiling.measure_ceiling_at_altitude(3000, 250.0, 1.0, out / "cell.csv", spec=HOST)),
    "diagnose_speed_ceiling.run_ceiling_sweep": lambda out: diagnose_speed_ceiling.run_ceiling_sweep(
        out, spec=HOST),
    "diagnose_speed_ceiling._run": lambda out: diagnose_speed_ceiling._run(HOST, out, False, _test_manifest()),
    "diagnose_speed_ceiling.build_category_tables": lambda out: diagnose_speed_ceiling.build_category_tables(
        _category_arrays(), _round_table(), out),
    "diagnose_speed_ceiling.build_pooled_all_ticks_table": lambda out: (
        diagnose_speed_ceiling.build_pooled_all_ticks_table(_category_arrays(), _ceiling_table(), out)),
}
# The writers that write tables from their arguments; the others build a plant first.
TABLE_WRITERS = {"diagnose_speed_ceiling.build_category_tables",
                 "diagnose_speed_ceiling.build_pooled_all_ticks_table"}

NOT_CLAIMED = "not inside an output directory claimed"


def _unusable_outs(tmp_path: Path) -> dict:
    """{why: (out_dir, expected message)} for out_dirs no writer may use."""
    empty = tmp_path / "empty"
    empty.mkdir()
    forged = tmp_path / "forged"
    forged.mkdir()
    (forged / "run_manifest.json").write_text('{"status": "running"}\n', encoding="utf-8")
    outs = {
        "never created": (tmp_path / "missing", NOT_CLAIMED),
        "an empty directory nobody claimed": (empty, NOT_CLAIMED),
        "a running manifest not claimed in this process": (forged, NOT_CLAIMED),
        "the parent of a claimed directory": (_claim(tmp_path / "claimed-child").parent, NOT_CLAIMED),
    }
    for status, close in (("complete", lambda m: m.finish()), ("failed", lambda m: m.fail(RuntimeError("x")))):
        manifest = _test_manifest()
        out = probe_plant.prepare_out_dir(tmp_path / status, manifest)
        close(manifest)
        outs[f"claimed here, then closed ({status})"] = (out, f"has status '{status}', not \"running\"")
    deleted = _claim(tmp_path / "manifest-deleted")
    (deleted / "run_manifest.json").unlink()
    outs["claimed here, then its run_manifest.json deleted"] = (deleted, "cannot be read")
    return outs


@pytest.mark.parametrize("writer", sorted(WRITERS))
def test_t9_writers_refuse_an_out_dir_not_claimed_here_or_not_running(writer, tmp_path, monkeypatch):
    _no_plants(monkeypatch)  # a missing check fails with AssertionError, not OutDirNotClaimedError
    outs = _unusable_outs(tmp_path)
    before = _snapshot(tmp_path)
    for why, (out, message) in outs.items():
        with pytest.raises(probe_plant.OutDirNotClaimedError, match=re.escape(message)):
            WRITERS[writer](out)
        assert _snapshot(tmp_path) == before, f"{writer} wrote something for: {why}"


@pytest.mark.parametrize("writer", sorted(WRITERS))
def test_t9_writers_accept_an_out_dir_claimed_here_and_running(writer, tmp_path, monkeypatch):
    _no_plants(monkeypatch, _PlantBuilt)
    out = _claim(tmp_path / "claimed")
    if writer in TABLE_WRITERS:
        WRITERS[writer](out)
        assert len(_files(out)) > 1  # its tables, next to run_manifest.json
    else:
        with pytest.raises(_PlantBuilt):
            WRITERS[writer](out)  # past the out_dir check, at the plant build


def test_t9_a_path_inside_the_claimed_out_dir_is_accepted_and_named_by_it(tmp_path):
    out = _claim(tmp_path / "out")
    assert probe_plant.require_claimed_out_dir(out / "ceiling_raw" / "alt200m_caslow.csv") == out
    assert probe_plant.require_claimed_out_dir(str(out)) == out
