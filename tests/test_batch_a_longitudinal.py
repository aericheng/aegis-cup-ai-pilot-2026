"""tools/batch_a_longitudinal.py (Batch A, 2026-10-09): the same Freeze
Gate C contract as the frozen measurement tools -- plant, fuel mode, gear
mode and output directory required, run_manifest.json written -- plus the
Batch A envelope (CAS cap 500 kt) and one small deterministic run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import batch_a_longitudinal as ba

PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]


@pytest.mark.parametrize("drop", ["--plant", "--fuel-mode", "--gear-mode", "--out"])
def test_required_flags(tmp_path, drop):
    argv = PLANT_ARGS + ["--out", str(tmp_path / "o")]
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        ba.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("cas", ["650", "199"])
def test_cas_outside_batch_a_refused(tmp_path, cas):
    with pytest.raises(SystemExit) as exc:
        ba.main(PLANT_ARGS + ["--out", str(tmp_path / "o"), "--cas-kt", cas])
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_cap_is_batch_a_limit():
    assert ba.CAS_LIMIT_KT == 500.0
    assert ba.CAS_SWEEP_TOP_KT <= ba.CAS_LIMIT_KT
    assert all(s[1] <= ba.CAS_LIMIT_KT and s[3] <= ba.CAS_LIMIT_KT for s in ba.SWEEPS)
    assert ba._off_limits({"cas_kt": ba.CAS_CAP_KT + 0.01}) is not None
    assert ba._off_limits({"cas_kt": 400.0}) is None


@pytest.fixture(scope="module")
def one_cell(tmp_path_factory):
    out = tmp_path_factory.mktemp("ba") / "run"
    ba.main(PLANT_ARGS + ["--out", str(out), "--altitudes-m", "4500", "--cas-kt", "340"])
    return out


def test_one_cell_run(one_cell):
    manifest = json.loads((one_cell / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["plant"] == "host_exact" and manifest["purpose"] == "new measurement"
    assert manifest["aircraft_model"]["equals_freeze_gate_a"] is True
    res = json.loads((one_cell / "results.json").read_text(encoding="utf-8"))
    (cell,) = res["cells"]
    assert abs(cell["ic"]["measured_cas_kt"] - 340.0) <= ba.CAL_TOL_KT
    assert cell["trim"]["converged"] is True
    assert 0.0 < cell["trim"]["throttle"] < 1.0
    assert [s["throttle"] for s in cell["steps"]] == list(ba.STEP_THROTTLES)
    # more throttle, more specific excess power (1-4 s after the step)
    ps = [s["windows"]["1-4s"]["ps_mps"] for s in cell["steps"]]
    assert ps == sorted(ps)
    assert len(res["sweeps"]) == len(ba.SWEEPS)
    for sw in res["sweeps"]:
        assert sw["reached_end"] is True and sw["stopped"] is None
    names = {e["path"] for e in manifest["outputs"]}
    assert {"results.json", "summary.txt"} <= names


def test_same_out_refused(one_cell):
    with pytest.raises(SystemExit) as exc:
        ba.main(PLANT_ARGS + ["--out", str(one_cell), "--altitudes-m", "4500", "--cas-kt", "340"])
    assert exc.value.code == 2


def test_deterministic(one_cell, tmp_path):
    out = tmp_path / "again"
    ba.main(PLANT_ARGS + ["--out", str(out), "--altitudes-m", "4500", "--cas-kt", "340"])
    a = (one_cell / "results.json").read_bytes()
    b = (out / "results.json").read_bytes()
    assert a == b


def test_perturb_elevator_reaches_the_state(one_cell, tmp_path):
    out = tmp_path / "p"
    try:
        ba.main(PLANT_ARGS + ["--out", str(out), "--altitudes-m", "4500", "--cas-kt", "340",
                              "--perturb-elevator", "1e-12"])
        m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        assert m["settings"]["perturb_elevator"] == 1e-12
    finally:
        ba.PERTURB_ELEVATOR = 0.0
    assert (out / "results.json").read_bytes() != (one_cell / "results.json").read_bytes()
