"""tools/batch_b_handling.py (Batch B, 2026-10-09): the Freeze Gate C
contract (plant, fuel mode, gear mode, output directory required;
run_manifest.json), the envelope (CAS <= 500 kt, no Batch C altitudes) and
one small deterministic run.
"""
from __future__ import annotations

import json

import pytest

from tools import batch_b_handling as bb

PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]
CELL = ["--altitudes-m", "4500", "--cas-kt", "340"]


@pytest.mark.parametrize("drop", ["--plant", "--fuel-mode", "--gear-mode", "--out"])
def test_required_flags(tmp_path, drop):
    argv = PLANT_ARGS + ["--out", str(tmp_path / "o")]
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        bb.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [["--cas-kt", "650"], ["--altitudes-m", "600"], ["--altitudes-m", "50"],
                                   ["--perturb-elevator", "0.1"]])
def test_outside_envelope_refused(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        bb.main(PLANT_ARGS + ["--out", str(tmp_path / "o")] + extra)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_sustained_interpolates_on_measured_nz():
    turns = [
        {"n_target": 2.0, "reached": True, "nz_mean_g": 2.0, "ps_mps": 10.0, "turn_rate_degps": 4.0, "cas_mean_kt": 340.0},
        {"n_target": 3.0, "reached": True, "nz_mean_g": 3.2, "ps_mps": -20.0, "turn_rate_degps": 7.0, "cas_mean_kt": 330.0},
        {"n_target": 4.0, "reached": False, "nz_mean_g": 3.6, "ps_mps": -60.0, "turn_rate_degps": 9.0, "cas_mean_kt": 320.0},
    ]
    s = bb.sustained(turns)
    assert s["n_sustained"] == pytest.approx(2.4)
    assert s["turn_rate_degps"] == pytest.approx(5.0)
    assert s["nz_reached_max"] == 3.2 and s["nz_flown_max"] == 3.6 and s["limited"] is True


@pytest.fixture(scope="module")
def one_cell(tmp_path_factory):
    out = tmp_path_factory.mktemp("bb") / "run"
    bb.main(PLANT_ARGS + ["--out", str(out)] + CELL)
    return out


def test_one_cell_run(one_cell):
    m = json.loads((one_cell / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and m["purpose"] == "new measurement"
    assert m["aircraft_model"]["equals_freeze_gate_a"] is True
    (cell,) = json.loads((one_cell / "results.json").read_text(encoding="utf-8"))["cells"]
    pulls = [s for s in cell["elevator"] if s["pull"] > 0]
    peaks = [s["nz_peak_g"] for s in pulls]
    assert peaks == sorted(peaks) and peaks[0] > 1.0  # more pull, more g
    push = next(s for s in cell["elevator"] if s["pull"] < 0)
    assert push["nz_peak_g"] < 1.0
    full = {s["aileron"]: s for s in cell["aileron"]}
    assert full[1.0]["p_peak_degps"] > 0 > full[-1.0]["p_peak_degps"]
    for s in cell["rudder"] + cell["aileron"] + cell["elevator"]:
        assert s["stopped"] is None
    assert isinstance(cell["sustained"]["0.50"]["n_sustained"], float)


def test_deterministic(one_cell, tmp_path):
    out = tmp_path / "again"
    bb.main(PLANT_ARGS + ["--out", str(out)] + CELL)
    assert (out / "results.json").read_bytes() == (one_cell / "results.json").read_bytes()
