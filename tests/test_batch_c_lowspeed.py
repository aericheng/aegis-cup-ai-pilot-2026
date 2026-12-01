"""tools/batch_c_lowspeed.py (Batch C, 2026-10-09): the Freeze Gate C
contract, the non-canonical label off Windows, SafetyWrapper constants
untouched, and one small deterministic part (C1)."""
from __future__ import annotations

import json
import sys

import pytest

from arena.agents.safety import SafetyConfig
from tools import batch_c_lowspeed as bc

PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]


@pytest.mark.parametrize("drop", ["--plant", "--fuel-mode", "--gear-mode", "--out"])
def test_required_flags(tmp_path, drop):
    argv = PLANT_ARGS + ["--out", str(tmp_path / "o")]
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        bc.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_perturbation_bound(tmp_path):
    with pytest.raises(SystemExit):
        bc.main(PLANT_ARGS + ["--out", str(tmp_path / "o"), "--perturb-elevator", "1e-3"])
    assert not (tmp_path / "o").exists()


def test_reference_points_match_safety_config_unchanged():
    cfg = SafetyConfig()
    assert (cfg.floor_m, cfg.ground_pull_g, cfg.min_speed_kt) == (600.0, 8.0, 180.0)
    assert bc.SAFETY_FLOOR_M == cfg.floor_m
    assert bc.CAS_CAP_KT <= 505.0 + 1e-9


@pytest.fixture(scope="module")
def c1_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("bc") / "run"
    bc.main(PLANT_ARGS + ["--out", str(out), "--parts", "c1"])
    return out


def test_c1_run(c1_run):
    m = json.loads((c1_run / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and m["aircraft_model"]["equals_freeze_gate_a"] is True
    label = m["settings"]["label"]
    assert ("non-canonical" in label) == (sys.platform != "win32")
    res = json.loads((c1_run / "results.json").read_text(encoding="utf-8"))
    assert res["label"] == label
    for ml in res["c1"]["min_level"]:
        assert isinstance(ml["v_min_kt"], float) and 100.0 < ml["v_min_kt"] < 240.0
        assert ml["infeasible_ic_kt"] < ml["v_min_ic_kt"] <= ml["infeasible_ic_kt"] + bc.C1_TOL_KT
    # more thrust, lower minimum level speed
    by = {(ml["alt_m"], ml["throttle"]): ml["v_min_kt"] for ml in res["c1"]["min_level"]}
    for alt in bc.C1_ALTITUDES_M:
        assert by[(alt, 1.0)] <= by[(alt, 0.5)]
    for d in res["c1"]["idle_decel"]:
        assert d["alpha_limit_cas_kt"] < d["cas_at_idle_kt"]


def test_c1_deterministic(c1_run, tmp_path):
    out = tmp_path / "again"
    bc.main(PLANT_ARGS + ["--out", str(out), "--parts", "c1"])
    assert (out / "results.json").read_bytes() == (c1_run / "results.json").read_bytes()
