"""tools/batch_a_trim_v2.py (TASK-STATE.md section 12 item 7): the Freeze
Gate C contract, the v2-only controller change, the convergence and
acceptance logic on synthetic windows, and one short 200 kt trim smoke."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

import pytest

from tools import batch_a_longitudinal as v1
from tools import batch_a_trim_v2 as v2
from tools.energy_probe import GammaController

PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]


@pytest.mark.parametrize("drop", ["--plant", "--fuel-mode", "--gear-mode", "--out"])
def test_required_flags(tmp_path, drop):
    argv = PLANT_ARGS + ["--out", str(tmp_path / "o")]
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        v2.main(argv)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [["--altitudes-m", "7000"], ["--altitudes-m", "600"],
                                   ["--perturb-elevator", "1e-3"], ["--parts", "ceiling"]])
def test_outside_scope_refused(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        v2.main(PLANT_ARGS + ["--out", str(tmp_path / "o")] + extra)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_existing_out_refused(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "x.txt").write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        v2.main(PLANT_ARGS + ["--out", str(out), "--altitudes-m", "4500", "--parts", "trim"])
    assert exc.value.code == 2
    assert sorted(p.name for p in out.iterdir()) == ["x.txt"]


def test_only_the_integral_limit_differs_from_v1():
    a, b = asdict(GammaController()), asdict(v2.gamma_controller())
    assert {k for k in a if a[k] != b[k]} == {"integral_limit_deg_s"}
    assert b["integral_limit_deg_s"] == v2.V2_INTEGRAL_LIMIT_DEG_S > a["integral_limit_deg_s"]
    # v1's own Flight still builds the default controller
    assert v1.GammaController is GammaController


def _window(*, cas=200.0, cas_drift=0.0, gamma=0.0, hdot=0.0, integral=10.0, n=300):
    return [{"t_s": i / 60.0, "cas_kt": cas + cas_drift * i / 60.0, "gamma_deg": gamma,
             "h_m": 1000.0 + hdot * i / 60.0, "I": integral} for i in range(n)]


def test_window_convergence_logic():
    assert v2.window_converged(_window(), 200.0)["ok"]
    for kw, key in (({"cas": 200.8}, "cas"), ({"cas_drift": 0.08}, "cas_rate"), ({"gamma": -0.2}, "gamma"),
                    ({"hdot": -0.5}, "hdot"), ({"integral": v2.V2_INTEGRAL_LIMIT_DEG_S}, "integral")):
        c = v2.window_converged(_window(**kw), 200.0)
        assert not c["ok"] and not c["checks"][key], key
    # v1's CAS-only test would have accepted the v1 200 kt state (gamma -0.86, hdot -1.9, integral at 8)
    v1_state = _window(gamma=-0.86, hdot=-1.9, integral=8.0)
    assert v2.window_converged(v1_state, 200.0)["checks"]["cas"]
    assert not v2.window_converged(v1_state, 200.0)["ok"]


def test_acceptance_logic():
    assert v2.check_acceptance({"dh_m": -0.6, "ps_mps": -0.4})["pass"]
    assert not v2.check_acceptance({"dh_m": -18.4, "ps_mps": -2.43})["pass"]  # v1 at 3249 m, 200 kt
    assert not v2.check_acceptance({"dh_m": 0.0, "ps_mps": 0.71})["pass"]
    assert not v2.check_acceptance({"dh_m": 2.01, "ps_mps": 0.0})["pass"]
    assert not v2.check_acceptance({})["pass"]


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2") / "run"
    v2.main(PLANT_ARGS + ["--out", str(out), "--altitudes-m", "4500", "--parts", "trim"])
    return out


def test_smoke_trim_and_manifest(smoke):
    m = json.loads((smoke / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and m["purpose"] == "new measurement"
    assert m["label"] == ("Windows" if sys.platform == "win32" else "Linux replication / non-canonical")
    assert set(m["imported_modules"]) == set(v2.IMPORTED_MODULES)
    assert all(len(h) == 64 for h in m["imported_modules"].values())
    assert m["controller_gains"]["gamma"]["integral_limit_deg_s"] == v2.V2_INTEGRAL_LIMIT_DEG_S
    assert m["settings"]["acceptance"] == {"check_dh_tol_m": v2.V2_CHECK_DH_TOL_M,
                                           "check_ps_tol_mps": v2.V2_CHECK_PS_TOL_MPS}
    assert m["aircraft_model"]["equals_freeze_gate_a"] is True
    res = json.loads((smoke / "results.json").read_text(encoding="utf-8"))
    (cell,) = res["cells"]
    t = cell["trim"]
    assert t["converged"] and t["acceptance"]["pass"]
    assert abs(t["integral_deg_s"]) < v2.V2_INTEGRAL_LIMIT_DEG_S
    assert {"results.json", "summary.txt"} <= {e["path"] for e in m["outputs"]}


def test_smoke_deterministic(smoke, tmp_path):
    out = tmp_path / "again"
    v2.main(PLANT_ARGS + ["--out", str(out), "--altitudes-m", "4500", "--parts", "trim"])
    assert (out / "results.json").read_bytes() == (smoke / "results.json").read_bytes()
