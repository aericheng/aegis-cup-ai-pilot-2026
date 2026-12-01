"""tools/export_relative_motion_shadow.py: the sidecar export of the bfm_v1
relative-motion shadow diagnostics (T1..T6 of the tool brief).

T1 CLI + spec handling, T2 rounds through run_round with run_match's seeds,
T3 resolve_core, T4 sidecar CSV format, T5 shadow_summary.json + exit code,
T6 isolation from the live path (arena CSV untouched).

The expected sidecar header is written out by hand here (not derived from the
tool). Short closed-loop rounds only (5 s); nothing reads runs/**/*.csv.
"""
from __future__ import annotations

import csv
import fnmatch
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import arena.agents.relative_motion as rm
from arena.agent_spec import parse_agent_spec
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Agent, BfmV1Config, _BfmV1Core
from arena.agents.straight import StraightAgent
from arena.cli import build_config
from arena.match import run_match, run_round

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_PATH = _PROJECT_ROOT / "tools" / "export_relative_motion_shadow.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("export_relative_motion_shadow", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


tool = _load_tool()

EXPECTED_HEADER = [
    "tick", "t_s", "range_m", "closing_speed_mps",
    "relative_position_ned_m_n", "relative_position_ned_m_e", "relative_position_ned_m_d",
    "relative_velocity_ned_mps_n", "relative_velocity_ned_mps_e", "relative_velocity_ned_mps_d",
    "los_rate_ned_radps_n", "los_rate_ned_radps_e", "los_rate_ned_radps_d",
    "los_rate_mag_radps",
    "target_accel_raw_ned_mps2_n", "target_accel_raw_ned_mps2_e", "target_accel_raw_ned_mps2_d",
    "target_accel_filt_ned_mps2_n", "target_accel_filt_ned_mps2_e", "target_accel_filt_ned_mps2_d",
    "prediction_horizon_s",
    "direct_direction_ned_n", "direct_direction_ned_e", "direct_direction_ned_d",
    "predicted_direction_ned_n", "predicted_direction_ned_e", "predicted_direction_ned_d",
    "blend_factor",
    "blended_direction_ned_n", "blended_direction_ned_e", "blended_direction_ned_d",
    "blended_direction_body_x", "blended_direction_body_y", "blended_direction_body_z",
    "horizontal_error_deg", "vertical_error_deg",
    "shadow_ok", "shadow_error",
]
VECTOR_KEYS = (
    "relative_position_ned_m", "relative_velocity_ned_mps", "los_rate_ned_radps",
    "target_accel_raw_ned_mps2", "target_accel_filt_ned_mps2", "direct_direction_ned",
    "predicted_direction_ned", "blended_direction_ned", "blended_direction_body",
)

ARGS = ["--agent", "bfm_v1", "--opponent", "straight", "--init-dist", "3000", "--round-seconds", "5"]


def _read_csv(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def _parse_sidecar(path: Path):
    """Independent parser: sidecar CSV -> list of record dicts shaped like the buffer."""
    header, rows = _read_csv(path)
    out = []
    for row in rows:
        cell = dict(zip(header, row))
        rec = {}
        for key in rm.RECORD_KEYS:
            if key in VECTOR_KEYS:
                sfx = ("_x", "_y", "_z") if key.endswith("_body") else ("_n", "_e", "_d")
                vals = [cell[key + s] for s in sfx]
                rec[key] = None if all(v == "" for v in vals) else tuple(float(v) for v in vals)
            elif key == "tick":
                rec[key] = int(cell[key]) if cell[key] != "" else None
            elif key == "shadow_ok":
                rec[key] = {"True": True, "False": False}[cell[key]]
            elif key == "shadow_error":
                rec[key] = cell[key] if cell[key] != "" else None
            else:
                rec[key] = float(cell[key]) if cell[key] != "" else None
        out.append(rec)
    return out


def _seed_of(summary, i):
    return summary["rounds"][i]["round_seed"]


@pytest.fixture(scope="module")
def export_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("rms_export")
    rc = tool.main(ARGS + ["--rounds", "2", "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    return SimpleNamespace(rc=rc, out=out, summary=summary)


# --------------------------------------------------------------------------
# T1 / T2 / T4 / T5: end to end
# --------------------------------------------------------------------------


def test_end_to_end_files_columns_and_alignment(export_run):
    """Req T1/T2/T4/T5: CLI end to end -> exit 0, sidecar header, rows == arena CSV rows, tick 1..N, t_s == t."""
    assert export_run.rc == 0
    out = export_run.out
    for i in range(2):
        assert (out / f"round_{i}.csv").is_file()
        assert (out / f"round_{i}.json").is_file()
        assert (out / f"shadow_round_{i}.csv").is_file()
        sc_header, sc_rows = _read_csv(out / f"shadow_round_{i}.csv")
        _csv_header, csv_rows = _read_csv(out / f"round_{i}.csv")
        assert sc_header == EXPECTED_HEADER
        assert len(sc_rows) == len(csv_rows) > 0
        sc = [dict(zip(sc_header, r)) for r in sc_rows]
        assert [int(r["tick"]) for r in sc] == list(range(1, len(csv_rows) + 1))
        csv_header = _csv_header
        ti, tt = csv_header.index("tick"), csv_header.index("t")
        for srow, crow in zip(sc, csv_rows):
            assert int(srow["tick"]) == int(crow[ti])
            assert math.isclose(float(srow["t_s"]), float(crow[tt]), abs_tol=1e-6)
            assert srow["shadow_ok"] == "True" and srow["shadow_error"] == ""


def test_summary_json_fields_are_consistent(export_run):
    """Req T5: shadow_summary.json has effective specs, seeds and consistent per-round counts."""
    s = export_run.summary
    assert s["agent_spec"] == "bfm_v1:relative_motion_shadow=True"
    assert s["agent_spec_given"] == "bfm_v1"
    assert s["opponent_spec"] == "straight"
    assert s["seed"] == 0 and s["n_rounds"] == 2
    expected_base = [int(c.generate_state(1)[0]) for c in np.random.SeedSequence(0).spawn(2)]
    assert s["round_seeds_base"] == expected_base
    assert s["all_aligned"] is True
    assert len(s["rounds"]) == 2
    for i, r in enumerate(s["rounds"]):
        n_csv = len(_read_csv(export_run.out / f"round_{i}.csv")[1])
        assert r["round"] == i
        assert r["records"] == r["csv_rows"] == r["rms_tick_count"] == n_csv
        assert r["rms_ok"] is True and r["rms_error"] is None and r["aligned"] is True
        assert r["round_seed"] == expected_base[i] + (r["attempts"] - 1) * 100_000
        assert r["round_seed"] == s["round_seeds_used"][i]


def test_sidecar_name_does_not_match_round_glob(export_run):
    """Req T4: sidecar names must not match round_*.csv (other tools glob that pattern)."""
    names = sorted(p.name for p in export_run.out.iterdir())
    assert "shadow_round_0.csv" in names and "shadow_round_1.csv" in names
    assert sorted(n for n in names if fnmatch.fnmatch(n, "round_*.csv")) == ["round_0.csv", "round_1.csv"]
    assert sorted(p.name for p in export_run.out.glob("round_*.csv")) == ["round_0.csv", "round_1.csv"]


# --------------------------------------------------------------------------
# T2 / T6: arena output untouched
# --------------------------------------------------------------------------


def test_arena_csv_and_json_identical_to_run_match_with_flag_off(export_run, tmp_path):
    """Req T2/T6: arena CSV/JSON bytes equal run_match's (same seed/config, flag OFF); header has no extra columns."""
    ns = tool.build_arg_parser().parse_args(ARGS + ["--rounds", "2", "--out", "unused"])
    cfg = build_config(ns)
    import compare_agents

    plain_dir = tmp_path / "plain"
    run_match(cfg, compare_agents.build_agent("bfm_v1"), compare_agents.build_agent("straight"),
              n_rounds=2, seed=0, out_dir=plain_dir)
    for i in range(2):
        tool_csv = (export_run.out / f"round_{i}.csv").read_bytes()
        plain_csv = (plain_dir / f"round_{i}.csv").read_bytes()
        assert tool_csv == plain_csv
        assert (export_run.out / f"round_{i}.json").read_bytes() == (plain_dir / f"round_{i}.json").read_bytes()
        header, _ = _read_csv(export_run.out / f"round_{i}.csv")
        plain_header, _ = _read_csv(plain_dir / f"round_{i}.csv")
        assert header == plain_header
        assert not any(c.startswith(("rms", "shadow")) for c in header)


def test_round_matches_plain_run_round_with_derived_seed(export_run):
    """Req T2: round i equals a plain run_round (flag off) with the SeedSequence-derived seed."""
    ns = tool.build_arg_parser().parse_args(ARGS + ["--rounds", "2", "--out", "unused"])
    cfg = build_config(ns)
    import compare_agents

    a, b = compare_agents.build_agent("bfm_v1"), compare_agents.build_agent("straight")
    base = [int(c.generate_state(1)[0]) for c in np.random.SeedSequence(0).spawn(2)]
    for i in range(2):
        attempts = export_run.summary["rounds"][i]["attempts"]
        plain_csv = export_run.out.parent / f"plain_round_{i}.csv"
        run_round(cfg, a, b, seed=base[i] + (attempts - 1) * 100_000, csv_path=plain_csv)
        assert plain_csv.read_bytes() == (export_run.out / f"round_{i}.csv").read_bytes()


def test_void_reround_replicates_run_match(monkeypatch, tmp_path):
    """Req T2: a void round is re-rolled with seed + attempt * 100000, like run_match."""
    calls = []

    def fake_run_round(cfg, a, b, seed=None, csv_path=None, acmi_path=None):
        calls.append(seed)
        return SimpleNamespace(reason="void" if len(calls) < 3 else "kill", winner="a")

    monkeypatch.setattr(tool, "run_round", fake_run_round)
    monkeypatch.setattr(tool, "write_round_json", lambda path, result: None)
    cfg = SimpleNamespace(void_reround_max_attempts=5)
    result, used, attempts = tool._run_one_round(cfg, object(), object(), 1234, tmp_path, 0)
    assert calls == [1234, 101234, 201234]
    assert (used, attempts, result.reason) == (201234, 3, "kill")


def test_void_reround_gives_up_after_max_attempts(monkeypatch, tmp_path):
    """Req T2: the re-roll loop stops after void_reround_max_attempts + 1 attempts and keeps the last result."""
    calls = []

    def fake_run_round(cfg, a, b, seed=None, csv_path=None, acmi_path=None):
        calls.append(seed)
        return SimpleNamespace(reason="void", winner=None)

    monkeypatch.setattr(tool, "run_round", fake_run_round)
    monkeypatch.setattr(tool, "write_round_json", lambda path, result: None)
    cfg = SimpleNamespace(void_reround_max_attempts=2)
    _result, used, attempts = tool._run_one_round(cfg, object(), object(), 7, tmp_path, 0)
    assert calls == [7, 100007, 200007] and (used, attempts) == (200007, 3)


# --------------------------------------------------------------------------
# T4: sidecar values
# --------------------------------------------------------------------------


def test_sidecar_round_trips_the_in_memory_buffer_exactly(export_run):
    """Req T4: parsing the sidecar reproduces the in-memory buffer exactly (floats equal, tuples equal)."""
    import compare_agents

    ns = tool.build_arg_parser().parse_args(ARGS + ["--rounds", "2", "--out", "unused"])
    cfg = build_config(ns)
    a = compare_agents.build_agent(tool.shadow_spec("bfm_v1"))
    b = compare_agents.build_agent("straight")
    for i in range(2):
        run_round(cfg, a, b, seed=_seed_of(export_run.summary, i))
        buffer = a._core._state["rms_buffer"]
        parsed = _parse_sidecar(export_run.out / f"shadow_round_{i}.csv")
        assert len(parsed) == len(buffer) > 0
        for got, want in zip(parsed, buffer):
            assert got == want
            for key in VECTOR_KEYS:
                assert isinstance(got[key], tuple) and isinstance(want[key], tuple)


def test_write_sidecar_exact_round_trip_of_awkward_floats(tmp_path):
    """Req T4: repr() floats round-trip bit-exactly, including tiny, huge, negative zero, nan and inf."""
    vals = [0.1, 1e-300, -1e300, 5e-324, -0.0, float("inf"), 1.0 / 3.0]
    records = []
    for k, v in enumerate(vals, start=1):
        rec = dict.fromkeys(rm.RECORD_KEYS)
        rec.update({key: v for key in ("t_s", "range_m", "closing_speed_mps", "los_rate_mag_radps",
                                      "prediction_horizon_s", "blend_factor",
                                      "horizontal_error_deg", "vertical_error_deg")})
        rec.update({key: (v, -v, 0.5) for key in VECTOR_KEYS})
        rec.update({"tick": k, "shadow_ok": True, "shadow_error": None})
        records.append(rec)
    nan_rec = dict(records[0], tick=len(vals) + 1, range_m=float("nan"))
    records.append(nan_rec)
    path = tmp_path / "s.csv"
    assert tool.write_sidecar(path, records) == len(records)
    parsed = _parse_sidecar(path)
    for got, want in zip(parsed[:-1], records[:-1]):
        assert got == want
    assert math.copysign(1.0, parsed[4]["range_m"]) == -1.0  # -0.0 keeps its sign
    assert math.isnan(parsed[-1]["range_m"])


def test_sidecar_columns_function_matches_hand_written_header():
    """Req T4: column order follows RECORD_KEYS, vectors flattened as _n/_e/_d and _x/_y/_z."""
    assert tool.sidecar_columns() == EXPECTED_HEADER
    assert len(EXPECTED_HEADER) == len(set(EXPECTED_HEADER))


def test_none_is_empty_cell_and_bools_are_true_false():
    """Req T4: None -> empty cell; shadow_ok -> True/False; floats via repr."""
    rec = dict.fromkeys(rm.RECORD_KEYS)
    rec.update({"tick": 3, "t_s": 0.05, "shadow_ok": True, "range_m": 12.5,
                "relative_position_ned_m": (1.0, 2.0, 3.0)})
    row = dict(zip(tool.sidecar_columns(), tool.record_to_row(rec)))
    assert row["tick"] == "3" and row["t_s"] == repr(0.05) and row["range_m"] == "12.5"
    assert row["shadow_ok"] == "True" and row["shadow_error"] == "" and row["closing_speed_mps"] == ""
    assert (row["relative_position_ned_m_n"], row["relative_position_ned_m_e"], row["relative_position_ned_m_d"]) == (
        "1.0", "2.0", "3.0")
    assert row["los_rate_ned_radps_n"] == row["blended_direction_body_z"] == ""
    rec["shadow_ok"] = False
    assert dict(zip(tool.sidecar_columns(), tool.record_to_row(rec)))["shadow_ok"] == "False"


def test_numpy_scalars_serialise_like_python_numbers():
    """Req T4: numpy floats/ints/bools in a record are written as plain numbers, not 'np.float64(...)'."""
    rec = dict.fromkeys(rm.RECORD_KEYS)
    rec.update({"tick": np.int64(4), "t_s": np.float64(0.25), "shadow_ok": np.bool_(True),
                "relative_position_ned_m": (np.float64(1.5), np.float64(-2.5), np.float64(0.0))})
    row = dict(zip(tool.sidecar_columns(), tool.record_to_row(rec)))
    assert row["tick"] == "4" and row["t_s"] == "0.25" and row["shadow_ok"] == "True"
    assert row["relative_position_ned_m_e"] == "-2.5"


# --------------------------------------------------------------------------
# T3: resolve_core
# --------------------------------------------------------------------------


def test_resolve_core_bfm_v1_agent():
    """Req T3: resolve_core returns agent._core for a BfmV1Agent."""
    agent = BfmV1Agent(cfg=BfmV1Config(relative_motion_shadow=True))
    core = tool.resolve_core(agent)
    assert core is agent._core and isinstance(core, _BfmV1Core)


def test_resolve_core_rl_tracking_shaped_object():
    """Req T3: resolve_core returns agent._agent._core for an RLTrackingBfmV1Agent-shaped stub."""

    class RLTrackingStub:
        def __init__(self):
            self._agent = BfmV1Agent(cfg=BfmV1Config(relative_motion_shadow=True))

    stub = RLTrackingStub()
    assert tool.resolve_core(stub) is stub._agent._core


def test_resolve_core_rejects_straight_and_other_objects():
    """Req T3: ValueError (clear message) for the straight agent and for objects without a _BfmV1Core."""
    with pytest.raises(ValueError, match="bfm_v1 core"):
        tool.resolve_core(StraightAgent())

    class FakeCore:
        pass

    holder = SimpleNamespace(_core=FakeCore())
    with pytest.raises(ValueError, match="_BfmV1Core"):
        tool.resolve_core(holder)
    with pytest.raises(ValueError):
        tool.resolve_core(SimpleNamespace(_agent=SimpleNamespace(_core=FakeCore())))


def test_read_shadow_state_missing_keys_gives_clear_error():
    """Req T3: a core without rms_ keys (flag off) -> RuntimeError naming the missing keys."""
    agent = BfmV1Agent(cfg=BfmV1Config())  # flag off
    agent.reset(0, InitInfo(25.0, 120.0, 20000.0, 0.0, 400.0, 60))
    with pytest.raises(RuntimeError, match="rms_buffer"):
        tool.read_shadow_state(tool.resolve_core(agent))


def test_read_shadow_state_returns_state_values():
    """Req T3: read_shadow_state reads buffer, rms_ok, rms_error and rms_tick_count from the core."""
    agent = BfmV1Agent(cfg=BfmV1Config(relative_motion_shadow=True))
    agent.reset(0, InitInfo(25.0, 120.0, 20000.0, 0.0, 400.0, 60))
    core = tool.resolve_core(agent)
    core._state["rms_tick_count"] = 7
    core._state["rms_ok"] = False
    core._state["rms_error"] = "boom"
    buffer, ok, err, count = tool.read_shadow_state(core)
    assert buffer is core._state["rms_buffer"] and (ok, err, count) == (False, "boom", 7)


def test_real_rl_v1_named_spec_exports_sidecar(tmp_path, monkeypatch):
    """Req T1/T3/T4: the named spec rl_v1 (RLTrackingBfmV1Agent) runs through the tool and yields an aligned sidecar."""
    monkeypatch.chdir(_PROJECT_ROOT)  # the named spec's model path is relative
    out = tmp_path / "rl"
    rc = tool.main(["--agent", "rl_v1", "--opponent", "straight", "--init-dist", "3000",
                    "--round-seconds", "3", "--rounds", "1", "--out", str(out)])
    assert rc == 0
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    assert summary["agent_spec"].endswith("relative_motion_shadow=True")
    assert "rl_tracking=True" in summary["agent_spec"]
    r = summary["rounds"][0]
    assert r["aligned"] and r["records"] == r["csv_rows"] > 0
    header, rows = _read_csv(out / "shadow_round_0.csv")
    assert header == EXPECTED_HEADER and len(rows) == r["records"]
    assert [int(x[0]) for x in rows] == list(range(1, len(rows) + 1))


# --------------------------------------------------------------------------
# T1: spec handling
# --------------------------------------------------------------------------


def test_shadow_spec_plain_name_and_overrides():
    """Req T1: the flag is appended to a plain name and to name:field=value specs."""
    assert tool.shadow_spec("bfm_v1") == "bfm_v1:relative_motion_shadow=True"
    assert tool.shadow_spec("bfm_v1:elev_g_kp=0.5") == "bfm_v1:elev_g_kp=0.5,relative_motion_shadow=True"
    assert tool.shadow_spec("bfm_v1:") == "bfm_v1:relative_motion_shadow=True"


def test_shadow_spec_does_not_duplicate_existing_flag():
    """Req T1: a spec that already sets relative_motion_shadow is left alone (no duplicate)."""
    for spec in ("bfm_v1:relative_motion_shadow=True", "bfm_v1:elev_g_kp=0.5,relative_motion_shadow=True",
                 "bfm_v1:relative_motion_shadow=True,elev_g_kp=0.5"):
        out = tool.shadow_spec(spec)
        assert out == spec
        assert out.count("relative_motion_shadow") == 1


def test_shadow_spec_named_spec_gets_flag_appended_and_builds():
    """Req T1: V1_BASE_0929b expands, gets the flag once at the end, and the built agent's cfg has it on."""
    import compare_agents

    spec = tool.shadow_spec("V1_BASE_0929b")
    assert spec.startswith("bfm_v1:merge_break_v1=True,")
    assert spec.endswith(",relative_motion_shadow=True")
    assert spec.count("relative_motion_shadow") == 1
    cfg = tool.resolve_core(compare_agents.build_agent(spec)).cfg
    assert cfg.relative_motion_shadow is True
    assert cfg.g_loop_v3 is True and cfg.elev_g_kp == 0.3  # the preset's own fields are kept

    spec2 = tool.shadow_spec("V1_BASE_0929b:elev_g_kp=0.5")
    assert parse_agent_spec(spec2)[1]["elev_g_kp"] == "0.5"  # trailing override still wins
    assert tool.resolve_core(compare_agents.build_agent(spec2)).cfg.elev_g_kp == 0.5
    assert tool.resolve_core(compare_agents.build_agent(spec2)).cfg.relative_motion_shadow is True


def test_shadow_spec_rl_named_spec_string_only():
    """Req T1: rl_v1 expands to the rl_tracking spec plus the flag (string check only, no model load)."""
    spec = tool.shadow_spec("rl_v1")
    name, overrides = parse_agent_spec(spec)
    assert name == "bfm_v1"
    assert overrides["relative_motion_shadow"] == "True" and overrides["rl_tracking"] == "True"
    assert overrides["rl_model"].endswith("rl_v1.zip")
    assert spec.count("relative_motion_shadow") == 1


def test_cli_defaults_and_passthrough_flags():
    """Req T1: --rounds defaults to 1, --seed to 0, --out is required, ArenaConfig flags reach build_config."""
    parser = tool.build_arg_parser()
    ns = parser.parse_args(["--agent", "bfm_v1", "--opponent", "straight", "--out", "o"])
    assert ns.rounds == 1 and ns.seed == 0
    ns = parser.parse_args(ARGS + ["--geometry", "head_on", "--score-preset", "announced_ref", "--out", "o"])
    cfg = build_config(ns)
    assert cfg.init_dist_ft == 3000.0 and cfg.round_seconds == 5.0 and cfg.init_geometry == "head_on"
    assert cfg.score_preset == "announced_ref"
    with pytest.raises(SystemExit):
        parser.parse_args(["--agent", "bfm_v1", "--opponent", "straight"])  # --out missing


def test_help_exits_zero(capsys):
    """Req T1: --help works through main()."""
    with pytest.raises(SystemExit) as exc:
        tool.main(["--help"])
    assert exc.value.code == 0
    assert "--agent" in capsys.readouterr().out


def test_setup_errors_return_two_without_running_rounds(tmp_path, capsys):
    """Req T1/T3: straight as side A, or an explicit flag=False, is a clear setup error (exit 2)."""
    rc = tool.main(["--agent", "straight", "--opponent", "straight", "--round-seconds", "3",
                    "--out", str(tmp_path / "a")])
    assert rc == 2
    assert "error" in capsys.readouterr().err
    assert not (tmp_path / "a" / "round_0.csv").exists()
    rc = tool.main(["--agent", "bfm_v1:relative_motion_shadow=False", "--opponent", "straight",
                    "--round-seconds", "3", "--out", str(tmp_path / "b")])
    assert rc == 2
    assert "relative_motion_shadow" in capsys.readouterr().err
    assert not (tmp_path / "b" / "round_0.csv").exists()


# --------------------------------------------------------------------------
# T4 / T5: failure handling
# --------------------------------------------------------------------------


def test_failure_record_serialises():
    """Req T4: a failure record (all None except tick, t_s, shadow_ok, shadow_error) serialises without error."""
    rec = dict.fromkeys(rm.RECORD_KEYS)
    rec.update({"tick": 12, "t_s": 12 * rm.DT_S, "shadow_ok": False, "shadow_error": 'ValueError: bad, "quoted"\nline'})
    row = tool.record_to_row(rec)
    assert len(row) == len(EXPECTED_HEADER)
    cells = dict(zip(EXPECTED_HEADER, row))
    assert cells["tick"] == "12" and cells["shadow_ok"] == "False"
    assert all(v == "" for k, v in cells.items() if k not in ("tick", "t_s", "shadow_ok", "shadow_error"))


def test_failure_record_survives_csv_round_trip(tmp_path):
    """Req T4: a failure record with a comma/quote/newline message is written to the sidecar and parsed back."""
    rec = dict.fromkeys(rm.RECORD_KEYS)
    rec.update({"tick": 3, "t_s": 3 * rm.DT_S, "shadow_ok": False, "shadow_error": 'ValueError: a, "b"\nc'})
    path = tmp_path / "f.csv"
    tool.write_sidecar(path, [rec])
    assert _parse_sidecar(path) == [rec]
    # a failure record whose tick is unknown (state missing) must not break serialisation either
    rec2 = dict(rec, tick=None, t_s=None)
    tool.write_sidecar(path, [rec2])
    assert _parse_sidecar(path) == [rec2]


def test_forced_midround_failure_gives_exit_one_and_still_writes_files(monkeypatch, tmp_path):
    """Req T5/T4: a shadow exception at tick 11 -> exit 1, rms_ok False, failure row last, files still written."""
    real_advance = rm._advance

    def flaky(state, obs, cfg):
        if state["rms_tick_count"] >= 10:
            state["rms_tick_count"] += 1  # same order as the real _advance: tick first, then the failure
            raise RuntimeError("forced boom")
        real_advance(state, obs, cfg)

    monkeypatch.setattr(rm, "_advance", flaky)
    out = tmp_path / "fail"
    rc = tool.main(ARGS + ["--rounds", "1", "--out", str(out)])
    assert rc == 1
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert summary["all_aligned"] is False
    assert r["rms_ok"] is False and "forced boom" in r["rms_error"] and r["aligned"] is False
    assert r["csv_rows"] == 300 and r["records"] == 11 and r["rms_tick_count"] == 11
    parsed = _parse_sidecar(out / "shadow_round_0.csv")
    assert [p["tick"] for p in parsed] == list(range(1, 12))
    assert all(p["shadow_ok"] for p in parsed[:10])
    last = parsed[-1]
    assert last["shadow_ok"] is False and "forced boom" in last["shadow_error"]
    assert all(last[k] is None for k in rm.RECORD_KEYS if k not in ("tick", "t_s", "shadow_ok", "shadow_error"))
    assert (out / "round_0.csv").is_file() and (out / "round_0.json").is_file()


def test_failure_from_first_tick_gives_exit_one(monkeypatch, tmp_path):
    """Req T5: a shadow that fails on tick 1 -> exit 1 and a one-row sidecar with the failure record."""

    def boom(state, obs, cfg):
        state["rms_tick_count"] += 1
        raise ValueError("always fails")

    monkeypatch.setattr(rm, "_advance", boom)
    out = tmp_path / "fail1"
    rc = tool.main(ARGS + ["--rounds", "1", "--out", str(out)])
    assert rc == 1
    r = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))["rounds"][0]
    assert r["rms_ok"] is False and r["aligned"] is False and r["records"] == 1 and r["csv_rows"] == 300
    assert "ValueError: always fails" == r["rms_error"]
    assert len(_parse_sidecar(out / "shadow_round_0.csv")) == 1


def test_misaligned_counts_give_exit_one(monkeypatch, tmp_path):
    """Req T5: rms_ok True but records != CSV rows (a dropped record) -> aligned False, exit 1."""
    real_read = tool.read_shadow_state

    def drop_one(core):
        buffer, ok, err, count = real_read(core)
        return list(buffer[:-1]), ok, err, count

    monkeypatch.setattr(tool, "read_shadow_state", drop_one)
    out = tmp_path / "mis"
    rc = tool.main(ARGS + ["--rounds", "1", "--out", str(out)])
    assert rc == 1
    r = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))["rounds"][0]
    assert r["rms_ok"] is True and r["aligned"] is False and r["records"] == r["csv_rows"] - 1


def test_printed_line_per_round(tmp_path, capsys):
    """Req T5: one line per round is printed."""
    rc = tool.main(ARGS + ["--rounds", "1", "--out", str(tmp_path / "p")])
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[export_rms] round ")]
    assert len(lines) == 1 and "aligned=True" in lines[0] and "records=300" in lines[0]


# --------------------------------------------------------------------------
# Hardening round (gaps K1..K6)
# --------------------------------------------------------------------------

SHORT_ARGS = ["--agent", "bfm_v1", "--opponent", "straight", "--init-dist", "3000", "--round-seconds", "1"]
SEED_K1 = 7


def _independent_round_seeds(seed, n):
    """SeedSequence(seed).spawn(n) derivation of arena.match.run_match, written out here."""
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(n)]


def _plain_round(cfg, seed, csv_path):
    """A flag-off bfm_v1 vs straight round through run_round (no shadow, no tool)."""
    import compare_agents

    return run_round(cfg, compare_agents.build_agent("bfm_v1"), compare_agents.build_agent("straight"),
                     seed=seed, csv_path=csv_path)


@pytest.fixture(scope="module")
def seeded_run(tmp_path_factory):
    """Tool run with --seed 7 over 2 rounds, plus run_match(seed=7) with the flag-off agents."""
    import compare_agents

    out = tmp_path_factory.mktemp("rms_export_seed7")
    rc = tool.main(ARGS + ["--rounds", "2", "--seed", str(SEED_K1), "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    ns = tool.build_arg_parser().parse_args(ARGS + ["--rounds", "2", "--seed", str(SEED_K1), "--out", "unused"])
    cfg = build_config(ns)
    plain = tmp_path_factory.mktemp("plain_seed7")
    results, _match_summary = run_match(cfg, compare_agents.build_agent("bfm_v1"), compare_agents.build_agent("straight"),
                                        n_rounds=2, seed=SEED_K1, out_dir=plain)
    return SimpleNamespace(rc=rc, out=out, summary=summary, plain=plain, results=results)


def test_nonzero_seed_matches_run_match_and_differs_from_seed_zero(seeded_run, export_run):
    """Gap K1: --seed 7 end to end: CSV/JSON bytes equal run_match(seed=7), differ from the seed-0 run, seeds as derived."""
    assert seeded_run.rc == 0
    s = seeded_run.summary
    assert s["seed"] == SEED_K1 and s["n_rounds"] == 2
    expected = _independent_round_seeds(SEED_K1, 2)
    assert expected != _independent_round_seeds(0, 2)
    assert tool.round_seeds(SEED_K1, 2) == expected
    assert s["round_seeds_base"] == expected
    for i in range(2):
        assert s["rounds"][i]["round_seed_base"] == expected[i]
        assert s["rounds"][i]["round_seed"] == expected[i] + (s["rounds"][i]["attempts"] - 1) * 100_000
        tool_csv = (seeded_run.out / f"round_{i}.csv").read_bytes()
        tool_json = (seeded_run.out / f"round_{i}.json").read_bytes()
        assert tool_csv == (seeded_run.plain / f"round_{i}.csv").read_bytes()
        assert tool_json == (seeded_run.plain / f"round_{i}.json").read_bytes()
        assert tool_csv != (export_run.out / f"round_{i}.csv").read_bytes()  # not the seed-0 round


def test_summary_winner_and_reason_match_round_result_and_json(seeded_run, export_run):
    """Gap K2: every summary round entry's winner/reason equal the RoundResult (run_match) and round_<i>.json."""
    for run in (seeded_run, export_run):
        for i, entry in enumerate(run.summary["rounds"]):
            on_disk = json.loads((run.out / f"round_{i}.json").read_text(encoding="utf-8"))
            assert entry["winner"] == on_disk["winner"]
            assert entry["reason"] == on_disk["reason"]
            assert entry["reason"] and entry["reason"] != "void"
            assert entry["winner"] in ("a", "b")
    for i, result in enumerate(seeded_run.results):
        assert seeded_run.summary["rounds"][i]["winner"] == result.winner
        assert seeded_run.summary["rounds"][i]["reason"] == result.reason


def test_void_reround_end_to_end_summary_and_final_attempt_sidecar(monkeypatch, tmp_path):
    """Gap K2: a void first attempt -> attempts 2, round_seed base+100000, round_seed_base base, sidecar of the final attempt."""
    import dataclasses

    import compare_agents

    seed = 3
    base = _independent_round_seeds(seed, 1)[0]
    real_run_round = tool.run_round
    calls = []

    def void_first(cfg, a, b, seed=None, csv_path=None, acmi_path=None):
        calls.append(seed)
        result = real_run_round(cfg, a, b, seed=seed, csv_path=csv_path, acmi_path=acmi_path)  # writes the CSV
        return dataclasses.replace(result, reason="void") if len(calls) == 1 else result

    monkeypatch.setattr(tool, "run_round", void_first)
    out = tmp_path / "void"
    rc = tool.main(ARGS + ["--rounds", "1", "--seed", str(seed), "--out", str(out)])
    assert rc == 0
    assert calls == [base, base + 100_000]
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert r["attempts"] == 2
    assert r["round_seed"] == base + 100_000
    assert r["round_seed_base"] == base
    assert summary["round_seeds_base"] == [base] and summary["round_seeds_used"] == [base + 100_000]
    assert r["reason"] != "void" and r["winner"] in ("a", "b")
    on_disk = json.loads((out / "round_0.json").read_text(encoding="utf-8"))
    assert (r["winner"], r["reason"]) == (on_disk["winner"], on_disk["reason"])
    assert r["aligned"] is True and r["records"] == r["csv_rows"] == r["rms_tick_count"] == 300

    # the files on disk belong to the final attempt (seed base + 100000), not to the voided first one
    ns = tool.build_arg_parser().parse_args(ARGS + ["--rounds", "1", "--out", "unused"])
    cfg = build_config(ns)
    final_csv = (out / "round_0.csv").read_bytes()
    _plain_round(cfg, base + 100_000, tmp_path / "final.csv")
    _plain_round(cfg, base, tmp_path / "first.csv")
    assert final_csv == (tmp_path / "final.csv").read_bytes()
    assert final_csv != (tmp_path / "first.csv").read_bytes()
    a = compare_agents.build_agent(tool.shadow_spec("bfm_v1"))
    run_round(cfg, a, compare_agents.build_agent("straight"), seed=base + 100_000)
    assert _parse_sidecar(out / "shadow_round_0.csv") == a._core._state["rms_buffer"]


def test_sidecar_uses_lf_line_endings_only(export_run):
    """Gap K3: the sidecar bytes contain no carriage return and end with exactly one LF."""
    for i in range(2):
        data = (export_run.out / f"shadow_round_{i}.csv").read_bytes()
        assert data and b"\r" not in data
        assert data.endswith(b"\n") and not data.endswith(b"\n\n")
        assert data.count(b"\n") == len(_read_csv(export_run.out / f"shadow_round_{i}.csv")[1]) + 1


def test_failure_on_last_tick_with_coinciding_counts_is_not_aligned(monkeypatch, tmp_path):
    """Gap K4: shadow fails on the last tick -> records == CSV rows == rms_tick_count but aligned False, exit 1."""
    real_advance = rm._advance

    def fail_on_tick_60(state, obs, cfg):
        if state["rms_tick_count"] >= 59:
            state["rms_tick_count"] += 1  # same order as the real _advance: tick first, then the failure
            raise RuntimeError("last tick boom")
        real_advance(state, obs, cfg)

    monkeypatch.setattr(rm, "_advance", fail_on_tick_60)
    out = tmp_path / "last"
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert r["records"] == r["csv_rows"] == r["rms_tick_count"] == 60  # the three counts coincide ...
    assert r["rms_ok"] is False and "last tick boom" in r["rms_error"]
    assert r["aligned"] is False  # ... yet the round is not aligned
    assert summary["all_aligned"] is False
    assert rc == 1
    parsed = _parse_sidecar(out / "shadow_round_0.csv")
    assert [p["tick"] for p in parsed] == list(range(1, 61))
    assert all(p["shadow_ok"] for p in parsed[:59]) and parsed[-1]["shadow_ok"] is False


def test_failure_escaping_shadow_step_is_caught_by_act_guard_only(monkeypatch, tmp_path):
    """Gap K5: an exception escaping shadow_step is caught by the guard in act(): rms_ok/rms_error only, no failure row."""
    real_step = rm.shadow_step
    calls = []

    def raise_from_call_21(state, obs, cfg):
        calls.append(1)
        if len(calls) > 20:
            raise RuntimeError("outer boom")
        real_step(state, obs, cfg)

    monkeypatch.setattr(rm, "shadow_step", raise_from_call_21)
    out = tmp_path / "outer"
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(out)])
    assert rc == 1
    assert len(calls) == 21  # the shadow is off after the escaped exception: no further call
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert r["rms_ok"] is False and r["rms_error"] == "RuntimeError: outer boom"
    assert r["rms_tick_count"] == 20  # as left by the core
    assert r["records"] == 20 and r["csv_rows"] == 60
    assert r["aligned"] is False and summary["all_aligned"] is False
    parsed = _parse_sidecar(out / "shadow_round_0.csv")
    assert [p["tick"] for p in parsed] == list(range(1, 21))
    assert all(p["shadow_ok"] is True and p["shadow_error"] is None for p in parsed)  # no failure row
    # the live path is untouched by the escaped exception
    ns = tool.build_arg_parser().parse_args(SHORT_ARGS + ["--rounds", "1", "--out", "unused"])
    _plain_round(build_config(ns), _independent_round_seeds(0, 1)[0], tmp_path / "plain.csv")
    assert (out / "round_0.csv").read_bytes() == (tmp_path / "plain.csv").read_bytes()


def test_sidecar_ok_rows_contain_only_finite_numbers(export_run):
    """Gap K6: in a normal run every shadow_ok True row has finite floats only (no nan/inf, no empty numeric cell)."""
    text_cols = ("shadow_ok", "shadow_error")
    n_ok_rows = 0
    for i in range(2):
        header, rows = _read_csv(export_run.out / f"shadow_round_{i}.csv")
        for row in rows:
            cell = dict(zip(header, row))
            if cell["shadow_ok"] != "True":
                continue
            n_ok_rows += 1
            for col in header:
                if col in text_cols:
                    continue
                assert cell[col].strip().lower() not in ("", "nan", "inf", "-inf", "+inf", "infinity"), (col, cell[col])
                assert math.isfinite(float(cell[col])), (col, cell[col])
    assert n_ok_rows == 600


@pytest.mark.parametrize("override, fragment", [
    ("rms_pred_horizon_s=inf", "rms_pred_horizon_s must be finite"),
    ("rms_pred_horizon_s=nan", "rms_pred_horizon_s must be finite"),
    ("rms_blend_far_m=inf", "both finite"),
    ("rms_blend_near_m=nan", "both finite"),
])
def test_nonfinite_shadow_config_gives_failure_row_without_nonfinite_cells(tmp_path, override, fragment):
    """Gap K6: a non-finite shadow config makes tick 1 a failure row (exit 1); no nan/inf cell is ever written."""
    out = tmp_path / "nf"
    rc = tool.main(["--agent", f"bfm_v1:{override}", "--opponent", "straight", "--init-dist", "3000",
                    "--round-seconds", "1", "--rounds", "1", "--out", str(out)])
    assert rc == 1
    r = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))["rounds"][0]
    assert r["rms_ok"] is False and fragment in r["rms_error"] and r["rms_error"].startswith("ValueError: ")
    assert r["records"] == 1 and r["rms_tick_count"] == 1 and r["csv_rows"] == 60 and r["aligned"] is False
    header, rows = _read_csv(out / "shadow_round_0.csv")
    assert header == EXPECTED_HEADER and len(rows) == 1
    cell = dict(zip(header, rows[0]))
    assert cell["tick"] == "1" and cell["shadow_ok"] == "False" and fragment in cell["shadow_error"]
    for col in header:
        if col not in ("tick", "t_s", "shadow_ok", "shadow_error"):
            assert cell[col] == ""  # nothing numeric, in particular no nan / inf


# --------------------------------------------------------------------------
# Hardening round 2 (gaps K7..K9)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rounds", ["0", "-1"])
def test_rounds_below_one_return_two_and_create_nothing(tmp_path, capsys, rounds):
    """Gap K7: --rounds 0 and --rounds -1 -> exit 2, '--rounds must be >= 1' on stderr, the --out directory is not created."""
    out = tmp_path / "never"
    rc = tool.main(SHORT_ARGS + ["--rounds", rounds, "--out", str(out)])
    assert rc == 2
    assert "--rounds must be >= 1" in capsys.readouterr().err
    assert not out.exists()


def _valid_record() -> dict:
    """A record whose every field is valid: floats, 3-tuples, an int tick, shadow_ok True."""
    rec = {key: 1.0 for key in rm.RECORD_KEYS}
    rec.update({key: (1.0, 2.0, 3.0) for key in VECTOR_KEYS})
    rec.update({"tick": 1, "shadow_ok": True, "shadow_error": None})
    return rec


@pytest.mark.parametrize("length", [2, 4])
@pytest.mark.parametrize("key", VECTOR_KEYS)
def test_record_to_row_rejects_vector_fields_that_are_not_3_tuples(key, length):
    """Gap K8: a vector field of an otherwise valid record that is a 2- or 4-tuple -> ValueError naming the key, never a short or long row."""
    rec = _valid_record()
    assert len(tool.record_to_row(rec)) == len(EXPECTED_HEADER)  # valid as it stands
    rec[key] = (1.0,) * length
    with pytest.raises(ValueError, match=key):
        tool.record_to_row(rec)


def test_out_below_a_regular_file_returns_two_with_an_error_line_and_no_traceback(tmp_path, capsys):
    """Gap K9(a): --out below an existing regular file -> exit 2, '[export_rms] error:' on stderr, no traceback, the file untouched."""
    blocker = tmp_path / "file.txt"
    blocker.write_text("not a directory", encoding="utf-8")
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(blocker / "sub")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "[export_rms] error:" in err and "Traceback" not in err
    assert blocker.read_text(encoding="utf-8") == "not a directory"


@pytest.mark.parametrize("exc_type, message", [(OSError, "disk gone"), (RuntimeError, "no shadow"), (ValueError, "bad spec")])
def test_handled_export_errors_return_two_with_an_error_line(monkeypatch, tmp_path, capsys, exc_type, message):
    """Gap K9(b): run_export raising OSError / RuntimeError / ValueError -> exit 2 and '[export_rms] error: <message>' on stderr, no traceback."""

    def failing_export(args):
        raise exc_type(message)

    monkeypatch.setattr(tool, "run_export", failing_export)
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 2
    assert f"[export_rms] error: {message}" in err and "Traceback" not in err


def test_unexpected_export_error_returns_two_and_keeps_the_traceback(monkeypatch, tmp_path, capsys):
    """Gap K9(c): run_export raising an unexpected type -> exit 2 (1 is reserved for shadow problems) and the traceback on stderr."""

    def failing_export(args):
        raise TypeError("boom")

    monkeypatch.setattr(tool, "run_export", failing_export)
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Traceback" in err and "TypeError: boom" in err


# --------------------------------------------------------------------------
# Hardening round 3 (gaps K10..K15)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("delta", [1, -1], ids=["one_more", "one_less"])
def test_tick_count_off_by_one_with_equal_record_and_row_counts_is_not_aligned(monkeypatch, tmp_path, delta):
    """Gap K10: rms_ok True and records == CSV rows, but the core's rms_tick_count one higher or one lower -> the summary reports that tick count as read, aligned False, exit 1."""
    real_read = tool.read_shadow_state

    def shifted_tick_count(core):
        buffer, ok, err, count = real_read(core)
        return buffer, ok, err, count + delta

    monkeypatch.setattr(tool, "read_shadow_state", shifted_tick_count)
    out = tmp_path / "tick"
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert r["rms_ok"] is True and r["records"] == r["csv_rows"] and r["records"] > 1
    assert r["rms_tick_count"] == r["records"] + delta  # the core's own counter, not a number derived from the files
    assert r["aligned"] is False and summary["all_aligned"] is False
    assert rc == 1


def test_every_round_gets_the_same_two_agent_objects(monkeypatch, tmp_path):
    """Gap K11: like run_match, the tool builds each side once and hands the same two objects to every round (reset() does the rest); neither is rebuilt between rounds."""
    real_run_round = tool.run_round
    seen = []

    def spy(cfg, agent_a, agent_b, **kwargs):
        seen.append((agent_a, agent_b))  # the objects, not id(): a rebuilt agent could reuse a freed id
        return real_run_round(cfg, agent_a, agent_b, **kwargs)

    monkeypatch.setattr(tool, "run_round", spy)
    rc = tool.main(SHORT_ARGS + ["--rounds", "3", "--out", str(tmp_path / "reuse")])
    assert rc == 0
    assert len(seen) >= 3  # more than 3 only if a round came out void and was re-rolled
    for agent_a, agent_b in seen[1:]:
        assert agent_a is seen[0][0] and agent_b is seen[0][1]


@pytest.mark.parametrize("n_rounds", [-1, -5])
def test_round_seeds_refuses_a_negative_count_without_reaching_numpy(monkeypatch, n_rounds):
    """Gap K12: round_seeds(seed, n < 0) -> ValueError naming n_rounds before SeedSequence.spawn is reached (numpy 1.26 does not reject a negative count: spawn(-1) allocates without bound); 0 and positive counts are unchanged."""
    expected = _independent_round_seeds(SEED_K1, 3)  # derived before the stand-in below is installed
    real_seed_sequence = np.random.SeedSequence
    spawn_counts = []

    class GuardedSeedSequence:
        """Stand-in that records every spawn() count and never lets a negative one through to numpy."""

        def __init__(self, seed):
            self._real = real_seed_sequence(seed)

        def spawn(self, n):
            spawn_counts.append(n)
            if n < 0:
                raise AssertionError(f"SeedSequence.spawn({n}) was reached")
            return self._real.spawn(n)

    monkeypatch.setattr(np.random, "SeedSequence", GuardedSeedSequence)
    # A positive count first: unless the stand-in sees it, the negative call below would not be safe to make.
    assert tool.round_seeds(SEED_K1, 3) == expected
    assert spawn_counts == [3]
    with pytest.raises(ValueError, match="n_rounds must be >= 0"):
        tool.round_seeds(0, n_rounds)
    assert spawn_counts == [3]  # the negative count never reached spawn()
    assert tool.round_seeds(SEED_K1, 0) == []


@pytest.mark.parametrize("delta", [1, -1], ids=["one_more", "one_less"])
def test_csv_row_count_off_by_one_with_equal_record_and_tick_counts_is_not_aligned(monkeypatch, tmp_path, delta):
    """Gap K13: rms_ok True and records == rms_tick_count, but the arena CSV one row longer or one row shorter -> the summary reports that row count, aligned False, exit 1 (K10 moves the tick count, this one the row count)."""
    real_count = tool.count_csv_rows
    monkeypatch.setattr(tool, "count_csv_rows", lambda path: real_count(path) + delta)
    out = tmp_path / "rows"
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert r["rms_ok"] is True and r["records"] == r["rms_tick_count"] and r["records"] > 1
    assert r["csv_rows"] == r["records"] + delta  # the stand-in is what the tool consulted
    assert r["aligned"] is False and summary["all_aligned"] is False
    assert rc == 1


@pytest.mark.parametrize("bad_round", [0, 1], ids=["first_round_bad", "last_round_bad"])
def test_one_misaligned_round_among_two_gives_exit_one(monkeypatch, tmp_path, bad_round):
    """Gap K14: two rounds, exactly one of them misaligned (first or last) -> that round alone reports aligned False, all_aligned is False, exit 1: one bad round is enough, wherever it is."""
    real_count = tool.count_csv_rows
    calls = []

    def one_round_off(path):
        calls.append(path)
        return real_count(path) + (1 if len(calls) - 1 == bad_round else 0)

    monkeypatch.setattr(tool, "count_csv_rows", one_round_off)
    out = tmp_path / "two"
    rc = tool.main(SHORT_ARGS + ["--rounds", "2", "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    assert len(calls) == 2  # one row count per round
    assert [r["rms_ok"] for r in summary["rounds"]] == [True, True]
    assert [r["aligned"] for r in summary["rounds"]] == [bad_round != 0, bad_round != 1]
    assert summary["all_aligned"] is False
    assert rc == 1


def test_one_record_too_many_is_not_aligned(monkeypatch, tmp_path):
    """Gap K15: rms_ok True and CSV rows == rms_tick_count, but one record more than rows (a buffer that was not cleared, say) -> aligned False, exit 1. test_misaligned_counts_give_exit_one has one record fewer."""
    real_read = tool.read_shadow_state

    def one_more(core):
        buffer, ok, err, count = real_read(core)
        return list(buffer) + [buffer[-1]], ok, err, count

    monkeypatch.setattr(tool, "read_shadow_state", one_more)
    out = tmp_path / "more"
    rc = tool.main(SHORT_ARGS + ["--rounds", "1", "--out", str(out)])
    summary = json.loads((out / "shadow_summary.json").read_text(encoding="utf-8"))
    r = summary["rounds"][0]
    assert r["rms_ok"] is True and r["csv_rows"] == r["rms_tick_count"] and r["csv_rows"] > 1
    assert r["records"] == r["csv_rows"] + 1
    assert r["aligned"] is False and summary["all_aligned"] is False
    assert rc == 1
