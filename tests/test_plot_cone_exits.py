"""Smoke test for tools/plot_cone_exits.py: builds a short synthetic run (a
few dozen ticks, one round, one cone exit) plus a matching exits.csv, runs
the CLI end to end, and checks it produces the expected PNGs and index.csv.
Loaded via importlib.util, same technique tests/test_eval_gate_cli.py uses
(tools/ has no __init__.py).

Not a check of numeric correctness (that lives in tools/analyze_cone_exit.py
and docs/cone-exit-analysis.md) -- this fixture's az/el geometry is
synthetic and is not expected to line up with its own hand-picked ta_a_deg
column; see plot_cone_exits.py's own module docstring for the (real, ~0.07
deg) mismatch between recomputed az/el and the referee's TA.

Also covers the deterministic stratified-sampling helpers
(_stratified_alloc/_equidistant_indices) directly with plain dict/list
inputs, since those are the trickiest non-plotting logic in the module.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel_path: str):
    module_path = _PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


plot_cone_exits = _load("plot_cone_exits_under_test", "tools/plot_cone_exits.py")

_HEADER = [
    "tick", "t",
    "a_own_lat_deg", "a_own_lon_deg", "a_own_alt_ft",
    "a_own_roll_deg", "a_own_pitch_deg", "a_own_yaw_deg",
    "a_own_vn_fps", "a_own_ve_fps", "a_own_vd_fps",
    "a_own_p_radps", "a_own_q_radps", "a_own_r_radps",
    "a_own_vc_fps", "a_own_vt_fps", "a_own_g_acc",
    "a_own_u_fps", "a_own_v_fps", "a_own_w_fps",
    "a_own_alpha_deg", "a_own_beta_deg",
    "a_enemy_lat_deg", "a_enemy_lon_deg", "a_enemy_alt_ft",
    "a_enemy_vn_fps", "a_enemy_ve_fps", "a_enemy_vd_fps",
    "b_own_lat_deg", "b_own_lon_deg", "b_own_alt_ft",
    "b_own_roll_deg", "b_own_pitch_deg", "b_own_yaw_deg",
    "b_own_vn_fps", "b_own_ve_fps", "b_own_vd_fps",
    "b_own_p_radps", "b_own_q_radps", "b_own_r_radps",
    "b_own_vc_fps", "b_own_vt_fps", "b_own_g_acc",
    "b_own_u_fps", "b_own_v_fps", "b_own_w_fps",
    "b_own_alpha_deg", "b_own_beta_deg",
    "b_enemy_lat_deg", "b_enemy_lon_deg", "b_enemy_alt_ft",
    "b_enemy_vn_fps", "b_enemy_ve_fps", "b_enemy_vd_fps",
    "a_aileron", "a_elevator", "a_rudder", "a_throttle",
    "b_aileron", "b_elevator", "b_rudder", "b_throttle",
    "distance_m", "ta_a_deg", "aa_a_deg", "ta_b_deg", "aa_b_deg",
    "df", "p_a", "p_b", "t_att_a_s", "t_att_b_s", "t_g_a_s", "t_g_b_s",
    "mode_a", "mode_b",
]

_N_TICKS = 40
_EXIT_IDX = 20  # 0-based row index into the round CSV -> exits.csv "tick"


def _offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
    dlat = north_m / 111320.0
    dlon = east_m / (111320.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def _make_round_rows() -> List[Dict[str, str]]:
    own_lat, own_lon, own_alt_ft = 25.0, 121.0, 10000.0
    rows = []
    for j in range(_N_TICKS):
        # Enemy sweeps laterally past the nose (az drifts well past +/-3 deg,
        # exercising the plots' auto-expanding axis limits) at a roughly
        # constant ~500 m range.
        east_m = -40.0 + 2.0 * j
        enemy_lat, enemy_lon = _offset_latlon(own_lat, own_lon, north_m=500.0, east_m=east_m)
        in_cone = j < _EXIT_IDX
        row = {k: "0" for k in _HEADER}
        row.update({
            "tick": str(j + 1),
            "t": f"{(j + 1) / 60.0:.6f}",
            "a_own_lat_deg": f"{own_lat:.8f}",
            "a_own_lon_deg": f"{own_lon:.8f}",
            "a_own_alt_ft": f"{own_alt_ft:.3f}",
            "a_own_roll_deg": f"{5.0 * math.sin(j / 5.0):.4f}",
            "a_own_pitch_deg": "0.0",
            "a_own_yaw_deg": "0.0",
            "a_own_vn_fps": "500.0",
            "a_own_ve_fps": "0.0",
            "a_own_vd_fps": "0.0",
            "a_own_p_radps": f"{0.01 * math.sin(j / 4.0):.6f}",
            "a_own_q_radps": f"{(0.05 if j < _EXIT_IDX else -0.02):.6f}",
            "a_own_r_radps": "0.0",
            "a_own_vc_fps": "500.0",
            "a_own_vt_fps": "500.0",
            "a_own_g_acc": f"{1.5 + 0.3 * math.sin(j / 3.0):.4f}",
            "a_own_u_fps": "500.0",
            "a_own_v_fps": "0.0",
            "a_own_w_fps": "0.0",
            "a_own_alpha_deg": "2.0",
            "a_own_beta_deg": "0.0",
            "a_enemy_lat_deg": f"{enemy_lat:.8f}",
            "a_enemy_lon_deg": f"{enemy_lon:.8f}",
            "a_enemy_alt_ft": f"{own_alt_ft + 50.0 - 2.0 * j:.3f}",
            "a_enemy_vn_fps": "-500.0",
            "a_enemy_ve_fps": "0.0",
            "a_enemy_vd_fps": "0.0",
            "b_own_g_acc": f"{1.0 + 0.1 * (j % 5)}",
            "a_aileron": f"{0.2 * math.sin(j / 3.0):.4f}",
            "a_elevator": f"{(-0.3 if j < _EXIT_IDX else -0.1):.4f}",
            "a_rudder": "0.0",
            "a_throttle": "0.7",
            "distance_m": "500.0",
            "ta_a_deg": f"{(0.5 if in_cone else 2.0):.4f}",
            "aa_a_deg": "90.0",
            "ta_b_deg": "90.0",
            "aa_b_deg": "90.0",
            "mode_a": "coarse" if j < _EXIT_IDX else "fine",
            "mode_b": "",
        })
        rows.append(row)
    return rows


def _write_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "eg-fake-2026-09-29"
    cell_dir = run_dir / "candidate" / "safe_official_sac_3000ft"
    cell_dir.mkdir(parents=True)
    rows = _make_round_rows()
    with open(cell_dir / "round_0.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_HEADER)
        w.writeheader()
        w.writerows(rows)
    (run_dir / "summary.json").write_text(
        json.dumps({"meta": {"candidate_spec": "bfm_v1"}}), encoding="utf-8"
    )
    return run_dir


def _write_exits_csv(tmp_path: Path, run_dir: Path) -> Path:
    exits_path = tmp_path / "exits.csv"
    fields = ["run", "cell", "round", "tick", "primary", "killed_round", "crossed"]
    rows = [
        {
            "run": str(run_dir), "cell": "safe_official_sac_3000ft", "round": "round_0",
            "tick": str(_EXIT_IDX), "primary": "crossed_through_center",
            "killed_round": "False", "crossed": "True",
        },
        {
            "run": str(run_dir), "cell": "safe_official_sac_3000ft", "round": "round_0",
            "tick": str(_EXIT_IDX), "primary": "lateral_drift_no_osc",
            "killed_round": "False", "crossed": "False",
        },
    ]
    with open(exits_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return exits_path


def test_cli_end_to_end_produces_pngs_and_index(tmp_path: Path):
    run_dir = _write_run(tmp_path)
    exits_path = _write_exits_csv(tmp_path, run_dir)
    out_dir = tmp_path / "plots"

    rc = plot_cone_exits.main(["--exits", str(exits_path), "--out", str(out_dir)])
    assert rc == 0

    index_path = out_dir / "index.csv"
    assert index_path.exists()
    with open(index_path, newline="") as fh:
        index_rows = list(csv.DictReader(fh))
    assert len(index_rows) == 2  # both non-kill exits fit under the default --max 12

    pngs = sorted(out_dir.glob("*.png"))
    # 2 single-exit plots + overview_az_el.png + overview_rates.png
    assert len(pngs) == 4
    for r in index_rows:
        png_path = out_dir / r["filename"]
        assert png_path.exists()
        assert png_path.stat().st_size > 0

    assert (out_dir / "overview_az_el.png").stat().st_size > 0
    assert (out_dir / "overview_rates.png").stat().st_size > 0


def test_cli_all_flag_plots_every_exit(tmp_path: Path):
    run_dir = _write_run(tmp_path)
    exits_path = _write_exits_csv(tmp_path, run_dir)
    out_dir = tmp_path / "plots_all"

    rc = plot_cone_exits.main(["--exits", str(exits_path), "--out", str(out_dir), "--all"])
    assert rc == 0
    with open(out_dir / "index.csv", newline="") as fh:
        index_rows = list(csv.DictReader(fh))
    assert len(index_rows) == 2


def test_cli_max_flag_caps_selection(tmp_path: Path):
    run_dir = _write_run(tmp_path)
    exits_path = _write_exits_csv(tmp_path, run_dir)
    out_dir = tmp_path / "plots_max1"

    rc = plot_cone_exits.main(["--exits", str(exits_path), "--out", str(out_dir), "--max", "1"])
    assert rc == 0
    with open(out_dir / "index.csv", newline="") as fh:
        index_rows = list(csv.DictReader(fh))
    # 2 categories, budget 1 -> the larger (tied here, alphabetical) category wins
    assert len(index_rows) == 1


# ---------------------------------------------------------------------------
# deterministic stratified-sampling helpers, exercised directly
# ---------------------------------------------------------------------------


def test_stratified_alloc_matches_hand_computed_gloop2_distribution():
    # docs/cone-exit-analysis.md's 2026-09-28 gloop2 non-kill exit counts by
    # primary class; hand-verified largest-remainder allocation for max=12.
    counts = {
        "crossed_through_center": 55, "lateral_drift_no_osc": 26, "target_below_nose": 13,
        "aileron_chatter": 10, "vertical_above_other": 8, "g_starvation": 4,
    }
    alloc = plot_cone_exits._stratified_alloc(counts, 12)
    assert sum(alloc.values()) == 12
    assert all(v >= 1 for v in alloc.values())
    assert all(alloc[c] <= counts[c] for c in counts)
    assert alloc == {
        "crossed_through_center": 4, "lateral_drift_no_osc": 2, "target_below_nose": 2,
        "aileron_chatter": 2, "vertical_above_other": 1, "g_starvation": 1,
    }


def test_stratified_alloc_deterministic_and_repeatable():
    counts = {"a": 5, "b": 5, "c": 5}
    a1 = plot_cone_exits._stratified_alloc(counts, 7)
    a2 = plot_cone_exits._stratified_alloc(counts, 7)
    assert a1 == a2
    assert sum(a1.values()) == 7
    assert all(v <= counts[c] for c, v in a1.items())


def test_stratified_alloc_total_exceeds_grand_total_returns_all():
    counts = {"a": 2, "b": 3}
    assert plot_cone_exits._stratified_alloc(counts, 100) == counts


def test_stratified_alloc_total_below_n_cats_picks_largest_first():
    counts = {"small": 2, "big": 20, "medium": 8}
    alloc = plot_cone_exits._stratified_alloc(counts, 2)
    assert sum(alloc.values()) == 2
    assert alloc == {"big": 1, "medium": 1, "small": 0}


def test_equidistant_indices_endpoints_and_uniqueness():
    idxs = plot_cone_exits._equidistant_indices(55, 4)
    assert idxs[0] == 0
    assert idxs[-1] == 54
    assert len(idxs) == 4
    assert idxs == sorted(set(idxs))


def test_equidistant_indices_k_ge_n_returns_all():
    assert plot_cone_exits._equidistant_indices(5, 10) == [0, 1, 2, 3, 4]


def test_equidistant_indices_k_one_returns_middle():
    assert plot_cone_exits._equidistant_indices(9, 1) == [4]
