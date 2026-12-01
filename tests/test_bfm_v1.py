"""BfmV1Agent scaffold tests (docs/bfm-v1-diagnosis.md §4 / docs/bfm-v1-
scaffold.md): equivalence with BfmV0Agent when every switch is False, each
switch's hook actually wired up (raises NotImplementedError by name), the
reset()-only-state regression, the CSV mode_a/mode_b columns, and
tools/eval_gate.py's pure gate/adopt decision function.

No hook logic is implemented anywhere in arena/agents/bfm_v1.py -- every
test below either exercises the default (all-False) path, which must match
bfm_v0.py bit-for-bit, or asserts that turning a switch on reaches its hook
and raises (proving the interception point is wired, not that it does
anything -- the actual control law is out of scope, see bfm_v1.py's module
docstring).
"""
from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from arena import geometry as geo
from arena.agents.bfm_v0 import BfmV0Agent
from arena.agents.bfm_v1 import BfmV1Agent, BfmV1Config, _BfmV1Core, compute_geometry
from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.match import run_round

FT2M = geo.FT2M
FPS_PER_KT = 1.68781
_OWN_LAT, _OWN_LON = 23.0, 121.0


def _make_geom_obs(bearing_deg: float, elev_deg: float, dist_m: float, own_alt_m: float = 5000.0) -> np.ndarray:
    """Same construction as tests/test_bfm_v0.py's helper: own aircraft
    level, wings-level, heading north, enemy placed at a compass
    bearing/elevation/slant-range, stationary (zero velocity) so the
    merge-break rule never fires (time_to_cpa_s stays -1.0 with zero
    relative speed) -- every non-merge-break code path in act() is reached
    with this obs shape."""
    horiz_m = dist_m * math.cos(math.radians(elev_deg))
    dz_m = dist_m * math.sin(math.radians(elev_deg))
    lat, lon = geo.offset_latlon_deg(_OWN_LAT, _OWN_LON, bearing_deg, horiz_m)
    enemy_alt_m = own_alt_m + dz_m

    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1], obs[2] = _OWN_LAT, _OWN_LON, own_alt_m / FT2M
    obs[3], obs[4], obs[5] = 0.0, 0.0, 0.0
    obs[6] = 340.0 * FPS_PER_KT
    obs[12] = 340.0 * FPS_PER_KT
    obs[14] = 1.0
    obs[20], obs[21], obs[22] = lat, lon, enemy_alt_m / FT2M
    return obs


# --- equivalence: BfmV1Agent (defaults) must match BfmV0Agent bit-for-bit ---


def _csv_rows(path: Path) -> list:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_equivalence_default_config_matches_bfm_v0_bit_for_bit(tmp_path):
    """The single most important test in this file: with every BfmV1Config
    switch at its default (False), BfmV1Agent vs straight must produce the
    exact same per-tick CSV as BfmV0Agent vs straight, same seed -- every
    column except mode_a/mode_b (which only BfmV1Agent populates)."""
    cfg = ArenaConfig(init_dist_ft=3000.0, round_seconds=30.0)
    csv_v0 = tmp_path / "v0.csv"
    csv_v1 = tmp_path / "v1.csv"

    result_v0 = run_round(cfg, BfmV0Agent(), StraightAgent(), seed=0, csv_path=csv_v0)
    result_v1 = run_round(cfg, BfmV1Agent(), StraightAgent(), seed=0, csv_path=csv_v1)

    assert result_v0.reason == result_v1.reason
    assert result_v0.scores["a"].s_total == result_v1.scores["a"].s_total

    rows_v0 = _csv_rows(csv_v0)
    rows_v1 = _csv_rows(csv_v1)
    assert len(rows_v0) == len(rows_v1) > 1

    # Trailing columns, in order: mode_a, mode_b, a_event, b_event (see
    # arena/logging.py CsvWriter -- a_event/b_event were appended after
    # mode_a/mode_b, docs/event-slicer.md, so the "only the trailing
    # diagnostics columns may differ" slice grew from -2 to -4).
    header_v0, header_v1 = rows_v0[0], rows_v1[0]
    assert header_v0[:-4] == header_v1[:-4], "only the trailing mode_a/mode_b/a_event/b_event columns may differ"
    assert header_v0[-4:] == ["mode_a", "mode_b", "a_event", "b_event"]
    assert header_v1[-4:] == ["mode_a", "mode_b", "a_event", "b_event"]

    for i, (row_v0, row_v1) in enumerate(zip(rows_v0[1:], rows_v1[1:])):
        assert row_v0[:-4] == row_v1[:-4], f"row {i} differs outside mode_a/mode_b/a_event/b_event"

    # bfm_v0 never exposes .mode -> its own mode_a column must be blank
    # every tick; bfm_v1's must be non-blank (it always sets self.mode).
    assert all(row[-4] == "" for row in rows_v0[1:])
    assert all(row[-4] != "" for row in rows_v1[1:])
    # straight (side b, both CSVs) never exposes .stats/.mode.
    assert all(row[-3] == "" for row in rows_v0[1:])
    assert all(row[-3] == "" for row in rows_v1[1:])
    # Neither BfmV0Agent, BfmV1Agent, nor StraightAgent exposes .event ->
    # a_event/b_event must be blank every tick on both sides, both CSVs.
    assert all(row[-2] == "" for row in rows_v0[1:])
    assert all(row[-2] == "" for row in rows_v1[1:])
    assert all(row[-1] == "" for row in rows_v0[1:])
    assert all(row[-1] == "" for row in rows_v1[1:])


def test_equivalence_act_direct_matches_v0_core_on_synthetic_geometry():
    """Narrower, non-simulator equivalence check: _BfmV1Core (default
    config) vs bfm_v0's _BfmV0Core, called directly on several synthetic
    geometries covering fine/coarse and the lag_range_m/altitude branches."""
    from arena.agents.bfm_v0 import _BfmV0Core

    core_v0 = _BfmV0Core()
    core_v1 = _BfmV1Core()
    core_v1.reset(0, None)

    cases = [
        dict(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0),
        dict(bearing_deg=90.0, elev_deg=0.0, dist_m=1000.0),
        dict(bearing_deg=0.0, elev_deg=30.0, dist_m=1000.0),
        dict(bearing_deg=15.0, elev_deg=5.0, dist_m=120.0),  # inside lag_range_m
        dict(bearing_deg=1.0, elev_deg=0.5, dist_m=2000.0),  # fine track
        dict(bearing_deg=45.0, elev_deg=10.0, dist_m=600.0, own_alt_m=800.0),  # alt_no_dive/alt_hard_climb
    ]
    for kwargs in cases:
        obs = _make_geom_obs(**kwargs)
        a0 = core_v0.act(obs)
        a1 = core_v1.act(obs)
        assert np.array_equal(a0, a1), f"mismatch for {kwargs}: v0={a0} v1={a1}"


# --- every switch is implemented (g_loop_v1 was the last, 2026-09-28) ---


_IMPLEMENTED_SWITCHES = ("far_throttle_v1", "g_loop_v1", "g_loop_v2", "g_loop_v3", "coarse_lead_v1", "merge_lag_v1", "use_rudder")


def test_use_rudder_also_raises_inside_merge_break_branch():
    """rudder is the one switch that must be consulted even in the
    merge-break early-return branch (module docstring: "獨立於" every other
    switch). Build a closing, near-head-on geometry so time_to_cpa_s/
    predicted_miss_m trip the merge-break condition."""
    cfg = BfmV1Config(use_rudder=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=200.0)
    obs[6] = 340.0 * FPS_PER_KT  # own closing north
    # enemy closing head-on toward own (large negative vn relative to own)
    obs[23] = -340.0 * FPS_PER_KT
    core.act(obs)
    assert core.mode == "merge_break+rudder_v1"


@pytest.mark.parametrize("switch", _IMPLEMENTED_SWITCHES)
def test_each_implemented_switch_labels_mode_and_returns_valid_action(switch):
    cfg = BfmV1Config(**{switch: True})
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=5.0, dist_m=1500.0)
    obs[19] = 2.0  # sideslip, so the rudder hook has something to act on
    action = core.act(obs)
    label = "rudder_v1" if switch == "use_rudder" else switch
    assert label in core.mode
    assert np.all(np.abs(action[:3]) <= 1.0) and 0.0 <= action[3] <= 1.0
    if switch == "use_rudder":
        assert action[2] < 0.0  # +beta -> rudder opposite (RUDDER_YAW_SIGN = -1)
    if switch == "g_loop_v1":
        # 2026-09-28 user version: q > 0 (nose rising) adds push (ELEVATOR_PULL_SIGN = -1 -> +elevator)
        obs_q = obs.copy()
        obs_q[10] = 0.2
        ref = _BfmV1Core(BfmV1Config())
        ref.reset(0, None)
        core.reset(0, None)
        assert core.act(obs_q)[1] > ref.act(obs_q)[1]
    if switch == "far_throttle_v1":
        # 2026-09-25 user revision: pass-through, identical to the v0 throttle
        ref = _BfmV1Core(BfmV1Config())
        ref.reset(0, None)
        assert action[3] == ref.act(obs)[3]


def test_merge_lag_extend_window_after_merge_break():
    cfg = BfmV1Config(merge_lag_v1=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    core._state["merge_active"] = True  # as left by the merge-break branch
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=5.0, dist_m=1500.0)
    core.act(obs)
    assert core._state["merge_active"] is False
    assert core._state["extend_ticks"] == 119
    assert core.mode.endswith(":extend")
    for _ in range(119):
        core.act(obs)
    assert core._state["extend_ticks"] == 0
    core.act(obs)
    assert not core.mode.endswith(":extend")


def test_merge_break_switch_reaches_its_hook_only_in_merge_break_branch():
    """merge_break_v1 is only consulted in the merge-break early-return
    branch: same head-on geometry as above raises, the coarse
    non-merge-break geometry used by the per-switch test does not."""
    cfg = BfmV1Config(merge_break_v1=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    core.act(_make_geom_obs(bearing_deg=20.0, elev_deg=5.0, dist_m=1500.0))
    assert core.mode == "coarse"
    obs = _make_geom_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=200.0)
    obs[6] = 340.0 * FPS_PER_KT
    obs[23] = -340.0 * FPS_PER_KT
    action = core.act(obs)
    assert core.mode == "merge_break+merge_break_v1"
    assert core._state["merge_active"] is True
    assert np.all(np.abs(action[:3]) <= 1.0) and 0.0 <= action[3] <= 1.0


def test_all_switches_off_never_raises():
    cfg = BfmV1Config()
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    for kwargs in (
        dict(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0),
        dict(bearing_deg=90.0, elev_deg=0.0, dist_m=1000.0),
        dict(bearing_deg=15.0, elev_deg=5.0, dist_m=120.0),
    ):
        obs = _make_geom_obs(**kwargs)
        core.act(obs)  # must not raise


# --- reset() state regression -----------------------------------------------


def test_state_dict_only_created_in_reset_not_init():
    core = _BfmV1Core()
    assert not hasattr(core, "_state"), "_state must not exist before the first reset()"
    core.reset(0, None)
    assert core._state == {"merge_active": False, "merge_side": 1.0, "extend_ticks": 0}
    core._state["merge_active"] = True
    core.reset(0, None)
    assert core._state["merge_active"] is False, "reset() must re-initialize state every round"


def test_reused_instance_second_round_matches_fresh_instance(tmp_path):
    """Regression for the module docstring's "State rule": run the *same*
    BfmV1Agent instance through two rounds back-to-back (run_round calls
    agent.reset() internally each time, same as player_bfm.py's start gate
    calling reset() once per round). Round 2's CSV from the reused instance
    must match a brand-new instance's single-round CSV, byte for byte
    (mode_a/mode_b included this time -- both are BfmV1Agent, so both
    should report identical mode sequences too)."""
    cfg = ArenaConfig(init_dist_ft=6000.0, round_seconds=20.0)

    reused = BfmV1Agent()
    csv_round1 = tmp_path / "reused_round1.csv"
    csv_round2 = tmp_path / "reused_round2.csv"
    run_round(cfg, reused, StraightAgent(), seed=1, csv_path=csv_round1)
    run_round(cfg, reused, StraightAgent(), seed=1, csv_path=csv_round2)

    fresh = BfmV1Agent()
    csv_fresh = tmp_path / "fresh.csv"
    run_round(cfg, fresh, StraightAgent(), seed=1, csv_path=csv_fresh)

    rows_round2 = _csv_rows(csv_round2)
    rows_fresh = _csv_rows(csv_fresh)
    assert rows_round2 == rows_fresh


# --- CSV mode_a/mode_b columns ------------------------------------------------


def test_csv_mode_columns_present_and_bfm_side_nonempty(tmp_path):
    cfg = ArenaConfig(init_dist_ft=3000.0, round_seconds=15.0)
    csv_path = tmp_path / "round.csv"
    run_round(cfg, BfmV1Agent(), StraightAgent(), seed=0, csv_path=csv_path)

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert "mode_a" in reader.fieldnames
        assert "mode_b" in reader.fieldnames
        rows = list(reader)
    assert len(rows) > 1
    assert all(row["mode_a"] != "" for row in rows)
    assert all(row["mode_b"] == "" for row in rows)  # straight has neither .mode nor .stats


def test_csv_mode_a_reports_safety_override_when_wrapper_intervenes():
    """SafetyWrapper's ground-avoidance rule, exercised directly (see
    arena/match.py's _tick_mode) -- a tick where it fires must be labeled
    "safety:ground", taking priority over whatever _BfmV1Core.mode was."""
    from arena.agents.base import InitInfo
    from arena.match import _tick_mode

    agent = BfmV1Agent()
    agent.reset(0, InitInfo(23.0, 121.0, 10000.0, 0.0, 340.0, 60))

    obs = np.zeros(26, dtype=np.float64)
    obs[2] = 300.0 / FT2M  # well below SafetyConfig.floor_m=600
    obs[12] = 340.0 * FPS_PER_KT
    obs[14] = 1.0
    obs[20], obs[21], obs[22] = 23.001, 121.001, 10000.0 / FT2M

    stats_before = dict(agent.stats)
    agent.act(obs)
    mode = _tick_mode(agent, stats_before)
    assert mode == "safety:ground"


# --- tools/eval_gate.py: pure gate/adopt decision, fake data only -----------
# (Loaded via importlib.util, same technique tests/test_compare_agents.py
# uses for tools/compare_agents.py -- tools/ has no __init__.py.)


def _load_eval_gate():
    module_path = Path(__file__).resolve().parent.parent / "tools" / "eval_gate.py"
    spec = importlib.util.spec_from_file_location("eval_gate", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_gate = _load_eval_gate()


def _totals(crash=0, collision=0, max_g=7.0, kill=0):
    return {"crash_rounds": crash, "collision_rounds": collision, "max_abs_g": max_g, "kill_rounds": kill}


def test_eval_gate_adopt_when_gate_passes_and_kill_improves():
    totals = {"candidate": _totals(kill=6, max_g=8.9), "baseline": _totals(kill=4)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_gate(totals)
    assert gate_ok is True
    assert adopt is True
    assert reason == ""
    assert gate_reasons == []


def test_eval_gate_reject_when_candidate_touches_ground():
    totals = {"candidate": _totals(crash=1, kill=10), "baseline": _totals(kill=1)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_gate(totals)
    assert gate_ok is False
    assert adopt is False
    assert "crash_rounds=1" in reason
    assert len(gate_reasons) == 1


def test_eval_gate_reject_when_candidate_collides():
    totals = {"candidate": _totals(collision=2, kill=10), "baseline": _totals(kill=1)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_gate(totals)
    assert gate_ok is False
    assert adopt is False
    assert "collision_rounds=2" in reason


def test_eval_gate_reject_when_candidate_exceeds_g_limit():
    totals = {"candidate": _totals(max_g=9.5, kill=10), "baseline": _totals(kill=1)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_gate(totals)
    assert gate_ok is False
    assert adopt is False
    assert "max|G|=9.50" in reason


def test_eval_gate_reject_when_gate_passes_but_kill_does_not_improve():
    totals = {"candidate": _totals(kill=3), "baseline": _totals(kill=5)}
    gate_ok, adopt, reason, gate_reasons = eval_gate.evaluate_gate(totals)
    assert gate_ok is True
    assert adopt is False
    assert gate_reasons == []
    assert "kill_rounds=3" in reason and "kill_rounds=5" in reason


def test_s3_rudder_positive_yaws_nose_left():
    """directions.RUDDER_YAW_SIGN, re-measured against real JSBSim (same
    method as tests/test_bfm_v0.py::test_s3_*), relative to a zero-rudder
    baseline from the same seed."""
    from arena.agents.directions import RUDDER_YAW_SIGN
    from arena.config import ArenaConfig
    from arena.sim import DualSim

    def run(rudder):
        sim = DualSim(ArenaConfig())
        sim.reset(seed=0)
        f = sim.fdm_a.fdm
        psi0 = f["attitude/psi-deg"]
        for _ in range(60):
            sim.step(np.array([0.0, 0.0, rudder, 0.5]), np.array([0.0, -0.05, 0.0, 0.5]))
        dpsi = ((f["attitude/psi-deg"] - psi0 + 180.0) % 360.0) - 180.0
        return f["velocities/r-rad_sec"], dpsi, f["aero/beta-deg"]

    r0, dpsi0, beta0 = run(0.0)
    r1, dpsi1, beta1 = run(0.5)
    assert dpsi1 - dpsi0 < -0.1, f"rudder +0.5 should yaw nose left, dpsi delta {dpsi1 - dpsi0}"
    assert (r1 - r0 > 0.0) == (RUDDER_YAW_SIGN > 0.0)
    assert beta1 - beta0 > 0.1


def test_g_loop_v2_damps_only_inside_threshold():
    """2026-09-28 user V2: inside g_loop_ta a rising nose (q > 0) adds push;
    at/above g_loop_ta the elevator is bit-identical to g_loop off."""
    ref = _BfmV1Core(BfmV1Config())
    v2 = _BfmV1Core(BfmV1Config(g_loop_v2=True, g_loop_kd=0.3, g_loop_ta=5.0))
    for bearing, inside in ((2.0, True), (20.0, False)):
        obs = _make_geom_obs(bearing_deg=bearing, elev_deg=0.0, dist_m=1500.0)
        obs[10] = 0.2
        ref.reset(0, None)
        v2.reset(0, None)
        a_ref, a_v2 = ref.act(obs), v2.act(obs)
        if inside:
            assert a_v2[1] > a_ref[1]
        else:
            assert a_v2[1] == a_ref[1]


# --- RL 接手點 (docs/rl-spec.md §1/§2) ---------------------------------


def test_rl_tracking_overrides_target_g_and_roll_error_and_skips_roll_track_gate():
    """coarse geometry (off_boresight_actual_deg >= fine_track_deg=3.0):
    roll_kp/roll_kd stay on the real-geometry blend (spec §9-1 default,
    saturated to the coarse value here), aileron uses the injected
    roll_error_deg directly, and roll_track_gate no longer discounts
    target_g when rl_tracking=True (RL-V1 decision 4, 2026-09-30 使用者
    拍板: the cos(roll_error_deg) discount is removed from the RL-supplied
    target_g; rl_tracking=False keeps the old bit-identical behaviour, see
    test_roll_track_gate_still_applies_when_rl_tracking_false below)."""
    from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN  # noqa: F401

    cfg = BfmV1Config(rl_tracking=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=0.0, dist_m=1500.0)
    core.set_rl_action(target_g=3.0, roll_error_deg=10.0)
    action = core.act(obs)

    assert core.mode == "rl_tracking"
    expected_aileron = float(np.clip(AILERON_ROLL_SIGN * cfg.roll_kp * 10.0 - cfg.roll_kd * 0.0, -1.0, 1.0))
    assert action[0] == pytest.approx(expected_aileron)

    # no roll_track_gate multiply: target_g reaches the elevator P control unchanged
    expected_elevator = float(np.clip(cfg.elev_g_kp * (1.0 - 3.0), -1.0, 1.0))
    assert action[1] == pytest.approx(expected_elevator)


def test_roll_track_gate_still_applies_when_rl_tracking_false():
    """rl_tracking=False must keep the exact pre-RL-V1 behaviour: coarse
    geometry still discounts target_g by cos(roll_error_deg) (RL-V1
    decision 4's "關閉時位元相同" requirement, checked directly here in
    addition to the full-round CSV-hash equivalence tests)."""
    cfg = BfmV1Config()
    assert cfg.rl_tracking is False
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=0.0, dist_m=1500.0)
    action = core.act(obs)

    assert core.mode.startswith("coarse")
    g = compute_geometry(obs, cfg, core=None)
    target_g = (
        cfg.g_target_fine_max
        + min(1.0, (g.off_boresight_actual_deg - cfg.fine_track_deg) / (cfg.elev_full_deg - cfg.fine_track_deg))
        * (cfg.g_target_max - cfg.g_target_fine_max)
    )
    roll_track_gate = max(0.0, math.cos(math.radians(g.roll_error_deg)))
    expected_elevator = float(np.clip(cfg.elev_g_kp * (1.0 - target_g * roll_track_gate), -1.0, 1.0))
    assert action[1] == pytest.approx(expected_elevator)


def test_rl_tracking_fine_mode_skips_roll_track_gate():
    """fine geometry (off_boresight_actual_deg < fine_track_deg): the
    roll_track_gate multiply only ever runs inside act()'s ``if not fine``
    block (unchanged from non-RL v1), so a fine-mode RL step must NOT
    discount target_g."""
    cfg = BfmV1Config(rl_tracking=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=1.0, elev_deg=0.0, dist_m=1500.0)
    core.set_rl_action(target_g=2.0, roll_error_deg=5.0)
    action = core.act(obs)

    assert core.mode == "rl_tracking"
    expected_elevator = float(np.clip(cfg.elev_g_kp * (1.0 - 2.0), -1.0, 1.0))
    assert action[1] == pytest.approx(expected_elevator)


def test_rl_tracking_does_not_apply_lag_range_softening():
    """Implementer reading (docs/rl-spec.md §1, not explicit in §9): the
    lag_range_m near-range softening is part of the target_g/roll_error_deg
    segmentation the RL action replaces, so it must not scale the injected
    values down even when g.range_m < cfg.lag_range_m -- and the "+lag_range"
    mode-label suffix (only appended in the non-RL else branch) must not
    appear either."""
    cfg = BfmV1Config(rl_tracking=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    # bearing=60 (not near-head-on) keeps this out of the merge_break branch
    # despite the close range (predicted_miss_m ~86.6 > merge_break_safety_
    # radius_m=50 default) while still being < lag_range_m=150.
    obs = _make_geom_obs(bearing_deg=60.0, elev_deg=0.0, dist_m=100.0)
    core.set_rl_action(target_g=3.0, roll_error_deg=10.0)
    action = core.act(obs)

    assert core.mode == "rl_tracking"  # no "+lag_range" suffix
    # RL-V1 decision 4: roll_track_gate no longer applies under rl_tracking
    expected_elevator = float(np.clip(cfg.elev_g_kp * (1.0 - 3.0), -1.0, 1.0))
    assert action[1] == pytest.approx(expected_elevator)


def test_rl_tracking_raises_without_set_rl_action():
    cfg = BfmV1Config(rl_tracking=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=0.0, dist_m=1500.0)
    with pytest.raises(RuntimeError, match="set_rl_action"):
        core.act(obs)


def test_rl_throttle_independent_of_rl_tracking_and_raises_without_value():
    """rl_throttle is its own switch (spec §2): can be on while rl_tracking
    stays off (target_g/roll_error_deg keep the normal fine/coarse path),
    and it raises its own clear error when no throttle value was ever
    injected."""
    cfg = BfmV1Config(rl_throttle=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=0.0, dist_m=1500.0)
    with pytest.raises(RuntimeError, match="set_rl_action"):
        core.act(obs)


def test_rl_throttle_overrides_output_and_labels_mode():
    cfg = BfmV1Config(rl_throttle=True)
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    obs = _make_geom_obs(bearing_deg=20.0, elev_deg=0.0, dist_m=1500.0)
    core.set_rl_action(target_g=0.0, roll_error_deg=0.0, throttle=0.7)
    action = core.act(obs)
    assert action[3] == pytest.approx(0.7)
    assert core.mode.endswith("+rl_throttle")
    # rl_tracking stayed off -> mode still carries the normal fine/coarse label
    assert core.mode.startswith("coarse") or core.mode.startswith("fine")


def test_rl_tracking_runs_a_full_round_without_crashing(tmp_path):
    """Integration smoke test: a BfmV1Agent with rl_tracking=True, driven by
    a trivial wrapper that injects a constant action every tick (not the
    real RL env's 4-tick hold -- that is tested in tests/test_rl_env.py),
    must run a full round to termination with valid actions throughout."""
    from arena.agents.base import Agent, InitInfo
    from arena.agents.bfm_v1 import BfmV1Agent

    class _ConstantRlAgent(Agent):
        def __init__(self) -> None:
            self._inner = BfmV1Agent(cfg=BfmV1Config(rl_tracking=True))

        def reset(self, side, init: InitInfo) -> None:
            self._inner.reset(side, init)

        def act(self, obs):
            self._inner.set_rl_action(target_g=2.0, roll_error_deg=15.0)
            return self._inner.act(obs)

    cfg = ArenaConfig(init_dist_ft=6000.0, round_seconds=15.0)
    csv_path = tmp_path / "rl_tracking_round.csv"
    result = run_round(cfg, _ConstantRlAgent(), StraightAgent(), seed=3, csv_path=csv_path)
    assert result.reason in ("timeout", "kill", "crash", "collision", "void")
    rows = _csv_rows(csv_path)
    assert len(rows) > 1
    header = rows[0]
    mode_a_idx = header.index("mode_a")
    modes = {row[mode_a_idx] for row in rows[1:]}
    assert modes  # non-empty
    assert all(m == "" or "rl_tracking" in m or "merge_break" in m or m.startswith("safety:") for m in modes)


def test_g_loop_v3_only_inside_3_deg_and_pushes_on_rising_nose():
    ref = _BfmV1Core(BfmV1Config())
    v3 = _BfmV1Core(BfmV1Config(g_loop_v3=True))
    for bearing, inside in ((1.0, True), (20.0, False)):
        obs = _make_geom_obs(bearing_deg=bearing, elev_deg=0.0, dist_m=1500.0)
        obs[10] = 0.2
        ref.reset(0, None)
        v3.reset(0, None)
        a_ref, a_v3 = ref.act(obs), v3.act(obs)
        if inside:
            assert a_v3[1] > a_ref[1]
        else:
            assert a_v3[1] == a_ref[1]
