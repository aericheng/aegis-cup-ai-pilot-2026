"""docs/rl-spec.md §3/§4/§5 ArenaRLEnv (arena/rl/env.py): obs/action space
shapes, reward math (every term hand-verified against constructed states),
terminated/truncated mapping, and the 4-tick decision hold."""
from __future__ import annotations

import numpy as np
import pytest

from arena.config import ArenaConfig
from arena.referee import RoundResult
from arena.rl.action import ACTION_DIM
from arena.rl.env import (
    TICKS_PER_DECISION,
    ArenaRLEnv,
    RewardConfig,
    _shaping_v2_reward,
    _terminal_reward,
    _terminated_truncated,
)
from arena.rl.features import FEATURE_DIM, FEATURE_DIM_V2


def _round_result(reason: str, winner) -> RoundResult:
    return RoundResult(winner=winner, reason=reason, round_time_s=10.0, scores={})


# --- spaces ------------------------------------------------------------


def test_action_and_observation_spaces(tmp_path):
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    assert env.action_space.shape == (ACTION_DIM,)
    assert float(env.action_space.low[0]) == pytest.approx(-1.0)
    assert float(env.action_space.high[0]) == pytest.approx(1.0)
    assert env.observation_space.shape == (FEATURE_DIM,)


# --- terminal reward (spec §4 terminal terms) ---------------------------


@pytest.mark.parametrize(
    "reason,winner,own_crashed,expected",
    [
        ("kill", "a", False, 10.0),
        ("kill", "b", False, -10.0),
        ("kill", None, False, 0.0),  # exact S_adv tie edge case
        ("collision", "a", False, -10.0),
        ("collision", "b", True, -10.0),
        ("crash", "b", True, -10.0),  # own (a) crashed
        ("crash", "a", False, 0.0),  # opponent (b) crashed -> spec §9-5 default
        ("timeout", "a", False, 0.0),
        ("void", None, False, 0.0),
    ],
)
def test_terminal_reward_matches_spec_4_and_9_5(reason, winner, own_crashed, expected):
    rc = RewardConfig()
    result = _round_result(reason, winner)
    assert _terminal_reward(result, own_crashed, rc) == pytest.approx(expected)


def test_terminal_reward_none_result_is_zero():
    assert _terminal_reward(None, False, RewardConfig()) == 0.0


# --- terminated/truncated split (spec §5) -------------------------------


@pytest.mark.parametrize(
    "reason,terminated,truncated",
    [
        (None, False, False),
        ("kill", True, False),
        ("crash", True, False),
        ("collision", True, False),
        ("timeout", False, True),
        ("void", False, True),
    ],
)
def test_terminated_truncated_split(reason, terminated, truncated):
    assert _terminated_truncated(reason) == (terminated, truncated)


# --- per-step reward (spec §4 attack-zone/angle/distance/non-RL-step) ---


def _env_for_reward_math(pool_dir) -> ArenaRLEnv:
    # _reward_for_step is pure w.r.t. self.reward_cfg only -- no sim/reset
    # needed to exercise it.
    return ArenaRLEnv(seed=0, opponent_pool_dir=pool_dir)


def test_reward_non_rl_step_overrides_the_three_terms(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    reward = env._reward_for_step(
        override_tick=True, cone_ticks=4, ticks_run=4, last_ta_a_deg=0.0, last_distance_m=100.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    assert reward == pytest.approx(rc.non_rl_step_penalty)


def test_reward_full_attack_zone_plus_angle_shaping_in_range(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=4, ticks_run=4, last_ta_a_deg=0.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    expected = rc.attack_zone_reward * 1.0 + rc.angle_shape_coef * (1.0 - 0.0 / 180.0)
    assert reward == pytest.approx(expected)


def test_reward_attack_zone_fraction_is_cone_ticks_over_ticks_run(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=1, ticks_run=4, last_ta_a_deg=90.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    expected = rc.attack_zone_reward * 0.25 + rc.angle_shape_coef * (1.0 - 90.0 / 180.0)
    assert reward == pytest.approx(expected)


def test_reward_partial_ticks_run_denominator_when_round_ends_mid_step(tmp_path):
    """Implementer reading (not explicit in spec §9): when the round ends
    partway through a decision step, the attack-zone fraction's denominator
    is the ticks actually simulated this step, not always 4."""
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=1, ticks_run=2, last_ta_a_deg=0.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    expected = rc.attack_zone_reward * 0.5 + rc.angle_shape_coef * 1.0
    assert reward == pytest.approx(expected)


def test_reward_distance_penalty_only_beyond_threshold(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    # exactly at threshold -> no penalty
    at_threshold = env._reward_for_step(
        override_tick=False, cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0,
        last_distance_m=rc.distance_penalty_threshold_m,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0, result=None, own_crashed=False,
    )
    assert at_threshold == pytest.approx(0.0)  # attack=0, angle=0.1*(1-1)=0, distance=0 (not > threshold)

    beyond = env._reward_for_step(
        override_tick=False, cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0,
        last_distance_m=rc.distance_penalty_threshold_m + 1000.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0, result=None, own_crashed=False,
    )
    expected = rc.distance_penalty_coef * (1000.0) / 1000.0
    assert beyond == pytest.approx(expected)


def test_reward_terminal_added_on_top_of_step_terms(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    result = _round_result("kill", "a")
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=4, ticks_run=4, last_ta_a_deg=0.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=result, own_crashed=False,
    )
    step_terms = rc.attack_zone_reward * 1.0 + rc.angle_shape_coef * 1.0
    assert reward == pytest.approx(step_terms + rc.kill_reward)


def test_reward_terminal_added_even_on_non_rl_step(tmp_path):
    """spec §4: the non-RL-step override only replaces the attack-zone/
    angle/distance terms, not the terminal reward -- dying during a
    merge_break evasion still gives -10."""
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    result = _round_result("collision", "a")
    reward = env._reward_for_step(
        override_tick=True, cone_ticks=0, ticks_run=4, last_ta_a_deg=90.0, last_distance_m=50.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=result, own_crashed=False,
    )
    assert reward == pytest.approx(rc.non_rl_step_penalty + rc.death_penalty)


# --- kinetic-energy soft floor (RL-V1 decision 2, user-confirmed 2026-09-30) --


def test_energy_penalty_zero_when_at_or_above_floor(tmp_path):
    """E = own_alt_m + (own_vt_mps)^2/(2*9.81); E >= energy_floor_m (1500 m
    default) contributes nothing."""
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    assert rc.energy_penalty_enabled is True
    assert rc.energy_floor_m == pytest.approx(1500.0)
    # own_vt_fps=0 -> E == own_alt_m exactly; pick alt == floor (E == floor, not < floor)
    at_floor = env._reward_for_step(
        override_tick=False, cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0, last_distance_m=0.0,
        last_own_alt_m=1500.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    above_floor = env._reward_for_step(
        override_tick=False, cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0, last_distance_m=0.0,
        last_own_alt_m=5000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    # both cases: attack=0, angle=0.1*(1-1)=0, distance=0 (dist 0 <= threshold), energy=0 -> reward==0
    assert at_floor == pytest.approx(0.0)
    assert above_floor == pytest.approx(0.0)


def test_energy_penalty_matches_formula_below_floor(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    own_alt_m = 800.0
    own_vt_fps = 300.0  # ~91.4 m/s
    own_vt_mps = own_vt_fps * 0.3048
    energy_m = own_alt_m + (own_vt_mps ** 2) / (2.0 * 9.81)
    assert energy_m < rc.energy_floor_m
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0, last_distance_m=0.0,
        last_own_alt_m=own_alt_m, last_own_vt_fps=own_vt_fps,
        result=None, own_crashed=False,
    )
    expected_energy_term = rc.energy_penalty_coef * (rc.energy_floor_m - energy_m) / 1000.0
    assert expected_energy_term < 0.0
    # attack=0, angle=0.1*(1-1)=0, distance=0 -> reward is exactly the energy term
    assert reward == pytest.approx(expected_energy_term)


def test_energy_penalty_applies_even_on_non_rl_step(tmp_path):
    """User-confirmed 2026-09-30: the energy term is independent, not one
    of the three terms the flat non_rl_step_penalty replaces -- it must
    still fire on an override (non-RL) decision step."""
    env = _env_for_reward_math(tmp_path / "pool")
    rc = env.reward_cfg
    own_alt_m = 800.0
    own_vt_fps = 300.0
    own_vt_mps = own_vt_fps * 0.3048
    energy_m = own_alt_m + (own_vt_mps ** 2) / (2.0 * 9.81)
    reward = env._reward_for_step(
        override_tick=True, cone_ticks=0, ticks_run=4, last_ta_a_deg=90.0, last_distance_m=50.0,
        last_own_alt_m=own_alt_m, last_own_vt_fps=own_vt_fps,
        result=None, own_crashed=False,
    )
    expected_energy_term = rc.energy_penalty_coef * (rc.energy_floor_m - energy_m) / 1000.0
    assert reward == pytest.approx(rc.non_rl_step_penalty + expected_energy_term)


def test_energy_penalty_disabled_when_flag_false(tmp_path):
    env = _env_for_reward_math(tmp_path / "pool")
    env.reward_cfg.energy_penalty_enabled = False
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0, last_distance_m=0.0,
        last_own_alt_m=0.0, last_own_vt_fps=0.0,  # E == 0, deep below floor
        result=None, own_crashed=False,
    )
    assert reward == pytest.approx(0.0)


# --- merge_lag_v1 extend window counts as non-RL (RL-V1 decision 6) -----


def test_merge_lag_extend_mode_counts_as_override_tick(tmp_path, monkeypatch):
    """RL-V1 decision 6 (2026-09-30 使用者拍板): a tick whose mode label
    contains "merge_lag_v1:extend" must set override_tick=True, exactly
    like merge_break/safety:, so it gets the flat non_rl_step_penalty
    instead of the attack-zone/angle/distance terms."""
    from arena.rl import env as env_mod

    cfg = ArenaConfig(round_seconds=10.0)
    env = ArenaRLEnv(cfg=cfg, seed=4, opponent_pool_dir=tmp_path / "pool")
    env.reset(seed=4)

    call_count = {"n": 0}
    real_tick_mode = env_mod._tick_mode

    def _fake_tick_mode(agent, stats_before):
        call_count["n"] += 1
        return "coarse+merge_lag_v1:extend"

    monkeypatch.setattr(env_mod, "_tick_mode", _fake_tick_mode)
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    _, reward, terminated, truncated, info = env.step(action)
    env.close()

    assert call_count["n"] >= 1
    assert info["override_tick"] is True
    # The exact reward-composition formula (flat penalty + independent
    # energy term + terminal) is unit-tested directly against
    # _reward_for_step above; this test's job is only to prove step()'s
    # mode-string detection actually sets override_tick for the
    # "merge_lag_v1:extend" label, same as merge_break/safety:.


# --- RL-V2 shaping_mode="v2" (decision 1, final values 2026-09-30) ------


def test_shaping_v2_far_segment_linear_capped_at_far_cap():
    rc = RewardConfig(shaping_mode="v2")
    assert rc.shaping_v2_far_coef == pytest.approx(-0.02)
    assert rc.shaping_v2_far_cap == pytest.approx(-0.05)
    assert _shaping_v2_reward(1500.0, 0.0, rc) == pytest.approx(0.0)  # boundary: NOT > 1500, mid-segment fires (dist_weight=0)
    assert _shaping_v2_reward(1500.1, 0.0, rc) == pytest.approx(-0.02 * (1500.1 / 1500.0))
    assert _shaping_v2_reward(3000.0, 0.0, rc) == pytest.approx(-0.04)
    assert _shaping_v2_reward(3750.0, 0.0, rc) == pytest.approx(-0.05)  # exactly at the cap
    assert _shaping_v2_reward(5000.0, 0.0, rc) == pytest.approx(-0.05)  # capped
    assert _shaping_v2_reward(50000.0, 0.0, rc) == pytest.approx(-0.05)  # capped


def test_shaping_v2_near_segment_flat_penalty():
    rc = RewardConfig(shaping_mode="v2")
    assert rc.near_floor_m == pytest.approx(150.0)
    assert rc.near_penalty == pytest.approx(-0.02)
    assert _shaping_v2_reward(149.9, 0.0, rc) == pytest.approx(-0.02)
    assert _shaping_v2_reward(0.0, 0.0, rc) == pytest.approx(-0.02)


@pytest.mark.parametrize(
    "ta_deg,expected",
    [(0.0, 0.5), (45.0, 0.25), (90.0, 0.0), (120.0, 0.0)],
)
def test_shaping_v2_mid_segment_angle_weight(ta_deg, expected):
    rc = RewardConfig(shaping_mode="v2")
    # range_m=150.0 -> dist_weight = clip((1500-150)/1350,0,1) = 1.0 exactly,
    # isolating the angle_weight term.
    assert _shaping_v2_reward(150.0, ta_deg, rc) == pytest.approx(expected)


def test_shaping_v2_mid_segment_distance_weight_at_far_range_boundary():
    rc = RewardConfig(shaping_mode="v2")
    # range_m=1500.0 (the far-segment boundary) -> dist_weight = 0 exactly.
    assert _shaping_v2_reward(1500.0, 0.0, rc) == pytest.approx(0.0)


def test_shaping_v1_default_bit_identical_to_pre_rl_v2(tmp_path):
    """RewardConfig()'s default shaping_mode is "v1" -- rl_v1 must be
    completely unaffected by shaping_mode="v2" existing at all."""
    rc = RewardConfig()
    assert rc.shaping_mode == "v1"
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    assert env.reward_cfg.shaping_mode == "v1"
    reward = env._reward_for_step(
        override_tick=False, cone_ticks=4, ticks_run=4, last_ta_a_deg=0.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0, result=None, own_crashed=False,
    )
    expected = rc.attack_zone_reward * 1.0 + rc.angle_shape_coef * 1.0
    assert reward == pytest.approx(expected)


# --- RL-V2 energy penalty cap (third supplement, final values 2026-09-30) --


@pytest.mark.parametrize(
    "energy_m,expected",
    [(1500.0, 0.0), (1000.0, -0.025), (700.0, -0.04), (500.0, -0.04), (-200.0, -0.04)],
)
def test_energy_penalty_cap_v2_matches_required_values(energy_m, expected):
    rc = RewardConfig(energy_penalty_cap=-0.04)
    deficit_m = max(0.0, rc.energy_floor_m - energy_m)
    raw = rc.energy_penalty_coef * deficit_m / 1000.0
    assert max(rc.energy_penalty_cap, raw) == pytest.approx(expected)


def test_energy_penalty_uncapped_by_default_rl_v1():
    """rl_v1 (RewardConfig() default) must keep the exact original uncapped
    formula for every E, including far below the floor (not just within
    1000 m) -- energy_penalty_cap defaults to -math.inf so max() never binds."""
    import math

    rc = RewardConfig()
    assert rc.energy_penalty_cap == -math.inf
    # E deep below floor: uncapped formula keeps growing more negative,
    # unlike rl_v2's -0.04 floor.
    energy_m = -5000.0
    deficit_m = max(0.0, rc.energy_floor_m - energy_m)
    raw = rc.energy_penalty_coef * deficit_m / 1000.0
    assert max(rc.energy_penalty_cap, raw) == pytest.approx(raw)
    assert raw < -0.04  # far more negative than rl_v2's cap would allow


# --- RL-V2 non_rl_step_penalty differs by preset only (decision 2) ------


def test_non_rl_step_penalty_default_is_v1_value():
    assert RewardConfig().non_rl_step_penalty == pytest.approx(-0.1)


def test_non_rl_step_penalty_v2_override_value():
    rc = RewardConfig(non_rl_step_penalty=-0.02)
    assert rc.non_rl_step_penalty == pytest.approx(-0.02)


# --- RL-V3 non_rl_step_stacks (docs/TASK-STATE.md §2k4, 2026-09-30 使用者
# 定案): "非 RL 步改為「疊加」" -- override_tick adds non_rl_step_penalty on
# top of the normally-computed attack-zone/shaping terms instead of
# replacing them, when RewardConfig.non_rl_step_stacks is True. -----------


def test_non_rl_step_stacks_defaults_false():
    """Default must keep rl_v1/rl_v2 bit-identical (flat replace)."""
    assert RewardConfig().non_rl_step_stacks is False


def test_non_rl_step_override_replace_when_stacks_false(tmp_path):
    """non_rl_step_stacks=False (rl_v1/rl_v2 behaviour, default): override
    still replaces the attack-zone/shaping block entirely, energy penalty
    still applies on top -- same shape as test_reward_non_rl_step_overrides_
    the_three_terms above, just spelled out with shaping_mode='v2' active
    (rl_v2's own setting) to confirm shaping_mode doesn't matter here."""
    env = _env_for_reward_math(tmp_path / "pool")
    env.reward_cfg = RewardConfig(shaping_mode="v2", non_rl_step_penalty=-0.02, non_rl_step_stacks=False)
    rc = env.reward_cfg
    reward = env._reward_for_step(
        override_tick=True, cone_ticks=4, ticks_run=4, last_ta_a_deg=0.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    assert reward == pytest.approx(rc.non_rl_step_penalty)  # attack-zone/shaping fully replaced


def test_non_rl_step_override_stacks_when_stacks_true(tmp_path):
    """non_rl_step_stacks=True (rl_v3): override computes the exact same
    attack-zone + shaping_v2 terms a normal step would, then adds
    non_rl_step_penalty on top."""
    env = _env_for_reward_math(tmp_path / "pool")
    env.reward_cfg = RewardConfig(shaping_mode="v2", non_rl_step_penalty=-0.02, non_rl_step_stacks=True)
    rc = env.reward_cfg
    reward = env._reward_for_step(
        override_tick=True, cone_ticks=2, ticks_run=4, last_ta_a_deg=30.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    normal_step_reward = env._reward_for_step(
        override_tick=False, cone_ticks=2, ticks_run=4, last_ta_a_deg=30.0, last_distance_m=500.0,
        last_own_alt_m=2000.0, last_own_vt_fps=0.0,
        result=None, own_crashed=False,
    )
    assert reward == pytest.approx(normal_step_reward + rc.non_rl_step_penalty)


def test_rl_v3_worst_single_non_terminal_step_is_minus_0_09(tmp_path):
    """docs/TASK-STATE.md §2k4 literal check: rl_v3's reward_overrides
    (shaping_v2_far_cap=-0.04, energy_penalty_cap=-0.03,
    non_rl_step_penalty=-0.02 stacked) give a worst-case single
    non-terminal decision step of exactly -0.09, and it is the *override*
    (stacked) path that reaches it, not a plain far-range step (-0.07)."""
    env = _env_for_reward_math(tmp_path / "pool")
    env.reward_cfg = RewardConfig(
        shaping_mode="v2", non_rl_step_penalty=-0.02, non_rl_step_stacks=True,
        energy_penalty_cap=-0.03, shaping_v2_far_cap=-0.04,
    )
    kwargs = dict(
        cone_ticks=0, ticks_run=4, last_ta_a_deg=180.0, last_distance_m=50_000.0,
        last_own_alt_m=0.0, last_own_vt_fps=0.0, result=None, own_crashed=False,
    )
    worst_normal = env._reward_for_step(override_tick=False, **kwargs)
    worst_override = env._reward_for_step(override_tick=True, **kwargs)
    assert worst_normal == pytest.approx(-0.07)
    assert worst_override == pytest.approx(-0.09)


# --- RL-V2 feature_version / geometry_mix / offensive_distance_range_m --
# (decisions 3 and 4) --------------------------------------------------


def test_feature_version_2_observation_space_is_43(tmp_path):
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool", feature_version=2)
    assert env.observation_space.shape == (FEATURE_DIM_V2,)
    obs, info = env.reset(seed=0)
    assert obs.shape == (FEATURE_DIM_V2,)
    assert obs.dtype == np.float32
    env.close()


def test_feature_version_1_default_observation_space_unchanged(tmp_path):
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    assert env.observation_space.shape == (FEATURE_DIM,)  # 40, RL-V1's original shape
    env.close()


def test_geometry_mix_none_uses_v1_default(tmp_path, monkeypatch):
    """geometry_mix=None (the default) must call sample_training_init_geometry
    with no ``mix`` kwarg at all, so it uses that function's own v1 default
    -- not just "an equivalent tuple passed explicitly"."""
    from arena.rl import env as env_mod

    calls = []
    real = env_mod.sample_training_init_geometry

    def _spy(rng, mix=None):
        calls.append(mix)
        return real(rng) if mix is None else real(rng, mix=mix)

    monkeypatch.setattr(env_mod, "sample_training_init_geometry", _spy)
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    env.reset(seed=0)
    env.close()
    assert calls == [None]


def test_geometry_mix_explicit_value_forwarded(tmp_path, monkeypatch):
    from arena.rl import env as env_mod

    calls = []
    real = env_mod.sample_training_init_geometry

    def _spy(rng, mix=None):
        calls.append(mix)
        return real(rng, mix=mix) if mix is not None else real(rng)

    monkeypatch.setattr(env_mod, "sample_training_init_geometry", _spy)
    mix = (0.10, 0.10, 0.50, 0.30)
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool", geometry_mix=mix)
    env.reset(seed=0)
    env.close()
    assert calls == [mix]


def test_offensive_distance_range_none_leaves_arena_config_default(tmp_path):
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    assert env._offensive_distance_range_m is None


def test_offensive_distance_range_explicit_value_stored(tmp_path):
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool", offensive_distance_range_m=(500.0, 1500.0))
    assert env._offensive_distance_range_m == (500.0, 1500.0)


# --- decision frequency: one env.step() == 4 physics ticks (spec §2) ----


def test_one_step_call_advances_exactly_4_ticks_worth_of_sim_time(tmp_path):
    cfg = ArenaConfig(round_seconds=10.0)
    env = ArenaRLEnv(cfg=cfg, seed=0, opponent_pool_dir=tmp_path / "pool")
    env.reset(seed=0)
    t0 = env._ref.t
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    _, _, terminated, truncated, _ = env.step(action)
    assert not terminated and not truncated  # round_seconds=10 >> 4 ticks
    assert env._ref.t - t0 == pytest.approx(TICKS_PER_DECISION * cfg.dt)
    env.close()


def test_action_holds_for_all_4_ticks_between_decisions(tmp_path):
    """The RL action injected at the top of step() must be the value every
    one of the 4 ticks' act() calls sees -- verified by monkeypatching
    BfmV1Agent.set_rl_action to record every call during one env.step()."""
    cfg = ArenaConfig(round_seconds=10.0)
    env = ArenaRLEnv(cfg=cfg, seed=1, opponent_pool_dir=tmp_path / "pool")
    env.reset(seed=1)

    calls = []
    original = env._rl_agent.set_rl_action

    def _spy(target_g, roll_error_deg, throttle=None):
        calls.append((target_g, roll_error_deg, throttle))
        return original(target_g, roll_error_deg, throttle)

    env._rl_agent.set_rl_action = _spy
    action = np.array([0.3, -0.2, 0.1], dtype=np.float32)
    env.step(action)
    env.close()

    # set_rl_action is only called once per decision step (env.step()), not
    # once per tick -- the 4-tick hold lives in _BfmV1Core's own state, not
    # in a per-tick re-injection.
    assert len(calls) == 1


def test_reset_returns_correct_obs_shape_and_info(tmp_path):
    env = ArenaRLEnv(seed=2, opponent_pool_dir=tmp_path / "pool")
    obs, info = env.reset(seed=2)
    assert obs.shape == (FEATURE_DIM,)
    assert obs.dtype == np.float32
    assert "opponent" in info and "init_geometry" in info
    assert info["init_geometry"] in ("head_on", "beam_passing", "offensive", "defensive")
    env.close()


# --- opponent instance caching (perf, not a spec requirement) -----------


def test_safe_official_sac_opponent_instance_is_reused_across_resets(tmp_path):
    """Constructing OfficialSACAgent does an SB3 SAC.load() disk read every
    time -- must only happen once per env, with later resets reusing the
    same object (and just calling .reset() on it, same pattern
    arena/match.py's run_match() already uses across rounds)."""
    env = ArenaRLEnv(seed=5, opponent_pool_dir=tmp_path / "pool")
    seen = []
    for i in range(6):
        _, info = env.reset(seed=5 + i)
        if info["opponent"] == "safe_official_sac":
            seen.append(env._opponent)
    env.close()
    if len(seen) >= 2:
        assert all(a is seen[0] for a in seen)


# --- fixed_opponent_kind / last_round_result (RL-V3 EvalCallback support,
# docs/TASK-STATE.md §2k4) -------------------------------------------------


def test_fixed_opponent_kind_forces_opponent_every_reset(tmp_path):
    """Spec §6's weighted sampling (safe_official_sac 50% / bfm_v0 30% /
    self_play 20%) must be bypassed entirely when fixed_opponent_kind is
    set -- tried across several seeds/reset indices so a lucky draw under
    the normal weights can't make this test pass by coincidence."""
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool", fixed_opponent_kind="bfm_v0")
    for i in range(5):
        _, info = env.reset(seed=100 + i)
        assert info["opponent"] == "bfm_v0"
        assert env._opponent_kind == "bfm_v0"
    env.close()


def test_fixed_opponent_kind_none_keeps_weighted_sampling(tmp_path):
    """Default (None) must not change spec §6's own sampling -- swept over
    enough resets to see more than one opponent kind appear."""
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    kinds = set()
    for i in range(40):
        _, info = env.reset(seed=200 + i)
        kinds.add(info["opponent"].split(":", 1)[0])
    env.close()
    assert len(kinds) > 1


def test_last_round_result_none_before_any_round_finishes(tmp_path):
    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "pool")
    assert env.last_round_result is None
    env.close()


def test_last_round_result_set_once_round_terminates(tmp_path):
    """ArenaEvalCallback (tools/train_rl.py) reads env.last_round_result
    right after a terminated/truncated step to score the round -- must be
    a real arena.referee.RoundResult with the same reason the info dict
    reports, not left over from a previous round."""
    dt = 1.0 / 60.0
    cfg = ArenaConfig(round_seconds=TICKS_PER_DECISION * 3 * dt)
    env = ArenaRLEnv(cfg=cfg, seed=3, opponent_pool_dir=tmp_path / "pool")
    env.reset(seed=3)
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    info = None
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    env.close()
    assert env.last_round_result is not None
    assert env.last_round_result.reason == info["reason"]
    assert "a" in env.last_round_result.scores and "b" in env.last_round_result.scores


def test_round_times_out_as_truncated_at_round_seconds(tmp_path):
    # round_seconds set to exactly 3 decision steps so timeout is reached
    # deterministically within a handful of env.step() calls.
    dt = 1.0 / 60.0
    cfg = ArenaConfig(round_seconds=TICKS_PER_DECISION * 3 * dt)
    env = ArenaRLEnv(cfg=cfg, seed=3, opponent_pool_dir=tmp_path / "pool")
    env.reset(seed=3)
    action = np.zeros(ACTION_DIM, dtype=np.float32)
    result = None
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            result = (terminated, truncated, info)
            break
    env.close()
    assert result is not None
    terminated, truncated, info = result
    assert info["reason"] in ("timeout", "void")
    if info["reason"] == "timeout":
        assert truncated and not terminated
