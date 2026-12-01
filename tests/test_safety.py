"""S1, S2 (docs/bfm-v0-spec.md §2): SafetyWrapper unit tests, synthetic obs only."""
from __future__ import annotations

import numpy as np

from arena.agents.base import Agent, InitInfo
from arena.agents.safety import SafetyConfig, SafetyWrapper


class _FixedAgent(Agent):
    """Inner agent that always returns the same action, for isolating the
    wrapper's override/clamp logic from any real control law."""

    def __init__(self, action):
        self._action = np.asarray(action, dtype=np.float64)

    def reset(self, side: int, init: InitInfo) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._action.copy()


def _make_obs(alt_m=3000.0, phi_deg=0.0, vd_mps=0.0, p_radps=0.0, vc_kt=340.0, nz=1.0) -> np.ndarray:
    """``nz`` (obs[14]) uses the host ICD convention: positive while
    pulling, ~+1 in level flight (arena/sim.py icd_obs negates the raw
    JSBSim n-pilot-z-norm; see directions.ELEVATOR_PULL_SIGN docstring and
    docs/host-scoring-reverse.md E)."""
    obs = np.zeros(26, dtype=np.float64)
    obs[2] = alt_m / 0.3048  # own_alt_ft
    obs[3] = phi_deg
    obs[8] = vd_mps / 0.3048  # own_vd_fps
    obs[9] = p_radps
    obs[12] = vc_kt * 1.68781  # own_vc_fps
    obs[14] = nz
    return obs


def test_s1_ground_avoidance_overrides_to_level_pull_full_throttle():
    inner = _FixedAgent([0.0, 0.0, 0.0, 0.4])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=300.0, phi_deg=60.0, vd_mps=80.0, nz=1.0)

    action = wrapper.act(obs)

    aileron, elevator, rudder, throttle = action
    assert aileron < 0.0, "phi=+60 -> aileron must roll back toward level (negative)"
    assert elevator < 0.0, "must be a pull command (negative, see directions.py)"
    assert throttle == 1.0
    assert wrapper.stats["ground"] == 1


def test_s2_g_limit_scales_down_reinforcing_pull_near_hard_cap():
    inner = _FixedAgent([0.0, -0.9, 0.0, 0.5])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=300.0, nz=8.8)

    action = wrapper.act(obs)

    assert abs(action[1]) < abs(-0.9)
    assert wrapper.stats["g_limit"] == 1


def test_s2_g_limit_passes_through_below_soft_cap():
    inner = _FixedAgent([0.1, -0.5, 0.0, 0.6])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=300.0, nz=2.0)

    action = wrapper.act(obs)

    assert action[1] == -0.5
    assert wrapper.stats["g_limit"] == 0


def test_g_limit_scales_to_zero_above_hard_cap_pull():
    """Regression (docs/host-scoring-reverse.md E/F#5): a full pull at
    obs[14]=+9.0 (> g_hard=8.5) must be scaled all the way to 0, not pass
    through unscaled -- the pre-fix ``action[1]*nz>0`` test silently never
    triggered in this exact scenario on the real host (elevator negative,
    nz positive -> product always negative)."""
    inner = _FixedAgent([0.0, -1.0, 0.0, 0.5])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=300.0, nz=9.0)

    action = wrapper.act(obs)

    assert action[1] == 0.0
    assert wrapper.stats["g_limit"] == 1


def test_g_limit_partially_scales_a_pull_between_soft_and_hard_cap():
    inner = _FixedAgent([0.0, -1.0, 0.0, 0.5])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=300.0, nz=7.5)

    action = wrapper.act(obs)

    assert 0.0 < abs(action[1]) < 1.0
    assert wrapper.stats["g_limit"] == 1


def test_g_limit_does_not_scale_a_push_above_soft_cap_magnitude():
    """A push command (positive elevator) at high |nz| should not be
    scaled -- it is not the command reinforcing the overload."""
    inner = _FixedAgent([0.0, 0.5, 0.0, 0.5])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=300.0, nz=7.5)

    action = wrapper.act(obs)

    assert action[1] == 0.5
    assert wrapper.stats["g_limit"] == 1


def test_speed_floor_forces_full_throttle_and_clamps_elevator():
    inner = _FixedAgent([0.0, -0.9, 0.0, 0.2])
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=150.0, nz=1.0)

    action = wrapper.act(obs)

    assert action[3] == 1.0
    assert abs(action[1]) <= 0.3 + 1e-9
    assert wrapper.stats["speed_floor"] == 1


def test_speed_floor_yields_to_collision_avoidance_break():
    """使用者 2026-10-01: 即將相撞的閃避優先於空速保護 -- a merge_break pull
    below min airspeed must pass through unclamped."""
    inner = _FixedAgent([0.4, -1.0, 0.0, 0.0])
    inner.mode = "merge_break+merge_break_v1"
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=150.0, nz=1.0)

    action = wrapper.act(obs)

    assert list(action) == [0.4, -1.0, 0.0, 0.0]
    assert wrapper.stats["speed_floor"] == 0
    assert wrapper.stats["speed_floor_yield"] == 1


def test_speed_floor_still_clamps_non_break_modes():
    inner = _FixedAgent([0.0, -0.9, 0.0, 0.2])
    inner.mode = "rl_tracking+merge_lag_v1+g_loop_v3"
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=5000.0, vc_kt=150.0, nz=1.0)

    action = wrapper.act(obs)

    assert action[3] == 1.0
    assert abs(action[1]) <= 0.3 + 1e-9
    assert wrapper.stats["speed_floor"] == 1
    assert wrapper.stats["speed_floor_yield"] == 0


def test_ground_avoidance_still_overrides_break():
    inner = _FixedAgent([0.4, -1.0, 0.0, 0.0])
    inner.mode = "merge_break"
    wrapper = SafetyWrapper(inner, SafetyConfig())
    obs = _make_obs(alt_m=300.0, vc_kt=150.0, nz=1.0)

    action = wrapper.act(obs)

    assert wrapper.stats["ground"] == 1
    assert action[3] == 1.0


def test_ground_avoidance_releases_with_hysteresis():
    inner = _FixedAgent([0.0, 0.0, 0.0, 0.5])
    wrapper = SafetyWrapper(inner, SafetyConfig())

    triggered = wrapper.act(_make_obs(alt_m=300.0, vd_mps=0.0))
    assert wrapper.stats["ground"] == 1

    # Still below floor+margin -> stays latched even though instantaneously
    # above the raw floor (hysteresis).
    still_active = wrapper.act(_make_obs(alt_m=650.0, vd_mps=-10.0))
    assert wrapper.stats["ground"] == 2

    # Above floor+margin and climbing -> releases; inner action passes
    # through unchanged (nz/vc are both within the safe envelope here).
    released = wrapper.act(_make_obs(alt_m=900.0, vd_mps=-10.0))
    assert wrapper.stats["ground"] == 2
    assert released[1] == 0.0
    assert released[3] == 0.5
