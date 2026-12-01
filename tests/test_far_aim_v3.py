"""Tests for V3.1 far-range predictive aim blending (BfmV1Config.far_aim_v3).

The control law is the user's design (2026-10-15); these tests only check the
wiring against hand-computed values. Expected numbers are derived here with
plain NumPy (zero attitude, so body axes = NED axes: x north, y east, z down),
never from the module under test.

Requirement -> test:
  off = bit-identical ........ test_off_is_bit_identical_to_default,
                               test_off_has_no_fa3_state
  R <= 1000 m = base aim ..... test_near_range_is_base_aim
  R >= 2000 m = d_v3 ......... test_far_range_is_predicted_direction
  R = 1500 m, w = 0.5 ........ test_mid_range_weight_half
  EMA ........................ test_ema_first_zero_then_formula
  fine zone also changed ..... test_fine_zone_is_also_changed_far
  mutual exclusion ........... test_mutual_exclusion_*
  shadow independence ........ test_shadow_records_unchanged_by_v3,
                               test_v3_actions_unchanged_by_shadow
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from arena.agent_spec import build_light_agent
from arena.agents import relative_motion as rm
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Config, _BfmV1Core, compute_geometry

FT2M = 0.3048
EARTH_R = 6378137.0
LAT0, LON0 = 25.0, 121.0
DT = 1.0 / 60.0
INIT = InitInfo(25.0, 121.0, 15000.0, 0.0, 340.0, 60)
ALT_M = 5000.0


def make_obs(offset=(0.0, 0.0, 0.0), own_vel=(0.0, 0.0, 0.0), tgt_vel=(0.0, 0.0, 0.0)) -> np.ndarray:
    """26-float obs, zero attitude. offset = target minus own (north m, east m,
    UP m); velocities NED m/s stored as ft/s."""
    n, e, up = offset
    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1] = LAT0, LON0
    obs[2] = ALT_M / FT2M
    obs[6:9] = np.asarray(own_vel, dtype=np.float64) / FT2M
    obs[12] = max(float(np.linalg.norm(own_vel)), 1.0) / FT2M
    obs[14] = 1.0
    obs[20] = LAT0 + math.degrees(n / EARTH_R)
    obs[21] = LON0 + math.degrees(e / (EARTH_R * math.cos(math.radians(LAT0))))
    obs[22] = obs[2] + up / FT2M
    obs[23:26] = np.asarray(tgt_vel, dtype=np.float64) / FT2M
    return obs


def core_with(**kw) -> _BfmV1Core:
    core = _BfmV1Core(BfmV1Config(**kw))
    core.reset(0, INIT)
    return core


def angles(vec) -> tuple:
    """(roll_error_deg, off_boresight_deg) of a NED vector at zero attitude."""
    x, y, z = (float(c) for c in vec)
    return math.degrees(math.atan2(y, -z)), math.degrees(math.atan2(math.hypot(y, z), x))


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def bearing_offset(range_m: float, bearing_deg: float = 45.0, up: float = 300.0):
    """Horizontal offset at the given bearing with the given total range."""
    horiz = math.sqrt(range_m * range_m - up * up)
    b = math.radians(bearing_deg)
    return (horiz * math.cos(b), horiz * math.sin(b), up)


def expected_aim_dir(offset, tgt_vel, tau, w, lead_s=0.5):
    """Hand-computed d_cmd for a first tick (a_filt = 0), coarse mode
    (lead_scale = 1, aim = los + v*lead_s). NED: los = (N, E, -UP)."""
    n, e, up = offset
    los = np.array([n, e, -up])
    v = np.asarray(tgt_vel, dtype=np.float64)
    d_base = unit(los + v * lead_s)
    d_v3 = unit(los + v * tau)
    return unit((1.0 - w) * d_base + w * d_v3)


TGT_VEL = (-60.0, 120.0, 10.0)  # NED m/s


# ---------------------------------------------------------------- off = same


def _obs_sequence(n=90):
    rng = np.random.default_rng(0)
    seq = []
    for k in range(n):
        off = (3000.0 - 15.0 * k + rng.normal(0, 5), 1500.0 + rng.normal(0, 5), 300.0 + rng.normal(0, 2))
        seq.append(make_obs(off, own_vel=(200.0, 0.0, 0.0), tgt_vel=(-150.0 + 0.3 * k, 40.0, 0.0)))
    return seq


def test_off_is_bit_identical_to_default():
    seq = _obs_sequence()
    a = core_with()
    b = core_with(far_aim_v3=False, far_aim_tau_s=1.25, far_aim_blend_near_m=500.0, far_aim_accel_ema_alpha=0.9)
    for o in seq:
        assert a.act(o.copy()).tobytes() == b.act(o.copy()).tobytes()
        assert a.mode == b.mode
    # and the geometry itself
    for o in seq:
        ga, gb = compute_geometry(o, a.cfg, core=a), compute_geometry(o, b.cfg, core=b)
        assert ga.roll_error_deg == gb.roll_error_deg and ga.off_boresight_deg == gb.off_boresight_deg


def test_on_actually_changes_the_far_action():
    seq = _obs_sequence()
    a, b = core_with(), core_with(far_aim_v3=True)
    diffs = sum(a.act(o.copy()).tobytes() != b.act(o.copy()).tobytes() for o in seq)
    assert diffs > 0


def test_off_has_no_fa3_state():
    core = core_with()
    assert not [k for k in core._state if k.startswith("fa3_")]
    core.act(make_obs(bearing_offset(3000.0), tgt_vel=TGT_VEL))
    assert not [k for k in core._state if k.startswith("fa3_")]


# ---------------------------------------------------------------- geometry


def _geom(offset, tau=1.0, **kw):
    core = core_with(far_aim_v3=True, far_aim_tau_s=tau, **kw)
    obs = make_obs(offset, tgt_vel=TGT_VEL)
    g = compute_geometry(obs, core.cfg, core=core)
    return g, core, obs


def test_near_range_is_base_aim():
    for r in (800.0, 1000.0):
        off = bearing_offset(r)
        g, _core, obs = _geom(off)
        base = compute_geometry(obs, BfmV1Config(), core=None)
        assert g.off_boresight_actual_deg > 3.0  # coarse: the base aim carries lead
        assert g.roll_error_deg == pytest.approx(base.roll_error_deg, abs=1e-9)
        assert g.off_boresight_deg == pytest.approx(base.off_boresight_deg, abs=1e-9)
        # and it is the hand-computed base direction (w = 0)
        want = angles(expected_aim_dir(off, TGT_VEL, 1.0, 0.0))
        assert (g.roll_error_deg, g.off_boresight_deg) == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("tau", [0.75, 1.0, 1.25])
@pytest.mark.parametrize("r", [2000.0, 3000.0, 9000.0])
def test_far_range_is_predicted_direction(r, tau):
    off = bearing_offset(r)
    g, _core, _obs = _geom(off, tau=tau)
    n, e, up = off
    los = np.array([n, e, -up])
    d_v3 = unit(los + np.asarray(TGT_VEL) * tau)  # first tick: a_filt = 0
    want = angles(d_v3)
    assert (g.roll_error_deg, g.off_boresight_deg) == pytest.approx(want, abs=1e-6)
    base = compute_geometry(make_obs(off, tgt_vel=TGT_VEL), BfmV1Config(), core=None)
    assert abs(g.off_boresight_deg - base.off_boresight_deg) > 1e-3  # really moved


def test_mid_range_weight_half():
    off = bearing_offset(1500.0)
    g, core, _obs = _geom(off)
    assert core._state["fa3_last_w"] == pytest.approx(0.5, abs=1e-8)  # smoothstep(0.5)
    want = angles(expected_aim_dir(off, TGT_VEL, 1.0, 0.5))
    assert (g.roll_error_deg, g.off_boresight_deg) == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("range_m, w_expected", [(1250.0, 0.15625), (1750.0, 0.84375)])
def test_mid_range_weight_is_smoothstep_not_linear(range_m, w_expected):
    # s = 0.25 / 0.75: smoothstep 3s^2 - 2s^3 differs from linear s there
    off = bearing_offset(range_m)
    g, core, _obs = _geom(off)
    assert core._state["fa3_last_w"] == pytest.approx(w_expected, abs=1e-8)
    want = angles(expected_aim_dir(off, TGT_VEL, 1.0, w_expected))
    assert (g.roll_error_deg, g.off_boresight_deg) == pytest.approx(want, abs=1e-6)


def test_aim_length_is_preserved():
    core = core_with(far_aim_v3=True)
    own = np.array([0.0, 0.0, -ALT_M])
    enemy = own + np.array([2500.0, 1000.0, -200.0])
    base = enemy - own + np.array([-30.0, 60.0, 5.0])
    out = core._far_aim_v3_aim(own, enemy, np.array(TGT_VEL), float(np.linalg.norm(enemy - own)), base)
    assert np.linalg.norm(out) == pytest.approx(np.linalg.norm(base), rel=1e-12)


def test_fine_zone_is_also_changed_far():
    # dead ahead (north), 3000 m: off-boresight ~0 deg -> fine mode, base lead 0
    off = (3000.0, 0.0, 0.0)
    g, _core, _obs = _geom(off)
    assert g.off_boresight_actual_deg < 3.0
    base = compute_geometry(make_obs(off, tgt_vel=TGT_VEL), BfmV1Config(), core=None)
    assert base.off_boresight_deg == pytest.approx(0.0, abs=1e-9)
    want = angles(np.array([3000.0, 0.0, 0.0]) + np.asarray(TGT_VEL))
    assert g.off_boresight_deg == pytest.approx(want[1], abs=1e-6)
    assert g.off_boresight_deg > 1.0
    assert g.off_boresight_actual_deg == pytest.approx(0.0, abs=1e-9)  # fine decision untouched


def test_fine_zone_inside_1000_m_unchanged():
    off = (800.0, 0.0, 0.0)
    g, _core, obs = _geom(off)
    base = compute_geometry(obs, BfmV1Config(), core=None)
    assert g.off_boresight_deg == pytest.approx(base.off_boresight_deg, abs=1e-9)


# ---------------------------------------------------------------- EMA


def test_ema_first_zero_then_formula():
    core = core_with(far_aim_v3=True, far_aim_accel_ema_alpha=0.2)
    off = bearing_offset(3000.0)
    v1, v2, v3 = np.array([-60.0, 120.0, 10.0]), np.array([-58.0, 121.0, 10.5]), np.array([-55.0, 119.0, 11.0])
    core.act(make_obs(off, tgt_vel=v1))
    assert np.array_equal(core._state["fa3_accel_filt_ned"], np.zeros(3))
    core.act(make_obs(off, tgt_vel=v2))
    a2 = 0.2 * (v2 - v1) / DT
    assert core._state["fa3_accel_filt_ned"] == pytest.approx(a2, rel=1e-6)
    core.act(make_obs(off, tgt_vel=v3))
    a3 = 0.2 * (v3 - v2) / DT + 0.8 * a2
    assert core._state["fa3_accel_filt_ned"] == pytest.approx(a3, rel=1e-6)


def test_accel_term_enters_prediction():
    core = core_with(far_aim_v3=True)
    off = bearing_offset(3000.0)
    v1, v2 = np.array([0.0, 100.0, 0.0]), np.array([0.0, 100.5, 0.0])
    core.act(make_obs(off, tgt_vel=v1))
    obs2 = make_obs(off, tgt_vel=v2)
    g = compute_geometry(obs2, core.cfg, core=core)  # second EMA update inside
    a_f = 0.2 * (v2 - v1) / DT
    n, e, up = off
    los = np.array([n, e, -up])
    d_v3 = unit(los + v2 * 1.0 + 0.5 * a_f * 1.0)
    assert (g.roll_error_deg, g.off_boresight_deg) == pytest.approx(angles(d_v3), abs=1e-6)


def test_reset_clears_state():
    core = core_with(far_aim_v3=True)
    off = bearing_offset(3000.0)
    core.act(make_obs(off, tgt_vel=(0.0, 100.0, 0.0)))
    core.act(make_obs(off, tgt_vel=(0.0, 101.0, 0.0)))
    assert np.linalg.norm(core._state["fa3_accel_filt_ned"]) > 0
    core.reset(0, INIT)
    assert core._state["fa3_prev_target_vel_ned"] is None
    assert np.array_equal(core._state["fa3_accel_filt_ned"], np.zeros(3))


# ---------------------------------------------------------------- exclusion


def test_mutual_exclusion_coarse_lead_at_construction():
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        _BfmV1Core(BfmV1Config(far_aim_v3=True, coarse_lead_v1=True))


def test_mutual_exclusion_geometric_intercept_at_construction():
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        _BfmV1Core(BfmV1Config(far_aim_v3=True, geometric_intercept=True, dynamic_horizon=True))


@pytest.mark.parametrize("flag", ["coarse_lead_v1", "geometric_intercept"])
def test_mutual_exclusion_at_act(flag):
    core = core_with(far_aim_v3=True)
    setattr(core.cfg, flag, True)  # flipped after construction
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        core.act(make_obs(bearing_offset(3000.0), tgt_vel=TGT_VEL))


def test_spec_string_builds_flags():
    agent = build_light_agent("bfm_v1:far_aim_v3=True,far_aim_tau_s=0.75")
    cfg = agent._wrapper.inner.cfg
    assert cfg.far_aim_v3 is True and cfg.far_aim_tau_s == 0.75
    assert cfg.far_aim_blend_near_m == 1000.0 and cfg.far_aim_blend_far_m == 2000.0
    assert cfg.far_aim_accel_ema_alpha == 0.2
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        build_light_agent("bfm_v1:far_aim_v3=True,coarse_lead_v1=True")


# ---------------------------------------------------------------- shadow


def test_shadow_records_unchanged_by_v3():
    seq = _obs_sequence(60)
    only_shadow = core_with(relative_motion_shadow=True)
    both = core_with(relative_motion_shadow=True, far_aim_v3=True)
    for o in seq:
        only_shadow.act(o.copy())
        both.act(o.copy())
    assert only_shadow._state["rms_buffer"] == both._state["rms_buffer"]
    assert len(both._state["rms_buffer"]) == len(seq)
    assert not set(rm.STATE_KEYS) & {k for k in both._state if k.startswith("fa3_")}


def test_v3_actions_unchanged_by_shadow():
    seq = _obs_sequence(60)
    a = core_with(far_aim_v3=True)
    b = core_with(far_aim_v3=True, relative_motion_shadow=True)
    for o in seq:
        assert a.act(o.copy()).tobytes() == b.act(o.copy()).tobytes()
    for k in ("fa3_prev_target_vel_ned", "fa3_accel_filt_ned", "fa3_last_w"):
        assert np.array_equal(a._state[k], b._state[k])
