"""Math tests for the shadow-only relative-motion diagnostics
(arena/agents/relative_motion.py, wired into bfm_v1 behind
BfmV1Config.relative_motion_shadow, 2026-10-05).

Expected values are derived from the owner's specification, never from
relative_motion's own functions: hand-computed numbers, or plain NumPy written
in this file (including its own 3-2-1 direction-cosine matrix and its own
lat/lon <-> NED conversion). Every behaviour is checked at two levels:
(a) the pure functions called with hand-made vectors, and (b) the records a
real _BfmV1Core produces from synthetic observations (this is the level that
proves the ft / ft-per-second conversions and the NED frame handling).

Numbered requirements used in the test docstrings:
  Req 3  stationary relative geometry     Req 9   EMA behaviour / alpha from cfg
  Req 4  positive closing speed           Req 10  zero-acceleration prediction
  Req 5  opening motion                   Req 11  constant-acceleration prediction
  Req 6  lateral motion / LOS rate        Req 12  blend endpoints
  Req 7  first-frame acceleration init    Req 13  blend continuity
  Req 8  constant target acceleration     Req 14  very small range
Extra checks are tagged "Extra:" (body-frame angle conventions, agreement with
compute_geometry, record schema, determinism, no obs mutation, failure policy).
"""
from __future__ import annotations

import ast
import copy
import datetime
import inspect
import math
import random
import time
import types
import typing

import numpy as np
import pytest

from arena.agents import bfm_v1
from arena.agents import relative_motion as rm
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Config, _BfmV1Core, compute_geometry

FT2M = 0.3048  # exact by definition of the foot
EARTH_R = 6378137.0  # flat-earth radius used by the arena's lat/lon <-> NED
LAT0, LON0 = 25.0, 121.0
DT = 1.0 / 60.0
INIT = InitInfo(25.0, 121.0, 15000.0, 0.0, 340.0, 60)


# --------------------------------------------------------------------------
# helpers (all written from the specification, independent of the module)
# --------------------------------------------------------------------------


def make_obs(
    offset=(0.0, 0.0, 0.0),
    own_alt_m: float = 5000.0,
    own_vel=(0.0, 0.0, 0.0),
    tgt_vel=(0.0, 0.0, 0.0),
    psi: float = 0.0,
    theta: float = 0.0,
    phi: float = 0.0,
) -> np.ndarray:
    """26-float observation. ``offset`` = target minus own as (north m, east m,
    UP m); velocities are NED m/s and are stored in ft/s like the real obs."""
    n, e, up = offset
    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1] = LAT0, LON0
    obs[2] = own_alt_m / FT2M
    obs[3], obs[4], obs[5] = phi, theta, psi
    obs[6:9] = np.asarray(own_vel, dtype=np.float64) / FT2M
    obs[12] = max(float(np.linalg.norm(own_vel)), 1.0) / FT2M
    obs[14] = 1.0
    obs[20] = LAT0 + math.degrees(n / EARTH_R)
    obs[21] = LON0 + math.degrees(e / (EARTH_R * math.cos(math.radians(LAT0))))
    obs[22] = obs[2] + up / FT2M
    obs[23:26] = np.asarray(tgt_vel, dtype=np.float64) / FT2M
    return obs


def make_core(**cfg_kwargs) -> _BfmV1Core:
    core = _BfmV1Core(BfmV1Config(relative_motion_shadow=True, **cfg_kwargs))
    core.reset(0, INIT)
    return core


def assert_healthy(core: _BfmV1Core, n_obs: int) -> list:
    """Gap G1: the shadow really ran for every observation fed (no silent no-op).
    Healthy = rms_ok True, rms_error None, exactly ``n_obs`` records, all ok,
    ticks 1..n_obs. Returns the buffer."""
    st = core._state
    assert st["rms_ok"] is True, st["rms_error"]
    assert st["rms_error"] is None
    buf = st["rms_buffer"]
    assert len(buf) == n_obs, f"shadow produced {len(buf)} records for {n_obs} observations"
    assert st["rms_tick_count"] == n_obs
    assert [rec["tick"] for rec in buf] == list(range(1, n_obs + 1))
    assert all(rec["shadow_ok"] is True and rec["shadow_error"] is None for rec in buf)
    return buf


def feed(core: _BfmV1Core, obs_seq) -> list:
    """act() every observation on ``core`` and return the (verified healthy)
    buffer; ``core`` must have been fresh/reset before the call."""
    obs_seq = list(obs_seq)
    for o in obs_seq:
        core.act(o)
    return assert_healthy(core, len(obs_seq))


def run(obs_seq, expect_ok: bool = True, **cfg_kwargs) -> list:
    """Feed observations to a fresh shadow-on core, return its rms_buffer.
    Gap G1: unless ``expect_ok=False`` (a test that deliberately expects a
    shadow failure) the shadow must have produced one healthy record per
    observation, so a shadow that never runs can no longer pass vacuously."""
    obs_seq = list(obs_seq)
    core = make_core(**cfg_kwargs)
    for o in obs_seq:
        core.act(o)
    if expect_ok:
        assert_healthy(core, len(obs_seq))
    return core._state["rms_buffer"]


def shadow_core(**cfg_kwargs) -> _BfmV1Core:
    """Fresh shadow-on core to be driven with step() (bypasses the live control law)."""
    return make_core(**cfg_kwargs)


def step(core: _BfmV1Core, obs: np.ndarray) -> None:
    """One shadow update called directly (rm.shadow_step on the core's own state and
    config). Used where a hostile obs would make the *live* law raise before the
    shadow is even reached, which is outside what these tests are about."""
    rm.shadow_step(core._state, obs, core.cfg)


def vec(rec, key) -> np.ndarray:
    return np.array(rec[key], dtype=np.float64)


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def dcm_ned_to_body(psi_deg: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    """Textbook yaw-pitch-roll (3-2-1) NED->body matrix, written out element by
    element (not as a product of the three elementary rotations)."""
    ps, th, ph = (math.radians(x) for x in (psi_deg, theta_deg, phi_deg))
    cps, sps = math.cos(ps), math.sin(ps)
    cth, sth = math.cos(th), math.sin(th)
    cph, sph = math.cos(ph), math.sin(ph)
    return np.array(
        [
            [cth * cps, cth * sps, -sth],
            [sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth],
            [cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth],
        ]
    )


def smoothstep_w(range_m: float, near: float, far: float) -> float:
    s = min(1.0, max(0.0, (range_m - near) / (far - near)))
    return 3.0 * s * s - 2.0 * s ** 3


def angle_deg(a, b) -> float:
    c = float(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))
    return math.degrees(math.acos(c))


def all_numbers(rec) -> list:
    out = []
    for k in rm.RECORD_KEYS:
        v = rec[k]
        if isinstance(v, tuple):
            out.extend(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(v)
    return out


# --------------------------------------------------------------------------
# Req 3: stationary relative geometry
# --------------------------------------------------------------------------


def test_unit_constant_is_feet_to_metres():
    """Req 3 (support): the repo's FT2M used for the ft->m conversions is 0.3048."""
    from arena import geometry as geo

    assert geo.FT2M == FT2M
    assert rm.DT_S == pytest.approx(1.0 / 60.0, abs=1e-15)


def test_req3_pure_both_at_rest():
    """Req 3 (i), pure function: both velocities zero -> Vc = 0, omega = 0."""
    p_own = np.array([0.0, 0.0, -5000.0])
    p_tgt = np.array([3000.0, 0.0, -5500.0])
    r, R, v_rel, vc, w = rm.relative_state(p_own, np.zeros(3), p_tgt, np.zeros(3))
    np.testing.assert_allclose(r, [3000.0, 0.0, -500.0], atol=1e-12)
    assert R == pytest.approx(math.sqrt(3000.0 ** 2 + 500.0 ** 2), abs=1e-9)
    np.testing.assert_allclose(v_rel, 0.0, atol=1e-15)
    assert vc == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(w, 0.0, atol=1e-15)


def test_req3_pure_same_nonzero_velocity():
    """Req 3 (ii), pure function: identical non-zero velocities -> v_rel = 0, Vc = 0, omega = 0."""
    v = np.array([120.0, -40.0, 7.0])
    r, R, v_rel, vc, w = rm.relative_state(
        np.array([10.0, 20.0, -5000.0]), v, np.array([2010.0, 1020.0, -5200.0]), v.copy()
    )
    np.testing.assert_allclose(r, [2000.0, 1000.0, -200.0], atol=1e-12)
    np.testing.assert_allclose(v_rel, 0.0, atol=1e-15)
    assert vc == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(w, 0.0, atol=1e-15)


def test_req3_endtoend_both_at_rest():
    """Req 3 (i), end to end: zero velocities -> Vc 0, omega 0, accel 0, relative position = constructed offset."""
    offset = (3000.0, 800.0, 500.0)  # north, east, up
    recs = run([make_obs(offset)] * 6)
    assert len(recs) == 6  # Gap G1: the loop below must not be vacuous
    expected_r = np.array([3000.0, 800.0, -500.0])  # NED: up 500 m is -500 down
    for rec in recs:
        np.testing.assert_allclose(vec(rec, "relative_position_ned_m"), expected_r, atol=1e-6)
        assert rec["range_m"] == pytest.approx(np.linalg.norm(expected_r), abs=1e-6)
        assert rec["closing_speed_mps"] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), 0.0, atol=1e-15)
        assert rec["los_rate_mag_radps"] == pytest.approx(0.0, abs=1e-15)
        np.testing.assert_allclose(vec(rec, "relative_velocity_ned_mps"), 0.0, atol=1e-12)
        np.testing.assert_allclose(vec(rec, "target_accel_raw_ned_mps2"), 0.0, atol=1e-12)
        np.testing.assert_allclose(vec(rec, "target_accel_filt_ned_mps2"), 0.0, atol=1e-12)
        # a stationary target is not moved by the prediction
        np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), unit(expected_r), atol=1e-9)
        np.testing.assert_allclose(vec(rec, "direct_direction_ned"), unit(expected_r), atol=1e-9)


def test_req3_endtoend_same_nonzero_velocity():
    """Req 3 (ii), end to end: both fly the same velocity -> Vc 0, omega 0, accel 0; prediction differs from direct direction."""
    v = (100.0, 50.0, -5.0)  # NED m/s, shared by both aircraft
    offset = (3000.0, 0.0, 500.0)
    tau = 1.0
    recs = run([make_obs(offset, own_vel=v, tgt_vel=v)] * 5, rms_pred_horizon_s=tau)
    assert len(recs) == 5  # Gap G1: the loop below must not be vacuous
    r = np.array([3000.0, 0.0, -500.0])
    for rec in recs:
        np.testing.assert_allclose(vec(rec, "relative_position_ned_m"), r, atol=1e-6)
        np.testing.assert_allclose(vec(rec, "relative_velocity_ned_mps"), 0.0, atol=1e-9)
        assert rec["closing_speed_mps"] == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), 0.0, atol=1e-12)
        assert rec["los_rate_mag_radps"] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(vec(rec, "target_accel_raw_ned_mps2"), 0.0, atol=1e-9)
        np.testing.assert_allclose(vec(rec, "target_accel_filt_ned_mps2"), 0.0, atol=1e-9)
        # The prediction moves only the target (own position is not extrapolated):
        # direction = unit(p_target + v*tau - p_own) = unit(r + v*tau).
        expected_pred = unit(r + np.array(v) * tau)
        np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), expected_pred, atol=1e-9)
        np.testing.assert_allclose(vec(rec, "direct_direction_ned"), unit(r), atol=1e-9)
        assert angle_deg(vec(rec, "predicted_direction_ned"), vec(rec, "direct_direction_ned")) > 0.5


# --------------------------------------------------------------------------
# Req 4 / 5: closing speed sign and value
# --------------------------------------------------------------------------


def test_req4_pure_closing_speed_positive():
    """Req 4, pure function: target on the line of sight approaching at 50 m/s -> Vc = +50."""
    r, R, v_rel, vc, w = rm.relative_state(
        np.zeros(3), np.zeros(3), np.array([3000.0, 4000.0, 0.0]), np.array([-30.0, -40.0, 0.0])
    )
    assert R == pytest.approx(5000.0, abs=1e-9)
    assert vc == pytest.approx(50.0, abs=1e-12)  # -(-30*0.6 + -40*0.8)
    np.testing.assert_allclose(w, 0.0, atol=1e-15)  # purely radial motion: no LOS rotation


def test_req4_endtoend_closing_speed_positive():
    """Req 4, end to end: own flies 100 m/s straight at a stationary target 3000 m north -> Vc = +100 m/s."""
    rec = run([make_obs((3000.0, 0.0, 0.0), own_vel=(100.0, 0.0, 0.0))])[0]
    assert rec["closing_speed_mps"] == pytest.approx(100.0, abs=1e-9)
    assert rec["range_m"] == pytest.approx(3000.0, abs=1e-6)
    # both flying toward each other along the 3-4-5 line: 30 + 20 = 50 m/s along the LOS
    rec = run([make_obs((3000.0, 4000.0, 0.0), own_vel=(18.0, 24.0, 0.0), tgt_vel=(-12.0, -16.0, 0.0))])[0]
    assert rec["closing_speed_mps"] == pytest.approx(50.0, abs=1e-9)
    assert rec["los_rate_mag_radps"] == pytest.approx(0.0, abs=1e-12)


def test_req4_endtoend_closing_speed_with_vertical_component():
    """Req 4, end to end: climbing target above, own descending toward it -> vertical closing counted with the right sign."""
    # target 3000 m straight up (NED r = [0,0,-3000]); own climbs at 40 m/s (vd=-40)
    rec = run([make_obs((0.0, 0.0, 3000.0), own_vel=(0.0, 0.0, -40.0))])[0]
    assert rec["closing_speed_mps"] == pytest.approx(40.0, abs=1e-9)


def test_req5_pure_opening_speed_negative():
    """Req 5, pure function: target receding along the LOS at 50 m/s -> Vc = -50."""
    r, R, v_rel, vc, w = rm.relative_state(
        np.zeros(3), np.zeros(3), np.array([3000.0, 4000.0, 0.0]), np.array([30.0, 40.0, 0.0])
    )
    assert vc == pytest.approx(-50.0, abs=1e-12)


def test_req5_endtoend_opening_speed_negative():
    """Req 5, end to end: target flees north at 50 m/s / own flies away from it -> Vc negative with known value."""
    rec = run([make_obs((3000.0, 4000.0, 0.0), tgt_vel=(30.0, 40.0, 0.0))])[0]
    assert rec["closing_speed_mps"] == pytest.approx(-50.0, abs=1e-9)
    # own aircraft flying away from the target (target is north, own flies south at 100)
    rec = run([make_obs((3000.0, 0.0, 0.0), own_vel=(-100.0, 0.0, 0.0))])[0]
    assert rec["closing_speed_mps"] == pytest.approx(-100.0, abs=1e-9)


# --------------------------------------------------------------------------
# Req 6: lateral relative motion -> LOS rate
# --------------------------------------------------------------------------
# omega_LOS = (r x v_rel) / R^2. NED is right-handed (N x E = D, E x D = N,
# D x N = E). With the target due north (r along +N):
#   moving east  : N x E = +D  -> omega = +0.025 about Down (LOS bearing grows, clockwise seen from above)
#   moving west  : N x (-E) = -D -> omega = -0.025 about Down
#   climbing     : velocity along -D: N x (-D) = +E (since D x N = E and N x D = -E)
#                  -> omega = +0.025 about East (positive rotation about East lifts +N toward Up)
#   descending   : velocity along +D: N x D = -E -> omega = -0.025 about East
# magnitude = (perpendicular relative speed) / R = 50 / 2000 = 0.025 rad/s.


@pytest.mark.parametrize(
    "tgt_vel, expected",
    [
        ((0.0, 50.0, 0.0), (0.0, 0.0, 0.025)),    # moving east -> +Down
        ((0.0, -50.0, 0.0), (0.0, 0.0, -0.025)),  # moving west -> -Down
        ((0.0, 0.0, -50.0), (0.0, 0.025, 0.0)),   # climbing (vd < 0) -> +East
        ((0.0, 0.0, 50.0), (0.0, -0.025, 0.0)),   # descending -> -East
    ],
)
def test_req6_pure_target_due_north_lateral(tgt_vel, expected):
    """Req 6, pure function: target due north, lateral/vertical motion -> LOS-rate sign and magnitude."""
    r, R, v_rel, vc, w = rm.relative_state(
        np.zeros(3), np.zeros(3), np.array([2000.0, 0.0, 0.0]), np.array(tgt_vel)
    )
    np.testing.assert_allclose(w, expected, atol=1e-12)
    assert np.linalg.norm(w) == pytest.approx(0.025, abs=1e-12)
    assert vc == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "tgt_vel, expected",
    [
        ((0.0, 50.0, 0.0), (0.0, 0.0, 0.025)),
        ((0.0, -50.0, 0.0), (0.0, 0.0, -0.025)),
        ((0.0, 0.0, -50.0), (0.0, 0.025, 0.0)),
        ((0.0, 0.0, 50.0), (0.0, -0.025, 0.0)),
    ],
)
def test_req6_endtoend_target_due_north_lateral(tgt_vel, expected):
    """Req 6, end to end: target 2000 m due north, moving E / W / climbing / descending -> LOS-rate vector."""
    rec = run([make_obs((2000.0, 0.0, 0.0), tgt_vel=tgt_vel)])[0]
    np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), expected, atol=1e-9)
    assert rec["los_rate_mag_radps"] == pytest.approx(0.025, abs=1e-9)
    assert rec["closing_speed_mps"] == pytest.approx(0.0, abs=1e-9)


def test_req6_endtoend_target_overhead_moving_east():
    """Req 6: target straight above moving east -> omega about North (+0.025): +x rotation takes Up toward East."""
    # r = [0,0,-2000], v = [0,50,0]: r x v = [0*0-(-2000)*50, (-2000)*0-0*0, 0] = [1e5, 0, 0]; / 4e6
    rec = run([make_obs((0.0, 0.0, 2000.0), tgt_vel=(0.0, 50.0, 0.0))])[0]
    np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), (0.025, 0.0, 0.0), atol=1e-9)


def test_req6_endtoend_own_motion_flips_sign():
    """Req 6: own aircraft moving east past a stationary target north of it -> v_rel is west -> -Down."""
    rec = run([make_obs((2000.0, 0.0, 0.0), own_vel=(0.0, 50.0, 0.0))])[0]
    np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), (0.0, 0.0, -0.025), atol=1e-9)
    np.testing.assert_allclose(vec(rec, "relative_velocity_ned_mps"), (0.0, -50.0, 0.0), atol=1e-9)


def test_req6_endtoend_oblique_perpendicular_speed_over_range():
    """Req 6: target at NE 45 deg (R = 1414.2 m) moving east at 100 m/s -> |omega| = 100*sin45/R = 0.05 rad/s about +Down."""
    # hand: v_perp = 100*sin(45 deg) = 70.7107, R = 1000*sqrt(2) = 1414.2136 -> 0.05 exactly
    rec = run([make_obs((1000.0, 1000.0, 0.0), tgt_vel=(0.0, 100.0, 0.0))])[0]
    np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), (0.0, 0.0, 0.05), atol=1e-9)
    assert rec["los_rate_mag_radps"] == pytest.approx(0.05, abs=1e-9)
    # closing component: v_rel . r_hat = 100/sqrt2 east-ish, moving away -> Vc = -70.71
    assert rec["closing_speed_mps"] == pytest.approx(-100.0 / math.sqrt(2.0), abs=1e-9)


def test_req6_endtoend_magnitude_equals_perp_speed_over_range_random():
    """Req 6: for random geometry |omega| = |v_rel perpendicular to LOS| / R, and omega is orthogonal to r and v_rel."""
    rng = np.random.default_rng(6)
    for _ in range(20):
        offset = tuple(rng.uniform(-3000.0, 3000.0, size=3))
        own_v = rng.uniform(-150.0, 150.0, size=3)
        tgt_v = rng.uniform(-150.0, 150.0, size=3)
        rec = run([make_obs(offset, own_vel=own_v, tgt_vel=tgt_v)])[0]
        r = np.array([offset[0], offset[1], -offset[2]])
        R = np.linalg.norm(r)
        v_rel = tgt_v - own_v
        v_par = np.dot(v_rel, r / R) * (r / R)
        v_perp = np.linalg.norm(v_rel - v_par)
        assert rec["los_rate_mag_radps"] == pytest.approx(v_perp / R, rel=1e-8, abs=1e-12)
        w = vec(rec, "los_rate_ned_radps")
        assert abs(np.dot(w, r)) <= 1e-8 * max(1.0, np.linalg.norm(w) * R)
        assert abs(np.dot(w, v_rel)) <= 1e-8 * max(1.0, np.linalg.norm(w) * np.linalg.norm(v_rel))


# --------------------------------------------------------------------------
# Req 7: first-frame acceleration initialisation
# --------------------------------------------------------------------------


def test_req7_pure_first_sample_has_no_spike():
    """Req 7, pure function: no previous sample -> a_raw = 0 and the filter is left untouched (no spike)."""
    a_raw, a_filt = rm.target_acceleration(np.array([300.0, -80.0, 20.0]), None, np.zeros(3), 0.2, DT)
    np.testing.assert_array_equal(a_raw, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(a_filt, [0.0, 0.0, 0.0])
    # with a leftover filter value it must be returned unchanged, not decayed or jumped
    _, a_filt = rm.target_acceleration(np.array([300.0, -80.0, 20.0]), None, np.array([1.0, 2.0, 3.0]), 0.2, DT)
    np.testing.assert_array_equal(a_filt, [1.0, 2.0, 3.0])


def test_req7_pure_second_sample_is_finite_difference():
    """Req 7, pure function: a_raw = (v[k]-v[k-1])/dt with dt = 1/60; EMA hand value."""
    v_prev = np.array([0.5, 2.0, 4.0])
    v_new = np.array([1.0, 2.0, 3.0])
    a_raw, a_filt = rm.target_acceleration(v_new, v_prev, np.array([4.0, 4.0, 4.0]), 0.25, DT)
    np.testing.assert_allclose(a_raw, [30.0, 0.0, -60.0], atol=1e-9)  # 0.5*60, 0, -1*60
    np.testing.assert_allclose(a_filt, [10.5, 3.0, -12.0], atol=1e-9)  # .25*a + .75*4


def test_req7_endtoend_first_record_zero_second_is_finite_difference():
    """Req 7, end to end: first record a_raw = a_filt = 0 despite a large target speed; second a_raw = dv/dt."""
    v0 = np.array([250.0, -120.0, 40.0])  # large, in m/s
    dv = np.array([0.1, -0.2, 0.05])
    obs = [make_obs((3000.0, 0.0, 0.0), tgt_vel=v0), make_obs((3000.0, 0.0, 0.0), tgt_vel=v0 + dv)]
    recs = run(obs)
    np.testing.assert_array_equal(vec(recs[0], "target_accel_raw_ned_mps2"), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(vec(recs[0], "target_accel_filt_ned_mps2"), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(vec(recs[1], "target_accel_raw_ned_mps2"), dv * 60.0, atol=1e-6)  # [6, -12, 3]
    np.testing.assert_allclose(vec(recs[1], "target_accel_raw_ned_mps2"), [6.0, -12.0, 3.0], atol=1e-6)
    # default alpha = 0.2
    np.testing.assert_allclose(vec(recs[1], "target_accel_filt_ned_mps2"), 0.2 * dv * 60.0, atol=1e-6)


def test_req7_endtoend_reset_clears_history():
    """Req 7: reset() clears velocity history and filter: first sample of the next round again has zero acceleration."""
    core = make_core()
    feed(core, [make_obs((3000.0, 0.0, 0.0), tgt_vel=(200.0 + 3.0 * k, 0.0, 0.0)) for k in range(8)])  # accelerating target, filter becomes non-zero
    assert np.linalg.norm(vec(core._state["rms_buffer"][-1], "target_accel_filt_ned_mps2")) > 1.0
    core.reset(1, INIT)
    assert core._state["rms_buffer"] == []
    assert core._state["rms_tick_count"] == 0
    assert core._state["rms_ok"] is True and core._state["rms_error"] is None
    core.act(make_obs((3000.0, 0.0, 0.0), tgt_vel=(-50.0, 90.0, 10.0)))  # very different velocity
    rec = assert_healthy(core, 1)[0]
    assert rec["tick"] == 1
    np.testing.assert_array_equal(vec(rec, "target_accel_raw_ned_mps2"), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(vec(rec, "target_accel_filt_ned_mps2"), [0.0, 0.0, 0.0])


# --------------------------------------------------------------------------
# Req 8: constant target acceleration
# --------------------------------------------------------------------------


def test_req8_pure_constant_acceleration_closed_form():
    """Req 8, pure function: a_raw = a from sample 2 on, a_filt(k) = a*(1-(1-alpha)^(k-1))."""
    a = np.array([3.0, -2.0, 1.0])
    alpha = 0.3
    v_prev, a_filt = None, np.zeros(3)
    v0 = np.array([100.0, 20.0, -5.0])
    for k in range(1, 13):
        v = v0 + a * (k - 1) * DT
        a_raw, a_filt = rm.target_acceleration(v, v_prev, a_filt, alpha, DT)
        v_prev = v
        if k == 1:
            np.testing.assert_array_equal(a_raw, 0.0)
        else:
            np.testing.assert_allclose(a_raw, a, atol=1e-9)
        np.testing.assert_allclose(a_filt, a * (1.0 - (1.0 - alpha) ** (k - 1)), atol=1e-9)


@pytest.mark.parametrize("alpha", [0.2, 0.35, 0.8])
def test_req8_endtoend_constant_acceleration(alpha):
    """Req 8, end to end: constant NED acceleration (m/s^2, fed in ft/s) -> a_raw = a from tick 2, EMA closed form."""
    a = np.array([3.0, -2.0, 1.0])
    v0 = np.array([180.0, 30.0, -10.0])
    n = 14
    obs = [make_obs((3000.0, 500.0, 200.0), tgt_vel=v0 + a * k * DT) for k in range(n)]
    recs = run(obs, rms_accel_ema_alpha=alpha)
    assert len(recs) == n
    for i, rec in enumerate(recs):
        k = i + 1  # 1-based tick
        if k == 1:
            np.testing.assert_array_equal(vec(rec, "target_accel_raw_ned_mps2"), 0.0)
            np.testing.assert_array_equal(vec(rec, "target_accel_filt_ned_mps2"), 0.0)
        else:
            np.testing.assert_allclose(vec(rec, "target_accel_raw_ned_mps2"), a, atol=1e-6)
            np.testing.assert_allclose(
                vec(rec, "target_accel_filt_ned_mps2"), a * (1.0 - (1.0 - alpha) ** (k - 1)), atol=1e-6
            )


# --------------------------------------------------------------------------
# Req 9: EMA behaviour and configuration
# --------------------------------------------------------------------------


def test_req9_pure_alpha_one_reproduces_raw_and_small_alpha_smooths():
    """Req 9, pure function: alpha = 1 gives a_filt == a_raw every sample; alpha < 1 lags behind."""
    rng = np.random.default_rng(9)
    vs = np.cumsum(rng.normal(scale=0.3, size=(30, 3)), axis=0) + 200.0
    v_prev, af1, af2 = None, np.zeros(3), np.zeros(3)
    for v in vs:
        raw1, af1 = rm.target_acceleration(v, v_prev, af1, 1.0, DT)
        raw2, af2 = rm.target_acceleration(v, v_prev, af2, 0.25, DT)
        v_prev = v
        np.testing.assert_allclose(af1, raw1, atol=1e-12)
    # independent EMA over the same data
    ref, prev = np.zeros(3), None
    for v in vs:
        if prev is not None:
            ref = 0.25 * ((v - prev) / DT) + 0.75 * ref
        prev = v
    np.testing.assert_allclose(af2, ref, atol=1e-9)


def test_req9_endtoend_alpha_one_equals_raw():
    """Req 9, end to end: rms_accel_ema_alpha = 1.0 -> a_filt equals a_raw exactly at every tick."""
    rng = np.random.default_rng(91)
    vs = np.cumsum(rng.normal(scale=0.2, size=(25, 3)), axis=0) + np.array([200.0, 0.0, 0.0])
    recs = run([make_obs((3000.0, 0.0, 0.0), tgt_vel=v) for v in vs], rms_accel_ema_alpha=1.0)
    for rec in recs:
        np.testing.assert_allclose(
            vec(rec, "target_accel_filt_ned_mps2"), vec(rec, "target_accel_raw_ned_mps2"), atol=1e-12
        )
    # and a_raw is the plain finite difference of the NED m/s velocities fed in
    for i in range(1, len(vs)):
        np.testing.assert_allclose(
            vec(recs[i], "target_accel_raw_ned_mps2"), (vs[i] - vs[i - 1]) / DT, atol=1e-6
        )


@pytest.mark.parametrize("alpha", [0.1, 0.5])
def test_req9_endtoend_step_response_matches_closed_form(alpha):
    """Req 9, end to end: acceleration step -> a_filt(m ticks after the step) = a*(1-(1-alpha)^m), alpha read from the config."""
    a = np.array([0.0, 4.0, -2.0])
    v_const = np.array([150.0, 10.0, 0.0])
    t_step = 6  # velocity constant through tick 6, accelerating from tick 7
    obs = []
    for k in range(1, 21):
        steps = max(0, k - t_step)
        obs.append(make_obs((3000.0, 0.0, 0.0), tgt_vel=v_const + a * steps * DT))
    recs = run(obs, rms_accel_ema_alpha=alpha)
    for i, rec in enumerate(recs):
        k = i + 1
        m = max(0, k - t_step)
        np.testing.assert_allclose(vec(rec, "target_accel_filt_ned_mps2"), a * (1.0 - (1.0 - alpha) ** m), atol=1e-6)
    # a smaller alpha really is smoother: compare with the alpha = 0.5 / 0.1 pair at the same tick
    slow = run(obs, rms_accel_ema_alpha=0.1)[10]
    fast = run(obs, rms_accel_ema_alpha=0.5)[10]
    assert np.linalg.norm(vec(slow, "target_accel_filt_ned_mps2")) < np.linalg.norm(
        vec(fast, "target_accel_filt_ned_mps2")
    )


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5, float("nan")])
def test_req9_invalid_alpha_marks_shadow_failed_without_raising(alpha):
    """Req 9: invalid rms_accel_ema_alpha (0, negative, > 1) never raises out of act(); rms_ok False and rms_error names the field."""
    cfg_kw = dict(rms_accel_ema_alpha=alpha)
    core = make_core(**cfg_kw)
    reference = _BfmV1Core(BfmV1Config())  # shadow off
    reference.reset(0, INIT)
    for k in range(5):
        o = make_obs((3000.0, 200.0, 100.0), tgt_vel=(100.0 + k, 0.0, 0.0))
        shadow_action = core.act(o)  # must not raise
        plain_action = reference.act(o)
        np.testing.assert_array_equal(shadow_action, plain_action)  # live action untouched
    st = core._state
    assert st["rms_ok"] is False
    assert "rms_accel_ema_alpha" in st["rms_error"]
    buf = st["rms_buffer"]
    assert len(buf) == 1  # one failure record, shadow disabled for the rest of the round
    assert buf[0]["shadow_ok"] is False
    assert "rms_accel_ema_alpha" in buf[0]["shadow_error"]
    # reset() re-arms the shadow for a new round
    core.reset(0, INIT)
    assert core._state["rms_ok"] is True and core._state["rms_buffer"] == []


def test_req9_alpha_boundary_one_is_valid():
    """Req 9: alpha exactly 1.0 is a valid coefficient (shadow stays healthy)."""
    core = make_core(rms_accel_ema_alpha=1.0)
    core.act(make_obs((3000.0, 0.0, 0.0)))
    assert_healthy(core, 1)


# --------------------------------------------------------------------------
# Req 10: zero-acceleration prediction
# --------------------------------------------------------------------------


def test_req10_pure_predict_position_zero_acceleration():
    """Req 10, pure function: p_pred = p + v*tau when a = 0 (hand numbers)."""
    p = np.array([100.0, 200.0, -300.0])
    v = np.array([10.0, -20.0, 5.0])
    np.testing.assert_allclose(rm.predict_position(p, v, np.zeros(3), 2.0), [120.0, 160.0, -290.0], atol=1e-12)
    np.testing.assert_allclose(rm.predict_position(p, v, np.zeros(3), 0.0), p, atol=1e-12)


@pytest.mark.parametrize("tau", [0.5, 1.0, 2.5])
def test_req10_endtoend_zero_acceleration_prediction_direction(tau):
    """Req 10, end to end: predicted direction = unit(p_target + v*tau - p_own); horizon comes from rms_pred_horizon_s."""
    offset = (2500.0, -600.0, 300.0)
    tv = (-80.0, 150.0, -20.0)
    ov = (70.0, 0.0, 0.0)
    recs = run([make_obs(offset, own_vel=ov, tgt_vel=tv)] * 4, rms_pred_horizon_s=tau)
    assert len(recs) == 4  # Gap G1: the loop below must not be vacuous
    r = np.array([2500.0, -600.0, -300.0])
    # constant velocity -> a_filt = 0, prediction ignores own velocity entirely
    expected = unit(r + np.array(tv) * tau)
    for rec in recs:
        assert rec["prediction_horizon_s"] == pytest.approx(tau, abs=1e-15)
        np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), expected, atol=1e-9)
        np.testing.assert_allclose(vec(rec, "direct_direction_ned"), unit(r), atol=1e-9)


def test_req10_endtoend_default_horizon_is_one_second():
    """Req 10: default BfmV1Config.rms_pred_horizon_s is 1.0 s and is what the record reports."""
    assert BfmV1Config().rms_pred_horizon_s == 1.0
    rec = run([make_obs((2000.0, 0.0, 0.0), tgt_vel=(0.0, 100.0, 0.0))])[0]
    assert rec["prediction_horizon_s"] == 1.0
    np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), unit([2000.0, 100.0, 0.0]), atol=1e-9)


def test_req10_endtoend_horizon_zero_gives_direct_direction():
    """Req 10: horizon 0 -> predicted direction == direct direction (also with a non-zero filtered acceleration)."""
    a = np.array([5.0, -3.0, 2.0])
    obs = [make_obs((2500.0, 700.0, 150.0), tgt_vel=np.array([100.0, 60.0, 0.0]) + a * k * DT) for k in range(8)]
    recs = run(obs, rms_pred_horizon_s=0.0)
    assert np.linalg.norm(vec(recs[-1], "target_accel_filt_ned_mps2")) > 0.5
    for rec in recs:
        np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), vec(rec, "direct_direction_ned"), atol=1e-12)
        assert rec["prediction_horizon_s"] == 0.0


# --------------------------------------------------------------------------
# Req 11: constant-acceleration prediction
# --------------------------------------------------------------------------


def test_req11_pure_predict_position_constant_acceleration():
    """Req 11, pure function: p + v*tau + 0.5*a*tau^2 (hand numbers, tau = 2)."""
    p = np.array([100.0, 200.0, -300.0])
    v = np.array([10.0, -20.0, 5.0])
    a = np.array([2.0, 0.0, -4.0])
    # 100+20+4, 200-40+0, -300+10-8
    np.testing.assert_allclose(rm.predict_position(p, v, a, 2.0), [124.0, 160.0, -298.0], atol=1e-12)
    # linearity in a, quadratic in tau
    np.testing.assert_allclose(rm.predict_position(p, v, a, 1.0), [111.0, 180.0, -297.0], atol=1e-12)


def test_req11_endtoend_prediction_with_known_acceleration_alpha_one():
    """Req 11, end to end: a_filt = a (alpha=1) -> p_pred = p + v*tau + 0.5*a*tau^2; direction from the own current position."""
    a = np.array([6.0, -4.0, 2.0])
    v0 = np.array([100.0, 40.0, -10.0])
    tau = 2.0
    n = 6
    obs = [make_obs((2500.0, 300.0, 400.0), tgt_vel=v0 + a * k * DT) for k in range(n)]
    recs = run(obs, rms_accel_ema_alpha=1.0, rms_pred_horizon_s=tau)
    r = np.array([2500.0, 300.0, -400.0])
    for i in range(1, n):  # tick 1 has no acceleration estimate yet
        v_k = v0 + a * i * DT
        p_pred_rel = r + v_k * tau + 0.5 * a * tau ** 2
        np.testing.assert_allclose(vec(recs[i], "predicted_direction_ned"), unit(p_pred_rel), atol=1e-8)
    # tick 1: no estimate, falls back to constant-velocity prediction
    np.testing.assert_allclose(
        vec(recs[0], "predicted_direction_ned"), unit(r + v0 * tau), atol=1e-8
    )


def test_req11_endtoend_prediction_uses_filtered_not_raw_acceleration():
    """Req 11, end to end: with alpha < 1 the prediction uses a_filt (closed form), not a_raw."""
    a = np.array([60.0, -40.0, 20.0])  # large, so filtered and raw predictions differ clearly
    v0 = np.array([100.0, 40.0, -10.0])
    alpha, tau = 0.2, 3.0
    n = 9
    obs = [make_obs((2500.0, 300.0, 400.0), tgt_vel=v0 + a * k * DT) for k in range(n)]
    recs = run(obs, rms_accel_ema_alpha=alpha, rms_pred_horizon_s=tau)
    r = np.array([2500.0, 300.0, -400.0])
    for i in range(n):
        k = i + 1
        a_filt = a * (1.0 - (1.0 - alpha) ** (k - 1))
        v_k = v0 + a * i * DT
        expected = unit(r + v_k * tau + 0.5 * a_filt * tau ** 2)
        np.testing.assert_allclose(vec(recs[i], "predicted_direction_ned"), expected, atol=1e-8)
    raw_based = unit(r + (v0 + a * (n - 1) * DT) * tau + 0.5 * a * tau ** 2)
    assert angle_deg(vec(recs[-1], "predicted_direction_ned"), raw_based) > 0.5


# --------------------------------------------------------------------------
# Req 12: blend endpoint behaviour
# --------------------------------------------------------------------------


def test_req12_pure_blend_factor_endpoints_and_midpoint():
    """Req 12, pure function: w = 0 at/below near, 1 at/above far, 0.5 at the midpoint (hand values)."""
    near, far = 1000.0, 2000.0
    assert rm.blend_factor(0.0, near, far) == 0.0
    assert rm.blend_factor(500.0, near, far) == 0.0
    assert rm.blend_factor(1000.0, near, far) == 0.0
    assert rm.blend_factor(1500.0, near, far) == pytest.approx(0.5, abs=1e-15)
    assert rm.blend_factor(2000.0, near, far) == 1.0
    assert rm.blend_factor(5000.0, near, far) == 1.0
    # documented smoothstep shape: quarter / three-quarter points (3s^2 - 2s^3)
    assert rm.blend_factor(1250.0, near, far) == pytest.approx(0.15625, abs=1e-15)
    assert rm.blend_factor(1750.0, near, far) == pytest.approx(0.84375, abs=1e-15)
    # non-default near/far
    assert rm.blend_factor(300.0, 300.0, 700.0) == 0.0
    assert rm.blend_factor(500.0, 300.0, 700.0) == pytest.approx(0.5, abs=1e-15)
    assert rm.blend_factor(700.0, 300.0, 700.0) == 1.0


def test_req12_pure_blend_direction_endpoints_and_midpoint():
    """Req 12, pure function: w=0 -> direct, w=1 -> predicted, w=0.5 -> normalized average."""
    d = np.array([1.0, 0.0, 0.0])
    p = np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(rm.blend_direction(d, p, 0.0), d, atol=1e-15)
    np.testing.assert_allclose(rm.blend_direction(d, p, 1.0), p, atol=1e-15)
    np.testing.assert_allclose(rm.blend_direction(d, p, 0.5), [1 / math.sqrt(2), 1 / math.sqrt(2), 0.0], atol=1e-15)
    # always a unit vector
    for w in (0.1, 0.3, 0.77):
        assert np.linalg.norm(rm.blend_direction(d, p, w)) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("near, far", [(1000.0, 2000.0), (800.0, 2400.0)])
def test_req12_endtoend_endpoints_and_midpoint(near, far):
    """Req 12, end to end: blended direction == direct at/below near, == predicted at/above far, 0.5 mix at the midpoint; near/far from the config."""
    tau = 2.0
    tv = (0.0, 150.0, 0.0)  # lateral target velocity so prediction differs from direct
    mid = 0.5 * (near + far)
    cases = [
        (near - 300.0, 0.0),
        (near, 0.0),
        (mid, 0.5),
        (far, 1.0),
        (far + 700.0, 1.0),
    ]
    for rng_m, w_expected in cases:
        rec = run(
            [make_obs((rng_m, 0.0, 0.0), tgt_vel=tv)],
            rms_blend_near_m=near,
            rms_blend_far_m=far,
            rms_pred_horizon_s=tau,
        )[0]
        r = np.array([rng_m, 0.0, 0.0])
        d_direct = unit(r)
        d_pred = unit(r + np.array(tv) * tau)
        assert rec["blend_factor"] == pytest.approx(w_expected, abs=1e-9)
        expected = unit((1.0 - w_expected) * d_direct + w_expected * d_pred)
        np.testing.assert_allclose(vec(rec, "blended_direction_ned"), expected, atol=1e-8)
        if w_expected == 0.0:
            np.testing.assert_allclose(vec(rec, "blended_direction_ned"), d_direct, atol=1e-8)
        if w_expected == 1.0:
            np.testing.assert_allclose(vec(rec, "blended_direction_ned"), d_pred, atol=1e-8)
        assert np.linalg.norm(vec(rec, "blended_direction_ned")) == pytest.approx(1.0, abs=1e-12)


def test_req12_endtoend_config_fields_are_read():
    """Req 12: changing rms_blend_near_m / rms_blend_far_m changes the factor at a fixed range (1500 m)."""
    obs = [make_obs((1500.0, 0.0, 0.0), tgt_vel=(0.0, 100.0, 0.0))]
    assert run(obs, rms_blend_near_m=1000.0, rms_blend_far_m=2000.0)[0]["blend_factor"] == pytest.approx(0.5, abs=1e-9)
    assert run(obs, rms_blend_near_m=200.0, rms_blend_far_m=1500.0)[0]["blend_factor"] == pytest.approx(1.0, abs=1e-9)
    assert run(obs, rms_blend_near_m=1500.0, rms_blend_far_m=2500.0)[0]["blend_factor"] == pytest.approx(0.0, abs=1e-9)
    assert BfmV1Config().rms_blend_near_m == 1000.0 and BfmV1Config().rms_blend_far_m == 2000.0


@pytest.mark.parametrize("near, far", [(2000.0, 1000.0), (1000.0, 1000.0)])
def test_req12_far_not_above_near_is_reported_as_failure(near, far):
    """Req 12: far <= near is a shadow failure (rms_ok False, message names the field), never an exception out of act()."""
    core = make_core(rms_blend_near_m=near, rms_blend_far_m=far)
    for _ in range(3):
        core.act(make_obs((1500.0, 0.0, 0.0), tgt_vel=(0.0, 100.0, 0.0)))  # must not raise
    st = core._state
    assert st["rms_ok"] is False
    assert "rms_blend_far_m" in st["rms_error"]
    assert len(st["rms_buffer"]) == 1 and st["rms_buffer"][0]["shadow_ok"] is False


# --------------------------------------------------------------------------
# Req 13: blend continuity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("near, far", [(1000.0, 2000.0), (200.0, 5000.0)])
def test_req13_pure_blend_factor_monotonic_and_bounded_step(near, far):
    """Req 13, pure function: fine sweep across both endpoints -> monotonic non-decreasing, in [0,1], bounded step (no jump)."""
    step = 0.25
    ranges = np.arange(near - 500.0, far + 500.0 + step, step)
    ranges = ranges[ranges >= 0.0]
    w = np.array([rm.blend_factor(float(r), near, far) for r in ranges])
    assert np.all(w >= 0.0) and np.all(w <= 1.0)
    d = np.diff(w)
    assert np.all(d >= -1e-15)  # monotonic non-decreasing
    # a smooth S-curve of width (far-near) has slope <= 1.5/(far-near); a jump would break this
    assert np.max(d) <= 1.5 * step / (far - near) * (1.0 + 1e-9)
    # continuity across both endpoints: sample either side
    for edge in (near, far):
        lo = rm.blend_factor(edge - 1e-6, near, far)
        hi = rm.blend_factor(edge + 1e-6, near, far)
        assert abs(hi - lo) < 1e-6
    # transitions really happen between the endpoints
    assert w[0] == 0.0 and w[-1] == 1.0
    assert np.count_nonzero((w > 0.0) & (w < 1.0)) > 0.9 * (far - near) / step


def test_req13_endtoend_factor_and_blended_direction_continuous_across_endpoints():
    """Req 13, end to end: 1 m range sweep from below near to above far -> w monotonic with no jump and blended direction changes continuously."""
    near, far = 1000.0, 2000.0
    tau = 3.0
    tv = (0.0, 300.0, 0.0)
    ranges = np.arange(700.0, 2300.0 + 1.0, 1.0)
    obs = [make_obs((float(r), 0.0, 0.0), tgt_vel=tv) for r in ranges]  # fixed bearing, constant velocity
    recs = run(obs, rms_blend_near_m=near, rms_blend_far_m=far, rms_pred_horizon_s=tau)
    assert len(recs) == len(ranges)
    w = np.array([rec["blend_factor"] for rec in recs])
    assert np.all(np.diff(w) >= -1e-12)
    assert np.max(np.diff(w)) <= 1.5 / (far - near) * 1.0 * 1.001 + 1e-9
    # both endpoints: no step across them (smoothstep has zero slope there)
    i_near = int(np.argmin(np.abs(ranges - near)))
    i_far = int(np.argmin(np.abs(ranges - far)))
    assert w[i_near - 1] == pytest.approx(0.0, abs=1e-9)
    assert w[i_near] == pytest.approx(0.0, abs=1e-9)
    assert w[i_near + 1] < 1e-5
    assert w[i_far + 1] == pytest.approx(1.0, abs=1e-9)
    assert w[i_far] == pytest.approx(1.0, abs=1e-9)
    assert 1.0 - w[i_far - 1] < 1e-5
    # blended direction: bounded angular step per 1 m of range
    blend = np.array([vec(rec, "blended_direction_ned") for rec in recs])
    steps_deg = np.array([angle_deg(blend[i], blend[i + 1]) for i in range(len(blend) - 1)])
    assert steps_deg.max() < 0.1
    # ... while the sweep as a whole does move the direction a lot (so the bound above is meaningful)
    swing = angle_deg(blend[0], blend[-1])
    assert swing > 10.0
    # at 'near' the blend is pure direct direction (fixed bearing): no motion on either side of the edge
    for i in (i_near - 2, i_near - 1, i_near):
        assert steps_deg[i] < 1e-3
    # at 'far' the blend becomes pure predicted direction, which itself drifts with range;
    # the step must continue smoothly across the edge (no kink/jump larger than the drift change)
    assert abs(steps_deg[i_far - 1] - steps_deg[i_far]) < 0.005
    assert abs(steps_deg[i_far] - steps_deg[i_far + 1]) < 0.005


# --------------------------------------------------------------------------
# Req 14: very small range
# --------------------------------------------------------------------------


def test_req14_pure_tiny_vectors_have_no_direction():
    """Req 14, pure function: |v| <= 1e-6 -> zero unit vector, Vc = 0, omega = 0, no NaN."""
    np.testing.assert_array_equal(rm.unit_or_zero(np.zeros(3)), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(rm.unit_or_zero(np.array([1e-6, 0.0, 0.0])), [0.0, 0.0, 0.0])  # boundary: not above
    np.testing.assert_array_equal(rm.unit_or_zero(np.array([0.0, 5e-7, 0.0])), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(rm.unit_or_zero(np.array([2e-6, 0.0, 0.0])), [1.0, 0.0, 0.0], atol=1e-12)
    for r in (np.zeros(3), np.array([1e-6, 0.0, 0.0]), np.array([0.0, 3e-7, -4e-7])):
        _, R, v_rel, vc, w = rm.relative_state(np.zeros(3), np.array([50.0, 0.0, 0.0]), r, np.array([-10.0, 20.0, 5.0]))
        assert R <= 1e-6
        assert vc == 0.0
        np.testing.assert_array_equal(w, [0.0, 0.0, 0.0])
        assert np.all(np.isfinite(v_rel))
    # just above the threshold the quantities are real numbers again (finite, large)
    _, R, _, vc, w = rm.relative_state(
        np.zeros(3), np.array([50.0, 0.0, 0.0]), np.array([0.0, 0.0, -2e-6]), np.array([-10.0, 20.0, 5.0])
    )
    assert R == pytest.approx(2e-6, abs=1e-15)
    assert vc == pytest.approx(5.0, abs=1e-6)  # v_rel = [-60,20,5], r_hat = [0,0,-1] -> -(-5) = 5
    np.testing.assert_allclose(w, [20.0 / 2e-6, 60.0 / 2e-6, 0.0], rtol=1e-9)


@pytest.mark.parametrize("up_m", [0.0, 1e-9, 5e-7, 9e-7])
def test_req14_endtoend_range_at_or_below_threshold(up_m):
    """Req 14, end to end: R = 0 and R < 1e-6 m -> no exception, rms_ok True, all numbers finite, Vc / omega / direct direction are zeros."""
    own_v = (50.0, 0.0, 0.0)
    tgt_v = (-10.0, 20.0, 5.0)
    core = make_core()
    obs = make_obs((0.0, 0.0, up_m), own_vel=own_v, tgt_vel=tgt_v)
    for _ in range(3):
        core.act(obs)
    recs = assert_healthy(core, 3)
    for rec in recs:
        assert rec["shadow_ok"] is True
        assert all(math.isfinite(x) for x in all_numbers(rec))
        assert rec["range_m"] <= 1e-6
        assert rec["closing_speed_mps"] == 0.0
        assert rec["los_rate_mag_radps"] == 0.0
        np.testing.assert_array_equal(vec(rec, "los_rate_ned_radps"), [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(vec(rec, "direct_direction_ned"), [0.0, 0.0, 0.0])
        # relative velocity is still reported (it does not depend on the range)
        np.testing.assert_allclose(vec(rec, "relative_velocity_ned_mps"), [-60.0, 20.0, 5.0], atol=1e-9)


def test_req14_endtoend_just_above_threshold_is_finite_and_directional():
    """Req 14, end to end: R = 2e-6 m (just above 1e-6) -> finite numbers, direction = straight up (NED -z), omega = (20/R, 60/R, 0)."""
    obs = make_obs((0.0, 0.0, 2e-6), own_vel=(50.0, 0.0, 0.0), tgt_vel=(-10.0, 20.0, 5.0))
    core = make_core()
    core.act(obs)
    rec = assert_healthy(core, 1)[0]
    assert all(math.isfinite(x) for x in all_numbers(rec))
    assert rec["range_m"] == pytest.approx(2e-6, rel=2e-3)
    np.testing.assert_allclose(vec(rec, "direct_direction_ned"), [0.0, 0.0, -1.0], atol=1e-9)
    R = rec["range_m"]
    np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), [20.0 / R, 60.0 / R, 0.0], rtol=1e-6)
    assert rec["closing_speed_mps"] == pytest.approx(5.0, abs=1e-6)


def test_req14_endtoend_tiny_range_does_not_poison_following_ticks():
    """Req 14: a zero-range tick followed by a normal tick leaves later records finite and correct."""
    obs = [
        make_obs((0.0, 0.0, 0.0), tgt_vel=(100.0, 0.0, 0.0)),
        make_obs((2000.0, 0.0, 0.0), tgt_vel=(100.0, 0.0, 0.0)),
        make_obs((2000.0, 0.0, 0.0), tgt_vel=(100.0, 0.0, 0.0)),
    ]
    recs = run(obs)
    assert all(math.isfinite(x) for rec in recs for x in all_numbers(rec))
    np.testing.assert_allclose(vec(recs[2], "direct_direction_ned"), [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(vec(recs[2], "target_accel_raw_ned_mps2"), 0.0, atol=1e-9)


# --------------------------------------------------------------------------
# Extra: body-frame conventions and sign of the two angular errors
# --------------------------------------------------------------------------


def test_extra_pure_direction_errors_sign_convention():
    """Extra: direction_errors_deg: +y (right of nose) -> + horizontal; -z (above nose) -> + vertical."""
    h, v = rm.direction_errors_deg(np.array([3.0, 1.0, 0.0]))
    assert h == pytest.approx(math.degrees(math.atan(1.0 / 3.0)), abs=1e-12) and v == pytest.approx(0.0, abs=1e-12)
    h, v = rm.direction_errors_deg(np.array([1.0, 0.0, -1.0]))
    assert h == pytest.approx(0.0, abs=1e-12) and v == pytest.approx(45.0, abs=1e-12)
    h, v = rm.direction_errors_deg(np.array([1.0, -1.0, 1.0]))
    assert h == pytest.approx(-45.0, abs=1e-12) and v == pytest.approx(-45.0, abs=1e-12)
    h, v = rm.direction_errors_deg(np.array([0.0, 1.0, 0.0]))
    assert h == pytest.approx(90.0, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs, offset, h_expected, v_expected",
    [
        # heading north, level: target 1000 m east of a 3000 m north line -> right of nose
        (dict(), (3000.0, 1000.0, 0.0), math.degrees(math.atan2(1000.0, 3000.0)), 0.0),
        # target above the nose
        (dict(), (3000.0, 0.0, 1000.0), 0.0, math.degrees(math.atan2(1000.0, 3000.0))),
        # heading east (psi=90): target north-east at 45 deg is 45 deg LEFT of the nose
        (dict(psi=90.0), (1000.0, 1000.0, 0.0), -45.0, 0.0),
        # heading east: target due east is dead ahead
        (dict(psi=90.0), (0.0, 2000.0, 0.0), 0.0, 0.0),
        # pitched up 10 deg, target level straight ahead -> 10 deg BELOW the nose
        (dict(theta=10.0), (3000.0, 0.0, 0.0), 0.0, -10.0),
        # rolled 90 deg right: sky is on the left -> target above-and-ahead appears left, none above
        (dict(phi=90.0), (3000.0, 0.0, 1000.0), -math.degrees(math.atan2(1000.0, 3000.0)), 0.0),
        # rolled 90 deg right: right wing down, canopy (-z body) points East -> an eastern target is ABOVE the nose
        (dict(phi=90.0), (3000.0, 1000.0, 0.0), 0.0, math.degrees(math.atan2(1000.0, 3000.0))),
        # heading south (psi=180): target north is dead behind, both angles are atan2(0,-1) = 180 deg
        (dict(psi=180.0), (1000.0, 0.0, 0.0), 180.0, 180.0),
    ],
)
def test_extra_endtoend_angular_error_hand_cases(kwargs, offset, h_expected, v_expected):
    """Extra: horizontal (+ right of nose) and vertical (+ above nose) errors for hand-derived attitude/target cases."""
    rec = run([make_obs(offset, **kwargs)])[0]
    h = rec["horizontal_error_deg"]
    # +/-180 are the same direction
    assert abs(((h - h_expected) + 180.0) % 360.0 - 180.0) < 1e-6
    v = rec["vertical_error_deg"]  # atan2(-0.0, -x) gives -180: same direction as +180
    assert abs(((v - v_expected) + 180.0) % 360.0 - 180.0) < 1e-6


def test_extra_endtoend_body_direction_matches_independent_dcm():
    """Extra: recorded body-frame direction == independent 3-2-1 DCM applied to the blended NED direction; angles follow from it."""
    rng = np.random.default_rng(14)
    for _ in range(25):
        psi, theta, phi = rng.uniform(-180, 180), rng.uniform(-60, 60), rng.uniform(-180, 180)
        offset = (rng.uniform(-3000, 3000), rng.uniform(-3000, 3000), rng.uniform(-800, 800))
        tv = rng.uniform(-200, 200, size=3)
        rec = run(
            [make_obs(offset, tgt_vel=tv, psi=psi, theta=theta, phi=phi)],
            rms_pred_horizon_s=1.5,
        )[0]
        d_blend_ned = vec(rec, "blended_direction_ned")
        b = dcm_ned_to_body(psi, theta, phi) @ d_blend_ned
        np.testing.assert_allclose(vec(rec, "blended_direction_body"), b, atol=1e-9)
        assert rec["horizontal_error_deg"] == pytest.approx(math.degrees(math.atan2(b[1], b[0])), abs=1e-7)
        assert rec["vertical_error_deg"] == pytest.approx(math.degrees(math.atan2(-b[2], b[0])), abs=1e-7)
        # target to the right of the nose <=> positive horizontal error; above <=> positive vertical error
        assert (rec["horizontal_error_deg"] > 0.0) == (b[1] > 0.0) or abs(b[1]) < 1e-12
        assert (rec["vertical_error_deg"] > 0.0) == (b[2] < 0.0) or abs(b[2]) < 1e-12


def test_extra_endtoend_full_pipeline_matches_numpy_reference():
    """Extra: random multi-tick scenario vs a from-the-spec NumPy reference (all vector/scalar fields)."""
    rng = np.random.default_rng(2026)
    alpha, tau, near, far = 0.3, 1.2, 900.0, 2600.0
    obs_seq = []
    for k in range(10):
        offset = (1800.0 + 40.0 * k, -900.0 + 25.0 * k, 300.0 - 10.0 * k)
        obs_seq.append(
            make_obs(
                offset,
                own_alt_m=4000.0,
                own_vel=(150.0, 30.0 - k, -5.0),
                tgt_vel=(120.0 - 2.0 * k, 60.0 + 3.0 * k, 8.0 * math.sin(k)),
                psi=35.0 + 2.0 * k, theta=-8.0, phi=20.0 - k,
            )
        )
    recs = run(obs_seq, rms_accel_ema_alpha=alpha, rms_pred_horizon_s=tau, rms_blend_near_m=near, rms_blend_far_m=far)
    assert len(recs) == len(obs_seq) == 10  # Gap G1: zip below must not silently truncate to nothing
    prev_vt, a_f = None, np.zeros(3)
    for i, (o, rec) in enumerate(zip(obs_seq, recs)):
        # own position origin: own lat/lon, sea level; target via flat-earth conversion
        n = math.radians(o[20] - o[0]) * EARTH_R
        e = math.radians(o[21] - o[1]) * EARTH_R * math.cos(math.radians(o[0]))
        p_own = np.array([0.0, 0.0, -o[2] * FT2M])
        p_t = np.array([n, e, -o[22] * FT2M])
        v_o, v_t = o[6:9] * FT2M, o[23:26] * FT2M
        r = p_t - p_own
        R = np.linalg.norm(r)
        v_rel = v_t - v_o
        a_raw = np.zeros(3) if prev_vt is None else (v_t - prev_vt) / DT
        if prev_vt is not None:
            a_f = alpha * a_raw + (1.0 - alpha) * a_f
        prev_vt = v_t
        p_pred = p_t + v_t * tau + 0.5 * a_f * tau ** 2
        d_dir, d_pr = r / R, unit(p_pred - p_own)
        w = smoothstep_w(R, near, far)
        d_bl = unit((1 - w) * d_dir + w * d_pr)
        b = dcm_ned_to_body(o[5], o[4], o[3]) @ d_bl
        assert rec["tick"] == i + 1
        assert rec["range_m"] == pytest.approx(R, abs=1e-6)
        assert rec["closing_speed_mps"] == pytest.approx(-np.dot(v_rel, r) / R, abs=1e-8)
        np.testing.assert_allclose(vec(rec, "relative_position_ned_m"), r, atol=1e-6)
        np.testing.assert_allclose(vec(rec, "relative_velocity_ned_mps"), v_rel, atol=1e-9)
        np.testing.assert_allclose(vec(rec, "los_rate_ned_radps"), np.cross(r, v_rel) / R ** 2, atol=1e-10)
        np.testing.assert_allclose(vec(rec, "target_accel_raw_ned_mps2"), a_raw, atol=1e-6)
        np.testing.assert_allclose(vec(rec, "target_accel_filt_ned_mps2"), a_f, atol=1e-6)
        np.testing.assert_allclose(vec(rec, "direct_direction_ned"), d_dir, atol=1e-9)
        np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), d_pr, atol=1e-9)
        assert rec["blend_factor"] == pytest.approx(w, abs=1e-9)
        np.testing.assert_allclose(vec(rec, "blended_direction_ned"), d_bl, atol=1e-9)
        np.testing.assert_allclose(vec(rec, "blended_direction_body"), b, atol=1e-9)
        assert rec["horizontal_error_deg"] == pytest.approx(math.degrees(math.atan2(b[1], b[0])), abs=1e-7)
        assert rec["vertical_error_deg"] == pytest.approx(math.degrees(math.atan2(-b[2], b[0])), abs=1e-7)


# --------------------------------------------------------------------------
# Extra: agreement with compute_geometry, schema, determinism, purity
# --------------------------------------------------------------------------


def test_extra_range_and_closing_speed_agree_with_compute_geometry():
    """Extra: record range_m / closing_speed_mps == bfm_v1.compute_geometry(obs, cfg).range_m / .closure_mps on the same obs."""
    cfg = BfmV1Config(relative_motion_shadow=True)
    rng = np.random.default_rng(77)
    for _ in range(15):
        offset = tuple(rng.uniform(-4000.0, 4000.0, size=3))
        o = make_obs(
            offset,
            own_vel=rng.uniform(-200, 200, size=3),
            tgt_vel=rng.uniform(-200, 200, size=3),
            psi=rng.uniform(-180, 180), theta=rng.uniform(-30, 30), phi=rng.uniform(-90, 90),
        )
        rec = run([o])[0]
        g = compute_geometry(o, cfg)
        assert rec["range_m"] == pytest.approx(g.range_m, abs=1e-9)
        assert rec["closing_speed_mps"] == pytest.approx(g.closure_mps, abs=1e-9)


def test_extra_record_schema_tick_and_time():
    """Extra: records carry exactly RECORD_KEYS, vectors are 3-tuples of float, tick is 1-based +1 per act(), t_s == tick/60."""
    obs = [make_obs((3000.0, 400.0, 100.0), own_vel=(150.0, 0.0, 0.0), tgt_vel=(100.0 + k, 5.0, 0.0)) for k in range(12)]
    recs = run(obs)
    assert len(recs) == 12
    vector_keys = {
        "relative_position_ned_m", "relative_velocity_ned_mps", "los_rate_ned_radps",
        "target_accel_raw_ned_mps2", "target_accel_filt_ned_mps2", "direct_direction_ned",
        "predicted_direction_ned", "blended_direction_ned", "blended_direction_body",
    }
    scalar_keys = {
        "t_s", "range_m", "closing_speed_mps", "los_rate_mag_radps", "prediction_horizon_s",
        "blend_factor", "horizontal_error_deg", "vertical_error_deg",
    }
    for i, rec in enumerate(recs):
        assert set(rec.keys()) == set(rm.RECORD_KEYS) and len(rec) == len(rm.RECORD_KEYS)
        assert rec["tick"] == i + 1 and isinstance(rec["tick"], int)
        assert abs(rec["t_s"] - rec["tick"] / 60.0) <= 1e-12
        for k in vector_keys:
            assert isinstance(rec[k], tuple) and len(rec[k]) == 3
            assert all(type(x) is float for x in rec[k]), k
        for k in scalar_keys:
            assert isinstance(rec[k], float), k
        assert rec["shadow_ok"] is True and rec["shadow_error"] is None
        assert rec["los_rate_mag_radps"] == pytest.approx(float(np.linalg.norm(rec["los_rate_ned_radps"])), abs=1e-15)


def test_extra_state_keys_created_by_reset_only_when_flag_on():
    """Extra: reset() creates exactly the STATE_KEYS when the flag is on and no rms_ key when it is off."""
    on = make_core()
    assert all(k in on._state for k in rm.STATE_KEYS)
    assert {k for k in on._state if k.startswith("rms_")} == set(rm.STATE_KEYS)
    off = _BfmV1Core(BfmV1Config())
    off.reset(0, INIT)
    assert not any(k.startswith("rms_") for k in off._state)
    off.act(make_obs((3000.0, 0.0, 0.0)))
    assert not any(k.startswith("rms_") for k in off._state)


def test_extra_determinism_same_sequence_same_buffers():
    """Extra: the same observation sequence fed to two fresh cores yields identical buffers (no wall clock / randomness)."""
    rng = np.random.default_rng(5)
    obs = [
        make_obs(
            (2000.0 + 10 * k, 300.0, 100.0),
            own_vel=rng.uniform(-100, 100, size=3),
            tgt_vel=rng.uniform(-100, 100, size=3),
            psi=10.0 * k, theta=3.0, phi=-5.0,
        )
        for k in range(20)
    ]
    a = run(obs, rms_accel_ema_alpha=0.4)
    b = run(obs, rms_accel_ema_alpha=0.4)
    assert len(a) == len(b) == 20
    assert a == b
    # a third run after a reset on the same core also reproduces it
    core = make_core(rms_accel_ema_alpha=0.4)
    feed(core, obs[:7])
    core.reset(0, INIT)
    assert feed(core, obs) == a


def test_extra_obs_is_not_mutated():
    """Extra: act() with the shadow on does not write into the observation vector."""
    o = make_obs((3000.0, 500.0, 200.0), own_vel=(100.0, 0.0, 0.0), tgt_vel=(-50.0, 10.0, 0.0), psi=20.0, theta=5.0, phi=-10.0)
    before = o.copy()
    core = make_core()
    feed(core, [o] * 3)  # Gap G1: the shadow really ran on this obs three times
    np.testing.assert_array_equal(o, before)


def test_extra_pure_functions_do_not_mutate_inputs():
    """Extra: pure functions leave their input arrays untouched."""
    p_own, v_own = np.array([1.0, 2.0, -3000.0]), np.array([10.0, 0.0, 0.0])
    p_t, v_t = np.array([1000.0, 20.0, -3100.0]), np.array([-5.0, 3.0, 1.0])
    snap = [x.copy() for x in (p_own, v_own, p_t, v_t)]
    rm.relative_state(p_own, v_own, p_t, v_t)
    rm.predict_position(p_t, v_t, np.array([1.0, 1.0, 1.0]), 1.0)
    rm.target_acceleration(v_t, v_own, np.zeros(3), 0.2, DT)
    rm.blend_direction(unit(p_t), unit(v_t), 0.3)
    for x, s in zip((p_own, v_own, p_t, v_t), snap):
        np.testing.assert_array_equal(x, s)


# ==========================================================================
# Hardening round (2026-10-05): gaps G1..G6 found by the independent verification
# ==========================================================================
# G1 (vacuity) is closed in the helpers run()/feed()/assert_healthy() above and by the
# explicit length assertions added to the end-to-end tests that loop or zip over records;
# test_g1_* below pin the helpers themselves.

NAN, INF = float("nan"), float("inf")
READ_INDICES = tuple(range(0, 9)) + tuple(range(20, 26))  # the obs fields the shadow reads
UNREAD_INDICES = (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
NONFINITE_VALUES = pytest.mark.parametrize("val", [NAN, INF, -INF], ids=["nan", "+inf", "-inf"])


def clean_obs(k: int) -> np.ndarray:
    """Tick-k observation of an accelerating target (so the EMA filter is non-zero from tick 2)."""
    return make_obs(
        (3000.0 + 10.0 * k, 200.0, 100.0),
        own_vel=(150.0, 5.0, -2.0),
        tgt_vel=(100.0 + 3.0 * k, 5.0, 1.0),
        psi=20.0, theta=3.0, phi=-5.0,
    )


def all_finite(rec) -> bool:
    return all(math.isfinite(x) for x in all_numbers(rec))


def filter_state(core: _BfmV1Core):
    st = core._state
    prev = st["rms_prev_target_vel_ned"]
    return (None if prev is None else np.array(prev, copy=True)), np.array(st["rms_accel_filt_ned"], copy=True)


def assert_filter_state_equal(before, after):
    assert (before[0] is None) == (after[0] is None)
    if before[0] is not None:
        np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1], before[1])


def assert_failure_record(core: _BfmV1Core, tick: int, contains: str):
    """Gap G5: contents of the one failure record at the end of the buffer."""
    st = core._state
    assert st["rms_ok"] is False
    rec = st["rms_buffer"][-1]
    assert set(rec.keys()) == set(rm.RECORD_KEYS) and len(rec) == len(rm.RECORD_KEYS)
    assert rec["tick"] == tick and type(rec["tick"]) is int
    assert isinstance(rec["t_s"], float) and abs(rec["t_s"] - tick / 60.0) <= 1e-12
    assert rec["shadow_ok"] is False
    assert isinstance(rec["shadow_error"], str) and rec["shadow_error"] == st["rms_error"]
    assert contains in rec["shadow_error"]
    for k in rm.RECORD_KEYS:
        if k not in ("tick", "t_s", "shadow_ok", "shadow_error"):
            assert rec[k] is None, k
    return rec


# --- G1: the helpers refuse a silent shadow --------------------------------


def test_g1_helper_run_fails_when_shadow_is_off():
    """Gap G1: assert_healthy() rejects a buffer that is empty (shadow never produced anything)."""
    core = make_core()
    core.act(make_obs((3000.0, 0.0, 0.0)))
    core._state["rms_buffer"].clear()  # what a shadow that never ran looks like
    with pytest.raises(AssertionError):
        assert_healthy(core, 1)


def test_g1_helper_rejects_short_buffer_and_failed_shadow():
    """Gap G1: assert_healthy() rejects fewer records than observations and rms_ok False; run(expect_ok=False) opts out."""
    core = make_core()
    core.act(make_obs((3000.0, 0.0, 0.0)))
    assert len(assert_healthy(core, 1)) == 1
    with pytest.raises(AssertionError):
        assert_healthy(core, 2)  # one record for two observations
    failing = make_core(rms_accel_ema_alpha=0.0)
    failing.act(make_obs((3000.0, 0.0, 0.0)))
    with pytest.raises(AssertionError):
        assert_healthy(failing, 1)  # rms_ok False
    with pytest.raises(AssertionError):
        run([make_obs((3000.0, 0.0, 0.0))], rms_accel_ema_alpha=0.0)  # default run() refuses a failed shadow
    assert len(run([make_obs((3000.0, 0.0, 0.0))], expect_ok=False, rms_accel_ema_alpha=0.0)) == 1  # opt-out works


# --- G2: blend_direction cancel-out fallback ---------------------------------


@pytest.mark.parametrize("d", [(1.0, 0.0, 0.0), (1.0, 2.0, 2.0), (-3.0, 4.0, 12.0)])
def test_g2_pure_blend_direction_cancel_out_falls_back_to_direct(d):
    """Gap G2: blend_direction with exactly opposed directions at w = 0.5 returns d_direct (unit, finite)."""
    d_direct = unit(d)
    d_pred = -d_direct  # exactly opposed
    out = rm.blend_direction(d_direct, d_pred, 0.5)
    np.testing.assert_allclose(out, d_direct, atol=1e-15)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-14)
    assert np.all(np.isfinite(out))
    # away from the cancel-out point the opposed directions do NOT fall back
    np.testing.assert_allclose(rm.blend_direction(d_direct, d_pred, 0.75), d_pred, atol=1e-15)
    np.testing.assert_allclose(rm.blend_direction(d_direct, d_pred, 0.25), d_direct, atol=1e-15)


def test_g2_pure_blend_direction_nearly_cancelling_below_eps_falls_back():
    """Gap G2: a mix shorter than 1e-6 falls back to d_direct; one clearly longer is normalised (boundary pinned)."""
    d = np.array([1.0, 0.0, 0.0])
    p_tiny = np.array([-1.0, 4e-7, 0.0])  # mix at w=.5 = [0, 2e-7, 0], below RANGE_EPS_M
    np.testing.assert_allclose(rm.blend_direction(d, p_tiny, 0.5), d, atol=1e-15)
    p_big = np.array([-1.0, 4e-6, 0.0])  # mix = [0, 2e-6, 0]: above the threshold -> normalised mix
    np.testing.assert_allclose(rm.blend_direction(d, p_big, 0.5), [0.0, 1.0, 0.0], atol=1e-12)


def test_g2_endtoend_opposed_prediction_hits_cancel_out_branch():
    """Gap G2: target 1500 m north (w = 0.5), 3000 m/s toward us, tau 1 s -> predicted point opposite; blend == direct."""
    # r = [1500,0,0]; p_pred = r + [-3000,0,0]*1 = [-1500,0,0] -> d_pred = -d_direct
    recs = run([make_obs((1500.0, 0.0, 0.0), tgt_vel=(-3000.0, 0.0, 0.0))] * 3, rms_pred_horizon_s=1.0)
    assert len(recs) == 3
    for rec in recs:
        assert rec["blend_factor"] == pytest.approx(0.5, abs=1e-9)
        np.testing.assert_allclose(vec(rec, "direct_direction_ned"), [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(vec(rec, "predicted_direction_ned"), [-1.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(vec(rec, "blended_direction_ned"), [1.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(vec(rec, "blended_direction_body"), [1.0, 0.0, 0.0], atol=1e-9)
        assert np.linalg.norm(vec(rec, "blended_direction_ned")) == pytest.approx(1.0, abs=1e-12)
        assert rec["horizontal_error_deg"] == pytest.approx(0.0, abs=1e-7)
        assert rec["vertical_error_deg"] == pytest.approx(0.0, abs=1e-7)
        assert all_finite(rec) and rec["shadow_ok"] is True


# --- G3: configuration validation ------------------------------------------


def _assert_contained_config_failure(field: str, **cfg_kwargs):
    core = make_core(**cfg_kwargs)
    reference = _BfmV1Core(BfmV1Config())  # shadow off, default config
    reference.reset(0, INIT)
    for k in range(4):
        o = make_obs((3000.0, 200.0, 100.0), tgt_vel=(100.0 + k, 0.0, 0.0))
        np.testing.assert_array_equal(core.act(o), reference.act(o))  # act() must not raise, action unchanged
    st = core._state
    assert st["rms_ok"] is False
    assert field in st["rms_error"]
    assert len(st["rms_buffer"]) == 1  # exactly one failure record, shadow off for the rest of the round
    assert_failure_record(core, 1, field)
    core.reset(0, INIT)  # a new round re-arms the shadow
    assert core._state["rms_ok"] is True and core._state["rms_error"] is None and core._state["rms_buffer"] == []


@pytest.mark.parametrize("horizon", [NAN, INF, -INF, -1.0], ids=["nan", "+inf", "-inf", "negative"])
def test_g3_invalid_horizon_is_contained_shadow_failure(horizon):
    """Gap G3: NaN / +inf / -inf / negative rms_pred_horizon_s -> contained failure naming the field."""
    _assert_contained_config_failure("rms_pred_horizon_s", rms_pred_horizon_s=horizon)


@pytest.mark.parametrize("near", [NAN, INF, -INF], ids=["nan", "+inf", "-inf"])
def test_g3_nonfinite_blend_near_is_contained_shadow_failure(near):
    """Gap G3: NaN / +inf / -inf rms_blend_near_m (far finite) -> contained failure naming the field."""
    _assert_contained_config_failure("rms_blend_near_m", rms_blend_near_m=near, rms_blend_far_m=2000.0)


@pytest.mark.parametrize("far", [NAN, INF, -INF], ids=["nan", "+inf", "-inf"])
def test_g3_nonfinite_blend_far_is_contained_shadow_failure(far):
    """Gap G3: NaN / +inf / -inf rms_blend_far_m (near finite) -> contained failure naming the field."""
    _assert_contained_config_failure("rms_blend_far_m", rms_blend_near_m=1000.0, rms_blend_far_m=far)


@pytest.mark.parametrize("near, far", [(NAN, NAN), (INF, INF), (-INF, -INF), (-INF, INF)])
def test_g3_both_blend_limits_nonfinite_are_contained_failures(near, far):
    """Gap G3: both blend limits non-finite (even the ordered -inf < +inf pair) -> contained failure."""
    _assert_contained_config_failure("rms_blend_near_m", rms_blend_near_m=near, rms_blend_far_m=far)


# --- G4: non-finite guard ----------------------------------------------------


@NONFINITE_VALUES
@pytest.mark.parametrize("idx", READ_INDICES)
def test_g4a_nonfinite_in_each_read_field_fails_exactly_that_tick(idx, val):
    """Gap G4a: NaN/+-inf in any obs index the shadow reads -> failure on exactly that tick, filter state untouched."""
    core = shadow_core()
    for k in range(3):
        step(core, clean_obs(k))
    good = copy.deepcopy(assert_healthy(core, 3))
    before = filter_state(core)
    assert before[0] is not None and np.linalg.norm(before[1]) > 1.0  # non-trivial state to protect
    bad = clean_obs(3)
    bad[idx] = val
    step(core, bad)
    st = core._state
    assert st["rms_ok"] is False and "non-finite" in st["rms_error"]
    assert len(st["rms_buffer"]) == 4
    assert st["rms_buffer"][:3] == good  # earlier records unchanged
    assert_failure_record(core, 4, "non-finite")
    assert st["rms_tick_count"] == 4
    assert_filter_state_equal(before, filter_state(core))
    error = st["rms_error"]
    for k in (4, 5):  # the shadow stays off: clean obs afterwards add nothing
        step(core, clean_obs(k))
    assert len(st["rms_buffer"]) == 4 and st["rms_tick_count"] == 4 and st["rms_error"] == error
    assert_filter_state_equal(before, filter_state(core))


@pytest.mark.parametrize("idx", READ_INDICES)
def test_g4a_nonfinite_first_tick_leaves_initial_state(idx):
    """Gap G4a: a NaN on the very first tick -> failure record tick 1, history still empty, filter zeros."""
    core = shadow_core()
    bad = clean_obs(0)
    bad[idx] = NAN
    step(core, bad)
    assert_failure_record(core, 1, "non-finite")
    assert len(core._state["rms_buffer"]) == 1
    prev, filt = filter_state(core)
    assert prev is None
    np.testing.assert_array_equal(filt, [0.0, 0.0, 0.0])


@pytest.mark.parametrize("idx", [20, 21, 22, 23, 24, 25])
def test_g4a_nan_target_field_through_act_never_raises(idx):
    """Gap G4a: through act() (live law included) a NaN target field is a contained shadow failure on that tick."""
    core = make_core()
    for k in range(3):
        core.act(clean_obs(k))
    bad = clean_obs(3)
    bad[idx] = NAN
    core.act(bad)  # must not raise
    core.act(clean_obs(4))
    assert_failure_record(core, 4, "non-finite")
    assert len(core._state["rms_buffer"]) == 4


@pytest.mark.parametrize("idx", UNREAD_INDICES)
def test_g4b_nan_in_unread_field_does_not_touch_shadow(idx):
    """Gap G4b: NaN in an obs field the shadow does not read -> shadow stays healthy, records identical to the clean run."""
    n = 5
    clean = run([clean_obs(k) for k in range(n)])
    core = make_core()
    seq = [clean_obs(k) for k in range(n)]
    seq[2][idx] = NAN
    recs = feed(core, seq)
    assert len(recs) == n
    assert recs == clean
    assert all_finite(recs[2])


@pytest.mark.parametrize(
    "case, idx, value, cfg",
    [
        ("target_north_velocity_1e200", 23, 1e200, {}),
        ("target_east_velocity_1e200", 24, 1e200, {}),
        ("target_velocity_1e300", 24, 1e300, {}),
        ("own_altitude_1e300", 2, 1e300, {}),
        ("target_altitude_1e300", 22, 1e300, {}),
        ("own_velocity_1e300", 7, 1e300, {}),
    ],
)
def test_g4c_finite_but_absurd_inputs_overflow_to_contained_failure(case, idx, value, cfg):
    """Gap G4c: finite inputs whose computed values overflow -> contained non-finite failure, never an ok record."""
    core = shadow_core(**cfg)
    step(core, clean_obs(0))
    before = filter_state(core)
    o = clean_obs(1)
    if idx is not None:
        o[idx] = value
    with np.errstate(all="ignore"):
        step(core, o)
    st = core._state
    assert st["rms_ok"] is False, case
    assert_failure_record(core, 2, "non-finite")
    assert len(st["rms_buffer"]) == 2
    assert not any(rec["shadow_ok"] and not all_finite(rec) for rec in st["rms_buffer"])
    assert_filter_state_equal(before, filter_state(core))
    step(core, clean_obs(2))  # stays off
    assert len(st["rms_buffer"]) == 2


def test_g4c_huge_horizon_with_moving_target_overflows_to_contained_failure():
    """Gap G4c: a finite 1e308 s horizon with a moving target overflows the predicted point -> failure on tick 1, never an ok record."""
    core = shadow_core(rms_pred_horizon_s=1e308)
    with np.errstate(all="ignore"):
        step(core, clean_obs(0))
    st = core._state
    assert st["rms_ok"] is False
    assert_failure_record(core, 1, "non-finite")
    assert len(st["rms_buffer"]) == 1
    prev, filt = filter_state(core)
    assert prev is None
    np.testing.assert_array_equal(filt, [0.0, 0.0, 0.0])


def test_g4c_large_but_representable_inputs_stay_finite():
    """Gap G4c (control): large inputs that do not overflow (1e100 ft/s) give a normal, fully finite record."""
    core = shadow_core()
    o = clean_obs(0)
    o[24] = 1e100
    step(core, o)
    rec = assert_healthy(core, 1)[0]
    assert all_finite(rec)


def _property_scenarios():
    """(obs_seq, cfg) pairs covering the synthetic scenarios used elsewhere in this file."""
    rng = np.random.default_rng(404)
    sc = []
    sc.append(([make_obs((3000.0, 800.0, 500.0))] * 6, {}))
    v = (100.0, 50.0, -5.0)
    sc.append(([make_obs((3000.0, 0.0, 500.0), own_vel=v, tgt_vel=v)] * 5, {"rms_pred_horizon_s": 1.0}))
    sc.append(([make_obs((3000.0, 4000.0, 0.0), own_vel=(18.0, 24.0, 0.0), tgt_vel=(-12.0, -16.0, 0.0))], {}))
    for tv in ((0.0, 50.0, 0.0), (0.0, -50.0, 0.0), (0.0, 0.0, -50.0), (0.0, 0.0, 50.0)):
        sc.append(([make_obs((2000.0, 0.0, 0.0), tgt_vel=tv)], {}))
    a = np.array([3.0, -2.0, 1.0])
    v0 = np.array([180.0, 30.0, -10.0])
    for alpha in (0.2, 0.8, 1.0):
        sc.append(([make_obs((3000.0, 500.0, 200.0), tgt_vel=v0 + a * k * DT) for k in range(14)], {"rms_accel_ema_alpha": alpha}))
    for tau in (0.0, 0.5, 2.5):
        sc.append(([make_obs((2500.0, -600.0, 300.0), own_vel=(70.0, 0.0, 0.0), tgt_vel=(-80.0, 150.0, -20.0))] * 4, {"rms_pred_horizon_s": tau}))
    sc.append(([make_obs((float(r), 0.0, 0.0), tgt_vel=(0.0, 300.0, 0.0)) for r in np.arange(700.0, 2300.0, 7.0)], {"rms_pred_horizon_s": 3.0}))
    for up in (0.0, 1e-9, 5e-7, 9e-7, 2e-6):
        sc.append(([make_obs((0.0, 0.0, up), own_vel=(50.0, 0.0, 0.0), tgt_vel=(-10.0, 20.0, 5.0))] * 3, {}))
    sc.append(([make_obs((0.0, 0.0, 0.0), tgt_vel=(100.0, 0.0, 0.0)), make_obs((2000.0, 0.0, 0.0), tgt_vel=(100.0, 0.0, 0.0))], {}))
    sc.append(([make_obs((1500.0, 0.0, 0.0), tgt_vel=(-3000.0, 0.0, 0.0))] * 3, {}))  # blend cancel-out branch
    sc.append(([make_obs((1000.0, 0.0, 0.0), tgt_vel=(-2000.0, 0.0, 0.0))] * 3, {"rms_blend_near_m": 0.0, "rms_blend_far_m": 1.0}))
    for _ in range(10):
        seq = [
            make_obs(
                tuple(rng.uniform(-3000.0, 3000.0, size=3)),
                own_vel=rng.uniform(-200, 200, size=3), tgt_vel=rng.uniform(-200, 200, size=3),
                psi=rng.uniform(-180, 180), theta=rng.uniform(-60, 60), phi=rng.uniform(-180, 180),
            )
            for _ in range(8)
        ]
        sc.append((seq, {"rms_pred_horizon_s": float(rng.uniform(0.0, 4.0))}))
    return sc


def test_g4d_property_every_ok_record_is_finite_in_all_scenarios():
    """Gap G4d: over all synthetic scenarios, every record with shadow_ok True contains only finite numbers."""
    scenarios = _property_scenarios()
    assert len(scenarios) > 30
    n_records = 0
    for seq, cfg in scenarios:
        recs = run(seq, **cfg)  # healthy: one ok record per observation
        assert len(recs) == len(seq)
        for rec in recs:
            assert rec["shadow_ok"] is True
            assert all_finite(rec)
            assert np.isfinite(rec["blend_factor"]) and 0.0 <= rec["blend_factor"] <= 1.0
            n_records += 1
    assert n_records > 150


def test_g4d_property_fuzz_hostile_inputs_never_yield_nonfinite_ok_record():
    """Gap G4d: fuzzed extreme / non-finite obs and configs: ok records are all finite; a failure is final and unique."""
    rng = np.random.default_rng(1005)
    extremes = [NAN, INF, -INF, 1e154, 1e200, -1e300, 1e300, 1e-300, 0.0, -0.0, 5e-324]
    configs = [{}, {"rms_accel_ema_alpha": 1.0}, {"rms_blend_near_m": 0.0, "rms_blend_far_m": 1e308}, {"rms_pred_horizon_s": 0.0},
               {}, {}, {"rms_pred_horizon_s": 1e308}, {"rms_pred_horizon_s": NAN}, {"rms_blend_near_m": -INF}]
    n_ok = n_failed = 0
    n_ticks = 6
    for trial in range(300):
        cfg = configs[trial % len(configs)]
        core = shadow_core(**cfg)
        for k in range(n_ticks):
            o = clean_obs(k)
            if rng.random() < 0.15:
                for _ in range(int(rng.integers(1, 4))):
                    o[int(rng.choice(READ_INDICES))] = float(rng.choice(extremes))
            with np.errstate(all="ignore"):
                step(core, o)  # must never raise
        st = core._state
        buf = st["rms_buffer"]
        assert len(buf) >= 1
        oks = [r for r in buf if r["shadow_ok"]]
        fails = [r for r in buf if not r["shadow_ok"]]
        assert all(all_finite(r) for r in oks)
        assert len(fails) <= 1
        if fails:
            assert buf[-1] is fails[0] and st["rms_ok"] is False
            assert fails[0]["tick"] == len(oks) + 1
            n_failed += 1
        else:
            assert st["rms_ok"] is True and len(oks) == n_ticks
            n_ok += 1
    assert n_failed > 30 and n_ok > 30  # the fuzz exercised both outcomes


def test_g4e_reset_after_nonfinite_failure_rearms_with_clean_state():
    """Gap G4e: reset() after a non-finite failure -> shadow back on, empty history, zero filter; records match a fresh core."""
    seq = [clean_obs(k) for k in range(6)]
    expected = run(seq)
    core = make_core()
    for k in range(3):
        core.act(clean_obs(k))
    bad = clean_obs(3)
    bad[24] = NAN
    core.act(bad)
    assert core._state["rms_ok"] is False
    core.reset(1, INIT)
    st = core._state
    assert st["rms_ok"] is True and st["rms_error"] is None
    assert st["rms_buffer"] == [] and st["rms_tick_count"] == 0
    prev, filt = filter_state(core)
    assert prev is None
    np.testing.assert_array_equal(filt, [0.0, 0.0, 0.0])
    assert feed(core, seq) == expected  # no leftover velocity history or filter value from the failed round


# --- G5: failure record contents ----------------------------------------------


@pytest.mark.parametrize("fail_tick", [1, 2, 7])
def test_g5_nonfinite_failure_record_contents(fail_tick):
    """Gap G5: failure record has exactly RECORD_KEYS, tick, t_s = tick/60, shadow_ok False, shadow_error == rms_error, rest None."""
    core = shadow_core()
    for k in range(fail_tick - 1):
        step(core, clean_obs(k))
    bad = clean_obs(fail_tick - 1)
    bad[22] = NAN
    step(core, bad)
    rec = assert_failure_record(core, fail_tick, "non-finite")
    assert len(core._state["rms_buffer"]) == fail_tick
    assert rec["t_s"] == pytest.approx(fail_tick / 60.0, abs=1e-12)


def test_g5_invalid_config_failure_record_contents():
    """Gap G5: the failure record of a configuration error (tick 1) has the same exact structure."""
    core = make_core(rms_accel_ema_alpha=0.0)
    core.act(clean_obs(0))
    core.act(clean_obs(1))
    rec = assert_failure_record(core, 1, "rms_accel_ema_alpha")
    assert len(core._state["rms_buffer"]) == 1
    assert rec["t_s"] == pytest.approx(1.0 / 60.0, abs=1e-12)


def test_g5_wrong_obs_shape_failure_record_contents():
    """Gap G5: a wrong-shaped obs on tick 3 -> failure record with tick 3 and t_s = 0.05 and the shape guard's own message."""
    core = shadow_core()
    step(core, clean_obs(0))
    step(core, clean_obs(1))
    step(core, np.zeros(25))
    # the guard's text, not numpy's broadcast error (which says "shapes" too)
    rec = assert_failure_record(core, 3, "obs must have shape (26,)")
    assert rec["t_s"] == pytest.approx(0.05, abs=1e-12)


def test_g5_oversized_obs_failure_record_contents():
    """Gap G5: a 27-float obs (the first 26 valid) -> refused like a short one: one failure record on tick 3 with the shape guard's message."""
    core = shadow_core()
    step(core, clean_obs(0))
    step(core, clean_obs(1))
    step(core, np.append(clean_obs(2), 0.0))  # nothing but the guard stops this one
    rec = assert_failure_record(core, 3, "obs must have shape (26,)")
    assert rec["t_s"] == pytest.approx(0.05, abs=1e-12)
    assert [r["shadow_ok"] for r in core._state["rms_buffer"]] == [True, True, False]


# --- G6: shadow_step on an already failed state -------------------------------


def test_g6_shadow_step_on_failed_state_does_nothing():
    """Gap G6: shadow_step called directly with rms_ok False appends nothing and changes no counter, error or filter state."""
    core = shadow_core()
    for k in range(3):
        step(core, clean_obs(k))
    st = core._state
    st["rms_ok"] = False
    st["rms_error"] = "boom: set by the test"
    buf_before = copy.deepcopy(st["rms_buffer"])
    filt_before = filter_state(core)
    for obs in (clean_obs(3), clean_obs(4), np.zeros(25), np.full(26, NAN)):
        step(core, obs)
        assert st["rms_buffer"] == buf_before and len(st["rms_buffer"]) == 3
        assert st["rms_tick_count"] == 3
        assert st["rms_error"] == "boom: set by the test" and st["rms_ok"] is False
        assert_filter_state_equal(filt_before, filter_state(core))


def test_g6_shadow_step_on_failed_fresh_state_does_nothing():
    """Gap G6: rms_ok False from the start (no history): tick counter stays 0 and the buffer stays empty."""
    core = shadow_core()
    core._state["rms_ok"] = False
    step(core, clean_obs(0))
    st = core._state
    assert st["rms_buffer"] == [] and st["rms_tick_count"] == 0 and st["rms_error"] is None
    prev, filt = filter_state(core)
    assert prev is None
    np.testing.assert_array_equal(filt, [0.0, 0.0, 0.0])


# --- G7 (hardening round 2): _describe when str(exc) itself raises ------------


class BadStr(Exception):
    """str() of this exception raises, so only its type name can be recorded."""

    def __str__(self):
        raise RuntimeError("str boom")


def test_g7_describe_gives_type_and_message_or_just_the_type_when_str_raises():
    """Gap G7: _describe -> 'Type: message'; an exception whose __str__ raises -> just the type name, without raising."""
    assert rm._describe(ValueError("msg")) == "ValueError: msg"
    assert rm._describe(BadStr()) == "BadStr"


# ==========================================================================
# Hardening round 3 (2026-10-05): gaps G8..G11 left by the surviving mutants
# ==========================================================================

# --- G8: which of the two non-finite checks reports a bad obs field ---------


@NONFINITE_VALUES
@pytest.mark.parametrize("idx", READ_INDICES)
def test_g8_nonfinite_read_field_is_reported_by_the_obs_check(idx, val):
    """Gap G8: NaN/+-inf in any obs index the shadow reads is refused by the up-front obs check, with that check's own message -- not left to the later check of the computed record."""
    core = shadow_core()
    step(core, clean_obs(0))
    bad = clean_obs(1)
    bad[idx] = val
    step(core, bad)
    assert_failure_record(core, 2, "ValueError: non-finite value in the obs fields the shadow reads")


# --- G9: the buffer created by reset() is appended to in place ---------------


def test_g9_buffer_list_from_reset_is_appended_to_in_place():
    """Gap G9: the list reset() put in rms_buffer is the one shadow_step appends every record to, the failure record included -- it is never swapped for another list (H13 in test_relative_motion_shadow.py checks the same through act())."""
    core = shadow_core()
    buf = core._state["rms_buffer"]
    for k in range(5):
        step(core, clean_obs(k))
        assert core._state["rms_buffer"] is buf and len(buf) == k + 1
    step(core, np.zeros(25))  # wrong shape: a shadow failure on tick 6
    assert core._state["rms_buffer"] is buf and len(buf) == 6
    assert_failure_record(core, 6, "obs must have shape (26,)")


# --- G10 / G11: no clock and no random-number source, by name ------------------
#
# These are scans by NAME: of the names a piece of code mentions (globals,
# attributes, imports) and of the objects a module namespace holds. A clock or a
# generator reached through a string (getattr(x, "perf_counter")) or under a name
# that is not listed below is beyond them.

CLOCK_AND_RNG_NAMES = frozenset({
    "time", "datetime", "random", "secrets", "uuid", "timeit",  # modules, imported or reached as an attribute (np.random)
    "__import__", "import_module",  # an import the scan cannot follow
    "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns",
    "process_time", "process_time_ns", "thread_time", "thread_time_ns", "default_timer",
    "now", "utcnow", "today", "datetime64", "urandom", "default_rng", "getrandbits", "randbytes",
})
CLOCK_AND_RNG_MODULES = ("time", "datetime", "random", "secrets", "uuid", "timeit", "numpy.random")


def clock_and_rng_names(code: types.CodeType) -> set:
    """The names in CLOCK_AND_RNG_NAMES that a code object, or any code object
    nested in it, refers to as a global, an attribute or an import (every part
    of a dotted module name counts)."""
    found = {part for name in code.co_names for part in name.split(".")} & CLOCK_AND_RNG_NAMES
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            found |= clock_and_rng_names(const)
    return found


def clock_and_rng_names_in_ast(tree: ast.AST) -> set:
    """For a piece of syntax tree: the names in CLOCK_AND_RNG_NAMES among every
    name it mentions (local variables included), every attribute name and every
    imported (dotted) name."""
    mentioned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            mentioned.add(node.id)
        elif isinstance(node, ast.Attribute):
            mentioned.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            dotted = [alias.name for alias in node.names] + [getattr(node, "module", None) or ""]
            mentioned.update(part for name in dotted for part in name.split("."))
    return mentioned & CLOCK_AND_RNG_NAMES


def clock_or_rng_bindings(namespace: dict) -> list:
    """The names in ``namespace`` bound to a clock or a random-number source.
    Three ways to qualify: the name itself is listed; the object's own
    ``__name__`` is listed (``from os import urandom as _u``); or the object --
    module, function, class or instance -- comes from one of
    CLOCK_AND_RNG_MODULES, whatever it is called."""

    def from_listed_module(value) -> bool:
        if isinstance(value, types.ModuleType):
            origins = [value.__name__]
        else:
            origins = [getattr(value, "__module__", None), type(value).__module__]
        return any(
            isinstance(origin, str) and (origin == listed or origin.startswith(listed + "."))
            for origin in origins for listed in CLOCK_AND_RNG_MODULES
        )

    return sorted(
        name for name, value in namespace.items()
        if name in CLOCK_AND_RNG_NAMES or getattr(value, "__name__", None) in CLOCK_AND_RNG_NAMES or from_listed_module(value)
    )


def shadow_block_offenders(source: str, namespace: dict) -> dict:
    """For every function in ``source`` that holds an ``if <...>.relative_motion_shadow:``
    statement, the offenders among the statements that run when the flag is on (the
    body of that ``if``, not an else branch): the names from CLOCK_AND_RNG_NAMES they
    mention, and the names they use that ``namespace`` binds to a clock or a
    random-number source. Returns ``{function name: sorted offenders}``."""
    found: dict = {}
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if not (isinstance(node, ast.If) and any(
                isinstance(n, ast.Attribute) and n.attr == "relative_motion_shadow" for n in ast.walk(node.test)
            )):
                continue
            body = ast.Module(body=node.body, type_ignores=[])
            used = {n.id for n in ast.walk(body) if isinstance(n, ast.Name)}
            bound = clock_or_rng_bindings({name: namespace[name] for name in used if name in namespace})
            found.setdefault(fn.name, set()).update(clock_and_rng_names_in_ast(body), bound)
    return {name: sorted(offenders) for name, offenders in found.items()}


def test_g10_module_refers_to_no_clock_and_no_random_source():
    """Gap G10: by name, relative_motion.py refers to no clock and no random-number source -- not in the code objects of its loaded functions, not in the objects its namespace holds, not in any statement of its source (module level and class bodies included)."""
    functions = [v for v in vars(rm).values() if inspect.isfunction(v) and v.__module__ == rm.__name__]
    assert rm.shadow_step in functions, "vacuous: the module's own functions were not found"
    for fn in functions:
        assert clock_and_rng_names(fn.__code__) == set(), fn.__name__
    assert clock_or_rng_bindings(vars(rm)) == []
    assert clock_and_rng_names(compile(inspect.getsource(rm), "<relative_motion.py source>", "exec")) == set()


def test_g11_shadow_blocks_of_bfm_v1_refer_to_no_clock_and_no_random_source():
    """Gap G11: by name, the statements bfm_v1.py runs only when the flag is on -- one block in reset(), one in act() -- refer to no clock and no random-number source, and no module global they use is one under another name (a clock bound at import time, say). The rest of bfm_v1.py is not this test's business."""
    module = bfm_v1  # source and namespace of the same module
    offenders = shadow_block_offenders(inspect.getsource(module), vars(module))
    assert {"reset", "act"} <= set(offenders), "vacuous: a flag block was not found in reset() or in act()"
    assert all(found == [] for found in offenders.values()), offenders


def test_g11_block_scan_sees_a_clock_inside_a_flag_block_and_only_there():
    """Gap G11: on a made-up source (parsed, never run) the block scan locates the flag block of each function, flags a clock named inside it and one reached through a module global under another name, and ignores what is outside the block, in its else branch, or under another flag."""
    source = (
        "from time import perf_counter as _pc\n"
        "class Core:\n"
        "    def reset(self, side, init):\n"
        "        if self.cfg.relative_motion_shadow:\n"
        "            self._state['rms_t0'] = _pc()\n"
        "    def act(self, obs):\n"
        "        cfg = self.cfg\n"
        "        started = _pc()\n"
        "        if cfg.relative_motion_shadow:\n"
        "            shadow_step(self._state, obs, cfg)\n"
        "            self._state['rms_dt'] = perf_counter()\n"
        "        else:\n"
        "            import time\n"
        "        if cfg.geometric_intercept:\n"
        "            import random\n"
        "        return obs\n"
    )
    assert shadow_block_offenders(source, {"_pc": time.perf_counter}) == {"reset": ["_pc"], "act": ["perf_counter"]}
    assert shadow_block_offenders(source, {"_pc": len}) == {"reset": [], "act": ["perf_counter"]}


def test_g10_binding_check_knows_a_clock_or_random_source_under_any_name():
    """Gap G10: the namespace check recognises a clock or a random-number source under any name -- by the module the object comes from (module, function, class, generator instance) or by the object's own listed name -- and leaves numpy, math and typing alone."""
    flagged = {
        "t": time, "_pc": time.perf_counter, "stamp": datetime.datetime, "r": np.random, "make": np.random.default_rng,
        "R": random.Random, "now": 0.0,
        "g": np.random.default_rng(0), "r0": random.Random(0),  # private generators: no global state is touched
        "_D": np.datetime64,  # caught by its own __name__ alone: it comes from numpy, which is not a listed module
    }
    assert clock_or_rng_bindings(flagged) == sorted(flagged)
    assert clock_or_rng_bindings({"Generator": typing.Generator, "np": np, "math": math, "pi": math.pi, "f": len}) == []


@pytest.mark.parametrize(
    "snippet",
    [
        "import time",
        "from time import perf_counter",
        "def f():\n    import time as _t\n    return _t.time()",
        "from datetime import datetime",
        "def f():\n    return __import__('datetime').datetime.now()",
        "import random",
        "def f():\n    return __import__('random').Random().random()",
        "x = np.random.random()",
        "rng = np.random.default_rng(0)",
        "def f():\n    def g():\n        return np.random.random()\n    return g",
        "import os\nx = os.urandom(8)",
        "import secrets",
        "import uuid",
        "import importlib\nt = importlib.import_module('time')",
        "import timeit\nt0 = timeit.default_timer()",
        "x = np.datetime64('now')",
        "from numpy.random import PCG64",
        "m = __import__('os')",
    ],
)
def test_g10_scan_flags_each_way_of_reaching_a_clock_or_random_source(snippet):
    """Gap G10: both scans used above (code objects, syntax tree) flag every way tried here of reaching a clock or a random-number source, nested functions included (the snippets are compiled and parsed, never run); plain numpy/math/typing code is not flagged."""
    assert clock_and_rng_names(compile(snippet, "<snippet>", "exec"))
    assert clock_and_rng_names_in_ast(ast.parse(snippet))
    clean = "import math\nfrom typing import Generator\nx = np.zeros(3) * math.pi"
    assert clock_and_rng_names(compile(clean, "<clean>", "exec")) == set()
    assert clock_and_rng_names_in_ast(ast.parse(clean)) == set()
