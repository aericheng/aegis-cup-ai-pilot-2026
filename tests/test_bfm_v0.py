"""S3, B1, P1, D1 (docs/bfm-v0-spec.md §2): BfmV0Agent unit tests."""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from arena import geometry as geo
from arena.agents.bfm_v0 import BfmV0Agent, BfmV0Config, _BfmV0Core
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN
from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.match import run_round
from arena.sim import DualSim

FT2M = geo.FT2M
FPS_PER_KT = 1.68781

_OWN_LAT, _OWN_LON = 23.0, 121.0


# --- S3: direction constants, measured against real JSBSim -----------------


def test_s3_aileron_positive_matches_measured_roll_sign():
    cfg = ArenaConfig()
    sim = DualSim(cfg)
    sim.reset(seed=0)
    fdm = sim.fdm_a
    for _ in range(60):
        sim.step(np.array([0.5, 0.0, 0.0, 0.5]), np.array([0.0, -0.05, 0.0, 0.5]))
    p_rad_sec = fdm.fdm["velocities/p-rad_sec"]
    assert p_rad_sec > 0.1, f"expected a clear positive roll rate, got {p_rad_sec}"
    assert (p_rad_sec > 0.0) == (AILERON_ROLL_SIGN > 0.0)


def test_s3_elevator_negative_matches_measured_pull_sign():
    cfg = ArenaConfig()
    sim = DualSim(cfg)
    sim.reset(seed=0)
    fdm = sim.fdm_a
    nz0 = fdm.fdm["accelerations/n-pilot-z-norm"]
    theta0 = fdm.fdm["attitude/theta-deg"]
    for _ in range(60):
        sim.step(np.array([0.0, -0.5, 0.0, 0.5]), np.array([0.0, -0.05, 0.0, 0.5]))
    nz1 = fdm.fdm["accelerations/n-pilot-z-norm"]
    theta1 = fdm.fdm["attitude/theta-deg"]
    assert theta1 > theta0, "elevator=-0.5 must pitch the nose up"
    assert nz1 < nz0, "elevator=-0.5 must drive n-pilot-z-norm more negative (a pull)"
    assert (nz1 - nz0 < 0.0) == (ELEVATOR_PULL_SIGN < 0.0)


# --- B1: synthetic geometry, exercising _BfmV0Core directly -----------------


def _make_geom_obs(bearing_deg: float, elev_deg: float, dist_m: float, own_alt_m: float = 5000.0) -> np.ndarray:
    """Own aircraft level, wings-level, heading north (psi=theta=phi=0) at
    ``own_alt_m``. Enemy placed at compass ``bearing_deg`` (0=north,
    90=east) and elevation ``elev_deg`` (positive=above) at slant range
    ``dist_m``, stationary (zero velocity, to isolate the pure-geometry
    response from the lead term)."""
    horiz_m = dist_m * math.cos(math.radians(elev_deg))
    dz_m = dist_m * math.sin(math.radians(elev_deg))  # positive = up
    lat, lon = geo.offset_latlon_deg(_OWN_LAT, _OWN_LON, bearing_deg, horiz_m)
    enemy_alt_m = own_alt_m + dz_m

    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1], obs[2] = _OWN_LAT, _OWN_LON, own_alt_m / FT2M
    obs[3], obs[4], obs[5] = 0.0, 0.0, 0.0  # phi, theta, psi: level, heading north
    obs[6] = 340.0 * FPS_PER_KT  # vn, cruising north
    obs[12] = 340.0 * FPS_PER_KT  # vc
    obs[14] = 1.0  # nz (host ICD convention: positive while pulling, ~+1 level flight)
    obs[20], obs[21], obs[22] = lat, lon, enemy_alt_m / FT2M
    return obs


def test_b1_enemy_dead_ahead_same_altitude_is_near_neutral():
    core = _BfmV0Core()
    obs = _make_geom_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    aileron, elevator, rudder, throttle = core.act(obs)
    assert abs(aileron) < 0.05
    assert abs(elevator) < 0.1
    assert rudder == 0.0


def test_b1_enemy_directly_right_rolls_right():
    core = _BfmV0Core()
    obs = _make_geom_obs(bearing_deg=90.0, elev_deg=0.0, dist_m=1000.0)
    aileron, elevator, rudder, throttle = core.act(obs)
    assert aileron > 0.3, "AILERON_ROLL_SIGN=+1 -> positive aileron rolls toward a target on the right"


def test_b1_enemy_ahead_and_above_pulls():
    core = _BfmV0Core()
    obs = _make_geom_obs(bearing_deg=0.0, elev_deg=30.0, dist_m=1000.0)
    aileron, elevator, rudder, throttle = core.act(obs)
    assert elevator < -0.2, "target above the nose -> a pull (negative elevator)"
    assert abs(aileron) < 0.2, "target is directly ahead in bearing -> little roll needed"


# --- P1: act() latency -------------------------------------------------------


def test_p1_act_latency_under_half_millisecond():
    agent = BfmV0Agent()
    obs = _make_geom_obs(bearing_deg=45.0, elev_deg=10.0, dist_m=600.0)
    for _ in range(20):  # warm-up
        agent.act(obs)
    n = 1000
    t0 = time.perf_counter()
    for _ in range(n):
        agent.act(obs)
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / n) * 1000.0
    assert avg_ms < 0.5, f"act() averaged {avg_ms:.4f} ms over {n} calls"


# --- D1: determinism ----------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_d1_bfm_v0_vs_straight_is_deterministic(tmp_path):
    cfg = ArenaConfig(init_dist_ft=3000.0)
    json1 = tmp_path / "round_0_run1.json"
    json2 = tmp_path / "round_0_run2.json"

    from arena.logging import write_round_json

    result1 = run_round(cfg, BfmV0Agent(), StraightAgent(), seed=0)
    write_round_json(json1, result1)
    result2 = run_round(cfg, BfmV0Agent(), StraightAgent(), seed=0)
    write_round_json(json2, result2)

    assert _sha256(json1) == _sha256(json2)
