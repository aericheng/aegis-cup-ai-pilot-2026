"""Pure geometry functions: TA, AA, distance factor, position advantage.

No JSBSim, no I/O — everything here takes plain numbers/arrays and returns
plain numbers, so it can be unit-tested standalone (spec T1, T7) and reused
by an RL reward later without dragging in the simulator.

Frame convention: NED (north, east, down), meters, angles in degrees unless
named ``*_rad``.
"""
from __future__ import annotations

import math

import numpy as np

FT2M = 0.3048
_EPS = 1e-9


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < _EPS:
        return np.zeros_like(v)
    return v / n


def angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """3D angle between two vectors, degrees, in [0, 180]. 0 if either is ~0."""
    u1 = unit(np.asarray(v1, dtype=np.float64))
    u2 = unit(np.asarray(v2, dtype=np.float64))
    if float(np.linalg.norm(u1)) < _EPS or float(np.linalg.norm(u2)) < _EPS:
        return 0.0
    cos_a = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def nose_direction_ned(psi_deg: float, theta_deg: float) -> np.ndarray:
    """Aircraft nose (body +x) direction expressed in NED, from yaw/pitch.

    Independent of roll (banking around the body x-axis does not move where
    the nose points). Standard 3-2-1 Euler result:
    ``[cos(theta)cos(psi), cos(theta)sin(psi), -sin(theta)]``.
    """
    psi = math.radians(psi_deg)
    theta = math.radians(theta_deg)
    return np.array(
        [
            math.cos(theta) * math.cos(psi),
            math.cos(theta) * math.sin(psi),
            -math.sin(theta),
        ],
        dtype=np.float64,
    )


def track_angle_deg(
    own_psi_deg: float,
    own_theta_deg: float,
    own_pos_ned_m: np.ndarray,
    enemy_pos_ned_m: np.ndarray,
) -> float:
    """TA: angle between own nose heading and the line from own to enemy."""
    nose = nose_direction_ned(own_psi_deg, own_theta_deg)
    los = np.asarray(enemy_pos_ned_m, dtype=np.float64) - np.asarray(own_pos_ned_m, dtype=np.float64)
    return angle_between_deg(nose, los)


def aspect_angle_deg(
    own_pos_ned_m: np.ndarray,
    enemy_pos_ned_m: np.ndarray,
    enemy_vel_ned_mps: np.ndarray,
    use_attitude: bool = False,
    enemy_psi_deg: float | None = None,
    enemy_theta_deg: float | None = None,
) -> float:
    """AA: angle between the enemy's tail direction and the line from enemy to own.

    AA = 0 means own aircraft sits directly behind the enemy on its extended
    tail (ideal gun position); AA = 180 means own aircraft is directly ahead
    of the enemy's nose.

    ``use_attitude=False`` (default, Q8) derives the enemy tail from its
    velocity vector (tail = -velocity); ``use_attitude=True`` derives it from
    enemy attitude (tail = -nose_direction_ned(enemy_psi, enemy_theta)).
    """
    own_pos = np.asarray(own_pos_ned_m, dtype=np.float64)
    enemy_pos = np.asarray(enemy_pos_ned_m, dtype=np.float64)
    los_enemy_to_own = own_pos - enemy_pos

    if use_attitude:
        if enemy_psi_deg is None or enemy_theta_deg is None:
            raise ValueError("enemy_psi_deg/enemy_theta_deg required when use_attitude=True")
        enemy_tail = -nose_direction_ned(enemy_psi_deg, enemy_theta_deg)
    else:
        enemy_vel = np.asarray(enemy_vel_ned_mps, dtype=np.float64)
        if float(np.linalg.norm(enemy_vel)) < 1e-5:
            return 180.0
        enemy_tail = -unit(enemy_vel)

    return angle_between_deg(enemy_tail, los_enemy_to_own)


def distance_factor(distance_m: float) -> float:
    """R19 table, left-closed/right-open buckets (spec Q9 default)."""
    if distance_m < 150.0:
        return 0.1
    if distance_m < 500.0:
        return 1.2
    if distance_m < 1500.0:
        return 1.0
    if distance_m < 3000.0:
        return 0.5
    return 0.1


# R17 normalization denominator. 90 = final rule (organizer LINE answer
# 2026-10-04, docs/arena-spec.md Q20; ships with the 10/05 host). 180 = what
# the 0919 host exe actually computes (docs/host-scoring-reverse.md A/B) --
# kept only so tests/test_host_parity.py can replay that exe's CSV.
ANGLE_NORM_DENOM_DEG = 90.0
ANGLE_NORM_DENOM_DEG_HOST_0919 = 180.0


def norm_angle_advantage(angle_deg: float, denom_deg: float = ANGLE_NORM_DENOM_DEG) -> float:
    """R17: (denom-|angle|)/denom if |angle| < 90 else 0.

    ``denom_deg=90`` is the final rule (Q20). ``denom_deg=180`` reproduces
    the 0919 host exe (fit against
    ``runs/official-host/2026-09-19-1640/host_record.csv``, 18,002 ticks,
    max abs error 1.13e-05); the 90 deg cutoff is the same in both.
    """
    a = abs(angle_deg)
    if a < 90.0:
        return (denom_deg - a) / denom_deg
    return 0.0


def attack_advantage_term(ta_deg: float, df: float, denom_deg: float = ANGLE_NORM_DENOM_DEG) -> float:
    """Host CSV's AttackAdvantage_t column: norm_angle_advantage(TA) * DF."""
    return norm_angle_advantage(ta_deg, denom_deg) * df


def position_advantage_term(aa_deg: float, df: float, denom_deg: float = ANGLE_NORM_DENOM_DEG) -> float:
    """Host CSV's PositionAdvantage_t column: norm_angle_advantage(AA) * DF."""
    return norm_angle_advantage(aa_deg, denom_deg) * df


def position_advantage(
    ta_deg: float, aa_deg: float, df: float, denom_deg: float = ANGLE_NORM_DENOM_DEG
) -> tuple[float, float]:
    """R17 P_t, split into its two host-verified components.

    Returns ``(attack_term, position_term)`` -- host_record.csv logs these
    as two separate columns (``*_Score_AttackAdvantage`` /
    ``*_Score_PositionAdvantage``), and a caller that only needs the
    combined total P_t should just sum the tuple
    (``sum(position_advantage(ta, aa, df))``). Previously returned a single
    combined float; split so callers can match the host CSV tick-for-tick
    (docs/host-scoring-reverse.md F#2) instead of only the total.
    """
    return attack_advantage_term(ta_deg, df, denom_deg), position_advantage_term(aa_deg, df, denom_deg)


def offset_latlon_deg(
    lat0_deg: float,
    lon0_deg: float,
    bearing_deg: float,
    dist_m: float,
) -> tuple[float, float]:
    """Flat-earth offset of a lat/lon point by bearing+distance (small dist).

    Independent re-derivation of the same equirectangular approximation the
    official env uses internally for NED<->latlon (see
    envs/jsbsimEnv/jsbsimEnv.py ``_get_state``); not a copy of
    ``utils.CalculateCoordinates`` (which is geodesic/Vincenty and would drag
    in the ``envs.jsbsimEnv`` package's import side effects). Adequate at the
    few-km scale used for arena initial placement.
    """
    earth_radius_m = 6378137.0
    lat0 = math.radians(lat0_deg)
    brg = math.radians(bearing_deg)
    dn = dist_m * math.cos(brg)
    de = dist_m * math.sin(brg)
    lat = lat0_deg + math.degrees(dn / earth_radius_m)
    lon = lon0_deg + math.degrees(de / (earth_radius_m * math.cos(lat0)))
    return lat, lon


def latlon_alt_to_ned_m(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
) -> np.ndarray:
    """Flat-earth lat/lon/alt -> NED meters relative to an origin lat/lon.

    Altitude is not part of the origin (down is measured directly from
    ``alt_m``, i.e. NED-down = -alt_m), so all sides share one absolute
    vertical reference.
    """
    earth_radius_m = 6378137.0
    lat0 = math.radians(origin_lat_deg)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    lon0 = math.radians(origin_lon_deg)
    dn = (lat - lat0) * earth_radius_m
    de = (lon - lon0) * earth_radius_m * math.cos(lat0)
    dd = -alt_m
    return np.array([dn, de, dd], dtype=np.float64)
