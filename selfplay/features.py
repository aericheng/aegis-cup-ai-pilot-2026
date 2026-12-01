"""Observation features and the small geometry helpers shared by env,
reward and the deploy-side agent.

Design rule: the observation is a pure function of what a competition
player actually receives -- the 26-value ICD ``obs`` (own full state, enemy
lat/lon/alt + NED velocity only) -- plus four scalars the player can keep
track of itself (own cone time, enemy-threat-time proxy, elapsed time, the
previous action). Nothing privileged (enemy attitude, enemy G, the
referee's internal counters for the enemy) goes into the observation, so
the same code runs unchanged on the HOST (``policy_agent.PolicyAgent``).

Everything is written in plain ``math`` (not numpy) because it runs once
per decision step per seat and small-array numpy is slower than scalars.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from arena.config import ArenaConfig
from arena.geometry import FT2M

# Rule constants are taken from ArenaConfig's defaults (the competition rules),
# not re-typed here, so a rule change in arena/config.py cannot silently drift
# from the observation / deploy-side bookkeeping (tests/test_env.py also pins them).
_RULES = ArenaConfig()
FPS2MPS = FT2M
EARTH_R_M = 6378137.0  # same constant as arena/geometry.py's flat-earth helpers
CRASH_ALT_M = float(_RULES.crash_alt_m)  # 50 m
GUN_MIN_M = float(_RULES.attack_min_range_ft) * FT2M  # 152.4 m
GUN_MAX_M = float(_RULES.attack_max_range_ft) * FT2M  # 914.4 m
CONE_DEG = float(_RULES.cone_half_angle_deg)  # +-1 deg
KILL_S = float(_RULES.kill_seconds)  # 3 s
del _RULES

FEATURE_NAMES: List[str] = [
    # own state (14)
    "sin_roll", "cos_roll", "pitch", "alt", "height_low", "climb", "tti", "vt",
    "p", "q", "r", "g", "alpha", "beta",
    # previous action, semantic units in [-1, 1] (4)
    "prev_roll", "prev_pitch", "prev_yaw", "prev_throttle",
    # relative geometry (23)
    "los_x", "los_y", "los_z", "dist_log", "dist_lin", "in_range",
    "relvel_x", "relvel_y", "relvel_z", "evel_x", "evel_y", "evel_z", "closure",
    "ata", "ata_fine", "aa", "threat_fine", "dh", "enemy_height_low", "enemy_climb",
    "los_rate_x", "los_rate_y", "los_rate_z",
    # score / time (3)
    "t_att_own", "t_threat_enemy", "t_remaining",
]
OBS_DIM = len(FEATURE_NAMES)
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def ned_to_body_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Tuple[Tuple[float, ...], ...]:
    """3-2-1 Euler DCM, NED -> body (rows = body x/y/z axes in NED)."""
    ph, th, ps = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cph, sph, cth, sth, cps, sps = math.cos(ph), math.sin(ph), math.cos(th), math.sin(th), math.cos(ps), math.sin(ps)
    return (
        (cth * cps, cth * sps, -sth),
        (sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth),
        (cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth),
    )


def _mul(m, v) -> Tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    nb = math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)
    return math.degrees(math.acos(_clip(c, -1.0, 1.0)))


def nose_ned(psi_deg: float, theta_deg: float) -> Tuple[float, float, float]:
    ps, th = math.radians(psi_deg), math.radians(theta_deg)
    return (math.cos(th) * math.cos(ps), math.cos(th) * math.sin(ps), -math.sin(th))


def rel_pos_ned_m(own_lat: float, own_lon: float, own_alt_m: float,
                  e_lat: float, e_lon: float, e_alt_m: float) -> Tuple[float, float, float]:
    """Enemy minus own, flat-earth with the *own* aircraft as origin (seat-symmetric)."""
    lat0 = math.radians(own_lat)
    dn = (math.radians(e_lat) - lat0) * EARTH_R_M
    de = (math.radians(e_lon) - math.radians(own_lon)) * EARTH_R_M * math.cos(lat0)
    return (dn, de, -(e_alt_m - own_alt_m))


def low_altitude_danger(alt_m: float, vd_mps: float, threshold_m: float, descent_scale_mps: float,
                        tti_horizon_s: float) -> float:
    """Danger in [0, 2]. ``vd_mps`` is NED down velocity (positive = descending).

    low  = clip((threshold - h) / threshold, 0, 1), h = alt above the 50 m crash floor
    desc = clip(descent / descent_scale, 0, 1)
    tti  = clip(1 - (h / descent) / horizon, 0, 1)   (0 while climbing)
    danger = low * (0.25 + 0.75 * desc) + tti
    """
    h = alt_m - CRASH_ALT_M
    low = _clip((threshold_m - h) / threshold_m, 0.0, 1.0)
    descent = max(vd_mps, 0.0)
    desc = _clip(descent / descent_scale_mps, 0.0, 1.0)
    tti_f = 0.0
    if descent > 0.1:
        tti_f = _clip(1.0 - (max(h, 0.0) / descent) / tti_horizon_s, 0.0, 1.0)
    return low * (0.25 + 0.75 * desc) + tti_f


def cone_geometry(own_pos: Sequence[float], own_psi: float, own_theta: float, own_vel: Sequence[float],
                  e_pos: Sequence[float], e_vel: Sequence[float]) -> Tuple[float, float, float]:
    """(distance_m, ATA_nose_deg, enemy_threat_proxy_deg) from one seat.

    ATA uses own attitude (exactly what the referee uses for own cone time).
    The threat proxy is the angle between the *enemy velocity vector* and the
    line enemy -> own (an observable stand-in for the enemy's ATA, whose
    nose attitude the player never receives)."""
    los = (e_pos[0] - own_pos[0], e_pos[1] - own_pos[1], e_pos[2] - own_pos[2])
    d = math.sqrt(los[0] ** 2 + los[1] ** 2 + los[2] ** 2)
    ata = _angle_deg(nose_ned(own_psi, own_theta), los)
    threat = _angle_deg(e_vel, (-los[0], -los[1], -los[2]))
    return d, ata, threat


def in_gun_envelope(d: float, ang_deg: float, cone_deg: float = CONE_DEG) -> bool:
    return ang_deg <= cone_deg and GUN_MIN_M <= d <= GUN_MAX_M


def observe(icd: Sequence[float], t_att_own: float, t_threat_enemy: float, t_elapsed: float,
            round_seconds: float, prev_action_u: Sequence[float]) -> np.ndarray:
    """Feature vector (float32, OBS_DIM) for one seat.

    ``icd``: the 26-value ICD obs of that seat (arena/sim.py OBS_ICD_KEY_NAMES,
    feet / fps / deg / rad/s, obs[14] = canonical pull-positive G).
    ``prev_action_u``: last decision in semantic units (roll, pitch, yaw in
    [-1, 1]; throttle in [0, 1])."""
    lat, lon, alt_ft, roll, pitch, yaw = icd[0], icd[1], icd[2], icd[3], icd[4], icd[5]
    vn, ve, vd = icd[6] * FPS2MPS, icd[7] * FPS2MPS, icd[8] * FPS2MPS
    p, q, r = icd[9], icd[10], icd[11]
    vt = icd[13] * FPS2MPS
    g = icd[14]
    alpha, beta = icd[18], icd[19]
    e_lat, e_lon, e_alt_ft = icd[20], icd[21], icd[22]
    evn, eve, evd = icd[23] * FPS2MPS, icd[24] * FPS2MPS, icd[25] * FPS2MPS

    alt_m = alt_ft * FT2M
    e_alt_m = e_alt_ft * FT2M
    h = alt_m - CRASH_ALT_M
    e_h = e_alt_m - CRASH_ALT_M
    descent = max(vd, 0.0)
    tti = 1.0 if descent < 0.1 else _clip(max(h, 0.0) / descent / 30.0, 0.0, 1.0)

    m = ned_to_body_matrix(roll, pitch, yaw)
    rel = rel_pos_ned_m(lat, lon, alt_m, e_lat, e_lon, e_alt_m)
    d = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    dd = max(d, 1e-6)
    los_b = _mul(m, (rel[0] / dd, rel[1] / dd, rel[2] / dd))
    relv = (evn - vn, eve - ve, evd - vd)
    relv_b = _mul(m, relv)
    ev_b = _mul(m, (evn, eve, evd))
    closure = -(rel[0] * relv[0] + rel[1] * relv[1] + rel[2] * relv[2]) / dd
    ata = math.degrees(math.acos(_clip(los_b[0], -1.0, 1.0)))
    threat = _angle_deg((evn, eve, evd), (-rel[0], -rel[1], -rel[2]))  # enemy velocity vs. enemy->own
    aa = 180.0 - threat
    # inertial LOS rate, expressed in body axes: (r x v) / |r|^2
    rb = _mul(m, rel)
    d2 = max(d * d, 1.0)
    w = ((rb[1] * relv_b[2] - rb[2] * relv_b[1]) / d2,
         (rb[2] * relv_b[0] - rb[0] * relv_b[2]) / d2,
         (rb[0] * relv_b[1] - rb[1] * relv_b[0]) / d2)

    pr, pp, py, pt = prev_action_u
    f = (
        math.sin(math.radians(roll)), math.cos(math.radians(roll)), pitch / 90.0,
        alt_m / 5000.0 - 1.0, _clip(h / 500.0, 0.0, 2.0) - 1.0, _clip(-vd / 100.0, -3.0, 3.0), tti,
        vt / 200.0 - 1.0,
        _clip(p / 3.0, -3.0, 3.0), _clip(q / 1.5, -3.0, 3.0), _clip(r / 1.0, -3.0, 3.0),
        _clip(g / 9.0, -2.0, 2.0), _clip(alpha / 20.0, -3.0, 3.0), _clip(beta / 10.0, -3.0, 3.0),
        pr, pp, py, 2.0 * pt - 1.0,
        los_b[0], los_b[1], los_b[2],
        _clip(math.log10(max(d, 10.0) / 100.0) / 2.0, -0.5, 1.5), _clip(d / 3000.0, 0.0, 4.0),
        1.0 if GUN_MIN_M <= d <= GUN_MAX_M else 0.0,
        _clip(relv_b[0] / 200.0, -3.0, 3.0), _clip(relv_b[1] / 200.0, -3.0, 3.0), _clip(relv_b[2] / 200.0, -3.0, 3.0),
        _clip(ev_b[0] / 300.0, -3.0, 3.0), _clip(ev_b[1] / 300.0, -3.0, 3.0), _clip(ev_b[2] / 300.0, -3.0, 3.0),
        _clip(closure / 200.0, -3.0, 3.0),
        ata / 180.0, _clip(ata / 10.0, 0.0, 1.0), aa / 180.0, 1.0 - _clip(threat / 10.0, 0.0, 1.0),
        _clip((e_alt_m - alt_m) / 1000.0, -3.0, 3.0), _clip(e_h / 500.0, 0.0, 2.0) - 1.0,
        _clip(-evd / 100.0, -3.0, 3.0),
        _clip(w[0] / 0.3, -3.0, 3.0), _clip(w[1] / 0.3, -3.0, 3.0), _clip(w[2] / 0.3, -3.0, 3.0),
        _clip(t_att_own / KILL_S, 0.0, 1.0), _clip(t_threat_enemy / KILL_S, 0.0, 2.0),
        _clip((round_seconds - t_elapsed) / 300.0, 0.0, 1.0),
    )
    return np.asarray(f, dtype=np.float32)


class IcdTracker:
    """Deploy-side bookkeeping a player keeps from the ICD obs stream alone:
    own cone time (exact reproduction of the referee's, up to the NED
    origin), the enemy-threat-time proxy, elapsed time.

    Call ``update(obs)`` once per 60 Hz tick with the obs *after* a physics
    step (i.e. skip the very first obs of the round, which the referee never
    scores)."""

    def __init__(self, dt: float, proxy_cone_deg: float) -> None:
        self.dt = dt
        self.proxy_cone_deg = proxy_cone_deg
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self.t_att_own = 0.0
        self.t_threat_enemy = 0.0

    def update(self, icd: Sequence[float]) -> None:
        self.t += self.dt
        own_alt_m = icd[2] * FT2M
        rel = rel_pos_ned_m(icd[0], icd[1], own_alt_m, icd[20], icd[21], icd[22] * FT2M)
        d, ata, threat = cone_geometry((0.0, 0.0, 0.0), icd[5], icd[4], (0.0, 0.0, 0.0), rel,
                                       (icd[23], icd[24], icd[25]))
        if in_gun_envelope(d, ata):
            self.t_att_own += self.dt
        if in_gun_envelope(d, threat, self.proxy_cone_deg):
            self.t_threat_enemy += self.dt
