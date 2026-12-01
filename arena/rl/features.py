"""Pure feature extraction for the RL tracking policy (docs/rl-spec.md §3).

No JSBSim, no torch -- takes the raw 26-value ICD ``obs`` (the same array
every ``Agent.act()`` receives, ``arena/sim.py`` ``OBS_ICD_KEY_NAMES``) and
returns a normalized float32 feature vector: the raw 26 ICD values
(normalized, see "raw-obs normalization" below) followed by the engineered
feature block (RL-V1 decision 5, 2026-09-30 使用者拍板: "觀測改為原始 26 維
ICD obs + 既有 14 維萃取特徵 = 40 維，原始 26 維也要正規化"). Reused by both
the training env (``arena/rl/env.py``) and the deployment wrapper
(``arena/rl/deploy.py``) -- both import this same ``extract_features`` and
nothing else, so the policy always sees observations built exactly the same
way regardless of whether it's training or flying.

``feature_version`` (RL-V2 decision 4, 2026-09-30 使用者拍板 + 同日補充 C):
version 1 (default, bit-identical to the original RL-V1 40-dim layout) keeps
own yaw/roll as single linearly-scaled scalars (wraps at 0/360 resp. +/-180,
documented limitation). Version 2 replaces every angle that wraps around
(own yaw, own roll -- checked one by one per the user's instruction; own
pitch is bounded +/-90 and never wraps, TA/AA are bounded 0-180 and never
wrap, so neither changes) with a (sin, cos) pair instead of a raw linear
scale, so the feature is continuous across the wrap boundary (e.g. 359 deg
and 1 deg map to nearly the same (sin, cos) point). This adds 1 dim per
wrapped angle per occurrence (own yaw and own roll each appear once in the
raw-26 block and own roll additionally appears once more in the derived-14
block) -- see ``FEATURE_DIM_V2``.
"""
from __future__ import annotations

import math

import numpy as np

from .. import geometry as geo
from ..agents.bfm_v1 import _ned_to_body  # same NED->body convention bfm_v1's own aim-point math uses

RAW_OBS_DIM = 26  # fixed by the ICD -- number of raw values, not the normalized-vector length
DERIVED_FEATURE_DIM_V1 = 14
DERIVED_FEATURE_DIM_V2 = 15  # own roll (derived idx 12) becomes a (sin, cos) pair, +1
DERIVED_FEATURE_DIM = DERIVED_FEATURE_DIM_V1  # backward-compat alias (RL-V1 code/tests)

RAW_FEATURE_DIM_V1 = RAW_OBS_DIM  # 26: own yaw/roll are single scalars
RAW_FEATURE_DIM_V2 = RAW_OBS_DIM + 2  # 28: own yaw and own roll each go from 1 scalar -> (sin, cos)

FEATURE_DIM_V1 = RAW_FEATURE_DIM_V1 + DERIVED_FEATURE_DIM_V1  # 40, RL-V1 decision 5
FEATURE_DIM_V2 = RAW_FEATURE_DIM_V2 + DERIVED_FEATURE_DIM_V2  # 43, RL-V2 decision 4
FEATURE_DIM = FEATURE_DIM_V1  # backward-compat alias (RL-V1 code/tests/env default)

_FEATURE_DIM_BY_VERSION = {1: FEATURE_DIM_V1, 2: FEATURE_DIM_V2}


def feature_dim(feature_version: int) -> int:
    """Total obs vector length for a given ``feature_version`` (1 or 2).
    ``arena/rl/env.py`` uses this for ``observation_space``;
    ``arena/rl/deploy.py`` inverts this dict to infer ``feature_version``
    from a loaded checkpoint's ``observation_space`` dimension."""
    try:
        return _FEATURE_DIM_BY_VERSION[feature_version]
    except KeyError:
        raise ValueError(f"unknown feature_version: {feature_version!r} (must be 1 or 2)") from None


FT2M = geo.FT2M

# arena/sim.py's own fixed match-field origin ("Side A's default initial
# lat/lon -- matches the official host's real match location"). Duplicated
# here as plain float literals rather than imported from ``arena.sim``: that
# module loads JSBSim at import time (module-level ``_load_jsbsim_fdm_class()``
# call), and this file is also imported by ``arena/rl/deploy.py`` for the
# *deployed* agent, which must stay usable against the real competition host
# without requiring a local JSBSim install. Two float constants duplicated
# is a much smaller cost than that import coupling; if arena/sim.py's origin
# ever changes, this pair must be updated to match (no test currently
# cross-checks the two files' literals against each other).
_ORIGIN_LAT_DEG = 25.328313
_ORIGIN_LON_DEG = 121.216911

# --- normalization scales -------------------------------------------------
# docs/rl-spec.md §3 only says "特徵要正規化，各特徵的尺度寫在程式碼常數
# 裡" -- no specific numbers are given, so these are implementer defaults
# (same status as a spec §9 default, though not itself numbered in
# docs/rl-spec.md §9; flagged separately in the RL-V1 completion report for
# the user to review, per decision 5's "請在回報中列出每一維的處理方式").
# Each chosen so the corresponding raw feature lands roughly in
# [-a few, a few] over the geometries in docs/rl-spec.md §7.
TA_SCALE_DEG = 180.0
AA_SCALE_DEG = 180.0
RANGE_SCALE_M = 3000.0
CLOSURE_SCALE_MPS = 100.0
SPEED_SCALE_MPS = 250.0
ALT_SCALE_M = 6000.0
ALT_DIFF_SCALE_M = 1000.0
NZ_SCALE = 9.0
ROLL_SCALE_DEG = 180.0  # feature_version=1 only (v2 uses sin/cos, no scale needed)
Q_SCALE_RADPS = 1.0

# Raw-26-dim-only scales (decision 5). Reuses the constants above wherever
# the raw ICD field is the same physical quantity as one already scaled for
# the derived block (SPEED_SCALE_MPS, ALT_SCALE_M, ROLL_SCALE_DEG, NZ_SCALE),
# and adds a few new ones for raw fields that have no derived-block
# counterpart.
POSITION_SCALE_M = 20000.0  # own-vs-origin and enemy-vs-own horizontal offset; generous margin over the ~1-9 km §7 geometries
PITCH_SCALE_DEG = 90.0  # pitch is bounded to +/-90 deg by definition -- never wraps, unchanged by feature_version
YAW_SCALE_DEG = 180.0  # feature_version=1 only: heading 0-360 deg linearly /180 -> [0, 2]; wraps at the 0/360 boundary (feature_version=2 uses sin/cos instead, see RL-V2 decision 4)
RATE_SCALE_RADPS = 1.0  # own_p/q/r_radps (kept as its own constant, not reused from Q_SCALE_RADPS, so the raw-vs-derived p/q/r scales can be tuned independently later even though both start at 1.0)
ALPHA_BETA_SCALE_DEG = 30.0  # own_alpha_deg/own_beta_deg: typically single digits, up to ~20-30 deg in aggressive maneuvers; not checked for wraparound (RL-V2 decision 4's audit is explicitly scoped to yaw/roll + the derived-14 block, see module docstring)


def _normalize_raw_obs(obs: np.ndarray, feature_version: int = 1) -> np.ndarray:
    """The raw 26 ICD values (``arena/sim.py`` ``OBS_ICD_KEY_NAMES`` order),
    normalized to float64, shape (26,) for ``feature_version=1`` or (28,)
    for ``feature_version=2`` (own yaw and own roll each become a (sin, cos)
    pair). Per-dimension handling (RL-V1 decision 5's "每一維的處理方式"
    table -- see the RL-V1/RL-V2 completion reports for the same table
    rendered for the user):

      0-1  own_lat_deg, own_lon_deg -> own's horizontal NED offset from the
           fixed match-field origin (``_ORIGIN_LAT_DEG``/``_ORIGIN_LON_DEG``,
           same flat-earth conversion as ``geometry.latlon_alt_to_ned_m``),
           in meters, / POSITION_SCALE_M. own_lat/lon are absolute
           coordinates with no useful raw magnitude (~25.3/~121.2 deg
           regardless of tactical state); "relative to own aircraft" is
           meaningless for own's own position, so this uses the spec
           decision's other option, "relative to the field origin" -- and
           the origin is not arbitrary, it's the same real-world location
           the official host actually places Side A at (arena/sim.py's own
           docstring), so this generalizes to real-host deployment rather
           than being a training-only artifact.
      2    own_alt_ft -> meters / ALT_SCALE_M. Absolute sea-level altitude
           has genuine physical meaning here (ground/crash reference), so
           it is kept absolute (not made relative), unlike lat/lon.
      3    own_roll_deg (phi): v1 -> / ROLL_SCALE_DEG (wraps at +/-180,
           documented limitation). v2 (RL-V2 decision 4) -> (sin, cos) of
           the roll angle, 2 dims instead of 1 -- roll wraps exactly like
           yaw (inverted flight crosses +/-180) so it gets the same fix.
      4    own_pitch_deg (theta) / PITCH_SCALE_DEG -- bounded +/-90, never
           wraps, unchanged in both versions.
      5    own_yaw_deg (psi, 0-360): v1 -> / YAW_SCALE_DEG (wraps at
           0/360). v2 -> (sin, cos), 2 dims instead of 1 (RL-V2 decision 4).
      6-8  own_vn/ve/vd_fps -> m/s / SPEED_SCALE_MPS.
      9-11 own_p/q/r_radps / RATE_SCALE_RADPS.
      12   own_vc_fps (calibrated airspeed) -> m/s / SPEED_SCALE_MPS.
      13   own_vt_fps (true airspeed) -> m/s / SPEED_SCALE_MPS.
      14   own_g_acc (host ICD nz convention) / NZ_SCALE.
      15-17 own_u/v/w_fps (body-frame velocity) -> m/s / SPEED_SCALE_MPS.
      18   own_alpha_deg / ALPHA_BETA_SCALE_DEG.
      19   own_beta_deg / ALPHA_BETA_SCALE_DEG.
      20-21 enemy_lat_deg, enemy_lon_deg -> enemy's horizontal NED offset
           from *own* aircraft (same conversion as the derived block's LOS
           vector, "relative to own aircraft" per the spec decision's other
           option -- meaningful here since enemy position only ever matters
           relative to where own currently is), meters / POSITION_SCALE_M.
           Deliberately redundant with the derived block's LOS/range
           features: giving the policy both the raw relative position and
           the pre-engineered unit-LOS/range/AA features is intentional,
           not a bug.
      22   enemy_alt_ft -> meters / ALT_SCALE_M (absolute, same reasoning as
           own altitude above).
      23-25 enemy_vn/ve/vd_fps -> m/s / SPEED_SCALE_MPS.

    (indices above are the v1, 26-dim numbering; v2 inserts one extra
    dimension after both the roll and yaw slots -- see ``extract_features``
    for the exact v2 index layout.)
    """
    own_lat, own_lon, own_alt_ft = float(obs[0]), float(obs[1]), float(obs[2])
    own_roll, own_pitch, own_yaw = float(obs[3]), float(obs[4]), float(obs[5])
    own_vn, own_ve, own_vd = float(obs[6]), float(obs[7]), float(obs[8])
    own_p, own_q, own_r = float(obs[9]), float(obs[10]), float(obs[11])
    own_vc_fps, own_vt_fps, own_g_acc = float(obs[12]), float(obs[13]), float(obs[14])
    own_u, own_v, own_w = float(obs[15]), float(obs[16]), float(obs[17])
    own_alpha, own_beta = float(obs[18]), float(obs[19])
    enemy_lat, enemy_lon, enemy_alt_ft = float(obs[20]), float(obs[21]), float(obs[22])
    enemy_vn, enemy_ve, enemy_vd = float(obs[23]), float(obs[24]), float(obs[25])

    own_alt_m = own_alt_ft * FT2M
    enemy_alt_m = enemy_alt_ft * FT2M
    own_vs_origin_ned = geo.latlon_alt_to_ned_m(own_lat, own_lon, 0.0, _ORIGIN_LAT_DEG, _ORIGIN_LON_DEG)
    enemy_vs_own_ned = geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)

    if feature_version == 1:
        roll_component = [own_roll / ROLL_SCALE_DEG]
        yaw_component = [own_yaw / YAW_SCALE_DEG]
    elif feature_version == 2:
        roll_rad = math.radians(own_roll)
        yaw_rad = math.radians(own_yaw)
        roll_component = [math.sin(roll_rad), math.cos(roll_rad)]
        yaw_component = [math.sin(yaw_rad), math.cos(yaw_rad)]
    else:
        raise ValueError(f"unknown feature_version: {feature_version!r} (must be 1 or 2)")

    return np.array(
        [
            float(own_vs_origin_ned[0]) / POSITION_SCALE_M,
            float(own_vs_origin_ned[1]) / POSITION_SCALE_M,
            own_alt_m / ALT_SCALE_M,
            *roll_component,
            own_pitch / PITCH_SCALE_DEG,
            *yaw_component,
            (own_vn * FT2M) / SPEED_SCALE_MPS,
            (own_ve * FT2M) / SPEED_SCALE_MPS,
            (own_vd * FT2M) / SPEED_SCALE_MPS,
            own_p / RATE_SCALE_RADPS,
            own_q / RATE_SCALE_RADPS,
            own_r / RATE_SCALE_RADPS,
            (own_vc_fps * FT2M) / SPEED_SCALE_MPS,
            (own_vt_fps * FT2M) / SPEED_SCALE_MPS,
            own_g_acc / NZ_SCALE,
            (own_u * FT2M) / SPEED_SCALE_MPS,
            (own_v * FT2M) / SPEED_SCALE_MPS,
            (own_w * FT2M) / SPEED_SCALE_MPS,
            own_alpha / ALPHA_BETA_SCALE_DEG,
            own_beta / ALPHA_BETA_SCALE_DEG,
            float(enemy_vs_own_ned[0]) / POSITION_SCALE_M,
            float(enemy_vs_own_ned[1]) / POSITION_SCALE_M,
            enemy_alt_m / ALT_SCALE_M,
            (enemy_vn * FT2M) / SPEED_SCALE_MPS,
            (enemy_ve * FT2M) / SPEED_SCALE_MPS,
            (enemy_vd * FT2M) / SPEED_SCALE_MPS,
        ],
        dtype=np.float64,
    )


def _derived_features(obs: np.ndarray, feature_version: int = 1) -> np.ndarray:
    """The original docs/rl-spec.md §3 engineered feature list, normalized
    (formulas unchanged from the pre-RL-V1 ``extract_features`` except for
    own roll under feature_version=2, RL-V2 decision 4):

      0: TA / TA_SCALE_DEG -- real TA (geometry.track_angle_deg, own attitude
         to the enemy's position). Bounded 0-180 (``geometry.track_angle_deg``
         always returns a non-negative angle <= 180), never wraps -- audited
         per RL-V2 decision 4's "逐一檢查" instruction and left unchanged.
      1: AA / AA_SCALE_DEG -- geometry.aspect_angle_deg using the enemy's
         *velocity* vector (own can't observe enemy attitude, spec §3
         "用敵機速度向量估算"). Also bounded 0-180 by definition, never
         wraps, left unchanged (user explicitly confirmed both in the
         RL-V2 補充 C message).
      2-4: LOS unit vector in own body frame (x, y, z; already unit norm,
         not an angle -- no wraparound concept applies).
      5: range_m / RANGE_SCALE_M.
      6: closure_mps / CLOSURE_SCALE_MPS.
      7: own airspeed (obs[12] own_vc_fps -> m/s) / SPEED_SCALE_MPS
         (implementer default: calibrated airspeed, matching
         arena/agents/safety.py's own min-speed check convention).
      8: own altitude (m) / ALT_SCALE_M.
      9: (own_alt_m - enemy_alt_m) / ALT_DIFF_SCALE_M -- "敵我高度差".
      10: (own_ground_speed_mps - enemy_ground_speed_mps) / SPEED_SCALE_MPS
          -- "敵我速度差" (implementer default: both sides' velocity-vector
          ground speed, the only speed quantity observable for the enemy;
          own's ground speed is used here too, not vc, so both sides of the
          difference are the same physical quantity).
      11: own nz (obs[14], host ICD convention, positive while pulling) / NZ_SCALE.
      12: own roll deg (obs[3], own_phi) -- WRAPS at +/-180 (same physical
          quantity as the raw block's own_roll, RL-V2 decision 4 audit
          caught this second occurrence too): v1 -> / ROLL_SCALE_DEG (single
          scalar). v2 -> (sin, cos) pair instead, 2 dims instead of 1.
      13 (v1) / 14 (v2): own pitch rate q rad/s (obs[10]) / Q_SCALE_RADPS --
          a *rate*, not a periodic angle position, so it never wraps and is
          unaffected by feature_version.
    """
    own_lat, own_lon, own_alt_ft = float(obs[0]), float(obs[1]), float(obs[2])
    own_phi, own_theta, own_psi = float(obs[3]), float(obs[4]), float(obs[5])
    own_vn, own_ve, own_vd = float(obs[6]), float(obs[7]), float(obs[8])
    own_q = float(obs[10])
    own_vc_fps = float(obs[12])
    own_nz = float(obs[14])
    enemy_lat, enemy_lon, enemy_alt_ft = float(obs[20]), float(obs[21]), float(obs[22])
    enemy_vn, enemy_ve, enemy_vd = float(obs[23]), float(obs[24]), float(obs[25])

    own_alt_m = own_alt_ft * FT2M
    enemy_alt_m = enemy_alt_ft * FT2M
    own_pos_ned = np.array([0.0, 0.0, -own_alt_m])
    enemy_pos_ned = geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)
    los_ned = enemy_pos_ned - own_pos_ned
    range_m = float(np.linalg.norm(los_ned))

    own_vel_ned = np.array([own_vn, own_ve, own_vd]) * FT2M
    enemy_vel_ned = np.array([enemy_vn, enemy_ve, enemy_vd]) * FT2M
    rel_vel_ned = enemy_vel_ned - own_vel_ned
    closure_mps = 0.0 if range_m < 1e-6 else float(-np.dot(los_ned, rel_vel_ned) / range_m)

    ta_deg = geo.track_angle_deg(own_psi, own_theta, own_pos_ned, enemy_pos_ned)
    aa_deg = geo.aspect_angle_deg(own_pos_ned, enemy_pos_ned, enemy_vel_ned, use_attitude=False)

    los_body = _ned_to_body(los_ned, own_psi, own_theta, own_phi)
    los_body_unit = geo.unit(los_body)

    own_airspeed_mps = own_vc_fps * FT2M
    own_ground_speed_mps = float(np.linalg.norm(own_vel_ned))
    enemy_ground_speed_mps = float(np.linalg.norm(enemy_vel_ned))

    if feature_version == 1:
        roll_component = [own_phi / ROLL_SCALE_DEG]
    elif feature_version == 2:
        roll_rad = math.radians(own_phi)
        roll_component = [math.sin(roll_rad), math.cos(roll_rad)]
    else:
        raise ValueError(f"unknown feature_version: {feature_version!r} (must be 1 or 2)")

    return np.array(
        [
            ta_deg / TA_SCALE_DEG,
            aa_deg / AA_SCALE_DEG,
            float(los_body_unit[0]), float(los_body_unit[1]), float(los_body_unit[2]),
            range_m / RANGE_SCALE_M,
            closure_mps / CLOSURE_SCALE_MPS,
            own_airspeed_mps / SPEED_SCALE_MPS,
            own_alt_m / ALT_SCALE_M,
            (own_alt_m - enemy_alt_m) / ALT_DIFF_SCALE_M,
            (own_ground_speed_mps - enemy_ground_speed_mps) / SPEED_SCALE_MPS,
            own_nz / NZ_SCALE,
            *roll_component,
            own_q / Q_SCALE_RADPS,
        ],
        dtype=np.float64,
    )


def extract_features(obs: np.ndarray, feature_version: int = 1) -> np.ndarray:
    """RL-V1 decision 5 / RL-V2 decision 4: normalized raw ICD obs
    (``_normalize_raw_obs``) concatenated with the engineered feature block
    (``_derived_features``), float32. ``feature_version=1`` (default, bit-
    identical to the original RL-V1 layout) -> shape (40,); ``feature_
    version=2`` (own yaw/roll as sin/cos) -> shape (43,). ``arena/rl/env.py``
    and ``arena/rl/deploy.py`` both call this one function and nothing
    else -- deploy.py infers which ``feature_version`` to pass from the
    loaded checkpoint's ``observation_space`` dimension (see its module
    docstring for why)."""
    raw = _normalize_raw_obs(obs, feature_version)
    derived = _derived_features(obs, feature_version)
    out = np.concatenate([raw, derived]).astype(np.float32)
    assert out.shape == (feature_dim(feature_version),)
    return out
