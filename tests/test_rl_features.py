"""docs/rl-spec.md §3 feature extraction (arena/rl/features.py). Synthetic
obs construction mirrors tests/test_bfm_v1.py's ``_make_geom_obs`` helper
(own aircraft level at a fixed lat/lon, enemy placed by bearing/elevation/
range) but adds controllable own heading and both sides' speed, since the
features under test need those.

RL-V1 decision 5 (2026-09-30 使用者拍板) made the observation raw-26 (ICD,
normalized) + 14 (the pre-existing engineered block) = 40 dims, raw block
first. ``D`` below is the offset into the combined 40-dim vector where the
(unchanged) engineered-feature tests from before decision 5 resume -- every
index in this file that used to be ``features[i]`` is now
``features[D + i]``."""
from __future__ import annotations

import math

import numpy as np
import pytest

from arena import geometry as geo
from arena.rl.features import (
    ALT_DIFF_SCALE_M,
    ALT_SCALE_M,
    DERIVED_FEATURE_DIM,
    FEATURE_DIM,
    NZ_SCALE,
    POSITION_SCALE_M,
    Q_SCALE_RADPS,
    RANGE_SCALE_M,
    RAW_OBS_DIM,
    ROLL_SCALE_DEG,
    SPEED_SCALE_MPS,
    TA_SCALE_DEG,
    _ORIGIN_LAT_DEG,
    _ORIGIN_LON_DEG,
    extract_features,
)

FT2M = geo.FT2M
FPS_PER_KT = 1.68781
_OWN_LAT, _OWN_LON = 23.0, 121.0
D = RAW_OBS_DIM  # offset of the 14-dim engineered block inside the 40-dim vector


def _make_obs(
    bearing_deg: float,
    elev_deg: float,
    dist_m: float,
    own_alt_m: float = 5000.0,
    own_speed_kt: float = 340.0,
    enemy_speed_kt: float = 0.0,
    own_psi: float = 0.0,
    own_lat: float = _OWN_LAT,
    own_lon: float = _OWN_LON,
) -> np.ndarray:
    horiz_m = dist_m * math.cos(math.radians(elev_deg))
    dz_m = dist_m * math.sin(math.radians(elev_deg))
    lat, lon = geo.offset_latlon_deg(own_lat, own_lon, bearing_deg, horiz_m)
    enemy_alt_m = own_alt_m + dz_m

    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1], obs[2] = own_lat, own_lon, own_alt_m / FT2M
    obs[3], obs[4], obs[5] = 0.0, 0.0, own_psi
    obs[6] = own_speed_kt * FPS_PER_KT * math.cos(math.radians(own_psi))
    obs[7] = own_speed_kt * FPS_PER_KT * math.sin(math.radians(own_psi))
    obs[12] = own_speed_kt * FPS_PER_KT
    obs[14] = 1.0
    obs[20], obs[21], obs[22] = lat, lon, enemy_alt_m / FT2M
    obs[23] = enemy_speed_kt * FPS_PER_KT
    return obs


# --- shape / dtype ----------------------------------------------------------


def test_extract_features_shape_and_dtype():
    obs = _make_obs(bearing_deg=10.0, elev_deg=0.0, dist_m=1000.0)
    features = extract_features(obs)
    assert features.shape == (FEATURE_DIM,)
    assert features.dtype == np.float32


def test_feature_dim_is_40_raw_26_plus_derived_14():
    """RL-V1 decision 5: obs dimensionality == 40."""
    assert RAW_OBS_DIM == 26
    assert DERIVED_FEATURE_DIM == 14
    assert FEATURE_DIM == 40


# --- engineered block (indices D..D+13, formulas unchanged from pre-RL-V1) -


def test_los_body_unit_vector_has_unit_norm():
    obs = _make_obs(bearing_deg=37.0, elev_deg=12.0, dist_m=1500.0)
    features = extract_features(obs)
    los_unit = features[D + 2 : D + 5]
    assert np.linalg.norm(los_unit) == pytest.approx(1.0, abs=1e-5)


def test_ta_zero_when_enemy_dead_ahead():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_psi=0.0)
    features = extract_features(obs)
    assert features[D + 0] == pytest.approx(0.0, abs=1e-6)


def test_ta_scales_with_off_boresight_angle():
    obs = _make_obs(bearing_deg=45.0, elev_deg=0.0, dist_m=1000.0, own_psi=0.0)
    features = extract_features(obs)
    assert features[D + 0] == pytest.approx(45.0 / TA_SCALE_DEG, abs=1e-3)


def test_range_feature_matches_true_distance():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1234.0, own_psi=0.0)
    features = extract_features(obs)
    assert features[D + 5] == pytest.approx(1234.0 / RANGE_SCALE_M, rel=1e-3)


def test_closure_positive_when_own_closing_on_stationary_enemy():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_speed_kt=340.0, enemy_speed_kt=0.0, own_psi=0.0)
    features = extract_features(obs)
    assert features[D + 6] > 0.0  # closing (range decreasing)


def test_alt_diff_sign_own_higher_than_enemy():
    obs = _make_obs(bearing_deg=90.0, elev_deg=-10.0, dist_m=1000.0, own_alt_m=6000.0)  # negative elev -> enemy below
    features = extract_features(obs)
    assert features[D + 9] > 0.0
    assert features[D + 9] == pytest.approx((6000.0 - (6000.0 - 1000.0 * math.sin(math.radians(10.0)))) / ALT_DIFF_SCALE_M, rel=1e-3)


def test_own_nz_roll_q_pass_through_scaled():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    obs[3] = 20.0  # roll deg
    obs[10] = 0.5  # q rad/s
    obs[14] = 4.0  # nz
    features = extract_features(obs)
    assert features[D + 11] == pytest.approx(4.0 / NZ_SCALE)
    assert features[D + 12] == pytest.approx(20.0 / ROLL_SCALE_DEG)
    assert features[D + 13] == pytest.approx(0.5 / Q_SCALE_RADPS)


def test_extract_features_handles_zero_range_without_crashing():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=0.0)
    features = extract_features(obs)
    assert np.all(np.isfinite(features))


# --- raw-26 block (indices 0..25, RL-V1 decision 5) --------------------------


def test_raw_own_position_zero_at_field_origin():
    """own_lat/own_lon (raw indices 0,1) are normalized relative to the
    fixed match-field origin -- zero when own sits exactly on it."""
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_lat=_ORIGIN_LAT_DEG, own_lon=_ORIGIN_LON_DEG)
    features = extract_features(obs)
    assert features[0] == pytest.approx(0.0, abs=1e-4)
    assert features[1] == pytest.approx(0.0, abs=1e-4)


def test_raw_own_position_translation_variant_relative_to_origin():
    """Moving own aircraft (and the whole scenario) away from the field
    origin changes the raw own-position channels (0,1) -- they are relative
    to the *origin*, not translation-invariant. This is documented, expected
    behaviour (features.py module docstring), not a bug."""
    near = extract_features(_make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_lat=_ORIGIN_LAT_DEG, own_lon=_ORIGIN_LON_DEG))
    far = extract_features(_make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_lat=_ORIGIN_LAT_DEG + 0.05, own_lon=_ORIGIN_LON_DEG))
    assert not np.isclose(near[0], far[0])


def test_raw_enemy_position_translation_invariant_relative_to_own():
    """enemy_lat/enemy_lon (raw indices 20,21) are normalized relative to
    *own* aircraft -- shifting both sides by the same lat offset (same
    bearing/range from own to enemy) must leave these two channels
    unchanged, unlike the origin-relative own-position channels above."""
    base = extract_features(_make_obs(bearing_deg=30.0, elev_deg=0.0, dist_m=2000.0, own_lat=23.0, own_lon=121.0))
    shifted = extract_features(_make_obs(bearing_deg=30.0, elev_deg=0.0, dist_m=2000.0, own_lat=24.5, own_lon=121.0))
    assert base[20] == pytest.approx(shifted[20], abs=1e-3)
    assert base[21] == pytest.approx(shifted[21], abs=1e-3)


def test_raw_enemy_position_matches_derived_los_horizontal_offset():
    """Raw indices 20/21 (enemy vs own, meters / POSITION_SCALE_M) must be
    consistent with the engineered block's own LOS-derived range (index
    D+5): the horizontal-offset magnitude implied by 20/21 cannot exceed
    the true 3D range."""
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    features = extract_features(obs)
    dn = features[20] * POSITION_SCALE_M
    de = features[21] * POSITION_SCALE_M
    horiz_offset_m = math.hypot(dn, de)
    range_m = features[D + 5] * RANGE_SCALE_M
    assert horiz_offset_m == pytest.approx(1000.0, rel=1e-3)  # level (elev=0) geometry -> horizontal == range
    assert horiz_offset_m <= range_m + 1e-3


def test_raw_own_altitude_matches_engineered_own_altitude():
    """Raw index 2 (own_alt_ft -> m / ALT_SCALE_M) and engineered index
    D+8 (own altitude m / ALT_SCALE_M) are the same physical quantity with
    the same scale -- both absolute, not relative (unlike lat/lon)."""
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_alt_m=4321.0)
    features = extract_features(obs)
    assert features[2] == pytest.approx(features[D + 8], rel=1e-6)
    assert features[2] == pytest.approx(4321.0 / ALT_SCALE_M, rel=1e-3)


def test_raw_own_velocity_and_rate_and_alpha_beta_pass_through_scaled():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    obs[3], obs[4], obs[5] = 15.0, -8.0, 200.0  # roll, pitch, yaw deg
    obs[9], obs[10], obs[11] = 0.1, 0.2, -0.3  # p,q,r rad/s
    obs[13] = 500.0  # own_vt_fps
    obs[15], obs[16], obs[17] = 300.0, 10.0, -5.0  # u,v,w fps
    obs[18], obs[19] = 4.0, -2.0  # alpha, beta deg
    features = extract_features(obs)
    from arena.rl.features import ALPHA_BETA_SCALE_DEG, PITCH_SCALE_DEG, RATE_SCALE_RADPS, YAW_SCALE_DEG

    assert features[3] == pytest.approx(15.0 / ROLL_SCALE_DEG, rel=1e-5)
    assert features[4] == pytest.approx(-8.0 / PITCH_SCALE_DEG, rel=1e-5)
    assert features[5] == pytest.approx(200.0 / YAW_SCALE_DEG, rel=1e-5)
    assert features[9] == pytest.approx(0.1 / RATE_SCALE_RADPS, rel=1e-5)
    assert features[10] == pytest.approx(0.2 / RATE_SCALE_RADPS, rel=1e-5)
    assert features[11] == pytest.approx(-0.3 / RATE_SCALE_RADPS, rel=1e-5)
    assert features[13] == pytest.approx((500.0 * FT2M) / SPEED_SCALE_MPS, rel=1e-5)
    assert features[18] == pytest.approx(4.0 / ALPHA_BETA_SCALE_DEG, rel=1e-5)
    assert features[19] == pytest.approx(-2.0 / ALPHA_BETA_SCALE_DEG, rel=1e-5)


def test_extract_features_deploy_and_env_share_same_function():
    """RL-V1 decision 5: 'deploy 與 env 共用同一萃取' -- both modules import
    extract_features from arena.rl.features and nothing else."""
    from arena.rl import deploy, env

    assert deploy.extract_features is extract_features
    assert env.extract_features is extract_features


# --- feature_version=2 (RL-V2 decision 4, 2026-09-30) ------------------------


def test_feature_version_2_dim_is_43():
    from arena.rl.features import FEATURE_DIM_V1, FEATURE_DIM_V2, feature_dim

    assert FEATURE_DIM_V1 == 40
    assert FEATURE_DIM_V2 == 43
    assert feature_dim(1) == 40
    assert feature_dim(2) == 43
    obs = _make_obs(bearing_deg=10.0, elev_deg=0.0, dist_m=1000.0)
    assert extract_features(obs, feature_version=1).shape == (40,)
    assert extract_features(obs, feature_version=2).shape == (43,)


def test_feature_version_1_default_unchanged():
    """extract_features(obs) with no feature_version argument must still
    default to version 1, bit-identical to the pre-RL-V2 40-dim output --
    this is what keeps runs/rl/rl-v1-1m-2026-09-30/final_model.zip usable."""
    obs = _make_obs(bearing_deg=17.0, elev_deg=3.0, dist_m=800.0, own_psi=222.0)
    default_call = extract_features(obs)
    explicit_v1 = extract_features(obs, feature_version=1)
    assert np.array_equal(default_call, explicit_v1)


def test_feature_version_2_yaw_sin_cos_continuous_across_wrap():
    """RL-V2 decision 4: own yaw as (sin, cos) must make 359 deg and 1 deg
    (a 2 deg true separation straddling the 0/360 wrap) map to nearly
    identical feature vectors -- unlike v1's linear /180 scale, where they'd
    be nearly maximally far apart (358/180 ~= 1.99 vs 0.0056)."""
    obs_359 = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_psi=359.0)
    obs_1 = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0, own_psi=1.0)

    f2_359 = extract_features(obs_359, feature_version=2)
    f2_1 = extract_features(obs_1, feature_version=2)
    f1_359 = extract_features(obs_359, feature_version=1)
    f1_1 = extract_features(obs_1, feature_version=1)

    v2_dist = float(np.linalg.norm(f2_359 - f2_1))
    v1_dist = float(np.linalg.norm(f1_359 - f1_1))
    assert v2_dist < 0.1  # small: yaw is the only thing that differs, and it's a 2 deg true separation
    assert v1_dist > 1.0  # v1's linear scale treats 359 vs 1 as almost maximally far apart
    assert v2_dist < v1_dist / 10.0


def test_feature_version_2_roll_sin_cos_continuous_across_wrap():
    """Same continuity check for own roll (RL-V2 decision 4's second
    wrap-around angle, both in the raw-26 block and the derived-14 block's
    own-roll feature)."""
    obs_179 = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    obs_179[3] = 179.0
    obs_neg179 = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    obs_neg179[3] = -179.0

    f2_a = extract_features(obs_179, feature_version=2)
    f2_b = extract_features(obs_neg179, feature_version=2)
    f1_a = extract_features(obs_179, feature_version=1)
    f1_b = extract_features(obs_neg179, feature_version=1)

    v2_dist = float(np.linalg.norm(f2_a - f2_b))
    v1_dist = float(np.linalg.norm(f1_a - f1_b))
    assert v2_dist < 0.1
    assert v1_dist > 1.0


def test_feature_version_2_pitch_unchanged_scale():
    """Own pitch is bounded +/-90, never wraps -- RL-V2 decision 4 leaves it
    on the same linear /PITCH_SCALE_DEG scale in both versions. Raw-block
    layout: v1 = [pos0, pos1, alt, roll, pitch, yaw, ...] (pitch at index 4);
    v2 = [pos0, pos1, alt, sin(roll), cos(roll), pitch, sin(yaw), cos(yaw),
    ...] (pitch shifted to index 5 -- roll expands to 2 dims before it)."""
    from arena.rl.features import PITCH_SCALE_DEG

    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    obs[4] = -37.0
    f1 = extract_features(obs, feature_version=1)
    f2 = extract_features(obs, feature_version=2)
    assert f1[4] == pytest.approx(-37.0 / PITCH_SCALE_DEG, rel=1e-5)
    assert f2[5] == pytest.approx(-37.0 / PITCH_SCALE_DEG, rel=1e-5)


def test_feature_version_2_ta_aa_unchanged_no_wrap():
    """TA and AA are bounded 0-180 and never wrap -- explicitly confirmed
    unchanged by the user (RL-V2 補充 C), audited here directly."""
    obs = _make_obs(bearing_deg=45.0, elev_deg=0.0, dist_m=1000.0, own_psi=0.0)
    f1 = extract_features(obs, feature_version=1)
    f2 = extract_features(obs, feature_version=2)
    # v1 TA/AA are at raw indices D=26/27 (derived block starts right after
    # the 26-dim raw block); v2's raw block is 28-dim (own yaw/roll each +1),
    # so v2's derived block (and thus TA/AA) starts 2 dims later.
    assert f1[RAW_OBS_DIM + 0] == pytest.approx(f2[RAW_OBS_DIM + 2 + 0], rel=1e-5)
    assert f1[RAW_OBS_DIM + 1] == pytest.approx(f2[RAW_OBS_DIM + 2 + 1], rel=1e-5)


def test_feature_version_invalid_raises():
    obs = _make_obs(bearing_deg=0.0, elev_deg=0.0, dist_m=1000.0)
    with pytest.raises(ValueError):
        extract_features(obs, feature_version=3)
