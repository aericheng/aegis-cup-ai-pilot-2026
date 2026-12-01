"""Host-parity regression: replay a real official-host match run through
``arena.geometry``/``arena.config`` and check they reproduce the host's own
scoring telemetry tick-for-tick.

Data source: ``runs/official-host/2026-09-19-1640/host_record.csv`` (18,002
ticks, 60 Hz, Player1=bfm_v0 vs Player2=host's built-in Random level-flight
PID controller). Full derivation/methodology: docs/host-scoring-reverse.md.

This is the test that proves "arena's referee == the real host", not just
"arena's referee is internally consistent" -- everything else in this repo
only checks arena against itself. Skips (not fails) if the CSV isn't
present, since it isn't official/ or AirCombat_Train_Test/ content and may
not exist in every checkout.
"""
from __future__ import annotations

import numpy as np
import pytest

from arena import geometry as geo
from arena.config import ArenaConfig
from arena.paths import PROJECT_ROOT

# Real official-host runs and the number of player2 HP-drop ticks in each
# (2026-09-19: timeout win; 2026-09-25 desktop and laptop: 3 s cone kill,
# docs/e2e-official-host.md §6, TASK-STATE §2i).
HOST_RUNS = {
    "2026-09-19-1640": 44,
    "2026-09-25-0322": 180,
    "laptop-2026-09-25-1150": 180,  # finals laptop, 3 s cone kill at t=110.633
}
HOST_CSV = PROJECT_ROOT / "runs" / "official-host" / "2026-09-19-1640" / "host_record.csv"

pd = pytest.importorskip("pandas")

if not HOST_CSV.exists():
    pytest.skip(f"host telemetry CSV not present: {HOST_CSV}", allow_module_level=True)


@pytest.fixture(scope="module", params=sorted(HOST_RUNS))
def host_run(request):
    path = PROJECT_ROOT / "runs" / "official-host" / request.param / "host_record.csv"
    if not path.exists():
        pytest.skip(f"host telemetry CSV not present: {path}")
    return request.param, pd.read_csv(path, encoding="utf-8-sig")


@pytest.fixture(scope="module")
def host_df(host_run):
    return host_run[1]


@pytest.fixture(scope="module")
def sample_idx(host_df):
    """Every 20th tick, plus every tick where player2's HP dropped this
    tick (docs/host-scoring-reverse.md C: 44 such ticks, all HP-drop
    events)."""
    n = len(host_df)
    hp2 = host_df["player2_Score_RemainingHP"].to_numpy()
    drop_mask = np.zeros(n, dtype=bool)
    drop_mask[1:] = np.diff(hp2) < 0
    idx = sorted(set(range(0, n, 20)) | set(np.where(drop_mask)[0].tolist()))
    return np.array(idx, dtype=np.int64), drop_mask


def _local_ned(host_df, i: int):
    """Per-tick local-origin NED for both players at row i: player1's own
    current lat/lon is the origin (docs/host-scoring-reverse.md "重要地雷"),
    matching arena/sim.py DualSim.aircraft_state()'s per-tick recompute."""
    lat1 = float(host_df["player1_lat_deg"].iat[i])
    lon1 = float(host_df["player1_lon_deg"].iat[i])
    alt1_m = float(host_df["player1_alt_ft"].iat[i]) * geo.FT2M
    lat2 = float(host_df["player2_lat_deg"].iat[i])
    lon2 = float(host_df["player2_lon_deg"].iat[i])
    alt2_m = float(host_df["player2_alt_ft"].iat[i]) * geo.FT2M
    pos_a = geo.latlon_alt_to_ned_m(lat1, lon1, alt1_m, lat1, lon1)
    pos_b = geo.latlon_alt_to_ned_m(lat2, lon2, alt2_m, lat1, lon1)
    return pos_a, pos_b


def test_attack_and_position_advantage_match_host_csv(host_df, sample_idx):
    """norm(TA)*DF and norm(AA)*DF (arena.geometry.position_advantage,
    post-fix) must match host_record.csv's *_Score_AttackAdvantage /
    *_Score_PositionAdvantage columns, both sides, to within 1e-4 --
    docs/host-scoring-reverse.md A/B measured max abs error 1.13e-05 over
    the full 18,002-tick set."""
    idx, _drop_mask = sample_idx
    psi1 = host_df["player1_yaw_deg"].to_numpy()
    theta1 = host_df["player1_pitch_deg"].to_numpy()
    psi2 = host_df["player2_yaw_deg"].to_numpy()
    theta2 = host_df["player2_pitch_deg"].to_numpy()
    vel1 = host_df[["player1_vn_fps", "player1_ve_fps", "player1_vd_fps"]].to_numpy()
    vel2 = host_df[["player2_vn_fps", "player2_ve_fps", "player2_vd_fps"]].to_numpy()
    host_attack1 = host_df["player1_Score_AttackAdvantage"].to_numpy()
    host_position1 = host_df["player1_Score_PositionAdvantage"].to_numpy()
    host_attack2 = host_df["player2_Score_AttackAdvantage"].to_numpy()
    host_position2 = host_df["player2_Score_PositionAdvantage"].to_numpy()

    max_err = 0.0
    for i in idx:
        pos_a, pos_b = _local_ned(host_df, int(i))
        ta1 = geo.track_angle_deg(psi1[i], theta1[i], pos_a, pos_b)
        ta2 = geo.track_angle_deg(psi2[i], theta2[i], pos_b, pos_a)
        aa1 = geo.aspect_angle_deg(
            pos_a, pos_b, vel2[i], use_attitude=True, enemy_psi_deg=psi2[i], enemy_theta_deg=theta2[i]
        )
        aa2 = geo.aspect_angle_deg(
            pos_b, pos_a, vel1[i], use_attitude=True, enemy_psi_deg=psi1[i], enemy_theta_deg=theta1[i]
        )
        dist_m = float(np.linalg.norm(pos_b - pos_a))
        dfv = geo.distance_factor(dist_m)
        # This CSV comes from the 0919 host exe, which normalizes by 180.
        attack1, position1 = geo.position_advantage(ta1, aa1, dfv, geo.ANGLE_NORM_DENOM_DEG_HOST_0919)
        attack2, position2 = geo.position_advantage(ta2, aa2, dfv, geo.ANGLE_NORM_DENOM_DEG_HOST_0919)

        max_err = max(
            max_err,
            abs(attack1 - host_attack1[i]),
            abs(position1 - host_position1[i]),
            abs(attack2 - host_attack2[i]),
            abs(position2 - host_position2[i]),
        )

    assert max_err < 1e-4, f"max abs error {max_err:.3e} against host AttackAdvantage/PositionAdvantage columns"


def test_cone_flag_matches_hp_drop_ticks_exactly(host_run, host_df, sample_idx):
    """The attack-cone condition (R6/config defaults: half=1.0 deg,
    range=[500,3000] ft) evaluated on player1's TA/distance must be True
    on exactly the ticks where player2's HP dropped that tick, and False
    on every other sampled tick (docs/host-scoring-reverse.md C: 44/44,
    zero false positives/negatives over the full 18,002-tick set)."""
    idx, drop_mask = sample_idx
    cfg = ArenaConfig()
    psi1 = host_df["player1_yaw_deg"].to_numpy()
    theta1 = host_df["player1_pitch_deg"].to_numpy()
    min_m = cfg.attack_min_range_ft * geo.FT2M
    max_m = cfg.attack_max_range_ft * geo.FT2M

    n_hp_drop_ticks = 0
    for i in idx:
        pos_a, pos_b = _local_ned(host_df, int(i))
        ta1 = geo.track_angle_deg(psi1[i], theta1[i], pos_a, pos_b)
        dist_m = float(np.linalg.norm(pos_b - pos_a))
        in_cone1 = abs(ta1) <= cfg.cone_half_angle_deg and min_m <= dist_m <= max_m
        hp_dropped_this_tick = bool(drop_mask[i])
        assert in_cone1 == hp_dropped_this_tick, f"tick {i}: in_cone={in_cone1} but hp_dropped={hp_dropped_this_tick}"
        if hp_dropped_this_tick:
            n_hp_drop_ticks += 1

    expected = HOST_RUNS[host_run[0]]
    assert n_hp_drop_ticks == expected, f"expected {expected} HP-drop ticks for {host_run[0]}, got {n_hp_drop_ticks}"


def test_final_advantage_delta_matches_host_exe_0919_preset(host_df, sample_idx):
    """ArenaConfig(score_preset="host_exe_0919")'s (w_time, w_g, w_pos) =
    (10000, 100, 1) must reproduce host_record.csv's own tick-to-tick
    FinalAdvantage deltas from its own AttackAdvantage/PositionAdvantage/
    GForceOverload/Kills columns to within 1e-6 (docs/host-scoring-
    reverse.md G measured max abs residual 3.13e-11 over the full
    18,002-tick set via least squares). Uses the host's own AttackAdvantage/
    PositionAdvantage columns here (not recomputed geometry) so this
    assertion isolates the *weight preset* from the geometry fix already
    covered by test_attack_and_position_advantage_match_host_csv."""
    idx, _drop_mask = sample_idx
    idx = idx[idx > 0]  # need a real previous row for each delta
    cfg = ArenaConfig(score_preset="host_exe_0919")
    assert (cfg.w_time, cfg.w_g, cfg.w_pos) == (10000.0, 100.0, 1.0)

    attack1 = host_df["player1_Score_AttackAdvantage"].to_numpy()
    position1 = host_df["player1_Score_PositionAdvantage"].to_numpy()
    gforce_overload1 = host_df["player1_Score_GForceOverload"].to_numpy()
    kills1 = host_df["player1_Score_Kills"].to_numpy()
    final_adv1 = host_df["player1_Score_FinalAdvantage"].to_numpy()

    max_err = 0.0
    for i in idx:
        delta_gforce = gforce_overload1[i] - gforce_overload1[i - 1]
        delta_kills = kills1[i] - kills1[i - 1]
        predicted_delta = (
            cfg.w_pos * (attack1[i] + position1[i]) + cfg.w_time * delta_kills - cfg.w_g * delta_gforce
        )
        actual_delta = final_adv1[i] - final_adv1[i - 1]
        max_err = max(max_err, abs(predicted_delta - actual_delta))

    assert max_err < 1e-6, f"max abs FinalAdvantage delta error {max_err:.3e} vs host_exe_0919 preset prediction"
