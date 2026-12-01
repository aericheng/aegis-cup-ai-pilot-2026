"""T1, T7 (docs/arena-spec.md §6): geometry unit tests, no JSBSim."""
import numpy as np

from arena import geometry as geo


def test_t1_ta_zero_when_enemy_dead_ahead():
    own_pos = np.array([0.0, 0.0, 0.0])
    enemy_pos = np.array([1000.0 * geo.FT2M, 0.0, 0.0])  # 1000 ft north = dead ahead
    ta = geo.track_angle_deg(own_psi_deg=0.0, own_theta_deg=0.0, own_pos_ned_m=own_pos, enemy_pos_ned_m=enemy_pos)
    assert abs(ta - 0.0) < 1e-6


def test_t1_aa_zero_when_own_directly_behind_enemy_same_heading():
    enemy_pos = np.array([0.0, 0.0, 0.0])
    enemy_vel = np.array([300.0, 0.0, 0.0])  # heading north
    own_pos = np.array([-1000.0 * geo.FT2M, 0.0, 0.0])  # 1000 ft south of enemy, on its six
    aa = geo.aspect_angle_deg(own_pos, enemy_pos, enemy_vel)
    assert abs(aa - 0.0) < 1e-6


def test_t1_aa_about_90_when_enemy_abeam():
    enemy_pos = np.array([0.0, 0.0, 0.0])
    enemy_vel = np.array([300.0, 0.0, 0.0])  # heading north
    own_pos = np.array([0.0, 500.0, 0.0])  # east of enemy
    aa = geo.aspect_angle_deg(own_pos, enemy_pos, enemy_vel)
    assert abs(aa - 90.0) < 1e-6


def test_t7_distance_factor_table():
    cases = {
        100.0: 0.1,
        300.0: 1.2,
        1000.0: 1.0,
        2000.0: 0.5,
        5000.0: 0.1,
    }
    for dist_m, expected in cases.items():
        assert geo.distance_factor(dist_m) == expected, dist_m


def test_t7_distance_factor_boundaries_left_closed_right_open():
    assert geo.distance_factor(150.0) == 1.2
    assert geo.distance_factor(500.0) == 1.0
    assert geo.distance_factor(1500.0) == 0.5
    assert geo.distance_factor(3000.0) == 0.1
