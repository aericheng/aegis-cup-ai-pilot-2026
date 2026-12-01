"""docs/rl-spec.md §2 action mapping (arena/rl/action.py)."""
from __future__ import annotations

import numpy as np
import pytest

from arena.rl.action import map_action


def test_map_action_endpoints_match_spec_2_table():
    target_g, roll_error_deg, throttle = map_action(np.array([-1.0, -1.0, -1.0]))
    assert target_g == pytest.approx(0.0)
    assert roll_error_deg == pytest.approx(-60.0)
    assert throttle == pytest.approx(0.0)

    target_g, roll_error_deg, throttle = map_action(np.array([1.0, 1.0, 1.0]))
    assert target_g == pytest.approx(7.0)
    assert roll_error_deg == pytest.approx(60.0)
    assert throttle == pytest.approx(1.0)


def test_map_action_midpoint():
    target_g, roll_error_deg, throttle = map_action(np.array([0.0, 0.0, 0.0]))
    assert target_g == pytest.approx(3.5)
    assert roll_error_deg == pytest.approx(0.0)
    assert throttle == pytest.approx(0.5)


def test_map_action_is_linear():
    lo = map_action(np.array([-1.0, -1.0, -1.0]))
    mid = map_action(np.array([-0.5, -0.5, -0.5]))
    for lo_v, mid_v, hi_v in zip(lo, mid, map_action(np.array([0.0, 0.0, 0.0]))):
        assert mid_v == pytest.approx((lo_v + hi_v) / 2.0)


def test_map_action_clips_out_of_range_input():
    # defensive: a raw action outside [-1, 1] (shouldn't happen from a
    # tanh-squashed policy, but map_action must not silently extrapolate).
    target_g, roll_error_deg, throttle = map_action(np.array([2.0, -3.0, 5.0]))
    assert target_g == pytest.approx(7.0)
    assert roll_error_deg == pytest.approx(-60.0)
    assert throttle == pytest.approx(1.0)
