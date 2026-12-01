"""sp-v4: dense (non-potential) low-altitude penalty w_alt."""
from __future__ import annotations

import numpy as np
import pytest

from selfplay.actions import CENTER
from selfplay.config import EnvConfig, RewardConfig
from selfplay.env import SelfPlayEnv
from selfplay.features import low_altitude_danger

NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])
DIVE = np.array([CENTER, 0, CENTER, 14])  # full nose-down pitch command


def test_default_is_off():
    assert RewardConfig().w_alt == 0.0


def _rollout(w_alt, threshold, action, n=30):
    env = SelfPlayEnv(EnvConfig(reward=RewardConfig(w_alt=w_alt, alt_threshold_m=threshold),
                                opening_preset="arena"), seed=0)
    env.reset(seed=5, options={"opponent": "straight", "learner_side": "a", "sim_seed": 123})
    out = []
    for _ in range(n):
        _, r, done, _, _ = env.step(action)
        st = env._states["a"]
        out.append((r, st.alt_m, float(st.vel_ned_mps[2]), done))
        if done:
            break
    return out, env.cfg.reward


def test_alt_penalty_is_exact_and_learner_only():
    base, _ = _rollout(0.0, 1e6, DIVE)
    pen, rc = _rollout(1.5, 1e6, DIVE)
    assert len(base) == len(pen)
    saw_nonzero = False
    for (r0, a0, v0, d0), (r1, a1, v1, d1) in zip(base, pen):
        assert a0 == pytest.approx(a1) and v0 == pytest.approx(v1)
        if d1:  # terminal step: no dense term (same rule as w_prox / w_pursuit)
            assert r1 - r0 == pytest.approx(0.0, abs=1e-9)
            continue
        danger = low_altitude_danger(a1, v1, rc.alt_threshold_m, rc.low_descent_scale_mps, rc.low_tti_horizon_s)
        assert r1 - r0 == pytest.approx(-1.5 * 0.1 * danger, abs=1e-9)
        saw_nonzero |= danger > 0
    assert saw_nonzero


def test_alt_penalty_zero_when_high_and_level():
    base, _ = _rollout(0.0, 300.0, NEUTRAL, n=10)
    pen, _ = _rollout(1.5, 300.0, NEUTRAL, n=10)
    for (r0, a0, _, _), (r1, a1, _, _) in zip(base, pen):
        assert a1 > 300.0 + 50.0
        assert r1 - r0 == pytest.approx(0.0, abs=1e-9)
