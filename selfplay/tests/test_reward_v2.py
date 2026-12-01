"""sp-v2 dense terms: pursuit curriculum and dense position advantage (both off by default)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from selfplay.actions import CENTER
from selfplay.config import EnvConfig, RewardConfig
from selfplay.env import SelfPlayEnv

NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])


def _env(**rw) -> SelfPlayEnv:
    return SelfPlayEnv(EnvConfig(reward=RewardConfig(**rw), opening_preset="arena"), seed=0)


def test_defaults_are_sp_v1():
    rc = RewardConfig()
    assert rc.w_pursuit == 0.0 and rc.w_pos_dense == 0.0


def test_pursuit_scale_anneals():
    env = _env(pursuit_scale_start_deg=30.0, pursuit_scale_end_deg=5.0, pursuit_anneal_steps=1e6)
    env.set_progress(0)
    assert env.pursuit_scale_deg() == pytest.approx(30.0)
    env.set_progress(5e5)
    assert env.pursuit_scale_deg() == pytest.approx(17.5)
    env.set_progress(1e9)
    assert env.pursuit_scale_deg() == pytest.approx(5.0)


def test_pursuit_term_sign_and_range():
    env = _env(pursuit_scale_start_deg=10.0, pursuit_anneal_steps=1e9)
    env.reset(seed=1, options={"opponent": "straight", "learner_side": "a"})
    env._geom = {"d": 400.0, "ata_a": 0.0, "ata_b": 180.0}
    assert env._pursuit_term() == pytest.approx(1.0 - math.exp(-18.0))
    env._geom = {"d": 400.0, "ata_a": 180.0, "ata_b": 0.0}
    assert env._pursuit_term() == pytest.approx(-(1.0 - math.exp(-18.0)))
    rc = env.cfg.reward
    env._geom = {"d": rc.range_center_m + rc.pursuit_range_width_m, "ata_a": 0.0, "ata_b": 180.0}
    assert env._pursuit_term() == pytest.approx(math.exp(-1.0) * (1.0 - math.exp(-18.0)))


def _rollout(env, n=60):
    env.reset(seed=5, options={"opponent": "straight", "learner_side": "b", "sim_seed": 123})
    out = []
    for _ in range(n):
        p0 = {s: env._sum_p(s) for s in "ab"}
        _, r, done, _, _ = env.step(NEUTRAL)
        dp = (env._sum_p(env.L) - p0[env.L]) - (env._sum_p(env.E) - p0[env.E])
        out.append((r, dp, env._pursuit_term(), env.dt * 6))
        if done:
            break
    return out


def test_dense_terms_add_exactly():
    base = _rollout(_env())
    dense = _rollout(_env(w_pursuit=0.7, w_pos_dense=0.3))
    assert len(base) == len(dense) > 10
    for (r0, dp0, _, _), (r1, dp1, pt, dt) in zip(base, dense):
        assert dp0 == pytest.approx(dp1)  # same trajectory
        assert r1 - r0 == pytest.approx(0.3 * dp1 + 0.7 * dt * pt, abs=1e-9)
