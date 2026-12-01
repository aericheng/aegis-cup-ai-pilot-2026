"""sp-v5 reward terms: kill bonus (terminal) and idle penalty (dense, non-potential)."""
from __future__ import annotations

import types

import numpy as np
import pytest

from selfplay.actions import CENTER
from selfplay.config import EnvConfig, RewardConfig
from selfplay.env import SelfPlayEnv

NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])


def test_defaults_off():
    rc = RewardConfig()
    assert rc.w_kill == 0.0 and rc.w_idle == 0.0


def _fake_result(winner, reason):
    score = lambda: types.SimpleNamespace(t_att_s=0.0, s_total=0.0)  # noqa: E731
    return types.SimpleNamespace(winner=winner, reason=reason, round_time_s=10.0, scores={"a": score(), "b": score()})


def _env(**rc):
    env = SelfPlayEnv(EnvConfig(reward=RewardConfig(**rc), opening_preset="arena"), seed=0)
    env.reset(seed=1, options={"opponent": "straight", "learner_side": "a", "sim_seed": 7})
    return env


def test_kill_bonus_only_for_kills():
    env = _env(w_kill=4.0)
    r_kill, _ = env._terminal_reward(_fake_result("a", "kill"))
    r_crash, _ = env._terminal_reward(_fake_result("a", "crash"))
    r_lost, _ = env._terminal_reward(_fake_result("b", "kill"))
    assert r_kill == pytest.approx(10.0 + 4.0)
    assert r_crash == pytest.approx(10.0)
    assert r_lost == pytest.approx(-10.0)


def test_idle_penalty_exact_when_nobody_points_at_anybody():
    base, idle = _env(), _env(w_idle=0.7, idle_ata_deg=30.0)
    hit = 0
    for _ in range(30):
        _, r0, d0, _, _ = base.step(NEUTRAL)
        _, r1, d1, _, _ = idle.step(NEUTRAL)
        assert not d0 and not d1
        g = idle._geom
        both_away = min(g["ata_a"], g["ata_b"]) > 30.0
        expected = -0.7 * 0.1 if both_away else 0.0
        assert r1 - r0 == pytest.approx(expected, abs=1e-9)
        hit += both_away
    assert hit > 0  # the 'arena' beam-passing opening starts with both noses away


def test_idle_penalty_zero_while_learner_chases():
    idle = _env(w_idle=0.7, idle_ata_deg=179.0)  # threshold so high the term can never fire
    base = _env()
    for _ in range(10):
        _, r0, _, _, _ = base.step(NEUTRAL)
        _, r1, _, _, _ = idle.step(NEUTRAL)
        assert r1 - r0 == pytest.approx(0.0, abs=1e-9)
