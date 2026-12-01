"""sp-v5 lineage setup: no win reward for an enemy ground crash, ground guard inside training."""
from __future__ import annotations

import types

import numpy as np
import pytest

from selfplay import train
from selfplay.actions import CENTER
from selfplay.config import EnvConfig, OpponentMix, RewardConfig, env_config_from_dict, to_jsonable
from selfplay.env import SelfPlayEnv
from selfplay.policy import NumpyPolicy

NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])
DIVE = np.array([CENTER, 8, CENTER, 14])  # gentle nose-down: a steady descent into the ground in ~27 s
# (full nose-down stick does not crash: the aircraft tumbles into an outside loop at altitude)


def test_defaults_are_the_old_behaviour():
    assert RewardConfig().enemy_crash_win_scale == 1.0
    c = EnvConfig()
    assert c.guard is False and (c.guard_floor_m, c.guard_look_ahead_s) == (100.0, 5.0)
    old = to_jsonable(EnvConfig())  # a pre-sp-v5 config.json has none of the new keys
    old["reward"].pop("enemy_crash_win_scale")
    for k in ("guard", "guard_floor_m", "guard_look_ahead_s"):
        old.pop(k)
    assert env_config_from_dict(old) == EnvConfig()


def _fake_result(winner, reason):
    score = lambda: types.SimpleNamespace(t_att_s=0.0, s_total=0.0)  # noqa: E731
    return types.SimpleNamespace(winner=winner, reason=reason, round_time_s=10.0, scores={"a": score(), "b": score()})


def _env(guard=False, **rc):
    env = SelfPlayEnv(EnvConfig(reward=RewardConfig(**rc), opening_preset="arena", guard=guard,
                                opponents=OpponentMix(snapshot_stochastic=False)), seed=0)
    env.reset(seed=1, options={"opponent": "straight", "learner_side": "a", "sim_seed": 7})
    return env


@pytest.mark.parametrize("scale", [1.0, 0.0, 0.25])
def test_enemy_crash_win_is_scaled_and_nothing_else(scale):
    env = _env(enemy_crash_win_scale=scale, w_kill=4.0)
    assert env._states["a"].alt_m > env.arena_cfg.crash_alt_m  # the learner is flying: a crash is the enemy's
    assert env._terminal_reward(_fake_result("a", "crash"))[0] == pytest.approx(10.0 * scale)
    assert env._terminal_reward(_fake_result("a", "kill"))[0] == pytest.approx(10.0 + 4.0)
    assert env._terminal_reward(_fake_result("b", "kill"))[0] == pytest.approx(-10.0)
    assert env._terminal_reward(_fake_result("a", "collision"))[0] == pytest.approx(-15.0)
    env._states["a"] = types.SimpleNamespace(alt_m=10.0)  # the learner's own crash: loss + crash penalty
    assert env._terminal_reward(_fake_result("b", "crash"))[0] == pytest.approx(-10.0 - 10.0)


def _fly(env, action, n=900):
    out = None
    for _ in range(n):
        _, _, done, _, info = env.step(action)
        if done:
            out = info["outcome"]
            break
    return out


def test_guard_keeps_a_diving_learner_alive():
    env_free = _env(guard=False)
    out = _fly(env_free, DIVE)
    assert out is not None and out["reason"] == "crash" and out["learner_crashed"] and out["guard_s_learner"] == 0.0

    env = _env(guard=True)
    own = env.prev_u["a"]
    for _ in range(900):  # 90 s of nose-down stick
        _, _, done, _, info = env.step(DIVE)
        if env.guard_ticks["a"] == 0:
            own = env.prev_u["a"]  # the policy's command, taken before the guard ever acted
        assert np.array_equal(env.prev_u["a"], own)  # the observation keeps the policy's own command
        if done:
            break
    out = info.get("outcome")
    assert out is None or not out["learner_crashed"]
    assert env.min_alt["a"] > env.arena_cfg.crash_alt_m
    assert env.guard_ticks["a"] > 0 and own[1] < 0.0


class _ScriptedDiver:
    """A scripted (non-snapshot) opponent holding a gentle nose-down stick: it has no ground guard."""

    def reset(self, side, init):
        pass

    def act(self, obs):
        from selfplay.actions import bins_to_semantic, semantic_to_surfaces
        return semantic_to_surfaces(*bins_to_semantic(DIVE, 1.5))


def test_guard_never_overrides_a_scripted_opponent():
    env = _env(guard=True)
    env.reset(seed=1, options={"opponent_agent": _ScriptedDiver(), "learner_side": "a", "sim_seed": 7})
    out = _fly(env, NEUTRAL)
    assert out is not None and out["reason"] == "crash" and out["enemy_crashed"]  # nobody pulled it up
    assert env.guard_ticks["b"] == 0 and out["guard_s_enemy"] == 0.0


def _diving_snapshot(path):
    """A policy that always outputs DIVE (zero weights, biased action logits)."""
    act_b = np.zeros(84)
    for ch, b in enumerate(DIVE):
        act_b[21 * ch + int(b)] = 10.0
    NumpyPolicy([np.zeros((8, 44))], [np.zeros(8)], np.zeros((84, 8)), act_b, [21, 21, 21, 21]).save(path)
    return str(path)


def test_guard_also_flies_snapshot_opponents(tmp_path):
    snap = _diving_snapshot(tmp_path / "snap_000000000001.npz")
    opts = {"opponent": snap, "learner_side": "a", "sim_seed": 7}

    env = _env(guard=False)
    env.reset(seed=1, options=opts)
    out = _fly(env, NEUTRAL)
    assert out["reason"] == "crash" and out["enemy_crashed"] and out["result"] == 1 and out["guard_s_enemy"] == 0.0

    env = _env(guard=True)
    env.reset(seed=1, options=opts)
    out = _fly(env, NEUTRAL)
    assert out is None or not out["enemy_crashed"]
    assert env.min_alt["b"] > env.arena_cfg.crash_alt_m and env.guard_ticks["b"] > 0


def test_guard_counters_reset_and_reach_the_outcome():
    env = _env(guard=True)
    _fly(env, DIVE, n=400)
    assert env.guard_ticks["a"] > 0
    env.reset(seed=2, options={"opponent": "straight", "learner_side": "b", "sim_seed": 8})
    assert env.guard_ticks == {"a": 0, "b": 0}
    env.guard_ticks["b"] = 120
    _, outcome = env._terminal_reward(_fake_result("b", "kill"))
    assert outcome["guard_s_learner"] == pytest.approx(2.0) and outcome["guard_s_enemy"] == 0.0


def test_guard_off_leaves_the_rollout_untouched():
    """guard=True must not change anything while nobody is near the ground."""
    a, b = _env(guard=False), _env(guard=True)
    for _ in range(50):
        oa, ra, da, _, _ = a.step(NEUTRAL)
        ob, rb, db, _, _ = b.step(NEUTRAL)
        assert np.array_equal(oa, ob) and ra == rb and da == db
    assert b.guard_ticks == {"a": 0, "b": 0}


def test_train_flags_reach_the_config_and_are_fixed_on_resume():
    args = train.parse_args(["--enemy-crash-win-scale", "0", "--guard", "--guard-floor-m", "120", "--guard-look-s", "4"])
    assert (args.enemy_crash_win_scale, args.guard, args.guard_floor_m, args.guard_look_s) == (0.0, True, 120.0, 4.0)
    assert set(train.resume_overrides(args)[1]) == {"enemy_crash_win_scale", "guard", "guard_floor_m", "guard_look_s"}
    d = train.parse_args([])
    assert (d.enemy_crash_win_scale, d.guard, d.guard_floor_m, d.guard_look_s) == (1.0, False, 100.0, 5.0)
    assert {"guard_s_learner", "guard_s_enemy"} <= set(train.EPISODE_FIELDS)
