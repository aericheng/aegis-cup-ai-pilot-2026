"""SelfPlayEnv: spaces, seat symmetry, control signs, the four terminations."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN, RUDDER_YAW_SIGN
from selfplay.actions import CENTER, bins_to_semantic, semantic_to_bins, semantic_to_surfaces
from selfplay.config import EnvConfig, RewardConfig
from selfplay.env import SelfPlayEnv
from selfplay.features import OBS_DIM, IDX

from .helpers import LAT0, LON0, ConstAgent, offset, plan

NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])


def _env(**kw) -> SelfPlayEnv:
    kw.setdefault("opening_preset", "arena")
    return SelfPlayEnv(EnvConfig(**kw), seed=0)


# ---------------------------------------------------------------- spaces
@pytest.mark.parametrize("preset", ["arena", "host_1008"])
def test_reset_step_shapes_and_dtypes(preset):
    env = _env(opening_preset=preset)
    assert env.action_space.nvec.tolist() == [21, 21, 21, 21]
    obs, info = env.reset(seed=3, options={"opponent": "straight"})
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert info["learner_side"] in ("a", "b")
    for _ in range(20):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert isinstance(r, float) and np.isfinite(r)
        assert term is False and trunc is False
    # one step = 6 ticks of 1/60 s
    assert env.ref.t == pytest.approx(20 * 6 / 60.0)


# ------------------------------------------------------------- symmetry
def test_seat_symmetry_swapped_states_give_swapped_obs(place):
    """Swap the two aircraft's initial conditions and the seats: the learner
    (now in seat b) must see exactly what it saw in seat a, and get the same
    reward, step after step."""
    cfg_holder = {}

    def geometry(swap):
        def fn(cfg, rng):
            a = plan(LAT0, LON0, 15000.0, 30.0, cfg)
            lat_b, lon_b = offset(LAT0, LON0, 75.0, 1800.0)
            b = plan(lat_b, lon_b, 14000.0, 250.0, cfg)
            cfg_holder["cfg"] = cfg
            return (b, a) if swap else (a, b)
        return fn

    rng = np.random.default_rng(7)
    actions = [rng.integers(0, 21, size=4) for _ in range(60)]
    traces = []
    for swap, side in ((False, "a"), (True, "b")):
        place(geometry(swap))
        env = _env()
        obs, _ = env.reset(seed=1, options={"opponent_agent": ConstAgent((0.1, -0.05, 0.0, 0.8)), "learner_side": side})
        o_list, r_list = [obs], []
        for a in actions:
            obs, r, term, _, _ = env.step(a)
            o_list.append(obs)
            r_list.append(r)
            assert not term
        traces.append((np.array(o_list), np.array(r_list)))
    (oa, ra), (ob, rb) = traces
    np.testing.assert_allclose(oa, ob, atol=1e-4)
    np.testing.assert_allclose(ra, rb, atol=1e-3)


# ---------------------------------------------------------------- signs
def test_semantic_mapping_uses_directions_constants():
    s = semantic_to_surfaces(1.0, 1.0, 1.0, 1.0)
    assert s[0] == AILERON_ROLL_SIGN and s[1] == ELEVATOR_PULL_SIGN and s[2] == RUDDER_YAW_SIGN and s[3] == 1.0
    assert bins_to_semantic([20, 20, 20, 20]) == (1.0, 1.0, 1.0, 1.0)
    assert bins_to_semantic([0, 0, 0, 0]) == (-1.0, -1.0, -1.0, 0.0)
    assert bins_to_semantic([CENTER] * 3 + [10]) == (0.0, 0.0, 0.0, 0.5)
    for b in range(21):
        assert semantic_to_bins(*bins_to_semantic([b, b, b, b]))[0] == b


def _run_held(bins, steps=10, seed=0):
    env = _env(learner_side="a")
    env.reset(seed=seed, options={"opponent": "straight", "sim_seed": 123})
    for _ in range(steps):
        env.step(np.asarray(bins))
    return env.sim.fdm_a.fdm


@pytest.mark.parametrize("axis,prop,positive", [
    (1, "attitude/theta-deg", True),   # pull -> nose up
    (0, "velocities/p-rad_sec", True),  # roll right -> +p
    (2, "attitude/psi-deg", True),      # yaw right -> heading increases
])
def test_action_directions_match_semantics(axis, prop, positive):
    base = _run_held(NEUTRAL)[prop]
    hi = NEUTRAL.copy(); hi[axis] = 20
    lo = NEUTRAL.copy(); lo[axis] = 0
    v_hi, v_lo = _run_held(hi)[prop], _run_held(lo)[prop]
    if prop == "attitude/psi-deg":
        d_hi = (v_hi - base + 180) % 360 - 180
        d_lo = (v_lo - base + 180) % 360 - 180
    else:
        d_hi, d_lo = v_hi - base, v_lo - base
    assert d_hi > 0 and d_lo < 0, (prop, base, v_hi, v_lo)


def test_pull_bin_raises_g_in_obs():
    env = _env(learner_side="a")
    env.reset(seed=0, options={"opponent": "straight", "sim_seed": 5})
    pull = NEUTRAL.copy(); pull[1] = 20
    for _ in range(8):
        obs, *_ = env.step(pull)
    assert obs[IDX["g"]] * 9.0 > 3.0  # canonical G feature, pull-positive


def test_throttle_bins_change_speed():
    v = {}
    for t in (0, 20):
        b = NEUTRAL.copy(); b[3] = t
        v[t] = _run_held(b, steps=50)["velocities/vt-fps"]
    assert v[20] > v[0] + 20.0


# ---------------------------------------------------------- terminations
def _run_until_done(env, bins, max_steps=3000):
    for _ in range(max_steps):
        obs, r, term, trunc, info = env.step(np.asarray(bins))
        if term:
            return r, info["outcome"]
    raise AssertionError("episode did not terminate")


def test_kill_and_killed(place):
    """Enemy 600 m dead ahead on the same heading/altitude. The real cone is
    +-1 deg; this test widens it to 20 deg (test-only ArenaConfig tweak)
    because neither side here aims -- what is under test is the env's kill
    handling and reward sign, not the referee (covered by tests/)."""
    def ahead(cfg, rng):
        a = plan(LAT0, LON0, 15000.0, 0.0, cfg)
        lat_b, lon_b = offset(LAT0, LON0, 0.0, 600.0)
        return a, plan(lat_b, lon_b, 15000.0, 0.0, cfg)

    place(ahead)
    rc = RewardConfig()
    # learner behind (seat a) -> learner kills
    env = _env(learner_side="a")
    env.arena_cfg.cone_half_angle_deg = 20.0
    env.reset(seed=0, options={"opponent_agent": ConstAgent()})
    r, out = _run_until_done(env, NEUTRAL)
    assert out["reason"] == "kill" and out["result"] == 1
    assert out["terminal_reward"] == pytest.approx(rc.w_win)
    assert r > rc.w_win / 2
    # learner ahead (seat b) -> learner is killed
    env = _env(learner_side="b")
    env.arena_cfg.cone_half_angle_deg = 20.0
    env.reset(seed=0, options={"opponent_agent": ConstAgent()})
    r, out = _run_until_done(env, NEUTRAL)
    assert out["reason"] == "kill" and out["result"] == -1
    assert out["terminal_reward"] == pytest.approx(-rc.w_win)
    assert r < -rc.w_win / 2


def test_crash_penalised_beyond_loss(place):
    def low(cfg, rng):
        a = plan(LAT0, LON0, 2000.0, 0.0, cfg)
        lat_b, lon_b = offset(LAT0, LON0, 90.0, 2743.2)
        return a, plan(lat_b, lon_b, 15000.0, 180.0, cfg)

    place(low)
    rc = RewardConfig()
    env = _env(learner_side="a")
    env.reset(seed=0, options={"opponent": "straight"})
    push = NEUTRAL.copy(); push[1] = 0  # full push, nose down
    r, out = _run_until_done(env, push)
    assert out["reason"] == "crash" and out["result"] == -1 and out["learner_crashed"]
    assert out["terminal_reward"] == pytest.approx(-rc.w_win - rc.w_crash)
    assert out["min_alt_learner_m"] < 50.0


def test_low_altitude_potential_penalises_dive(place):
    """Same low start: diving toward the floor must collect strictly more
    negative shaping than holding level, before any crash happens."""
    def low(cfg, rng):
        a = plan(LAT0, LON0, 2000.0, 0.0, cfg)
        lat_b, lon_b = offset(LAT0, LON0, 90.0, 2743.2)
        return a, plan(lat_b, lon_b, 15000.0, 180.0, cfg)

    place(low)
    sums = {}
    for name, pitch in (("dive", 4), ("level", 12)):
        env = _env(learner_side="a")
        env.reset(seed=0, options={"opponent": "straight"})
        b = NEUTRAL.copy(); b[1] = pitch
        tot = 0.0
        for _ in range(25):
            _, r, term, _, _ = env.step(b)
            assert not term
            tot += r
        sums[name] = tot
    assert sums["dive"] < sums["level"] - 0.5, sums


def test_collision(place):
    def head_on(cfg, rng):
        a = plan(LAT0, LON0, 15000.0, 0.0, cfg)
        lat_b, lon_b = offset(LAT0, LON0, 0.0, 400.0)
        return a, plan(lat_b, lon_b, 15000.0, 180.0, cfg)

    place(head_on)
    rc = RewardConfig()
    env = _env(learner_side="a")
    env.reset(seed=0, options={"opponent_agent": ConstAgent((0.0, 0.0, 0.0, 0.5))})
    r, out = _run_until_done(env, [CENTER, CENTER, CENTER, 10])
    assert out["reason"] == "collision"
    assert out["terminal_reward"] == pytest.approx(-rc.w_collision)
    assert out["terminal_reward"] < 0

    # Whoever the referee's tiebreak names (the RoundResult is kept as-is for
    # statistics), a collision pays the learner exactly -w_collision < 0 -- from
    # the winner's seat and from the loser's seat alike.
    res = env._result
    for winner in ("a", "b", None):
        r_col, o_col = env._terminal_reward(dataclasses.replace(res, reason="collision", winner=winner))
        assert r_col == pytest.approx(-rc.w_collision) and r_col < 0
        assert r_col < -rc.w_win  # ramming must also be worse than being shot
        assert o_col["result"] == {"a": 1, "b": -1, None: 0}[winner]  # referee verdict still reported

    # Same scores, learner ahead: winning on time must pay more than ramming.
    sc = dict(res.scores)
    sc["a"] = dataclasses.replace(sc["a"], s_total=sc["b"].s_total + 5000.0)
    r_to, o_to = env._terminal_reward(dataclasses.replace(res, reason="timeout", winner="a", scores=sc))
    r_col, _ = env._terminal_reward(dataclasses.replace(res, reason="collision", winner="a", scores=sc))
    assert o_to["result"] == 1 and r_to > 0
    assert r_to > r_col


def test_timeout_sign_follows_score(place):
    """Short round (5 s), 9000 ft beam start, no events: timeout, and the
    terminal reward has the sign of (S_learner - S_enemy)."""
    env = _env(round_seconds=5.0)
    seen = set()
    for seed in range(6):
        env.reset(seed=seed, options={"opponent": "straight"})
        r, out = _run_until_done(env, NEUTRAL)
        assert out["reason"] in ("timeout", "void")
        assert out["length_s"] == pytest.approx(5.0, abs=1e-6)
        ds = out["s_learner"] - out["s_enemy"]
        assert np.sign(out["terminal_reward"]) == np.sign(ds)
        seen.add(int(np.sign(ds)))
    assert seen  # at least one decided timeout


def test_feature_rule_constants_match_arena_config():
    from arena import geometry as geo
    from arena.config import ArenaConfig
    from selfplay import features as F

    c = ArenaConfig()
    assert F.CRASH_ALT_M == c.crash_alt_m == 50.0
    assert F.GUN_MIN_M == pytest.approx(c.attack_min_range_ft * geo.FT2M) and F.GUN_MIN_M == pytest.approx(152.4)
    assert F.GUN_MAX_M == pytest.approx(c.attack_max_range_ft * geo.FT2M) and F.GUN_MAX_M == pytest.approx(914.4)
    assert F.CONE_DEG == c.cone_half_angle_deg == 1.0
    assert F.KILL_S == c.kill_seconds == 3.0
    assert F.FT2M == geo.FT2M
