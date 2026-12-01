"""Per-episode opening draw (EnvConfig.opening_mix)."""
from __future__ import annotations

import collections

import numpy as np
import pytest

from selfplay.actions import CENTER
from selfplay.config import EnvConfig, parse_opening_mix
from selfplay.env import SelfPlayEnv

NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])
HOST_DISTS_M = (3000 * 0.3048, 6000 * 0.3048, 9000 * 0.3048)


def test_parse():
    assert parse_opening_mix("") == {}
    m = parse_opening_mix("host_1008=1,offensive=1")
    assert m == {"host_1008": 0.5, "offensive": 0.5}
    with pytest.raises(ValueError):
        parse_opening_mix("tail_chase=1")


def test_default_env_has_single_host_opening():
    env = SelfPlayEnv(EnvConfig(), seed=0)
    assert list(env._arena_cfgs) == ["host_1008"]
    env.reset(seed=1)
    assert min(abs(env.init_dist_m - d) for d in HOST_DISTS_M) < 30.0  # ellipsoidal placement vs local 3D range


def test_mix_draws_every_opening_and_each_has_its_geometry():
    cfg = EnvConfig(opening_mix={"host_1008": 0.4, "offensive": 0.3, "defensive": 0.3})
    env = SelfPlayEnv(cfg, seed=0)
    seen = collections.Counter()
    for i in range(24):
        obs, info = env.reset(seed=100 + i, options={"opponent": "straight"})
        key = env._opening_key
        seen[key] += 1
        assert np.all(np.isfinite(obs))
        if key == "host_1008":
            assert min(abs(env.init_dist_m - d) for d in HOST_DISTS_M) < 30.0
        else:
            assert 1000.0 - 5.0 <= env.init_dist_m <= 2500.0 + 5.0
        _, r, done, _, _ = env.step(NEUTRAL)
        assert np.isfinite(r) and not done
    assert set(seen) == {"host_1008", "offensive", "defensive"}


def test_forced_opening_option_and_outcome_field():
    env = SelfPlayEnv(EnvConfig(opening_mix={"host_1008": 0.5, "head_on": 0.5}), seed=0)
    env.reset(seed=3, options={"opponent": "straight", "opening": "head_on"})
    assert env._opening_key == "head_on"
    done, info = False, {}
    while not done:
        _, _, done, _, info = env.step(NEUTRAL)
    assert info["outcome"]["opening"] == "head_on"
    with pytest.raises(ValueError):
        env.reset(seed=4, options={"opening": "offensive"})
