"""P0-a item 3: the ``ace`` key of OpponentMix (selfplay/config.py) and its builder in opponents.build_scripted.

The switch must be invisible while it sits at its default 0.0: same sampling list, same JSON (config.json and the
regress.py env fingerprint), so every pre-sp-v6 run replays bit for bit.
"""
import dataclasses
import json

import numpy as np
import pytest

from selfplay import opponents
from selfplay.config import EnvConfig, OpponentMix, env_config_from_dict, to_jsonable

OLD_KINDS = ["selfplay", "straight", "a150", "dive_low", "korea"]


def test_default_is_the_old_mix():
    mix = OpponentMix()
    assert mix.ace == 0.0
    w = mix.weights()
    assert list(w) == OLD_KINDS  # same keys in the same order -> env._sample_opponent draws exactly as before
    assert w == {"selfplay": 0.5, "straight": 0.05, "a150": 0.25, "dive_low": 0.2, "korea": 0.0}
    names = [f.name for f in dataclasses.fields(OpponentMix)]  # appended, positional construction unchanged
    assert names.index("ace") == names.index("snapshot_stochastic") + 1
    assert all(names.index(n) > names.index("snapshot_stochastic") for n in names[names.index("ace"):])


def test_default_is_absent_from_json():
    d = to_jsonable(EnvConfig())
    assert "ace" not in d["opponents"]
    assert list(d["opponents"]) == ["selfplay", "straight", "a150", "dive_low", "korea", "latest_frac", "pfsp_power",
                                    "snapshot_stochastic"]
    # an explicit zero is the default too
    assert "ace" not in to_jsonable(EnvConfig(opponents=OpponentMix.parse("ace=0")))["opponents"]
    # an old config.json (no ace key) loads, and a default config survives the round trip
    back = env_config_from_dict(json.loads(json.dumps(d)))
    assert back.opponents == OpponentMix() and to_jsonable(back) == d


def test_switched_on_is_recorded_and_sampled():
    mix = OpponentMix.parse("selfplay=0.4,a150=0.2,dive_low=0.15,straight=0.05,ace=0.2")
    w = mix.weights()
    assert list(w) == OLD_KINDS + ["ace"]
    assert w["ace"] == pytest.approx(0.2) and sum(w.values()) == pytest.approx(1.0)
    cfg = EnvConfig(opponents=mix)
    d = to_jsonable(cfg)
    assert d["opponents"]["ace"] == 0.2
    assert env_config_from_dict(json.loads(json.dumps(d))).opponents == mix


def test_negative_weight_is_off():
    w = OpponentMix(ace=-1.0).weights()
    assert list(w) == OLD_KINDS


def test_build_scripted_ace():
    from arena.agents.base import InitInfo
    from selfplay.ace import AceAgent, build_ace

    assert "ace" not in opponents.SCRIPTED  # built lazily, like korea; the table of always-on scripts is unchanged
    init = InitInfo(lat_deg=24.0, lon_deg=121.0, alt_ft=15000.0, psi_deg=30.0, speed_kts=340.0, sim_hz=60)
    a = opponents.build_scripted("ace", seed=123)
    b = build_ace(seed=123)
    assert isinstance(a, AceAgent) and type(a) is type(b)
    a.reset(0, init)
    b.reset(0, init)
    assert a.params == b.params and a.params  # same seed -> same per-round strength draw
    c = opponents.build_scripted("ace", seed=124)
    c.reset(0, init)
    assert c.params != a.params


def test_env_samples_ace_only_when_on():
    from selfplay.env import SelfPlayEnv

    def kinds(mix, n=40):
        env = SelfPlayEnv(EnvConfig(opponents=mix), seed=11)
        out = [env._sample_opponent()[0] for _ in range(n)]
        env.close()
        return out

    off = kinds(OpponentMix.parse("selfplay=0,a150=0.5,dive_low=0.5,straight=0"))
    assert "ace" not in off
    on = kinds(OpponentMix.parse("selfplay=0,a150=0.25,dive_low=0.25,straight=0,ace=0.5"))
    assert 8 <= on.count("ace") <= 32


def test_default_draws_are_unchanged_by_the_new_key():
    """The opponent-kind draw of a pre-sp-v6 mix: same RNG, same sequence as the old five-key list."""
    from selfplay.env import SelfPlayEnv

    mix = OpponentMix.parse("selfplay=0,a150=0.4,dive_low=0.4,straight=0.2")
    env = SelfPlayEnv(EnvConfig(opponents=mix), seed=5)
    got = [env._sample_opponent()[0] for _ in range(30)]
    env.close()
    rng = np.random.default_rng(5)
    p = [0.0, 0.2, 0.4, 0.4, 0.0]
    want = []
    for _ in range(30):
        want.append(OLD_KINDS[int(rng.choice(5, p=p))])
        rng.integers(2**31)  # the scripted opponent's seed
    assert got == want
