"""Held-out opponents: usable by evaluate.py, impossible to train on."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from arena.config import ArenaConfig
from selfplay.config import OpponentMix
from selfplay.holdout import HOLDOUT, build_holdout
from selfplay.opponents import SCRIPTED, build_scripted
from selfplay.rounds import RoundTrace, play_round
from selfplay.opponents import build_a150


def test_holdout_names_cannot_enter_the_training_mix():
    fields = {f.name for f in dataclasses.fields(OpponentMix)}
    for name in HOLDOUT:
        assert name not in fields and name not in SCRIPTED
        with pytest.raises(ValueError):
            OpponentMix.parse(f"{name}=0.5")
        with pytest.raises(ValueError):
            build_scripted(name)


@pytest.mark.parametrize("name", sorted(HOLDOUT))
def test_holdout_agent_flies_a_round_without_crashing(name):
    cfg = ArenaConfig(round_seconds=60.0, opening_preset="host_1008")
    me, opp = build_holdout(name, seed=3), build_a150()
    tr = RoundTrace()
    res = play_round(cfg, me, opp, seed=3, trace=tr)
    assert tr.min_alt_m["a"] > 50.0  # the held-out agent itself never hits the ground
    assert res.reason in ("timeout", "void", "kill", "crash", "collision")


def test_holdout_commands_are_finite_and_bounded():
    for name in HOLDOUT:
        ag = build_holdout(name, seed=1)
        obs = np.zeros(26)
        obs[2] = 10000.0  # 10,000 ft
        obs[6] = 600.0    # ~183 m/s north
        obs[13] = 600.0
        obs[14] = 1.0
        obs[20] = 0.02    # enemy a bit north-east, same altitude
        obs[21] = 0.02
        obs[22] = 10000.0
        a = ag.act(obs)
        assert a.shape == (4,) and np.all(np.isfinite(a))
        assert np.all(np.abs(a[:3]) <= 1.0) and 0.0 <= a[3] <= 1.0
