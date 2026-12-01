"""hunter (selfplay/holdout_hunter.py): evaluation-only scripted opponent.

Round seeds used here come from the gate seed list at index >= 990 (indices 0-499 are reserved for the
official evaluation)."""
from __future__ import annotations

import ast
import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest

from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from selfplay.holdout_hunter import HunterAgent, build_hunter, draw_params
from selfplay.rounds import RoundTrace, play_round

SRC = Path(__file__).resolve().parents[1] / "holdout_hunter.py"


def _round_seed(index: int) -> int:
    """Same derivation as selfplay/diag6/trace.py gate_seeds (SeedSequence(0).spawn(1000)[index])."""
    assert index >= 700
    return int(np.random.SeedSequence(0).spawn(1000)[index].generate_state(1)[0])


class _Recorder:
    """Wraps an agent and records every obs it sees and every command it returns."""

    def __init__(self, inner):
        self.inner, self.obs, self.cmd, self.dt = inner, [], [], []

    def reset(self, side, init):
        self.inner.reset(side, init)

    def act(self, obs):
        t0 = time.perf_counter()
        c = np.asarray(self.inner.act(obs), dtype=np.float64)
        self.dt.append(time.perf_counter() - t0)
        self.obs.append(np.array(obs, dtype=np.float64))
        self.cmd.append(c.copy())
        return c


@pytest.fixture(scope="module")
def straight_round():
    cfg = ArenaConfig(round_seconds=300.0, opening_preset="host_1008")
    seed = _round_seed(995)
    rec = _Recorder(build_hunter(seed))
    tr = RoundTrace()
    res = play_round(cfg, rec, StraightAgent(), seed=seed, trace=tr)
    return seed, rec, tr, res


def test_same_seed_reproduces_every_command(straight_round):
    seed, rec, _, _ = straight_round
    fresh = build_hunter(seed)
    fresh.reset(0, None)
    replay = np.array([fresh.act(o) for o in rec.obs])
    assert np.array_equal(replay, np.array(rec.cmd))  # bit-identical, every tick
    fresh.reset(0, None)  # reset re-seeds the noise stream: a second pass is identical too
    again = np.array([fresh.act(o) for o in rec.obs])
    assert np.array_equal(again, replay)


def test_different_seeds_draw_different_strength_parameters():
    ps = [dataclasses.astuple(draw_params(s)) for s in range(20)]
    assert len(set(ps)) == 20
    p0 = draw_params(0)
    fields = [f.name for f in dataclasses.fields(p0)]
    for name in ("delay_ticks", "n_max", "aim_sigma_deg", "v_target", "threat_deg", "jink_deg", "floor_m"):
        vals = {getattr(draw_params(s), name) for s in range(20)}
        assert len(vals) > 1, name
    assert draw_params(7) == draw_params(7) and "delay_ticks" in fields
    assert all(4 <= draw_params(s).delay_ticks <= 15 for s in range(50))
    assert all(draw_params(s).n_max < 9.0 for s in range(50))


def test_commands_are_finite_and_in_range(straight_round):
    _, rec, _, _ = straight_round
    cmds = np.array(rec.cmd)
    rng = np.random.default_rng(0)
    ag = build_hunter(123)
    ag.reset(0, None)
    for _ in range(3000):  # random (also extreme) ICD states
        obs = np.zeros(26)
        obs[0], obs[1] = 24.0 + rng.normal(0, 0.01), 121.0 + rng.normal(0, 0.01)
        obs[2] = rng.uniform(200.0, 30000.0)
        obs[3], obs[4], obs[5] = rng.uniform(-180, 180), rng.uniform(-89, 89), rng.uniform(0, 360)
        obs[6:9] = rng.normal(0, 500, 3)
        obs[9:12] = rng.normal(0, 1, 3)
        obs[12] = obs[13] = rng.uniform(150.0, 1100.0)
        obs[14] = rng.uniform(-3, 9)
        obs[18], obs[19] = rng.uniform(-5, 25), rng.uniform(-5, 5)
        obs[20], obs[21] = obs[0] + rng.normal(0, 0.02), obs[1] + rng.normal(0, 0.02)
        obs[22] = rng.uniform(200.0, 30000.0)
        obs[23:26] = rng.normal(0, 500, 3)
        cmds = np.vstack([cmds, ag.act(obs)])
    assert np.all(np.isfinite(cmds))
    assert np.all(np.abs(cmds[:, :3]) <= 1.0)
    assert np.all((cmds[:, 3] >= 0.0) & (cmds[:, 3] <= 1.0))


def test_full_round_vs_straight_no_crash_no_9g(straight_round):
    _, _, tr, res = straight_round
    assert tr.min_alt_m["a"] > 50.0          # the hunter never touches the 50 m floor
    assert res.reason != "collision"
    assert not (res.reason == "crash" and res.winner == "b")
    assert res.max_g_a < 9.0                 # below the 9 G rule all round
    assert res.winner == "a"                 # and it actually beats the straight flyer


def test_act_is_fast(straight_round):
    _, rec, _, _ = straight_round
    mean_us = 1e6 * float(np.mean(rec.dt))
    print(f"hunter act mean {mean_us:.1f} us over {len(rec.dt)} calls")
    assert mean_us < 500.0  # far below 1 ms (typically ~30-80 us)


def test_not_registered_anywhere():
    from selfplay import holdout, opponents
    from selfplay.config import OpponentMix

    assert "hunter" not in opponents.SCRIPTED and "hunter" not in holdout.HOLDOUT
    assert "hunter" not in {f.name for f in dataclasses.fields(OpponentMix)}
    with pytest.raises(ValueError):
        opponents.build_scripted("hunter")


def test_source_is_self_contained():
    """Imports only the stdlib, numpy and the arena Agent interface / sign constants."""
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
    allowed = {"__future__", "dataclasses", "math", "collections", "typing", "numpy",
               "arena.agents.base", "arena.agents.directions"}
    assert mods <= allowed, mods - allowed  # in particular: no torch, no selfplay.guard / holdout / ace


def test_overrides_are_checked():
    with pytest.raises(ValueError):
        HunterAgent(1, no_such_parameter=1.0)
    assert HunterAgent(1, v_target=200.0).p.v_target == 200.0
