"""Scripted opponents, round loop parity, clean-room import hygiene."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from selfplay.opponents import A150_SPEC, V1_BASE_0929B, DiveLowAgent, a150_overrides, build_a150
from selfplay.rounds import play_round

REPO = Path(__file__).resolve().parents[2]


class AltRecorder:
    def __init__(self, inner):
        self.inner = inner
        self.alts = []

    def reset(self, side, init):
        self.alts = []
        self.inner.reset(side, init)

    def act(self, obs):
        self.alts.append(float(obs[2]) * 0.3048)
        return self.inner.act(obs)


def _const_from_source(path: Path, name: str) -> str:
    """Read a module-level string constant with ast (the file is never imported or run)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_a150_spec_matches_repo_sources():
    assert _const_from_source(REPO / "tools" / "preflight.py", "FALLBACK_A150_SPEC") == A150_SPEC
    assert _const_from_source(REPO / "arena" / "agent_spec.py", "_V1_BASE_0929B") == V1_BASE_0929B


def test_a150_builds_with_every_override_applied():
    agent = build_a150()
    core = agent._core.cfg
    ov = a150_overrides()
    assert core.geometric_intercept is True and core.gated_gi_v33 is True
    assert core.standoff_m == pytest.approx(float(ov["standoff_m"]))
    assert agent._wrapper.cfg.look_ahead_s == pytest.approx(8.0)
    assert ov["merge_break_warning_s"] == "5.017851076562811"  # A150 value overrides the base 6.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dive_low_goes_below_400m(seed):
    cfg = ArenaConfig(opening_preset="host_1008", round_seconds=120.0)
    dive = AltRecorder(DiveLowAgent(seed=seed))
    res = play_round(cfg, dive, StraightAgent(), seed=seed)
    alts = np.array(dive.alts)
    assert alts[0] > 3000.0  # starts in the 10k-20k ft band
    assert alts.min() < 400.0, alts.min()
    assert res.reason != "crash" or alts.min() >= 50.0  # it does not fly itself into the ground here


def test_play_round_matches_arena_run_round():
    """selfplay.rounds.play_round == arena.match.run_round on the 'arena' opening."""
    from arena.match import run_round

    cfg = ArenaConfig(round_seconds=60.0)
    r1 = run_round(cfg, DiveLowAgent(seed=4), StraightAgent(), seed=11)
    r2 = play_round(cfg, DiveLowAgent(seed=4), StraightAgent(), seed=11)
    assert (r1.winner, r1.reason, r1.round_time_s) == (r2.winner, r2.reason, r2.round_time_s)
    for s in ("a", "b"):
        assert r1.scores[s].s_total == r2.scores[s].s_total
        assert r1.scores[s].t_att_s == r2.scores[s].t_att_s


def test_selfplay_never_loads_third_party_agent_modules():
    """Importing and exercising the whole package (env with every opponent
    kind, both openings, evaluation round) must not pull in any korea_* or
    third_party_* module, nor arena.agent_spec / player.player_bfm that import them.
    Only drawing the sp-v3 sparring opponent 'korea' may load them (selfplay/sparring.py)."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import selfplay.env, selfplay.train, selfplay.evaluate, selfplay.policy, selfplay.rounds\n"
        "import selfplay.sparring, selfplay.run_segments\n"
        "from selfplay.env import SelfPlayEnv\n"
        "from selfplay.config import EnvConfig\n"
        "for preset in ('arena', 'host_1008'):\n"
        "    env = SelfPlayEnv(EnvConfig(opening_preset=preset), seed=0)\n"
        "    for opp in ('straight', 'a150', 'dive_low'):\n"
        "        env.reset(options={'opponent': opp}); env.step(env.action_space.sample())\n"
        "bad = sorted(m for m in sys.modules if 'korea' in m or 'third_party' in m or m in ('arena.agent_spec', 'player.player_bfm'))\n"
        "print('BAD', bad)\n"
    ) % str(REPO)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO), timeout=300)
    assert out.returncode == 0, out.stderr
    assert "BAD []" in out.stdout, out.stdout


def test_play_round_trace_attributes_crash_to_the_right_side(place):
    from selfplay.rounds import RoundTrace

    from .helpers import LAT0, LON0, ConstAgent, offset, plan

    def low(cfg, rng):
        a = plan(LAT0, LON0, 15000.0, 0.0, cfg)
        lat_b, lon_b = offset(LAT0, LON0, 90.0, 2743.2)
        return a, plan(lat_b, lon_b, 2000.0, 180.0, cfg)

    place(low)
    tr = RoundTrace()
    res = play_round(ArenaConfig(), StraightAgent(), ConstAgent((0.0, 1.0, 0.0, 1.0)), seed=0, trace=tr)  # b: full push
    assert res.reason == "crash" and res.winner == "a"
    assert tr.final_alt_m["b"] < 50.0 <= tr.final_alt_m["a"]
    assert tr.min_alt_m["b"] == tr.final_alt_m["b"]


def test_evaluate_play_one_fields(tmp_path):
    from selfplay import evaluate
    from selfplay.policy import NumpyPolicy

    rng = np.random.default_rng(0)
    from selfplay.features import OBS_DIM

    pol = NumpyPolicy([rng.normal(size=(16, OBS_DIM)) * 0.1], [np.zeros(16)], rng.normal(size=(84, 16)) * 0.1,
                      np.zeros(84), [21] * 4)
    path = tmp_path / "p.npz"
    pol.save(path)
    for opp in ("straight", "a150", "dive_low"):
        row = evaluate.play_one({"policy": str(path), "opponent": opp, "seat": "b", "seed": 3, "round_seconds": 20.0,
                                 "opening": "host_1008", "action_curve": 1.5, "proxy_cone_deg": 5.0})
        for k in ("result", "reason", "kill", "killed", "learner_crashed", "enemy_crashed", "collision",
                  "min_alt_learner_m", "min_alt_enemy_m", "length_s", "t_att_learner", "t_att_enemy"):
            assert k in row
    s = evaluate.summarise([row])
    assert set(evaluate.SUMMARY_FIELDS) == set(s)
