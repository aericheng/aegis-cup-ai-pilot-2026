"""Ground guard (selfplay/guard.py) and the fixed pass gate (selfplay/gate.py)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from arena.agents.base import Agent, InitInfo
from arena.config import ArenaConfig
from selfplay import gate
from selfplay import holdout as H
from selfplay.guard import GuardConfig, GuardedAgent, guard_active, guard_command, pull_up_command
from selfplay.policy import NumpyPolicy
from selfplay.rounds import RoundTrace, play_round

FT = 0.3048


def _obs(alt_m=1000.0, v_down_mps=0.0, roll_deg=0.0, g=1.0, vt_mps=200.0):
    obs = np.zeros(26)
    obs[2] = alt_m / FT
    obs[3] = roll_deg
    obs[6] = math.sqrt(max(vt_mps ** 2 - v_down_mps ** 2, 0.0)) / FT
    obs[8] = v_down_mps / FT
    obs[13] = vt_mps / FT
    obs[14] = g
    obs[20], obs[21], obs[22] = 0.02, 0.02, alt_m / FT
    return obs


def test_guard_triggers_on_floor_and_on_predicted_floor():
    c = GuardConfig(floor_m=100.0, look_ahead_s=5.0)
    assert not guard_active(_obs(alt_m=101.0), c)
    assert guard_active(_obs(alt_m=99.0), c)
    assert not guard_active(_obs(alt_m=600.0, v_down_mps=99.0), c)   # 600 - 495 = 105
    assert guard_active(_obs(alt_m=600.0, v_down_mps=101.0), c)      # 600 - 505 = 95
    assert not guard_active(_obs(alt_m=101.0, v_down_mps=-50.0), c)  # climbing
    assert guard_command(_obs(alt_m=5000.0), c) is None
    assert guard_command(_obs(alt_m=50.0), c) is not None


def test_pull_up_is_the_holdout_ground_guard_law():
    rng = np.random.default_rng(0)
    c = GuardConfig()
    sc = H.SteerConfig(floor_m=c.floor_m, look_ahead_s=c.look_ahead_s, max_g=c.max_g)
    assert (sc.roll_kp, sc.g_kp, sc.g_ff) == (c.roll_kp, c.g_kp, c.g_ff)
    n = 0
    for _ in range(400):
        obs = _obs(alt_m=rng.uniform(20.0, 1500.0), v_down_mps=rng.uniform(-50.0, 250.0),
                   roll_deg=rng.uniform(-180.0, 180.0), g=rng.uniform(-2.0, 9.0), vt_mps=rng.uniform(260.0, 350.0))
        obs[4], obs[5] = rng.uniform(-80.0, 80.0), rng.uniform(-180.0, 180.0)
        if not guard_active(obs, c):
            continue
        n += 1
        o = H._parse(obs)
        np.testing.assert_allclose(pull_up_command(obs, c), H._steer(o, o.vel, sc, throttle=1.0), atol=1e-12)
    assert n > 100


class _Diver(Agent):
    """Steers 60 deg nose-down forever (its own ground guard disabled)."""

    def __init__(self) -> None:
        self.c = H.SteerConfig(floor_m=-1e9, look_ahead_s=0.0)

    def reset(self, side: int, init: InitInfo) -> None:
        pass

    def act(self, obs):
        o = H._parse(obs)
        return H._steer(o, H._direction(math.atan2(o.vel[1], o.vel[0]), -60.0), self.c, throttle=1.0)


def test_guarded_agent_keeps_a_diving_pilot_off_the_ground():
    cfg = ArenaConfig(round_seconds=90.0, opening_preset="host_1008")
    tr = RoundTrace()
    res = play_round(cfg, _Diver(), H.build_holdout("evader", seed=1), seed=1, trace=tr)
    assert res.reason == "crash" and tr.final_alt_m["a"] < cfg.crash_alt_m  # the bare diver does crash

    me = GuardedAgent(_Diver(), GuardConfig())
    tr = RoundTrace()
    res = play_round(cfg, me, H.build_holdout("evader", seed=1), seed=1, trace=tr)
    assert tr.min_alt_m["a"] > cfg.crash_alt_m and me.guard_ticks > 0
    assert not (res.reason == "crash" and tr.final_alt_m["a"] < cfg.crash_alt_m)


def test_wilson_interval():
    lo, hi = gate.wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=2e-3) and hi == pytest.approx(0.596, abs=2e-3)
    lo, hi = gate.wilson(100, 100)
    assert hi == pytest.approx(1.0) and 0.96 < lo < 0.97
    assert gate.wilson(0, 0) == (0.0, 1.0)


def _s(games=100, wins=100, losses=0, kills=0, killed=0, crashes=0, colls=0):
    return {"games": games, "wins": wins, "losses": losses, "draws": games - wins - losses, "kills": kills,
            "killed": killed, "learner_crashes": crashes, "collisions": colls}


def test_check_gate_thresholds():
    groups = {"a150": "basic", "deck_bait": "holdout", "korea_gylee46k_rg": "korea", "best": "ref"}
    ok = {"a150": _s(wins=95, losses=5), "deck_bait": _s(wins=80, losses=20),
          "korea_gylee46k_rg": _s(wins=60, losses=40, kills=7, killed=7),
          "best": _s(wins=40, losses=40, crashes=2, colls=8)}
    checks = gate.check_gate(ok, groups)
    assert len(checks) == 2 + 1 + 1 + 2 + 1 and all(c["pass"] for c in checks)

    def failed(**change):
        s = {k: dict(v) for k, v in ok.items()}
        for k, v in change.items():
            s[k].update(v)
        return [c["criterion"] for c in gate.check_gate(s, groups) if not c["pass"]]

    assert failed(best={"learner_crashes": 3}) == ["own crashes <= 0.5% of all games"]  # 3/400 > 0.5 %
    assert failed(best={"collisions": 9}) == ["collisions <= 2% of all games"]
    assert failed(a150={"wins": 94}) == ["basic: win rate vs a150 >= 95%"]
    assert failed(deck_bait={"wins": 79}) == ["holdout: win rate vs deck_bait >= 80%"]
    assert failed(korea_gylee46k_rg={"wins": 59}) == ["korea: win rate vs korea_gylee46k_rg >= 60%"]
    assert failed(korea_gylee46k_rg={"killed": 8}) == ["korea: kills >= killed vs korea_gylee46k_rg"]
    assert failed(best={"wins": 39}) == ["ref: wins >= losses vs best"]


def test_field_is_fixed_and_refs_are_appended(tmp_path):
    names = [o["name"] for o in gate.field([])]
    assert names == ["straight", "a150", "dive_low", "deck_bait", "boom_zoom", "evader", "turn_fighter",
                     "korea_gylee20k_rg", "korea_gylee46k_rg"]
    snap = tmp_path / "x.npz"
    snap.write_bytes(b"")
    ref = gate.parse_ref(f"best={snap}+guard")
    assert ref["guard"] and ref["group"] == "ref" and ref["name"] == "best" and ref["path"].endswith("x.npz")
    assert not gate.parse_ref(f"plain={snap}")["guard"]
    with pytest.raises(FileNotFoundError):
        gate.parse_ref("gone=nowhere.npz")


def _tiny_policy(path, seed):
    rng = np.random.default_rng(seed)
    NumpyPolicy([rng.normal(0, 0.3, (16, 44))], [np.zeros(16)], rng.normal(0, 0.3, (84, 16)), np.zeros(84),
                [21, 21, 21, 21]).save(path)
    return str(path)


def test_gate_end_to_end_on_a_short_round(tmp_path):
    pol, ref = _tiny_policy(tmp_path / "p.npz", 0), _tiny_policy(tmp_path / "r.npz", 1)
    gate.main(["--policy", pol, "--label", "t", "--guard", "--ref", f"other={ref}+guard", "--only",
               "straight,evader,korea_gylee46k_rg,other", "--games-per-seat", "1", "--round-seconds", "20",
               "--workers", "1", "--out-dir", str(tmp_path), "--trained-on", "straight"])
    d = json.loads((tmp_path / "gate_t.json").read_text(encoding="utf-8"))
    assert [g["opponent"] for g in d["games"]] == (["straight"] * 2 + ["evader"] * 2 + ["korea_gylee46k_rg"] * 2
                                                   + ["other"] * 2)
    assert {g["seat"] for g in d["games"]} == {"a", "b"} and d["meta"]["partial"]
    assert d["meta"]["guard"]["floor_m"] == 100.0 and d["meta"]["guard"]["look_ahead_s"] == 5.0
    assert all(g["min_alt_learner_m"] > 50.0 for g in d["games"])
    md = gate.collect(tmp_path)
    assert "t (partial field)" in md and "| 2-0-0* |" in md and (tmp_path / "SUMMARY.md").is_file()
