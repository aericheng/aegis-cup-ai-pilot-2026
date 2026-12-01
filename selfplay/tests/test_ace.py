"""The ``ace`` scripted opponent (selfplay/ace.py): determinism, RNG isolation, strength draws,
seat symmetry, command ranges, clean-room imports."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arena.agents.base import InitInfo
from selfplay.ace import STRENGTH_KEYS, AceAgent, AceConfig, build_ace, build_ace_strongest, build_ace_weakest

REPO = Path(__file__).resolve().parents[2]
INIT = InitInfo(lat_deg=24.0, lon_deg=121.0, alt_ft=15000.0, psi_deg=30.0, speed_kts=340.0, sim_hz=60)


def _obs_stream(n: int, seed: int = 7) -> list:
    """Plausible 26-value ICD observations (own aircraft + enemy 0.3-3 km away), from a LOCAL generator."""
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        o = np.zeros(26)
        o[0], o[1] = 24.0 + g.uniform(-0.01, 0.01), 121.0 + g.uniform(-0.01, 0.01)
        o[2] = g.uniform(500.0, 30000.0)  # ft
        o[3], o[4], o[5] = g.uniform(-180, 180), g.uniform(-80, 80), g.uniform(-180, 180)
        o[6:9] = g.uniform(-900, 900, 3)
        o[9:12] = g.uniform(-2, 2, 3)
        o[12] = o[13] = g.uniform(250, 1200)
        o[14] = g.uniform(-2, 9.5)
        o[15:18] = g.uniform(-900, 900, 3)
        o[18], o[19] = g.uniform(-5, 25), g.uniform(-5, 5)
        o[20], o[21] = o[0] + g.uniform(-0.03, 0.03), o[1] + g.uniform(-0.03, 0.03)
        o[22] = g.uniform(500.0, 30000.0)
        o[23:26] = g.uniform(-900, 900, 3)
        out.append(o)
    return out


def _run(agent, stream):
    agent.reset(0, INIT)
    return np.array([agent.act(o) for o in stream])


def test_same_seed_is_bit_identical():
    stream = _obs_stream(400)
    a = _run(build_ace(123), stream)
    b = _run(build_ace(123), stream)
    assert a.tobytes() == b.tobytes()
    # also across several rounds of the same agent (each reset draws new strength from the same stream)
    x, y = build_ace(5), build_ace(5)
    for _ in range(3):
        assert _run(x, stream[:50]).tobytes() == _run(y, stream[:50]).tobytes()
        assert x.params == y.params


def test_different_seeds_draw_different_strength_within_ranges():
    c = AceConfig()
    seen = []
    for s in range(20):
        ag = build_ace(s)
        ag.reset(0, INIT)
        p = ag.params
        for k in STRENGTH_KEYS:
            lo, hi = getattr(c, k)
            assert lo <= p[k] <= hi, (k, p[k])
        seen.append(tuple(p[k] for k in STRENGTH_KEYS))
    assert len(set(seen)) == len(seen)


def test_weakest_and_strongest_pin_the_range_ends():
    c = AceConfig()
    w, s = build_ace_weakest(1), build_ace_strongest(1)
    w.reset(0, INIT)
    s.reset(0, INIT)
    assert w.params == {"react_s": c.react_s[1], "max_g": c.max_g[0], "aim_noise_deg": c.aim_noise_deg[1]}
    assert s.params == {"react_s": c.react_s[0], "max_g": c.max_g[1], "aim_noise_deg": c.aim_noise_deg[0]}
    with pytest.raises(ValueError):
        AceAgent(strength={"not_a_key": 1.0})


def test_global_numpy_random_state_untouched():
    np.random.seed(2024)
    before = np.random.get_state()
    ag = build_ace(9)
    _run(ag, _obs_stream(300))
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    np.random.seed(2024)
    ref = np.random.random(5)
    np.random.seed(2024)
    build_ace(9).act(_obs_stream(1)[0])  # act() before reset() is allowed and must not touch the global RNG either
    assert np.array_equal(np.random.random(5), ref)


def test_commands_in_range_and_finite():
    for seed in range(4):
        ag = build_ace(seed)
        cmds = _run(ag, _obs_stream(500, seed=seed))
        assert cmds.shape == (500, 4) and np.isfinite(cmds).all()
        assert (np.abs(cmds[:, :3]) <= 1.0).all()
        assert ((cmds[:, 3] >= 0.0) & (cmds[:, 3] <= 1.0)).all()
    # degenerate geometry: enemy exactly on top of us, zero velocities
    o = np.zeros(26)
    o[0], o[1], o[2], o[20], o[21], o[22] = 24.0, 121.0, 10000.0, 24.0, 121.0, 10000.0
    ag = build_ace(0)
    ag.reset(1, INIT)
    c = ag.act(o)
    assert np.isfinite(c).all() and (np.abs(c[:3]) <= 1.0).all() and 0.0 <= c[3] <= 1.0


def _q_stream(n: int, alt_ft: float, tas_fps: float, seed: int = 11) -> list:
    """Observations at one altitude / true airspeed, zero measured roll rate (so the bank command is kp * error)."""
    out = []
    for o in _obs_stream(n, seed=seed):
        o = o.copy()
        o[2], o[12], o[13], o[9] = alt_ft, tas_fps, tas_fps, 0.0
        out.append(o)
    return out


def test_bank_gain_is_scheduled_on_dynamic_pressure():
    """roll_sched (ace v2): at high dynamic pressure the bank gain is the fixed roll_kp (commands identical to the
    unscheduled law); at low q only the aileron changes, with the same sign and no larger magnitude."""
    import dataclasses

    off = dataclasses.replace(AceConfig(), roll_sched=False)
    hi = _q_stream(300, alt_ft=4000.0, tas_fps=1150.0)  # ~1.2 km, 350 m/s: q ~ 67 kPa > roll_q_ref
    a = _run(AceAgent(seed=3), hi)
    b = _run(AceAgent(cfg=off, seed=3), hi)
    assert a.tobytes() == b.tobytes()
    lo = _q_stream(300, alt_ft=30000.0, tas_fps=400.0)  # ~9.1 km, 122 m/s: q ~ 3.4 kPa
    a = _run(AceAgent(seed=3), lo)
    b = _run(AceAgent(cfg=off, seed=3), lo)
    assert np.array_equal(a[:, 1:], b[:, 1:])
    assert (np.abs(a[:, 0]) <= np.abs(b[:, 0]) + 1e-12).all()
    assert (np.sign(a[:, 0]) * np.sign(b[:, 0]) >= 0).all()
    assert np.abs(a[:, 0] - b[:, 0]).max() > 0.05


def test_act_is_fast():
    ag = build_ace(1)
    stream = _obs_stream(2000, seed=5)
    ag.reset(0, INIT)
    import time
    t0 = time.perf_counter()
    for o in stream:
        ag.act(o)
    per = (time.perf_counter() - t0) / len(stream)
    assert per < 300e-6, per  # loose bound for CI noise; the measured mean is reported separately


def test_both_seats_fly_the_mirror_opening_alike():
    """host_1008 is symmetric under a 180 deg rotation about the midpoint, so two aces with the same seed (same
    strength) in seats a and b must give the same commands at the start (small numeric differences allowed:
    the two seats' lat/lon are not exactly mirror images on the ellipsoid)."""
    from arena.config import ArenaConfig
    from arena.sim import DualSim
    from selfplay.env import make_init_infos

    cfg = ArenaConfig(opening_preset="host_1008")
    sim = DualSim(cfg)
    plan_a, plan_b = sim.reset(seed=int(np.random.SeedSequence(0).spawn(1000)[999].generate_state(1)[0]))
    ia, ib = make_init_infos(sim, cfg, plan_a, plan_b)
    A, B = build_ace(77), build_ace(77)
    A.reset(0, ia)
    B.reset(1, ib)
    assert A.params == B.params
    diffs = []
    for _ in range(4 * 60):
        ca, cb = A.act(sim.icd_obs("a")), B.act(sim.icd_obs("b"))
        diffs.append(np.abs(np.asarray(ca) - np.asarray(cb)))
        sim.step(np.asarray(ca, float), np.asarray(cb, float))
    diffs = np.array(diffs)
    assert diffs[:, :2].mean() < 0.02, diffs.mean(0)
    assert diffs[:, 3].max() < 1e-9
    sa, sb = sim.aircraft_state("a"), sim.aircraft_state("b")
    assert abs(sa.alt_m - sb.alt_m) < 5.0
    assert abs(float(sim.icd_obs("a")[3]) - float(sim.icd_obs("b")[3])) < 3.0  # bank angle


def test_ace_import_is_clean_room():
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import numpy as np\n"
        "import selfplay.ace as m\n"
        "a = m.build_ace(1); a.act(np.zeros(26))\n"
        "bad = sorted(x for x in sys.modules if 'korea' in x or 'third_party' in x or x in "
        "('arena.agent_spec', 'player.player_bfm', 'selfplay.holdout', 'selfplay.sparring'))\n"
        "print('BAD', bad)\n"
    ) % str(REPO)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO), timeout=300)
    assert out.returncode == 0, out.stderr
    assert "BAD []" in out.stdout, out.stdout
