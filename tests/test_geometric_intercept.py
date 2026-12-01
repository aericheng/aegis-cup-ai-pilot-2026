"""Wiring tests for BfmV1Config.geometric_intercept (user-designed control
law, ported 2026-10-04). These check the port and the two user-chosen
wiring decisions, not whether the control law is any good."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arena.agent_spec import build_light_agent
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Config, _BfmV1Core, _ned_to_body
from arena.config import ArenaConfig
from arena.match import run_round
from arena.sim import OBS_ICD_KEY_NAMES
from tools.predictors.kinematic_predictor import Predictor

ROOT = Path(__file__).resolve().parent.parent
REC_CSV = ROOT / "runs/mx-0929b-turn_r6g-s0-2026-10-04/candidate/turn_r6g_6000ft/round_0.csv"
INIT = InitInfo(25.0, 121.0, 15000.0, 0.0, 340.0, 60)


def _recorded_obs(n: int) -> np.ndarray:
    if not REC_CSV.exists():
        pytest.skip(f"recorded run not present: {REC_CSV}")
    cols = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
    return pd.read_csv(REC_CSV, usecols=cols, nrows=n)[cols].to_numpy(dtype=np.float64)


def _draft_hook(obs: np.ndarray, predictor: Predictor, cfg: BfmV1Config):
    """The user's draft body, verbatim math (inline DCM)."""
    target_ned = predictor.predict(cfg.pred_horizon_s)["enemy_pos_ned_m"]
    own_pos_ned = np.array([0.0, 0.0, -obs[2] * 0.3048])
    rel = target_ned - own_pos_ned
    psi, theta, phi = np.radians(obs[5]), np.radians(obs[4]), np.radians(obs[3])
    cps, sps = np.cos(psi), np.sin(psi)
    ct, st = np.cos(theta), np.sin(theta)
    cph, sph = np.cos(phi), np.sin(phi)
    r_z = np.array([[cps, sps, 0], [-sps, cps, 0], [0, 0, 1]])
    r_y = np.array([[ct, 0, -st], [0, 1, 0], [st, 0, ct]])
    r_x = np.array([[1, 0, 0], [0, cph, sph], [0, -sph, cph]])
    x_b, y_b, z_b = (r_x @ r_y @ r_z) @ rel
    ail = np.clip(np.arctan2(y_b, -z_b) * cfg.k_roll, -1.0, 1.0)
    ele = np.clip(-np.arctan2(-z_b, x_b) * cfg.k_pitch, -1.0, 1.0)
    return float(ail), float(ele)


def test_dcm_matches_draft():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(size=3) * 1000
        psi, theta, phi = rng.uniform(-180, 180), rng.uniform(-89, 89), rng.uniform(-180, 180)
        p, t, f = map(math.radians, (psi, theta, phi))
        r_z = np.array([[math.cos(p), math.sin(p), 0], [-math.sin(p), math.cos(p), 0], [0, 0, 1]])
        r_y = np.array([[math.cos(t), 0, -math.sin(t)], [0, 1, 0], [math.sin(t), 0, math.cos(t)]])
        r_x = np.array([[1, 0, 0], [0, math.cos(f), math.sin(f)], [0, -math.sin(f), math.cos(f)]])
        np.testing.assert_allclose(_ned_to_body(v, psi, theta, phi), r_x @ r_y @ r_z @ v, atol=1e-9)


def test_hook_matches_draft_on_recorded_obs():
    cfg = BfmV1Config(geometric_intercept=True)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    ref = Predictor()
    ref.reset()
    for i, obs in enumerate(_recorded_obs(600), start=1):
        core.act(obs)
        ref.update(obs, i / 60.0)
        assert core._hook_geometric_intercept(obs) == pytest.approx(_draft_hook(obs, ref, cfg), abs=1e-12)


def test_predictor_updated_every_tick_and_reset_clears():
    cfg = BfmV1Config(geometric_intercept=True)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    obs_rows = _recorded_obs(120)
    for obs in obs_rows:
        core.act(obs)
    assert core._state["gi_tick_count"] == len(obs_rows)
    assert core._state["gi_predictor"].last_t == pytest.approx(len(obs_rows) / 60.0)
    core.reset(0, INIT)
    assert core._state["gi_tick_count"] == 0
    assert core._state["gi_predictor"].last_t is None


def test_override_applies_after_altitude_guards_beyond_min_dist():
    obs_rows = _recorded_obs(300)
    # Altitude guards set far above the recorded altitude so they fire every tick.
    cfg = BfmV1Config(geometric_intercept=True, alt_no_dive_m=1e6, alt_hard_climb_m=1e6)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    seen = 0
    for obs in obs_rows:
        action = core.act(obs)
        if "+geometric_intercept" in core.mode:
            seen += 1
            assert "+alt_hard_climb" in core.mode
            assert tuple(action[:2]) == pytest.approx(core._hook_geometric_intercept(obs), abs=1e-12)
    assert seen > 0


def test_min_dist_gate_disables_override():
    cfg = BfmV1Config(geometric_intercept=True, intercept_min_dist_m=1e9)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    for obs in _recorded_obs(120):
        core.act(obs)
        assert "geometric_intercept" not in core.mode


def test_switch_off_is_bit_identical():
    obs_rows = _recorded_obs(600)
    base = BfmV1Config()
    with_params = dataclasses.replace(base, pred_horizon_s=2.5, intercept_min_dist_m=5.0, k_roll=9.0, k_pitch=9.0)
    a, b = _BfmV1Core(base), _BfmV1Core(with_params)
    a.reset(0, INIT)
    b.reset(0, INIT)
    for obs in obs_rows:
        assert np.array_equal(a.act(obs), b.act(obs))
        assert a.mode == b.mode
    assert "gi_predictor" not in a._state


def test_dynamic_horizon_uses_clipped_range(monkeypatch):
    cfg = BfmV1Config(geometric_intercept=True, dynamic_horizon=True)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    obs = _recorded_obs(60)
    for row in obs:
        core.act(row)
    seen = []
    pred = core._state["gi_predictor"]
    orig = pred.predict
    monkeypatch.setattr(pred, "predict", lambda h: (seen.append(h), orig(h))[1])
    for rng_m, want in [(200.0, 0.3), (1000.0, 0.5), (2000.0, 1.0), (2500.0, 1.25), (3000.0, 1.5), (9000.0, 1.5)]:
        core._hook_geometric_intercept(obs[-1], rng_m)
        assert seen[-1] == pytest.approx(want, abs=1e-12)


def test_dynamic_horizon_matches_fixed_horizon_at_same_value():
    """V2 at range r equals V1 with pred_horizon_s = clip(r/2000, 0.3, 1.5)."""
    obs_rows = _recorded_obs(300)
    v2 = _BfmV1Core(BfmV1Config(geometric_intercept=True, dynamic_horizon=True))
    v2.reset(0, INIT)
    for obs in obs_rows:
        v2.act(obs)
    for rng_m in (1200.0, 2000.0, 4000.0):
        v1 = _BfmV1Core(BfmV1Config(geometric_intercept=True, pred_horizon_s=float(np.clip(rng_m / 2000.0, 0.3, 1.5))))
        v1.reset(0, INIT)
        for obs in obs_rows:
            v1.act(obs)
        assert v2._hook_geometric_intercept(obs_rows[-1], rng_m) == pytest.approx(
            v1._hook_geometric_intercept(obs_rows[-1]), abs=1e-12)


def test_dynamic_horizon_off_is_bit_identical_with_gi_on():
    obs_rows = _recorded_obs(600)
    a = _BfmV1Core(BfmV1Config(geometric_intercept=True))
    b = _BfmV1Core(BfmV1Config(geometric_intercept=True, dynamic_horizon=False))
    a.reset(0, INIT)
    b.reset(0, INIT)
    for obs in obs_rows:
        assert np.array_equal(a.act(obs), b.act(obs))
        assert a.mode == b.mode


def test_dynamic_horizon_without_gi_is_bit_identical():
    obs_rows = _recorded_obs(600)
    a, b = _BfmV1Core(BfmV1Config()), _BfmV1Core(BfmV1Config(dynamic_horizon=True))
    a.reset(0, INIT)
    b.reset(0, INIT)
    for obs in obs_rows:
        assert np.array_equal(a.act(obs), b.act(obs))
        assert a.mode == b.mode


def test_spec_string_round_runs():
    agent_a = build_light_agent("V1_BASE_0929b:geometric_intercept=True")
    agent_b = build_light_agent("straight")
    cfg = dataclasses.replace(ArenaConfig(), round_seconds=20.0)
    result = run_round(cfg, agent_a, agent_b, seed=0)
    assert result is not None
    assert agent_a._core.cfg.geometric_intercept is True
