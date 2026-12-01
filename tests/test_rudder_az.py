"""Wiring tests for the 10-04 _hook_rudder extension (rudder_beta_kp /
rudder_az_kp; user-designed near-boresight lateral aim by rudder). They check
the port, the sign (rudder pushes the nose toward the target) and that
defaults reproduce the 9/25 hook, not whether the law is any good."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arena.agent_spec import build_light_agent
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Config, _BfmV1Core, _ned_to_body, compute_geometry
from arena.agents.directions import RUDDER_YAW_SIGN
from arena.config import ArenaConfig
from arena.match import run_round
from arena.sim import OBS_ICD_KEY_NAMES

ROOT = Path(__file__).resolve().parent.parent
REC_CSV = ROOT / "runs/mx-0929b-host_p2-s0-2026-10-04/candidate/host_p2_9000ft/round_9.csv"
INIT = InitInfo(25.0, 121.0, 15000.0, 0.0, 340.0, 60)


def _recorded_obs(n: int | None = None) -> np.ndarray:
    if not REC_CSV.exists():
        pytest.skip(f"recorded run not present: {REC_CSV}")
    cols = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
    return pd.read_csv(REC_CSV, usecols=cols, nrows=n)[cols].to_numpy(dtype=np.float64)


def _cfg_0929b(**over) -> BfmV1Config:
    return dataclasses.replace(build_light_agent("V1_BASE_0929b")._core.cfg, **over)


def _draft(obs, g, beta_kp, az_kp):
    """The user's draft body (with the interface mapping)."""
    rudder = float(obs[19]) * beta_kp * RUDDER_YAW_SIGN
    if az_kp != 0.0 and g.off_boresight_actual_deg < 1.5:
        x, y, _ = _ned_to_body(g.los_actual_ned, obs[5], obs[4], obs[3])
        rudder = math.degrees(math.atan2(y, x)) * az_kp * RUDDER_YAW_SIGN
    return max(min(rudder, 1.0), -1.0)


def test_default_matches_9_25_hook():
    cfg = BfmV1Config(use_rudder=True)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    for obs in _recorded_obs(2000):
        g = compute_geometry(obs, cfg)
        old = max(min(float(obs[19]) * 0.5 * RUDDER_YAW_SIGN, 1.0), -1.0)
        assert core._hook_rudder(g, obs) == old


def test_hook_matches_draft_and_az_branch_used():
    cfg = BfmV1Config(use_rudder=True, rudder_az_kp=1.7, rudder_beta_kp=0.3)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    near = far = 0
    for obs in _recorded_obs():
        g = compute_geometry(obs, cfg)
        assert core._hook_rudder(g, obs) == pytest.approx(_draft(obs, g, 0.3, 1.7), abs=1e-12)
        near += g.off_boresight_actual_deg < 1.5
        far += g.off_boresight_actual_deg >= 1.5
    assert near > 0 and far > 0


def test_sign_target_right_gives_negative_rudder():
    # +rudder yaws the nose LEFT (RUDDER_YAW_SIGN=-1), so a target to the
    # right (az > 0) must give a negative rudder.
    cfg = BfmV1Config(use_rudder=True, rudder_az_kp=1.0)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    seen = 0
    for obs in _recorded_obs():
        g = compute_geometry(obs, cfg)
        if g.off_boresight_actual_deg < 1.5:
            x, y, _ = _ned_to_body(g.los_actual_ned, obs[5], obs[4], obs[3])
            if abs(y) > 1e-3:
                seen += 1
                assert np.sign(core._hook_rudder(g, obs)) == -np.sign(y)
    assert seen > 0


def test_switch_off_is_bit_identical():
    obs_rows = _recorded_obs(3000)
    base = _cfg_0929b()
    other = dataclasses.replace(base, rudder_az_kp=9.0, rudder_beta_kp=9.0)
    a, b = _BfmV1Core(base), _BfmV1Core(other)
    a.reset(0, INIT)
    b.reset(0, INIT)
    for obs in obs_rows:
        assert np.array_equal(a.act(obs), b.act(obs))
        assert a.mode == b.mode


def test_act_outputs_rudder_when_enabled():
    cfg = _cfg_0929b(use_rudder=True, rudder_az_kp=2.0)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    nonzero = 0
    for obs in _recorded_obs():
        action = core.act(obs)
        assert "+rudder_v1" in core.mode
        g = compute_geometry(obs, cfg, core=core)
        assert action[2] == pytest.approx(_draft(obs, g, cfg.rudder_beta_kp, 2.0), abs=1e-12)
        nonzero += action[2] != 0.0
    assert nonzero > 0


def test_spec_string_round_runs():
    agent_a = build_light_agent("V1_BASE_0929b:use_rudder=True,rudder_az_kp=2.0")
    agent_b = build_light_agent("straight")
    cfg = dataclasses.replace(ArenaConfig(), round_seconds=20.0)
    assert run_round(cfg, agent_a, agent_b, seed=0) is not None
    assert agent_a._core.cfg.rudder_az_kp == 2.0
