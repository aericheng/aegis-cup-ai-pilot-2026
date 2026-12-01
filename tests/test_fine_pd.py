"""Wiring tests for BfmV1Config.fine_pd_control (user-designed fine-tracking
PD law, ported 2026-10-04). They check the port and the wiring decisions
(same place as fine_pi_control: before the altitude guards; damping +kd*q;
mutually exclusive with fine_pi_control), not whether the law is any good."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arena.agent_spec import build_light_agent
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Config, _BfmV1Core, compute_geometry
from arena.config import ArenaConfig
from arena.match import run_round
from arena.sim import OBS_ICD_KEY_NAMES

ROOT = Path(__file__).resolve().parent.parent
# host_p2 9000 ft round 9: long tail chase with TA < 3 deg (many fine ticks)
REC_CSV = ROOT / "runs/mx-0929b-host_p2-s0-2026-10-04/candidate/host_p2_9000ft/round_9.csv"
INIT = InitInfo(25.0, 121.0, 15000.0, 0.0, 340.0, 60)


def _recorded_obs(n: int | None = None) -> np.ndarray:
    if not REC_CSV.exists():
        pytest.skip(f"recorded run not present: {REC_CSV}")
    cols = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
    return pd.read_csv(REC_CSV, usecols=cols, nrows=n)[cols].to_numpy(dtype=np.float64)


def _cfg_0929b(**over) -> BfmV1Config:
    return dataclasses.replace(build_light_agent("V1_BASE_0929b")._core.cfg, **over)


def _draft(obs, ta, elevator, kp, kd):
    """The user's draft hook body, verbatim math."""
    if ta < 3.0:
        err = obs[14] - (1.3 + (ta / 3.0) * 1.2)
        return float(np.clip(kp * err + kd * obs[10], -1.0, 1.0))
    return elevator


def test_hook_matches_draft_on_recorded_obs():
    cfg = BfmV1Config(fine_pd_control=True, fine_kp=1.7, fine_kd=2.3)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    fine = coarse = 0
    for obs in _recorded_obs():
        ta = compute_geometry(obs, cfg).off_boresight_actual_deg
        got = core._hook_fine_pd_tracking(obs, ta, 0.123)
        assert got == pytest.approx(_draft(obs, ta, 0.123, cfg.fine_kp, cfg.fine_kd), abs=1e-12)
        fine += ta < 3.0
        coarse += ta >= 3.0
    assert fine > 0 and coarse > 0


def test_damping_sign_pushes_when_nose_rising():
    cfg = BfmV1Config(fine_pd_control=True, fine_kp=0.0, fine_kd=1.0)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    obs = _recorded_obs(1)[0].copy()
    obs[10] = 0.2  # nose rising
    assert core._hook_fine_pd_tracking(obs, 0.5, 0.0) == pytest.approx(0.2)  # positive = push


def test_act_uses_pd_output_in_fine_and_label():
    cfg = _cfg_0929b(fine_pd_control=True, fine_kd=0.8, alt_no_dive_m=-1e9, alt_hard_climb_m=-1e9)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    n = 0
    for obs in _recorded_obs():
        action = core.act(obs)
        if "+fine_pd" in core.mode:
            n += 1
            ta = compute_geometry(obs, cfg).off_boresight_actual_deg
            assert action[1] == pytest.approx(_draft(obs, ta, None, cfg.fine_kp, cfg.fine_kd), abs=1e-9)
    assert n > 0


def test_altitude_guard_clamps_a_pushing_pd_output():
    """Discriminates the wiring order: nz far above target makes PD push;
    alt_no_dive must clamp it to <= 0 (it would survive if PD ran after)."""
    cfg = _cfg_0929b(fine_pd_control=True, alt_no_dive_m=1e6, alt_hard_climb_m=-1e9)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    n = 0
    for obs in _recorded_obs():
        o = obs.copy()
        o[14] = 9.0
        ta = compute_geometry(o, cfg).off_boresight_actual_deg
        action = core.act(o)
        if ta < 3.0 and "+fine_pd" in core.mode:
            n += 1
            assert core._hook_fine_pd_tracking(o, ta, 0.0) > 0.0
            assert action[1] <= 0.0
    assert n > 0


def test_mutually_exclusive_with_pi():
    core = _BfmV1Core(BfmV1Config(fine_pd_control=True, fine_pi_control=True))
    core.reset(0, INIT)
    with pytest.raises(RuntimeError):
        for obs in _recorded_obs(200):
            core.act(obs)


def test_switch_off_is_bit_identical():
    obs_rows = _recorded_obs(3000)
    base = _cfg_0929b()
    other = dataclasses.replace(base, fine_kp=9.0, fine_kd=9.0)
    a, b = _BfmV1Core(base), _BfmV1Core(other)
    a.reset(0, INIT)
    b.reset(0, INIT)
    for obs in obs_rows:
        assert np.array_equal(a.act(obs), b.act(obs))
        assert a.mode == b.mode


def test_spec_string_round_runs():
    agent_a = build_light_agent("V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True,fine_pd_control=True,fine_kd=0.8")
    agent_b = build_light_agent("straight")
    cfg = dataclasses.replace(ArenaConfig(), round_seconds=20.0)
    assert run_round(cfg, agent_a, agent_b, seed=0) is not None
    assert agent_a._core.cfg.fine_pd_control is True and agent_a._core.cfg.fine_kd == 0.8
