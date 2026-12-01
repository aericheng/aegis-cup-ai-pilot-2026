"""Wiring tests for BfmV1Config.fine_pi_control (user-designed fine-tracking
PI law, ported 2026-10-04). They check the port and the user's wiring
decisions (before the altitude guards; damping +0.8q like g_loop_v3), not
whether the control law is any good."""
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


class _DraftPI:
    """The user's draft hook body, verbatim math except the damping sign
    (+0.8*q, user ruling 10-04)."""

    def __init__(self, ki, clip):
        self.ki, self.clip, self.i = ki, clip, 0.0

    def step(self, obs, ta, elevator):
        nz, q = obs[14], obs[10]
        if ta < 3.0:
            err = nz - (1.3 + (ta / 3.0) * 1.2)
            self.i = float(np.clip(self.i + err / 60.0, -self.clip, self.clip))
            return float(np.clip(0.3 * err + self.ki * self.i + 0.8 * q, -1.0, 1.0))
        self.i = 0.0
        return elevator


def test_hook_matches_draft_on_recorded_obs():
    cfg = BfmV1Config(fine_pi_control=True, fine_ki=0.7, fine_integral_clip=0.4)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    ref = _DraftPI(cfg.fine_ki, cfg.fine_integral_clip)
    seen_fine = seen_coarse = 0
    for obs in _recorded_obs():
        ta = compute_geometry(obs, cfg).off_boresight_actual_deg
        dummy = 0.123
        got = core._hook_fine_pi_tracking(obs, ta, dummy)
        want = ref.step(obs, ta, dummy)
        assert got == pytest.approx(want, abs=1e-12)
        assert core._state["g_error_int"] == pytest.approx(ref.i, abs=1e-12)
        if ta < 3.0:
            seen_fine += 1
        else:
            seen_coarse += 1
            assert got == dummy and core._state["g_error_int"] == 0.0
    assert seen_fine > 0 and seen_coarse > 0


def test_integral_clip_and_reset():
    cfg = BfmV1Config(fine_pi_control=True, fine_integral_clip=0.05)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    assert core._state["g_error_int"] == 0.0
    obs = _recorded_obs(1)[0].copy()
    obs[14] = 10.0  # huge positive G error, integral must saturate at +clip
    for _ in range(600):
        core._hook_fine_pi_tracking(obs, 0.5, 0.0)
    assert core._state["g_error_int"] == pytest.approx(0.05)
    core.reset(0, INIT)
    assert core._state["g_error_int"] == 0.0


def test_act_uses_pi_output_in_fine_and_label():
    obs_rows = _recorded_obs()
    cfg = _cfg_0929b(fine_pi_control=True, alt_no_dive_m=-1e9, alt_hard_climb_m=-1e9)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    n = 0
    for obs in obs_rows:
        before = core._state["g_error_int"]
        action = core.act(obs)
        if "+fine_pi" in core.mode:
            n += 1
            # replay the hook from the pre-tick integral and compare
            ta = compute_geometry(obs, cfg, core=None).off_boresight_actual_deg
            err = obs[14] - (1.3 + ta / 3.0 * 1.2)
            i = float(np.clip(before + err / 60.0, -cfg.fine_integral_clip, cfg.fine_integral_clip))
            want = float(np.clip(0.3 * err + cfg.fine_ki * i + 0.8 * obs[10], -1.0, 1.0))
            assert action[1] == pytest.approx(want, abs=1e-9)
    assert n > 0


def test_altitude_guard_still_overrides_pi():
    obs_rows = _recorded_obs()
    cfg = _cfg_0929b(fine_pi_control=True, alt_no_dive_m=1e6, alt_hard_climb_m=-1e9)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    n = 0
    for obs in obs_rows:
        action = core.act(obs)
        if "+fine_pi" in core.mode:
            n += 1
            assert "+alt_no_dive" in core.mode
            assert action[1] <= 0.0
    assert n > 0


def test_altitude_guard_clamps_a_pushing_pi_output():
    """Discriminates the wiring order: force nz far above target so the PI
    output is a push (+1 after clip); alt_no_dive must clamp it to <= 0.
    If the hook ran after the guards, the push would survive."""
    obs_rows = _recorded_obs()
    cfg = _cfg_0929b(fine_pi_control=True, alt_no_dive_m=1e6, alt_hard_climb_m=-1e9)
    core = _BfmV1Core(cfg)
    core.reset(0, INIT)
    n = 0
    for obs in obs_rows:
        o = obs.copy()
        o[14] = 9.0
        core._state["g_error_int"] = 0.0
        ta = compute_geometry(o, cfg).off_boresight_actual_deg
        action = core.act(o)
        if ta < 3.0 and "+fine_pi" in core.mode:
            n += 1
            assert core._hook_fine_pi_tracking(o, ta, 0.0) > 0.0  # PI alone would push
            assert action[1] <= 0.0
    assert n > 0


def test_switch_off_is_bit_identical():
    obs_rows = _recorded_obs(3000)
    base = _cfg_0929b()
    other = dataclasses.replace(base, fine_ki=9.0, fine_integral_clip=9.0)
    a, b = _BfmV1Core(base), _BfmV1Core(other)
    a.reset(0, INIT)
    b.reset(0, INIT)
    for obs in obs_rows:
        assert np.array_equal(a.act(obs), b.act(obs))
        assert a.mode == b.mode
    assert "g_error_int" not in a._state


def test_spec_string_round_runs():
    agent_a = build_light_agent("V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True,fine_pi_control=True")
    agent_b = build_light_agent("straight")
    cfg = dataclasses.replace(ArenaConfig(), round_seconds=20.0)
    assert run_round(cfg, agent_a, agent_b, seed=0) is not None
    assert agent_a._core.cfg.fine_pi_control is True
