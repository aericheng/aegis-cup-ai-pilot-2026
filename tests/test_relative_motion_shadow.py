"""Wiring tests for the shadow-only relative-motion diagnostics inside
bfm_v1's act() (BfmV1Config.relative_motion_shadow, arena/agents/
relative_motion.py, 2026-10-05).

The shadow block sits inside the live controller, so the invariants here are
about what it must NOT do: change an action, the mode string, the observation
or the state layout of a flag-off run, or raise. Requirements covered (the
project owner's numbering):
  Req 1   feature disabled: no rms_ keys, parameters inert, field layout
  Req 2   feature enabled: live output identical to flag off, one record per tick
  Req 15  reset(): a reused object behaves like a fresh one
  Req 16  merge_break early-return path still gets its record
  Req 17  a shadow failure is contained and never reaches the live action

The formulas themselves are tested elsewhere; nothing here recomputes them.
Observations are synthetic (no recorded CSVs); closed-loop rounds are short.
"""
from __future__ import annotations

import dataclasses
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from arena import geometry as geo
from arena.agent_spec import NAMED_SPECS, build_light_agent
from arena.agents import relative_motion as rm
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Agent, BfmV1Config, _BfmV1Core
from arena.agents.safety import SafetyConfig
from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.match import _tick_event, run_round

DT = 1.0 / 60.0
FT2M = geo.FT2M
_OWN_LAT, _OWN_LON = 23.0, 121.0
INIT = InitInfo(_OWN_LAT, _OWN_LON, 10000.0, 0.0, 340.0, 60)

NEW_FIELDS = (
    "relative_motion_shadow",
    "rms_accel_ema_alpha",
    "rms_pred_horizon_s",
    "rms_blend_near_m",
    "rms_blend_far_m",
)
RMS_KEYS = (
    "rms_tick_count",
    "rms_prev_target_vel_ned",
    "rms_accel_filt_ned",
    "rms_buffer",
    "rms_ok",
    "rms_error",
)
BASE_KEYS = {"merge_active", "merge_side", "extend_ticks"}


# --- synthetic observation sequences ---------------------------------------


def _build_obs(
    own_alt_m, att_deg, own_vel_mps, tgt_rel_m, tgt_vel_mps, p_radps=0.0, q_radps=0.0, nz=1.0, beta_deg=0.0
) -> np.ndarray:
    """One 26-float observation. ``tgt_rel_m`` is the target's NED offset from
    the own aircraft (north, east, down), converted to lat/lon/alt with the
    same flat-earth helpers compute_geometry inverts."""
    n, e, d = (float(x) for x in tgt_rel_m)
    horiz = math.hypot(n, e)
    bearing = math.degrees(math.atan2(e, n)) % 360.0
    lat, lon = geo.offset_latlon_deg(_OWN_LAT, _OWN_LON, bearing, horiz)
    ov = np.asarray(own_vel_mps, dtype=np.float64) / FT2M
    tv = np.asarray(tgt_vel_mps, dtype=np.float64) / FT2M
    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1], obs[2] = _OWN_LAT, _OWN_LON, own_alt_m / FT2M
    obs[3], obs[4], obs[5] = att_deg
    obs[6:9] = ov
    obs[9], obs[10] = p_radps, q_radps
    obs[12] = float(np.linalg.norm(ov))
    obs[14] = nz
    obs[19] = beta_deg
    obs[20], obs[21], obs[22] = lat, lon, (own_alt_m - d) / FT2M
    obs[23:26] = tv
    return obs


def _sequence(
    n,
    rel0,
    tgt_vel0,
    tgt_acc=(0.0, 0.0, 0.0),
    own_vel=(175.0, 0.0, 0.0),
    own_alt_m=5000.0,
    att0=(0.0, 0.0, 0.0),
    att_rate=(0.0, 0.0, 0.0),
    p_radps=0.0,
    q_radps=0.0,
    nz=1.0,
    nz_amp=0.0,
):
    """n consecutive observations, 1/60 s apart. The target velocity changes
    by ``tgt_acc`` per second and the relative position integrates the
    relative velocity, so the sequence is kinematically self-consistent."""
    rel = np.array(rel0, dtype=np.float64)
    tv = np.array(tgt_vel0, dtype=np.float64)
    ov = np.array(own_vel, dtype=np.float64)
    out = []
    for k in range(n):
        att = np.array(att0, dtype=np.float64) + k * DT * np.array(att_rate, dtype=np.float64)
        out.append(
            _build_obs(
                own_alt_m, att, ov, rel, tv,
                p_radps=p_radps, q_radps=q_radps, nz=nz + nz_amp * math.sin(0.1 * k),
            )
        )
        tv = tv + np.array(tgt_acc, dtype=np.float64) * DT
        rel = rel + (tv - ov) * DT
    return out


def _scenarios(n: int = 120) -> dict:
    """Sequences that between them reach coarse and fine tracking, lag_range,
    both altitude guards and non-trivial attitudes, with a moving and
    accelerating target in every one of them."""
    return {
        "coarse_accel": _sequence(
            n, (1400.0, 500.0, -100.0), (175.0, 0.0, 0.0), tgt_acc=(3.0, 4.0, -1.5)
        ),
        "fine_track": _sequence(
            n, (2000.0, 40.0, -10.0), (175.0, 5.0, 0.0), tgt_acc=(0.0, 2.0, 0.5), nz_amp=0.3
        ),
        "lag_range": _sequence(
            n, (110.0, 30.0, -5.0), (175.0, 0.0, 0.0), tgt_acc=(0.0, 1.0, 0.0)
        ),
        "alt_800": _sequence(
            n, (1000.0, 300.0, -50.0), (170.0, 10.0, -2.0), tgt_acc=(1.0, 2.0, 1.0),
            own_alt_m=800.0, att0=(0.0, -10.0, 10.0),
        ),
        "alt_1400": _sequence(
            n, (1000.0, -300.0, -50.0), (170.0, 10.0, -2.0), tgt_acc=(1.0, -2.0, 1.0), own_alt_m=1400.0,
        ),
        "alt_1700": _sequence(
            n, (1000.0, 300.0, 50.0), (170.0, 10.0, -2.0), tgt_acc=(1.0, 2.0, 1.0), own_alt_m=1700.0,
        ),
        "attitude": _sequence(
            n, (800.0, -900.0, -300.0), (-100.0, 150.0, 10.0), tgt_acc=(-5.0, 2.0, 3.0),
            own_vel=(150.0, 100.0, -5.0), att0=(35.0, 8.0, 70.0), att_rate=(-10.0, 0.5, 3.0),
            p_radps=0.1, q_radps=-0.05, nz=2.0, nz_amp=0.5,
        ),
        "far": _sequence(
            n, (7000.0, -2000.0, 400.0), (200.0, -20.0, 0.0), tgt_acc=(2.0, 0.0, -1.0),
            att0=(0.0, 0.0, 350.0),
        ),
        "behind": _sequence(
            n, (-600.0, 200.0, 0.0), (170.0, 0.0, 0.0), tgt_acc=(0.0, 3.0, 0.0),
        ),
    }


def _head_on_sequence(n: int = 480, rel0=(2400.0, 20.0, -5.0)):
    """Near head-on pass at ~350 m/s closure, lateral offset 20 m: the
    merge-break rule (0 < time_to_cpa < warning and miss < radius) turns on
    part-way through and turns off again after the crossing."""
    return _sequence(
        n, rel0, (-175.0, 0.0, 0.0), tgt_acc=(0.0, 0.2, 0.0), own_vel=(175.0, 0.0, 0.0)
    )


# --- configs and lock-step helpers -------------------------------------------


def _cfg_0929b(**over) -> BfmV1Config:
    return dataclasses.replace(build_light_agent("V1_BASE_0929b")._core.cfg, **over)


def _core(cfg: BfmV1Config) -> _BfmV1Core:
    core = _BfmV1Core(cfg)
    core.reset(0, None)
    return core


def _expected_base_keys(cfg: BfmV1Config) -> set:
    keys = set(BASE_KEYS)
    if cfg.geometric_intercept:
        keys |= {"gi_predictor", "gi_tick_count"}
    if cfg.fine_pi_control:
        keys.add("g_error_int")
    return keys


CORE_CONFIGS = {
    "default": {},
    "geometric_intercept": dict(geometric_intercept=True),
    "fine_pi_control": dict(fine_pi_control=True),
    "hooks_mix": dict(use_rudder=True, coarse_lead_v1=True, far_throttle_v1=True, g_loop_v2=True),
}


def _lockstep(cfg_off: BfmV1Config, cfg_on: BfmV1Config, seq, read_only_on: bool = True):
    """Run a flag-off and a flag-on core over the same observations; on every
    tick require identical action and mode and untouched observation arrays.
    Returns (core_off, core_on, modes)."""
    off, on = _core(cfg_off), _core(cfg_on)
    modes = []
    for i, obs in enumerate(seq):
        o_off, o_on = obs.copy(), obs.copy()
        if read_only_on:
            o_on.flags.writeable = False  # a shadow that wrote to obs would be caught
        a_off, a_on = off.act(o_off), on.act(o_on)
        assert np.array_equal(a_on, a_off), f"tick {i}: action {a_on} != flag-off {a_off}"
        assert on.mode == off.mode, f"tick {i}: mode {on.mode!r} != {off.mode!r}"
        assert np.array_equal(o_on, obs), f"tick {i}: obs mutated (flag on)"
        assert np.array_equal(o_off, obs), f"tick {i}: obs mutated (flag off)"
        modes.append(on.mode)
    return off, on, modes


def _assert_buffer_complete(core: _BfmV1Core, n_acts: int) -> None:
    st = core._state
    assert n_acts > 0, "vacuous: nothing was fed to the core"
    assert len(st["rms_buffer"]) == n_acts
    assert st["rms_tick_count"] == n_acts
    assert st["rms_ok"] is True
    assert st["rms_error"] is None
    assert [r["tick"] for r in st["rms_buffer"]] == list(range(1, n_acts + 1))
    assert all(r["shadow_ok"] is True and r["shadow_error"] is None for r in st["rms_buffer"])


def _assert_rms_state_equal(a: dict, b: dict) -> None:
    assert a["rms_tick_count"] == b["rms_tick_count"]
    pa, pb = a["rms_prev_target_vel_ned"], b["rms_prev_target_vel_ned"]
    assert (pa is None) == (pb is None)
    if pa is not None:
        assert np.array_equal(pa, pb)
    assert np.array_equal(a["rms_accel_filt_ned"], b["rms_accel_filt_ned"])
    assert a["rms_ok"] == b["rms_ok"]
    assert a["rms_error"] == b["rms_error"]
    assert len(a["rms_buffer"]) == len(b["rms_buffer"])
    assert len(a["rms_buffer"]) > 0, "vacuous comparison: both buffers are empty"
    for i, (ra, rb) in enumerate(zip(a["rms_buffer"], b["rms_buffer"])):
        assert ra == rb, f"record {i} differs"


def _assert_initial_rms_state(state: dict) -> None:
    assert state["rms_tick_count"] == 0 and type(state["rms_tick_count"]) is int
    assert state["rms_prev_target_vel_ned"] is None
    assert isinstance(state["rms_accel_filt_ned"], np.ndarray)
    assert state["rms_accel_filt_ned"].shape == (3,)
    assert state["rms_accel_filt_ned"].dtype == np.float64
    assert np.array_equal(state["rms_accel_filt_ned"], np.zeros(3))
    assert state["rms_buffer"] == [] and isinstance(state["rms_buffer"], list)
    assert state["rms_ok"] is True
    assert state["rms_error"] is None


def _arm_inner_failure(monkeypatch, name: str, message: str = "forced boom", exc_type=RuntimeError):
    """Replace rm.<name> with a wrapper that raises ``exc_type(message)`` (a
    RuntimeError unless told otherwise) while ``armed['on']`` is True and
    otherwise delegates to the original."""
    armed = {"on": False}
    original = getattr(rm, name)

    def wrapper(*args, **kwargs):
        if armed["on"]:
            raise exc_type(message)
        return original(*args, **kwargs)

    monkeypatch.setattr(rm, name, wrapper)
    return armed


def _assert_failure_record(rec: dict, tick: int, message: str | None = None) -> None:
    """Gap H4: a failure record carries its own tick and t_s = tick/60, shadow_ok
    False, the message, and None in every other field."""
    assert rec["tick"] == tick
    assert rec["t_s"] == pytest.approx(tick / 60.0, rel=1e-12, abs=0.0)
    assert rec["shadow_ok"] is False
    assert rec["shadow_error"]
    if message is not None:
        assert rec["shadow_error"] == message
    assert set(rec) == set(rm.RECORD_KEYS)
    assert all(v is None for k, v in rec.items() if k not in ("tick", "t_s", "shadow_ok", "shadow_error"))


def _raising_shadow_step(calls: list, message: str = "step boom"):
    def boom(state, obs, cfg):
        calls.append(1)
        raise RuntimeError(message)

    return boom


# --- Req 1: feature disabled ---------------------------------------------------


def test_flag_default_false_new_fields_last_and_no_safetyconfig_name_clash():
    """Req 1: flag False by default, the five new fields are the last five of BfmV1Config, no name clash with SafetyConfig."""
    assert BfmV1Config().relative_motion_shadow is False
    defaults = BfmV1Config()
    assert (defaults.rms_accel_ema_alpha, defaults.rms_pred_horizon_s) == (0.2, 1.0)
    assert (defaults.rms_blend_near_m, defaults.rms_blend_far_m) == (1000.0, 2000.0)
    names = [f.name for f in dataclasses.fields(BfmV1Config)]
    assert tuple(names[-5:]) == NEW_FIELDS
    assert len(set(names)) == len(names)
    safety_names = {f.name for f in dataclasses.fields(SafetyConfig)}
    assert not safety_names & set(NEW_FIELDS), "apply_overrides would hand a duplicated name to the first dataclass only"


def test_default_config_state_keys_exactly_as_before_the_feature():
    """Req 1: default config -> reset() leaves exactly merge_active, merge_side, extend_ticks."""
    core = _BfmV1Core()
    core.reset(0, None)
    assert core._state == {"merge_active": False, "merge_side": 1.0, "extend_ticks": 0}
    assert set(core._state) == BASE_KEYS


@pytest.mark.parametrize("name", sorted(CORE_CONFIGS))
def test_flag_off_never_creates_rms_keys_even_after_many_acts(name):
    """Req 1: flag off -> no rms_ key after reset() nor after many act() calls, whatever the other switches."""
    cfg = BfmV1Config(**CORE_CONFIGS[name])
    core = _core(cfg)
    expected = _expected_base_keys(cfg)
    assert set(core._state) == expected
    n_acts = 0
    for seq in _scenarios(60).values():
        for obs in seq:
            core.act(obs)
            n_acts += 1
    for seq in (_head_on_sequence(120),):
        for obs in seq:
            core.act(obs)
            n_acts += 1
    assert n_acts > 500
    assert not [k for k in core._state if k.startswith("rms_")]
    assert set(core._state) == expected


@pytest.mark.parametrize(
    "base",
    [{}, {"use_rudder": True, "g_loop_v3": True}, "0929b"],
    ids=["default", "hooks", "V1_BASE_0929b"],
)
def test_flag_off_rms_parameters_are_inert_and_shadow_never_called(monkeypatch, base):
    """Req 1: with the flag False, non-default (even invalid) rms_* values change nothing, shadow_step is never called and _state never gains an rms_ key."""
    calls = []
    monkeypatch.setattr(rm, "shadow_step", lambda *a, **k: calls.append(1))
    make = _cfg_0929b if base == "0929b" else (lambda **over: BfmV1Config(**base, **over))
    plain = make()
    odd = make(
        rms_accel_ema_alpha=0.9, rms_pred_horizon_s=5.0, rms_blend_near_m=10.0, rms_blend_far_m=20.0
    )
    invalid = make(
        rms_accel_ema_alpha=0.0, rms_pred_horizon_s=-3.0, rms_blend_near_m=500.0, rms_blend_far_m=100.0
    )
    assert plain.relative_motion_shadow is odd.relative_motion_shadow is invalid.relative_motion_shadow is False
    # right after reset(): the key set of the default flag-off core and no rms_ key, whatever the rms_* values
    reference = set(_core(plain)._state)
    assert reference == _expected_base_keys(plain)
    for cfg in (odd, invalid):
        keys = set(_core(cfg)._state)
        assert keys == reference and not [k for k in keys if k.startswith("rms_")]
    seqs = list(_scenarios(60).values()) + [_head_on_sequence(200)]
    for other in (odd, invalid):
        for seq in seqs:
            off, on, _ = _lockstep(plain, other, seq, read_only_on=False)
            # and after the acts too: entering the guard in act() would create rms_ok / rms_error
            for core in (off, on):
                assert set(core._state) == reference
                assert not [k for k in core._state if k.startswith("rms_")]
    assert calls == []


# --- Req 2: feature enabled, live output identical -----------------------------


@pytest.mark.parametrize("name", sorted(CORE_CONFIGS))
def test_enabled_core_actions_mode_and_obs_identical_to_flag_off(name):
    """Req 2(a): _BfmV1Core with the shadow on -> action, mode, obs identical to flag off, one record per act()."""
    cfg_off = BfmV1Config(**CORE_CONFIGS[name])
    cfg_on = dataclasses.replace(cfg_off, relative_motion_shadow=True)
    seen = set()
    for key, seq in _scenarios().items():
        off, on, modes = _lockstep(cfg_off, cfg_on, seq)
        seen.update(modes)
        _assert_buffer_complete(on, len(seq))
        assert set(on._state) == _expected_base_keys(cfg_on) | set(RMS_KEYS)
        assert not hasattr(on, "event") and not hasattr(off, "event")
        assert not any(k.startswith("rms_") for k in off._state)
    if name == "default":
        # the sequences really exercised the branches the requirement names
        assert any(m.startswith("fine") for m in seen), seen
        assert any(m.startswith("coarse") for m in seen), seen
        assert any("+lag_range" in m for m in seen), seen
        assert any("+alt_no_dive" in m for m in seen), seen
        assert any("+alt_hard_climb" in m for m in seen), seen


def test_enabled_core_records_belong_to_their_tick_of_the_sequence():
    """Req 2: each appended record is for its own tick (range_m matches an independent NED range of that tick's obs)."""
    seq = _scenarios()["attitude"]
    on = _core(BfmV1Config(relative_motion_shadow=True))
    for obs in seq:
        on.act(obs)
    records = on._state["rms_buffer"]
    assert len(seq) > 0 and len(records) == len(seq), "Gap H5: one record per observation, no vacuous zip"
    for i, (obs, rec) in enumerate(zip(seq, records)):
        assert rec["tick"] == i + 1
        p_t = geo.latlon_alt_to_ned_m(obs[20], obs[21], obs[22] * FT2M, obs[0], obs[1])
        r = p_t - np.array([0.0, 0.0, -obs[2] * FT2M])
        assert rec["range_m"] == pytest.approx(float(np.linalg.norm(r)), rel=1e-9)
        assert rec["t_s"] == pytest.approx(rec["tick"] * DT)


def test_enabled_named_spec_v1_base_0929b_through_agent_and_safety_wrapper():
    """Req 2(b): V1_BASE_0929b built with and without the shadow -> identical actions, mode and agent.stats through SafetyWrapper."""
    off = build_light_agent("V1_BASE_0929b")
    on = build_light_agent("V1_BASE_0929b:relative_motion_shadow=True")
    on2 = build_light_agent(NAMED_SPECS["V1_BASE_0929b"] + ",relative_motion_shadow=True")
    for agent in (off, on, on2):
        assert isinstance(agent, BfmV1Agent)
        agent.reset(0, INIT)
    assert on._core.cfg.relative_motion_shadow is on2._core.cfg.relative_motion_shadow is True
    assert off._core.cfg.relative_motion_shadow is False
    seen, n = set(), 0
    for seq in list(_scenarios().values()) + [_head_on_sequence(200)]:
        for agent in (off, on, on2):
            agent.reset(0, INIT)
        for i, obs in enumerate(seq):
            o_off, o_on, o_on2 = obs.copy(), obs.copy(), obs.copy()
            a_off, a_on, a_on2 = off.act(o_off), on.act(o_on), on2.act(o_on2)
            assert np.array_equal(a_on, a_off) and np.array_equal(a_on2, a_off), f"tick {i}"
            assert on.mode == off.mode == on2.mode
            assert on.stats == off.stats == on2.stats
            assert np.array_equal(o_on, obs) and np.array_equal(o_on2, obs)
            seen.add(off.mode)
            n += 1
        _assert_buffer_complete(on._core, len(seq))
        _assert_buffer_complete(on2._core, len(seq))
    assert n > 1000
    # the 0929b-specific branches were reached too
    assert any("merge_break" in m for m in seen)
    assert any("+g_loop_v3" in m for m in seen)
    assert any("+merge_lag_v1" in m for m in seen)
    assert any("+alt_no_dive" in m for m in seen)
    assert any("+alt_hard_climb" in m for m in seen)
    assert not hasattr(on, "event") and not hasattr(on._core, "event")
    assert _tick_event(on) == "" and _tick_event(off) == ""


def test_spec_overrides_reach_bfm_v1_config_and_not_safety_config():
    """Req 2: build_light_agent spec overrides set the shadow fields on agent._core.cfg."""
    agent = build_light_agent(
        "bfm_v1:relative_motion_shadow=True,rms_accel_ema_alpha=0.5,rms_pred_horizon_s=2.0,"
        "rms_blend_near_m=300,rms_blend_far_m=900"
    )
    cfg = agent._core.cfg
    assert cfg.relative_motion_shadow is True
    assert cfg.rms_accel_ema_alpha == 0.5
    assert cfg.rms_pred_horizon_s == 2.0
    assert (cfg.rms_blend_near_m, cfg.rms_blend_far_m) == (300.0, 900.0)
    agent.reset(0, INIT)
    for obs in _scenarios(10)["coarse_accel"]:
        agent.act(obs)
    rec = agent._core._state["rms_buffer"][-1]
    assert rec["prediction_horizon_s"] == 2.0  # the configured value is what the shadow used
    plain = build_light_agent("bfm_v1")
    assert plain._core.cfg.relative_motion_shadow is False


@pytest.mark.parametrize("spec", ["bfm_v1:relative_motion_shadow=True", "V1_BASE_0929b:relative_motion_shadow=True"])
def test_closed_loop_csv_byte_identical_flag_on_vs_off(tmp_path, spec):
    """Req 2(c): run_round with the same seed, shadow on vs off -> per-tick CSV files byte-identical, one record per tick."""
    cfg = ArenaConfig(init_dist_ft=6000.0, round_seconds=10.0)
    off_spec = spec.replace(":relative_motion_shadow=True", "") if spec.startswith("V1_") else "bfm_v1"
    off_agent, on_agent = build_light_agent(off_spec), build_light_agent(spec)
    csv_off, csv_on = tmp_path / "off.csv", tmp_path / "on.csv"
    r_off = run_round(cfg, off_agent, StraightAgent(), seed=0, csv_path=csv_off)
    r_on = run_round(cfg, on_agent, StraightAgent(), seed=0, csv_path=csv_on)
    assert r_off.reason == r_on.reason
    assert csv_off.read_bytes() == csv_on.read_bytes()
    n_rows = len(csv_on.read_text(encoding="utf-8").splitlines()) - 1
    assert n_rows > 100
    _assert_buffer_complete(on_agent._core, n_rows)
    assert not hasattr(on_agent, "event") and not hasattr(on_agent._core, "event")
    assert off_agent._core._state.keys() == _expected_base_keys(off_agent._core.cfg)


def test_enabled_spy_shadow_step_gets_exactly_state_obs_cfg(monkeypatch):
    """Req 2: shadow_step is called once per act() with exactly (core._state, obs, cfg) and never sees the _Geometry."""
    calls = []
    original = rm.shadow_step

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(rm, "shadow_step", spy)
    core = _core(BfmV1Config(relative_motion_shadow=True))
    expected = []
    for seq in (_scenarios(30)["fine_track"], _head_on_sequence(480)[380:420]):
        core.reset(0, None)
        for obs in seq:
            before = len(calls)
            core.act(obs)
            assert len(calls) == before + 1
            expected.append((core._state, obs, core.cfg))
    assert len(calls) == len(expected) == 70
    for (args, kwargs), (state, obs, cfg) in zip(calls, expected):
        assert kwargs == {}
        assert len(args) == 3
        assert args[0] is state
        assert args[1] is obs
        assert args[2] is cfg
        assert not any(type(a).__name__ == "_Geometry" for a in args)


# --- Req 15: reset semantics -----------------------------------------------------


def test_reset_gives_initial_rms_state_every_time():
    """Req 15: right after reset() the six keys hold 0, None, zeros(3), empty list, True, None -- also after use."""
    core = _core(BfmV1Config(relative_motion_shadow=True))
    assert set(core._state) == BASE_KEYS | set(RMS_KEYS)
    _assert_initial_rms_state(core._state)
    for obs in _scenarios(50)["coarse_accel"]:
        core.act(obs)
    st = core._state
    assert st["rms_tick_count"] == 50 and st["rms_prev_target_vel_ned"] is not None
    assert np.linalg.norm(st["rms_accel_filt_ned"]) > 0.0 and len(st["rms_buffer"]) == 50
    core.reset(1, None)
    _assert_initial_rms_state(core._state)


@pytest.mark.parametrize("round2", ["attitude", "coarse_accel"])
def test_reused_core_round_two_equals_fresh_core(round2):
    """Req 15: same core over two rounds -> round-2 rms_ state and every record equal a brand-new core's."""
    scen = _scenarios()
    round1_seq, round2_seq = scen["coarse_accel"], scen[round2]
    cfg = BfmV1Config(relative_motion_shadow=True)
    reused = _core(cfg)
    for obs in round1_seq:
        reused.act(obs)
    state1 = reused._state
    buffer1, len1 = state1["rms_buffer"], len(state1["rms_buffer"])
    last_v1 = np.array(state1["rms_prev_target_vel_ned"])
    # a leaked previous velocity would show up as a huge first-tick acceleration
    first_v2 = round2_seq[0][23:26] * FT2M
    assert np.linalg.norm(first_v2 - last_v1) > 1.0

    reused.reset(0, None)
    fresh = _core(cfg)
    assert reused._state["rms_buffer"] is not buffer1
    for i, obs in enumerate(round2_seq):
        a_r, a_f = reused.act(obs.copy()), fresh.act(obs.copy())
        assert np.array_equal(a_r, a_f) and reused.mode == fresh.mode
        _assert_rms_state_equal(reused._state, fresh._state)
    first = reused._state["rms_buffer"][0]
    assert first["tick"] == 1
    assert first["target_accel_raw_ned_mps2"] == (0.0, 0.0, 0.0)
    assert first["target_accel_filt_ned_mps2"] == (0.0, 0.0, 0.0)
    # round 1's list was left alone by round 2
    assert len(buffer1) == len1


def test_failure_in_round_one_is_cleared_by_reset(monkeypatch):
    """Req 15: rms_ok False after a round-1 failure -> reset() restores the shadow and round 2 equals a fresh core."""
    cfg = BfmV1Config(relative_motion_shadow=True)
    scen = _scenarios()
    core = _core(cfg)
    armed = _arm_inner_failure(monkeypatch, "relative_state")
    armed["on"] = True
    for obs in scen["fine_track"][:20]:
        core.act(obs)
    assert core._state["rms_ok"] is False and core._state["rms_error"]
    failed_buffer = core._state["rms_buffer"]
    armed["on"] = False
    core.reset(0, None)
    _assert_initial_rms_state(core._state)
    assert core._state["rms_buffer"] is not failed_buffer
    fresh = _core(cfg)
    for obs in scen["attitude"]:
        core.act(obs.copy())
        fresh.act(obs.copy())
    assert core._state["rms_ok"] is True
    _assert_rms_state_equal(core._state, fresh._state)
    assert len(core._state["rms_buffer"]) == len(scen["attitude"])


def test_closed_loop_reused_agent_round_two_equals_fresh_agent(tmp_path):
    """Req 15: run_round twice on one agent -> round-2 CSV bytes and rms_ state equal a fresh agent's single round."""
    cfg = ArenaConfig(init_dist_ft=6000.0, round_seconds=10.0)
    spec = "bfm_v1:relative_motion_shadow=True"
    reused, fresh = build_light_agent(spec), build_light_agent(spec)
    csv1, csv2, csv_fresh = tmp_path / "r1.csv", tmp_path / "r2.csv", tmp_path / "fresh.csv"
    run_round(cfg, reused, StraightAgent(), seed=1, csv_path=csv1)
    buffer1 = reused._core._state["rms_buffer"]
    len1 = len(buffer1)
    assert len1 > 100
    run_round(cfg, reused, StraightAgent(), seed=1, csv_path=csv2)
    run_round(cfg, fresh, StraightAgent(), seed=1, csv_path=csv_fresh)
    assert csv2.read_bytes() == csv_fresh.read_bytes()
    assert reused._core._state["rms_buffer"] is not buffer1
    assert len(buffer1) == len1, "round 1's buffer must not be appended to by round 2"
    _assert_rms_state_equal(reused._core._state, fresh._core._state)
    n_rows = len(csv_fresh.read_text(encoding="utf-8").splitlines()) - 1
    _assert_buffer_complete(reused._core, n_rows)


# --- Req 16: merge_break early-return path ---------------------------------------


MERGE_CONFIGS = {
    "default": lambda: BfmV1Config(),
    "merge_break_v1": lambda: BfmV1Config(merge_break_v1=True),
    "V1_BASE_0929b": lambda: _cfg_0929b(),
}


@pytest.mark.parametrize("name", sorted(MERGE_CONFIGS))
def test_merge_break_ticks_identical_and_still_recorded(name):
    """Req 16: on merge_break ticks the live output equals flag off and the shadow (placed before the early return) still records."""
    cfg_off = MERGE_CONFIGS[name]()
    cfg_on = dataclasses.replace(cfg_off, relative_motion_shadow=True)
    seq = _head_on_sequence()
    off, on, modes = _lockstep(cfg_off, cfg_on, seq)
    merge_ticks = [i for i, m in enumerate(modes) if m.startswith("merge_break")]
    other_ticks = [i for i, m in enumerate(modes) if not m.startswith("merge_break")]
    assert len(merge_ticks) > 20, modes[::40]
    assert other_ticks, "sequence should also contain non-merge_break ticks"
    assert merge_ticks[0] > 0, "merge_break should start part-way through the sequence"
    if cfg_off.merge_break_v1:
        assert all("+merge_break_v1" in modes[i] for i in merge_ticks)
    # one record per act(), including every merge_break tick
    _assert_buffer_complete(on, len(seq))
    buffer = on._state["rms_buffer"]
    for i in merge_ticks:
        rec = buffer[i]
        assert rec["tick"] == i + 1 and rec["shadow_ok"] is True
        obs = seq[i]
        p_t = geo.latlon_alt_to_ned_m(obs[20], obs[21], obs[22] * FT2M, obs[0], obs[1])
        r = p_t - np.array([0.0, 0.0, -obs[2] * FT2M])
        assert rec["range_m"] == pytest.approx(float(np.linalg.norm(r)), rel=1e-9)
    # while closing head-on at 350 m/s, before the crossing
    assert buffer[merge_ticks[0]]["closing_speed_mps"] == pytest.approx(350.0, rel=0.01)
    assert not any(k.startswith("rms_") for k in off._state)


def test_merge_break_through_agent_with_safety_wrapper_and_first_tick():
    """Req 16: merge_break from the very first tick (V1_BASE_0929b warning 6 s) is also identical through BfmV1Agent."""
    off = build_light_agent("V1_BASE_0929b")
    on = build_light_agent("V1_BASE_0929b:relative_motion_shadow=True")
    off.reset(0, INIT)
    on.reset(0, INIT)
    seq = _head_on_sequence(60, rel0=(1500.0, 20.0, -5.0))
    for i, obs in enumerate(seq):
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert np.array_equal(a_on, a_off), f"tick {i}"
        assert on.mode == off.mode and on.mode.startswith("merge_break"), on.mode
        assert on.stats == off.stats
    _assert_buffer_complete(on._core, len(seq))


# --- Req 17: shadow failures are contained ----------------------------------------

INNER_FUNCTIONS = (
    "relative_state",
    "target_acceleration",
    "predict_position",
    "blend_factor",
    "blend_direction",
    "direction_errors_deg",
    "unit_or_zero",
)


@pytest.mark.parametrize("name", INNER_FUNCTIONS)
def test_exception_inside_shadow_computation_is_recorded_and_contained(monkeypatch, name):
    """Req 17(a): an exception in the shadow maths -> no raise, live output unchanged, rms_ok False, one failure record, shadow stays off."""
    fail_tick = 40  # 1-based
    seq = _scenarios()["coarse_accel"]
    armed = _arm_inner_failure(monkeypatch, name, message="forced boom")
    cfg_off = BfmV1Config()
    cfg_on = BfmV1Config(relative_motion_shadow=True)
    off, on = _core(cfg_off), _core(cfg_on)
    for i, obs in enumerate(seq):
        tick = i + 1
        armed["on"] = tick == fail_tick  # raises on this tick only; later ticks the patch would work again
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert np.array_equal(a_on, a_off), f"tick {tick}"
        assert on.mode == off.mode, f"tick {tick}"
        st = on._state
        if tick < fail_tick:
            assert st["rms_ok"] is True and st["rms_error"] is None
            assert len(st["rms_buffer"]) == tick
        else:
            assert st["rms_ok"] is False
            assert "RuntimeError" in st["rms_error"] and "forced boom" in st["rms_error"]
            assert len(st["rms_buffer"]) == fail_tick, f"tick {tick}: records appended after the failure"
    buffer = on._state["rms_buffer"]
    failures = [r for r in buffer if r["shadow_ok"] is False]
    assert len(failures) == 1 and buffer[-1] is failures[0]
    assert failures[0]["tick"] == fail_tick
    _assert_failure_record(failures[0], fail_tick)  # Gap H4
    assert "RuntimeError" in failures[0]["shadow_error"] and "forced boom" in failures[0]["shadow_error"]
    assert failures[0]["shadow_error"] == on._state["rms_error"]
    assert all(r["shadow_ok"] is True and r["shadow_error"] is None for r in buffer[:-1])
    assert on._state["rms_tick_count"] == fail_tick


def test_exception_in_merge_break_tick_is_contained(monkeypatch):
    """Req 16/17: a shadow failure exactly on a merge_break tick still leaves the merge_break action untouched."""
    seq = _head_on_sequence()
    cfg_off, cfg_on = BfmV1Config(), BfmV1Config(relative_motion_shadow=True)
    probe = _core(cfg_off)
    modes = [(probe.act(o.copy()), probe.mode)[1] for o in seq]
    first_merge = next(i for i, m in enumerate(modes) if m.startswith("merge_break"))
    armed = _arm_inner_failure(monkeypatch, "relative_state")
    off, on = _core(cfg_off), _core(cfg_on)
    for i, obs in enumerate(seq):
        armed["on"] = i == first_merge
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert np.array_equal(a_on, a_off) and on.mode == off.mode, f"tick {i + 1}"
    assert on._state["rms_ok"] is False
    assert on._state["rms_buffer"][-1]["tick"] == first_merge + 1
    _assert_failure_record(on._state["rms_buffer"][-1], first_merge + 1)  # Gap H4


@pytest.mark.parametrize("kind", ["shadow_step_raises", "import_fails"])
def test_guard_in_act_catches_what_shadow_step_does_not(monkeypatch, kind):
    """Req 17(b): shadow_step itself raising, or the import failing -> act() does not raise, actions identical, rms_ok False, rms_error set."""
    calls = []
    if kind == "shadow_step_raises":
        monkeypatch.setattr(rm, "shadow_step", _raising_shadow_step(calls, "step boom"))
        fragment = "step boom"
    else:
        monkeypatch.setitem(sys.modules, "arena.agents.relative_motion", None)
        fragment = ""
    seq = _scenarios()["attitude"]
    off, on = _core(BfmV1Config()), _core(BfmV1Config(relative_motion_shadow=True))
    for i, obs in enumerate(seq):
        o = obs.copy()
        a_off, a_on = off.act(obs.copy()), on.act(o)
        assert np.array_equal(a_on, a_off), f"tick {i}"
        assert on.mode == off.mode
        assert np.array_equal(o, obs)
        assert on._state["rms_ok"] is False
        assert on._state["rms_error"]
    err = on._state["rms_error"]
    if kind == "shadow_step_raises":
        assert err == "RuntimeError: step boom"
        assert len(calls) == 1, "the shadow is disabled after its first failure"
    else:
        assert "ImportError" in err or "ModuleNotFoundError" in err, err
    assert fragment in err
    assert len(on._state["rms_buffer"]) == 0  # nothing could be recorded, nothing appended later


@pytest.mark.parametrize(
    "bad",
    [
        dict(rms_accel_ema_alpha=0.0),
        dict(rms_accel_ema_alpha=1.5),
        dict(rms_accel_ema_alpha=float("nan")),
        dict(rms_pred_horizon_s=-1.0),
        dict(rms_blend_near_m=2000.0, rms_blend_far_m=1000.0),
        dict(rms_blend_near_m=500.0, rms_blend_far_m=500.0),
    ],
    ids=["alpha0", "alpha1.5", "alpha_nan", "horizon_neg", "near_gt_far", "near_eq_far"],
)
def test_invalid_shadow_configuration_is_contained(bad):
    """Req 17(c): an invalid rms_* parameter -> failure recorded on tick 1, live action identical on every tick."""
    seq = _scenarios()["fine_track"]
    off = _core(BfmV1Config())
    on = _core(BfmV1Config(relative_motion_shadow=True, **bad))
    for i, obs in enumerate(seq):
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert np.array_equal(a_on, a_off), f"tick {i + 1}"
        assert on.mode == off.mode
    st = on._state
    assert st["rms_ok"] is False
    assert "ValueError" in st["rms_error"] and "rms_" in st["rms_error"]
    assert len(st["rms_buffer"]) == 1
    rec = st["rms_buffer"][0]
    assert rec["shadow_ok"] is False and rec["tick"] == 1 and rec["shadow_error"] == st["rms_error"]
    _assert_failure_record(rec, 1, st["rms_error"])  # Gap H4


def _install_agent_failure(monkeypatch, kind: str) -> dict:
    """Install a failure of the given kind; returns the 'armed' toggle (always
    armed for kinds without one)."""
    armed = {"on": True}
    if kind == "inner":
        armed = _arm_inner_failure(monkeypatch, "blend_factor", "agent boom")
    elif kind == "shadow_step":
        monkeypatch.setattr(rm, "shadow_step", _raising_shadow_step([], "agent boom"))
    elif kind == "import":
        monkeypatch.setitem(sys.modules, "arena.agents.relative_motion", None)
    else:
        raise AssertionError(kind)
    return armed


@pytest.mark.parametrize("kind", ["inner", "shadow_step", "import"])
def test_exception_does_not_leak_through_agent_and_safety_wrapper(monkeypatch, kind):
    """Req 17: through BfmV1Agent / SafetyWrapper a shadow failure changes neither action, mode nor stats and does not raise."""
    armed = _install_agent_failure(monkeypatch, kind)
    off = build_light_agent("V1_BASE_0929b")
    on = build_light_agent("V1_BASE_0929b:relative_motion_shadow=True")
    off.reset(0, INIT)
    on.reset(0, INIT)
    n = 0
    for seq in (_scenarios()["alt_800"], _head_on_sequence(160)):
        off.reset(0, INIT)
        on.reset(0, INIT)
        for i, obs in enumerate(seq):
            armed["on"] = i >= 10
            a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
            assert np.array_equal(a_on, a_off), f"tick {i}"
            assert on.mode == off.mode
            assert on.stats == off.stats
            n += 1
        assert on._core._state["rms_ok"] is False
        assert on._core._state["rms_error"]
    assert n > 200


@pytest.mark.parametrize("kind", ["relative_state_from_tick_100", "shadow_step", "import"])
def test_closed_loop_failure_mid_round_csv_byte_identical(monkeypatch, tmp_path, kind):
    """Req 17(d): run_round with the shadow failing mid-round -> CSV byte-identical to the flag-off run."""
    cfg = ArenaConfig(init_dist_ft=6000.0, round_seconds=10.0)
    off_agent = build_light_agent("bfm_v1")
    csv_off = tmp_path / "off.csv"
    run_round(cfg, off_agent, StraightAgent(), seed=0, csv_path=csv_off)
    n_rows = len(csv_off.read_text(encoding="utf-8").splitlines()) - 1
    assert n_rows > 150

    calls = {"n": 0}
    if kind == "relative_state_from_tick_100":
        original = rm.relative_state

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 100:
                raise RuntimeError("mid-round boom")
            return original(*args, **kwargs)

        monkeypatch.setattr(rm, "relative_state", flaky)
    elif kind == "shadow_step":
        original_step = rm.shadow_step

        def flaky_step(state, obs, cfg_):
            calls["n"] += 1
            if calls["n"] >= 100:
                raise RuntimeError("mid-round boom")
            return original_step(state, obs, cfg_)

        monkeypatch.setattr(rm, "shadow_step", flaky_step)
    else:
        # the module is importable for the first 99 ticks; a failing import from tick 100 on is simulated
        # by removing it from sys.modules via a flag checked in a wrapper around the real shadow_step
        original_step = rm.shadow_step

        def flaky_step(state, obs, cfg_):
            calls["n"] += 1
            if calls["n"] == 100:
                monkeypatch.setitem(sys.modules, "arena.agents.relative_motion", None)
            return original_step(state, obs, cfg_)

        monkeypatch.setattr(rm, "shadow_step", flaky_step)

    on_agent = build_light_agent("bfm_v1:relative_motion_shadow=True")
    csv_on = tmp_path / "on.csv"
    run_round(cfg, on_agent, StraightAgent(), seed=0, csv_path=csv_on)
    assert csv_off.read_bytes() == csv_on.read_bytes()
    st = on_agent._core._state
    if kind == "import":
        # the 100th act() calls the real shadow_step (fine) and the 101st fails on import
        assert st["rms_ok"] is False and len(st["rms_buffer"]) == 100
        assert "Error" in st["rms_error"]
    else:
        assert st["rms_ok"] is False and "mid-round boom" in st["rms_error"]
        assert len(st["rms_buffer"]) == 99 + (1 if kind == "relative_state_from_tick_100" else 0)
    assert st["rms_tick_count"] <= 100
    if kind == "relative_state_from_tick_100":
        assert st["rms_buffer"][-1]["shadow_ok"] is False and st["rms_buffer"][-1]["tick"] == 100
        _assert_failure_record(st["rms_buffer"][-1], 100)  # Gap H4


def test_test_module_paths_exist():
    """Req 1: the module under test lives next to bfm_v1.py (guards the monkeypatch targets of this file)."""
    here = Path(__file__).resolve().parent.parent / "arena" / "agents"
    assert (here / "relative_motion.py").exists() and (here / "bfm_v1.py").exists()
    assert set(rm.STATE_KEYS) == set(RMS_KEYS)


# --- Gap H1: rl_tracking / rl_throttle branch, flag on vs flag off ----------------


def _rl_values(n_ticks: int, seed: int = 11):
    """(target_g, roll_error_deg, throttle) per 4-tick decision step: varying
    values small enough that the elevator and aileron stay unsaturated."""
    rng = np.random.default_rng(seed)
    steps = (n_ticks + 3) // 4
    return [
        (float(rng.uniform(0.6, 5.0)), float(rng.uniform(-40.0, 40.0)), float(rng.uniform(0.0, 1.0)))
        for _ in range(steps)
    ]


def _rl_state(core: _BfmV1Core) -> dict:
    return {k: v for k, v in core._state.items() if k.startswith("rl_")}


@pytest.mark.parametrize("with_throttle", [False, True], ids=["rl_tracking", "rl_tracking+rl_throttle"])
@pytest.mark.parametrize("scenario", ["coarse_accel", "fine_track", "attitude", "far"])
def test_rl_tracking_branch_identical_flag_on_vs_off(with_throttle, scenario):
    """Gap H1: rl_tracking (and rl_throttle) lock-step flag on vs off -> equal action bytes, mode, obs and rl_ state every tick."""
    cfg_off = BfmV1Config(rl_tracking=True, rl_throttle=with_throttle)
    cfg_on = dataclasses.replace(cfg_off, relative_motion_shadow=True)
    seq = _scenarios(120)[scenario]
    values = _rl_values(len(seq))
    off, on = _core(cfg_off), _core(cfg_on)
    for i, obs in enumerate(seq):
        if i % 4 == 0:
            tg, re_deg, thr = values[i // 4]
            for core in (off, on):
                core.set_rl_action(tg, re_deg, thr if with_throttle else None)
        o_off, o_on = obs.copy(), obs.copy()
        o_on.flags.writeable = False
        a_off, a_on = off.act(o_off), on.act(o_on)
        assert a_on.tobytes() == a_off.tobytes() and np.array_equal(a_on, a_off), f"tick {i}"
        assert on.mode == off.mode, f"tick {i}"
        assert np.array_equal(o_on, obs) and np.array_equal(o_off, obs)
        assert _rl_state(on) == _rl_state(off)
        assert set(_rl_state(on)) == ({"rl_target_g", "rl_roll_error_deg"} | ({"rl_throttle"} if with_throttle else set()))
        # the RL branch really ran: label, and the injected values show up in the command
        expected_mode = "rl_tracking" + ("+rl_throttle" if with_throttle else "")
        assert on.mode == expected_mode, f"tick {i}: {on.mode!r}"
        expected_elev = float(np.clip(cfg_on.elev_g_kp * (obs[14] - tg), -1.0, 1.0))
        assert a_on[1] == pytest.approx(expected_elev, abs=1e-12), f"tick {i}"
        assert abs(a_on[1]) < 1.0
        if with_throttle:
            assert a_on[3] == pytest.approx(min(1.0, max(0.0, thr)), abs=1e-12)
    _assert_buffer_complete(on, len(seq))
    assert not any(k.startswith("rms_") for k in off._state)


def test_rl_tracking_values_distinct_between_decision_steps():
    """Gap H1: the injected RL values differ between decision steps, so an unchanged action cannot hide a stale-value comparison."""
    values = _rl_values(120)
    assert len(values) == 30
    assert len({v[0] for v in values}) == 30 and len({v[1] for v in values}) == 30


# --- Gap H2: g.los_actual_ned must not be written by the shadow block --------------


def _boresight_sequence(n: int = 300):
    """Target ~2 km ahead whose lateral offset sweeps +-80 m (+-2.3 deg off the
    nose): the actual off-boresight angle is below 1.5 deg on part of the
    ticks and above it on the rest. Target speed differs slightly from own so
    there is no merge_break."""
    out = []
    for k in range(n):
        lateral = 80.0 * math.sin(0.04 * k)
        tv = (170.0, 3.0 * math.cos(0.04 * k), 0.0)
        out.append(_build_obs(5000.0, (0.0, 0.0, 0.0), (175.0, 0.0, 0.0), (2000.0 - 0.1 * k, lateral, -5.0), tv))
    return out


def test_rudder_azimuth_branch_identical_flag_on_vs_off():
    """Gap H2: use_rudder + rudder_az_kp != 0 with the target inside and outside 1.5 deg -> g.los_actual_ned consumer unchanged by the shadow."""
    from arena.agents.bfm_v1 import compute_geometry

    cfg_off = BfmV1Config(use_rudder=True, rudder_az_kp=0.08)
    cfg_on = dataclasses.replace(cfg_off, relative_motion_shadow=True)
    seq = _boresight_sequence()
    off, on = _core(cfg_off), _core(cfg_on)
    inside = outside = strong = 0
    for i, obs in enumerate(seq):
        o_on = obs.copy()
        o_on.flags.writeable = False
        a_off, a_on = off.act(obs.copy()), on.act(o_on)
        assert a_on.tobytes() == a_off.tobytes(), f"tick {i}: {a_on} != {a_off}"
        assert on.mode == off.mode and not on.mode.startswith("merge_break"), f"tick {i}: {on.mode}"
        g = compute_geometry(obs, cfg_on)
        lateral = 80.0 * math.sin(0.04 * i)
        if g.off_boresight_actual_deg < 1.5:
            inside += 1
            # azimuth branch reached: rudder follows az = atan2(east, north) of the LOS (zero attitude)
            expected_az = math.degrees(math.atan2(lateral, 2000.0 - 0.1 * i))
            assert abs(a_on[2]) == pytest.approx(abs(expected_az) * 0.08, rel=2e-2, abs=1e-6)
            if abs(expected_az) > 0.05:
                strong += 1
                assert abs(a_on[2]) > 1e-4, f"tick {i}: rudder {a_on[2]}"
        else:
            outside += 1
    assert inside > 40 and outside > 40 and strong > 30, (inside, outside, strong)
    _assert_buffer_complete(on, len(seq))


# --- Gap H3: scope and robustness of the guard in act() ----------------------------


def test_flag_switched_on_after_reset_is_contained():
    """Gap H3(a): cfg flipped to flag-on after reset() (no rms_ keys) -> act() does not raise, action/mode equal flag-off, rms_ok False, KeyError named."""
    cfg_off = BfmV1Config()
    off, on = _core(cfg_off), _core(cfg_off)
    on.cfg = dataclasses.replace(cfg_off, relative_motion_shadow=True)
    assert not any(k.startswith("rms_") for k in on._state)
    seq = _scenarios(60)["coarse_accel"]
    for i, obs in enumerate(seq):
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert a_on.tobytes() == a_off.tobytes(), f"tick {i}"
        assert on.mode == off.mode
        if i == 0:
            assert on._state["rms_ok"] is False
            assert "KeyError" in on._state["rms_error"]
    st = on._state
    assert st["rms_ok"] is False and "KeyError" in st["rms_error"]
    assert "rms_buffer" not in st, "no shadow record can exist without reset()"


def _outcome(fn):
    try:
        return ("ok", fn())
    except Exception as exc:  # noqa: BLE001 - the type is what is compared
        return ("raise", type(exc))


@pytest.mark.parametrize("flags", [{}, {"rl_tracking": True}], ids=["flag_off_returns", "flag_off_raises"])
def test_act_before_reset_behaves_like_flag_off(flags):
    """Gap H3(b): act() before any reset() with the flag on -> same return value (or same exception type) as flag off."""
    obs = _scenarios(10)["coarse_accel"][0]
    off = _BfmV1Core(BfmV1Config(**flags))
    on = _BfmV1Core(BfmV1Config(relative_motion_shadow=True, **flags))
    assert not hasattr(off, "_state") and not hasattr(on, "_state")
    r_off = _outcome(lambda: off.act(obs.copy()))
    r_on = _outcome(lambda: on.act(obs.copy()))
    assert r_off[0] == ("raise" if flags else "ok")
    assert r_on[0] == r_off[0]
    if r_off[0] == "ok":
        assert r_on[1].tobytes() == r_off[1].tobytes()
        assert on.mode == off.mode
    else:
        assert r_on[1] is r_off[1]


class _RefusingState(dict):
    """A _state that refuses every write to an rms_ key."""

    def __setitem__(self, key, value):
        if isinstance(key, str) and key.startswith("rms_"):
            raise RuntimeError(f"state refuses {key}")
        super().__setitem__(key, value)


@pytest.mark.parametrize("failure", ["shadow_step_raises", "real_shadow_step"])
def test_state_refusing_rms_writes_does_not_break_act(monkeypatch, failure):
    """Gap H3(c): a _state that refuses rms_ writes plus a shadow failure -> act() never raises, action and mode equal flag-off."""
    calls = []
    if failure == "shadow_step_raises":
        monkeypatch.setattr(rm, "shadow_step", _raising_shadow_step(calls, "refused-state boom"))
    cfg_off = BfmV1Config()
    off, on = _core(cfg_off), _core(dataclasses.replace(cfg_off, relative_motion_shadow=True))
    on._state = _RefusingState(on._state)
    with pytest.raises(RuntimeError, match="state refuses"):
        on._state["rms_ok"] = False  # the installed state really refuses
    seq = _scenarios(60)["attitude"]
    for i, obs in enumerate(seq):
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert a_on.tobytes() == a_off.tobytes(), f"tick {i}"
        assert on.mode == off.mode
    assert on._state["rms_ok"] is True, "the refusing state kept its old value (the handler could not write)"
    if failure == "shadow_step_raises":
        assert len(calls) == len(seq), "rms_ok never flipped, so the shadow was retried every tick"
    assert on._state["rms_buffer"] == []


# --- Gap H6: SafetyWrapper really intervenes, stats equal flag on vs off -----------


SAFETY_CASES = {
    "ground": (dict(own_alt_m=650.0, own_vel=(175.0, 0.0, 40.0)), "ground"),
    "g_limit": (dict(nz=7.6), "g_limit"),
    "speed_floor": (dict(own_vel=(80.0, 0.0, 0.0)), "speed_floor"),
}


@pytest.mark.parametrize("case", sorted(SAFETY_CASES))
def test_safety_wrapper_intervening_stats_identical_flag_on_vs_off(case):
    """Gap H6: BfmV1Agent lock-step where the safety layer intervenes -> some counter non-zero, stats/action/mode equal every tick."""
    kwargs, counter = SAFETY_CASES[case]
    seq = _sequence(
        120, (1500.0, 300.0, -50.0), (170.0, 5.0, 0.0), tgt_acc=(1.0, 2.0, 0.5), **kwargs
    )
    off = build_light_agent("bfm_v1")
    on = build_light_agent("bfm_v1:relative_motion_shadow=True")
    off.reset(0, INIT)
    on.reset(0, INIT)
    for i, obs in enumerate(seq):
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert a_on.tobytes() == a_off.tobytes(), f"tick {i}"
        assert on.mode == off.mode, f"tick {i}"
        assert on.stats == off.stats, f"tick {i}: {on.stats} != {off.stats}"
    assert off.stats[counter] > 20, off.stats
    assert on.stats[counter] == off.stats[counter]
    assert sum(off.stats.values()) > 0
    _assert_buffer_complete(on._core, len(seq))


# --- Gap H7: non-finite observation values ---------------------------------------


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("persistent", [False, True], ids=["one_tick", "from_tick_on"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("index", [2, 6, 24], ids=["own_alt", "own_vn", "target_ve"])
def test_non_finite_obs_value_flag_on_equals_flag_off_and_shadow_fails_once(index, bad, persistent):
    """Gap H7: NaN/inf in an obs field mid-sequence -> identical live behaviour, exactly one shadow failure naming non-finite, reset() re-arms."""
    seq = _scenarios(120)["fine_track"]
    bad_tick = 40  # 1-based
    cfg_off = BfmV1Config()
    cfg_on = dataclasses.replace(cfg_off, relative_motion_shadow=True)
    off, on = _core(cfg_off), _core(cfg_on)
    saved_prev = saved_filt = None
    for i, obs in enumerate(seq):
        tick = i + 1
        o = obs.copy()
        if tick == bad_tick or (persistent and tick > bad_tick):
            o[index] = bad
        if tick == bad_tick:
            saved_prev = np.array(on._state["rms_prev_target_vel_ned"])
            saved_filt = np.array(on._state["rms_accel_filt_ned"])
        r_off = _outcome(lambda: off.act(o.copy()))
        r_on = _outcome(lambda: on.act(o.copy()))
        assert r_on[0] == r_off[0], f"tick {tick}"
        if r_off[0] == "raise":
            assert r_on[1] is r_off[1]
            pytest.fail(f"flag-off core raised at obs[{index}]={bad}; this sequence is expected not to")
        assert np.array_equal(r_on[1], r_off[1], equal_nan=True) and r_on[1].tobytes() == r_off[1].tobytes()
        assert on.mode == off.mode
        st = on._state
        if tick < bad_tick:
            assert st["rms_ok"] is True and len(st["rms_buffer"]) == tick
        else:
            assert st["rms_ok"] is False and "non-finite" in st["rms_error"]
            assert len(st["rms_buffer"]) == bad_tick, f"tick {tick}: records after the failure"
    st = on._state
    failures = [r for r in st["rms_buffer"] if r["shadow_ok"] is False]
    assert len(failures) == 1 and st["rms_buffer"][-1] is failures[0]
    _assert_failure_record(failures[0], bad_tick, st["rms_error"])
    assert "ValueError" in st["rms_error"] and "non-finite" in st["rms_error"]
    assert len(st["rms_buffer"]) == bad_tick and st["rms_tick_count"] == bad_tick
    assert all(r["shadow_ok"] is True for r in st["rms_buffer"][:-1])
    # the filter state is the one from before the failing tick
    assert np.array_equal(st["rms_prev_target_vel_ned"], saved_prev)
    assert np.array_equal(st["rms_accel_filt_ned"], saved_filt)
    # a record with shadow_ok True never carries a non-finite number
    for r in st["rms_buffer"][:-1]:
        for v in r.values():
            for x in v if isinstance(v, tuple) else ((v,) if isinstance(v, float) else ()):
                assert math.isfinite(x)
    # reset() re-arms the shadow
    on.reset(0, None)
    _assert_initial_rms_state(on._state)
    fresh = _core(cfg_on)
    for obs in seq:
        assert on.act(obs.copy()).tobytes() == fresh.act(obs.copy()).tobytes()
    _assert_buffer_complete(on, len(seq))
    _assert_rms_state_equal(on._state, fresh._state)


# --- Gap H8: reset() state types ---------------------------------------------------


def test_reset_state_types():
    """Gap H8: reset() makes rms_accel_filt_ned float64 shape (3,), rms_tick_count an int, rms_ok the bool True, rms_error None."""
    core = _core(BfmV1Config(relative_motion_shadow=True))
    st = core._state
    filt = st["rms_accel_filt_ned"]
    assert type(filt) is np.ndarray and filt.dtype == np.float64 and filt.shape == (3,)
    assert type(st["rms_tick_count"]) is int
    assert st["rms_ok"] is True
    assert st["rms_error"] is None
    assert type(st["rms_buffer"]) is list and st["rms_prev_target_vel_ned"] is None
    for obs in _scenarios(10)["coarse_accel"]:
        core.act(obs)
    core.reset(0, None)
    filt2 = core._state["rms_accel_filt_ned"]
    assert filt2 is not filt and filt2.dtype == np.float64 and filt2.shape == (3,)
    assert type(core._state["rms_tick_count"]) is int and core._state["rms_ok"] is True


# --- Gap H9: the controller-side shadow opens no file and prints nothing -----------

_OPEN_RECORDER = {"on": False, "events": []}


def _install_open_recorder(recorder: dict) -> None:
    """Install ONE process-wide audit hook (hooks cannot be removed). It records
    "open" events (builtins.open, io.open, os.open, pathlib) only while
    ``recorder['on']`` is True and is a cheap no-op otherwise; it reads no
    module global, so it stays harmless while the interpreter shuts down."""

    def hook(event, args):
        if recorder["on"] and event == "open":
            recorder["events"].append(args)

    sys.addaudithook(hook)


_install_open_recorder(_OPEN_RECORDER)


@pytest.mark.parametrize("kind", ["inner", "shadow_step", "import"])
def test_shadow_opens_no_file_and_prints_nothing(monkeypatch, capsys, kind):
    """Gap H9: reset() and act() with the shadow on, 55 healthy ticks and one failing tick -> no "open" audit event and empty stdout/stderr (a deliberate open() proves the detector)."""
    seq = _scenarios(70)["fine_track"]
    warmup, healthy, failing = seq[:5], seq[5:60], seq[60]
    assert len(healthy) >= 50, "vacuous: fewer than 50 healthy ticks"
    core = _core(BfmV1Config(relative_motion_shadow=True))
    for obs in warmup:  # lazy imports and first-call caches are done before the recorder starts
        core.act(obs)
    events = _OPEN_RECORDER["events"]
    events.clear()
    _OPEN_RECORDER["on"] = True
    try:
        core.reset(0, None)  # the shadow state is created, and its first tick run, inside the window too
        for obs in healthy:
            core.act(obs)
        armed = _install_agent_failure(monkeypatch, kind)
        armed["on"] = True
        core.act(failing)
        tick_events = list(events)
        open(os.devnull).close()  # positive control: the recorder must see this one
        control_events = events[len(tick_events):]
    finally:
        _OPEN_RECORDER["on"] = False
    st = core._state
    assert st["rms_ok"] is False, "the failing tick did not fail"
    assert sum(1 for r in st["rms_buffer"] if r["shadow_ok"] is True) == len(healthy)
    assert not tick_events, f"the shadow opened files: {tick_events}"
    assert os.devnull in [e[0] for e in control_events], "the recorder does not see an open()"
    out, err = capsys.readouterr()
    assert (out, err) == ("", "")


# --- Gap H10: an exception whose __str__ itself raises ------------------------------


class BadStr(Exception):
    """str() of this exception raises, so only its type name can be recorded."""

    def __str__(self):
        raise RuntimeError("str boom")


def test_unprintable_exception_in_shadow_computation_is_recorded_by_type_name(monkeypatch):
    """Gap H10(a): an exception whose str() raises, thrown inside the shadow maths -> no raise, action equals flag off, rms_error and the failure record are just the type name."""
    fail_tick = 30  # 1-based
    seq = _scenarios()["coarse_accel"][: fail_tick + 5]
    armed = _arm_inner_failure(monkeypatch, "relative_state", exc_type=BadStr)
    off, on = _core(BfmV1Config()), _core(BfmV1Config(relative_motion_shadow=True))
    for i, obs in enumerate(seq):
        tick = i + 1
        armed["on"] = tick == fail_tick
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert a_on.tobytes() == a_off.tobytes(), f"tick {tick}"
        assert on.mode == off.mode, f"tick {tick}"
    st = on._state
    assert st["rms_ok"] is False and st["rms_error"] == "BadStr"
    assert len(st["rms_buffer"]) == fail_tick
    _assert_failure_record(st["rms_buffer"][-1], fail_tick, "BadStr")


def test_unprintable_exception_escaping_shadow_step_is_recorded_by_type_name(monkeypatch):
    """Gap H10(b): shadow_step itself raising an exception whose str() raises -> the guard in act() leaves just the type name in rms_error, appends no record, action equals flag off."""
    fail_tick = 30  # 1-based
    seq = _scenarios()["coarse_accel"][: fail_tick + 5]
    real_step = rm.shadow_step
    calls = []

    def flaky_step(state, obs, cfg):
        calls.append(1)
        if len(calls) == fail_tick:
            raise BadStr("step boom")
        real_step(state, obs, cfg)

    monkeypatch.setattr(rm, "shadow_step", flaky_step)
    off, on = _core(BfmV1Config()), _core(BfmV1Config(relative_motion_shadow=True))
    for i, obs in enumerate(seq):
        tick = i + 1
        n_records = len(on._state["rms_buffer"])
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert a_on.tobytes() == a_off.tobytes(), f"tick {tick}"
        assert on.mode == off.mode, f"tick {tick}"
        if tick == fail_tick:
            assert len(on._state["rms_buffer"]) == n_records, "a record was appended on the failing tick"
    st = on._state
    assert st["rms_ok"] is False and st["rms_error"] == "BadStr"
    assert len(calls) == fail_tick, "the shadow is disabled after its first failure"
    assert len(st["rms_buffer"]) == fail_tick - 1
    assert all(r["shadow_ok"] is True and r["shadow_error"] is None for r in st["rms_buffer"])


# --- Gap H11: the shadow assigns nothing on the core or its config, even when it fails ---


class _AttrSpyConfig(BfmV1Config):
    """A config that logs the name of every attribute assigned on it, in order
    (the dataclass constructor's own field assignments come first)."""

    def __setattr__(self, name, value):
        self.__dict__.setdefault("attr_writes", []).append(name)
        super().__setattr__(name, value)


class _AttrSpyCore(_BfmV1Core):
    """A core that logs every attribute assignment made on it, in order. The live
    path assigns ``mode``; an assignment made by the shadow block -- ``event``, an
    extra ``mode`` that the live path overwrites later in the same act(), anything
    else -- shows up as a difference from the flag-off twin's log."""

    def __setattr__(self, name, value):
        self.__dict__.setdefault("attr_writes", []).append((name, value))
        super().__setattr__(name, value)


def _class_attr_names(cls) -> dict:
    """For ``cls`` and each of its bases except ``object``: the non-dunder names
    in that class's own dict. (Dunder entries are left out because CPython adds
    some on its own, lazily: ``__slotnames__`` the first time an instance is
    copied or pickled, ``__annotations__`` on first access.)"""
    return {
        klass: frozenset(name for name in vars(klass) if not (name.startswith("__") and name.endswith("__")))
        for klass in cls.__mro__ if klass is not object
    }


# As they are when this module is imported (collection), before any test has run an act().
_CORE_CLASS_ATTRS = _class_attr_names(_AttrSpyCore)
_CONFIG_CLASS_ATTRS = _class_attr_names(_AttrSpyConfig)


@pytest.mark.parametrize("kind", ["inner", "shadow_step", "import"])
def test_shadow_assigns_nothing_on_the_core_or_its_config_even_when_it_fails(monkeypatch, kind):
    """Gap H11: over healthy ticks, one failing tick and the ticks after it, every attribute assignment on the core (names in order, each mode value) and on its config is exactly the flag-off twin's -- no event channel, no extra mode write, no config write-back; nor does an attribute appear on either object around __setattr__, or on one of their classes."""
    seq = _scenarios(40)["fine_track"]
    fail_index = 30
    cfg_off, cfg_on = _AttrSpyConfig(), _AttrSpyConfig(relative_motion_shadow=True)
    n_built = len(cfg_on.attr_writes)  # assignments made while the config was being constructed
    assert n_built == len(cfg_off.attr_writes) >= len(dataclasses.fields(BfmV1Config)), "vacuous: the config spy did not see the constructor"
    fields_on = dataclasses.asdict(cfg_on)
    off, on = _AttrSpyCore(cfg_off), _AttrSpyCore(cfg_on)
    off.reset(0, None)
    on.reset(0, None)
    for i, obs in enumerate(seq):
        if i == fail_index:
            armed = _install_agent_failure(monkeypatch, kind)
            armed["on"] = True
        a_off, a_on = off.act(obs.copy()), on.act(obs.copy())
        assert a_on.tobytes() == a_off.tobytes(), f"tick {i + 1}"
    st = on._state
    assert st["rms_ok"] is False and st["rms_error"], "the failing tick did not fail"
    assert sum(1 for r in st["rms_buffer"] if r["shadow_ok"] is True) == fail_index
    names_off = [name for name, _value in off.attr_writes]
    names_on = [name for name, _value in on.attr_writes]
    assert names_off.count("mode") >= len(seq), "vacuous: the core spy did not see the live mode writes"
    assert names_on == names_off
    modes_off = [value for name, value in off.attr_writes if name == "mode"]
    modes_on = [value for name, value in on.attr_writes if name == "mode"]
    assert modes_on == modes_off
    assert set(vars(on)) == set(vars(off)) and set(vars(cfg_on)) == set(vars(cfg_off))  # nor one slipped in around __setattr__
    assert _class_attr_names(_AttrSpyCore) == _CORE_CLASS_ATTRS  # nor one put on a class: the core's, the config's, or a base of either
    assert _class_attr_names(_AttrSpyConfig) == _CONFIG_CLASS_ATTRS
    assert hasattr(on, "event") == hasattr(off, "event") and _tick_event(on) == _tick_event(off)
    assert cfg_on.attr_writes[n_built:] == cfg_off.attr_writes[n_built:]
    assert dataclasses.asdict(cfg_on) == fields_on


def test_class_attr_names_sees_a_new_class_attribute_but_not_a_dunder_entry():
    """Gap H11: the class-dict snapshot H11 relies on changes when a plain attribute is put on the class or on one of its bases, and does not change for a dunder entry (the kind CPython adds by itself)."""

    class Base:
        kept = 1

    class Derived(Base):
        pass

    before = _class_attr_names(Derived)
    assert before == {Derived: frozenset(), Base: frozenset({"kept"})}
    Derived.__slotnames__ = []  # what copy/pickle of an instance would leave behind
    Base.__annotations__ = {}
    assert _class_attr_names(Derived) == before
    Base.probe = 1
    assert _class_attr_names(Derived) == {Derived: frozenset(), Base: frozenset({"kept", "probe"})}
    del Base.probe
    Derived.probe = 1
    assert _class_attr_names(Derived) == {Derived: frozenset({"probe"}), Base: frozenset({"kept"})}


# --- Gap H12: the shadow reads no clock and draws no random number ------------------

_CLOCKS = (
    "time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns",
    "process_time", "process_time_ns", "thread_time", "thread_time_ns",
)


def _count_clock_calls(mp) -> dict:
    """Wrap the clock functions of the ``time`` module named in _CLOCKS so that
    each call that looks the function up on the module is counted (in
    ``counter['n']``) and then answered by the real function. A clock bound to
    another name before this runs is not seen here; G10 and G11 in
    test_relative_motion.py look for those by name."""
    counter = {"n": 0}

    def counted(original):
        def wrapper(*args, **kwargs):
            counter["n"] += 1
            return original(*args, **kwargs)

        return wrapper

    for name in _CLOCKS:
        mp.setattr(time, name, counted(getattr(time, name)))
    return counter


def _global_rng_fingerprints():
    """Comparable snapshots of the two global generators: (random, numpy.random)."""
    kind, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
    return random.getstate(), (kind, keys.tobytes(), pos, has_gauss, cached_gaussian)


@pytest.mark.parametrize("kind", ["inner", "shadow_step", "import"])
def test_shadow_reads_no_clock_and_draws_no_random_number(monkeypatch, kind):
    """Gap H12: with the shadow on -- reset(), 55 healthy ticks and one failing tick -- the core makes exactly the time-module clock calls of the flag-off twin and leaves both global random generators where the twin leaves them."""
    seq = _scenarios(70)["fine_track"]
    warmup, healthy, failing = seq[:5], seq[5:60], seq[60]
    assert len(healthy) >= 50, "vacuous: fewer than 50 healthy ticks"
    off, on = _core(BfmV1Config()), _core(BfmV1Config(relative_motion_shadow=True))
    for obs in warmup:  # lazy imports and first-call caches are done before the counting starts
        off.act(obs.copy())
        on.act(obs.copy())
    clock_calls, rng_after = {}, {}
    saved_py, saved_np = random.getstate(), np.random.get_state()
    try:
        with monkeypatch.context() as mp:
            counter = _count_clock_calls(mp)
            for name, core in (("off", off), ("on", on)):
                random.seed(20261005)
                np.random.seed(20261005)
                start = counter["n"]
                core.reset(0, None)  # inside the window: the shadow state is created here, its first tick is the first act() below
                for obs in healthy:
                    core.act(obs.copy())
                if name == "on":
                    armed = _install_agent_failure(mp, kind)
                    armed["on"] = True
                core.act(failing.copy())
                clock_calls[name] = counter["n"] - start
                rng_after[name] = _global_rng_fingerprints()
            start = counter["n"]
            for name in _CLOCKS:  # positive controls: every wrapped clock is counted, both fingerprints see a draw
                getattr(time, name)()
            control_clock_calls = counter["n"] - start
            random.random()
            np.random.random()
            rng_control = _global_rng_fingerprints()
    finally:
        random.setstate(saved_py)
        np.random.set_state(saved_np)
    st = on._state
    assert st["rms_ok"] is False, "the failing tick did not fail"
    assert sum(1 for r in st["rms_buffer"] if r["shadow_ok"] is True) == len(healthy)
    assert control_clock_calls == len(_CLOCKS), "the counter does not see every clock in _CLOCKS"
    assert rng_control[0] != rng_after["on"][0], "the fingerprint does not see random.random()"
    assert rng_control[1] != rng_after["on"][1], "the fingerprint does not see np.random.random()"
    assert clock_calls["on"] == clock_calls["off"], clock_calls
    assert rng_after["on"] == rng_after["off"], "the shadow drew from a global random generator"


# --- Gap H13: act() never swaps the buffer list reset() created ----------------------


@pytest.mark.parametrize("kind", ["inner", "shadow_step", "import"])
def test_buffer_list_from_reset_is_still_the_buffer_after_every_act(monkeypatch, kind):
    """Gap H13: the list reset() put under rms_buffer is that same object after every act() -- healthy ticks, the failing tick and the ticks after it (G9 in test_relative_motion.py checks the same for shadow_step called directly)."""
    seq = _scenarios(16)["fine_track"]
    fail_index = 10
    core = _core(BfmV1Config(relative_motion_shadow=True))
    buf = core._state["rms_buffer"]
    assert buf == []
    for i, obs in enumerate(seq):
        if i == fail_index:
            armed = _install_agent_failure(monkeypatch, kind)
            armed["on"] = True
        core.act(obs.copy())
        assert core._state["rms_buffer"] is buf, f"tick {i + 1}"
    assert core._state["rms_ok"] is False, "the failing tick did not fail"
    assert sum(1 for r in buf if r["shadow_ok"] is True) == fail_index
