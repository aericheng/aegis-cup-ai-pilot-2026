# -*- coding: utf-8 -*-
"""Diverse evaluation opponent pool (docs/opponent-pool.md).

Covers the three opponent classes added for V1_BASE_0929b's eval matrix:

- Class A (existing agents re-wrapped): ``V1_BASE_0929b`` self-play,
  ``bfm_v0``, ``official_sac``, ``safe_official_sac`` already work via
  ``--opponents``/``tools/compare_agents.build_agent`` -- this file only
  adds coverage for the *new* Class-A entries, the RL-tracking named
  presets (``rl_v1``/``rl_v2``/``rl_v3``, arena/agent_spec.py
  ``NAMED_SPECS``).
- Class B: ``host_p2`` (arena/agents/host_p2.py), a reproduction of the
  official host's built-in Player2.
- Class C: the 11 scripted target profiles in arena/agents/targets.py
  (``PRESETS``).

Loaded via ``importlib.util`` for ``tools/compare_agents.py``, same
technique ``tests/test_compare_agents.py`` / ``tests/test_eval_gate_cli.py``
use (``tools/`` has no ``__init__.py``).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import List

import numpy as np
import pytest

from arena.agent_spec import NAMED_SPECS, expand_named_spec
from arena.agents.base import InitInfo
from arena.agents.host_p2 import HostP2Agent, HostP2Config
from arena.agents.safety import SafetyWrapper
from arena.agents.straight import StraightAgent
from arena.agents.targets import PRESETS, TargetAgent, build_target_agent
from arena.config import ArenaConfig
from arena.geometry import FT2M
from arena.match import run_round
from arena.sim import DualSim

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_compare_agents():
    spec = importlib.util.spec_from_file_location("compare_agents", _PROJECT_ROOT / "tools" / "compare_agents.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


compare_agents = _load_compare_agents()

CLASS_C_NAMES: List[str] = sorted(PRESETS)
RL_NAMES: List[str] = ["rl_v1", "rl_v2", "rl_v3"]
ALL_NEW_LIGHT_NAMES: List[str] = CLASS_C_NAMES + ["host_p2"]

FPS_PER_KT = 1.68781
_CRASH_ALT_FT = ArenaConfig().crash_alt_m / FT2M


def _init_info(alt_ft=12000.0, speed_kts=481.9, sim_hz=60) -> InitInfo:
    return InitInfo(lat_deg=25.33, lon_deg=121.20, alt_ft=alt_ft, psi_deg=90.0, speed_kts=speed_kts, sim_hz=sim_hz)


# --------------------------------------------------------------------------
# Registration: every new opponent is reachable by name through the same
# resolver eval_gate.py / compare_agents.py use for --opponents / --candidate.
# --------------------------------------------------------------------------


def test_class_b_and_c_names_registered_in_compare_agents():
    for name in ALL_NEW_LIGHT_NAMES:
        assert name in compare_agents.AGENT_BUILDERS, name


def test_class_a_rl_named_presets_registered_and_point_at_real_checkpoints():
    for name in RL_NAMES:
        assert name in NAMED_SPECS, name
        expanded = expand_named_spec(name)
        assert expanded.startswith("bfm_v1:")
        assert "rl_tracking=True" in expanded
        model_field = next(part for part in expanded.split(",") if part.startswith("rl_model="))
        model_path = model_field.split("=", 1)[1]
        assert (_PROJECT_ROOT / model_path).is_file(), f"{name}: checkpoint missing at {model_path}"


def test_pre_existing_class_a_names_still_resolve():
    # Not newly added by this task, but part of the "三類都可用 --opponents
    # 名字呼叫" acceptance bar -- confirm they still resolve.
    for name in ("bfm_v0", "official_sac", "safe_official_sac"):
        assert name in compare_agents.AGENT_BUILDERS, name
    assert "V1_BASE_0929b" in NAMED_SPECS


def test_every_new_opponent_builds_and_is_safety_wrapped():
    for name in ALL_NEW_LIGHT_NAMES:
        agent = compare_agents.build_agent(name)
        assert isinstance(agent, SafetyWrapper), name


# --------------------------------------------------------------------------
# Class C: act() must never depend on obs[20:26] (enemy fields).
# --------------------------------------------------------------------------


def _random_own_obs(rng: np.random.Generator) -> np.ndarray:
    obs = np.zeros(26, dtype=np.float64)
    obs[0] = 25.33 + rng.normal(0, 1e-3)
    obs[1] = 121.20 + rng.normal(0, 1e-3)
    obs[2] = 12000.0 + rng.normal(0, 500.0)       # own_alt_ft
    obs[3] = rng.uniform(-80.0, 80.0)              # own_roll_deg
    obs[4] = rng.uniform(-20.0, 20.0)              # own_pitch_deg
    obs[5] = rng.uniform(0.0, 360.0)               # own_yaw_deg
    obs[8] = rng.normal(0.0, 20.0)                 # own_vd_fps
    obs[9] = rng.normal(0.0, 0.2)                  # own_p_radps
    obs[10] = rng.normal(0.0, 0.2)                 # own_q_radps
    obs[12] = (340.0 + rng.normal(0, 20.0)) * FPS_PER_KT  # own_vc_fps
    obs[13] = obs[12] * 1.1                        # own_vt_fps
    obs[14] = rng.uniform(0.5, 3.0)                # own_g_acc
    return obs


@pytest.mark.parametrize("name", CLASS_C_NAMES)
def test_class_c_ignores_enemy_obs(name):
    """``act()`` output must be bit-identical whether obs[20:26] (enemy
    lat/lon/alt/vn/ve/vd) is zero or fresh random noise every tick -- the
    mechanical proof that these are reaction-free scripted profiles."""
    rng_own = np.random.default_rng(0)
    rng_enemy = np.random.default_rng(1)

    agent_a = build_target_agent(name)
    agent_b = build_target_agent(name)
    agent_a.reset(0, _init_info())
    agent_b.reset(0, _init_info())

    for _ in range(90):
        own = _random_own_obs(rng_own)
        obs_zero_enemy = own.copy()
        obs_noisy_enemy = own.copy()
        obs_noisy_enemy[20:26] = rng_enemy.normal(0, 1e6, size=6)  # huge, nonsensical enemy state

        action_zero = agent_a.act(obs_zero_enemy)
        action_noisy = agent_b.act(obs_noisy_enemy)
        assert np.array_equal(action_zero, action_noisy), (name, action_zero, action_noisy)


def test_class_c_preset_agent_matches_building_from_dataclass_directly():
    # Sanity on build_target_agent itself (not just the enemy-obs property).
    agent = build_target_agent("weave_p8")
    assert isinstance(agent, TargetAgent)
    assert agent.cfg is PRESETS["weave_p8"] or agent.cfg == PRESETS["weave_p8"]
    with pytest.raises(ValueError, match="unknown target profile"):
        build_target_agent("not_a_real_profile")


# --------------------------------------------------------------------------
# Construction + one short round, every new opponent (acceptance: "能建構、
# 跑一局短回合不崩").
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_NEW_LIGHT_NAMES)
def test_construct_and_run_one_short_round(name):
    cfg = ArenaConfig(round_seconds=8.0)
    agent = compare_agents.build_agent(name)
    opponent = StraightAgent()
    result = run_round(cfg, agent, opponent, seed=0)
    assert result.reason != "collision"
    assert not np.isnan(result.scores["a"].s_total)
    assert not np.isnan(result.scores["b"].s_total)


@pytest.mark.parametrize("name", RL_NAMES)
def test_rl_named_preset_constructs_and_runs_one_short_round(name):
    from arena.agent_spec import build_light_agent

    cfg = ArenaConfig(round_seconds=6.0)
    agent = build_light_agent(name)
    opponent = StraightAgent()
    result = run_round(cfg, agent, opponent, seed=0)
    assert result.reason != "collision"


# --------------------------------------------------------------------------
# No ground strikes over a longer run (climb/dive spirals + the host_p2
# dive phase are the ones most likely to threaten this).
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["dive_spiral", "climb_spiral", "host_p2", "turn_r6g"])
def test_no_ground_strike_over_longer_run(name):
    acfg = ArenaConfig()
    agent = compare_agents.build_agent(name)
    opponent = StraightAgent()
    sim = DualSim(acfg)
    plan_a, plan_b = sim.reset(seed=0)
    agent.reset(0, InitInfo(plan_a.lat_deg, plan_a.lon_deg, plan_a.alt_ft, plan_a.psi_deg, plan_a.speed_kts, acfg.sim_hz))
    opponent.reset(1, InitInfo(plan_b.lat_deg, plan_b.lon_deg, plan_b.alt_ft, plan_b.psi_deg, plan_b.speed_kts, acfg.sim_hz))
    min_alt_ft = plan_a.alt_ft
    for _ in range(int(30 * acfg.sim_hz)):
        obs_a = sim.icd_obs("a")
        obs_b = sim.icd_obs("b")
        act_a = agent.act(obs_a)
        act_b = opponent.act(obs_b)
        sim.step(act_a, act_b)
        min_alt_ft = min(min_alt_ft, float(obs_a[2]))
    assert min_alt_ft > _CRASH_ALT_FT, f"{name}: min_alt_ft={min_alt_ft:.1f} <= crash floor {_CRASH_ALT_FT:.1f}"


# --------------------------------------------------------------------------
# turn_l2g / turn_r4g / turn_r6g: measured sustained G matches the nominal
# label to within +-0.5G (acceptance bar) on the aircraft the presets were
# tuned on -- 3,000 lb of fuel at the start, gear down (every run before
# 2026-10-05). On the match aircraft (ArenaConfig default since Q21/Q22:
# tanks locked full, 30,584 lb from the first step, gear up) the G loop
# still commands the label but the 4G presets settle near 3.5G and
# turn_r6g near 4.4G; that is pinned below as measured, not re-tuned.
# --------------------------------------------------------------------------


def _fly_turn_preset(name, seed, acfg):
    """30 s of ``name`` against a straight flyer: (mean G over 8-25 s, min altitude ft, max |G|)."""
    agent = compare_agents.build_agent(name)  # SafetyWrapper-wrapped, as in production
    opponent = StraightAgent()
    sim = DualSim(acfg)
    plan_a, plan_b = sim.reset(seed=seed)
    agent.reset(0, InitInfo(plan_a.lat_deg, plan_a.lon_deg, plan_a.alt_ft, plan_a.psi_deg, plan_a.speed_kts, acfg.sim_hz))
    opponent.reset(1, InitInfo(plan_b.lat_deg, plan_b.lon_deg, plan_b.alt_ft, plan_b.psi_deg, plan_b.speed_kts, acfg.sim_hz))

    seconds = 30
    hz = acfg.sim_hz
    g_samples = []
    min_alt_ft = plan_a.alt_ft
    max_abs_g = 0.0
    for i in range(int(seconds * hz)):
        obs_a = sim.icd_obs("a")
        obs_b = sim.icd_obs("b")
        act_a = agent.act(obs_a)
        act_b = opponent.act(obs_b)
        sim.step(act_a, act_b)
        min_alt_ft = min(min_alt_ft, float(obs_a[2]))
        max_abs_g = max(max_abs_g, abs(float(obs_a[14])))
        if 8 * hz <= i < 25 * hz:
            g_samples.append(float(obs_a[14]))

    return float(np.mean(g_samples)), min_alt_ft, max_abs_g


@pytest.mark.parametrize(
    "name,nominal_g",
    [("turn_l2g", 2.0), ("turn_r2g", 2.0), ("turn_l4g", 4.0), ("turn_r4g", 4.0), ("turn_r6g", 6.0)],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_turn_presets_hit_nominal_g_within_half_g(name, nominal_g, seed):
    acfg = ArenaConfig(fuel_mode="legacy_fdm", gear_mode="legacy_fdm")
    mean_g, min_alt_ft, max_abs_g = _fly_turn_preset(name, seed, acfg)
    assert abs(mean_g - nominal_g) <= 0.5, f"{name} seed={seed}: mean_g={mean_g:.2f} vs nominal {nominal_g}"
    assert min_alt_ft > _CRASH_ALT_FT, f"{name} seed={seed}: min_alt_ft={min_alt_ft:.1f}"
    assert max_abs_g <= 9.0, f"{name} seed={seed}: max_abs_g={max_abs_g:.2f} exceeds the 9G hard cap"


@pytest.mark.parametrize(
    "name,measured_g",
    [("turn_l2g", 1.9), ("turn_r2g", 1.9), ("turn_l4g", 3.5), ("turn_r4g", 3.5), ("turn_r6g", 4.4)],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_turn_presets_on_the_match_aircraft_settle_below_the_4g_and_6g_labels(name, measured_g, seed):
    mean_g, min_alt_ft, max_abs_g = _fly_turn_preset(name, seed, ArenaConfig())
    assert abs(mean_g - measured_g) <= 0.25, f"{name} seed={seed}: mean_g={mean_g:.2f} vs measured {measured_g}"
    assert min_alt_ft > _CRASH_ALT_FT, f"{name} seed={seed}: min_alt_ft={min_alt_ft:.1f}"
    assert max_abs_g <= 9.0, f"{name} seed={seed}: max_abs_g={max_abs_g:.2f} exceeds the 9G hard cap"


# --------------------------------------------------------------------------
# eval_gate's existing "self" opponent + V1_BASE_0929b (Class A, already
# wired -- this is a confirmation, not new plumbing).
# --------------------------------------------------------------------------


def test_eval_gate_self_opponent_with_v1_base_0929b(tmp_path):
    eval_gate_spec = importlib.util.spec_from_file_location("eval_gate_under_test", _PROJECT_ROOT / "tools" / "eval_gate.py")
    eval_gate = importlib.util.module_from_spec(eval_gate_spec)
    eval_gate_spec.loader.exec_module(eval_gate)

    report = eval_gate.run_eval(
        candidate_spec="V1_BASE_0929b",
        baseline_spec="bfm_v0",
        rounds=1,
        seed=0,
        score_preset=None,
        out_dir=tmp_path,
        quick=True,
        opponents=("self",),
        distances_ft=(6000.0,),
    )
    assert report["meta"]["opponents"] == ["self"]
