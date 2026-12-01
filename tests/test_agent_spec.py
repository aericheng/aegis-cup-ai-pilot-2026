"""arena/agent_spec.py and player_bfm.py --agent-spec."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from arena.agent_spec import NAMED_SPECS, build_light_agent, expand_named_spec, parse_agent_spec
from arena.agents.bfm_v1 import BfmV1Agent

_ROOT = Path(__file__).resolve().parent.parent
V1_BASE_0925 = (
    "bfm_v1:merge_break_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500,"
    "merge_break_warning_s=6.0,merge_break_safety_radius_m=150"
)


def _load_player():
    spec = importlib.util.spec_from_file_location("player_bfm_under_test", _ROOT / "player" / "player_bfm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_and_build_v1_base_applies_every_override():
    name, overrides = parse_agent_spec(V1_BASE_0925)
    assert name == "bfm_v1" and len(overrides) == 6
    agent = build_light_agent(V1_BASE_0925)
    assert isinstance(agent, BfmV1Agent)
    cfg = agent._core.cfg
    assert cfg.merge_break_v1 is True
    assert cfg.elev_g_kp == 0.3
    assert cfg.alt_no_dive_m == 1800.0 and cfg.alt_hard_climb_m == 1500.0
    assert cfg.merge_break_warning_s == 6.0 and cfg.merge_break_safety_radius_m == 150.0


def test_unknown_field_and_unknown_agent_raise():
    with pytest.raises(ValueError, match="no_such_field"):
        build_light_agent("bfm_v1:no_such_field=1")
    with pytest.raises(ValueError, match="official_sac"):
        build_light_agent("official_sac")


def test_unknown_agent_error_lists_named_presets():
    with pytest.raises(ValueError, match="named presets.*V1_BASE_0929b"):
        build_light_agent("nope")


def test_named_preset_expands_to_its_full_spec_string():
    assert expand_named_spec("V1_BASE_0929b") == NAMED_SPECS["V1_BASE_0929b"]
    assert parse_agent_spec("V1_BASE_0929b") == parse_agent_spec(NAMED_SPECS["V1_BASE_0929b"])
    # Non-preset names/specs pass through unchanged.
    assert expand_named_spec("bfm_v1:elev_g_kp=0.5") == "bfm_v1:elev_g_kp=0.5"
    assert expand_named_spec("bfm_v0") == "bfm_v0"


def test_named_preset_agent_matches_full_spec_string_agent_bit_for_bit():
    preset_agent = build_light_agent("V1_BASE_0929b")
    full_agent = build_light_agent(NAMED_SPECS["V1_BASE_0929b"])
    cfg = preset_agent._core.cfg
    assert cfg.merge_break_v1 is True and cfg.merge_lag_v1 is True and cfg.g_loop_v3 is True
    assert cfg.elev_g_kp == 0.3
    assert cfg.alt_no_dive_m == 1800.0 and cfg.alt_hard_climb_m == 1500.0
    assert cfg.merge_break_warning_s == 6.0 and cfg.merge_break_safety_radius_m == 150.0
    for field in ("g_loop_v1", "g_loop_v2", "far_throttle_v1", "coarse_lead_v1", "use_rudder"):
        assert getattr(cfg, field) is False

    obs = np.zeros(26)
    obs[0], obs[1], obs[2] = 23.0, 121.0, 15000.0
    obs[6], obs[12], obs[13], obs[14] = 570.0, 570.0, 570.0, 1.0
    obs[20], obs[21], obs[22] = 23.01, 121.01, 15500.0
    preset_agent.reset(0, None)
    full_agent.reset(0, None)
    assert np.array_equal(preset_agent.act(obs), full_agent.act(obs))


def test_player_agent_spec_builds_overridden_agent_and_plain_agent_still_works():
    player = _load_player()
    args = player.parse_args(["--agent-spec", V1_BASE_0925])
    agent = player.build_light_agent(args.agent_spec)
    assert agent._core.cfg.elev_g_kp == 0.3
    plain = player.parse_args(["--agent", "bfm_v1"])
    assert plain.agent_spec is None and plain.agent == "bfm_v1"


def test_player_agent_spec_named_preset_parses_and_builds():
    player = _load_player()
    args = player.parse_args(["--agent-spec", "V1_BASE_0929b"])
    assert args.agent_spec == "V1_BASE_0929b"
    agent = player.build_light_agent(args.agent_spec)
    assert agent._core.cfg.g_loop_v3 is True and agent._core.cfg.merge_break_v1 is True


def test_spec_agent_acts_like_same_config_built_directly():
    from arena.agents.bfm_v1 import BfmV1Config

    a = build_light_agent("bfm_v1:elev_g_kp=0.3")
    b = BfmV1Agent(cfg=BfmV1Config(elev_g_kp=0.3))
    obs = np.zeros(26)
    obs[0], obs[1], obs[2] = 23.0, 121.0, 15000.0
    obs[6], obs[12], obs[13], obs[14] = 570.0, 570.0, 570.0, 1.0
    obs[20], obs[21], obs[22] = 23.01, 121.01, 15500.0
    a.reset(0, None)
    b.reset(0, None)
    assert np.array_equal(a.act(obs), b.act(obs))


def test_tick_mode_label_safety_wins_over_inner_mode():
    from arena.mode_label import _tick_mode

    class Fake:
        mode = "coarse+merge_lag_v1"
        stats = {"ground": 1, "g_limit": 3, "speed_floor": 0}

    assert _tick_mode(Fake(), {"ground": 1, "g_limit": 2, "speed_floor": 0}) == "safety:g_limit"
    assert _tick_mode(Fake(), dict(Fake.stats)) == "coarse+merge_lag_v1"
    assert _tick_mode(object(), None) == ""


def test_player_csv_header_has_mode_column():
    src = (_ROOT / "player" / "player_bfm.py").read_text(encoding="utf-8")
    assert '["aileron", "elevator", "rudder", "throttle", "mode"]' in src


def test_player_refuses_to_start_without_explicit_agent():
    # Review 2026-10-03 P0-2: no silent fallback to bfm_v0 on match day.
    player = _load_player()
    with pytest.raises(SystemExit) as exc:
        player.parse_args(["--host-ip", "192.168.1.10"])
    assert exc.value.code == 2
