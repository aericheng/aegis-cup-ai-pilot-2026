"""RamGuardWrapper (arena/agents/ram_guard.py): minimum-range / anti-collision
outer rule, registered as safe_korea_gylee{20k,46k}_rg."""
import subprocess
import sys

import numpy as np
import pytest

from arena import geometry as geo
from arena.agent_spec import build_light_agent
from arena.agents.base import Agent, InitInfo
from arena.agents.directions import ELEVATOR_PULL_SIGN
try:
    from arena.agents.korea_ppo import KoreaPPOAgent
except ModuleNotFoundError:  # third-party adapter is not distributed (see NOTICE.md)
    KoreaPPOAgent = None
from arena.agents.ram_guard import RamGuardConfig, RamGuardWrapper, range_and_closure
from arena.agents.safety import SafetyWrapper
from arena.paths import PROJECT_ROOT

INIT = InitInfo(lat_deg=0.0, lon_deg=0.0, alt_ft=0.0, psi_deg=0.0, speed_kts=0.0, sim_hz=60)
INNER_ACTION = np.array([0.3, -0.2, 0.1, 0.8])
LAT0, LON0, ALT_FT = 25.0, 121.0, 20000.0
FPS_PER_MPS = 1.0 / geo.FT2M


class _Const(Agent):
    mode = "inner_mode"

    def __init__(self):
        self.resets = 0

    def reset(self, side, init):
        self.resets += 1

    def act(self, obs):
        return INNER_ACTION.copy()


def make_obs(range_m, own_mps=250.0, enemy_mps=150.0, enemy_up_m=0.0, p_radps=0.2):
    """Own flies north level at ``own_mps``; enemy ``range_m`` ahead (north)
    and ``enemy_up_m`` above, also flying north at ``enemy_mps``."""
    lat, lon = geo.offset_latlon_deg(LAT0, LON0, 0.0, range_m)
    obs = np.zeros(26)
    obs[0], obs[1], obs[2] = LAT0, LON0, ALT_FT
    obs[6] = own_mps * FPS_PER_MPS
    obs[9] = p_radps
    obs[20], obs[21], obs[22] = lat, lon, ALT_FT + enemy_up_m * FPS_PER_MPS
    obs[23] = enemy_mps * FPS_PER_MPS
    return obs


def make_guard(**kw):
    g = RamGuardWrapper(_Const(), RamGuardConfig(**kw))
    g.reset(0, INIT)
    return g


def test_closure_and_range_from_velocities():
    rng, closure, _ = range_and_closure(make_obs(300.0, own_mps=250.0, enemy_mps=150.0))
    assert abs(rng - 300.0) < 0.5 and abs(closure - 100.0) < 0.1
    _, closure, _ = range_and_closure(make_obs(300.0, own_mps=150.0, enemy_mps=250.0))
    assert abs(closure + 100.0) < 0.1


def test_inactive_output_is_bitwise_inner():
    g = make_guard()
    cases = [
        make_obs(1500.0),                              # far and closing
        make_obs(200.0, own_mps=150.0, enemy_mps=250.0),  # near but opening
        make_obs(200.0, own_mps=160.0, enemy_mps=150.0),  # near, closure 10 < min_closure
        make_obs(300.0),                               # closing, but outside trigger range
    ]
    for obs in cases:
        out = g.act(obs)
        assert out.tobytes() == INNER_ACTION.tobytes()
        assert g.mode == "inner_mode"
    assert g.stats == {"ram_guard": 0, "ram_guard_events": 0}


def test_active_forces_idle_throttle_and_counts():
    g = make_guard()
    out = g.act(make_obs(200.0))            # d < 260, closure 100 m/s
    assert out[3] == 0.0
    assert g.mode == "ram_guard"
    assert g.stats == {"ram_guard": 1, "ram_guard_events": 1}
    g.act(make_obs(190.0))
    assert g.stats == {"ram_guard": 2, "ram_guard_events": 1}
    # aileron is roll-rate damping, rudder untouched
    assert out[0] == -g.cfg.roll_damp * 0.2 and out[2] == INNER_ACTION[2]


def test_elevator_direction_follows_enemy_side_of_nose_plane():
    below = make_guard(hold_range_m=260.0)
    out = below.act(make_obs(200.0, enemy_up_m=-30.0))  # enemy below nose plane -> pull
    assert np.sign(out[1]) == np.sign(ELEVATOR_PULL_SIGN)
    above = make_guard(hold_range_m=260.0)
    out = above.act(make_obs(200.0, enemy_up_m=+30.0))  # enemy above -> push
    assert np.sign(out[1]) == -np.sign(ELEVATOR_PULL_SIGN)
    assert abs(out[1]) == above.cfg.avoid_elevator


def test_hysteresis_holds_until_release_range_or_opening():
    g = make_guard()
    g.act(make_obs(250.0))
    assert g.mode == "ram_guard"
    for d in (300.0, 400.0, 449.0):        # above trigger, below release: stays active
        out = g.act(make_obs(d))
        assert g.mode == "ram_guard" and out[3] == 0.0, d
    out = g.act(make_obs(451.0))           # past release range: back to inner, bitwise
    assert g.mode == "inner_mode" and out.tobytes() == INNER_ACTION.tobytes()
    out = g.act(make_obs(300.0))           # between radii after release: stays released
    assert g.mode == "inner_mode" and out.tobytes() == INNER_ACTION.tobytes()
    assert g.stats["ram_guard_events"] == 1

    g.act(make_obs(250.0))                 # re-trigger, then opening range releases
    assert g.mode == "ram_guard" and g.stats["ram_guard_events"] == 2
    out = g.act(make_obs(260.0, own_mps=150.0, enemy_mps=250.0))
    assert g.mode == "inner_mode" and out.tobytes() == INNER_ACTION.tobytes()


def test_reset_clears_state_and_resets_inner():
    g = make_guard()
    g.act(make_obs(200.0))
    g.reset(1, INIT)
    assert g.mode == "inner_mode" and g.stats == {"ram_guard": 0, "ram_guard_events": 0}
    assert g.inner.resets == 2


_needs_third_party_model = pytest.mark.skipif(
    KoreaPPOAgent is None or not (PROJECT_ROOT / "models" / "opponents" / "korea" / "gylee_20k.npz").is_file(),
    reason="needs a third-party model that is not distributed with this repository; see NOTICE.md",
)


@_needs_third_party_model
def test_registry_builds_wrapped_agent():
    for model in ("gylee20k", "gylee46k"):
        agent = build_light_agent(f"safe_korea_{model}_rg")
        assert isinstance(agent, SafetyWrapper)
        assert isinstance(agent.inner, RamGuardWrapper)
        assert isinstance(agent.inner.inner, KoreaPPOAgent) and agent.inner.inner.cfg.model == model
    tuned = build_light_agent("safe_korea_gylee20k_rg:avoid_elevator=0.5,look_ahead_s=8.0")
    assert tuned.inner.cfg.avoid_elevator == 0.5 and tuned.cfg.look_ahead_s == 8.0


@_needs_third_party_model
def test_building_rg_agent_does_not_import_torch():
    code = (
        "import sys; from arena.agent_spec import build_light_agent; "
        "build_light_agent('safe_korea_gylee20k_rg'); "
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
