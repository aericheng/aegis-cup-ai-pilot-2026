"""Q21 / Q22 (LINE 2026-10-05): the match host keeps the fuel tanks full and starts with the gear up."""
from __future__ import annotations

import numpy as np
import pytest

from arena.config import ArenaConfig
from arena.sim import FULL_TANK_LBS, GEAR_UP_WRITES, TANK_CONTENTS_PROPS, DualSim

GEAR_PROPS = [prop for prop, _ in GEAR_UP_WRITES]
ACTION = np.array([0.0, 0.0, 0.0, 0.8])  # stick centred, throttle 0.8, both aircraft


def _fdms(sim):
    return (sim.fdm_a.fdm, sim.fdm_b.fdm)


def _run(sim, n_ticks):
    for _ in range(n_ticks):
        sim.step(ACTION, ACTION)


def test_default_start_has_the_gear_up_and_it_stays_up():
    sim = DualSim(ArenaConfig())
    sim.reset(0)
    for fdm in _fdms(sim):
        assert [fdm[p] for p in GEAR_PROPS] == [0.0] * 5
    _run(sim, 600)
    for fdm in _fdms(sim):
        assert [fdm[p] for p in GEAR_PROPS] == [0.0] * 5
        assert fdm["aero/coefficient/CDgear"] == 0.0


def test_default_fuel_is_full_from_the_first_step_on():
    sim = DualSim(ArenaConfig())
    sim.reset(0)
    for n_ticks in (1, 599):
        _run(sim, n_ticks)
        for fdm in _fdms(sim):
            # written back to capacity before each run(); one tick of burn is far below 1 lb
            assert [fdm[p] for p in TANK_CONTENTS_PROPS] == pytest.approx(FULL_TANK_LBS, abs=1.0)
            assert fdm["inertia/weight-lbs"] == pytest.approx(30584.0, abs=1.0)


def test_legacy_modes_give_the_aircraft_of_every_run_before_2026_10_05():
    sim = DualSim(ArenaConfig(fuel_mode="legacy_fdm", gear_mode="legacy_fdm"))
    sim.reset(0)
    for fdm in _fdms(sim):
        assert [fdm[p] for p in GEAR_PROPS] == [1.0] * 5
        assert fdm["propulsion/total-fuel-lbs"] == pytest.approx(3000.0, abs=5.0)
        assert fdm["inertia/weight-lbs"] == pytest.approx(20630.0, abs=5.0)
    _run(sim, 600)
    for fdm in _fdms(sim):
        assert [fdm[p] for p in GEAR_PROPS] == [1.0] * 5
        assert fdm["aero/coefficient/CDgear"] > 0.0
        # propulsion/refuel = 1 tops the tanks up gradually, ~98 lb/s minus the burn
        assert 3800.0 < fdm["propulsion/total-fuel-lbs"] < 4100.0


@pytest.mark.parametrize("fuel_mode, gear_mode", [("host_full", "legacy_fdm"), ("legacy_fdm", "host_up")])
def test_the_two_modes_are_independent(fuel_mode, gear_mode):
    sim = DualSim(ArenaConfig(fuel_mode=fuel_mode, gear_mode=gear_mode))
    sim.reset(0)
    _run(sim, 1)
    for fdm in _fdms(sim):
        assert (fdm["gear/gear-pos-norm"] == 0.0) == (gear_mode == "host_up")
        # tank 2 is an external tank: empty at the start unless the lock fills it
        assert (fdm["propulsion/tank[2]/contents-lbs"] > 2900.0) == (fuel_mode == "host_full")


def test_gear_up_removes_more_than_half_of_the_drag_at_the_start_speed():
    drag_lbs = {}
    for gear_mode in ("legacy_fdm", "host_up"):
        sim = DualSim(ArenaConfig(fuel_mode="legacy_fdm", gear_mode=gear_mode))
        sim.reset(0)
        _run(sim, 1)
        drag_lbs[gear_mode] = abs(sim.fdm_a.fdm["forces/fwx-aero-lbs"])
    assert 0.0 < drag_lbs["host_up"] < 0.5 * drag_lbs["legacy_fdm"]


@pytest.mark.parametrize("field", ["fuel_mode", "gear_mode"])
def test_unknown_mode_is_refused_at_reset(field):
    sim = DualSim(ArenaConfig(**{field: "typo"}))
    with pytest.raises(ValueError, match=f"unknown {field}"):
        sim.reset(0)


def test_fuel_mode_is_fixed_at_reset_for_the_round():
    cfg = ArenaConfig(fuel_mode="legacy_fdm")
    sim = DualSim(cfg)
    sim.reset(0)
    cfg.fuel_mode = "host_full"  # too late for this round
    _run(sim, 1)
    assert sim.fdm_a.fdm["propulsion/tank[2]/contents-lbs"] < 10.0
    sim.reset(0)
    _run(sim, 1)
    assert sim.fdm_a.fdm["propulsion/tank[2]/contents-lbs"] == pytest.approx(2991.0, abs=1.0)
