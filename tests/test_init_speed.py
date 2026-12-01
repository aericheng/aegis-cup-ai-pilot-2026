"""Q19 (LINE 2026-10-04): match host starts both aircraft at CAS 340 kt."""
from __future__ import annotations

import pytest

from arena.config import ArenaConfig
from arena.sim import DualSim, _cas_kts_to_tas_mps


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_neutral_start_is_cas_340_at_planned_altitude(seed):
    sim = DualSim(ArenaConfig())
    sim.reset(seed)
    for fdm in (sim.fdm_a, sim.fdm_b):
        assert abs(fdm.fdm["velocities/vc-kts"] - 340.0) < 0.5


def test_legacy_mode_reproduces_pre_fix_start():
    sim = DualSim(ArenaConfig(init_speed_mode="legacy_fdm"))
    sim.reset(0)
    assert abs(sim.fdm_a.fdm["velocities/vt-fps"] - 477.3) < 0.5


def test_isa_conversion_matches_public_host_sample():
    # runs/official-host/2026-09-29-v1base0929b player CSV row 1:
    # alt 15657 ft, obs[12] vc 573.7 ft/s (340 kt), obs[13] vt 713.7 ft/s.
    assert abs(_cas_kts_to_tas_mps(340.0, 15657.0) - 713.7 * 0.3048) < 0.2
