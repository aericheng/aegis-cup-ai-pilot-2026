"""Test-only helpers (placements, constant-stick agent)."""
from __future__ import annotations

import numpy as np

from arena import geometry as geo
from arena.agents.base import Agent, InitInfo


def plan(lat, lon, alt_ft, psi_deg, cfg):
    import arena.sim as sim_mod

    return sim_mod.InitPlan(lat, lon, alt_ft, psi_deg, sim_mod._neutral_ic_speed_kts(cfg, alt_ft))


def offset(lat, lon, bearing_deg, dist_m):
    return geo.offset_latlon_deg(lat, lon, bearing_deg=bearing_deg, dist_m=dist_m)


LAT0, LON0 = 25.328313, 121.216911


class ConstAgent(Agent):
    """Holds one raw command (aileron, elevator, rudder, throttle) forever."""

    def __init__(self, cmd=(0.0, 0.0, 0.0, 0.7)) -> None:
        self.cmd = np.asarray(cmd, dtype=np.float64)

    def reset(self, side: int, init: InitInfo) -> None:
        pass

    def act(self, obs):
        return self.cmd.copy()
