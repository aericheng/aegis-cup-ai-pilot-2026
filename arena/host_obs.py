"""The HOST's OBS packet vs the agent observation: the obs[14] sign.

This is protocol normalization at the interface boundary, not a change to
any control law.

- The official HOST from the 10/08 package sends obs[14] as the raw JSBSim
  ``accelerations/n-pilot-z-norm``: about -1 in level flight, more negative
  while pulling (measured bit-exact against a local JSBSim replay,
  docs/host-parity-runtime-2026-10-08.md §2).
- Everything behind the boundary uses one canonical convention,
  pull-positive (level about +1): arena (``arena/sim.py`` ``icd_obs``),
  bfm_v0/bfm_v1, SafetyWrapper, the tests and the RL weights. It is the
  convention the pre-10/08 HOST sent.

These two functions are the only place that converts between the two:
``player/player_bfm.py`` calls ``host_obs_to_agent_obs`` on every packet
it receives and hands only the result to the agent (its CSV and
``--dump-raw`` keep the HOST's values); ``arena/agents/udp_bridge.py``
calls ``agent_obs_to_host_obs`` before it sends arena's obs to a player
program, so it looks like the real HOST. ``tools/mock_host.py`` builds raw
values directly.
"""
from __future__ import annotations

import numpy as np

OBS_OWN_G_INDEX = 14  # own G, accelerations/n-pilot-z-norm (ICD order, arena/sim.py OWN_ICD_PROPS)


def host_obs_to_agent_obs(host_obs) -> np.ndarray:
    """Return a float64 copy of the HOST's 26 OBS values with obs[14]
    negated (raw JSBSim sign -> canonical pull-positive). The input is not
    modified."""
    agent_obs = np.array(host_obs, dtype=np.float64, copy=True)
    agent_obs[OBS_OWN_G_INDEX] = -agent_obs[OBS_OWN_G_INDEX]
    return agent_obs


def agent_obs_to_host_obs(agent_obs) -> np.ndarray:
    """Inverse of ``host_obs_to_agent_obs``: what the HOST would send for
    this canonical obs. The input is not modified."""
    host_obs = np.array(agent_obs, dtype=np.float64, copy=True)
    host_obs[OBS_OWN_G_INDEX] = -host_obs[OBS_OWN_G_INDEX]
    return host_obs
