"""One competition round between two arena ``Agent``s, for evaluation.

Same loop as ``arena.match.run_round`` (obs -> act -> DualSim.step ->
Referee.step at 60 Hz until the referee ends the round), minus the CSV/ACMI
logging, and with ``selfplay.env.make_init_infos`` so the 'host_1008'
opening does not import ``player/player_bfm.py`` (see that function).
``tests/test_opponents.py`` checks it reproduces ``arena.match.run_round``
exactly on the 'arena' opening.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from arena.agents.base import Agent
from arena.config import ArenaConfig
from arena.referee import Referee, RoundResult
from arena.sim import DualSim

from .env import make_init_infos


@dataclass
class RoundTrace:
    """Per-side extras the RoundResult does not carry (taken from the
    simulator every tick, including the final tick that ended the round)."""

    min_alt_m: Dict[str, float] = field(default_factory=lambda: {"a": float("inf"), "b": float("inf")})
    final_alt_m: Dict[str, float] = field(default_factory=dict)


def play_round(cfg: ArenaConfig, agent_a: Agent, agent_b: Agent, seed: Optional[int] = None,
               trace: Optional[RoundTrace] = None) -> RoundResult:
    sim = DualSim(cfg)
    plan_a, plan_b = sim.reset(seed=seed)
    ref = Referee(cfg)
    info_a, info_b = make_init_infos(sim, cfg, plan_a, plan_b)
    agent_a.reset(0, info_a)
    agent_b.reset(1, info_b)
    max_ticks = int(cfg.round_seconds * cfg.sim_hz) + cfg.sim_hz * 5
    result: Optional[RoundResult] = None
    tick = 0
    while result is None:
        action_a = np.asarray(agent_a.act(sim.icd_obs("a")), dtype=np.float64)
        action_b = np.asarray(agent_b.act(sim.icd_obs("b")), dtype=np.float64)
        sim.step(action_a, action_b)
        tick += 1
        sa, sb = sim.aircraft_state("a"), sim.aircraft_state("b")
        result = ref.step(sa, sb, cfg.dt)
        if trace is not None:
            trace.min_alt_m["a"] = min(trace.min_alt_m["a"], sa.alt_m)
            trace.min_alt_m["b"] = min(trace.min_alt_m["b"], sb.alt_m)
            trace.final_alt_m = {"a": sa.alt_m, "b": sb.alt_m}
        if tick > max_ticks:
            raise RuntimeError(f"round did not terminate within {max_ticks} ticks")
    return result
