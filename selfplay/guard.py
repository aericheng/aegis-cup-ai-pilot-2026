"""Rule-based ground-collision guard for a trained policy.

The policy keeps flying; the guard only takes the stick while the aircraft is
below ``floor_m`` or would be below it ``look_ahead_s`` seconds from now at the
current descent rate. The takeover command is wings level, pull to ``max_g``
(1 G while inverted, until the roll has come back inside 90 deg), full
throttle -- the same law as the ground guard of ``holdout._steer``, written
out here so the deploy / training path does not import the held-out
opponents (``tests/test_gate.py`` checks the two stay numerically identical).

Only the 26-value ICD obs is used, so the guard works unchanged in
``PolicyAgent`` under arena rules and in a HOST player.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Optional

import numpy as np

from arena.agents.base import Agent, InitInfo
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN

from .features import FPS2MPS, FT2M


@dataclasses.dataclass
class GuardConfig:
    floor_m: float = 100.0
    look_ahead_s: float = 5.0
    max_g: float = 8.0
    roll_kp: float = 2.0
    g_kp: float = 0.15
    g_ff: float = 0.07


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def guard_active(obs: np.ndarray, c: GuardConfig) -> bool:
    alt_m = float(obs[2]) * FT2M
    v_down = float(obs[8]) * FPS2MPS  # NED: positive = descending
    return alt_m < c.floor_m or alt_m - v_down * c.look_ahead_s < c.floor_m


def pull_up_command(obs: np.ndarray, c: GuardConfig) -> np.ndarray:
    roll_deg, g = float(obs[3]), float(obs[14])
    target_g = 1.0 if abs(roll_deg) > 90.0 else c.max_g
    roll_cmd = _clip(c.roll_kp * -math.radians(roll_deg), -1.0, 1.0)
    pull = _clip(c.g_ff * target_g + c.g_kp * (target_g - g), -0.5, 1.0)
    return np.array([AILERON_ROLL_SIGN * roll_cmd, ELEVATOR_PULL_SIGN * pull, 0.0, 1.0], dtype=np.float64)


def guard_command(obs: np.ndarray, c: GuardConfig) -> Optional[np.ndarray]:
    """The pull-up command when the guard is active, else None (the policy flies)."""
    return pull_up_command(obs, c) if guard_active(obs, c) else None


class GuardedAgent(Agent):
    """Any ``Agent`` with the guard on top. The inner agent's ``act`` still runs every
    tick, so its decision clock and cone-time tracker stay in step with the round."""

    def __init__(self, inner: Agent, cfg: Optional[GuardConfig] = None) -> None:
        self.inner = inner
        self.cfg = cfg or GuardConfig()
        self.guard_ticks = 0

    def reset(self, side: int, init: InitInfo) -> None:
        self.inner.reset(side, init)
        self.guard_ticks = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        cmd = self.inner.act(obs)
        override = guard_command(obs, self.cfg)
        if override is None:
            return cmd
        self.guard_ticks += 1
        return override
