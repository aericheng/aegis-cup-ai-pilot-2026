"""RamGuardWrapper: minimum-range / anti-collision outer rule.

The kill cone of this competition is +-1 deg, 500-3000 ft (152.4-914.4 m),
3 s accumulated (``ArenaConfig.attack_min_range_ft``), and two aircraft closer
than 15 m are a collision (``ArenaConfig.collision_dist_m``). A policy trained
under a rule set without a minimum range (the Korean PPO actors,
``korea_ppo.py``) pursues a tail-chase target at ~100 m/s closure straight
through 152 m: the kill timer stops accumulating and the round ends in a
collision. This wrapper adds the missing "stay out of the minimum range" rule
around any inner ``Agent``.

Each tick it computes the 3-D range ``d`` and the line-of-sight closure rate
``closure = -d(d)/dt`` from the public 26-value ICD ``obs`` (own and enemy
velocity projected on the line of sight -- no finite differences). The guard
becomes active when ``d < trigger_range_m`` and ``closure > min_closure_mps``
(any bearing, not only tail chases) and stays active until ``d >
release_range_m`` or ``closure <= 0`` (hysteresis: no flapping between the two
radii). While active:

  * throttle goes to ``throttle_idle`` (speed sink for the closure rate);
  * elevator is blended from the inner command to a fixed ``avoid_elevator``
    pull/push, ramped in from 0 at ``trigger_range_m`` to 1 at
    ``hold_range_m``. The direction is "away from the enemy's side of the
    nose plane": enemy below the body x-y plane (body z >= 0) -> pull (nose
    up, fly over it); enemy above -> push. It is latched at activation so the
    maneuver cannot flip while the geometry is near zero;
  * aileron becomes roll-rate damping (``roll_damp``) so the inner policy's
    rolling cannot rotate the avoidance direction. Rudder is left untouched.

When inactive the output is the inner command, bit for bit. ``.mode`` forwards
the inner agent's mode and reads ``"ram_guard"`` while active. Wrap it
*inside* ``SafetyWrapper`` (``SafetyWrapper(RamGuardWrapper(inner))``) so
ground avoidance and the G limit keep the last word.

Sign conventions: ``directions.ELEVATOR_PULL_SIGN`` (raw elevator, negative =
pull). Only reads the public ICD ``obs`` (docs/arena-spec.md section 4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .. import geometry as geo
from .base import Agent, InitInfo
from .directions import ELEVATOR_PULL_SIGN


@dataclass
class RamGuardConfig:
    trigger_range_m: float = 260.0
    release_range_m: float = 450.0
    min_closure_mps: float = 15.0
    hold_range_m: float = 220.0
    throttle_idle: float = 0.0
    avoid_elevator: float = 0.4      # magnitude of the pull/push; sign from geometry
    roll_damp: float = 0.3           # aileron = -roll_damp * p (rad/s) while active


def _ned_to_body(v_ned: np.ndarray, phi_deg: float, theta_deg: float, psi_deg: float) -> np.ndarray:
    """3-2-1 Euler: body = Rx(phi) Ry(theta) Rz(psi) ned."""
    phi, theta, psi = math.radians(phi_deg), math.radians(theta_deg), math.radians(psi_deg)
    cps, sps = math.cos(psi), math.sin(psi)
    cth, sth = math.cos(theta), math.sin(theta)
    cph, sph = math.cos(phi), math.sin(phi)
    rot = np.array(
        [
            [cth * cps, cth * sps, -sth],
            [sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth],
            [cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth],
        ],
        dtype=np.float64,
    )
    return rot @ v_ned


def range_and_closure(obs: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(3-D range m, closure m/s along the line of sight, enemy position in
    own NED m relative to own aircraft)."""
    own_pos = np.array([0.0, 0.0, -float(obs[2]) * geo.FT2M])
    enemy_pos = geo.latlon_alt_to_ned_m(
        float(obs[20]), float(obs[21]), float(obs[22]) * geo.FT2M, float(obs[0]), float(obs[1])
    )
    los = enemy_pos - own_pos
    rng = float(np.linalg.norm(los))
    rel_vel = np.array([obs[23], obs[24], obs[25]], dtype=np.float64) - np.array(
        [obs[6], obs[7], obs[8]], dtype=np.float64
    )
    rel_vel = rel_vel * geo.FT2M
    closure = -float(np.dot(los, rel_vel)) / rng if rng > 1e-6 else 0.0
    return rng, closure, los


class RamGuardWrapper(Agent):
    def __init__(self, inner: Agent, cfg: Optional[RamGuardConfig] = None) -> None:
        self.inner = inner
        self.cfg = cfg or RamGuardConfig()
        self._clear()

    def _clear(self) -> None:
        self.stats: Dict[str, int] = {"ram_guard": 0, "ram_guard_events": 0}
        self._active = False
        self._pull_dir = 1.0

    @property
    def mode(self) -> str:
        if self._active:
            return "ram_guard"
        return str(getattr(self.inner, "mode", ""))

    def reset(self, side: int, init: InitInfo) -> None:
        self.inner.reset(side, init)
        self._clear()

    def act(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        action = self.inner.act(obs)

        rng, closure, los = range_and_closure(obs)
        if self._active:
            if rng > cfg.release_range_m or closure <= 0.0:
                self._active = False
        elif rng < cfg.trigger_range_m and closure > cfg.min_closure_mps:
            self._active = True
            self.stats["ram_guard_events"] += 1
            los_body = _ned_to_body(los, float(obs[3]), float(obs[4]), float(obs[5]))
            self._pull_dir = 1.0 if los_body[2] >= 0.0 else -1.0
        if not self._active:
            return action

        self.stats["ram_guard"] += 1
        out = np.asarray(action, dtype=np.float64).copy()
        span = max(cfg.trigger_range_m - cfg.hold_range_m, 1e-6)
        strength = float(np.clip((cfg.trigger_range_m - rng) / span, 0.0, 1.0))
        avoid = ELEVATOR_PULL_SIGN * self._pull_dir * cfg.avoid_elevator
        out[0] = float(np.clip(-cfg.roll_damp * float(obs[9]), -1.0, 1.0))
        out[1] = float(np.clip((1.0 - strength) * out[1] + strength * avoid, -1.0, 1.0))
        out[3] = cfg.throttle_idle
        return out
