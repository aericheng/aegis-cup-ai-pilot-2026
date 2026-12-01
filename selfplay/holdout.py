"""Held-out test opponents: NEVER used for training, only by evaluate.py.

The training mix (``config.OpponentMix``) has no field for these names and
``opponents.build_scripted`` does not know them, so a run cannot train on
them by accident (``tests/test_holdout.py``). They exist to measure
generalisation to styles the learner has not seen:

* ``deck_bait``   -- lives at 90-160 m and jinks; drags the fight to the deck
  (the finals R16 opponent, min 82 m) without the dive_low pursuit profile.
* ``boom_zoom``   -- stays 1.2 km above the enemy, dives through at high
  speed when within 2.5 km, zoom-climbs after the pass; energy fighter.
* ``evader``      -- runs away at full throttle with random +-45 deg jinks;
  never attacks. Tests whether the learner can *finish* a non-cooperative
  target instead of waiting for the enemy to turn in.
* ``turn_fighter`` -- max-G pure pursuit at a fixed mid altitude (no lead,
  no standoff): the plain "turn and burn" style.

All fly from the ICD obs only (same indices as opponents.DiveLowAgent) and
share one steering law: a desired flight-direction vector in NED is rolled
onto and pulled toward, with a ground guard below ``floor_m``.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from arena.agents.base import Agent, InitInfo
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN

from .features import FPS2MPS, FT2M, ned_to_body_matrix, rel_pos_ned_m

Vec = Tuple[float, float, float]


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclasses.dataclass
class SteerConfig:
    max_g: float = 7.5
    roll_kp: float = 2.0
    g_kp: float = 0.15
    g_ff: float = 0.07
    floor_m: float = 300.0
    look_ahead_s: float = 6.0
    max_speed_mps: float = 260.0
    min_speed_mps: float = 150.0


@dataclasses.dataclass
class Own:
    alt_m: float
    roll: float
    pitch: float
    yaw: float
    vel: Vec
    vt: float
    g: float
    rel: Vec      # enemy position relative to own, NED metres
    evel: Vec     # enemy velocity NED m/s
    d: float


def _parse(obs: np.ndarray) -> Own:
    alt_m = float(obs[2]) * FT2M
    vel = (float(obs[6]) * FPS2MPS, float(obs[7]) * FPS2MPS, float(obs[8]) * FPS2MPS)
    rel = rel_pos_ned_m(float(obs[0]), float(obs[1]), alt_m, float(obs[20]), float(obs[21]), float(obs[22]) * FT2M)
    evel = (float(obs[23]) * FPS2MPS, float(obs[24]) * FPS2MPS, float(obs[25]) * FPS2MPS)
    return Own(alt_m, float(obs[3]), float(obs[4]), float(obs[5]), vel, float(obs[13]) * FPS2MPS, float(obs[14]),
               rel, evel, math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2))


def _direction(hdg_rad: float, gamma_deg: float) -> Vec:
    gr = math.radians(gamma_deg)
    return (math.cos(gr) * math.cos(hdg_rad), math.cos(gr) * math.sin(hdg_rad), -math.sin(gr))


def _steer(o: Own, want: Vec, c: SteerConfig, throttle: Optional[float] = None) -> np.ndarray:
    """Roll the lift vector onto ``want`` and pull G proportional to the angle off (DiveLowAgent's law)."""
    predicted = o.alt_m - o.vel[2] * c.look_ahead_s
    guard = o.alt_m < c.floor_m or predicted < c.floor_m
    if guard:
        want = (o.vel[0], o.vel[1], -max(abs(o.vt), 1.0) * 0.5)
    m = ned_to_body_matrix(o.roll, o.pitch, o.yaw)
    wb = tuple(m[i][0] * want[0] + m[i][1] * want[1] + m[i][2] * want[2] for i in range(3))
    nb = math.sqrt(wb[0] ** 2 + wb[1] ** 2 + wb[2] ** 2) or 1.0
    off = math.acos(_clip(wb[0] / nb, -1.0, 1.0))
    roll_err = math.atan2(wb[1], -wb[2])
    small = _clip(math.degrees(off) / 8.0, 0.0, 1.0)
    level_err = -math.radians(o.roll)
    if guard and abs(o.roll) > 90.0:
        roll_err, target_g = level_err, 1.0
    elif guard:
        roll_err, target_g = level_err, c.max_g
    else:
        roll_err = small * roll_err + (1.0 - small) * 0.3 * level_err
        aligned = math.cos(_clip(roll_err, -math.pi, math.pi))
        target_g = 1.0 + (c.max_g - 1.0) * _clip(math.degrees(off) / 30.0, 0.0, 1.0) * max(aligned, 0.0)
    roll_cmd = _clip(c.roll_kp * roll_err, -1.0, 1.0)
    pull = _clip(c.g_ff * target_g + c.g_kp * (target_g - o.g), -0.5, 1.0)
    if throttle is None:
        throttle = 0.2 if o.vt > c.max_speed_mps else 1.0
    if o.vt < c.min_speed_mps:
        throttle = 1.0
    return np.array([AILERON_ROLL_SIGN * roll_cmd, ELEVATOR_PULL_SIGN * pull, 0.0, throttle], dtype=np.float64)


def _alt_hold_gamma(alt_m: float, target_m: float, per_m_deg: float = 1.0 / 12.0,
                    lo: float = -30.0, hi: float = 25.0) -> float:
    gamma = _clip((target_m - alt_m) * per_m_deg, lo, hi)
    # never steeper than 1 deg per 20 m of height above 100 m (same rule as DiveLowAgent)
    return max(gamma, -max(alt_m - 100.0, 0.0) / 20.0)


class _Jinker:
    """Random alternating heading offsets, re-drawn every ``period_s`` seconds."""

    def __init__(self, rng: np.random.Generator, amp_deg: float, period_s: Tuple[float, float], dt: float = 1 / 60):
        self.rng, self.amp, self.period, self.dt = rng, amp_deg, period_s, dt
        self.sign, self.t_left = 1.0, 0.0

    def reset(self) -> None:
        self.sign = float(self.rng.choice([-1.0, 1.0]))
        self.t_left = float(self.rng.uniform(*self.period))

    def offset_rad(self) -> float:
        self.t_left -= self.dt
        if self.t_left <= 0.0:
            self.sign = -self.sign
            self.t_left = float(self.rng.uniform(*self.period))
        return math.radians(self.sign * self.amp)


class DeckBaitAgent(Agent):
    """90-160 m, pursues loosely with +-50 deg jinks inside 1.5 km."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.c = SteerConfig(floor_m=110.0, look_ahead_s=5.0, max_g=7.0)
        self.jink = _Jinker(self._rng, 50.0, (5.0, 9.0))
        self.target_alt_m = 120.0

    def reset(self, side: int, init: InitInfo) -> None:
        self.target_alt_m = float(self._rng.uniform(90.0, 160.0))
        self.jink.reset()

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = _parse(obs)
        hdg = math.atan2(o.rel[1], o.rel[0])
        if o.d < 1500.0:
            hdg += self.jink.offset_rad()
        gamma = _alt_hold_gamma(o.alt_m, self.target_alt_m, lo=-40.0, hi=15.0)
        return _steer(o, _direction(hdg, gamma), self.c)


class BoomZoomAgent(Agent):
    """Hold 1.2 km above the enemy, dive through inside 2.5 km, zoom after the pass."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.c = SteerConfig(floor_m=300.0, max_speed_mps=310.0, max_g=8.0)
        self.zoom_left_s = 0.0
        self.prev_d = float("inf")

    def reset(self, side: int, init: InitInfo) -> None:
        self.zoom_left_s, self.prev_d = 0.0, float("inf")

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = _parse(obs)
        enemy_alt = o.alt_m - o.rel[2]  # NED: down positive
        closing = o.d < self.prev_d
        if o.d < 900.0 and not closing and self.zoom_left_s <= 0.0:
            self.zoom_left_s = 8.0
        self.prev_d = o.d
        if self.zoom_left_s > 0.0:
            self.zoom_left_s -= 1 / 60
            hdg = math.atan2(o.vel[1], o.vel[0])
            return _steer(o, _direction(hdg, 35.0), self.c, throttle=1.0)
        lead = 0.8 * o.d / 1000.0
        aim = (o.rel[0] + o.evel[0] * lead, o.rel[1] + o.evel[1] * lead, o.rel[2] + o.evel[2] * lead)
        hdg = math.atan2(aim[1], aim[0])
        if o.d < 2500.0 and o.alt_m > enemy_alt + 300.0:
            horiz = math.hypot(aim[0], aim[1])
            gamma = _clip(math.degrees(math.atan2(-aim[2], max(horiz, 1.0))), -45.0, 20.0)
            return _steer(o, _direction(hdg, gamma), self.c, throttle=1.0)
        gamma = _alt_hold_gamma(o.alt_m, enemy_alt + 1200.0)
        return _steer(o, _direction(hdg, gamma), self.c)


class EvaderAgent(Agent):
    """Runs away at full throttle with +-45 deg jinks; holds its starting altitude."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.c = SteerConfig(floor_m=500.0, max_speed_mps=1e9, max_g=6.5)
        self.jink = _Jinker(self._rng, 45.0, (4.0, 8.0))
        self.target_alt_m: Optional[float] = None

    def reset(self, side: int, init: InitInfo) -> None:
        self.target_alt_m = None
        self.jink.reset()

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = _parse(obs)
        if self.target_alt_m is None:
            self.target_alt_m = max(o.alt_m, 1500.0)
        hdg = math.atan2(-o.rel[1], -o.rel[0]) + self.jink.offset_rad()
        gamma = _alt_hold_gamma(o.alt_m, self.target_alt_m, lo=-20.0, hi=20.0)
        return _steer(o, _direction(hdg, gamma), self.c, throttle=1.0)


class TurnFighterAgent(Agent):
    """Pure pursuit (no lead) at max G, holding a 1.5-3 km altitude band."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.c = SteerConfig(floor_m=400.0, max_g=8.0, max_speed_mps=280.0)
        self.target_alt_m = 2000.0

    def reset(self, side: int, init: InitInfo) -> None:
        self.target_alt_m = float(self._rng.uniform(1500.0, 3000.0))

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = _parse(obs)
        hdg = math.atan2(o.rel[1], o.rel[0])
        horiz = math.hypot(o.rel[0], o.rel[1])
        los_gamma = math.degrees(math.atan2(-o.rel[2], max(horiz, 1.0)))
        hold = _alt_hold_gamma(o.alt_m, self.target_alt_m)
        w = _clip((3000.0 - o.d) / 2000.0, 0.0, 1.0)  # blend to the line of sight inside 3 km
        gamma = (1.0 - w) * hold + w * _clip(los_gamma, -35.0, 35.0)
        gamma = max(gamma, -max(o.alt_m - 100.0, 0.0) / 20.0)
        return _steer(o, _direction(hdg, gamma), self.c)


HOLDOUT: Dict[str, Callable[..., Agent]] = {
    "deck_bait": lambda seed=None: DeckBaitAgent(seed=seed),
    "boom_zoom": lambda seed=None: BoomZoomAgent(seed=seed),
    "evader": lambda seed=None: EvaderAgent(seed=seed),
    "turn_fighter": lambda seed=None: TurnFighterAgent(seed=seed),
}


def build_holdout(name: str, seed: Optional[int] = None) -> Agent:
    if name not in HOLDOUT:
        raise ValueError(f"unknown held-out opponent {name!r}; choices {sorted(HOLDOUT)}")
    return HOLDOUT[name](seed=seed)
