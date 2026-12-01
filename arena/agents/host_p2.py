"""HostP2Agent: re-implementation of the official host's built-in Player2
AI.

``player2_runtime.log`` (every real host run under ``runs/official-host/``)
boots with ``[BOOT] Random level-flight PID controller ready (SAC
disabled)`` and its own ``[PID]`` telemetry line names the law directly:
``Mode: Turn Right/Left, Target Roll=+-60.0 deg, Target Pitch=... deg,
Target Alt=... ft, Target Vc=... kts``. This module reconstructs that
controller from four real matches' ``host_record.csv`` /
``player2_runtime.log`` (``runs/official-host/2026-09-19-1640``,
``2026-09-25-0322``, ``2026-09-26-v1base``, ``2026-09-29-v1base0929b``) --
never looks at the enemy (matches the real build, which has no opponent
awareness at all: ``act()`` only reads ``obs[0:20]``).

Fit evidence:

- **Target roll**: every ``[PID]`` line across all 4 matches shows exactly
  +-60.0 deg (never any other magnitude).
- **Direction re-roll period**: the ``Mode: Turn Left/Right`` transitions in
  ``player2_runtime.log`` only ever land on exact multiples of 20 s across
  all 4 matches (run1: 0/60/120/160/180/200/240; run2: 0/20/60/80/100/120;
  run3: 0 only, i.e. it happened to keep re-picking the same side; run4:
  0/40/140) -- consistent with an independent Left/Right coin flip every
  20 s (a repeat draw looks like "no switch" in the log, which is why the
  gaps are irregular multiples of 20, not a fixed period).
- **Target altitude / speed**: pinned at that match's *initial* altitude/CAS
  for the whole match (10234/13087/18523/13513 ft; ~339.9-341 kts in every
  match) -- never drifts.
- **Altitude -> pitch / speed -> throttle shape**: the logged ``Target
  Pitch`` never exceeds a (-5, +10) deg band and tracks small altitude
  errors (max logged +3.4 deg matches a ~340 ft error * 0.01 deg/ft) --
  bit-for-bit the same clamp and gain ``arena/agents/straight.py`` already
  uses for its altitude-hold pitch target, so this module imports those
  constants directly instead of re-deriving them.
- **base_throttle**: refit from straight.py's 0.5 (level, unbanked trim) to
  0.390 -- the mean of all 4 matches' ``player2_throttle_cmd`` column means
  (0.378 / 0.385 / 0.410 / 0.386).

Numeric validation (own re-simulation under arena's current ArenaConfig,
t=30-210s of a 180s run, 4 seeds, vs. the mean of all 4 real
``host_record.csv`` runs' own t>=30s stats; full table in
``docs/opponent-pool.md``):

======================  =========  =========  =========
metric                  real mean  sim mean   abs diff
======================  =========  =========  =========
ias_mean (kt)           341.0      339.7      1.3
ias_std (kt)            0.31       0.39       0.09
throttle_cmd mean       0.390      0.429      0.04
own_g_acc mean          1.40       1.63       0.23
altitude std (ft)       61.6       69.8       8.2
\|roll\| mean (deg)     39.0       57.4       18.4
======================  =========  =========  =========

The first four are a close match. ``|roll| mean`` is the one known
remaining gap: this reproduction's roll PID converges to +-60 deg in ~1-2 s
and then holds it almost the whole 20 s epoch (so the time-average
magnitude sits near 57-60 regardless of how many direction flips occur in
a run), whereas the real telemetry's very high roll std (21-30 deg, vs.
this module's 5-7 deg) shows the real aircraft spends much more time at
intermediate bank angles -- i.e. either a slower/softer real roll law, or a
continuous back-and-forth not captured by a simple "snap to a freshly
drawn +-60 deg target every 20 s" model. Not re-derivable further without
the real ``player2_pid.py`` source (only its printed telemetry is
available); documented here rather than silently claimed as an exact
match.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .base import Agent, InitInfo
from .straight import (
    ALT_ERROR_TO_PITCH_DEG_PER_FT,
    BANK_COMPENSATION_GAIN,
    FPS_PER_KT,
    PITCH_BASE_OFFSET,
    PITCH_CLAMP_DEG,
    PITCH_KD,
    PITCH_KP,
    ROLL_KD,
    ROLL_KP,
    THROTTLE_KD,
    THROTTLE_KP,
)

KT_PER_FPS = 1.0 / FPS_PER_KT


@dataclass
class HostP2Config:
    bank_deg: float = 60.0
    epoch_s: float = 20.0
    seed: Optional[int] = 0
    base_throttle: float = 0.390


class HostP2Agent(Agent):
    """Reproduction of the official host's built-in Player2 (module
    docstring). ``act()`` only reads ``obs[0:20]`` -- the real build has no
    opponent awareness either."""

    def __init__(self, cfg: Optional[HostP2Config] = None) -> None:
        self.cfg = cfg or HostP2Config()

    def reset(self, side: int, init: InitInfo) -> None:
        cfg = self.cfg
        self._dt = 1.0 / init.sim_hz
        self._target_alt_ft = init.alt_ft
        # Speed target is captured from the *actual* first-tick obs (below),
        # not ``init.speed_kts`` directly: ArenaConfig's "host_cas" IC mode
        # (2026-10-04) feeds the FDM a calibration-adjusted ``fdm_ic_v`` so
        # that the real quantity agents care about (``obs[12]``/vc, i.e.
        # calibrated airspeed) reads exactly the announced 340 kt the instant
        # the round starts (tests/test_init_speed.py) -- but ``init.speed_kts``
        # itself is that adjusted IC input, not the resulting CAS, so it is a
        # different number (~480-530 kt at these altitudes). The real host's
        # Player2 held its actual starting CAS (~340-342 kt in every
        # ``runs/official-host/*/host_record.csv``), so this agent must
        # target the same thing straight.py's own target would read off
        # obs[12] at tick 0, not the IC solver's internal input value.
        self._target_speed_kts: Optional[float] = None
        self._rng = random.Random(cfg.seed)
        self._t = 0.0
        self._next_epoch_s = 0.0
        self._direction = 0.0
        self._prev_roll_error = 0.0
        self._prev_pitch_error = 0.0
        self._prev_speed_error = 0.0

    def _maybe_reroll(self) -> None:
        # Independent L/R coin flip every cfg.epoch_s seconds (fit note
        # above); a `while` handles a dt that happens to straddle more than
        # one epoch boundary in one tick.
        while self._t >= self._next_epoch_s:
            self._direction = self._rng.choice([1.0, -1.0])
            self._next_epoch_s += self.cfg.epoch_s

    def act(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        dt = self._dt
        self._maybe_reroll()

        roll_deg = float(obs[3])
        pitch_deg = float(obs[4])
        alt_ft = float(obs[2])
        speed_kts = float(obs[12]) * KT_PER_FPS
        if self._target_speed_kts is None:
            self._target_speed_kts = speed_kts

        target_roll = self._direction * cfg.bank_deg
        roll_error = target_roll - roll_deg
        roll_rate = (roll_error - self._prev_roll_error) / dt
        aileron = ROLL_KP * roll_error + ROLL_KD * roll_rate
        self._prev_roll_error = roll_error
        aileron = float(np.clip(aileron, -1.0, 1.0))

        alt_error = self._target_alt_ft - alt_ft
        target_pitch = float(np.clip(alt_error * ALT_ERROR_TO_PITCH_DEG_PER_FT, *PITCH_CLAMP_DEG))
        pitch_error = target_pitch - pitch_deg
        pitch_rate = (pitch_error - self._prev_pitch_error) / dt
        elevator = -(PITCH_KP * pitch_error + PITCH_KD * pitch_rate)
        bank_compensation = abs(np.sin(np.radians(roll_deg))) * BANK_COMPENSATION_GAIN
        elevator -= (PITCH_BASE_OFFSET + bank_compensation)
        self._prev_pitch_error = pitch_error
        elevator = float(np.clip(elevator, -1.0, 1.0))

        speed_error = self._target_speed_kts - speed_kts
        speed_rate = (speed_error - self._prev_speed_error) / dt
        throttle = cfg.base_throttle + THROTTLE_KP * speed_error + THROTTLE_KD * speed_rate
        throttle = float(np.clip(throttle, 0.0, 1.0))
        self._prev_speed_error = speed_error

        self._t += dt
        return np.array([aileron, elevator, 0.0, throttle], dtype=np.float64)
