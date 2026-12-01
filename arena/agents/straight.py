"""StraightAgent: wings-level, altitude/speed-holding flight.

Behaviorally equivalent to the official training env's enemy autopilot
(``envs/jsbsimEnv/jsbsimFdm.py`` ``JsbsimFdm.auto_run()``): that function's
maneuver list has been permanently reduced to ``["Straight"]``
(``jsbsimFdm.py:360``), so ``target_roll`` is always 0 and the only real
logic is the roll/pitch/throttle PID holding initial heading, altitude and
speed (see docs/env-analysis.md §5). This is a from-scratch reimplementation
against the public 26-dim ICD ``obs`` (same PID gains and clamps as
``get_control_commands``/``get_throttle_command``), not a call into the
official object — arena agents only see ``obs``, never the raw Fdm. No
randomness is involved (the official function's random choice has exactly
one option), so this agent is fully deterministic.
"""
from __future__ import annotations

import numpy as np

from .base import Agent, InitInfo

FPS_PER_KT = 1.68781  # 1 knot = 1.68781 ft/s

ROLL_KP = 0.02
ROLL_KD = 0.01
PITCH_KP = 0.05
PITCH_KD = 0.02
THROTTLE_KP = 0.1
THROTTLE_KD = 0.01
ALT_ERROR_TO_PITCH_DEG_PER_FT = 0.01
PITCH_CLAMP_DEG = (-5.0, 10.0)
BASE_THROTTLE = 0.5
PITCH_BASE_OFFSET = 0.05
BANK_COMPENSATION_GAIN = 0.2


class StraightAgent(Agent):
    def __init__(self) -> None:
        self._target_alt_ft = 0.0
        self._target_speed_kts = 0.0
        self._dt = 1.0 / 60.0
        self._prev_roll_error = 0.0
        self._prev_pitch_error = 0.0
        self._prev_speed_error = 0.0

    def reset(self, side: int, init: InitInfo) -> None:
        self._target_alt_ft = init.alt_ft
        self._target_speed_kts = init.speed_kts
        self._dt = 1.0 / init.sim_hz
        self._prev_roll_error = 0.0
        self._prev_pitch_error = 0.0
        self._prev_speed_error = 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        dt = self._dt
        roll_deg = float(obs[3])
        pitch_deg = float(obs[4])
        alt_ft = float(obs[2])
        speed_kts = float(obs[12]) / FPS_PER_KT  # obs[12] = own_vc_fps

        alt_error = self._target_alt_ft - alt_ft
        target_pitch = float(np.clip(alt_error * ALT_ERROR_TO_PITCH_DEG_PER_FT, *PITCH_CLAMP_DEG))

        roll_error = 0.0 - roll_deg
        roll_rate = (roll_error - self._prev_roll_error) / dt
        aileron = ROLL_KP * roll_error + ROLL_KD * roll_rate
        self._prev_roll_error = roll_error

        pitch_error = target_pitch - pitch_deg
        pitch_rate = (pitch_error - self._prev_pitch_error) / dt
        elevator = -(PITCH_KP * pitch_error + PITCH_KD * pitch_rate)
        bank_compensation = abs(np.sin(np.radians(roll_deg))) * BANK_COMPENSATION_GAIN
        elevator -= (PITCH_BASE_OFFSET + bank_compensation)
        self._prev_pitch_error = pitch_error

        aileron = float(np.clip(aileron, -1.0, 1.0))
        elevator = float(np.clip(elevator, -1.0, 1.0))

        speed_error = self._target_speed_kts - speed_kts
        speed_rate = (speed_error - self._prev_speed_error) / dt
        throttle = BASE_THROTTLE + THROTTLE_KP * speed_error + THROTTLE_KD * speed_rate
        throttle = float(np.clip(throttle, 0.0, 1.0))
        self._prev_speed_error = speed_error

        return np.array([aileron, elevator, 0.0, throttle], dtype=np.float64)
