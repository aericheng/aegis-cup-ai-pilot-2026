"""Scripted, reaction-free target-profile agents for the evaluation
opponent pool (docs/opponent-pool.md).

These are *not* dogfighters: each profile is a predetermined flight path
(a steady turn at a named G, a climbing/diving spiral, an S-turn weave, a
throttle/altitude oscillation) that never looks at the enemy. ``act()``
only ever reads ``obs[0:20]`` (own ICD fields, ``arena/sim.py``
``OBS_ICD_KEY_NAMES``) -- ``obs[20:26]`` (``enemy_lat_deg`` ...
``enemy_vd_fps``) is never touched, which is mechanically verified by
``tests/test_opponent_pool.py::test_class_c_ignores_enemy_obs`` (replaces
those six fields with fresh random noise every tick and asserts the
returned action is bit-identical).

Control design directly reuses ``arena/agents/straight.py``'s roll/pitch/
throttle PID gains (same small-signal station-keeping loop, just regulating
a non-zero or time-varying target instead of always 0/level) for every
profile except the fixed-G turns, which instead drive elevator from a
direct nz (G) feedback term -- the same pattern ``arena/agents/safety.py``
already uses for its ground-avoidance pull (``ground_g_kp * (nz -
target_nz)``, clipped to never push) -- because the small-signal altitude
PID cannot reliably hit a specific sustained G at a 60-80 deg bank (see
``TargetConfig.target_g`` below). Every named preset here is wrapped in
``SafetyWrapper`` by its builder (``tools/compare_agents.py``), so ground
avoidance / G hard-cap / min-speed protection still apply on top of
whatever this module targets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .base import Agent, InitInfo
from .directions import ELEVATOR_PULL_SIGN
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
class TargetConfig:
    """One scripted profile's parameters. See ``PRESETS`` below for the 14
    named opponents this module exposes."""

    # --- roll/bank profile: constant bank, or a sinusoidal weave ---
    bank_deg: float = 0.0
    weave_amplitude_deg: float = 0.0
    weave_period_s: float = 0.0

    # --- sustained-G mode (turn_l2g/turn_r4g/turn_r6g) ---
    # When set, elevator is driven by a direct nz-feedback P controller,
    # damped by pitch rate (own_q_radps, obs[10]) -- same damping shape
    # bfm_v1.py's g-loop hooks use (``damping_term = own_q_radps * kd_q *
    # (-ELEVATOR_PULL_SIGN)``) -- targeting this G (module docstring)
    # instead of the altitude-hold pitch loop below. The q-damping term is
    # needed for stability: a pure-P nz loop (fine for safety.py's
    # emergency, bang-bang-style pull) self-excites a short-period
    # oscillation at these sustained high-bank targets (empirically:
    # 0.4-5G swings around a 6G target with g_kd=0).
    target_g: Optional[float] = None
    g_kp: float = 0.3
    g_kd: float = 0.6  # pitch-rate (q) damping gain
    g_ki: float = 0.05  # integral gain -- P-only droops below target_g as
    # the bank/target_g grow (a bigger sustained elevator needs a bigger
    # sustained error with no integrator); a small integral term with an
    # anti-windup clamp (g_ki_clamp) removes that steady-state offset.
    g_ki_clamp: float = 0.6
    # A high-G turn (4-6G) entered cold from level, unbanked flight bleeds
    # speed continuously while rolling/pulling (climbing + induced drag)
    # and never has enough dynamic pressure to reach the nominal G -- empirically
    # it plateaus around 4.5G no matter the gain. A brief wings-level unload
    # (push, full throttle) first trades a little altitude for airspeed,
    # exactly the real "unload to accelerate, then pull" energy-management
    # technique, before rolling into the bank/G hold; see
    # docs/opponent-pool.md for the before/after numbers.
    energy_dive_s: float = 0.0
    energy_dive_elevator: float = 0.25

    # --- altitude profile ---
    alt_mode: str = "hold"  # "hold" | "ramp" | "sine"
    climb_rate_fps: float = 0.0        # "ramp": target altitude drifts at this rate
    alt_floor_ft: float = 3000.0       # "ramp" clamp (also the "守高度下限" guard)
    alt_ceiling_ft: float = 30000.0    # "ramp" clamp
    vertical_amplitude_ft: float = 0.0  # "sine"
    vertical_period_s: float = 20.0     # "sine"

    # --- speed profile ---
    speed_mode: str = "hold"  # "hold" | "sine"
    speed_amplitude_kts: float = 0.0
    speed_period_s: float = 20.0
    base_throttle: float = 0.5


class TargetAgent(Agent):
    """Reaction-free scripted flight profile; see module docstring."""

    def __init__(self, cfg: TargetConfig) -> None:
        self.cfg = cfg

    def reset(self, side: int, init: InitInfo) -> None:
        self._dt = 1.0 / init.sim_hz
        self._t = 0.0
        self._base_alt_ft = init.alt_ft
        self._base_speed_kts = init.speed_kts
        self._prev_roll_error = 0.0
        self._prev_pitch_error = 0.0
        self._prev_speed_error = 0.0
        self._g_integral = 0.0
        self._dive_done = self.cfg.energy_dive_s <= 0.0

    def _target_roll_deg(self) -> float:
        cfg = self.cfg
        if cfg.weave_amplitude_deg:
            phase = 2.0 * math.pi * self._t / max(cfg.weave_period_s, 1e-6)
            return cfg.weave_amplitude_deg * math.sin(phase)
        return cfg.bank_deg

    def _target_alt_ft(self) -> float:
        cfg = self.cfg
        if cfg.alt_mode == "ramp":
            raw = self._base_alt_ft + cfg.climb_rate_fps * self._t
            return float(np.clip(raw, cfg.alt_floor_ft, cfg.alt_ceiling_ft))
        if cfg.alt_mode == "sine":
            phase = 2.0 * math.pi * self._t / max(cfg.vertical_period_s, 1e-6)
            return self._base_alt_ft + cfg.vertical_amplitude_ft * math.sin(phase)
        return self._base_alt_ft

    def _target_speed_kts(self) -> float:
        cfg = self.cfg
        if cfg.speed_mode == "sine":
            phase = 2.0 * math.pi * self._t / max(cfg.speed_period_s, 1e-6)
            return self._base_speed_kts + cfg.speed_amplitude_kts * math.sin(phase)
        return self._base_speed_kts

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Only reads ``obs[0:20]`` (own ICD fields) -- see module
        docstring; ``obs[20:26]`` (enemy) is never referenced."""
        cfg = self.cfg
        dt = self._dt
        roll_deg = float(obs[3])
        pitch_deg = float(obs[4])
        alt_ft = float(obs[2])
        speed_kts = float(obs[12]) * KT_PER_FPS
        nz = float(obs[14])
        own_q_radps = float(obs[10])

        if not self._dive_done:
            if self._t < cfg.energy_dive_s:
                # Wings-level unload at full throttle (module docstring):
                # aileron/elevator open-loop, not fed back through the
                # roll/G loops below.
                self._t += dt
                return np.array([0.0, cfg.energy_dive_elevator, 0.0, 1.0], dtype=np.float64)
            # Just finished the dive: adopt the speed gained during it as
            # the new speed-hold target, so the throttle loop below doesn't
            # immediately bleed it back off trying to return to the
            # original (pre-dive) speed.
            self._base_speed_kts = speed_kts
            self._dive_done = True

        target_roll = self._target_roll_deg()
        roll_error = target_roll - roll_deg
        roll_rate = (roll_error - self._prev_roll_error) / dt
        aileron = ROLL_KP * roll_error + ROLL_KD * roll_rate
        self._prev_roll_error = roll_error
        aileron = float(np.clip(aileron, -1.0, 1.0))

        if cfg.target_g is not None:
            # Direct nz feedback damped by pitch rate (module docstring):
            # only ever pulls harder or backs off toward neutral, never
            # pushes -- fine since every target_g preset is > 1. Damping
            # sign matches bfm_v1.py's g-loop hooks: q > 0 (nose pitching
            # up) pushes back toward neutral, (-ELEVATOR_PULL_SIGN) flips a
            # "push" into the correct raw-elevator sign.
            damping = own_q_radps * cfg.g_kd * (-ELEVATOR_PULL_SIGN)
            g_error = nz - cfg.target_g
            integral_term = float(np.clip(cfg.g_ki * self._g_integral, -cfg.g_ki_clamp, 0.0))
            elevator = float(np.clip(cfg.g_kp * g_error + integral_term + damping, -1.0, 0.0))
            # Anti-windup: only keep integrating while the raw (unclamped)
            # command is itself inside [-1, 0] -- otherwise the integrator
            # would keep growing while the actuator is already saturated.
            raw = cfg.g_kp * g_error + integral_term + damping
            if -1.0 < raw < 0.0:
                self._g_integral += g_error * dt
            self._prev_pitch_error = 0.0
        else:
            target_alt = self._target_alt_ft()
            alt_error = target_alt - alt_ft
            target_pitch = float(np.clip(alt_error * ALT_ERROR_TO_PITCH_DEG_PER_FT, *PITCH_CLAMP_DEG))
            pitch_error = target_pitch - pitch_deg
            pitch_rate = (pitch_error - self._prev_pitch_error) / dt
            elevator = -(PITCH_KP * pitch_error + PITCH_KD * pitch_rate)
            bank_compensation = abs(math.sin(math.radians(roll_deg))) * BANK_COMPENSATION_GAIN
            elevator -= (PITCH_BASE_OFFSET + bank_compensation)
            self._prev_pitch_error = pitch_error
            elevator = float(np.clip(elevator, -1.0, 1.0))

        target_speed = self._target_speed_kts()
        speed_error = target_speed - speed_kts
        speed_rate = (speed_error - self._prev_speed_error) / dt
        throttle = cfg.base_throttle + THROTTLE_KP * speed_error + THROTTLE_KD * speed_rate
        throttle = float(np.clip(throttle, 0.0, 1.0))
        self._prev_speed_error = speed_error

        self._t += dt
        return np.array([aileron, elevator, 0.0, throttle], dtype=np.float64)


def _g_to_bank_deg(g: float) -> float:
    """Coordinated-turn bank angle for sustained load factor ``g`` (level
    turn: n = 1/cos(bank))."""
    return math.degrees(math.acos(1.0 / g))


PRESETS: Dict[str, TargetConfig] = {
    # Fixed-G turns: bank angle is the exact coordinated-turn bank for the
    # named G (2G=60.0 deg, 4G=75.52 deg, 6G=80.41 deg); elevator hits the
    # G directly via nz feedback (see TargetConfig.target_g).
    "turn_l2g": TargetConfig(bank_deg=-_g_to_bank_deg(2.0), target_g=2.0),
    "turn_r4g": TargetConfig(bank_deg=_g_to_bank_deg(4.0), target_g=4.0),
    # Mirror images of turn_l2g / turn_r4g (2026-10-04 matrix: direction
    # and G were confounded -- left only at 2G, right only at 4G/6G).
    "turn_r2g": TargetConfig(bank_deg=_g_to_bank_deg(2.0), target_g=2.0),
    "turn_l4g": TargetConfig(bank_deg=-_g_to_bank_deg(4.0), target_g=4.0),
    # 6G needs the energy-management dive (TargetConfig.energy_dive_s
    # docstring) plus stronger G-loop gains -- entered cold (or with the
    # other two presets' default gains) it plateaus around 4.5-5.0G.
    # Validated (docs/opponent-pool.md): steady G 5.67-5.69 (+-0.33 of
    # nominal) across 6 random init seeds, min altitude >= 6300 ft (well
    # clear of SafetyWrapper's 1968 ft ground-avoidance floor), max G ~6.0
    # (nowhere near the 8.5 hard cap) -- SafetyWrapper never has to
    # intervene for this preset.
    "turn_r6g": TargetConfig(
        bank_deg=_g_to_bank_deg(6.0), target_g=6.0,
        g_kp=0.6, g_kd=0.7, g_ki=0.15, g_ki_clamp=1.0,
        energy_dive_s=4.5, energy_dive_elevator=0.25,
    ),
    # Climbing / diving spiral: gentle 30 deg bank, altitude ramps at
    # +-15 ft/s (~900 ft/min) and clamps at floor/ceiling (the floor guard
    # the task asks for; SafetyWrapper's ground-avoidance rule is the
    # backstop below that).
    "climb_spiral": TargetConfig(
        bank_deg=30.0, alt_mode="ramp", climb_rate_fps=15.0,
        alt_floor_ft=3000.0, alt_ceiling_ft=30000.0,
    ),
    "dive_spiral": TargetConfig(
        bank_deg=-30.0, alt_mode="ramp", climb_rate_fps=-15.0,
        alt_floor_ft=4000.0, alt_ceiling_ft=30000.0,
    ),
    # Horizontal S-turn weave: sinusoidal bank, 2 periods (8s/16s).
    "weave_p8": TargetConfig(weave_amplitude_deg=35.0, weave_period_s=8.0),
    "weave_p16": TargetConfig(weave_amplitude_deg=35.0, weave_period_s=16.0),
    # Straight flight, but throttle/speed cycles sinusoidally.
    "speed_cycle": TargetConfig(speed_mode="sine", speed_amplitude_kts=60.0, speed_period_s=20.0),
    # Wings-level altitude "porpoise".
    "vertical_s": TargetConfig(alt_mode="sine", vertical_amplitude_ft=1500.0, vertical_period_s=30.0),
    # Turn + vertical combos (2026-10-15): LOS-rate / energy-management
    # stressors for the tracker. target_g stays unset, so the altitude-hold
    # pitch loop (with its bank compensation) flies the vertical profile.
    # Weave + porpoise, same S-turn as weave_p16 plus vertical_s.
    "weave_vs": TargetConfig(
        weave_amplitude_deg=35.0, weave_period_s=16.0,
        alt_mode="sine", vertical_amplitude_ft=1500.0, vertical_period_s=30.0,
    ),
    # Hard heading reversals: +-75 deg bank sweep, slow 24 s period.
    "reversal": TargetConfig(
        weave_amplitude_deg=75.0, weave_period_s=24.0,
        alt_mode="sine", vertical_amplitude_ft=2000.0, vertical_period_s=40.0,
    ),
    # Steady 60 deg bank while porpoising +-3000 ft.
    "climb_dive_turn": TargetConfig(
        bank_deg=60.0, alt_mode="sine",
        vertical_amplitude_ft=3000.0, vertical_period_s=40.0,
    ),
}


def build_target_agent(name: str) -> Agent:
    if name not in PRESETS:
        raise ValueError(f"unknown target profile {name!r} (choices: {sorted(PRESETS)})")
    return TargetAgent(PRESETS[name])
