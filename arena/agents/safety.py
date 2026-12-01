"""SafetyWrapper: generic flight-envelope protection (docs/bfm-v0-spec.md §1a).

Wraps any ``Agent``. On every ``act(obs)`` call it lets the inner agent
decide first, then overrides/clamps by priority: ground avoidance > G limit
> minimum airspeed, except that minimum airspeed yields while the inner
agent is in a collision-avoidance break (``.mode`` starts with
"merge_break"; counted as ``speed_floor_yield``). Each rule increments its own counter in ``.stats`` when
its trigger condition holds, regardless of whether the command actually
changed (ground avoidance always overrides when active; G limit only scales
elevator when the inner command would push |G| further; the two are logged
independently so a caller can tell "envelope was tight" from "wrapper had to
intervene").

Only reads the public 26-value ICD ``obs`` (docs/arena-spec.md §4) -- same
constraint as any competition agent, so this wrapper works identically on
``BfmV0Agent`` or on ``OfficialSACAgent`` (``safe_official_sac``).

Sign conventions: see ``arena/agents/directions.py`` (S3). ``obs[8]`` is
``velocities/v-down-fps`` (positive down, arena/sim.py ``OWN_ICD_PROPS``).
``obs[14]`` (``nz`` below) is the host ICD convention: ~+1 in level
flight, positive and growing while pulling (see
``directions.ELEVATOR_PULL_SIGN`` docstring) -- opposite sign from the raw
JSBSim ``accelerations/n-pilot-z-norm`` property.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .. import geometry as geo
from .base import Agent, InitInfo
from .directions import ELEVATOR_PULL_SIGN

KT_PER_FPS = 1.0 / 1.68781


@dataclass
class SafetyConfig:
    # Ground avoidance (§1a row 1). ``ground_pull_g``/``ground_g_kp`` were
    # first tried at the spec's suggested "about 5 G" with a gentle 0.15
    # gain; against an erratically diving opponent (B3, bfm_v0 vs
    # official_sac) that let the inner pursuit law roll through an
    # unintended near-inverted attitude while continuing to command a pull,
    # the resulting dive reached >300 m/s vertical speed and the weak
    # recovery law only ever commanded elevator around -0.2 to -0.4 (nz
    # capped near -4.5, never approaching even the 5 G target) -- nowhere
    # near enough authority to pull out in time (5 crashes / 10 rounds, see
    # docs/bfm-v0-progress.md). Raised to use most of the available budget
    # under the G-limit hard cap (8.5) and a gain that saturates elevator
    # quickly whenever nz is more than ~1.5 G from target.
    floor_m: float = 600.0
    look_ahead_s: float = 5.0
    recover_margin_m: float = 200.0
    ground_pull_g: float = 8.0
    ground_roll_kp: float = 1.0 / 60.0
    ground_roll_kd: float = 0.15
    ground_g_kp: float = 0.6

    # G limit (§1a row 2).
    g_soft: float = 7.0
    g_hard: float = 8.5

    # Minimum airspeed (§1a row 3).
    min_speed_kt: float = 180.0
    min_speed_elevator_limit: float = 0.3


class SafetyWrapper(Agent):
    def __init__(self, inner: Agent, cfg: Optional[SafetyConfig] = None) -> None:
        self.inner = inner
        self.cfg = cfg or SafetyConfig()
        self.stats: Dict[str, int] = {"ground": 0, "g_limit": 0, "speed_floor": 0, "speed_floor_yield": 0}
        self._ground_active = False

    def reset(self, side: int, init: InitInfo) -> None:
        self.inner.reset(side, init)
        self.stats = {"ground": 0, "g_limit": 0, "speed_floor": 0, "speed_floor_yield": 0}
        self._ground_active = False

    def act(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        action = np.asarray(self.inner.act(obs), dtype=np.float64).copy()

        alt_m = float(obs[2]) * geo.FT2M
        phi_deg = float(obs[3])
        own_p_radps = float(obs[9])
        vd_mps = float(obs[8]) * geo.FT2M  # positive down
        nz = float(obs[14])
        vc_kt = float(obs[12]) * KT_PER_FPS

        # --- rule 1: ground avoidance (highest priority) ---
        predicted_alt_m = alt_m - vd_mps * cfg.look_ahead_s
        trigger = alt_m < cfg.floor_m or predicted_alt_m < cfg.floor_m
        recovered = alt_m > cfg.floor_m + cfg.recover_margin_m and vd_mps < 0.0
        if trigger:
            self._ground_active = True
        elif recovered:
            self._ground_active = False

        if self._ground_active:
            self.stats["ground"] += 1
            aileron = float(np.clip(-cfg.ground_roll_kp * phi_deg - cfg.ground_roll_kd * own_p_radps, -1.0, 1.0))
            # Host ICD convention (see module docstring / directions.py):
            # nz is positive while pulling, so target_nz is just a plain
            # positive "how many G to pull" number -- no ELEVATOR_PULL_SIGN
            # flip needed here (that constant is about the raw JSBSim
            # property, not obs[14]). elevator stays clamped to <= 0 (never
            # a push) same as before.
            target_nz = cfg.ground_pull_g
            elevator = float(np.clip(cfg.ground_g_kp * (nz - target_nz), -1.0, 0.0))
            return np.array([aileron, elevator, 0.0, 1.0], dtype=np.float64)

        # --- rule 2: G limit ---
        if abs(nz) > cfg.g_soft:
            self.stats["g_limit"] += 1
            # nz is obs[14] in host ICD convention (positive while
            # pulling); ELEVATOR_PULL_SIGN converts the *raw-JSBSim-sign*
            # elevator command into a "is this a pull" test (>0 = pull) so
            # it can be compared against nz's sign directly -- see
            # directions.ELEVATOR_PULL_SIGN docstring for why the naive
            # ``action[1] * nz > 0`` (pre-fix) never triggered on the real
            # host.
            pull_cmd = action[1] * ELEVATOR_PULL_SIGN
            would_increase = pull_cmd * nz > 0.0
            if would_increase:
                scale = float(np.clip((cfg.g_hard - abs(nz)) / (cfg.g_hard - cfg.g_soft), 0.0, 1.0))
                action[1] = action[1] * scale

        # --- rule 3: minimum airspeed ---
        # Yields to the inner agent's collision-avoidance break (使用者
        # 2026-10-01: 即將相撞的閃避優先於空速保護，寧可失速也不能相撞).
        # Clamping elevator to ±0.3 here used to cut merge_break's full pull
        # (RL-V3 eval s1 6000ft r5: 305/305 break ticks clamped -> collision).
        # Signalled via the inner ``.mode`` label (BfmV1 core sets
        # "merge_break..." on those ticks); agents without ``.mode`` are
        # unaffected.
        if vc_kt < cfg.min_speed_kt:
            inner_mode = getattr(self.inner, "mode", "")
            if isinstance(inner_mode, str) and inner_mode.startswith("merge_break"):
                self.stats["speed_floor_yield"] += 1
            else:
                self.stats["speed_floor"] += 1
                action[3] = 1.0
                action[1] = float(np.clip(action[1], -cfg.min_speed_elevator_limit, cfg.min_speed_elevator_limit))

        action[0] = float(np.clip(action[0], -1.0, 1.0))
        action[1] = float(np.clip(action[1], -1.0, 1.0))
        action[2] = float(np.clip(action[2], -1.0, 1.0))
        action[3] = float(np.clip(action[3], 0.0, 1.0))
        return action
