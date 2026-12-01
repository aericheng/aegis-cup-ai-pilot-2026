"""Opponents for training and evaluation.

* ``straight``  -- arena/agents/straight.py (wings level, holds alt/speed).
* ``a150``      -- arena/agents/bfm_v1.py with the A150 parameter set.
* ``dive_low``  -- written here: dives straight to a random 150-400 m band at
  the start and pursues from down there (the finals opponent's "drag them
  low" tactic), with its own ground guard so it rarely kills itself.
* snapshots     -- numpy copies of earlier learner policies (``policy.py``).

A150 is built *without* importing ``arena/agent_spec.py``: that module
imports the third-party-derived agents at import time, which this
clean-room package must not load. The two spec strings below are copied as
data from ``arena/agent_spec.py`` (``_V1_BASE_0929B``) and
``tools/preflight.py`` (``FALLBACK_A150_SPEC``); ``tests/test_opponents.py``
re-reads both files with ``ast`` (no import, no execution) and asserts they
are still equal.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable, Dict, Optional

import numpy as np

from arena.agents.base import Agent, InitInfo
from arena.agents.bfm_v1 import BfmV1Agent, BfmV1Config
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN
from arena.agents.safety import SafetyConfig
from arena.agents.straight import StraightAgent

from .features import FPS2MPS, FT2M, ned_to_body_matrix, rel_pos_ned_m

V1_BASE_0929B = (
    "bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,"
    "alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,"
    "merge_break_safety_radius_m=150,g_loop_v3=True"
)
A150_SPEC = (
    "V1_BASE_0929b:ground_pull_g=8.0,"
    "geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,look_ahead_s=8,"
    "lead_time_s=0.0,fine_track_deg=1.5,roll_kp=0.022222222222222227,roll_kd=0.11452492143951748,"
    "g_target_fine_max=4.0,g_target_max=8.5,elev_g_kp=0.6,"
    "standoff_m=401.6805395057774,max_closure_mps=200.0,"
    "station_base_throttle=0.9000000000000001,safe_decel_mps2=6.0,"
    "merge_break_warning_s=5.017851076562811,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=2000.0,k_roll=0.8,k_pitch=1.0,"
    "gated_gi_margin_deg=20.0"
)


def _coerce(value: str, current):
    if isinstance(current, bool):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"bad bool {value!r}")
    if isinstance(current, (int, float, str)) and current is not None:
        return type(current)(value)
    try:
        return float(value) if ("." in value or "e" in value.lower()) else int(value)
    except ValueError:
        return value


def a150_overrides() -> Dict[str, str]:
    """A150 = V1_BASE_0929b fields, then the A150 fields (last occurrence wins)."""
    base = V1_BASE_0929B.split(":", 1)[1]
    rest = A150_SPEC.split(":", 1)[1]
    out: Dict[str, str] = {}
    for item in (base + "," + rest).split(","):
        if item.strip():
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_a150() -> Agent:
    bfm_cfg, safety_cfg = BfmV1Config(), SafetyConfig()
    remaining = dict(a150_overrides())
    for obj in (bfm_cfg, safety_cfg):
        names = {f.name for f in dataclasses.fields(obj)}
        for k in list(remaining):
            if k in names:
                setattr(obj, k, _coerce(remaining.pop(k), getattr(obj, k)))
    if remaining:
        raise ValueError(f"A150 fields not found in BfmV1Config/SafetyConfig: {sorted(remaining)}")
    return BfmV1Agent(cfg=bfm_cfg, safety_cfg=safety_cfg)


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclasses.dataclass
class DiveLowConfig:
    band_m: tuple = (150.0, 400.0)
    """Target altitude is drawn uniformly from this band at every reset."""
    gamma_per_m_deg: float = 1.0 / 12.0
    """Flight-path-angle command per metre of altitude error."""
    gamma_min_deg: float = -40.0
    gamma_max_deg: float = 20.0
    engage_range_m: float = 2500.0
    """Inside this range the vertical aim blends toward the enemy (clipped to engage_gamma)."""
    engage_gamma_deg: tuple = (-15.0, 30.0)
    descent_m_per_deg: float = 20.0
    floor_m: float = 170.0
    look_ahead_s: float = 6.0
    lead_s_per_km: float = 1.0
    max_g: float = 7.5
    roll_kp: float = 2.0
    """Aileron per radian of roll error (clipped to +-1)."""
    g_kp: float = 0.15
    g_ff: float = 0.07
    max_speed_mps: float = 260.0


class DiveLowAgent(Agent):
    """Scripted 'drag them to the deck' opponent (ICD obs only, 60 Hz).

    Guidance: desired flight direction = horizontal bearing to a lead point
    on the enemy, with a flight-path angle that holds a low target altitude;
    within ``engage_range_m`` the vertical angle blends toward the enemy.
    Control: roll the lift vector onto the desired direction, pull G in
    proportion to the angle off. Ground guard: if altitude or the
    ``look_ahead_s`` prediction drops below ``floor_m``, roll wings level and
    pull hard."""

    def __init__(self, cfg: Optional[DiveLowConfig] = None, seed: Optional[int] = None) -> None:
        self.cfg = cfg or DiveLowConfig()
        self._rng = np.random.default_rng(seed)
        self.target_alt_m = float(np.mean(self.cfg.band_m))

    def reset(self, side: int, init: InitInfo) -> None:
        self.target_alt_m = float(self._rng.uniform(*self.cfg.band_m))

    def act(self, obs: np.ndarray) -> np.ndarray:
        c = self.cfg
        roll, pitch, yaw = float(obs[3]), float(obs[4]), float(obs[5])
        alt_m = float(obs[2]) * FT2M
        vel = (float(obs[6]) * FPS2MPS, float(obs[7]) * FPS2MPS, float(obs[8]) * FPS2MPS)
        vt = float(obs[13]) * FPS2MPS
        g = float(obs[14])
        rel = rel_pos_ned_m(float(obs[0]), float(obs[1]), alt_m, float(obs[20]), float(obs[21]), float(obs[22]) * FT2M)
        evel = (float(obs[23]) * FPS2MPS, float(obs[24]) * FPS2MPS, float(obs[25]) * FPS2MPS)
        d = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)

        lead = c.lead_s_per_km * d / 1000.0
        aim = (rel[0] + evel[0] * lead, rel[1] + evel[1] * lead, rel[2] + evel[2] * lead)
        hdg = math.atan2(aim[1], aim[0])
        gamma = _clip((self.target_alt_m - alt_m) * c.gamma_per_m_deg, c.gamma_min_deg, c.gamma_max_deg)
        if d < c.engage_range_m:
            horiz = math.hypot(aim[0], aim[1])
            los_gamma = math.degrees(math.atan2(-aim[2], max(horiz, 1.0)))
            los_gamma = _clip(los_gamma, *c.engage_gamma_deg)
            w = _clip((c.engage_range_m - d) / (0.5 * c.engage_range_m), 0.0, 1.0)
            gamma = (1.0 - w) * gamma + w * los_gamma
        # never aim steeper than ~1 deg per 20 m of height above 100 m
        gamma = max(gamma, -max(alt_m - 100.0, 0.0) / c.descent_m_per_deg)
        gr = math.radians(gamma)
        want = (math.cos(gr) * math.cos(hdg), math.cos(gr) * math.sin(hdg), -math.sin(gr))

        predicted = alt_m - vel[2] * c.look_ahead_s
        guard = alt_m < c.floor_m or predicted < c.floor_m
        if guard:
            want = (vel[0], vel[1], -max(abs(vt), 1.0) * 0.5)  # climb ~27 deg along current track

        m = ned_to_body_matrix(roll, pitch, yaw)
        wb = (
            m[0][0] * want[0] + m[0][1] * want[1] + m[0][2] * want[2],
            m[1][0] * want[0] + m[1][1] * want[1] + m[1][2] * want[2],
            m[2][0] * want[0] + m[2][1] * want[1] + m[2][2] * want[2],
        )
        nb = math.sqrt(wb[0] ** 2 + wb[1] ** 2 + wb[2] ** 2) or 1.0
        off = math.acos(_clip(wb[0] / nb, -1.0, 1.0))  # angle off the nose, rad
        roll_err = math.atan2(wb[1], -wb[2])  # rotate about body x to put target 'up'
        small = _clip(math.degrees(off) / 8.0, 0.0, 1.0)
        level_err = -math.radians(roll)
        if guard and abs(roll) > 90.0:
            roll_err, target_g = level_err, 1.0
        elif guard:
            roll_err, target_g = level_err, c.max_g
        else:
            roll_err = small * roll_err + (1.0 - small) * 0.3 * level_err
            aligned = math.cos(_clip(roll_err, -math.pi, math.pi))
            target_g = 1.0 + (c.max_g - 1.0) * _clip(math.degrees(off) / 30.0, 0.0, 1.0) * max(aligned, 0.0)
        roll_cmd = _clip(c.roll_kp * roll_err, -1.0, 1.0)
        pull = _clip(c.g_ff * target_g + c.g_kp * (target_g - g), -0.5, 1.0)
        throttle = 0.2 if vt > c.max_speed_mps else 1.0
        return np.array([AILERON_ROLL_SIGN * roll_cmd, ELEVATOR_PULL_SIGN * pull, 0.0, throttle], dtype=np.float64)


SCRIPTED: Dict[str, Callable[..., Agent]] = {
    "straight": lambda seed=None: StraightAgent(),
    "a150": lambda seed=None: build_a150(),
    "dive_low": lambda seed=None: DiveLowAgent(seed=seed),
}


def build_scripted(name: str, seed: Optional[int] = None) -> Agent:
    if name == "korea":  # third-party sparring partner, imported lazily (see sparring.py)
        from .sparring import build_korea

        return build_korea(seed=seed)
    if name == "ace":  # sp-v6 P0 scripted opponent; lazy so a run without ace never loads selfplay/ace.py
        from .ace import build_ace

        return build_ace(seed=seed)
    if name not in SCRIPTED:
        raise ValueError(f"unknown scripted opponent {name!r}; choices {sorted(SCRIPTED) + ['ace', 'korea']}")
    return SCRIPTED[name](seed=seed)
