"""MultiDiscrete(4 x 21) -> DualSim control-surface commands.

Each channel is first mapped to a *semantic* value -- roll > 0 means "roll
right", pitch > 0 means "pull (nose up)", yaw > 0 means "nose right",
throttle in [0, 1] -- and only then converted to raw JSBSim commands through
the measured sign constants in ``arena/agents/directions.py`` (never
guessed here):

    aileron  = AILERON_ROLL_SIGN  * roll    (+aileron  -> +p, rolls right)
    elevator = ELEVATOR_PULL_SIGN * pitch   (-elevator -> nose up)
    rudder   = RUDDER_YAW_SIGN    * yaw     (+rudder   -> nose left, so yaw>0 -> rudder<0)
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN, RUDDER_YAW_SIGN

from .config import N_BINS

CENTER = (N_BINS - 1) // 2  # bin 10 = neutral stick

# throttle axis with fewer bins: number of bins -> throttle command of each bin
THROTTLE_TABLES = {3: (0.0, 0.5, 1.0)}  # idle / military power / full afterburner


def throttle_table(n_levels: Optional[int]) -> Optional[Tuple[float, ...]]:
    """EnvConfig.throttle_levels -> the command of each throttle bin; None (the 21-bin axis) -> None."""
    if n_levels is None:
        return None
    try:
        return THROTTLE_TABLES[int(n_levels)]
    except KeyError:
        raise ValueError(f"unsupported throttle_levels={n_levels!r}; supported: None (21 bins) or "
                         f"{sorted(THROTTLE_TABLES)}") from None


def bins_to_semantic(bins: Sequence[int], curve: float = 1.5,
                     throttle_levels: Optional[Sequence[float]] = None) -> Tuple[float, float, float, float]:
    """bins (roll, pitch, yaw, throttle), each 0..20 -> semantic (roll, pitch, yaw in [-1,1]; throttle in [0,1]).

    ``throttle_levels`` None: the throttle bin is 0..20 and the command bin / 20 (sp-v1..v5). Otherwise
    it is the command of each throttle bin (``throttle_table``, e.g. (0.0, 0.5, 1.0) for 3 bins)."""
    out = []
    for k in range(3):
        x = (int(bins[k]) - CENTER) / CENTER
        out.append(float(np.sign(x) * abs(x) ** curve))
    if throttle_levels is None:
        out.append(int(bins[3]) / (N_BINS - 1))
    else:
        b = int(bins[3])
        if not 0 <= b < len(throttle_levels):
            raise IndexError(f"throttle bin {b} outside 0..{len(throttle_levels) - 1}")
        out.append(float(throttle_levels[b]))
    return out[0], out[1], out[2], out[3]


def semantic_to_surfaces(roll: float, pitch: float, yaw: float, throttle: float) -> np.ndarray:
    return np.array(
        [AILERON_ROLL_SIGN * roll, ELEVATOR_PULL_SIGN * pitch, RUDDER_YAW_SIGN * yaw, throttle],
        dtype=np.float64,
    )


def semantic_to_bins(roll: float, pitch: float, yaw: float, throttle: float, curve: float = 1.5) -> np.ndarray:
    """Inverse of ``bins_to_semantic`` (nearest bin); used by tests and scripted helpers."""
    out = []
    for v in (roll, pitch, yaw):
        x = float(np.sign(v) * abs(v) ** (1.0 / curve))
        out.append(int(np.clip(round(x * CENTER + CENTER), 0, N_BINS - 1)))
    out.append(int(np.clip(round(throttle * (N_BINS - 1)), 0, N_BINS - 1)))
    return np.array(out, dtype=np.int64)


def bins_to_surfaces(bins: Sequence[int], curve: float = 1.5,
                     throttle_levels: Optional[Sequence[float]] = None) -> np.ndarray:
    return semantic_to_surfaces(*bins_to_semantic(bins, curve, throttle_levels))
