"""RL action mapping (docs/rl-spec.md §2): the SAC policy's raw
tanh-squashed action in [-1, 1]^3 -> physical (target_g, roll_error_deg,
throttle) that ``arena/agents/bfm_v1.py``'s ``set_rl_action`` expects.
Pure/no torch -- shared by the training env and the deployment wrapper."""
from __future__ import annotations

from typing import Tuple

import numpy as np

# spec §2 mapping table.
TARGET_G_RANGE: Tuple[float, float] = (0.0, 7.0)
ROLL_ERROR_DEG_RANGE: Tuple[float, float] = (-60.0, 60.0)
THROTTLE_RANGE: Tuple[float, float] = (0.0, 1.0)

ACTION_DIM = 3


def _lerp(x: float, lo: float, hi: float) -> float:
    """x in [-1, 1] -> [lo, hi], linear (spec §2)."""
    x = float(np.clip(x, -1.0, 1.0))
    return lo + (x + 1.0) * 0.5 * (hi - lo)


def map_action(raw_action: np.ndarray) -> Tuple[float, float, float]:
    """``raw_action``: shape (3,), already in [-1, 1] (SB3's SAC policy
    applies the tanh squashing itself -- spec §2 "輸出3維，經tanh落在
    [-1,1]，線性映射如下"). Returns ``(target_g, roll_error_deg, throttle)``
    in their physical ranges, ready for ``BfmV1Agent.set_rl_action``."""
    raw = np.asarray(raw_action, dtype=np.float64).reshape(ACTION_DIM)
    target_g = _lerp(raw[0], *TARGET_G_RANGE)
    roll_error_deg = _lerp(raw[1], *ROLL_ERROR_DEG_RANGE)
    throttle = _lerp(raw[2], *THROTTLE_RANGE)
    return target_g, roll_error_deg, throttle
