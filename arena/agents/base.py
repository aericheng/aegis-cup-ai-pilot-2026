"""Agent interface (docs/arena-spec.md §4)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class InitInfo:
    """What an agent is told about its own starting condition at reset.

    Intentionally excludes the enemy's plan — an agent only ever gets the
    enemy through the 6-field ICD subset in ``obs``, same as the real
    competition.
    """

    lat_deg: float
    lon_deg: float
    alt_ft: float
    psi_deg: float
    speed_kts: float
    sim_hz: int


class Agent(ABC):
    """side: 0 for 'a', 1 for 'b'."""

    @abstractmethod
    def reset(self, side: int, init: InitInfo) -> None: ...

    @abstractmethod
    def act(self, obs: np.ndarray) -> np.ndarray:
        """obs: shape (26,), float64, ICD order/units (feet, fps, deg, rad/s, G).
        Returns (aileron, elevator, rudder, throttle); first three in
        [-1, 1], throttle in [0, 1]."""
        ...
