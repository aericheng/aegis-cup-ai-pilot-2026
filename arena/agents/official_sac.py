"""OfficialSACAgent: official SAC checkpoint driven via player1_Loadmodel's
get_state()/process_joystick_action(), imported (never modified) by loading
the file standalone via importlib (same technique as arena.sim, avoids the
envs.jsbsimEnv package import side effects — though player1_Loadmodel.py
does not depend on envs.jsbsimEnv at all, this keeps the loading strategy
consistent and avoids sys.path mutation).

Inference is pinned to CPU: the local GPU is occupied by an unrelated
training job that arena must not touch (task constraint).
"""
from __future__ import annotations

import importlib.util
from typing import Optional

import numpy as np
from stable_baselines3 import SAC

from ..paths import AIRCOMBAT_DIR, OFFICIAL_MODEL_PATH
from .base import Agent, InitInfo


def _load_player1_module():
    module_path = AIRCOMBAT_DIR / "player1_Loadmodel.py"
    spec = importlib.util.spec_from_file_location("_official_player1_loadmodel", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_player1 = _load_player1_module()


class OfficialSACAgent(Agent):
    """Each instance keeps its own (prev_distance_m, last_actual_action)
    outside the official module, save/restoring them into the official
    module's globals around every call — get_state()/process_joystick_action()
    read/write those as module-level state, so this keeps multiple instances
    (e.g. self-play) isolated without touching the official file.
    """

    def __init__(self) -> None:
        self._model = SAC.load(str(OFFICIAL_MODEL_PATH), device="cpu")
        self._last_actual_action = np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float64)
        self._prev_distance_m: Optional[float] = None

    def reset(self, side: int, init: InitInfo) -> None:
        self._last_actual_action = np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float64)
        self._prev_distance_m = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        _player1.last_actual_action = self._last_actual_action
        _player1.prev_distance_m = self._prev_distance_m

        obs32 = np.asarray(obs, dtype=np.float32)  # matches receive_observation()'s cast
        state = _player1.get_state(obs32)
        action, _ = self._model.predict(state, deterministic=True)
        processed = _player1.process_joystick_action(action, obs32)

        self._last_actual_action = np.asarray(_player1.last_actual_action, dtype=np.float64)
        self._prev_distance_m = _player1.prev_distance_m
        return np.asarray(processed, dtype=np.float64)
