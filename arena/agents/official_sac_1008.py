"""OfficialSAC1008Agent: the 2026-10-08 package's official SAC checkpoint
(``model/jsbsim_sac_140800000_steps.zip``) driven via that package's own
``player1_Loadmodel.py`` ``get_state()``/``process_joystick_action()``.

Same technique as ``official_sac.py`` (standalone importlib load, per-instance
copy of the module's global state saved/restored around every call, CPU-only
inference) but pointed at the unzipped 10/08 package under ``pkg1008/``. The
two packages' ``player1_Loadmodel.py`` differ only in the ``MODEL_PATH`` line
(docs/package-diff-2026-10-08.md), yet the 10/08 file is the one loaded here,
so the pre/post-processing always comes from the same package as the weights.
The module is imported lazily (first instantiation) so that importing arena
does not require ``pkg1008/`` to exist.
"""
from __future__ import annotations

import importlib.util
from typing import Optional

import numpy as np
from stable_baselines3 import SAC

from ..paths import OFFICIAL_1008_MODEL_PATH, PLAYER1_1008_LOADMODEL_PATH
from .base import Agent, InitInfo

_player1 = None


def _load_player1_module():
    global _player1
    if _player1 is None:
        spec = importlib.util.spec_from_file_location(
            "_official_1008_player1_loadmodel", PLAYER1_1008_LOADMODEL_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _player1 = module
    return _player1


class OfficialSAC1008Agent(Agent):
    """Each instance keeps its own (prev_distance_m, last_actual_action)
    outside the official module and swaps them into its globals around every
    call, so several instances (e.g. self-play) stay isolated.
    """

    def __init__(self) -> None:
        self._player1 = _load_player1_module()
        self._model = SAC.load(str(OFFICIAL_1008_MODEL_PATH), device="cpu")
        self._last_actual_action = np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float64)
        self._prev_distance_m: Optional[float] = None

    def reset(self, side: int, init: InitInfo) -> None:
        self._last_actual_action = np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float64)
        self._prev_distance_m = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._player1.last_actual_action = self._last_actual_action
        self._player1.prev_distance_m = self._prev_distance_m

        obs32 = np.asarray(obs, dtype=np.float32)  # matches receive_observation()'s cast
        state = self._player1.get_state(obs32)
        action, _ = self._model.predict(state, deterministic=True)
        processed = self._player1.process_joystick_action(action, obs32)

        self._last_actual_action = np.asarray(self._player1.last_actual_action, dtype=np.float64)
        self._prev_distance_m = self._player1.prev_distance_m
        return np.asarray(processed, dtype=np.float64)
