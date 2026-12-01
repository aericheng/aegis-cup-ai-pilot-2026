"""RL-tracking BfmV1 deployment wrapper (docs/rl-spec.md §8).

Loads a frozen SB3 SAC checkpoint and drives ``BfmV1Agent``'s
``rl_tracking``/``rl_throttle`` interception point, managing the 4-tick
decision hold *internally* so this class is a complete, standalone
``Agent`` -- usable directly by ``arena.match.run_round`` /
``player/player_bfm.py --agent-spec`` / ``tools/eval_gate.py``, exactly like
any other agent, with no external RL-env loop required. Also what
``arena/rl/opponent_pool.py``'s self-play checkpoints resolve to once
``arena.agent_spec.build_light_agent`` actually builds one of its sampled
specs.

stable_baselines3 is imported lazily (inside ``__init__``), not at module
load time, so importing this module -- which only happens from inside
``arena/agent_spec.py``'s ``build_bfm_v1``, itself only when a spec string
sets ``bfm_v1``'s ``rl_model`` field -- never requires torch/SB3 unless a
checkpoint is actually being loaded (same constraint ``arena/agent_spec.py``
module docstring states for ``player_bfm.py --agent-spec``: the light
rule-based agents must stay usable without torch installed).

RL-V2 versioning (2026-09-30): a checkpoint's ``feature_version`` (which of
``arena.rl.features.extract_features``'s obs layouts it was trained on) is
auto-detected from the loaded model's own ``observation_space`` dimension
(40 -> v1, 43 -> v2, see ``_OBS_DIM_TO_FEATURE_VERSION`` below) rather than
a separate sidecar config file -- keeps every checkpoint self-describing and
requires zero changes to already-trained checkpoints like
``runs/rl/rl-v1-1m-2026-09-30/final_model.zip``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..agents.base import Agent, InitInfo
from ..agents.bfm_v1 import BfmV1Agent, BfmV1Config
from ..agents.safety import SafetyConfig
from .action import map_action
from .features import FEATURE_DIM_V1, FEATURE_DIM_V2, extract_features

TICKS_PER_DECISION = 4  # spec §2: 15 Hz decision rate at sim_hz=60

# RL-V2 decision 4 / 完工回報要求的版本化機制: a loaded SAC checkpoint's own
# ``observation_space`` dimension (40 or 43) unambiguously identifies which
# ``feature_version`` it was trained with -- chosen over an explicit sidecar
# config file because (a) the checkpoint is then fully self-describing, no
# extra bookkeeping file that could drift out of sync if the .zip is moved/
# renamed; (b) it costs nothing extra to check (the observation_space is
# already loaded as part of ``SAC.load()``); (c) it keeps the already-
# trained rl-v1-1m-2026-09-30/final_model.zip (40-dim, feature_version=1)
# loadable with zero changes. This only works because the two versions'
# dimensions happen to be distinct (40 vs 43); if a future feature_version
# ever collided with an existing one's dimension, this scheme would need to
# switch to reading a version tag stored alongside the checkpoint instead.
_OBS_DIM_TO_FEATURE_VERSION = {FEATURE_DIM_V1: 1, FEATURE_DIM_V2: 2}


class RLTrackingBfmV1Agent(Agent):
    """Wraps a ``BfmV1Agent`` (``cfg.rl_tracking=True``) plus a frozen SAC
    policy loaded from ``cfg.rl_model``. Every ``TICKS_PER_DECISION``-th
    tick (starting with the very first tick after ``reset()``) recomputes
    the action from the current obs; the other ticks reuse the cached
    action -- spec §2 "action 保持 4 tick" (the hold itself lives in
    ``_BfmV1Core.set_rl_action``'s ``self._state``, see its docstring; this
    class is just the thing that decides *when* to call it)."""

    def __init__(
        self,
        bfm_cfg: BfmV1Config,
        safety_cfg: Optional[SafetyConfig] = None,
        device: str = "cpu",
    ) -> None:
        if not bfm_cfg.rl_tracking:
            raise ValueError("RLTrackingBfmV1Agent requires cfg.rl_tracking=True")
        if not bfm_cfg.rl_model:
            raise ValueError("RLTrackingBfmV1Agent requires cfg.rl_model (checkpoint path)")
        from stable_baselines3 import SAC  # lazy import, see module docstring

        self._agent = BfmV1Agent(cfg=bfm_cfg, safety_cfg=safety_cfg)
        self._rl_throttle = bool(bfm_cfg.rl_throttle)
        # Self-play/eval opponents run on CPU by design, same as
        # arena/agents/official_sac.py's OfficialSACAgent -- keeps the GPU
        # free for whichever SAC model tools/train_rl.py is actively
        # training in the main process.
        self._model = SAC.load(bfm_cfg.rl_model, device=device)
        obs_dim = int(self._model.observation_space.shape[0])
        if obs_dim not in _OBS_DIM_TO_FEATURE_VERSION:
            raise ValueError(
                f"loaded SAC checkpoint {bfm_cfg.rl_model!r}'s observation_space "
                f"dim {obs_dim} doesn't match any known feature_version "
                f"({_OBS_DIM_TO_FEATURE_VERSION}) -- was it trained with a "
                f"feature extractor other than arena.rl.features.extract_features?"
            )
        self._feature_version = _OBS_DIM_TO_FEATURE_VERSION[obs_dim]
        self._tick = 0

    def reset(self, side: int, init: InitInfo) -> None:
        self._agent.reset(side, init)
        self._tick = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self._tick % TICKS_PER_DECISION == 0:
            features = extract_features(obs, feature_version=self._feature_version)
            raw_action, _ = self._model.predict(features, deterministic=True)
            target_g, roll_error_deg, throttle = map_action(raw_action)
            self._agent.set_rl_action(target_g, roll_error_deg, throttle if self._rl_throttle else None)
        self._tick += 1
        return self._agent.act(obs)

    @property
    def stats(self):
        return self._agent.stats

    @property
    def mode(self) -> str:
        return self._agent.mode
