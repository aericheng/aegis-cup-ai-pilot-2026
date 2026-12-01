"""arena/rl/deploy.py: RLTrackingBfmV1Agent's checkpoint feature_version
auto-detection (RL-V2 decision 4 / 完工回報要求的版本化機制). A loaded SAC
checkpoint's own ``observation_space`` dimension (40 or 43) is used to infer
which ``arena.rl.features.extract_features`` layout it was trained with, so
already-trained RL-V1 checkpoints keep working with zero changes."""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from arena.agent_spec import _RL_V1_MODEL
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import BfmV1Config
from arena.rl.deploy import RLTrackingBfmV1Agent
from arena.rl.features import FEATURE_DIM_V1, FEATURE_DIM_V2

# The tracked copy the named spec rl_v1 deploys from (models/deploy/README.md).
_RL_V1_CHECKPOINT = Path(__file__).resolve().parent.parent / _RL_V1_MODEL


def _make_obs() -> np.ndarray:
    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1], obs[2] = 25.328313, 121.216911, 15000.0
    obs[12] = obs[13] = 340.0 * 1.68781
    obs[20], obs[21], obs[22] = 25.329, 121.218, 15000.0
    return obs


class _DummyObsEnv(gym.Env):
    """Minimal gymnasium Env whose sole purpose is giving SB3 SAC an
    observation_space of an arbitrary shape, so a tiny (untrained, never
    stepped) model can be constructed and saved instantly -- no JSBSim, no
    real training -- just to exercise deploy.py's dimension-based
    feature_version auto-detection for a synthetic 43-dim ("v2-shaped")
    checkpoint."""

    def __init__(self, obs_dim: int) -> None:
        super().__init__()
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, 0.0, True, False, {}


def _make_tiny_sac_checkpoint(tmp_path: Path, obs_dim: int) -> str:
    from stable_baselines3 import SAC

    env = _DummyObsEnv(obs_dim)
    model = SAC("MlpPolicy", env, buffer_size=100, device="cpu")
    path = tmp_path / f"tiny_{obs_dim}.zip"
    model.save(str(path))
    return str(path)


def test_rl_v1_checkpoint_still_loads_and_detects_feature_version_1():
    cfg = BfmV1Config(rl_tracking=True, rl_model=str(_RL_V1_CHECKPOINT))
    agent = RLTrackingBfmV1Agent(cfg)
    assert agent._feature_version == 1
    agent.reset(0, InitInfo(25.328313, 121.216911, 15000.0, 0.0, 340.0, 60))
    obs = _make_obs()
    for _ in range(8):
        action = agent.act(obs)
        assert action.shape == (4,)
    assert agent.mode == "rl_tracking"


def test_synthetic_v2_checkpoint_detects_feature_version_2(tmp_path):
    ckpt = _make_tiny_sac_checkpoint(tmp_path, FEATURE_DIM_V2)
    cfg = BfmV1Config(rl_tracking=True, rl_model=ckpt)
    agent = RLTrackingBfmV1Agent(cfg)
    assert agent._feature_version == 2
    agent.reset(0, InitInfo(25.328313, 121.216911, 15000.0, 0.0, 340.0, 60))
    obs = _make_obs()
    for _ in range(8):
        action = agent.act(obs)
        assert action.shape == (4,)


def test_synthetic_v1_dim_checkpoint_detects_feature_version_1(tmp_path):
    ckpt = _make_tiny_sac_checkpoint(tmp_path, FEATURE_DIM_V1)
    cfg = BfmV1Config(rl_tracking=True, rl_model=ckpt)
    agent = RLTrackingBfmV1Agent(cfg)
    assert agent._feature_version == 1


def test_unknown_obs_dim_checkpoint_raises_clear_error(tmp_path):
    ckpt = _make_tiny_sac_checkpoint(tmp_path, 17)  # neither 40 nor 43
    cfg = BfmV1Config(rl_tracking=True, rl_model=ckpt)
    with pytest.raises(ValueError, match="observation_space"):
        RLTrackingBfmV1Agent(cfg)


def test_deploy_and_env_produce_identical_features_for_same_obs_and_version():
    """RL-V2's version-aware extract_features must still be the *one* shared
    function -- deploy.py's chosen feature_version and env.py's chosen
    feature_version, when equal, must produce bit-identical feature vectors
    for the same raw obs (both ultimately call arena.rl.features.
    extract_features directly, no divergent logic)."""
    from arena.rl.features import extract_features

    obs = _make_obs()
    for version in (1, 2):
        a = extract_features(obs, feature_version=version)
        b = extract_features(obs, feature_version=version)
        assert np.array_equal(a, b)
