"""train.py --resume flag handling."""
from __future__ import annotations

import pytest

from selfplay import train


def test_resume_overrides_split_applied_and_ignored():
    args = train.parse_args(["--resume", "x.zip", "--lr", "1e-4", "--ent-coef", "0.01", "--clip-range", "0.1",
                             "--n-steps", "2048", "--gamma", "0.99", "--net", "64,64"])
    applied, ignored = train.resume_overrides(args)
    assert applied == {"lr": 1e-4, "ent_coef": 0.01, "clip_range": 0.1}
    assert ignored == ["n_steps", "gamma", "net"]
    assert train.resume_overrides(train.parse_args(["--resume", "x.zip"])) == ({}, [])


def test_apply_resume_overrides_changes_the_model():
    import torch
    from stable_baselines3 import PPO

    from selfplay.config import EnvConfig
    from selfplay.env import SelfPlayEnv

    model = PPO("MlpPolicy", SelfPlayEnv(EnvConfig(opening_preset="arena"), seed=0), n_steps=64, batch_size=64,
                device="cpu", policy_kwargs=dict(net_arch=[16], activation_fn=torch.nn.Tanh))
    train.apply_resume_overrides(model, {"lr": 1e-4, "ent_coef": 0.02, "clip_range": 0.1, "n_epochs": 3})
    assert model.lr_schedule(1.0) == pytest.approx(1e-4) and model.lr_schedule(0.3) == pytest.approx(1e-4)
    assert model.clip_range(1.0) == pytest.approx(0.1)
    assert model.ent_coef == 0.02 and model.n_epochs == 3
