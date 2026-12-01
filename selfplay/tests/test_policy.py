"""NumpyPolicy == SB3 actor; deploy PolicyAgent == env decisions; snapshot opponents."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.referee import Referee
from arena.sim import DualSim
from selfplay.config import EnvConfig, OpponentMix
from selfplay.env import SelfPlayEnv, make_init_infos
from selfplay.features import OBS_DIM
from selfplay.policy import NumpyPolicy, PolicyAgent


@pytest.fixture(scope="module")
def ppo_and_policy():
    from stable_baselines3 import PPO

    env = SelfPlayEnv(EnvConfig(opening_preset="arena"), seed=0)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, seed=3, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh))
    with torch.no_grad():  # make the actor non-trivial (default init gives near-uniform logits)
        for p in model.policy.mlp_extractor.policy_net.parameters():
            p.add_(torch.randn_like(p) * 0.3)
        model.policy.action_net.weight.mul_(50.0)
    return model, NumpyPolicy.from_sb3(model.policy)


def test_numpy_policy_matches_sb3(ppo_and_policy, tmp_path):
    model, pol = ppo_and_policy
    path = tmp_path / "p.npz"
    pol.save(path)
    pol2 = NumpyPolicy.load(path)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, size=(32, OBS_DIM)).astype(np.float32)
    act_sb3, _ = model.predict(obs, deterministic=True)
    for i in range(len(obs)):
        np.testing.assert_array_equal(pol2.act(obs[i], deterministic=True), act_sb3[i])
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(obs))
        ref = torch.cat([d.logits for d in dist.distribution], dim=-1).numpy()
    mine = np.concatenate([np.concatenate(pol2.logits(o)) for o in obs]).reshape(ref.shape)
    # SB3 normalises logits (log-softmax) per sub-distribution; compare after the same normalisation
    splits = np.cumsum(pol2.nvec)[:-1]
    for a, b in zip(np.split(ref, splits, axis=1), np.split(mine, splits, axis=1)):
        b = b - np.log(np.exp(b - b.max(1, keepdims=True)).sum(1, keepdims=True)) - b.max(1, keepdims=True)
        np.testing.assert_allclose(a, b, atol=1e-4)


def test_policy_agent_reproduces_env_decisions(ppo_and_policy):
    """The deploy path (60 Hz ICD obs only, own cone time / threat proxy
    tracked by the agent itself) must take the same decisions as the policy
    acting through SelfPlayEnv on the same round."""
    _, pol = ppo_and_policy
    seed = 21
    env = SelfPlayEnv(EnvConfig(opening_preset="host_1008", learner_side="a"), seed=0)
    obs, _ = env.reset(options={"opponent": "straight", "sim_seed": seed})
    env_bins = []
    for _ in range(300):
        b = pol.act(obs, deterministic=True)
        env_bins.append(b)
        obs, _, term, _, _ = env.step(b)
        if term:
            break

    cfg = ArenaConfig(opening_preset="host_1008")
    sim = DualSim(cfg)
    pa, pb = sim.reset(seed=seed)
    ref = Referee(cfg)
    ia, ib = make_init_infos(sim, cfg, pa, pb)
    agent = PolicyAgent(pol)
    agent.reset(0, ia)
    opp = StraightAgent()
    opp.reset(1, ib)
    dep_bins = []
    for tick in range(len(env_bins) * 6):
        oa = sim.icd_obs("a")
        cmd = agent.act(oa)
        if tick % 6 == 0:
            dep_bins.append(agent._last_bins.copy())
        sim.step(cmd, opp.act(sim.icd_obs("b")))
        if ref.step(sim.aircraft_state("a"), sim.aircraft_state("b"), cfg.dt) is not None:
            break
    n = min(len(env_bins), len(dep_bins))
    same = sum(np.array_equal(env_bins[i], dep_bins[i]) for i in range(n))
    assert n >= 100
    assert same == n, f"{same}/{n} decisions identical"


def test_snapshot_opponent_in_pool(ppo_and_policy, tmp_path):
    _, pol = ppo_and_policy
    pool = tmp_path / "pool"
    pool.mkdir()
    pol.save(pool / "snap_000000000000.npz")
    env = SelfPlayEnv(EnvConfig(opening_preset="arena", pool_dir=str(pool),
                                opponents=OpponentMix(selfplay=1.0, straight=0, a150=0, dive_low=0)), seed=0)
    obs, info = env.reset()
    assert info["opponent"] == "snap:snap_000000000000"
    assert env.opp_policy is not None
    for _ in range(30):
        obs, r, term, _, _ = env.step(env.action_space.sample())
        assert np.isfinite(r)
        if term:
            break
