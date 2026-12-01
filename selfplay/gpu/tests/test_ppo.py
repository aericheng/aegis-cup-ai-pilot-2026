"""6d-1: correctness checks of the GPU PPO (selfplay/gpu/ppo.py, selfplay/gpu/train_gpu.py).

1. test_export_numpy_policy: the exported npz loaded by NumpyPolicy gives the torch network's argmax and logits
   (|diff| <= 1e-5) on real observations; test_export_trace: diag6/trace.py flies it as ``label=path.npz+guard``.
2. test_gae_*: GAE / returns / the invalid-round mask against a plain per-game, per-step Python reference and
   SB3's RolloutBuffer.compute_returns_and_advantage, on data with rounds ending mid-rollout, a new round starting
   in the same step (auto reset) and invalid rounds.
3. test_init_and_loss_vs_sb3: initialisation and loss against an SB3 ActorCriticPolicy holding the same weights
   (evaluate_actions + SB3 PPO.train's loss lines), one Adam step with grad clipping compared parameter by parameter.
4. test_resume_equals_uninterrupted (CUDA): train_gpu.py run A (5 updates) vs run B (3 updates, final checkpoint,
   --resume to 5 updates): updates 4-5 must have identical losses and episode statistics.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_ppo.py -q -s
Writes selfplay/out/gpu/train/tests_ppo.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.actions import throttle_table  # noqa: E402
from selfplay.gpu import ppo as P  # noqa: E402
from selfplay.policy import NumpyPolicy  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
OUT = REPO / "selfplay" / "out" / "gpu" / "train"
TRAINED = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/pool/snap_000050000000.npz"   # a trained 3-level net
OBS_REF = REPO / "selfplay/out/gpu/ref/env_train/snapstoch.npz"
NVEC = [21, 21, 21, 3]
RESULTS = {}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed")


def _save():
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "tests_ppo.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(RESULTS)
    p.write_text(json.dumps(old, indent=1, default=float), encoding="utf-8", newline="\n")


def _scratch() -> Path:
    base = os.environ.get("PPO_TEST_TMP")
    return Path(tempfile.mkdtemp(prefix="ppo_test_", dir=base))


def _trained_model() -> P.ActorCritic:
    """ActorCritic whose actor carries a trained snapshot's weights (value net: random init)."""
    torch.manual_seed(0)
    m = P.ActorCritic(44, NVEC, (256, 256))
    pol = NumpyPolicy.load(TRAINED)
    lin = [mod for mod in m.mlp_extractor.policy_net if isinstance(mod, torch.nn.Linear)]
    with torch.no_grad():
        for mod, w, b in zip(lin, pol.weights, pol.biases):
            mod.weight.copy_(torch.as_tensor(w, dtype=torch.float32))
            mod.bias.copy_(torch.as_tensor(b, dtype=torch.float32))
        m.action_net.weight.copy_(torch.as_tensor(pol.act_w, dtype=torch.float32))
        m.action_net.bias.copy_(torch.as_tensor(pol.act_b, dtype=torch.float32))
    return m


def _real_obs(n: int = 20000) -> np.ndarray:
    with np.load(OBS_REF) as z:
        o = np.concatenate([z["obs"], z["e_obs"]])
    rng = np.random.default_rng(0)
    return o[rng.choice(len(o), n, replace=False)].astype(np.float32)


# ------------------------------------------------------------------ 1. export
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_export_numpy_policy(device):
    tmp = _scratch()
    res = {}
    for name, model in (("trained", _trained_model()), ("init", P.ActorCritic(44, NVEC, (256, 256)))):
        model = model.to(device)
        path = tmp / f"{name}.npz"
        P.to_numpy_policy(model, throttle_table(3)).save(path)
        pol = NumpyPolicy.load(path)
        assert pol.nvec == NVEC and pol.throttle_levels == (0.0, 0.5, 1.0)
        obs = _real_obs()
        lg_n = np.concatenate(pol.logits(obs), axis=-1)
        am_n = np.stack([np.argmax(x, -1) for x in pol.logits(obs)], 1)
        with torch.no_grad():
            # (a) the training network itself (float32), (b) the same weights evaluated in float64: (b) isolates
            # the export (layout, transposes, throttle axis) from float32 rounding of the 256-wide sums
            lg_32 = model.logits_only(torch.as_tensor(obs, device=device)).double().cpu().numpy()
            m64 = P.ActorCritic(44, NVEC, (256, 256)).to(device).double()
            m64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
            lg_64 = m64.logits_only(torch.as_tensor(obs, device=device).double()).cpu().numpy()
        r = {"rows": len(obs), "max_abs_logit": float(np.abs(lg_n).max())}
        for tag, lg_t in (("f32", lg_32), ("f64", lg_64)):
            am_t = model.argmax(torch.as_tensor(lg_t)).numpy()
            r[f"max_abs_logit_diff_{tag}"] = float(np.abs(lg_t - lg_n).max())
            r[f"argmax_rows_different_{tag}"] = int((am_t != am_n).any(1).sum())
        # the per-row act() path of NumpyPolicy (what the arena agent calls)
        act = np.stack([pol.act(o) for o in obs[:2000]])
        r["act_rows_different_2000"] = int((act != am_n[:2000]).any(1).sum())
        res[name] = r
        assert r["max_abs_logit_diff_f64"] <= 1e-5, (name, r)
        assert r["max_abs_logit_diff_f32"] <= 1e-5 * max(1.0, r["max_abs_logit"]), (name, r)
        assert r["argmax_rows_different_f32"] == 0 and r["argmax_rows_different_f64"] == 0, (name, r)
        assert r["act_rows_different_2000"] == 0, (name, r)
    RESULTS[f"export_{device}"] = res
    _save()


def test_export_trace():
    tmp = _scratch()
    path = tmp / "trained.npz"
    P.to_numpy_policy(_trained_model(), throttle_table(3)).save(path)
    r = subprocess.run([PY, "-B", str(REPO / "selfplay/diag6/trace.py"), "--run", "export_check",
                        "--L", f"t6d1={path}+guard", "--E", "straight", "--n-seeds", "1", "--workers", "2",
                        "--out-root", str(tmp / "traces")], cwd=str(REPO), capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp / "traces" / "export_check" / "results.json").read_text(encoding="utf-8"))
    assert len(res["games"]) == 2 and not res["errors"]
    assert res["sides"]["L"]["guard"] and res["sides"]["L"]["nvec"] == NVEC
    assert res["sides"]["L"]["throttle_levels"] == [0.0, 0.5, 1.0]
    RESULTS["export_trace"] = {"games": len(res["games"]), "results": [g["result"] for g in res["games"]],
                               "reasons": [g.get("reason") for g in res["games"]], "stdout": r.stdout.strip()[-300:]}
    _save()


# ------------------------------------------------------------------ 2. GAE
def _gae_data(T=48, G=64, seed=0):
    rng = np.random.default_rng(seed)
    rewards = rng.normal(size=(T, G)).astype(np.float32)
    values = rng.normal(size=(T, G)).astype(np.float32)
    dones = rng.random((T, G)) < 0.06                    # rounds end mid-rollout (auto reset in the same step)
    dones[5, :8] = True                                  # several games end in the same step
    dones[6, :4] = True                                  # ... and the new round ends after one step
    dones[T - 1, 8:16] = True                            # the last step ends the round (no bootstrap)
    invalid = dones & (rng.random((T, G)) < 0.3)         # some of those rounds are invalid
    invalid[6, 0] = True
    dones[:, 63] = False                                 # one game without any end in the rollout
    invalid[:, 63] = False
    last_values = rng.normal(size=G).astype(np.float32)
    return rewards, values, dones, invalid, last_values


def _gae_reference(rewards, values, dones, last_values, gamma, lam):
    """Per game, per step, by episode: delta = r + gamma * V(next) * [not done] - V; A = delta + gamma lam A'."""
    T, G = rewards.shape
    adv = np.zeros((T, G), dtype=np.float64)
    for g in range(G):
        a_next = 0.0
        for t in reversed(range(T)):
            if dones[t, g]:
                v_next, cont = 0.0, 0.0                 # terminal: no bootstrap, no carry from the next round
            else:
                v_next = float(last_values[g]) if t == T - 1 else float(values[t + 1, g])
                cont = 1.0
            delta = float(rewards[t, g]) + gamma * v_next * cont - float(values[t, g])
            a_next = delta + gamma * lam * cont * a_next
            adv[t, g] = a_next
    return adv, adv + values


def _invalid_reference(dones, invalid):
    T, G = dones.shape
    m = np.zeros((T, G), dtype=bool)
    for g in range(G):
        start = 0
        for t in range(T):
            if dones[t, g]:
                if invalid[t, g]:
                    m[start:t + 1, g] = True
                start = t + 1
    return m


def test_gae_vs_reference_and_sb3():
    from gymnasium import spaces
    from stable_baselines3.common.buffers import RolloutBuffer as SB3Buffer

    rewards, values, dones, invalid, last_values = _gae_data()
    gamma, lam = 0.995, 0.95
    adv, ret = P.compute_gae(torch.as_tensor(rewards), torch.as_tensor(values), torch.as_tensor(dones),
                             torch.as_tensor(last_values), gamma, lam)
    adv_r, ret_r = _gae_reference(rewards, values, dones, last_values, gamma, lam)
    d_ref = float(np.abs(adv.numpy() - adv_r).max())
    # SB3: episode_starts[t] = done[t-1] (the first step of the rollout: the previous rollout's last done)
    T, G = rewards.shape
    sb = SB3Buffer(T, spaces.Box(-5, 5, (44,), np.float32), spaces.MultiDiscrete(NVEC), device="cpu",
                   gae_lambda=lam, gamma=gamma, n_envs=G)
    starts = np.zeros((T, G), dtype=np.float32)
    starts[1:] = dones[:-1]
    for t in range(T):
        sb.add(np.zeros((G, 44), np.float32), np.zeros((G, 4), np.int64), rewards[t], starts[t],
               torch.as_tensor(values[t]), torch.zeros(G))
    sb.compute_returns_and_advantage(torch.as_tensor(last_values), dones[T - 1])
    d_sb3 = float(np.abs(adv.numpy() - sb.advantages).max())
    d_sb3_ret = float(np.abs(ret.numpy() - sb.returns).max())
    m = P.invalid_mask(torch.as_tensor(dones), torch.as_tensor(invalid)).numpy()
    m_ref = _invalid_reference(dones, invalid)
    RESULTS["gae"] = {"T": T, "G": G, "dones": int(dones.sum()), "invalid_rounds": int(invalid.sum()),
                      "max_abs_adv_vs_python_ref": d_ref, "max_abs_adv_vs_sb3": d_sb3,
                      "max_abs_returns_vs_sb3": d_sb3_ret, "returns_vs_ref": float(np.abs(ret.numpy() - ret_r).max()),
                      "invalid_mask_rows_different": int((m != m_ref).sum()), "dropped_samples": int(m.sum())}
    _save()
    assert d_ref < 1e-4 and d_sb3 == 0.0 and d_sb3_ret == 0.0
    assert (m == m_ref).all() and m.sum() > 0
    # the hand-checked corner: game 0 ends at step 5, the new round ends invalid at step 6 -> only step 6 dropped
    assert m[6, 0] and m[5, 0] == invalid[5, 0]


def test_gae_hand_example():
    """Two games, T = 3, gamma = 0.5, lam = 1: game 0 ends at step 1 (a new round starts at step 2)."""
    r = torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    v = torch.tensor([[10.0, 1.0], [20.0, 1.0], [40.0, 1.0]])
    d = torch.tensor([[False, False], [True, False], [False, False]])
    last = torch.tensor([8.0, 1.0])
    adv, ret = P.compute_gae(r, v, d, last, 0.5, 1.0)
    # game 0: returns: step 2 = 4 + .5*8 = 8; step 1 = 2 (terminal); step 0 = 1 + .5*2 = 2
    assert torch.allclose(ret[:, 0], torch.tensor([2.0, 2.0, 8.0]))
    # game 1: rewards 0, value 1, bootstrap 1: returns .5^3 * 1 at step 0 = .125, .25, .5
    assert torch.allclose(ret[:, 1], torch.tensor([0.125, 0.25, 0.5]))
    assert torch.allclose(adv, ret - v)


# ------------------------------------------------------------------ 3. init + loss vs SB3
def _sb3_policy():
    from gymnasium import spaces
    from stable_baselines3.common.policies import ActorCriticPolicy

    return ActorCriticPolicy(spaces.Box(-5.0, 5.0, (44,), np.float32), spaces.MultiDiscrete(NVEC),
                             lr_schedule=lambda _: 3e-4, net_arch=dict(pi=[256, 256], vf=[256, 256]),
                             activation_fn=torch.nn.Tanh)


def test_init_and_loss_vs_sb3():
    import torch.nn.functional as F

    from selfplay.train import init_throttle_bias

    res = {}
    # initialisation: same seed -> SB3 + train.py's throttle bias init vs ours
    torch.manual_seed(123)
    sb = _sb3_policy()
    init_throttle_bias(sb, 3)
    torch.manual_seed(123)
    mine = P.ActorCritic(44, NVEC, (256, 256))
    sd_s, sd_m = sb.state_dict(), mine.state_dict()
    assert set(sd_s) == set(sd_m), (set(sd_s) ^ set(sd_m))
    res["init_bit_identical_same_seed"] = all(torch.equal(sd_s[k], sd_m[k]) for k in sd_s)
    res["init_max_abs_diff"] = max(float((sd_s[k] - sd_m[k]).abs().max()) for k in sd_s)
    # loss on the same batch with the same (trained actor) weights
    torch.manual_seed(7)
    mine = _trained_model()
    sb = _sb3_policy()
    sb.load_state_dict(mine.state_dict())
    B = 4096
    obs = torch.as_tensor(_real_obs(B))
    rng = np.random.default_rng(3)
    acts = torch.as_tensor(np.stack([rng.integers(0, n, B) for n in NVEC], 1))
    with torch.no_grad():
        lg, _ = mine(obs)
        lp0, _ = mine.log_prob_entropy(lg, acts)
    old_logp = lp0 + torch.as_tensor(rng.normal(0, 0.3, B), dtype=torch.float32)   # ratios spread around 1
    adv = torch.as_tensor(rng.normal(0, 2, B), dtype=torch.float32)
    returns = torch.as_tensor(rng.normal(0, 3, B), dtype=torch.float32)
    cfg = P.PPOConfig()
    # SB3: evaluate_actions + PPO.train loss lines (stable_baselines3/ppo/ppo.py:213-256, 2.4.0)
    values, log_prob, entropy = sb.evaluate_actions(obs, acts)
    values = values.flatten()
    a = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = torch.exp(log_prob - old_logp)
    pl = -torch.min(a * ratio, a * torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range)).mean()
    vl = F.mse_loss(returns, values)
    el = -torch.mean(entropy)
    loss_s = pl + cfg.ent_coef * el + cfg.vf_coef * vl
    out = P.ppo_loss(mine, obs, acts, old_logp, adv, returns, cfg)
    with torch.no_grad():
        lg_m, v_m = mine(obs)
        lp_m, ent_m = mine.log_prob_entropy(lg_m, acts)
    rel = lambda x, y: float(abs(float(x) - float(y)) / max(abs(float(y)), 1e-12))
    res["evaluate_actions_max_abs"] = {"values": float((v_m - values).abs().max()),
                                       "log_prob": float((lp_m - log_prob).abs().max()),
                                       "entropy": float((ent_m - entropy).abs().max())}
    res["loss_rel_diff"] = {"policy_loss": rel(out["policy_loss"], pl), "value_loss": rel(out["value_loss"], vl),
                            "entropy_loss": rel(out["entropy_loss"], el), "loss": rel(out["loss"], loss_s)}
    res["loss_values"] = {"policy_loss": float(pl), "value_loss": float(vl), "entropy_loss": float(el)}
    # one optimiser step each (Adam eps 1e-5 = SB3's optimizer, grad clip 0.5)
    opt_m = P.make_optimizer(mine, cfg)
    opt_s = sb.optimizer
    assert opt_s.defaults["eps"] == 1e-5 and abs(opt_s.defaults["lr"] - cfg.lr) < 1e-12
    opt_m.zero_grad()
    out["loss"].backward()
    gn_m = float(torch.nn.utils.clip_grad_norm_(mine.parameters(), cfg.max_grad_norm))
    opt_m.step()
    opt_s.zero_grad()
    loss_s.backward()
    gn_s = float(torch.nn.utils.clip_grad_norm_(sb.parameters(), cfg.max_grad_norm))
    opt_s.step()
    sd_s, sd_m = sb.state_dict(), mine.state_dict()
    res["grad_norm"] = {"mine": gn_m, "sb3": gn_s}
    res["after_step_max_abs_param_diff"] = max(float((sd_s[k] - sd_m[k]).abs().max()) for k in sd_s)
    RESULTS["sb3"] = res
    _save()
    for k, v in res["evaluate_actions_max_abs"].items():
        assert v <= 1e-5, (k, v)
    for k, v in res["loss_rel_diff"].items():
        assert v <= 1e-5, (k, v)
    assert abs(gn_m - gn_s) <= 1e-5 * gn_s
    assert res["after_step_max_abs_param_diff"] <= 1e-6


# ------------------------------------------------------------------ 4. resume
def _train(args, cwd):
    r = subprocess.run([PY, "-B", str(REPO / "selfplay/gpu/train_gpu.py")] + args, cwd=str(cwd),
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r


def _rows(run_dir: Path):
    return [json.loads(x) for x in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()]


@cuda
def test_resume_equals_uninterrupted():
    tmp = _scratch()
    # the P0-b env config with 3 s rounds: every round ends (timeout) after 30 decision steps, so the 5 updates x
    # 16 steps see two full rounds per game, the resume point (step 48) is in the middle of the second one, and
    # PFSP counts / outcome statistics are exercised across the resume
    cfg = json.loads((REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/config.json").read_text(encoding="utf-8"))
    cfg["env"]["round_seconds"] = 3.0
    (tmp / "env3s.json").write_text(json.dumps(cfg), encoding="utf-8")
    common = ["--out-root", str(tmp), "--seed", "5", "--n-games", "512", "--n-steps", "16", "--batch-size", "2048",
              "--n-epochs", "2", "--snapshot-every", "4096", "--save-every", "100000000",
              "--env-config", str(tmp / "env3s.json")]
    per_upd = 512 * 16
    _train(["--run", "A", "--total-samples", str(5 * per_upd)] + common, REPO)
    _train(["--run", "B", "--total-samples", str(3 * per_upd)] + common, REPO)
    _train(["--resume", str(tmp / "B"), "--total-samples", str(5 * per_upd)], REPO)
    ra, rb = _rows(tmp / "A"), _rows(tmp / "B")
    assert [r["n_updates"] for r in rb] == [1, 2, 3, 4, 5]
    keys = [k for k in ra[0] if k.startswith("train/")]
    diffs = {}
    for i in range(5):
        diffs[i + 1] = {k: (ra[i][k] == rb[i][k]) or (np.isnan(ra[i][k]) and np.isnan(rb[i][k])) for k in keys}
        diffs[i + 1]["ep"] = ra[i]["ep"] == rb[i]["ep"]
        diffs[i + 1]["samples"] = ra[i]["samples"] == rb[i]["samples"]
    pa = sorted(p.name for p in (tmp / "A" / "pool").glob("*.npz"))
    pb = sorted(p.name for p in (tmp / "B" / "pool").glob("*.npz"))
    same_snaps = all(NumpyPolicy.load(tmp / "A" / "pool" / n).act_w.tobytes()
                     == NumpyPolicy.load(tmp / "B" / "pool" / n).act_w.tobytes() for n in pa)
    RESULTS["resume"] = {"equal_fields_per_update": diffs, "pool_A": pa, "pool_B": pb, "snapshots_identical": same_snaps,
                         "episodes_per_update": [r["ep"]["episodes"] for r in ra],
                         "losses_A": [{k: ra[i][k] for k in ("train/policy_loss", "train/value_loss",
                                                            "train/entropy_loss")} for i in range(5)]}
    _save()
    for i in (4, 5):
        assert all(diffs[i].values()), diffs[i]
    assert pa == pb and same_snaps
    assert sum(r["ep"]["episodes"] for r in ra[3:]) > 0
