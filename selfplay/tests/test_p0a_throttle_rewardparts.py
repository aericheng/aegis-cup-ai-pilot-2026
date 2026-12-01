"""P0-a: three-bin throttle (EnvConfig.throttle_levels = 3) and reward-part logging (log_reward_parts).

Both switches default to OFF; ``test_regress_golden.py`` pins that the OFF behaviour is bit-identical to the
pre-P0-a code. Everything here is about the ON behaviour and the guard rails around it.
"""
from __future__ import annotations

import csv
import itertools
import json
import shutil
import subprocess
import sys
import types
import uuid
from pathlib import Path

import numpy as np
import pytest

from selfplay import regress, train
from selfplay.actions import CENTER, bins_to_semantic, throttle_table
from selfplay.config import (N_BINS, REWARD_PART_FIELDS, EnvConfig, OpponentMix, RewardConfig,
                             env_config_from_dict, to_jsonable)
from selfplay.env import SelfPlayEnv
from selfplay.features import OBS_DIM
from selfplay.policy import NumpyPolicy, PolicyAgent

REPO = Path(__file__).resolve().parents[2]
TMP_ROOT = REPO / "selfplay" / "out" / "sp-v6-p0" / "tmp_item26"
NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])
DIVE = np.array([CENTER, 8, CENTER, 14])
LEVELS3 = (0.0, 0.5, 1.0)
CLASSIC_KEYS = {"w0", "b0", "act_w", "act_b", "nvec", "activation", "n_layers"}


def _old_decode(bins, curve=1.5):
    """The pre-P0-a bins_to_semantic, copied verbatim."""
    out = []
    for k in range(3):
        x = (int(bins[k]) - CENTER) / CENTER
        out.append(float(np.sign(x) * abs(x) ** curve))
    out.append(int(bins[3]) / (N_BINS - 1))
    return out[0], out[1], out[2], out[3]


def _const_policy(bias_bins, n_throttle=N_BINS, levels=None, hidden=8):
    """A policy that always outputs ``bias_bins`` (zero weights, +10 logit on that bin of each axis)."""
    nvec = [N_BINS] * 3 + [n_throttle]
    act_b = np.zeros(sum(nvec))
    off = np.concatenate([[0], np.cumsum(nvec)[:-1]])
    for ch, b in enumerate(bias_bins):
        act_b[off[ch] + int(b)] = 10.0
    return NumpyPolicy([np.zeros((hidden, OBS_DIM))], [np.zeros(hidden)], np.zeros((sum(nvec), hidden)), act_b,
                       nvec, throttle_levels=levels)


# ---------------------------------------------------------------- decoding
def test_classic_decoding_is_unchanged():
    rng = np.random.default_rng(0)
    combos = rng.integers(0, N_BINS, size=(4000, 4)).tolist() + [[0] * 4, [20] * 4, [CENTER] * 3 + [10]]
    for curve in (1.5, 1.0, 2.0):
        for b in combos:
            assert bins_to_semantic(b, curve) == _old_decode(b, curve)
            assert bins_to_semantic(b, curve, None) == _old_decode(b, curve)
    assert bins_to_semantic(np.array([3, 4, 5, 17], dtype=np.int64)) == _old_decode([3, 4, 5, 17])


def test_three_bin_throttle_maps_to_idle_military_afterburner():
    assert throttle_table(None) is None and throttle_table(3) == LEVELS3
    for k, want in enumerate((0.0, 0.5, 1.0)):
        assert bins_to_semantic([CENTER, CENTER, CENTER, k], 1.5, LEVELS3)[3] == want
    # the other three axes decode exactly as with 21 throttle bins, for every roll / pitch / yaw bin
    for a, b, c in itertools.product(range(N_BINS), repeat=3):
        for k in range(3):
            assert bins_to_semantic([a, b, c, k], 1.5, LEVELS3)[:3] == _old_decode([a, b, c, 0])[:3]
    for bad in (3, -1, 20):
        with pytest.raises(IndexError):
            bins_to_semantic([0, 0, 0, bad], 1.5, LEVELS3)
    for n in (0, 1, 2, 4, 21):
        with pytest.raises(ValueError):
            throttle_table(n)


def test_env_action_space_and_decoding():
    assert SelfPlayEnv(EnvConfig(opening_preset="arena")).action_space.nvec.tolist() == [21, 21, 21, 21]
    env = SelfPlayEnv(EnvConfig(opening_preset="arena", throttle_levels=3, learner_side="a"), seed=0)
    assert env.action_space.nvec.tolist() == [21, 21, 21, 3]
    env.reset(seed=1, options={"opponent": "straight", "sim_seed": 5})
    for k, want in enumerate(LEVELS3):
        env.step(np.array([CENTER, CENTER, CENTER, k]))
        assert env.prev_u["a"][3] == want
    with pytest.raises(ValueError):
        SelfPlayEnv(EnvConfig(opening_preset="arena", throttle_levels=5))


@pytest.mark.parametrize("env_levels,snap_n,snap_bin,want", [
    (None, 3, 2, 1.0),    # 21-bin learner env, 3-bin snapshot: its bin 2 is afterburner, not 0.10
    (None, 3, 1, 0.5),
    (3, N_BINS, 14, 0.7),  # 3-bin learner env, classic snapshot: bin 14 -> 0.7, not an IndexError
    (3, N_BINS, 20, 1.0),
    (3, 3, 0, 0.0),
])
def test_snapshot_opponent_is_decoded_with_its_own_throttle_axis(tmp_path, env_levels, snap_n, snap_bin, want):
    pol = _const_policy([CENTER, CENTER, CENTER, snap_bin], n_throttle=snap_n, levels=LEVELS3 if snap_n == 3 else None)
    path = tmp_path / "snap_000000000001.npz"
    pol.save(path)
    env = SelfPlayEnv(EnvConfig(opening_preset="arena", throttle_levels=env_levels, learner_side="a",
                                opponents=OpponentMix(snapshot_stochastic=False)), seed=0)
    env.reset(seed=1, options={"opponent": str(path), "sim_seed": 5})
    env.step(np.array([CENTER, CENTER, CENTER, 1]))
    assert env.prev_u["b"][3] == pytest.approx(want)


# ---------------------------------------------------------------- snapshot format
def test_snapshot_roundtrip_and_key_layout(tmp_path):
    classic = _const_policy([CENTER, CENTER, CENTER, 14])
    classic.save(tmp_path / "c.npz")
    with np.load(tmp_path / "c.npz", allow_pickle=False) as z:
        # the classic layout, no new key (sp-v5's two-layer snapshots have these plus w1 / b1 = 9 keys)
        assert set(z.files) == CLASSIC_KEYS and z["nvec"].tolist() == [21, 21, 21, 21]
    assert NumpyPolicy.load(tmp_path / "c.npz").throttle_levels is None

    three = _const_policy([CENTER, CENTER, CENTER, 2], n_throttle=3, levels=LEVELS3)
    three.save(tmp_path / "t.npz")
    with np.load(tmp_path / "t.npz", allow_pickle=False) as z:
        assert set(z.files) == CLASSIC_KEYS | {"throttle_levels"} and z["nvec"].tolist() == [21, 21, 21, 3]
        assert z["throttle_levels"].tolist() == [0.0, 0.5, 1.0]
    back = NumpyPolicy.load(tmp_path / "t.npz")
    assert back.throttle_levels == LEVELS3 and back.nvec == [21, 21, 21, 3]
    assert back.act(np.zeros(OBS_DIM)).tolist() == [CENTER, CENTER, CENTER, 2]


def _rewrite(src, dst, **changes):
    with np.load(src, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k, v in changes.items():
        if v is None:
            d.pop(k)
        else:
            d[k] = np.asarray(v)
    np.savez(dst, **d)


def test_a_three_bin_snapshot_never_loads_as_a_classic_one(tmp_path):
    _const_policy([CENTER, CENTER, CENTER, 2], n_throttle=3, levels=LEVELS3).save(tmp_path / "t.npz")
    _rewrite(tmp_path / "t.npz", tmp_path / "nokey.npz", throttle_levels=None)  # nvec[3] == 3 but no key
    with pytest.raises(ValueError, match="throttle"):
        NumpyPolicy.load(tmp_path / "nokey.npz")
    _rewrite(tmp_path / "t.npz", tmp_path / "wrong.npz", throttle_levels=np.linspace(0, 1, 21))  # key vs nvec
    with pytest.raises(ValueError, match="nvec"):
        NumpyPolicy.load(tmp_path / "wrong.npz")
    _const_policy([CENTER, CENTER, CENTER, 14]).save(tmp_path / "c.npz")
    _rewrite(tmp_path / "c.npz", tmp_path / "wrong2.npz", throttle_levels=LEVELS3)  # 21 bins, 3-entry key
    with pytest.raises(ValueError, match="nvec"):
        NumpyPolicy.load(tmp_path / "wrong2.npz")
    with pytest.raises(ValueError):
        NumpyPolicy([np.zeros((4, OBS_DIM))], [np.zeros(4)], np.zeros((66, 4)), np.zeros(66), [21, 21, 21, 3])


def test_policy_agent_decodes_with_the_policy_levels():
    pol = _const_policy([CENTER, CENTER, CENTER, 1], n_throttle=3, levels=LEVELS3)
    agent = PolicyAgent(pol)
    assert agent.throttle_levels == LEVELS3
    obs = np.zeros(26)
    obs[2] = 20000.0  # alt, ft
    agent.reset(0, types.SimpleNamespace(sim_hz=60))
    assert agent.act(obs)[3] == 0.5
    classic = PolicyAgent(_const_policy([CENTER, CENTER, CENTER, 20]))
    classic.reset(0, types.SimpleNamespace(sim_hz=60))
    assert classic.act(obs)[3] == 1.0


# ---------------------------------------------------------------- initial throttle probabilities
def test_untrained_three_bin_policy_lights_the_afterburner_about_70_percent():
    import torch
    from stable_baselines3 import PPO

    env = SelfPlayEnv(EnvConfig(opening_preset="arena", throttle_levels=3, learner_side="a"), seed=0)
    obs, _ = env.reset(seed=3, options={"opponent": "a150", "sim_seed": 9})
    rng = np.random.default_rng(1)
    batch = [obs]
    for _ in range(39):
        obs, *_ = env.step(rng.integers(0, 21, size=4) * np.array([1, 1, 1, 0]) + np.array([0, 0, 0, rng.integers(0, 3)]))
        batch.append(obs)
    batch = np.tile(np.stack(batch), (250, 1))  # 10,000 observations drawn from 40 fixed ones
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, device="cpu", seed=0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh))
    assert model.policy.action_net.out_features == 66
    train.init_throttle_bias(model.policy, 3)
    torch.manual_seed(0)
    acts, _ = model.policy.predict(batch, deterministic=False)
    frac = np.bincount(acts[:, 3], minlength=3) / len(acts)
    assert 0.65 <= frac[2] <= 0.75, frac
    assert (0.10 <= frac[:2]).all() and (frac[:2] <= 0.20).all(), frac
    # the exported snapshot has its own sampling path (numpy softmax + Generator.choice)
    snap = NumpyPolicy.from_sb3(model.policy)
    assert snap.throttle_levels == LEVELS3 and snap.nvec == [21, 21, 21, 3]
    g = np.random.default_rng(2)
    n = np.bincount([snap.act(batch[i % 40], deterministic=False, rng=g)[3] for i in range(10_000)], minlength=3) / 10_000
    assert 0.65 <= n[2] <= 0.75, n
    print("sb3 sampling", frac.tolist(), "numpy sampling", n.tolist())


def test_classic_policy_keeps_the_zero_bias():
    import torch
    from stable_baselines3 import PPO

    env = SelfPlayEnv(EnvConfig(opening_preset="arena"), seed=0)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, device="cpu", seed=0,
                policy_kwargs=dict(net_arch=[16], activation_fn=torch.nn.Tanh))
    assert model.policy.action_net.out_features == 84 and float(model.policy.action_net.bias.abs().max()) == 0.0
    assert NumpyPolicy.from_sb3(model.policy).throttle_levels is None


# ---------------------------------------------------------------- train.py guard rails
def test_throttle_levels_with_init_from_is_refused_before_anything_is_created():
    name = f"sp-v6-p0/tmp_item26/pytest_never_{uuid.uuid4().hex[:8]}"
    with pytest.raises(SystemExit, match="init-from"):
        train.main(["--run", name, "--throttle-levels", "3", "--init-from", "whatever.zip"])
    assert not (train.OUT_ROOT / name).exists()
    with pytest.raises(SystemExit, match="throttle-levels"):
        train.main(["--run", name, "--throttle-levels", "5"])
    assert not (train.OUT_ROOT / name).exists()


def test_resume_must_keep_the_throttle_axis_and_the_reward_part_columns():
    three = EnvConfig(throttle_levels=3)
    classic = EnvConfig()
    ok = [(["--throttle-levels", "3"], three), ([], three), ([], classic), (["--log-reward-parts"], EnvConfig(log_reward_parts=True)),
          ([], EnvConfig(log_reward_parts=True))]
    for argv, cfg in ok:
        train.check_resume_compat(train.parse_args(["--resume", "x.zip", *argv]), cfg)
    for argv, cfg in [(["--throttle-levels", "3"], classic), (["--log-reward-parts"], classic),
                      (["--log-reward-parts"], three)]:
        with pytest.raises(SystemExit):
            train.check_resume_compat(train.parse_args(["--resume", "x.zip", *argv]), cfg)


def test_resume_with_another_throttle_axis_stops_in_main(tmp_path):
    run = TMP_ROOT / f"pytest_resume_guard_{uuid.uuid4().hex[:8]}"
    (run / "checkpoints").mkdir(parents=True)
    try:
        (run / "config.json").write_text(json.dumps({"args": {}, "env": to_jsonable(EnvConfig()), "session": 0}),
                                         encoding="utf-8")
        (run / "checkpoints" / "latest.zip").write_bytes(b"")
        with pytest.raises(SystemExit, match="throttle"):
            train.main(["--resume", str(run / "checkpoints" / "latest.zip"), "--throttle-levels", "3"])
        assert not (run / "logs").exists() and not (run / "pool").exists()
    finally:
        shutil.rmtree(run, ignore_errors=True)


def test_episode_columns_are_only_added_when_logged_and_never_mixed_into_an_old_file(tmp_path):
    assert train.episode_fields(False) == train.EPISODE_FIELDS and len(train.EPISODE_FIELDS) == 22
    assert train.episode_fields(True) == train.EPISODE_FIELDS + list(REWARD_PART_FIELDS)
    args = train.parse_args([])
    old = tmp_path / "old"
    old.mkdir()
    (old / "episodes.csv").write_text(",".join(train.EPISODE_FIELDS) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="log_reward_parts"):
        train.build_callback(old, args, 1, log_reward_parts=True)  # old run, parts switched on: columns would shift
    cb = train.build_callback(old, args, 1, log_reward_parts=False)  # unchanged behaviour
    cb._ep_file.close()
    assert (old / "episodes.csv").read_text(encoding="utf-8") == ",".join(train.EPISODE_FIELDS) + "\n"
    new = tmp_path / "new"
    new.mkdir()
    cb = train.build_callback(new, args, 0, log_reward_parts=True)
    cb._ep_file.close()
    with pytest.raises(SystemExit):
        train.build_callback(new, args, 1, log_reward_parts=False)  # parts run, parts switched off


def test_config_serialisation_hides_the_switches_while_they_are_off():
    d = to_jsonable(EnvConfig())
    assert "throttle_levels" not in d and "log_reward_parts" not in d
    assert env_config_from_dict(d) == EnvConfig()
    d3 = to_jsonable(EnvConfig(throttle_levels=3, log_reward_parts=True))
    assert d3["throttle_levels"] == 3 and d3["log_reward_parts"] is True
    assert env_config_from_dict(json.loads(json.dumps(d3))) == EnvConfig(throttle_levels=3, log_reward_parts=True)


# ---------------------------------------------------------------- reward parts
class _Diver:
    """Scripted opponent without a ground guard, holding a gentle nose-down stick (it hits the ground)."""

    def reset(self, side, init):
        pass

    def act(self, obs):
        from selfplay.actions import semantic_to_surfaces
        return semantic_to_surfaces(*bins_to_semantic(DIVE, 1.5))


def _a150_learner(seed, env):
    from arena.agents.base import InitInfo
    from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN, RUDDER_YAW_SIGN
    from selfplay.actions import semantic_to_bins
    from selfplay.opponents import build_scripted

    agent = build_scripted("a150", seed=seed)
    o = env.sim.icd_obs(env.L)
    agent.reset(0, InitInfo(float(o[0]), float(o[1]), float(o[2]), float(o[5]), float(o[13]) / 1.68781, 60))

    def act(_rng):
        c = np.asarray(agent.act(env.sim.icd_obs(env.L)), dtype=float)
        return semantic_to_bins(c[0] * AILERON_ROLL_SIGN, c[1] * ELEVATOR_PULL_SIGN, c[2] * RUDDER_YAW_SIGN, c[3])
    return act


# (opening, opponent, learner controller, round seconds, seed): 30 episodes of every ending the env produces
PLAN = ([("head_on", "straight", "a150", 300.0, 4)]  # a kill (pinned seed)
        + [(o, e, "a150", 60.0, 10 + i) for i, (o, e) in enumerate(itertools.product(
            ("offensive", "defensive", "head_on"), ("straight", "a150", "dive_low")))]
        + [("host_1008", "a150", "random", 90.0, 20 + i) for i in range(8)]
        + [("host_1008", "diver", "neutral", 120.0, 30 + i) for i in range(6)]  # the enemy hits the ground
        + [("host_1008", "straight", "dive", 90.0, 40 + i) for i in range(6)])  # the learner hits the ground


def _episodes(plan, **env_kw):
    outs = []
    for opening, opp, ctrl, secs, seed in plan:
        env = SelfPlayEnv(EnvConfig(opening_mix={opening: 1.0}, round_seconds=secs, learner_side="a", **env_kw),
                          seed=seed)
        env.set_progress(15_000_000)
        opts = {"opponent_agent": _Diver(), "opponent_name": "diver"} if opp == "diver" else {"opponent": opp}
        env.reset(seed=100 + seed, options=opts)
        rng = np.random.default_rng(seed)
        act = {"neutral": lambda r: NEUTRAL, "dive": lambda r: DIVE,
               "random": lambda r: r.integers(0, N_BINS, size=4)}.get(ctrl) or _a150_learner(seed, env)
        done, trail = False, []
        while not done:
            obs, r, done, _, info = env.step(act(rng))
            trail.append((obs.tobytes(), r))
        outs.append((info["outcome"], trail))
    return outs


CONFIGS = {
    "all_dense_terms": dict(reward=RewardConfig(w_pursuit=0.02, w_pos_dense=0.1, w_prox=0.05, w_alt=0.03,
                                                alt_threshold_m=500.0, w_kill=2.0, w_idle=0.02,
                                                enemy_crash_win_scale=0.5)),
    "sp_v5": dict(reward=RewardConfig(w_pursuit=0.02, w_pos_dense=0.1, pursuit_anneal_steps=30_000_000,
                                      enemy_crash_win_scale=0.0), guard=True),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_reward_parts_add_up_to_the_return_and_do_not_touch_the_rollout(name):
    kw = CONFIGS[name]
    on = _episodes(PLAN, log_reward_parts=True, **kw)
    assert len(on) == 30
    reasons = {o["reason"] for o, _ in on}
    assert {"kill", "crash", "timeout"} <= reasons, reasons
    for o, _ in on:
        assert all(k in o for k in REWARD_PART_FIELDS) and not any(k.startswith("rp_") and k not in REWARD_PART_FIELDS for k in o)
        assert abs(sum(o[k] for k in REWARD_PART_FIELDS) - o["return"]) < 1e-6
        assert o["rp_terminal"] == o["terminal_reward"]
    # the dense terms that are switched on actually show up; the ones that are off stay exactly 0
    rc = kw["reward"]
    tot = {k: sum(abs(o[k]) for o, _ in on) for k in REWARD_PART_FIELDS}
    assert tot["rp_pursuit"] > 0 and tot["rp_pos_dense"] > 0 and tot["rp_shaping"] > 0 and tot["rp_cone"] > 0
    for part, w in (("prox", rc.w_prox), ("alt", rc.w_alt), ("idle", rc.w_idle)):
        assert (tot["rp_" + part] > 0) == bool(w), part
    # switch off: no rp_ key anywhere, and every obs / reward / outcome value is bit-identical to the logged run
    off = _episodes(PLAN[:8], log_reward_parts=False, **kw)
    for (o_off, trail_off), (o_on, trail_on) in zip(off, on[:8]):
        assert not any(k.startswith("rp_") for k in o_off)
        assert o_off == {k: v for k, v in o_on.items() if not k.startswith("rp_")}
        assert trail_off == trail_on


def test_reward_parts_reach_episodes_csv_unchanged(tmp_path):
    outs = [o for o, _ in _episodes(PLAN[:3] + PLAN[20:22], reward=RewardConfig(w_pursuit=0.02, w_pos_dense=0.1),
                                    log_reward_parts=True)]
    cb = train.build_callback(tmp_path, train.parse_args([]), 0, log_reward_parts=True)
    for i, o in enumerate(outs):
        cb._ep.writerow(dict(o, timesteps=i))
    cb._ep_file.close()
    with open(tmp_path / "episodes.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == train.EPISODE_FIELDS + list(REWARD_PART_FIELDS) and len(rows) == len(outs)
    for row, o in zip(rows, outs):
        for k in REWARD_PART_FIELDS:
            assert float(row[k]) == o[k]
        assert abs(sum(float(row[k]) for k in REWARD_PART_FIELDS) - float(row["return"])) < 1e-6


# ---------------------------------------------------------------- end to end
def test_short_training_with_both_switches_then_deploy_and_resume():
    from arena.config import ArenaConfig
    from selfplay.deploy import build_policy_agent
    from selfplay.opponents import build_scripted
    from selfplay.rounds import play_round

    rel = f"sp-v6-p0/tmp_item26/pytest_e2e_{uuid.uuid4().hex[:8]}"
    run = train.OUT_ROOT / rel
    try:
        cmd = [sys.executable, "-B", str(REPO / "selfplay" / "train.py"), "--run", rel, *regress.TRAIN_ARGS,
               "--throttle-levels", "3", "--log-reward-parts"]
        p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=170)
        assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]
        snaps = sorted((run / "pool").glob("*.npz"))
        assert len(snaps) >= 3
        for s in snaps:
            with np.load(s, allow_pickle=False) as z:
                assert z["nvec"].tolist() == [21, 21, 21, 3] and z["throttle_levels"].tolist() == [0.0, 0.5, 1.0]
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))["env"]
        assert cfg["throttle_levels"] == 3 and cfg["log_reward_parts"] is True
        with open(run / "episodes.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert list(rows[0]) == train.EPISODE_FIELDS + list(REWARD_PART_FIELDS) and len(rows) >= 3
        for r in rows:
            assert abs(sum(float(r[k]) for k in REWARD_PART_FIELDS) - float(r["return"])) < 1e-6
        # deploy path: the latest snapshot flies a real round against a scripted opponent
        agent = build_policy_agent(snaps[-1], round_seconds=20.0)
        seen = set()

        class _Rec:
            def reset(self, side, init):
                agent.reset(side, init)

            def act(self, obs):
                c = agent.act(obs)
                seen.add(float(c[3]))
                return c

        res = play_round(ArenaConfig(round_seconds=20.0, opening_preset="host_1008"), _Rec(), build_scripted("a150", 1), seed=5)
        assert res is not None and agent.inner.policy.throttle_levels == LEVELS3
        assert seen <= {0.0, 0.5, 1.0} and len(seen) >= 1  # executed throttle: only the three levels (guard = 1.0)
        # resume: same axis and columns carry on; the checkpoint has the 66-output layer
        p = subprocess.run([sys.executable, "-B", str(REPO / "selfplay" / "train.py"), "--resume",
                            str(run / "checkpoints" / "latest.zip"), "--total-steps", "800", "--n-envs", "2",
                            "--opp-mix", "selfplay=1,straight=0,a150=0,dive_low=0,korea=0,latest_frac=1",
                            "--device", "cpu", "--torch-threads", "1", "--throttle-levels", "3", "--log-reward-parts"],
                           cwd=str(REPO), capture_output=True, text=True, timeout=170)
        assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]
        with open(run / "episodes.csv", newline="", encoding="utf-8") as fh:
            rows2 = list(csv.DictReader(fh))
        assert len(rows2) > len(rows) and all(None not in r and None not in r.values() for r in rows2)
        new = rows2[len(rows):]  # every resumed episode was flown against a 3-bin snapshot of the pool
        assert all(r["opponent"].startswith("snap:") for r in new)
        for r in new:
            assert abs(sum(float(r[k]) for k in REWARD_PART_FIELDS) - float(r["return"])) < 1e-6
    finally:
        shutil.rmtree(run, ignore_errors=True)
