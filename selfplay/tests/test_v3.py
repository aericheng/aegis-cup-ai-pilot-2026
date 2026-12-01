"""sp-v3: Korean sparring opponent, PFSP pool sampling, proximity penalty, segment runner."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from selfplay.actions import CENTER
from selfplay.config import EnvConfig, OpponentMix, RewardConfig
from selfplay.env import SelfPlayEnv
from selfplay import run_segments

REPO = Path(__file__).resolve().parents[2]
NEUTRAL = np.array([CENTER, CENTER, CENTER, 14])


def test_defaults_keep_v2_behaviour():
    mix, rc = OpponentMix(), RewardConfig()
    assert mix.korea == 0.0 and mix.pfsp_power == 0.0 and rc.w_prox == 0.0
    assert "korea" in mix.weights() and mix.weights()["korea"] == 0.0


def test_korea_opponent_runs_inside_safe_run():
    """Third-party code only inside tools/safe_run.py: build the sparring agent and fly one step there."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from selfplay.env import SelfPlayEnv\n"
        "from selfplay.config import EnvConfig\n"
        "env = SelfPlayEnv(EnvConfig(opening_preset='host_1008'), seed=0)\n"
        "env.reset(options={'opponent': 'korea'})\n"
        "for _ in range(20): env.step(env.action_space.sample())\n"
        "chain, a = [], env.opp_agent\n"
        "while a is not None and len(chain) < 5:\n"
        "    chain.append(type(a).__name__); a = getattr(a, 'inner', None) or getattr(a, '_inner', None)\n"
        "print('KIND', env.opp_kind, 'CHAIN', chain)\n"
    ) % str(REPO)
    cmd = [sys.executable, str(REPO / "tools" / "safe_run.py"), "--mem-gb", "4", "--timeout", "300", "--",
           sys.executable, "-c", code]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=360)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "KIND korea" in out.stdout and "RamGuardWrapper" in out.stdout, out.stdout
    assert "verdict=ok" in out.stderr


def test_pfsp_prefers_snapshots_that_beat_the_learner():
    env = SelfPlayEnv(EnvConfig(opening_preset="arena", opponents=OpponentMix(pfsp_power=2.0)), seed=0)
    env._pool_files = [Path("snap_easy.npz"), Path("snap_hard.npz"), Path("snap_new.npz")]
    env._pfsp_stats = {"snap_easy": (9.0, 10.0), "snap_hard": (1.0, 10.0)}
    p = env._pfsp_probs()
    assert p.sum() == pytest.approx(1.0)
    assert p[1] > p[2] > p[0]  # hard > unseen (prior 1/2) > easy


def _rollout(w_prox):
    env = SelfPlayEnv(EnvConfig(reward=RewardConfig(w_prox=w_prox, prox_m=1e9), opening_preset="arena"), seed=0)
    env.reset(seed=5, options={"opponent": "straight", "learner_side": "a", "sim_seed": 123})
    out = []
    for _ in range(30):
        _, r, done, _, _ = env.step(NEUTRAL)
        out.append((r, env._geom["d"]))
        assert not done
    return out


def test_proximity_penalty_is_exact_and_learner_only():
    base, prox = _rollout(0.0), _rollout(0.4)
    for (r0, d0), (r1, d1) in zip(base, prox):
        assert d0 == pytest.approx(d1)
        assert r1 - r0 == pytest.approx(-0.4 * 0.1 * (1.0 - d1 / 1e9), abs=1e-9)


def test_segment_runner_commands(tmp_path):
    run_dir = tmp_path / "sp-x"
    (run_dir / "checkpoints").mkdir(parents=True)
    args = type("A", (), dict(run="sp-x", init_from="init.zip", mem_gb=4.0, job_mem_gb=24.0, timeout=3500.0))()
    first = run_segments.segment_cmd(args, ["--n-envs", "2"], run_dir, 8, 0)
    assert "tools" in first[1] and first[first.index("--timeout") + 1] == "3500.0"
    assert first[first.index("--run") + 1] == "sp-x" and first[first.index("--init-from") + 1] == "init.zip"
    assert "--resume" not in first
    for n in (2_000_000, 16_000_000, 8_000_000):
        (run_dir / "checkpoints" / f"ppo_{n:012d}.zip").write_bytes(b"")
    (run_dir / "checkpoints" / "latest.zip").write_bytes(b"")
    assert run_segments.done_steps(run_dir) == 16_000_000
    later = run_segments.segment_cmd(args, ["--n-envs", "2"], run_dir, 8, 1)
    assert "--resume" in later and "--run" not in later and "--init-from" not in later


def test_global_pfsp_stats_replace_worker_counts():
    env = SelfPlayEnv(EnvConfig(opening_preset="arena", opponents=OpponentMix(pfsp_power=2.0)), seed=0)
    env._pool_files = [Path("snap_a.npz"), Path("snap_b.npz")]
    env._pfsp_stats = {"snap_a": (0.0, 50.0)}
    env.set_pfsp_stats({"snap_b": (0.0, 50.0)})
    p = env._pfsp_probs()
    assert p[1] > p[0]


def test_segment_runner_refuses_dead_first_segment(tmp_path, monkeypatch):
    monkeypatch.setattr(run_segments, "OUT_ROOT", tmp_path)
    (tmp_path / "sp-x").mkdir()
    (tmp_path / "sp-x" / "config.json").write_text("{}", encoding="utf-8")
    assert run_segments.main(["--run", "sp-x", "--total-steps", "10", "--", "--n-envs", "2"]) == 2
