"""docs/rl-spec.md §6 self-play pool (arena/rl/opponent_pool.py): FIFO
capacity 5 + the V1_BASE_0929b base preset (6 options total), uniform
sampling, and the sampled checkpoint spec actually loading end to end
through arena.agent_spec.build_light_agent."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from arena.rl.opponent_pool import BASE_SPEC_NAME, POOL_CAPACITY, SelfPlayPool

_RL_OVERRIDES = (
    "merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,"
    "alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150,"
    "g_loop_v3=True,rl_tracking=True"
)


def _make_dummy_checkpoint(path: Path, tag: bytes) -> None:
    path.write_bytes(tag)


def test_fifo_capacity_evicts_oldest_and_deletes_its_file(tmp_path):
    pool = SelfPlayPool(tmp_path / "pool", capacity=POOL_CAPACITY)
    n_added = POOL_CAPACITY + 2  # add 2 more than capacity
    src = tmp_path / "src.zip"
    added_paths = []
    for i in range(n_added):
        _make_dummy_checkpoint(src, f"ckpt-{i}".encode())
        dest = pool.add_checkpoint(src, step=(i + 1) * 1000)
        added_paths.append(dest)

    # size() = 1 (base) + capacity (never exceeds capacity checkpoints)
    assert pool.size() == 1 + POOL_CAPACITY

    # the two oldest checkpoints' files must be gone
    assert not added_paths[0].exists()
    assert not added_paths[1].exists()
    # the most recent POOL_CAPACITY must still be on disk
    for p in added_paths[2:]:
        assert p.exists()

    index = pool._read_index()
    assert len(index) == POOL_CAPACITY
    assert index == [p.name for p in added_paths[2:]]


def test_index_json_written_atomically_no_tmp_leftover(tmp_path):
    pool = SelfPlayPool(tmp_path / "pool")
    src = tmp_path / "src.zip"
    _make_dummy_checkpoint(src, b"x")
    pool.add_checkpoint(src, step=1)
    assert (pool.pool_dir / "index.json").exists()
    assert not (pool.pool_dir / "index.json.tmp").exists()


def test_sample_spec_uniform_over_all_options_including_base(tmp_path):
    pool = SelfPlayPool(tmp_path / "pool", capacity=POOL_CAPACITY)
    src = tmp_path / "src.zip"
    for i in range(POOL_CAPACITY):
        _make_dummy_checkpoint(src, f"ckpt-{i}".encode())
        pool.add_checkpoint(src, step=(i + 1) * 1000)
    assert pool.size() == 1 + POOL_CAPACITY  # 6 options

    rng = np.random.default_rng(0)
    n = 30_000
    picks = Counter()
    for _ in range(n):
        spec = pool.sample_spec(rng, _RL_OVERRIDES)
        picks[spec.split(":", 1)[0] if spec != BASE_SPEC_NAME else BASE_SPEC_NAME] += 1

    # base_spec picks are exactly the BASE_SPEC_NAME string; checkpoint
    # picks are all "bfm_v1:..." (parsed into a single bucket here since
    # each checkpoint path differs) -- check the two-way split matches
    # 1-in-6 for base vs 5-in-6 for "some checkpoint".
    base_count = picks[BASE_SPEC_NAME]
    checkpoint_count = n - base_count
    assert base_count / n == pytest.approx(1.0 / 6.0, abs=0.01)
    assert checkpoint_count / n == pytest.approx(5.0 / 6.0, abs=0.01)


def test_sample_spec_checkpoint_format(tmp_path):
    pool = SelfPlayPool(tmp_path / "pool", capacity=POOL_CAPACITY)
    src = tmp_path / "src.zip"
    _make_dummy_checkpoint(src, b"ckpt")
    dest = pool.add_checkpoint(src, step=42)

    class _ForcedRng:
        def integers(self, lo, hi):
            return 1  # index 1 -> the one checkpoint (index 0 is base_spec)

    spec = pool.sample_spec(_ForcedRng(), _RL_OVERRIDES)
    assert spec == f"bfm_v1:{_RL_OVERRIDES},rl_tracking=True,rl_model={dest}"


def test_empty_pool_only_offers_base_spec(tmp_path):
    pool = SelfPlayPool(tmp_path / "pool")
    assert pool.size() == 1
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert pool.sample_spec(rng, _RL_OVERRIDES) == BASE_SPEC_NAME


def test_pool_checkpoint_loads_end_to_end_via_build_light_agent(tmp_path):
    """Integration check for the full chain: a real (untrained, so this
    stays fast -- no .learn() call) SB3 SAC checkpoint added to the pool,
    then loaded back through arena.agent_spec.build_light_agent exactly the
    way arena/rl/env.py's self-play opponent path does, and flown one short
    round to termination."""
    from stable_baselines3 import SAC

    from arena.agent_spec import build_light_agent
    from arena.agents.straight import StraightAgent
    from arena.config import ArenaConfig
    from arena.match import run_round
    from arena.rl.env import ArenaRLEnv

    env = ArenaRLEnv(seed=0, opponent_pool_dir=tmp_path / "unused_pool")
    model = SAC("MlpPolicy", env, seed=0, device="cpu")
    ckpt_src = tmp_path / "untrained.zip"
    model.save(str(ckpt_src))
    env.close()

    pool = SelfPlayPool(tmp_path / "pool", capacity=POOL_CAPACITY)
    dest = pool.add_checkpoint(ckpt_src, step=1)

    spec = f"bfm_v1:{_RL_OVERRIDES},rl_model={dest}"
    agent = build_light_agent(spec)

    cfg = ArenaConfig(init_dist_ft=6000.0, round_seconds=8.0)
    result = run_round(cfg, agent, StraightAgent(), seed=0)
    assert result.reason in ("timeout", "kill", "crash", "collision", "void")
