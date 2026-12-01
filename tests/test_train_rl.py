"""tools/train_rl.py: CLI arg parsing and the RL-V1/V2/V3 preset/
hyperparameter resolution logic (decision 7, corrected 2026-09-30).
``resolve_hyperparams`` is a pure function of parsed args (+ the module's
PRESETS dict), so this file tests it directly rather than launching real
training -- no SubprocVecEnv, no SAC model construction (the RL-V3
``ArenaEvalCallback`` tests below use a ``_DummyModel`` stand-in and a
single short-round ``ArenaRLEnv`` instead).

Loaded via importlib.util (same technique tests/test_compare_agents.py uses)
since tools/ is not a package and the tool is meant to run as a plain script.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_PATH = _PROJECT_ROOT / "tools" / "train_rl.py"


def _load_train_rl():
    spec = importlib.util.spec_from_file_location("train_rl", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


train_rl = _load_train_rl()


def _parse(argv):
    return train_rl.build_arg_parser().parse_args(argv)


def test_gradient_steps_defaults_to_1_with_no_preset():
    """RL-V1 decision 7, corrected 2026-09-30: gradient_steps defaults to 1
    (SB3's own default -- train_freq=1, update-to-data ratio 1/n_envs at
    n_envs=8), not n_envs."""
    args = _parse(["--run-name", "x", "--n-envs", "8"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["gradient_steps"] == 1
    assert hp["train_freq"] == 1
    assert hp["learning_rate"] == 3e-4
    assert hp["batch_size"] == 256
    assert hp["net_arch"] == [256, 256]


def test_preset_rl_v1_also_resolves_to_gradient_steps_1():
    args = _parse(["--run-name", "x", "--n-envs", "8", "--preset", "rl_v1"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["gradient_steps"] == 1
    assert hp["train_freq"] == 1
    assert hp["learning_rate"] == 3e-4
    assert hp["batch_size"] == 256
    assert hp["net_arch"] == [256, 256]


def test_explicit_gradient_steps_flag_overrides_preset():
    args = _parse(["--run-name", "x", "--preset", "rl_v1", "--gradient-steps", "4"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["gradient_steps"] == 4  # explicit flag wins over the preset's own value


def test_rl_throttle_defaults_false_decision_1():
    args = _parse(["--run-name", "x"])
    assert args.rl_throttle is False


def test_preset_choices_include_rl_v1():
    args = _parse(["--run-name", "x", "--preset", "rl_v1"])
    assert args.preset == "rl_v1"
    assert "rl_v1" in train_rl.PRESETS


# --- RL-V2 (2026-09-30 使用者拍板, 多次補充後定案) -----------------------


def test_preset_choices_include_rl_v2():
    args = _parse(["--run-name", "x", "--preset", "rl_v2"])
    assert args.preset == "rl_v2"
    assert "rl_v2" in train_rl.PRESETS


def test_ent_coef_defaults_to_auto():
    args = _parse(["--run-name", "x"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["ent_coef"] == "auto"


def test_ent_coef_rl_v1_preset_stays_auto():
    """使用者原文：「rl_v1 行為必須不變」-- rl_v1 preset does not set ent_coef,
    so it still resolves to SB3's own default 'auto'."""
    args = _parse(["--run-name", "x", "--preset", "rl_v1"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["ent_coef"] == "auto"


def test_ent_coef_rl_v2_preset_is_0_05():
    args = _parse(["--run-name", "x", "--preset", "rl_v2"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["ent_coef"] == 0.05


def test_ent_coef_explicit_flag_overrides_preset():
    args = _parse(["--run-name", "x", "--preset", "rl_v2", "--ent-coef", "0.2"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["ent_coef"] == 0.2


def test_ent_coef_explicit_auto_string_accepted():
    args = _parse(["--run-name", "x", "--preset", "rl_v2", "--ent-coef", "auto"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["ent_coef"] == "auto"


def test_gamma_defaults_to_0_99():
    args = _parse(["--run-name", "x"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["gamma"] == 0.99


def test_gamma_rl_v2_preset_is_0_99():
    """RL-V2 補充 A（一開始暫填 0.999 標 PENDING，同日使用者定案改回 0.99，
    與全域預設相同）。"""
    args = _parse(["--run-name", "x", "--preset", "rl_v2"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["gamma"] == 0.99


def test_gamma_explicit_flag_overrides_preset():
    args = _parse(["--run-name", "x", "--preset", "rl_v2", "--gamma", "0.95"])
    hp = train_rl.resolve_hyperparams(args)
    assert hp["gamma"] == 0.95


def test_rl_v2_reward_cfg_overrides():
    args = _parse(["--run-name", "x", "--preset", "rl_v2"])
    rc = train_rl.resolve_reward_cfg(args)
    assert rc.shaping_mode == "v2"
    assert rc.non_rl_step_penalty == -0.02
    assert rc.energy_penalty_cap == -0.04
    # literal shaping/energy values are RewardConfig's own dataclass
    # defaults, not preset overrides -- confirm they still read correctly
    # through the resolved RewardConfig object.
    assert rc.shaping_v2_far_coef == -0.02
    assert rc.shaping_v2_far_cap == -0.05
    assert rc.near_floor_m == 150.0
    assert rc.near_penalty == -0.02


def test_rl_v1_reward_cfg_unaffected():
    import math

    args = _parse(["--run-name", "x", "--preset", "rl_v1"])
    rc = train_rl.resolve_reward_cfg(args)
    assert rc.shaping_mode == "v1"
    assert rc.non_rl_step_penalty == -0.1
    assert rc.energy_penalty_cap == -math.inf

    args_no_preset = _parse(["--run-name", "x"])
    rc_no_preset = train_rl.resolve_reward_cfg(args_no_preset)
    assert rc_no_preset.shaping_mode == "v1"
    assert rc_no_preset.non_rl_step_penalty == -0.1


def test_rl_v2_env_extra_resolution():
    args = _parse(["--run-name", "x", "--preset", "rl_v2"])
    extra = train_rl.resolve_env_extra(args)
    assert extra["feature_version"] == 2
    assert extra["geometry_mix"] == (0.10, 0.10, 0.50, 0.30)
    assert extra["offensive_distance_range_m"] == (500.0, 1500.0)


def test_rl_v1_env_extra_unchanged():
    args = _parse(["--run-name", "x", "--preset", "rl_v1"])
    extra = train_rl.resolve_env_extra(args)
    assert extra["feature_version"] == 1
    assert extra["geometry_mix"] is None
    assert extra["offensive_distance_range_m"] is None

    args_no_preset = _parse(["--run-name", "x"])
    extra_no_preset = train_rl.resolve_env_extra(args_no_preset)
    assert extra_no_preset["feature_version"] == 1
    assert extra_no_preset["geometry_mix"] is None
    assert extra_no_preset["offensive_distance_range_m"] is None


# --- RL-V3 (2026-09-30 使用者定案, docs/TASK-STATE.md §2k4): "承襲 rl_v2，
# 只改三點" -----------------------------------------------------------------


def test_preset_choices_include_rl_v3():
    args = _parse(["--run-name", "x", "--preset", "rl_v3"])
    assert args.preset == "rl_v3"
    assert "rl_v3" in train_rl.PRESETS


def test_rl_v3_hyperparams_identical_to_rl_v2():
    args_v2 = _parse(["--run-name", "x", "--preset", "rl_v2"])
    args_v3 = _parse(["--run-name", "x", "--preset", "rl_v3"])
    hp_v2 = train_rl.resolve_hyperparams(args_v2)
    hp_v3 = train_rl.resolve_hyperparams(args_v3)
    assert hp_v3 == hp_v2


def test_rl_v3_env_extra_identical_to_rl_v2():
    args_v2 = _parse(["--run-name", "x", "--preset", "rl_v2"])
    args_v3 = _parse(["--run-name", "x", "--preset", "rl_v3"])
    assert train_rl.resolve_env_extra(args_v3) == train_rl.resolve_env_extra(args_v2)


def test_rl_v3_reward_cfg_overrides():
    """The three points spec'd (docs/TASK-STATE.md §2k4): far-range cap
    -0.05 (v2 default) -> -0.04; energy penalty cap -0.04 (v2) -> -0.03;
    non-RL step -0.02 (v2, flat replace) -> -0.02 stacked."""
    args = _parse(["--run-name", "x", "--preset", "rl_v3"])
    rc = train_rl.resolve_reward_cfg(args)
    assert rc.shaping_mode == "v2"
    assert rc.shaping_v2_far_cap == -0.04
    assert rc.energy_penalty_cap == -0.03
    assert rc.non_rl_step_penalty == -0.02
    assert rc.non_rl_step_stacks is True
    # everything shaping_v2 doesn't spell out here stays at rl_v2's values
    assert rc.shaping_v2_far_coef == -0.02
    assert rc.near_floor_m == 150.0
    assert rc.near_penalty == -0.02


# --- RL-V3 EvalCallback (docs/TASK-STATE.md §2k4) --------------------------


class _DummyModel:
    """Stand-in for the SB3 SAC model -- ArenaEvalCallback only ever calls
    ``self.model.predict(obs, deterministic=True)`` and
    ``self.model.save(path)``, never anything else, so a real SAC isn't
    needed to test the callback's own bookkeeping."""

    def __init__(self, action_dim):
        self._action_dim = action_dim

    def predict(self, obs, deterministic=True):
        import numpy as np

        return np.zeros(self._action_dim, dtype=np.float32), None

    def save(self, path):
        from pathlib import Path

        Path(path).write_bytes(b"fake-zip-content")


def _eval_env(tmp_path, feature_version=2):
    from arena.config import ArenaConfig

    RewardConfig = train_rl.RewardConfig
    ArenaRLEnv = train_rl.ArenaRLEnv
    reward_cfg = RewardConfig(**train_rl.PRESETS["rl_v3"]["reward_overrides"])
    return ArenaRLEnv(
        cfg=ArenaConfig(round_seconds=8.0),  # short round -- keeps the test fast
        reward_cfg=reward_cfg,
        rl_throttle=False,
        opponent_pool_dir=tmp_path / "pool",
        seed=0,
        feature_version=feature_version,
        geometry_mix=(0.0, 1.0, 0.0, 0.0),  # beam_passing only
        offensive_distance_range_m=(500.0, 1500.0),
        fixed_opponent_kind="safe_official_sac",
    )


def test_eval_callback_writes_only_eval_log_and_best_model(tmp_path):
    """Coordinator instruction (2026-09-30 磁碟爆滿事故): EvalCallback must
    never write per-tick CSV/ACMI -- only eval_log.csv, best_model.zip and
    the small best_model_meta.json summary."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = _eval_env(tmp_path)
    cb = train_rl.ArenaEvalCallback(run_dir, eval_freq=1, eval_env=env, n_rounds=1, base_seed=0)
    cb.model = _DummyModel(action_dim=env.action_space.shape[0])
    cb.num_timesteps = 100_000
    cb._on_step()
    env.close()

    files = sorted(p.name for p in run_dir.rglob("*") if p.is_file())
    assert set(files) == {"eval_log.csv", "best_model.zip", "best_model_meta.json"}


def test_eval_env_reset_options_pin_lateral_offset(tmp_path):
    env = _eval_env(tmp_path)
    env.reset(seed=0, options={"init_dist_ft": 6000.0})
    assert env._round_cfg.init_dist_random is False
    assert env._round_cfg.init_dist_ft == 6000.0
    env.reset(seed=0)  # no options -> training path, unchanged random draw
    assert env._round_cfg.init_dist_random is True
    env.close()


def test_eval_callback_round_robins_lateral_offset(tmp_path):
    """使用者 09-30: eval rounds cycle 3k/6k/9k ft instead of seed draws."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = _eval_env(tmp_path)
    seen = []
    real_reset = env.reset

    def spy_reset(*, seed=None, options=None):
        seen.append(options["init_dist_ft"])
        return real_reset(seed=seed, options=options)

    env.reset = spy_reset
    cb = train_rl.ArenaEvalCallback(run_dir, eval_freq=1, eval_env=env, n_rounds=5, base_seed=0)
    cb.model = _DummyModel(action_dim=env.action_space.shape[0])
    cb.num_timesteps = 100_000
    cb._on_step()
    env.close()
    assert seen == [3000.0, 6000.0, 9000.0, 3000.0, 6000.0]


def test_eval_round_seconds_matches_eval_gate():
    assert train_rl.EVAL_ROUND_SECONDS == 300.0


def test_eval_callback_log_row_and_best_meta_match_first_eval(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = _eval_env(tmp_path)
    cb = train_rl.ArenaEvalCallback(run_dir, eval_freq=1, eval_env=env, n_rounds=1, base_seed=0)
    cb.model = _DummyModel(action_dim=env.action_space.shape[0])
    cb.num_timesteps = 100_000
    cb._on_step()
    env.close()

    rows = (run_dir / "eval_log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert rows[0] == "timestep,kills,deaths,total_t_att_s,total_margin,is_best"
    assert len(rows) == 2
    fields = rows[1].split(",")
    assert fields[0] == "100000"
    assert fields[-1] == "1"  # first eval is always the best so far

    meta = json.loads((run_dir / "best_model_meta.json").read_text(encoding="utf-8"))
    assert meta["timestep"] == 100_000
    assert meta["n_rounds"] == 1
    assert meta["base_seed"] == 0


def test_eval_callback_does_not_overwrite_best_on_worse_score(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = _eval_env(tmp_path)
    cb = train_rl.ArenaEvalCallback(run_dir, eval_freq=1, eval_env=env, n_rounds=1, base_seed=0)
    cb.model = _DummyModel(action_dim=env.action_space.shape[0])
    cb.num_timesteps = 100_000
    cb._on_step()
    before = (run_dir / "best_model.zip").read_bytes()

    cb._best_score = (99, 1e9, 1e9)  # pretend a much better score was already recorded
    cb.num_timesteps = 200_000
    cb._run_eval()
    env.close()

    after = (run_dir / "best_model.zip").read_bytes()
    assert after == before  # not overwritten

    rows = (run_dir / "eval_log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3
    assert rows[-1].split(",")[0] == "200000"
    assert rows[-1].split(",")[-1] == "0"  # is_best=False


def test_eval_callback_fires_on_gap_not_exact_multiple(tmp_path):
    """Same 'track the gap' pattern SelfPlayPoolCallback uses -- num_timesteps
    jumps by n_envs per call under a real vec env, so it won't land on exact
    multiples of eval_freq; the callback must still fire once the gap has
    grown past eval_freq, not require an exact match."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = _eval_env(tmp_path)
    cb = train_rl.ArenaEvalCallback(run_dir, eval_freq=100_000, eval_env=env, n_rounds=1, base_seed=0)
    cb.model = _DummyModel(action_dim=env.action_space.shape[0])

    log_path = run_dir / "eval_log.csv"
    cb.num_timesteps = 40_000
    assert cb._on_step() is True
    # header row is written eagerly in __init__; below eval_freq, no data row yet.
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 1

    cb.num_timesteps = 104_000  # gap of 64,000 from 40,000 -- not an exact multiple of eval_freq
    cb._on_step()
    env.close()
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 2
