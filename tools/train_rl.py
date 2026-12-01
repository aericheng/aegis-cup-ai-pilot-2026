# -*- coding: utf-8 -*-
"""train_rl.py -- SB3 SAC training loop for the bfm_v1 rl_tracking
interception point (docs/rl-spec.md §8).

    .venv/Scripts/python.exe tools/train_rl.py --run-name my-run \\
        --n-envs 8 --total-steps 1000000 --seed 0

Writes checkpoints, TensorBoard logs and a config snapshot under
``runs/rl/<run-name>/`` (spec §8). The self-play opponent pool
(``arena/rl/opponent_pool.py``) lives under ``runs/rl/<run-name>/
selfplay_pool/`` by default and is fed a new checkpoint every
``--pool-update-freq`` timesteps (spec §6, capacity 5 FIFO + the
V1_BASE_0929b base preset).

Resume an existing run with ``--resume runs/rl/my-run/checkpoints/
sac_<n>_steps.zip`` (or any other saved ``.zip``); ``--total-steps`` then
means "train this many *additional* steps" on top of the checkpoint's own
step count (SB3 ``reset_num_timesteps=False``, so TensorBoard/checkpoint
numbering continues from where the checkpoint left off).

Opponents during training (spec §6): safe_official_sac 50%, bfm_v0 30%,
self-play 20% -- selected per-round inside ``arena/rl/env.py``, not here.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from arena.config import ArenaConfig  # noqa: E402
from arena.rl.env import ArenaRLEnv, RewardConfig  # noqa: E402
from arena.rl.opponent_pool import SelfPlayPool  # noqa: E402

DEFAULT_POOL_UPDATE_FREQ = 100_000  # spec §6: "每訓練 100,000 步存一個 checkpoint 加入池中"
DEFAULT_CHECKPOINT_FREQ = 50_000
# RL-V3 EvalCallback (docs/TASK-STATE.md §2k4, 2026-09-30 使用者定案): "每
# 100k 步用當下模型 deterministic 跑 5 局...存 best_model.zip". 0 disables
# (e.g. a smoke-test run that doesn't want the extra wall-clock cost).
DEFAULT_EVAL_FREQ = 100_000
DEFAULT_EVAL_ROUNDS = 5
# 使用者 09-30：評估回合與 eval_gate／比賽同為 300 s；側向距離 3k/6k/9k 輪流
EVAL_ROUND_SECONDS = 300.0
EVAL_INIT_DIST_CYCLE_FT = (3000.0, 6000.0, 9000.0)

# RL-V1 named presets (2026-09-30 使用者拍板, decision 7 corrected same day):
# a reproducible hyperparameter bundle selectable by ``--preset``. Precedence
# is explicit CLI flag > preset > this tool's own plain default (see
# ``main()``'s resolution of gradient_steps/learning_rate/batch_size/
# net_arch below) -- a preset pins values for reproducibility/labeling, it
# doesn't silently override something the caller explicitly asked for.
PRESETS: Dict[str, Dict[str, Any]] = {
    "rl_v1": {
        # decision 7 (corrected 2026-09-30): "改回每個 vec-env step 做 1 次
        # gradient update -- train_freq=1、gradient_steps=1（原本 SB3 預設
        # 行為；8 env 時 update-to-data 為 1/8）". lr/batch/net are decision
        # 7's "維持不變" values, pinned explicitly here so this preset keeps
        # reproducing the same numbers even if SB3's own constructor
        # defaults change in a future version.
        "gradient_steps": 1,
        "learning_rate": 3e-4,
        "batch_size": 256,
        "net_arch": [256, 256],
        # ent_coef/gamma left unset here -> resolve_hyperparams falls back to
        # this tool's plain defaults ("auto"/0.99), i.e. rl_v1 is completely
        # untouched by the RL-V2 additions below (使用者原文：「rl_v1 行為必
        # 須不變」).
    },
    "rl_v2": {
        # RL-V2（2026-09-30 使用者拍板，多次補充後定案）. Same lr/batch/net as
        # rl_v1 (decision 3: "其他超參數同 rl_v1").
        "gradient_steps": 1,
        "learning_rate": 3e-4,
        "batch_size": 256,
        "net_arch": [256, 256],
        # decision 2: ent_coef 固定 0.05（不再 "auto"）.
        "ent_coef": 0.05,
        # gamma: 使用者最終定案 0.99（同 SB3 預設 -- 一開始暫填 0.999 標
        # PENDING，同日已用「使用者定案」訊息取代，此處只留最終值）.
        "gamma": 0.99,
        # decision 4: feature_version=2 (own yaw/roll -> sin/cos, 43-dim obs).
        "feature_version": 2,
        # decision 3: Neutral 20% (10%/10% head_on/beam_passing), Offensive
        # 50%, Defensive 30% -- arena.sim._GEOMETRY_MIX_V2's own value,
        # duplicated here as a literal tuple so this dict stays a complete,
        # self-contained record of what "rl_v2" means without needing to
        # cross-reference arena/sim.py.
        "geometry_mix": (0.10, 0.10, 0.50, 0.30),
        # decision 3: Offensive 距離改 500-1500 m (defensive 不變, 不在這裡
        # 出現 -- ArenaConfig.defensive_distance_range_m 保持它自己的預設).
        "offensive_distance_range_m": (500.0, 1500.0),
        # decision 1 + 三次補充: RewardConfig 欄位覆寫。shaping_v2_far_coef/
        # far_cap/near_floor_m/near_penalty 的最終值已經是 RewardConfig 的
        # dataclass 預設本身（§RewardConfig 定義處），這裡只需覆寫「v1/v2 行
        # 為必須不同」的三個欄位：shaping_mode、non_rl_step_penalty（決策 2:
        # rl_v2 為 -0.02，rl_v1 維持 -0.1）、energy_penalty_cap（三次補充:
        # rl_v2 為 -0.04，rl_v1 維持 -math.inf 無上限）。
        "reward_overrides": {
            "shaping_mode": "v2",
            "non_rl_step_penalty": -0.02,
            "energy_penalty_cap": -0.04,
        },
    },
    "rl_v3": {
        # RL-V3（2026-09-30 使用者定案，docs/TASK-STATE.md §2k4）: "承襲
        # rl_v2，只改三點" -- every non-reward field below is copied
        # verbatim from "rl_v2" above (gradient_steps/lr/batch/net/
        # ent_coef/gamma/feature_version/geometry_mix/
        # offensive_distance_range_m all unchanged); only reward_overrides
        # differs, by exactly the three points spec'd:
        #   1. 遠距上限 shaping_v2_far_cap: -0.05 (v2's RewardConfig
        #      dataclass default, never overridden by the rl_v2 preset
        #      above) -> -0.04.
        #   2. 能量懲罰上限 energy_penalty_cap: -0.04 (v2) -> -0.03.
        #   3. 非 RL 步改為「疊加」: non_rl_step_stacks False (v2, flat
        #      replace) -> True (stack on top of the normally-computed
        #      attack-zone/shaping terms); non_rl_step_penalty itself
        #      stays the same literal value (-0.02) as v2, only now added
        #      rather than substituted (see arena/rl/env.py
        #      RewardConfig.non_rl_step_stacks / ``_reward_for_step``).
        # Worst single non-terminal step: -0.04 (far shaping cap) + -0.03
        # (energy cap) + -0.02 (stacked non_rl_step_penalty) = -0.09 (使用
        # 者原文核對值，見 TASK-STATE §2k4).
        "gradient_steps": 1,
        "learning_rate": 3e-4,
        "batch_size": 256,
        "net_arch": [256, 256],
        "ent_coef": 0.05,
        "gamma": 0.99,
        "feature_version": 2,
        "geometry_mix": (0.10, 0.10, 0.50, 0.30),
        "offensive_distance_range_m": (500.0, 1500.0),
        "reward_overrides": {
            "shaping_mode": "v2",
            "non_rl_step_penalty": -0.02,
            "energy_penalty_cap": -0.03,
            "shaping_v2_far_cap": -0.04,
            "non_rl_step_stacks": True,
        },
    },
}


class SelfPlayPoolCallback(BaseCallback):
    """Every ``update_freq`` *actual* environment timesteps (counted across
    all parallel envs, i.e. ``self.num_timesteps``, not per-call), snapshot
    the current model into the self-play pool (spec §6). ``self.num_
    timesteps`` jumps by ``n_envs`` each call, not by 1, so a plain modulo
    check would skip most exact multiples -- track the last update point and
    fire once the gap has grown past ``update_freq`` instead."""

    def __init__(self, pool: SelfPlayPool, update_freq: int, tmp_dir: Path, verbose: int = 1) -> None:
        super().__init__(verbose)
        self._pool = pool
        self._update_freq = update_freq
        self._tmp_dir = Path(tmp_dir)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._last_update = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_update >= self._update_freq:
            self._last_update = self.num_timesteps
            tmp_path = self._tmp_dir / f"tmp_{self.num_timesteps}.zip"
            self.model.save(str(tmp_path))
            dest = self._pool.add_checkpoint(tmp_path, step=self.num_timesteps)
            tmp_path.unlink(missing_ok=True)
            if self.verbose:
                print(f"[selfplay_pool] added checkpoint at step {self.num_timesteps} -> {dest}")
        return True


class ArenaEvalCallback(BaseCallback):
    """RL-V3 EvalCallback (docs/TASK-STATE.md §2k4, 2026-09-30 使用者定
    案): every ``eval_freq`` *actual* environment timesteps (same "track
    the gap" logic as ``SelfPlayPoolCallback`` -- ``num_timesteps`` jumps
    by ``n_envs`` per call, not by 1), run ``n_rounds`` *deterministic*
    rounds of the current policy against ``eval_env``'s fixed opponent
    (safe_official_sac, beam_passing geometry -- see how ``eval_env`` is
    constructed in ``main()``) with a fixed per-round seed sequence, and
    keep the best checkpoint seen so far by ``(kills, total_t_att_s,
    total_margin)`` lexicographic comparison (Python tuple ``>``, so more
    kills always wins first, then more cumulative attack-cone time, then a
    larger score margin -- ``total_margin`` is ``sum(a.s_total - b.s_total)``
    across the ``n_rounds`` rounds, arena's own S_adv+S_kill scoring from
    ``arena.referee.SideScore``).

    Coordinator instruction (2026-09-30 磁碟爆滿事故後): must NOT write
    per-tick CSV/ACMI during training -- ``arena.match.run_round`` (reused
    indirectly via ``eval_env.step()``) is never given a csv_path/acmi_path
    here, so each of the ``n_rounds`` rounds produces no on-disk per-tick
    file at all (a single 180-round eval_gate batch already writes ~6.6 GB
    of per-tick logs; doing that every 100k steps during training would
    refill the disk). Only two things are written under ``run_dir``:
    ``eval_log.csv`` (one appended row per eval call, not per tick) and
    ``best_model.zip`` (overwritten in place, only when a new best is
    found) plus ``best_model_meta.json`` (a small summary of the current
    best, overwritten in place -- not one file per eval).
    """

    def __init__(
        self,
        run_dir: Path,
        eval_freq: int,
        eval_env: ArenaRLEnv,
        n_rounds: int = DEFAULT_EVAL_ROUNDS,
        base_seed: int = 0,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self._run_dir = Path(run_dir)
        self._eval_freq = int(eval_freq)
        self._eval_env = eval_env
        self._n_rounds = int(n_rounds)
        self._base_seed = int(base_seed)
        self._last_eval = 0
        self._best_score: Optional[Tuple[int, float, float]] = None
        self._log_path = self._run_dir / "eval_log.csv"
        self._best_path = self._run_dir / "best_model.zip"
        self._meta_path = self._run_dir / "best_model_meta.json"
        if not self._log_path.exists():
            with open(self._log_path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(
                    ["timestep", "kills", "deaths", "total_t_att_s", "total_margin", "is_best"]
                )

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self._eval_freq:
            self._last_eval = self.num_timesteps
            self._run_eval()
        return True

    def _run_eval(self) -> None:
        env = self._eval_env
        kills = 0
        deaths = 0
        total_t_att_s = 0.0
        total_margin = 0.0
        for i in range(self._n_rounds):
            # lateral offset round-robin 3k/6k/9k ft (使用者 09-30), so every
            # eval call covers all three regardless of n_rounds' seed draws
            dist_ft = EVAL_INIT_DIST_CYCLE_FT[i % len(EVAL_INIT_DIST_CYCLE_FT)]
            obs, _info = env.reset(seed=self._base_seed + i, options={"init_dist_ft": dist_ft})
            done = False
            while not done:
                action, _state = self.model.predict(obs, deterministic=True)
                obs, _reward, terminated, truncated, _info = env.step(action)
                done = bool(terminated or truncated)
            result = env.last_round_result
            assert result is not None, "ArenaRLEnv.step() must set last_round_result once terminated/truncated"
            if result.reason == "kill" and result.winner == "a":
                kills += 1
            elif result.winner == "b":
                deaths += 1
            total_t_att_s += result.scores["a"].t_att_s
            total_margin += result.scores["a"].s_total - result.scores["b"].s_total

        score: Tuple[int, float, float] = (kills, total_t_att_s, total_margin)
        is_best = self._best_score is None or score > self._best_score
        if is_best:
            self._best_score = score
            self.model.save(str(self._best_path))
            with open(self._meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "timestep": int(self.num_timesteps),
                        "kills": kills,
                        "deaths": deaths,
                        "total_t_att_s": total_t_att_s,
                        "total_margin": total_margin,
                        "n_rounds": self._n_rounds,
                        "base_seed": self._base_seed,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        with open(self._log_path, "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [int(self.num_timesteps), kills, deaths, total_t_att_s, total_margin, int(is_best)]
            )
        if self.verbose:
            print(
                f"[eval] step={self.num_timesteps} kills={kills} deaths={deaths} "
                f"t_att={total_t_att_s:.2f} margin={total_margin:.1f} best={is_best}"
            )


def make_env(
    rank: int,
    seed: int,
    reward_cfg: RewardConfig,
    rl_throttle: bool,
    pool_dir: Path,
    feature_version: int = 1,
    geometry_mix: Optional[Tuple[float, float, float, float]] = None,
    offensive_distance_range_m: Optional[Tuple[float, float]] = None,
) -> Callable[[], Any]:
    def _init():
        cfg = ArenaConfig(round_seconds=60.0)  # spec §5
        env = ArenaRLEnv(
            cfg=cfg,
            reward_cfg=reward_cfg,
            rl_throttle=rl_throttle,
            opponent_pool_dir=pool_dir,
            seed=seed + rank,
            feature_version=feature_version,
            geometry_mix=geometry_mix,
            offensive_distance_range_m=offensive_distance_range_m,
        )
        return Monitor(env)

    return _init


def _parse_ent_coef(s: str):
    """SAC ``ent_coef`` accepts the literal string ``"auto"`` or a float
    (RL-V2 decision 2: rl_v2 preset uses the float 0.05)."""
    if s == "auto":
        return "auto"
    try:
        return float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--ent-coef must be 'auto' or a float, got {s!r}") from None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rl-throttle", action="store_true", help="spec §2 throttle switch (default off, pending energy measurement; RL-V1 decision 1: stays False)")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None, help="apply a named, reproducible hyperparameter bundle (see PRESETS); explicit flags below still take precedence over it")
    p.add_argument("--gradient-steps", type=int, default=None, help="SAC gradient_steps per train_freq=1 call (RL-V1 decision 7, corrected 2026-09-30: SB3's own default behaviour, i.e. update-to-data ratio 1/n_envs); default 1 when neither this nor --preset is given")
    p.add_argument("--ent-coef", type=_parse_ent_coef, default=None, help="SAC ent_coef, 'auto' or a float (RL-V2 decision 2: rl_v2 preset = 0.05); default 'auto' when neither this nor --preset is given")
    p.add_argument("--gamma", type=float, default=None, help="SAC discount factor gamma (RL-V2 supplement A); default 0.99 when neither this nor --preset is given (rl_v2 preset also uses 0.99)")
    p.add_argument("--pool-update-freq", type=int, default=DEFAULT_POOL_UPDATE_FREQ)
    p.add_argument("--checkpoint-freq", type=int, default=DEFAULT_CHECKPOINT_FREQ, help="actual env timesteps between SB3 checkpoints")
    p.add_argument("--eval-freq", type=int, default=DEFAULT_EVAL_FREQ, help="RL-V3 EvalCallback (docs/TASK-STATE.md §2k4): actual env timesteps between deterministic eval rounds vs safe_official_sac; 0 disables (e.g. smoke tests)")
    p.add_argument("--eval-rounds", type=int, default=DEFAULT_EVAL_ROUNDS, help="rounds per eval call")
    p.add_argument("--eval-seed", type=int, default=0, help="base seed for the fixed eval round sequence (round i uses seed base+i, same rounds every eval call)")
    p.add_argument("--device", default="auto", help="torch device for the SAC learner (SAC.load/SAC(...) device=); opponents always run on CPU regardless (see arena/rl/env.py)")
    p.add_argument("--resume", default=None, help="path to an existing SAC .zip checkpoint to continue training from")
    p.add_argument("--runs-dir", default=None, help="override the runs/rl/<run-name>/ base directory (default: <project_root>/runs/rl)")
    return p


def resolve_hyperparams(args: argparse.Namespace) -> Dict[str, Any]:
    """RL-V1 decision 7 (corrected 2026-09-30) / RL-V2 decision 2 + 補充 A:
    resolve gradient_steps/lr/batch/net/ent_coef/gamma with precedence
    explicit CLI flag > ``--preset`` bundle > this tool's own plain default
    (== rl_v1's own numbers for gradient_steps/lr/batch/net, "auto"/0.99 for
    ent_coef/gamma, so an unadorned run stays exactly rl_v1's pre-RL-V2
    behaviour). Pure function of ``args`` (and the module-level ``PRESETS``)
    so it's unit-testable without constructing a real SAC model -- see
    tests/test_train_rl.py."""
    preset_cfg: Dict[str, Any] = PRESETS.get(args.preset, {}) if args.preset else {}
    gradient_steps = args.gradient_steps if args.gradient_steps is not None else preset_cfg.get("gradient_steps", 1)
    ent_coef = args.ent_coef if args.ent_coef is not None else preset_cfg.get("ent_coef", "auto")
    gamma = args.gamma if args.gamma is not None else preset_cfg.get("gamma", 0.99)
    return {
        "gradient_steps": gradient_steps,
        "learning_rate": preset_cfg.get("learning_rate", 3e-4),
        "batch_size": preset_cfg.get("batch_size", 256),
        "net_arch": preset_cfg.get("net_arch", [256, 256]),
        "train_freq": 1,  # RL-V1 decision 7: "train_freq=1（每個 vec-env step）"
        "ent_coef": ent_coef,  # RL-V2 decision 2
        "gamma": gamma,  # RL-V2 補充 A
    }


def resolve_reward_cfg(args: argparse.Namespace) -> RewardConfig:
    """Build this run's ``RewardConfig``. RL-V2's shaping/energy *literal*
    values (shaping_v2_far_coef/far_cap/near_floor_m/near_penalty/
    shaping_v2_dist_norm_m/shaping_v2_angle_norm_deg/shaping_v2_weight/
    shaping_v2_far_range_m) already are ``RewardConfig``'s own dataclass
    field defaults (see arena/rl/env.py), so they don't need repeating in
    ``PRESETS`` -- only the three fields whose *default* differs between
    rl_v1 and rl_v2 (shaping_mode, non_rl_step_penalty, energy_penalty_cap)
    are overridden here, via ``PRESETS[preset]["reward_overrides"]``. No
    separate ``--shaping-mode``/... CLI flags exist (out of scope for what
    was asked) -- ``--preset`` is the only lever for these."""
    preset_cfg: Dict[str, Any] = PRESETS.get(args.preset, {}) if args.preset else {}
    overrides: Dict[str, Any] = dict(preset_cfg.get("reward_overrides", {}))
    return RewardConfig(**overrides)


def resolve_env_extra(args: argparse.Namespace) -> Dict[str, Any]:
    """RL-V2 decisions 3 (geometry) / 4 (feature_version): resolve the three
    ``ArenaRLEnv`` constructor arguments that aren't reward or SAC
    hyperparameters. Like ``resolve_reward_cfg``, these are preset-only (no
    separate CLI flags) -- rl_v1 (or no preset) leaves all three at ``None``/
    1, which is ``ArenaRLEnv``'s own "unchanged from before RL-V2" default."""
    preset_cfg: Dict[str, Any] = PRESETS.get(args.preset, {}) if args.preset else {}
    return {
        "feature_version": preset_cfg.get("feature_version", 1),
        "geometry_mix": preset_cfg.get("geometry_mix"),
        "offensive_distance_range_m": preset_cfg.get("offensive_distance_range_m"),
    }


def main(argv: Optional[list] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    runs_base = Path(args.runs_dir) if args.runs_dir else (_PROJECT_ROOT / "runs" / "rl")
    run_dir = runs_base / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = run_dir / "selfplay_pool"
    checkpoints_dir = run_dir / "checkpoints"
    tb_dir = run_dir / "tb"

    reward_cfg = resolve_reward_cfg(args)
    env_extra = resolve_env_extra(args)

    hp = resolve_hyperparams(args)
    gradient_steps, learning_rate, batch_size, net_arch, train_freq, ent_coef, gamma = (
        hp["gradient_steps"], hp["learning_rate"], hp["batch_size"], hp["net_arch"], hp["train_freq"],
        hp["ent_coef"], hp["gamma"],
    )

    config_snapshot: Dict[str, Any] = {
        "run_name": args.run_name,
        "n_envs": args.n_envs,
        "total_steps": args.total_steps,
        "seed": args.seed,
        "rl_throttle": args.rl_throttle,
        "preset": args.preset,
        "train_freq": train_freq,
        "gradient_steps": gradient_steps,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "net_arch": net_arch,
        "ent_coef": ent_coef,
        "gamma": gamma,
        "feature_version": env_extra["feature_version"],
        "geometry_mix": env_extra["geometry_mix"],
        "offensive_distance_range_m": env_extra["offensive_distance_range_m"],
        "pool_update_freq": args.pool_update_freq,
        "checkpoint_freq": args.checkpoint_freq,
        "eval_freq": args.eval_freq,
        "eval_rounds": args.eval_rounds,
        "eval_seed": args.eval_seed,
        "device": args.device,
        "resume": args.resume,
        "reward_cfg": dataclasses.asdict(reward_cfg),
        "arena_cfg": dataclasses.asdict(ArenaConfig(round_seconds=60.0)),
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, ensure_ascii=False, indent=2)

    env_fns = [
        make_env(
            i, args.seed, reward_cfg, args.rl_throttle, pool_dir,
            feature_version=env_extra["feature_version"],
            geometry_mix=env_extra["geometry_mix"],
            offensive_distance_range_m=env_extra["offensive_distance_range_m"],
        )
        for i in range(args.n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns)

    if args.resume:
        model = SAC.load(
            args.resume, env=vec_env, device=args.device, tensorboard_log=str(tb_dir),
            learning_rate=learning_rate, batch_size=batch_size, train_freq=train_freq, gradient_steps=gradient_steps,
            ent_coef=ent_coef, gamma=gamma,
        )
        reset_num_timesteps = False
    else:
        model = SAC(
            "MlpPolicy", vec_env, verbose=1, seed=args.seed, device=args.device, tensorboard_log=str(tb_dir),
            learning_rate=learning_rate, batch_size=batch_size, train_freq=train_freq, gradient_steps=gradient_steps,
            ent_coef=ent_coef, gamma=gamma,
            policy_kwargs=dict(net_arch=net_arch),
        )
        reset_num_timesteps = True

    pool = SelfPlayPool(pool_dir)
    callback_list: List[BaseCallback] = [
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),
            save_path=str(checkpoints_dir),
            name_prefix="sac",
        ),
        SelfPlayPoolCallback(pool, args.pool_update_freq, run_dir / "_tmp_pool_saves"),
    ]
    if args.eval_freq > 0:
        # RL-V3 EvalCallback (docs/TASK-STATE.md §2k4): a single-process,
        # un-vectorized ArenaRLEnv, opponent pinned to safe_official_sac
        # (fixed_opponent_kind) and geometry pinned to beam_passing
        # (geometry_mix=(0,1,0,0) -- see arena/sim.py
        # sample_training_init_geometry's (head_on, beam_passing,
        # offensive, defensive) mix order). Built once here and reused
        # across every eval call by the callback (not per-call), so the
        # opponent's own internal SB3 SAC.load() cost (ArenaRLEnv's
        # ``_cached_safe_official_sac``, see its docstring) is paid once.
        eval_env = ArenaRLEnv(
            cfg=ArenaConfig(round_seconds=EVAL_ROUND_SECONDS),
            reward_cfg=reward_cfg,
            rl_throttle=args.rl_throttle,
            opponent_pool_dir=pool_dir,
            seed=args.eval_seed,
            feature_version=env_extra["feature_version"],
            geometry_mix=(0.0, 1.0, 0.0, 0.0),
            offensive_distance_range_m=env_extra["offensive_distance_range_m"],
            fixed_opponent_kind="safe_official_sac",
        )
        callback_list.append(
            ArenaEvalCallback(
                run_dir, args.eval_freq, eval_env,
                n_rounds=args.eval_rounds, base_seed=args.eval_seed,
            )
        )
    callbacks = CallbackList(callback_list)

    t0 = time.monotonic()
    model.learn(total_timesteps=args.total_steps, callback=callbacks, reset_num_timesteps=reset_num_timesteps, progress_bar=False)
    elapsed_s = time.monotonic() - t0

    final_path = run_dir / "final_model.zip"
    model.save(str(final_path))

    n_updates = getattr(model, "_n_updates", None)
    throughput = {
        "elapsed_s": elapsed_s,
        "env_steps_this_call": args.total_steps,
        "env_steps_per_s": args.total_steps / elapsed_s if elapsed_s > 0 else None,
        "sac_n_updates_total": n_updates,
        "sac_updates_per_s": (n_updates / elapsed_s) if (n_updates is not None and elapsed_s > 0) else None,
        "num_timesteps_total": int(model.num_timesteps),
    }
    with open(run_dir / "throughput.json", "w", encoding="utf-8") as f:
        json.dump(throughput, f, ensure_ascii=False, indent=2)

    print(f"final model saved to {final_path}")
    print(json.dumps(throughput, ensure_ascii=False, indent=2))

    vec_env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
