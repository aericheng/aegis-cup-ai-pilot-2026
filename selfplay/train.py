"""PPO self-play training (SB3 PPO, MlpPolicy, SubprocVecEnv).

    .venv/Scripts/python.exe selfplay/train.py --run smoke --total-steps 500000 --n-envs 16
    .venv/Scripts/python.exe selfplay/train.py --resume selfplay/out/smoke/checkpoints/latest.zip --total-steps 100000

Everything goes to ``selfplay/out/<run>/``:
  config.json             CLI args + EnvConfig of the first session (resume sessions add config_sNN.json)
  checkpoints/*.zip       SB3 checkpoints (``latest.zip`` = newest), resumable
  pool/snap_*.npz         actor snapshots = the self-play opponent pool
  logs/sNN/               SB3 logger per session: progress.csv + tensorboard events
  episodes.csv            one row per finished episode (opponent, outcome, reason, min altitude, ...)
  throughput_sNN.json     measured env-steps/s of that session, startup excluded
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any, Dict, List, Optional  # noqa: E402

from selfplay.config import (REWARD_PART_FIELDS, EnvConfig, OpponentMix, RewardConfig,  # noqa: E402
                             env_config_from_dict, parse_opening_mix, to_jsonable)

OUT_ROOT = REPO / "selfplay" / "out"
EPISODE_FIELDS = [
    "timesteps", "opponent", "learner_side", "result", "reason", "learner_crashed", "enemy_crashed",
    "t_att_learner", "t_att_enemy", "s_learner", "s_enemy", "min_alt_learner_m", "min_alt_enemy_m",
    "guard_s_learner", "guard_s_enemy", "length_s", "init_dist_m", "return", "steps", "sim_seed", "terminal_reward", "opening",
]
# initial sampling probability of each throttle bin of an untrained policy (EnvConfig.throttle_levels = 3):
# idle / military / full afterburner. The old 21-bin policy never lit the afterburner (2-7 % of the time).
THROTTLE_INIT_PROBS = {3: (0.15, 0.15, 0.70)}


def episode_fields(log_reward_parts: bool = False) -> List[str]:
    """episodes.csv columns: the classic 22, plus the ``rp_*`` reward parts only when they are logged."""
    return list(EPISODE_FIELDS) + (list(REWARD_PART_FIELDS) if log_reward_parts else [])


def init_throttle_bias(policy, n_levels: int) -> None:
    """Untrained policy: set the throttle logits' bias to log(THROTTLE_INIT_PROBS). SB3's action_net has gain
    0.01 and zero bias, so the initial logits are ~ the bias and the throttle axis starts at those probabilities."""
    import numpy as np
    import torch

    nvec = [int(n) for n in policy.action_space.nvec]
    if nvec[3] != n_levels:
        raise ValueError(f"policy throttle axis has {nvec[3]} bins, expected {n_levels}")
    off = sum(nvec[:3])
    probs = THROTTLE_INIT_PROBS[n_levels]
    with torch.no_grad():
        bias = policy.action_net.bias
        bias[off:off + n_levels] = torch.tensor(np.log(np.asarray(probs, dtype=np.float64)), dtype=bias.dtype)


def make_env_fn(rank: int, env_cfg: Dict[str, Any], seed: int):
    def _init():
        import os

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        from selfplay.config import env_config_from_dict as _from
        from selfplay.env import SelfPlayEnv

        return SelfPlayEnv(_from(env_cfg), seed=seed + 1000 * rank)

    return _init


def opp_group(kind: str) -> str:
    return "selfplay" if kind.startswith("snap:") else kind


def build_callback(run_dir: Path, args, session: int, log_reward_parts: bool = False):
    from stable_baselines3.common.callbacks import BaseCallback

    from selfplay.policy import NumpyPolicy

    class SelfPlayCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.pool_dir = run_dir / "pool"
            self.ckpt_dir = run_dir / "checkpoints"
            self.pool_dir.mkdir(parents=True, exist_ok=True)
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            self.ep_path = run_dir / "episodes.csv"
            new = not self.ep_path.exists()
            fields = episode_fields(log_reward_parts)
            if not new:
                # the header is only written for a new file: appending rows with another column set to an old file
                # would shift every value after the first difference, without any error
                with open(self.ep_path, newline="", encoding="utf-8") as fh:
                    header = next(csv.reader(fh), [])
                if header != fields and (log_reward_parts or any(h.startswith("rp_") for h in header)):
                    raise SystemExit(f"{self.ep_path} has columns {header[len(EPISODE_FIELDS):]!r} after the classic "
                                     f"{len(EPISODE_FIELDS)}, this session writes {fields[len(EPISODE_FIELDS):]!r}: "
                                     "log_reward_parts must be the same for the whole run")
            # PFSP: learner (wins, games) per pool snapshot, over all workers and all
            # sessions (rebuilt from episodes.csv on resume), pushed to every worker.
            self.pfsp: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
            if not new:
                with open(self.ep_path, newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("opponent", "").startswith("snap:"):
                            st = self.pfsp[row["opponent"][5:]]
                            st[0] += float(row["result"]) == 1
                            st[1] += 1.0
            self._ep_file = open(self.ep_path, "a", newline="", encoding="utf-8")
            self._ep = csv.DictWriter(self._ep_file, fieldnames=fields, extrasaction="ignore")
            if new:
                self._ep.writeheader()
            self.stats: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            self.t_first: Optional[float] = None
            self.steps_first = 0
            self.next_snap = 0
            self.next_ckpt = 0

        def snapshot(self) -> None:
            path = self.pool_dir / f"snap_{self.num_timesteps:012d}.npz"
            NumpyPolicy.from_sb3(self.model.policy).save(path)

        def checkpoint(self) -> None:
            path = self.ckpt_dir / f"ppo_{self.num_timesteps:012d}.zip"
            self.model.save(path)
            self.model.save(self.ckpt_dir / "latest.zip")

        def _on_training_start(self) -> None:
            if not any(self.pool_dir.glob("*.npz")):
                self.snapshot()  # random-init policy: the pool is never empty
            self.next_snap = (self.num_timesteps // args.snapshot_every + 1) * args.snapshot_every
            self.next_ckpt = (self.num_timesteps // args.save_every + 1) * args.save_every

        def _on_step(self) -> bool:
            if self.t_first is None:
                self.t_first = time.perf_counter()
                self.steps_first = self.num_timesteps
            for info in self.locals.get("infos", []):
                out = info.get("outcome")
                if out is not None:
                    row = dict(out, timesteps=self.num_timesteps)
                    self._ep.writerow(row)
                    self.stats[opp_group(out["opponent"])].append(out)
                    if out["opponent"].startswith("snap:"):
                        st = self.pfsp[out["opponent"][5:]]
                        st[0] += out["result"] == 1
                        st[1] += 1.0
            if self.num_timesteps >= self.next_snap:
                self.snapshot()
                self.next_snap += args.snapshot_every
            if self.num_timesteps >= self.next_ckpt:
                self.checkpoint()
                self.next_ckpt += args.save_every
            return True

        def _on_rollout_start(self) -> None:
            # pursuit-scale curriculum (selfplay/config.py RewardConfig.pursuit_*)
            self.training_env.env_method("set_progress", self.num_timesteps + args.pursuit_progress_offset)
            self.training_env.env_method("set_pfsp_stats", {k: tuple(v) for k, v in self.pfsp.items()})

        def _on_rollout_end(self) -> None:
            self._ep_file.flush()
            for grp, outs in self.stats.items():
                n = len(outs)
                self.logger.record(f"opp_{grp}/episodes", n)
                self.logger.record(f"opp_{grp}/win", sum(o["result"] == 1 for o in outs) / n)
                self.logger.record(f"opp_{grp}/loss", sum(o["result"] == -1 for o in outs) / n)
                self.logger.record(f"opp_{grp}/kill", sum(o["reason"] == "kill" and o["result"] == 1 for o in outs) / n)
                self.logger.record(f"opp_{grp}/crash", sum(o["learner_crashed"] for o in outs) / n)
                self.logger.record(f"opp_{grp}/min_alt_m", min(o["min_alt_learner_m"] for o in outs))
                self.logger.record(f"opp_{grp}/len_s", sum(o["length_s"] for o in outs) / n)
            self.stats.clear()
            if self.t_first is not None:
                el = time.perf_counter() - self.t_first
                if el > 0:
                    self.logger.record("time/env_steps_per_s_excl_startup", (self.num_timesteps - self.steps_first) / el)

        def _on_training_end(self) -> None:
            self.checkpoint()
            self.snapshot()
            self._ep_file.close()
            el = time.perf_counter() - (self.t_first or time.perf_counter())
            steps = self.num_timesteps - self.steps_first
            rep = {"session": session, "env_steps": steps, "seconds_excl_startup": el,
                   "env_steps_per_s": steps / el if el > 0 else None, "n_envs": args.n_envs,
                   "device": str(self.model.device), "final_timesteps": self.num_timesteps}
            (run_dir / f"throughput_s{session:02d}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print("THROUGHPUT", json.dumps(rep))

    return SelfPlayCallback()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=None, help="run name under selfplay/out/ (default: timestamp)")
    p.add_argument("--resume", default=None, help="checkpoint .zip to continue from (same run directory)")
    p.add_argument("--total-steps", type=int, default=1_000_000, help="env steps to train in this session")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=1024, help="rollout length per env")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--n-epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--net", default="256,256", help="hidden sizes, shared by pi and vf (separate nets)")
    p.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=200_000, help="checkpoint interval (env steps)")
    p.add_argument("--snapshot-every", type=int, default=100_000, help="pool snapshot interval (env steps)")
    p.add_argument("--opp-mix", default="", help="e.g. selfplay=0.5,a150=0.25,dive_low=0.2,straight=0.05,latest_frac=0.5")
    p.add_argument("--w-pursuit", type=float, default=0.0, help="RewardConfig.w_pursuit (per second; 0 = sp-v1 reward)")
    p.add_argument("--w-pos-dense", type=float, default=0.0, help="RewardConfig.w_pos_dense (per p*s; 0 = off)")
    p.add_argument("--pursuit-anneal-steps", type=float, default=30_000_000)
    p.add_argument("--pursuit-progress-offset", type=float, default=0.0,
                   help="added to num_timesteps for the pursuit curriculum (warm starts: past the anneal)")
    p.add_argument("--w-prox", type=float, default=0.0, help="RewardConfig.w_prox (per second; 0 = off)")
    p.add_argument("--w-alt", type=float, default=0.0,
                   help="RewardConfig.w_alt: dense low-altitude penalty per second (0 = off)")
    p.add_argument("--alt-threshold-m", type=float, default=300.0, help="RewardConfig.alt_threshold_m")
    p.add_argument("--w-kill", type=float, default=0.0, help="RewardConfig.w_kill: extra terminal reward for a kill")
    p.add_argument("--w-idle", type=float, default=0.0,
                   help="RewardConfig.w_idle: per-second penalty while nobody is within idle_ata_deg of the other")
    p.add_argument("--idle-ata-deg", type=float, default=30.0, help="RewardConfig.idle_ata_deg")
    p.add_argument("--enemy-crash-win-scale", type=float, default=1.0,
                   help="RewardConfig.enemy_crash_win_scale: share of w_win paid when the enemy hits the ground "
                        "(sp-v5: 0)")
    p.add_argument("--guard", action="store_true",
                   help="EnvConfig.guard: ground guard on the learner and snapshot opponents during training (sp-v5)")
    p.add_argument("--guard-floor-m", type=float, default=100.0, help="EnvConfig.guard_floor_m")
    p.add_argument("--guard-look-s", type=float, default=5.0, help="EnvConfig.guard_look_ahead_s")
    p.add_argument("--throttle-levels", type=int, default=None,
                   help="EnvConfig.throttle_levels: 3 = three throttle bins (idle / military / full afterburner; output "
                        "dim 66, throttle logits start at p = .15/.15/.70); default = the classic 21 bins. "
                        "New runs only, not combinable with --init-from, may not change on --resume")
    p.add_argument("--log-reward-parts", action="store_true",
                   help="EnvConfig.log_reward_parts: add the whole-episode sum of each reward term (rp_* columns) to "
                        "episodes.csv; a run must keep it on or off for its whole life")
    p.add_argument("--frozen-path", default="",
                   help="EnvConfig.frozen_path: the .npz policy played by the 'frozen' opponent (--opp-mix frozen=P, "
                        "sp-v6 arm A'). Needed exactly when frozen > 0; recorded as given; may not change on --resume")
    p.add_argument("--init-from", default=None,
                   help="new run only: copy policy+value weights from this SB3 .zip (same obs/action/net)")
    p.add_argument("--round-seconds", type=float, default=300.0)
    p.add_argument("--opening", default="host_1008", choices=["host_1008", "arena"])
    p.add_argument("--opening-mix", default="",
                   help="per-episode opening draw, e.g. host_1008=0.5,offensive=0.2,defensive=0.2,head_on=0.1 "
                        "(empty = always --opening)")
    return p


def parse_args(argv=None):
    return build_parser().parse_args(argv)


# On --resume these PPO attributes are re-read every update, so a new value is applied.
RESUME_APPLIED = ("lr", "ent_coef", "clip_range", "n_epochs", "batch_size", "vf_coef", "max_grad_norm", "target_kl")
# On --resume these are fixed by the checkpoint / the run's config.json (rollout buffer
# size, return discount -- which must equal the reward shaping's gamma --, network shape,
# environment rules); a non-default value is ignored with a warning.
RESUME_IGNORED = ("n_steps", "gamma", "gae_lambda", "net", "round_seconds", "opening",
                  "w_pursuit", "w_pos_dense", "pursuit_anneal_steps", "w_prox", "w_alt", "alt_threshold_m",
                  "w_kill", "w_idle", "idle_ata_deg", "opening_mix", "init_from",
                  "enemy_crash_win_scale", "guard", "guard_floor_m", "guard_look_s")


def resume_overrides(args) -> tuple:
    """(applied: {flag: value}, ignored: [flag, ...]) for the flags given a non-default value."""
    defaults = build_parser().parse_args([])
    changed = [k for k in vars(args) if getattr(args, k) != getattr(defaults, k)]
    applied = {k: getattr(args, k) for k in RESUME_APPLIED if k in changed}
    ignored = [k for k in RESUME_IGNORED if k in changed]
    return applied, ignored


def apply_resume_overrides(model, applied: dict) -> None:
    from stable_baselines3.common.utils import get_schedule_fn

    for k, v in applied.items():
        if k == "lr":
            model.learning_rate = v
            model.lr_schedule = get_schedule_fn(v)
        elif k == "clip_range":
            model.clip_range = get_schedule_fn(v)
        else:
            setattr(model, k, v)


def check_frozen(frozen: float, frozen_path: str, where: str = "") -> None:
    """The 'frozen' opponent needs a policy file, and a policy file is only meaningful with a frozen share."""
    if frozen > 0:
        if not frozen_path:
            raise SystemExit(f"{where}--opp-mix frozen={frozen} needs --frozen-path (the .npz the frozen opponent plays)")
        if not Path(frozen_path).is_file():
            raise SystemExit(f"{where}--frozen-path {frozen_path!r} is not a file")
    elif frozen_path:
        raise SystemExit(f"{where}--frozen-path {frozen_path!r} is given but the opponent mix has frozen = {frozen}: "
                         "the file would never be played; set frozen > 0 in --opp-mix or drop the flag")


def check_new_run_args(args) -> None:
    """Refuse impossible flag combinations of a NEW run before anything is created on disk."""
    check_frozen(OpponentMix.parse(args.opp_mix).frozen, args.frozen_path)
    if args.throttle_levels is not None:
        from selfplay.actions import throttle_table

        try:
            throttle_table(args.throttle_levels)
        except ValueError as e:
            raise SystemExit(f"--throttle-levels: {e}") from None
        if args.init_from:
            raise SystemExit(f"--throttle-levels {args.throttle_levels} cannot be combined with --init-from: the "
                             "output layer would have 3 throttle logits instead of 21 (66 instead of 84 outputs), "
                             "the source weights do not fit")


def check_resume_compat(args, env_cfg: EnvConfig) -> None:
    """--resume keeps the run's own EnvConfig (config.json). The two switches below change the network's output
    size / the episodes.csv columns, so a flag that contradicts the run is an error, not a silently ignored value.
    A flag that is not given just follows the run (log_reward_parts is a store_true: 'off' = 'not given')."""
    if args.throttle_levels is not None and args.throttle_levels != env_cfg.throttle_levels:
        raise SystemExit(f"--resume: --throttle-levels {args.throttle_levels} but the run was started with "
                         f"throttle_levels={env_cfg.throttle_levels}; the checkpoint's output layer is fixed")
    if args.log_reward_parts and not env_cfg.log_reward_parts:
        raise SystemExit("--resume: --log-reward-parts but the run was started without it; its episodes.csv has "
                         "no rp_* columns and rows with more fields would be shifted")
    if args.frozen_path and args.frozen_path != env_cfg.frozen_path:
        raise SystemExit(f"--resume: --frozen-path {args.frozen_path!r} but the run was started with "
                         f"frozen_path={env_cfg.frozen_path!r}; the frozen opponent is fixed for the life of a run")


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.resume:
        check_new_run_args(args)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    torch.set_num_threads(args.torch_threads)

    if args.resume:
        ckpt = Path(args.resume).resolve()
        run_dir = ckpt.parent.parent
        env_cfg = env_config_from_dict(json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["env"])
        check_resume_compat(args, env_cfg)
        if args.opp_mix:
            env_cfg.opponents = OpponentMix.parse(args.opp_mix, env_cfg.opponents)
        check_frozen(env_cfg.opponents.frozen, env_cfg.frozen_path, "--resume: ")
    else:
        name = args.run or time.strftime("run-%Y%m%d-%H%M%S")
        run_dir = OUT_ROOT / name
        if (run_dir / "config.json").exists():
            raise SystemExit(f"{run_dir} already has a run; use --resume or another --run")
        run_dir.mkdir(parents=True, exist_ok=True)
        env_cfg = EnvConfig(
            reward=RewardConfig(gamma=args.gamma, w_pursuit=args.w_pursuit, w_pos_dense=args.w_pos_dense,
                                pursuit_anneal_steps=args.pursuit_anneal_steps, w_prox=args.w_prox,
                                w_alt=args.w_alt, alt_threshold_m=args.alt_threshold_m,
                                w_kill=args.w_kill, w_idle=args.w_idle, idle_ata_deg=args.idle_ata_deg,
                                enemy_crash_win_scale=args.enemy_crash_win_scale),
            opponents=OpponentMix.parse(args.opp_mix),
            round_seconds=args.round_seconds,
            opening_preset=args.opening,
            opening_mix=parse_opening_mix(args.opening_mix),
            guard=args.guard, guard_floor_m=args.guard_floor_m, guard_look_ahead_s=args.guard_look_s,
            throttle_levels=args.throttle_levels, log_reward_parts=args.log_reward_parts,
            frozen_path=args.frozen_path,
        )
    env_cfg.pool_dir = str(run_dir / "pool")
    session = len(list((run_dir / "logs").glob("s*"))) if (run_dir / "logs").exists() else 0
    cfg_dump = {"args": vars(args), "env": to_jsonable(env_cfg), "session": session}
    (run_dir / ("config.json" if session == 0 else f"config_s{session:02d}.json")).write_text(
        json.dumps(cfg_dump, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    env_dict = to_jsonable(env_cfg)
    seed = args.seed + 7919 * session
    venv = VecMonitor(SubprocVecEnv([make_env_fn(i, env_dict, seed) for i in range(args.n_envs)], start_method="spawn"))
    venv.seed(seed)

    if args.resume:
        model = PPO.load(str(ckpt), env=venv, device=args.device)
        applied, ignored = resume_overrides(args)
        apply_resume_overrides(model, applied)
        if applied:
            print(f"resume: applied overrides {applied}", flush=True)
        if ignored:
            print("WARNING resume: ignored flags (fixed by the checkpoint / run config.json): "
                  + ", ".join(f"--{k.replace('_', '-')}={getattr(args, k)}" for k in ignored), flush=True)
    else:
        hidden = [int(x) for x in args.net.split(",") if x]
        model = PPO(
            "MlpPolicy", venv, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range,
            ent_coef=args.ent_coef, vf_coef=args.vf_coef, max_grad_norm=args.max_grad_norm, target_kl=args.target_kl,
            policy_kwargs=dict(net_arch=dict(pi=hidden, vf=hidden), activation_fn=torch.nn.Tanh),
            seed=args.seed, device=args.device, verbose=0,
        )
        if env_cfg.throttle_levels is not None:  # before --init-from (refused for this case by check_new_run_args)
            init_throttle_bias(model.policy, env_cfg.throttle_levels)
            print(f"throttle-levels {env_cfg.throttle_levels}: action_net bias for the throttle bins set to log"
                  f"{THROTTLE_INIT_PROBS[env_cfg.throttle_levels]}", flush=True)
        if args.init_from:
            src = PPO.load(str(Path(args.init_from).resolve()), device=args.device)
            model.policy.load_state_dict(src.policy.state_dict())
            print(f"init-from: copied policy weights from {args.init_from}", flush=True)
            del src
    model.set_logger(configure(str(run_dir / "logs" / f"s{session:02d}"), ["stdout", "csv", "tensorboard"]))
    print(f"startup {time.perf_counter() - t0:.1f}s; run_dir={run_dir}; session={session}; "
          f"start timesteps={model.num_timesteps}", flush=True)
    cb = build_callback(run_dir, args, session, log_reward_parts=env_cfg.log_reward_parts)
    try:
        model.learn(total_timesteps=args.total_steps, callback=cb, reset_num_timesteps=not args.resume,
                    progress_bar=False)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
