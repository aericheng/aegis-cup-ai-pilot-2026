"""6d-1: PPO self-play training entirely on the GPU (TrainEnv + selfplay/gpu/ppo.py).

    .venv/Scripts/python.exe -B selfplay/gpu/train_gpu.py --run C1_s0 --seed 0 --total-samples 300000000 \
        --n-games 16384 --n-steps 32 --batch-size 65536 --n-epochs 4
    .venv/Scripts/python.exe -B selfplay/gpu/train_gpu.py --resume selfplay/out/gpu/train/C1_s0 [--total-samples N]

Environment and reward = the P0-b N arm (``--env-config``, default selfplay/out/sp-v6-p0/p0b/armN_s0/config.json:
reward weights, opponent mix, guard, 3 throttle levels, 300 s rounds, host_1008).  PPO defaults = the CPU run's
(train.py / that config.json): lr 3e-4 constant (unless ``--lr-decay-start N``: from N samples on, lr falls
linearly to 0 at the run's last update; default -1 = off, bit-identical), gamma 0.995, gae_lambda 0.95, clip 0.2, ent 0.001, vf 0.5,
max_grad_norm 0.5, no target_kl, net 256,256 Tanh (separate pi / vf).

One "sample" = one learner decision step of one game (G per env step), = SB3's num_timesteps.

Output ``<out-root>/<run>/`` (default out-root selfplay/out/gpu/train; an existing directory is refused unless
--resume): config.json, progress.jsonl (one row per update), status.json (overwritten every update),
pool/snap_<samples:012d>.npz (NumpyPolicy snapshots = the opponent pool, also added to the env's pool),
checkpoints/ckpt_<samples>.pt (newest --keep-ckpt kept) + final.pt, stdout/stderr when started detached.
A checkpoint holds the model, Adam, the env's complete state (every buffer, so a resume continues the very same
rounds), the snapshot list, PFSP counts (part of the env state), the sample counters and every RNG state.

6d-2 round desynchronisation (``--desync-steps N``, default 0 = off, bit-identical to the 6d-1 trainer): before the
first update every game i draws an offset off[i] uniform in [0, N) from the run seed (its own numpy Generator; the
global RNGs are untouched); at decision step k (counted from 0 over the whole run) the games with off[i] == k have
their current round ended once, as an "invalid" round (``force_end``: F16Batch's per-aircraft ``bad`` flag, which
DuelBatch turns into reason invalid at the first physics tick, see force_end), and the env's auto reset starts a new
one.  Their samples of this rollout are dropped by ppo.invalid_mask, they get reward 0, the env leaves them out of
PFSP, and the trainer leaves them out of the episode statistics.  Counted apart: ``n_forced_total``;
``n_invalid_total`` (progress.jsonl / status.json) counts only the invalid rounds we did not force.  The offsets and
the decision-step counter are in the checkpoint (a resume neither redraws nor repeats them), and in
``desync_offsets.npy``.

6e-1 population opponents (off unless the --env-config file says so; off = the 6d-2 trainer bit for bit): the env
config's ``env.opponents.population`` (float weight, normalised together with the other opponent weights) and the
file's top-level ``population`` (a list of snapshot npz paths, relative to the repo root; sibling of ``env``).  The
members are fixed (TrainEnv's extra snapshot slots, never updated or evicted), picked per round by PFSP on their own
counts.  Each member's name = its run directory (``.../<run>/pool/snap_*.npz``).  config.json gets ``population``
(weight, members: name / path / sha256); progress.jsonl rows and status.json get ``population_cum`` ({name: {n, w}},
the env's cumulative PFSP counts: valid finished rounds, learner wins); ``ep`` gets ``per_kind.population`` and
``population_members`` (this update's rounds per member, the same rounds as per_kind).  The sha256 of every member
is checked again at the end of the session (and against config.json on --resume): a change ends with state
``error_population_sha`` (exit code 3).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from typing import Dict, List, Optional  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from selfplay.actions import throttle_table  # noqa: E402
from selfplay.config import N_BINS, REWARD_PART_NAMES, env_config_from_dict, to_jsonable  # noqa: E402
from selfplay.gpu.duel_batch import REASONS  # noqa: E402
from selfplay.gpu.duel_env import POOL_DIR, OpeningPool  # noqa: E402
from selfplay.gpu.ppo import (ActorCritic, PPOConfig, RolloutBuffer, compute_gae, invalid_mask,  # noqa: E402
                              make_optimizer, ppo_update, to_numpy_policy)
from selfplay.gpu.train_env import KIND_NAMES, KIND_POP, KIND_SNAP, TrainEnv  # noqa: E402

OUT_ROOT = REPO / "selfplay" / "out" / "gpu" / "train"
DEFAULT_ENV_CONFIG = REPO / "selfplay" / "out" / "sp-v6-p0" / "p0b" / "armN_s0" / "config.json"
DEFAULT_POOL = POOL_DIR / "pool_train_32768.npz"
# fixed by the run (config.json) on --resume
RUN_FIXED = ("seed", "n_games", "n_steps", "batch_size", "n_epochs", "lr", "gamma", "gae_lambda", "clip_range",
             "ent_coef", "vf_coef", "max_grad_norm", "net", "snapshot_every", "save_every", "env_config",
             "opening_pool", "snapshot_capacity", "device", "keep_ckpt", "no_graph", "desync_steps",
             "lr_decay_start")
DESYNC_SALT = 6002     # the offsets' Generator = default_rng([seed, DESYNC_SALT])


def lr_decay_factor(n: int, start: int, n_end: int) -> float:
    """lr multiplier before the update that starts with n samples collected: 1 up to ``start``, then linear to
    1/(number of remaining updates) at the last update (n_end = samples at the end of the run)."""
    if n_end <= start:
        return 1.0
    return min(1.0, (n_end - n) / (n_end - start))


def desync_offsets(seed: int, n_games: int, n_steps: int) -> np.ndarray:
    """off[i] uniform in [0, n_steps) for every game, from the run seed (own Generator, global RNGs untouched)."""
    return np.random.default_rng([int(seed), DESYNC_SALT]).integers(0, int(n_steps), size=int(n_games))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def population_member_name(path: str) -> str:
    """``.../<run>/pool/snap_*.npz`` -> ``<run>``."""
    pp = Path(path)
    return pp.parent.parent.name if pp.parent.name == "pool" else pp.stem


def load_env_config(path) -> tuple:
    """6e-1: the --env-config file -> (EnvConfig, population weight, [member paths as written], raw env dict).
    The two population keys are taken out before selfplay.config parses the rest (OpponentMix / EnvConfig do not
    know them); without them the result is exactly env_config_from_dict(file["env"])."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    env_d = d["env"]
    parse_d = json.loads(json.dumps(env_d))
    w = float(parse_d.get("opponents", {}).pop("population", 0.0) or 0.0)
    if "population" in parse_d:
        raise SystemExit("--env-config: 'population' (the member list) belongs at the file's top level, next to 'env'")
    members = d.get("population") or []
    if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
        raise SystemExit("--env-config: top-level 'population' must be a list of npz paths")
    if not np.isfinite(w) or w < 0:
        raise SystemExit(f"--env-config: opponents.population {w} must be >= 0")
    if w > 0 and not members:
        raise SystemExit("--env-config: opponents.population > 0 but the top-level 'population' list is empty")
    return env_config_from_dict(parse_d), w, list(members), env_d


def resolve_member(path: str) -> Path:
    pp = Path(path)
    return pp if pp.is_absolute() else REPO / pp


def force_end(env: TrainEnv, games: torch.Tensor) -> None:
    """End the current round of the games ``games`` ((G,) bool) in the next ``env.step``, as an invalid round.

    Sets F16Batch's per-aircraft ``bad`` flag of both aircraft of each game, in place (the CUDA graph's static
    buffer, so it works for graph replay and for eager steps alike).  Then, in that step: F16Batch._merge treats the
    aircraft as not alive (no state update, ``bad`` stays True; f16_batch.py:260-268), DuelBatch.step passes ``bad``
    to the referee (duel_batch.py:694-696), the referee ends the round at the first physics tick with reason
    invalid (duel_batch.py:509-515), TrainEnv gives it reward 0 / parts 0, counts it in n_invalid_total, leaves it
    out of PFSP (train_env.py:707-723) and resets it from the opening pool, whose ``bad`` is False (train_env.py:550,
    f16_batch.py:215).  No non-finite number is written anywhere (the frozen state stays the last finite one)."""
    env.sim.state["bad"].logical_or_(games.repeat(2))

# ------------------------------------------------------------------ episode statistics (on the device)
STAT_COLS = (["n", "win", "loss", "draw"] + [f"reason_{r or 'none'}" for r in REASONS]
             + ["learner_crash", "enemy_crash", "low300", "length_s", "t_att_learner", "t_att_enemy"]
             + [f"rp_{n}" for n in REWARD_PART_NAMES]
             + ["invalid", "timeout_win", "timeout_loss", "kill_win", "kill_loss", "guard_s_learner", "min_alt_sum"])
SC = {k: i for i, k in enumerate(STAT_COLS)}
I_REASON = {r: SC[f"reason_{r or 'none'}"] for r in REASONS}


class EpisodeStats:
    """Per-opponent-kind sums over the rounds that ended, accumulated with one-hot matmuls (deterministic)."""

    def __init__(self, cap: int, device, pop_names: Optional[List[str]] = None, pop_base: int = 0):
        self.dev, self.cap = device, cap
        # 6e-1: a 5th kind row (population) and per-member counts only when the population is on
        self.pop_names = list(pop_names or [])
        self.n_pop = len(self.pop_names)
        self.pop_base = int(pop_base)           # env slot of member 0 (= the snapshot capacity)
        self.n_kinds = 5 if self.n_pop else 4
        self.acc = torch.zeros((self.n_kinds, len(STAT_COLS)), dtype=torch.float64, device=device)
        self.snap_hist = torch.zeros(cap, dtype=torch.float64, device=device)
        self.latest = torch.zeros((), dtype=torch.float64, device=device)
        self._rid = torch.arange(len(REASONS), device=device)
        if self.n_pop:
            self.pop_hist = torch.zeros(self.n_pop, dtype=torch.float64, device=device)
            self.pop_wins = torch.zeros(self.n_pop, dtype=torch.float64, device=device)

    def zero(self):
        self.acc.zero_()
        self.snap_hist.zero_()
        self.latest.zero_()
        if self.n_pop:
            self.pop_hist.zero_()
            self.pop_wins.zero_()

    def add(self, done: torch.Tensor, out: Dict[str, torch.Tensor], snap_count: torch.Tensor):
        d = done.to(torch.float64)
        res = out["result"]
        reason = out["reason"].long()
        f = lambda x: x.to(torch.float64)
        r_oh = (reason[:, None] == self._rid[None, :]).to(torch.float64)
        win, loss = f(res == 1), f(res == -1)
        to = f(reason == REASONS.index("timeout"))
        kl = f(reason == REASONS.index("kill"))
        cols = torch.cat([
            torch.stack([torch.ones_like(d), win, loss, f(res == 0)], 1), r_oh,
            torch.stack([f(out["learner_crashed"]), f(out["enemy_crashed"]), f(out["min_alt_learner_m"] < 300.0),
                         f(out["length_s"]), f(out["t_att_learner"]), f(out["t_att_enemy"])], 1),
            f(out["rp"]),
            torch.stack([f(out["invalid"]), to * win, to * loss, kl * win, kl * loss, f(out["guard_s_learner"]),
                         f(out["min_alt_learner_m"])], 1)], 1)
        kind = out["opp_kind"].clamp(0, self.n_kinds - 1)
        oh = F.one_hot(kind, self.n_kinds).to(torch.float64) * d[:, None]
        self.acc += oh.T @ cols
        sp = d * f(kind == KIND_SNAP)
        snap = out["snap"].clamp(0, self.cap - 1)
        self.snap_hist += F.one_hot(snap, self.cap).to(torch.float64).T @ sp
        self.latest += (sp * f(out["snap"] == snap_count - 1)).sum()
        if self.n_pop:
            pp = d * f(kind == KIND_POP)
            j = (out["snap"] - self.pop_base).clamp(0, self.n_pop - 1)
            ohp = F.one_hot(j, self.n_pop).to(torch.float64).T
            self.pop_hist += ohp @ pp
            self.pop_wins += ohp @ (pp * win)

    def summary(self) -> dict:
        a = self.acc.cpu().numpy()
        tot = a.sum(0)
        n = tot[SC["n"]]
        per_kind = {}
        for k in range(self.n_kinds):
            row = a[k]
            nk = row[SC["n"]]
            per_kind[KIND_NAMES[k]] = {"n": int(nk), "w": int(row[SC["win"]]), "l": int(row[SC["loss"]]),
                                       "d": int(row[SC["draw"]]), "timeout_win": int(row[SC["timeout_win"]]),
                                       "kill_win": int(row[SC["kill_win"]]), "kill_loss": int(row[SC["kill_loss"]]),
                                       "learner_crash": int(row[SC["learner_crash"]]),
                                       "low300": int(row[SC["low300"]]),
                                       "win_rate": (row[SC["win"]] / nk) if nk else None}
        dv = lambda x: (float(x) / n) if n else None
        out = {"episodes": int(n), "per_kind": per_kind,
               "reasons": {(r or "none"): int(tot[I_REASON[r]]) for r in REASONS},
               "learner_crash_rate": dv(tot[SC["learner_crash"]]), "enemy_crash_rate": dv(tot[SC["enemy_crash"]]),
               "low300_frac": dv(tot[SC["low300"]]), "mean_length_s": dv(tot[SC["length_s"]]),
               "mean_t_att_learner_s": dv(tot[SC["t_att_learner"]]), "mean_t_att_enemy_s": dv(tot[SC["t_att_enemy"]]),
               "mean_min_alt_learner_m": dv(tot[SC["min_alt_sum"]]),
               "mean_guard_s_learner": dv(tot[SC["guard_s_learner"]]),
               "rp_mean": {nm: dv(tot[SC[f"rp_{nm}"]]) for nm in REWARD_PART_NAMES},
               "invalid": int(tot[SC["invalid"]]),
               "timeout_win_frac": dv(tot[SC["timeout_win"]])}
        sh = self.snap_hist.cpu().numpy()
        out["selfplay_vs_latest"] = int(self.latest.item())
        out["selfplay_distinct_snaps"] = int((sh > 0).sum())
        out["selfplay_snap_hist_nonzero"] = {int(i): int(sh[i]) for i in np.nonzero(sh)[0]}
        if self.n_pop:
            ph, pw = self.pop_hist.cpu().numpy(), self.pop_wins.cpu().numpy()
            out["population_members"] = {nm: {"n": int(ph[i]), "w": int(pw[i])} for i, nm in enumerate(self.pop_names)}
        return out


# ------------------------------------------------------------------ helpers
def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def write_json_atomic(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=None, help="run name (directory under --out-root)")
    p.add_argument("--resume", default=None, help="run directory (latest checkpoint) or a checkpoint .pt")
    p.add_argument("--out-root", default=str(OUT_ROOT))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-samples", type=int, default=20_000_000,
                   help="train until this many learner decision steps (the last update may overshoot, as SB3)")
    p.add_argument("--n-games", type=int, default=16384)
    p.add_argument("--n-steps", type=int, default=32, help="rollout length T per game")
    p.add_argument("--batch-size", type=int, default=65536, help="minibatch size")
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--net", default="256,256")
    p.add_argument("--snapshot-every", type=int, default=6_000_000, help="pool snapshot interval (samples)")
    p.add_argument("--save-every", type=int, default=30_000_000, help="checkpoint interval (samples)")
    p.add_argument("--keep-ckpt", type=int, default=2, help="periodic checkpoints kept (final.pt always kept)")
    p.add_argument("--env-config", default=str(DEFAULT_ENV_CONFIG))
    p.add_argument("--opening-pool", default=str(DEFAULT_POOL))
    p.add_argument("--snapshot-capacity", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-hours", type=float, default=4.0, help="wall-clock limit of this session")
    p.add_argument("--no-graph", action="store_true", help="debug: eager env steps (no CUDA graph)")
    p.add_argument("--desync-steps", type=int, default=0,
                   help="6d-2: end every game's round once at a decision step drawn uniformly in [0, N) "
                        "(0 = off, the 6d-1 behaviour bit for bit; 3000 = one 300 s round)")
    p.add_argument("--lr-decay-start", type=int, default=-1,
                   help="F1: from this many collected samples on, lr falls linearly to lr/(remaining updates) at the "
                        "last update, i.e. lr*min(1,(N_end-n)/(N_end-N_start)); -1 = off (constant lr, bit for bit)")
    return p


class Trainer:
    def __init__(self, args, run_dir: Path, resume_ckpt: Optional[Path]):
        self.args, self.run_dir = args, run_dir
        self.dev = torch.device(args.device)
        self.pool_dir = run_dir / "pool"
        self.ckpt_dir = run_dir / "checkpoints"
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.env_cfg, self.pop_weight, pop_paths, _ = load_env_config(args.env_config)
        # 6e-1 population members (only when the weight is > 0; else the list is ignored entirely)
        self.pop_members: List[dict] = []
        if self.pop_weight > 0:
            for pth in pop_paths:
                fp = resolve_member(pth)
                if not fp.is_file():
                    raise SystemExit(f"population member {pth}: no such file")
                self.pop_members.append({"name": population_member_name(pth), "path": pth,
                                         "sha256": sha256_file(fp), "file": fp})
            names = [m["name"] for m in self.pop_members]
            if len(set(names)) != len(names):
                raise SystemExit(f"population member names not unique: {names}")
        self.thr = throttle_table(self.env_cfg.throttle_levels)
        self.nvec = [N_BINS] * 3 + [N_BINS if self.thr is None else len(self.thr)]
        self.cfg = PPOConfig(lr=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range,
                             ent_coef=args.ent_coef, vf_coef=args.vf_coef, max_grad_norm=args.max_grad_norm,
                             n_epochs=args.n_epochs, batch_size=args.batch_size)
        if abs(self.cfg.gamma - self.env_cfg.reward.gamma) > 0:
            raise SystemExit(f"--gamma {self.cfg.gamma} != the reward shaping's gamma {self.env_cfg.reward.gamma}")
        G, T = args.n_games, args.n_steps
        self.G, self.T = G, T
        seed = args.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        hidden = [int(x) for x in args.net.split(",") if x]
        self.model = ActorCritic(44, self.nvec, hidden).to(self.dev)
        self.model.eval()
        self.opt = make_optimizer(self.model, self.cfg)
        self.gen_act = torch.Generator(device=self.dev)
        self.gen_act.manual_seed(1_000_003 * seed + 11)
        self.gen_mb = torch.Generator(device=self.dev)
        self.gen_mb.manual_seed(1_000_003 * seed + 23)
        self.pool = OpeningPool.load(args.opening_pool)
        self.env = TrainEnv(G, self.env_cfg, self.pool, device=self.dev, mode="fast", seed=seed,
                            snapshot_capacity=args.snapshot_capacity,
                            population=[(m["name"], str(m["file"])) for m in self.pop_members],
                            population_weight=self.pop_weight)
        self.buf = RolloutBuffer(T, G, 44, 4, self.dev)
        self.stats = EpisodeStats(args.snapshot_capacity, self.dev, pop_names=self.env.pop_names,
                                  pop_base=self.env.snaps.n_main)
        self.snap_files: List[str] = []
        self.num_timesteps = 0
        self.n_updates = 0
        self.next_snap = 0
        self.next_ckpt = 0
        self.wall_prev = 0.0          # training seconds of earlier sessions
        self.captured = False
        # 6d-2 desync: offsets, decision-step counter, forced-round counters
        self.desync_n = int(getattr(args, "desync_steps", 0) or 0)
        if self.desync_n < 0:
            raise SystemExit("--desync-steps must be >= 0")
        self.k_step = 0                # decision steps done (over the whole run)
        self.n_forced_total = 0        # rounds ended by force_end (all of them ended invalid as intended)
        self.desync_off = None
        self.forced_upd = torch.zeros((), dtype=torch.long, device=self.dev)    # this update: forced and ended
        self.forced_miss = torch.zeros((), dtype=torch.long, device=self.dev)   # forced but not ended invalid
        if resume_ckpt is None:
            if self.desync_n > 0:
                off = desync_offsets(seed, G, self.desync_n)
                np.save(run_dir / "desync_offsets.npy", off)
                self.desync_off = torch.as_tensor(off, dtype=torch.long, device=self.dev)
            self.snapshot()                               # random-init policy: the pool is never empty (train.py:137)
            self.next_snap = args.snapshot_every
            self.next_ckpt = args.save_every
            self.env.reset()
        else:
            self._load(resume_ckpt)

    # ---------------------------------------------------------- snapshots / checkpoints
    def snapshot(self, add_to_env: bool = True) -> Path:
        path = self.pool_dir / f"snap_{self.num_timesteps:012d}.npz"
        to_numpy_policy(self.model, self.thr).save(path)
        if add_to_env:
            self.env.add_snapshot(path)
            self.snap_files.append(path.name)
        return path

    def _env_state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.env.buffers().items()}

    def checkpoint(self, final: bool = False) -> Path:
        ck = {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
              "num_timesteps": self.num_timesteps, "n_updates": self.n_updates, "next_snap": self.next_snap,
              "next_ckpt": self.next_ckpt, "snap_files": list(self.snap_files),
              "pfsp": self.env.pfsp_stats(), **({"population": {
                  "names": list(self.env.pop_names), "stats": self.env.population_stats(),
                  "sha256": [m["sha256"] for m in self.pop_members]}} if self.pop_members else {}),
              "wall_s": self.wall_prev + (time.perf_counter() - self.t_session),
              "rng": {"act": self.gen_act.get_state(), "mb": self.gen_mb.get_state(), "env": self.env.gen.get_state(),
                      "torch_cpu": torch.get_rng_state(), "np": np.random.get_state()},
              "env_state": self._env_state(), "kmax": int(self.env.sim.kmax), "captured": self.captured,
              "desync": {"steps": self.desync_n, "k_step": self.k_step, "n_forced_total": self.n_forced_total,
                         "off": None if self.desync_off is None else self.desync_off.detach().cpu().clone()},
              "args": vars(self.args), "created": now_iso()}
        name = "final.pt" if final else f"ckpt_{self.num_timesteps:012d}.pt"
        path = self.ckpt_dir / name
        tmp = path.with_suffix(".pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, path)
        write_json_atomic(self.ckpt_dir / "latest.json", {"path": name, "num_timesteps": self.num_timesteps,
                                                         "n_updates": self.n_updates, "created": now_iso()})
        if not final:
            olds = sorted(self.ckpt_dir.glob("ckpt_*.pt"))
            for o in olds[:-self.args.keep_ckpt]:
                o.unlink()
        return path

    def _load(self, path: Path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.num_timesteps, self.n_updates = int(ck["num_timesteps"]), int(ck["n_updates"])
        self.next_snap, self.next_ckpt = int(ck["next_snap"]), int(ck["next_ckpt"])
        self.wall_prev = float(ck["wall_s"])
        cpop = ck.get("population")
        if bool(cpop) != bool(self.pop_members):
            raise RuntimeError("population on/off differs from the checkpoint")
        if cpop and (cpop["names"] != list(self.env.pop_names)
                     or cpop["sha256"] != [m["sha256"] for m in self.pop_members]):
            raise RuntimeError("population members (names / sha256) differ from the checkpoint")
        for name in ck["snap_files"]:
            self.env.add_snapshot(self.pool_dir / name)
            self.snap_files.append(name)
        self.env.reset()
        if ck["captured"]:
            # same structure as the saved env: one eager step, capture, then overwrite every buffer
            self.env.step(torch.zeros((self.G, 4), dtype=torch.long, device=self.dev))
            if not self.args.no_graph:
                self.env.capture()
            self.captured = True
        bufs = self.env.buffers()
        saved = ck["env_state"]
        if list(bufs) != list(saved):
            raise RuntimeError("env state structure differs from the checkpoint")
        for k, v in bufs.items():
            if v.shape != saved[k].shape or v.dtype != saved[k].dtype:
                raise RuntimeError(f"env buffer {k}: {tuple(v.shape)} {v.dtype} != {tuple(saved[k].shape)} "
                                   f"{saved[k].dtype}")
            v.copy_(saved[k].to(v.device))
        self.env.sim.kmax = int(ck["kmax"])
        r = ck["rng"]
        self.gen_act.set_state(r["act"])
        self.gen_mb.set_state(r["mb"])
        self.env.gen.set_state(r["env"])
        torch.set_rng_state(r["torch_cpu"])
        np.random.set_state(r["np"])
        ds = ck.get("desync")        # None: a 6d-1 checkpoint (no desync)
        if ds is None:
            if self.desync_n > 0:
                raise RuntimeError("--desync-steps > 0 but the checkpoint has no desync state")
            self.k_step = self.num_timesteps // self.G
        else:
            if int(ds["steps"]) != self.desync_n:
                raise RuntimeError(f"desync steps {self.desync_n} != the checkpoint's {ds['steps']}")
            self.k_step, self.n_forced_total = int(ds["k_step"]), int(ds["n_forced_total"])
            if self.desync_n > 0:     # restored, never redrawn
                self.desync_off = ds["off"].to(self.dev, torch.long)
        self.resumed_from = str(path)

    # ---------------------------------------------------------- 6e-1 population
    def population_cum(self) -> Optional[dict]:
        """{member: {"n": games, "w": learner wins}}: the env's cumulative population PFSP counts."""
        if not self.pop_members:
            return None
        return {nm: {"n": int(n), "w": int(w)} for nm, (w, n) in self.env.population_stats().items()}

    def population_sha_ok(self) -> bool:
        return all(sha256_file(m["file"]) == m["sha256"] for m in self.pop_members)

    def population_record(self) -> Optional[dict]:
        if not self.pop_members:
            return None
        return {"weight": self.pop_weight,
                "members": [{"name": m["name"], "path": m["path"], "sha256": m["sha256"]} for m in self.pop_members]}

    # ---------------------------------------------------------- one rollout + update
    def rollout(self):
        env, buf, model = self.env, self.buf, self.model
        env.set_progress(float(self.num_timesteps))            # train.py:166
        for t in range(self.T):
            buf.obs[t].copy_(env.feat_L)
            with torch.no_grad():
                logits, v = model(buf.obs[t])
                a = model.sample(logits, self.gen_act)
                lp, _ = model.log_prob_entropy(logits, a)
            buf.actions[t].copy_(a)
            buf.values[t].copy_(v)
            buf.logp[t].copy_(lp)
            forced = None
            if self.desync_off is not None and self.k_step < self.desync_n:
                forced = self.desync_off == self.k_step
                force_end(env, forced)
            _, rew, done, info = env.step(a)
            self.k_step += 1
            buf.rewards[t].copy_(rew)
            buf.dones[t].copy_(done)
            buf.invalid[t].copy_(info["invalid"])     # forced rounds end invalid: dropped by invalid_mask
            if forced is None:
                self.stats.add(done, info["out"], env.snaps.count)
            else:
                ok = forced & done & info["invalid"]
                self.forced_upd += ok.long().sum()
                self.forced_miss += (forced & ~ok).long().sum()
                self.stats.add(done & ~forced, info["out"], env.snaps.count)
            if not self.captured:      # the first step after reset() is eager (fixes F16Batch's keys), then capture
                if not self.args.no_graph:
                    env.capture()
                self.captured = True
            self.num_timesteps += self.G
            if self.num_timesteps >= self.next_snap:
                self.snapshot()
                self.next_snap += self.args.snapshot_every
        with torch.no_grad():
            _, last_v = model(env.feat_L)
        adv, ret = compute_gae(buf.rewards, buf.values, buf.dones, last_v, self.cfg.gamma, self.cfg.gae_lambda)
        buf.adv.copy_(adv)
        buf.returns.copy_(ret)
        buf.keep.copy_(~invalid_mask(buf.dones, buf.invalid))

    def train(self):
        a = self.args
        self.t_session = time.perf_counter()
        prog_path = self.run_dir / "progress.jsonl"
        status_path = self.run_dir / "status.json"
        deadline = self.t_session + a.max_hours * 3600.0
        state = "running"
        samples0 = self.num_timesteps
        t_first = None
        if a.lr_decay_start >= 0:
            upd_samples = self.G * self.T
            lr_n_end = -(-a.total_samples // upd_samples) * upd_samples
        while self.num_timesteps < a.total_samples:
            if a.lr_decay_start >= 0:
                lr_now = self.cfg.lr * lr_decay_factor(self.num_timesteps, a.lr_decay_start, lr_n_end)
                for g in self.opt.param_groups:
                    if g["lr"] != lr_now:
                        g["lr"] = lr_now
            t0 = time.perf_counter()
            self.stats.zero()
            if self.desync_n > 0:
                self.forced_upd.zero_()
                self.forced_miss.zero_()
            self.rollout()
            torch.cuda.synchronize(self.dev) if self.dev.type == "cuda" else None
            t1 = time.perf_counter()
            upd = ppo_update(self.model, self.opt, self.buf, self.cfg, self.gen_mb)
            torch.cuda.synchronize(self.dev) if self.dev.type == "cuda" else None
            t2 = time.perf_counter()
            self.n_updates += 1
            if t_first is None:
                t_first = t0      # session throughput counts from the first rollout (startup excluded)
            ep = self.stats.summary()
            n_forced_upd = 0
            if self.desync_n > 0:
                n_forced_upd, miss = int(self.forced_upd.item()), int(self.forced_miss.item())
                if miss:
                    raise RuntimeError(f"desync: {miss} forced games did not end as invalid rounds")
                self.n_forced_total += n_forced_upd
            el = t2 - t_first
            sps = (self.num_timesteps - samples0) / el if el > 0 else None
            n_inv = int(self.env.n_invalid_total.item()) - self.n_forced_total     # not caused by force_end
            row = {"n_updates": self.n_updates, "samples": self.num_timesteps, "wall_s": self.wall_prev + el,
                   "session_samples_per_s": sps, "update_samples_per_s": (self.G * self.T) / (t2 - t0),
                   "rollout_s": t1 - t0, "update_s": t2 - t1, "time": now_iso(),
                   "pool_size": len(self.env.snaps), "n_invalid_total": n_inv,
                   "n_forced_total": self.n_forced_total, "n_forced_update": n_forced_upd,
                   "n_ended_update": ep["episodes"], "desync_k": self.k_step,
                   "pursuit_scale_progress": min(max(self.num_timesteps / max(
                       self.env_cfg.reward.pursuit_anneal_steps, 1.0), 0.0), 1.0),
                   **{f"train/{k}": v for k, v in upd.items()}, "ep": ep}
            pop_cum = self.population_cum()
            if pop_cum is not None:
                row["population_cum"] = pop_cum
            if a.lr_decay_start >= 0:
                row["lr"] = lr_now
            with open(prog_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row) + "\n")
            nan = any(isinstance(upd[k], float) and not np.isfinite(upd[k]) for k in
                      ("policy_loss", "value_loss", "entropy_loss", "approx_kl"))
            rem = (a.total_samples - self.num_timesteps) / sps if sps else None
            write_json_atomic(status_path, {
                "run": self.run_dir.name, "state": state, "pid": os.getpid(), "samples": self.num_timesteps,
                "target_samples": a.total_samples, "n_updates": self.n_updates, "samples_per_s": sps,
                "eta_s": rem, "eta_time": (datetime.datetime.now() + datetime.timedelta(seconds=rem)).isoformat(
                    timespec="seconds") if rem is not None else None,
                "wall_s": self.wall_prev + el, "last_update": now_iso(), "pool_size": len(self.env.snaps),
                "n_invalid_total": n_inv, "n_forced_total": self.n_forced_total, "desync_steps": self.desync_n,
                "last_win_rate": {k: v["win_rate"] for k, v in ep["per_kind"].items()},
                **({"population_cum": pop_cum} if pop_cum is not None else {})})
            print(f"upd {self.n_updates} samples {self.num_timesteps} sps {sps:.0f} roll {t1 - t0:.2f}s upd "
                  f"{t2 - t1:.2f}s pg {upd['policy_loss']:.4f} vf {upd['value_loss']:.4f} ent {upd['entropy']:.3f} "
                  f"kl {upd['approx_kl']:.4f} ev {upd['explained_variance']:.3f} eps {ep['episodes']} "
                  f"win {[None if v['win_rate'] is None else round(v['win_rate'], 3) for v in ep['per_kind'].values()]}",
                  flush=True)
            if nan:
                state = "error_nan"
                break
            if self.num_timesteps >= self.next_ckpt:
                self.checkpoint()
                self.next_ckpt += a.save_every
            if time.perf_counter() > deadline and self.num_timesteps < a.total_samples:
                state = "timeout"
                break
        if state == "running":
            state = "done"
        if self.pop_members and not self.population_sha_ok():
            state = "error_population_sha"
            print("population member npz changed during the run (sha256)", flush=True)
        # final: checkpoint + the final policy as a pool file (not added to the env pool: training is over)
        final_snap = self.pool_dir / f"snap_{self.num_timesteps:012d}.npz"
        if not final_snap.exists():
            self.snapshot(add_to_env=False)
        self.checkpoint(final=True)
        st = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        st.update({"state": state, "last_update": now_iso(), "final_snapshot": final_snap.name,
                   "final_checkpoint": "checkpoints/final.pt"})
        write_json_atomic(status_path, st)
        print(f"END state={state} samples={self.num_timesteps} final_snapshot={final_snap}", flush=True)
        return state


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    args = build_parser().parse_args(argv)
    resume_ckpt = None
    if args.resume:
        rp = Path(args.resume)
        if rp.is_dir():
            run_dir = rp.resolve()
            lj = json.loads((run_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
            resume_ckpt = run_dir / "checkpoints" / lj["path"]
        else:
            resume_ckpt = rp.resolve()
            run_dir = resume_ckpt.parent.parent
        cfg0 = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        given = {k: getattr(args, k) for k in ("total_samples", "max_hours")}
        defaults = build_parser().parse_args([])
        changed = [k for k in RUN_FIXED if getattr(args, k) != getattr(defaults, k)]
        if changed:
            print(f"WARNING resume: ignored flags (fixed by the run's config.json): {changed}", flush=True)
        for k in RUN_FIXED:      # (6d-1 runs have no desync_steps: default 0)
            setattr(args, k, cfg0["args"][k] if k in cfg0["args"] else getattr(defaults, k))
        args.run = cfg0["args"]["run"]
        for k, v in given.items():
            setattr(args, k, v)
        session = len(list(run_dir.glob("config_s*.json"))) + 1
        (run_dir / f"config_s{session:02d}.json").write_text(json.dumps(
            {"args": vars(args), "resume_ckpt": str(resume_ckpt), "time": now_iso()}, indent=1), encoding="utf-8")
    else:
        if not args.run:
            raise SystemExit("--run is required for a new run")
        run_dir = Path(args.out_root) / args.run
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; use --resume or another --run")
        run_dir.mkdir(parents=True)
        env_d = json.loads(Path(args.env_config).read_text(encoding="utf-8"))["env"]
        (run_dir / "config.json").write_text(json.dumps(
            {"args": vars(args), "env": env_d, "env_config_file": str(args.env_config),
             "ppo": None, "torch": torch.__version__, "time": now_iso(), "pid": os.getpid()}, indent=1),
            encoding="utf-8")
    status_path = run_dir / "status.json"
    try:
        tr = Trainer(args, run_dir, resume_ckpt)
        cfgp = run_dir / "config.json"
        c = json.loads(cfgp.read_text(encoding="utf-8"))
        if c.get("ppo") is None:
            c["ppo"] = tr.cfg.to_dict()
            c["nvec"] = tr.nvec
            c["throttle_levels"] = tr.thr
            c["env_resolved"] = to_jsonable(tr.env_cfg)
            if tr.population_record() is not None:
                c["population"] = tr.population_record()
            cfgp.write_text(json.dumps(c, indent=1), encoding="utf-8")
        elif tr.population_record() != c.get("population"):
            raise RuntimeError("population (weight / members / sha256) differs from the run's config.json")
        state = tr.train()
    except BaseException as e:  # noqa: BLE001
        st = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        st.update({"state": "error", "error": repr(e), "last_update": now_iso(), "pid": os.getpid()})
        write_json_atomic(status_path, st)
        traceback.print_exc()
        raise
    sys.exit(0 if state == "done" else 3)


if __name__ == "__main__":
    main()
