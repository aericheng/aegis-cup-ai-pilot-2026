"""diag6e_gap restore: continue a finished train6e run from its final.pt for N decision steps, frozen or learning,
and log every round that ends (opponent kind / member / start step / end step / result / reason).

The training's own Trainer (selfplay/gpu/train_gpu.py) is reused unchanged for construction and _load (model, Adam,
env buffers, snapshot pool, PFSP / population counts, every RNG state), with two redirections:
  * the run's pool snapshots are READ from selfplay/out/gpu/train6e/<run>/pool (only during _load);
  * everything written (new pool snapshots, param dumps, logs) goes to selfplay/out/gpu/diag6e_gap/restore/<tag>/.
No checkpoint / progress.jsonl / status.json of the original run is ever written (Trainer.train() is not called).

--mode learn : rollout + ppo_update exactly as Trainer.train (same cfg, restored Adam and generators).
--mode frozen: the same rollout (sampled actions from gen_act, guard, auto reset, opponent draws, pool snapshots of
               the frozen model added as in training), but no ppo_update.
Deviation from training (both modes): the snapshot pool has 64 main slots; the run ended with 51, and continuing
past ~384M samples would overflow it (SnapshotPool.add raises).  Once full, new snapshots are written to disk but
not added to the env (logged as "pool_full_skips").

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/restore_run.py --run Q1_s8 --mode learn --tag Q1_s8_B
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from selfplay.gpu import train_gpu as TG  # noqa: E402
from selfplay.gpu.duel_batch import REASONS  # noqa: E402
from selfplay.gpu.ppo import compute_gae, invalid_mask, ppo_update, to_numpy_policy  # noqa: E402
from selfplay.gpu.train_env import KIND_NAMES  # noqa: E402

TRAIN6E = REPO / "selfplay" / "out" / "gpu" / "train6e"
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "restore"
ALLOWED = {"R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"}


class RestoreTrainer(TG.Trainer):
    def __init__(self, args, out_dir: Path, ckpt: Path, src_pool: Path):
        self._src_pool = src_pool
        super().__init__(args, out_dir, ckpt)
        self.pool_full_skips = 0

    def _load(self, path):
        out_pool = self.pool_dir
        self.pool_dir = self._src_pool          # read the run's own snapshots
        try:
            super()._load(path)
        finally:
            self.pool_dir = out_pool            # every later snapshot() writes under restore/<tag>/pool

    def snapshot(self, add_to_env: bool = True):
        if add_to_env and len(self.env.snaps) >= self.env.snaps.n_main:
            self.pool_full_skips += 1
            return super().snapshot(add_to_env=False)
        return super().snapshot(add_to_env=add_to_env)

    # Trainer.rollout (train_gpu.py:470-511) + per-round logging; desync is over (k_step >= desync_n, asserted)
    def rollout_logged(self, k0: int, log: dict):
        env, buf, model = self.env, self.buf, self.model
        env.set_progress(float(self.num_timesteps))
        for t in range(self.T):
            k = k0 + t                                  # decision step index since the restore (0-based)
            buf.obs[t].copy_(env.feat_L)
            with torch.no_grad():
                logits, v = model(buf.obs[t])
                a = model.sample(logits, self.gen_act)
                lp, _ = model.log_prob_entropy(logits, a)
            buf.actions[t].copy_(a)
            buf.values[t].copy_(v)
            buf.logp[t].copy_(lp)
            assert self.desync_off is None or self.k_step >= self.desync_n
            _, rew, done, info = env.step(a)
            self.k_step += 1
            buf.rewards[t].copy_(rew)
            buf.dones[t].copy_(done)
            buf.invalid[t].copy_(info["invalid"])
            self.stats.add(done, info["out"], env.snaps.count)
            out = info["out"]
            # ordering check: out[...] of an ended round must equal what the round started with
            log["kind_mismatch"] += (done & (out["opp_kind"] != log["cur_kind"])).long().sum()
            log["snap_mismatch"] += (done & (out["snap"] != log["cur_snap"])).long().sum()
            log["epid_mismatch"] += (done & (out["ep_id"] != log["cur_epid"])).long().sum()
            # rows go to the episodes of the ended rounds; the new rounds start at decision step k + 1
            idx = done.nonzero().squeeze(1)
            log["rows"].append(torch.stack([
                idx, torch.full_like(idx, k), log["start"].index_select(0, idx),
                out["steps"].index_select(0, idx).long(), out["opp_kind"].index_select(0, idx).long(),
                out["snap"].index_select(0, idx).long(), out["result"].index_select(0, idx).long(),
                out["reason"].index_select(0, idx).long(), out["ep_id"].index_select(0, idx).long(),
                out["invalid"].index_select(0, idx).long(),
                (out["min_alt_learner_m"].index_select(0, idx) < 300.0).long(),
                out["learner_crashed"].index_select(0, idx).long(),
                (out["length_s"].index_select(0, idx) * 10).round().long()], 1))
            log["start"] = torch.where(done, torch.full_like(log["start"], k + 1), log["start"])
            log["cur_kind"] = torch.where(done, info["opp_kind"], log["cur_kind"])
            log["cur_snap"] = torch.where(done, info["snap"], log["cur_snap"])
            log["cur_epid"] = torch.where(done, info["ep_id"], log["cur_epid"])
            if not self.captured:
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


ROW_COLS = ["game", "end_k", "start_k", "steps", "kind", "slot", "result", "reason", "ep_id", "invalid", "low300",
            "learner_crash", "length_ds"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=("Q1_s8", "Q1_s9"))
    p.add_argument("--mode", required=True, choices=("frozen", "learn"))
    p.add_argument("--tag", required=True)
    p.add_argument("--rollouts", type=int, default=188, help="188 x 32 = 6016 decision steps")
    p.add_argument("--param-every", type=int, default=500, help="dump the current params every N steps (0 = off)")
    a = p.parse_args()
    run_dir = TRAIN6E / a.run
    ckpt = run_dir / "checkpoints" / "final.pt"
    out_dir = (OUT / a.tag).resolve()
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists")
    assert str(out_dir).startswith(str(OUT.resolve()))
    cfg0 = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    args = TG.build_parser().parse_args([])
    for k, v in cfg0["args"].items():
        setattr(args, k, v)
    args.resume, args.out_root = str(ckpt), str(OUT)
    out_dir.mkdir(parents=True)
    t_build = time.perf_counter()
    tr = RestoreTrainer(args, out_dir, ckpt, run_dir / "pool")
    names = list(tr.env.pop_names)
    assert set(names) <= ALLOWED, names
    assert tr.desync_off is None or tr.k_step >= tr.desync_n, (tr.k_step, tr.desync_n)
    tr.t_session = time.perf_counter()
    dev, G = tr.dev, tr.G
    print(f"restored {a.run}: samples {tr.num_timesteps} updates {tr.n_updates} k_step {tr.k_step} "
          f"pool {len(tr.env.snaps)} next_snap {tr.next_snap} captured {tr.captured} "
          f"build {time.perf_counter() - t_build:.1f}s", flush=True)
    restore_state = {"num_timesteps": tr.num_timesteps, "n_updates": tr.n_updates, "k_step": tr.k_step,
                     "pool_size": len(tr.env.snaps), "next_snap": tr.next_snap,
                     "ep_counter": int(tr.env.ep_counter.item()),
                     "pop_cum": tr.population_cum(),
                     "inprogress_steps_hist": np.bincount(tr.env.ep_steps.cpu().numpy() // 500).tolist(),
                     "inprogress_kind_counts": np.bincount(tr.env.opp_kind.cpu().numpy(), minlength=5).tolist()}
    zl = lambda: torch.zeros((), dtype=torch.long, device=dev)
    log = {"rows": [], "kind_mismatch": zl(), "snap_mismatch": zl(), "epid_mismatch": zl(),
           "start": torch.full((G,), -1, dtype=torch.long, device=dev),       # -1 = in progress at the restore
           "cur_kind": tr.env.opp_kind.clone(), "cur_snap": tr.env.snap.clone(), "cur_epid": tr.env.ep_id.clone()}
    init_steps = tr.env.ep_steps.clone().long()        # steps already played by the in-progress rounds
    pdir = out_dir / "params"
    pdir.mkdir()
    to_numpy_policy(tr.model, tr.thr).save(pdir / "p_k000000.npz")
    next_param = a.param_every
    prog = open(out_dir / "progress.jsonl", "w", encoding="utf-8", newline="\n")
    t0 = time.perf_counter()
    k = 0
    for u in range(a.rollouts):
        tu = time.perf_counter()
        tr.stats.zero()
        tr.rollout_logged(k, log)
        k += tr.T
        upd = {}
        if a.mode == "learn":
            upd = ppo_update(tr.model, tr.opt, tr.buf, tr.cfg, tr.gen_mb)
        tr.n_updates += 1
        ep = tr.stats.summary()
        row = {"u": u, "k": k, "samples": tr.num_timesteps, "wall_s": time.perf_counter() - t0,
               "update_s": time.perf_counter() - tu, "pool_size": len(tr.env.snaps),
               **{f"train/{kk}": vv for kk, vv in upd.items()}, "ep": ep}
        prog.write(json.dumps(row) + "\n")
        prog.flush()
        if a.param_every and k >= next_param:
            to_numpy_policy(tr.model, tr.thr).save(pdir / f"p_k{k:06d}.npz")
            next_param += a.param_every
        if u % 10 == 0 or u == a.rollouts - 1:
            pk = ep["per_kind"]
            print(f"u {u} k {k} samples {tr.num_timesteps} wall {time.perf_counter() - t0:.0f}s eps {ep['episodes']} "
                  f"win {[None if v['win_rate'] is None else round(v['win_rate'], 3) for v in pk.values()]}",
                  flush=True)
    prog.close()
    wall = time.perf_counter() - t0
    rows = torch.cat(log["rows"], 0).cpu().numpy() if log["rows"] else np.zeros((0, len(ROW_COLS)), np.int64)
    # in-progress rounds: start_k = -(steps already played before the restore)
    ip = rows[:, 2] < 0
    init_np = init_steps.cpu().numpy()
    # consistency: for rounds started after the restore, steps == end_k - start_k + 1
    new_ok = int(((rows[~ip, 3] == rows[~ip, 1] - rows[~ip, 2] + 1)).sum())
    ip_ok = int(((rows[ip, 3] == rows[ip, 1] + 1 + init_np[rows[ip, 0]])).sum())
    np.savez_compressed(out_dir / "rounds.npz", rows=rows, cols=np.asarray(ROW_COLS), init_steps=init_np,
                        pop_names=np.asarray(names), reasons=np.asarray([r or "none" for r in REASONS]),
                        kind_names=np.asarray([KIND_NAMES[i] for i in range(5)]), pop_base=np.asarray(tr.env.snaps.n_main))
    meta = {"run": a.run, "mode": a.mode, "tag": a.tag, "argv": sys.argv, "steps": k, "G": G, "wall_s": wall,
            "restore_state": restore_state, "end_samples": tr.num_timesteps, "end_pool_size": len(tr.env.snaps),
            "pool_full_skips": tr.pool_full_skips, "n_rows": int(len(rows)),
            "kind_mismatch": int(log["kind_mismatch"].item()), "snap_mismatch": int(log["snap_mismatch"].item()),
            "epid_mismatch": int(log["epid_mismatch"].item()),
            "steps_consistency": {"new_ok": new_ok, "new_n": int((~ip).sum()), "ip_ok": ip_ok, "ip_n": int(ip.sum())},
            "unfinished_at_end": {"started_before_3000": int((log["start"] >= 0).logical_and(log["start"] < 3000)
                                                              .sum().item()),
                                  "inprogress_never_ended": int((log["start"] < 0).sum().item())},
            "kind_names": tr.env.kind_names, "kind_p": [float(x) for x in tr.env.kind_p], "pop_names": names}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({kk: meta[kk] for kk in ("tag", "steps", "wall_s", "n_rows", "kind_mismatch", "snap_mismatch",
                                               "epid_mismatch", "steps_consistency", "unfinished_at_end",
                                               "pool_full_skips")}), flush=True)


if __name__ == "__main__":
    main()
