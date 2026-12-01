"""diag6e_gap restore: round-trip test of the checkpoint restore (is the restore complete?).

phase save: restore final.pt (learn mode), 2 rollouts + updates, Trainer.checkpoint() into restore/rt_<run>/,
            then N more rollouts + updates, fingerprint every one.
phase load: restore that checkpoint in a fresh process, the same N rollouts + updates, fingerprint, compare.
Fingerprint per update: ended rounds, wins per kind, train losses, sum of feat_L, sum of params.
Bitwise-equal fingerprints = no state outside the checkpoint matters for the dynamics (over these N updates).

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/restore_rt.py --run Q1_s8 --phase save|load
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

import torch  # noqa: E402

from selfplay.gpu import train_gpu as TG  # noqa: E402
from selfplay.gpu.diag6e_gap.restore_run import OUT, TRAIN6E, RestoreTrainer  # noqa: E402
from selfplay.gpu.ppo import ppo_update  # noqa: E402


def one(tr):
    tr.stats.zero()
    TG.Trainer.rollout(tr)
    upd = ppo_update(tr.model, tr.opt, tr.buf, tr.cfg, tr.gen_mb)
    tr.n_updates += 1
    ep = tr.stats.summary()
    psum = float(sum(p.double().sum().item() for p in tr.model.parameters()))
    return {"samples": tr.num_timesteps, "eps": ep["episodes"],
            "w": {k: v["w"] for k, v in ep["per_kind"].items()}, "n": {k: v["n"] for k, v in ep["per_kind"].items()},
            "pg": upd["policy_loss"], "vf": upd["value_loss"], "kl": upd["approx_kl"],
            "feat_sum": float(tr.env.feat_L.double().sum().item()), "param_sum": psum}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="Q1_s8")
    p.add_argument("--phase", choices=("save", "load"), required=True)
    p.add_argument("--n", type=int, default=10)
    a = p.parse_args()
    run_dir = TRAIN6E / a.run
    out_dir = (OUT / f"rt_{a.run}").resolve()
    cfg0 = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    args = TG.build_parser().parse_args([])
    for k, v in cfg0["args"].items():
        setattr(args, k, v)
    args.out_root = str(OUT)
    if a.phase == "save":
        out_dir.mkdir(parents=True, exist_ok=False)
        tr = RestoreTrainer(args, out_dir, run_dir / "checkpoints" / "final.pt", run_dir / "pool")
        tr.t_session = time.perf_counter()
        for _ in range(2):
            one(tr)
        assert tr.num_timesteps < tr.next_snap      # no new pool snapshot yet: the load phase reads the run's pool
        ck = tr.checkpoint()
        print("saved", ck, flush=True)
    else:
        ck = sorted((out_dir / "checkpoints").glob("ckpt_*.pt"))[-1]
        tr = RestoreTrainer(args, out_dir, ck, run_dir / "pool")
        tr.t_session = time.perf_counter()
    fp = [one(tr) for _ in range(a.n)]
    (out_dir / f"fp_{a.phase}.json").write_text(json.dumps(fp, indent=1), encoding="utf-8", newline="\n")
    if a.phase == "load":
        ref = json.loads((out_dir / "fp_save.json").read_text(encoding="utf-8"))
        same = [x == y for x, y in zip(ref, fp)]
        print("identical per update:", same, flush=True)
        if not all(same):
            for x, y in zip(ref, fp):
                print(json.dumps(x)[:300], "\n", json.dumps(y)[:300], flush=True)
    else:
        print(json.dumps(fp[-1]), flush=True)


if __name__ == "__main__":
    main()
