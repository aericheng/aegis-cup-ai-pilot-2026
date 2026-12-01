"""Run a long training as a chain of <1 h segments, each inside tools/safe_run.py.

Runs that use the third-party sparring opponent (``--opp-mix ...,korea=...``) must
run inside safe_run's Job Object, whose timeout is capped at 3,600 s. So: segment 0
starts a new run (``--run NAME``, optional ``--init-from``), every later segment is
``--resume <run>/checkpoints/latest.zip``; each segment trains ``--segment-steps``.
The chain stops at ``--total-steps`` or at the first segment that exits non-zero.

    .venv/Scripts/python.exe selfplay/run_segments.py --run sp-v3 --total-steps 100000000 \
        --segment-steps 5000000 -- --n-envs 16 ... --opp-mix ...,korea=0.35

Everything after ``--`` is passed to train.py unchanged on every segment (on resume,
train.py itself warns about flags that the run's config.json fixes).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "selfplay" / "out"


def done_steps(run_dir: Path) -> int:
    steps = [int(m.group(1)) for f in (run_dir / "checkpoints").glob("ppo_*.zip")
             if (m := re.fullmatch(r"ppo_(\d+)\.zip", f.name))]
    return max(steps, default=0)


def segment_cmd(args, train_args, run_dir: Path, seg_steps: int, k: int) -> list:
    py = sys.executable
    train = [py, str(REPO / "selfplay" / "train.py"), "--total-steps", str(seg_steps)] + list(train_args)
    if (run_dir / "checkpoints" / "latest.zip").exists():
        train += ["--resume", str(run_dir / "checkpoints" / "latest.zip")]
    else:
        train += ["--run", args.run] + (["--init-from", args.init_from] if args.init_from else [])
    return [py, str(REPO / "tools" / "safe_run.py"), "--mem-gb", str(args.mem_gb), "--job-mem-gb",
            str(args.job_mem_gb), "--timeout", str(args.timeout), "--label", f"{args.run}-seg{k:02d}", "--"] + train


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    train_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--init-from", default=None)
    p.add_argument("--total-steps", type=int, required=True)
    p.add_argument("--segment-steps", type=int, default=5_000_000)
    p.add_argument("--timeout", type=float, default=3500.0)
    p.add_argument("--mem-gb", type=float, default=4.0)
    p.add_argument("--job-mem-gb", type=float, default=40.0)
    # 16 workers x ~1.4 GB + main ~1.6 GB = ~24.5 GB: 24 GB killed sp-v3 seg00 (2026-11-09).
    args = p.parse_args(own)
    for bad in ("--run", "--resume", "--init-from", "--total-steps"):
        if bad in train_args:
            raise SystemExit(f"{bad} belongs before '--' (run_segments sets it per segment)")

    run_dir = OUT_ROOT / args.run
    log = run_dir.parent / f"{args.run}-segments.log"
    k = 0
    while True:
        done = done_steps(run_dir)
        if done >= args.total_steps:
            break
        if not (run_dir / "checkpoints" / "latest.zip").exists() and (run_dir / "config.json").exists():
            print(f"{run_dir} has config.json but no checkpoint (a first segment died before saving): "
                  "move the directory away, re-seed its pool, and start again", flush=True)
            return 2
        seg = min(args.segment_steps, args.total_steps - done)
        cmd = segment_cmd(args, train_args, run_dir, seg, k)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%F %T')} seg{k:02d} start done={done} seg={seg}\n  {' '.join(cmd)}\n")
        code = subprocess.call(cmd, cwd=str(REPO))
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%F %T')} seg{k:02d} exit={code} done={done_steps(run_dir)}\n")
        if code != 0:
            print(f"segment {k} exited {code}; stopping (resume by re-running this command)", flush=True)
            return code
        if done_steps(run_dir) <= done:
            print(f"segment {k} made no progress; stopping", flush=True)
            return 1
        k += 1
    print(f"done: {done_steps(run_dir)} steps", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
