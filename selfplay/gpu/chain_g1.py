"""6f section 13 (selfplay/gpu/DESIGN-6f.md): G1 = continue F2_s18 on the CPU arena with korea_gylee20k_rg in the
opponent mix. Chain of <1 h segments, each inside tools/safe_run.py (same scheme as selfplay/run_segments.py,
but the trainer is selfplay/gpu/ft_cpu.py so that segment 0 starts from the GPU checkpoint).

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/chain_g1.py [--run g1_s0] [--seed 0] [--total-steps 30000000]
        [--opp-mix ...] [--segment-steps 5000000] [--smoke]
A file selfplay/out/<run>-STOP stops the chain before the next segment. Re-running the command resumes.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "selfplay" / "out"
SRC = REPO / "selfplay" / "out" / "gpu" / "train6f2" / "F2_s18"
PT = SRC / "checkpoints" / "final.pt"
NPZ = SRC / "pool" / "snap_000300417024.npz"
MIX = "selfplay=0.4,korea=0.2,a150=0.15,dive_low=0.15,straight=0.1,latest_frac=0.5,pfsp_power=2"


def done_steps(run_dir):
    steps = [int(m.group(1)) for f in (run_dir / "checkpoints").glob("ppo_*.zip")
             for m in [re.fullmatch(r"ppo_(\d+)\.zip", f.name)] if m]
    return max(steps, default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="g1_s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=30_000_000)
    ap.add_argument("--segment-steps", type=int, default=5_000_000)
    ap.add_argument("--opp-mix", default=MIX)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline (4 envs, 20k steps)")
    ap.add_argument("--opening-mix", default="", help="passed to train.py on a new run (e.g. head_on=0.3,host_1008=0.7)")
    ap.add_argument("--init-zip", default="", help="start from this SB3 checkpoint .zip instead of the F2_s18 .pt")
    ap.add_argument("--init-check-npz", default="", help="actor snapshot that must match the --init-zip weights")
    ap.add_argument("--w-kill", type=float, default=0.0, help="train.py --w-kill (new run only; section 20)")
    ap.add_argument("--w-idle", type=float, default=0.0, help="train.py --w-idle (new run only; section 22)")
    ap.add_argument("--pursuit-wide", action="store_true",
                    help="keep the dense pursuit reward at its wide 30-degree scale (section 26): progress offset 0 and a "
                         "huge anneal length instead of offset 1e9 (= annealed to 5 degrees)")
    ap.add_argument("--timeout-win-scale", type=float, default=1.0,
                    help="train.py --timeout-win-scale (new run only; section 28). Needs g8_timeout_win_scale.patch "
                         "applied to selfplay/: the option was reverted after the G8 experiment was judged ineffective")
    ap.add_argument("--pool-from", default="", help="also seed the pool with snap_*.npz of this run's pool (prefix b_<run>_)")
    a = ap.parse_args()
    run_dir = OUT_ROOT / a.run
    log = OUT_ROOT / ("%s-segments.log" % a.run)
    stop = OUT_ROOT / ("%s-STOP" % a.run)
    n_envs, n_steps, batch = (4, 512, 1024) if a.smoke else (16, 2048, 8192)
    snap_every, save_every = (10_000, 10_000) if a.smoke else (1_000_000, 1_000_000)
    train_args = ["--n-envs", str(n_envs), "--n-steps", str(n_steps), "--batch-size", str(batch), "--n-epochs", "4",
                  "--lr", str(a.lr), "--gamma", "0.995", "--gae-lambda", "0.95", "--clip-range", "0.2",
                  "--ent-coef", "0.001", "--net", "256,256", "--device", "cpu", "--torch-threads", "4",
                  "--seed", str(a.seed), "--save-every", str(save_every), "--snapshot-every", str(snap_every),
                  "--opp-mix", a.opp_mix, "--w-pursuit", "0.02", "--w-pos-dense", "0.1",
                  "--pursuit-progress-offset", "0" if a.pursuit_wide else "1000000000", "--enemy-crash-win-scale", "0.5", "--guard",
                  "--throttle-levels", "3", "--log-reward-parts"]
    if not (run_dir / "config.json").exists():
        pool = run_dir / "pool"
        pool.mkdir(parents=True, exist_ok=True)
        src = sorted((SRC / "pool").glob("snap_*.npz"))
        for f in src:
            shutil.copy2(f, pool / ("a_F2s18_" + f.name))
        n2 = 0
        if a.pool_from:
            for f in sorted((OUT_ROOT / a.pool_from / "pool").glob("snap_*.npz")):
                shutil.copy2(f, pool / ("b_%s_%s" % (a.pool_from.replace("_", ""), f.name)))
                n2 += 1
        print("seeded pool with %d snapshots" % (len(src) + n2), flush=True)
    if a.pursuit_wide:
        train_args += ["--pursuit-anneal-steps", "1e12"]    # ignored by train.py on --resume (config.json is used)
    if a.timeout_win_scale != 1.0:
        train_args += ["--timeout-win-scale", str(a.timeout_win_scale)]   # ignored by train.py on --resume
    if a.w_kill:
        train_args += ["--w-kill", str(a.w_kill)]           # ignored by train.py on --resume
    if a.w_idle:
        train_args += ["--w-idle", str(a.w_idle)]           # ignored by train.py on --resume
    if a.opening_mix:
        train_args += ["--opening-mix", a.opening_mix]      # ignored by train.py on --resume (config.json is used)
    if a.init_zip:
        env = dict(os.environ, FT_INIT_ZIP=str(REPO / a.init_zip), FT_CHECK_NPZ=str(REPO / a.init_check_npz))
        env.pop("FT_INIT_PT", None)
    else:
        env = dict(os.environ, FT_INIT_PT=str(PT), FT_CHECK_NPZ=str(NPZ))
    k = 0
    while True:
        done = done_steps(run_dir)
        if done >= a.total_steps:
            break
        if stop.is_file():
            print("STOP file found", flush=True)
            return 1
        latest = run_dir / "checkpoints" / "latest.zip"
        if not latest.exists() and (run_dir / "config.json").exists():
            print("%s has config.json but no checkpoint; move it away and start again" % run_dir, flush=True)
            return 2
        seg = min(a.segment_steps, a.total_steps - done)
        train = [sys.executable, str(REPO / "selfplay" / "gpu" / "ft_cpu.py"), "--total-steps", str(seg)] + train_args
        train += ["--resume", str(latest)] if latest.exists() else ["--run", a.run]
        cmd = [sys.executable, str(REPO / "tools" / "safe_run.py"), "--mem-gb", "4", "--job-mem-gb", "40",
               "--timeout", "3500", "--label", "%s-seg%02d" % (a.run, k), "--"] + train
        with log.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("%s seg%02d start done=%d seg=%d\n  %s\n" % (time.strftime("%F %T"), k, done, seg, " ".join(cmd)))
        code = subprocess.call(cmd, cwd=str(REPO), env=env)
        with log.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("%s seg%02d exit=%d done=%d\n" % (time.strftime("%F %T"), k, code, done_steps(run_dir)))
        if code != 0:
            print("segment %d exited %d; stopping" % (k, code), flush=True)
            return code
        if done_steps(run_dir) <= done:
            print("segment %d made no progress; stopping" % k, flush=True)
            return 1
        k += 1
    print("done: %d steps" % done_steps(run_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
