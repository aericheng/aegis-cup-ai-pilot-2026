"""6f-F3 (selfplay/gpu/DESIGN-6f.md section 10): five runs with w_collision 15 -> 45 (everything else = R0/Q0),
seeds 10..14 (paired with F2_s10..F2_s14), then CPU evaluations of the last three snapshots:
  - against korea_gylee20k_rg (100 games per snapshot) for the F3 runs and the paired F2 runs,
  - against the two S yardsticks (200 games each per snapshot) for the F3 runs.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/chain_6f3.py [--dry-run] [--no-wait] [--phase train|eval|all]

Before training it waits until no other python process uses the GPU (3 checks, 60 s apart) and gives up at
WAIT_DEADLINE local time. A file named STOP in selfplay/out/gpu/train6f3/ stops the chain after the current step.
Reuses chain_6f1.py. Writes selfplay/out/gpu/train6f3/ (runs, configs, chain.log) and selfplay/out/gpu/eval6f3/.

Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chain_6f1 as c

GPU = c.REPO / "selfplay" / "out" / "gpu"
c.TRAIN = GPU / "train6f3"
c.EVAL = GPU / "eval6f3"
c.ENV_CONFIG = c.TRAIN / "configs" / "C45.json"
BASE_CONFIG = GPU / "train6e" / "configs" / "Q0.json"
SEEDS = [10, 11, 12, 13, 14]
SNAPS = [300417024, 294010880, 288014336]          # final first
RUN_DIR = dict({"F3_s%d" % s: c.TRAIN for s in SEEDS}, **{"F2_s%d" % s: GPU / "train6f2" for s in SEEDS})
K_SPEC, K_SEEDS = "korea_gylee20k_rg", 50
DEADLINE_TS = 0.0                                   # set in main() from --deadline


def next_occurrence(hhmm):
    """Epoch seconds of the next local time hh:mm (today if still ahead, else tomorrow)."""
    h, m = [int(x) for x in hhmm.split(":")]
    lt = time.localtime()
    ts = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, m, 0, 0, 0, -1))
    return ts if ts > time.time() else ts + 86400.0


def stop_requested():
    return (c.TRAIN / "STOP").exists()


def other_gpu_python():
    """Names/pids of python processes currently listed as GPU compute apps (ours are not running yet)."""
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return ["nvidia-smi failed"]
    me = os.getpid()
    out = []
    for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) == 2 and parts[1].lower().endswith("python.exe") and parts[0] != str(me):
            out.append(line.strip())
    return out


def wait_for_gpu():
    free_in_a_row = 0
    while True:
        if stop_requested():
            c.log("wait: STOP file found, not starting")
            return False
        busy = other_gpu_python()
        free_in_a_row = 0 if busy else free_in_a_row + 1
        if free_in_a_row >= 3:
            c.log("wait: GPU free of other python processes for 3 checks, starting")
            return True
        if time.time() >= DEADLINE_TS:
            c.log("wait: deadline %s reached, GPU still busy (%d python processes); NOT starting"
                  % (time.strftime("%m-%d %H:%M", time.localtime(DEADLINE_TS)), len(busy)))
            return False
        time.sleep(60)


def check_config():
    a = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    b = json.loads(c.ENV_CONFIG.read_text(encoding="utf-8"))
    assert b["env"]["reward"]["w_collision"] == 45.0, b["env"]["reward"]["w_collision"]
    ra, rb = dict(a["env"]["reward"]), dict(b["env"]["reward"])
    ra.pop("w_collision"), rb.pop("w_collision")
    assert ra == rb, "reward differs from Q0 in more than w_collision"
    ea, eb = dict(a["env"]), dict(b["env"])
    ea.pop("reward"), eb.pop("reward")
    assert ea == eb, "env differs from Q0 outside reward"


def phase_train():
    for seed in SEEDS:
        if stop_requested():
            c.log("train: STOP file found, chain stops")
            return False
        run = "F3_s%d" % seed
        d = c.TRAIN / run
        if (d / "f3_check.json").exists():
            c.log("%s: already trained and checked, skipped" % run)
            continue
        why, rows = c.run_training(run, c.train_cmd(run, seed, c.TOTAL, None))
        if why:
            c.log("%s: training check FAILED, chain stops: %s" % (run, why))
            return False
        missing = [s for s in SNAPS if not (d / "pool" / ("snap_%012d.npz" % s)).is_file()]
        if missing:
            c.log("%s: missing snapshots %s, chain stops" % (run, missing))
            return False
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        wc = json.dumps(cfg).count('"w_collision": 45.0')
        fin = "snap_%012d.npz" % SNAPS[0]
        same = c.same_arrays(d / "pool" / fin, GPU / "train6f2" / ("F2_s%d" % seed) / "pool" / fin)
        info = {"w_collision_45_in_config": wc, "final_same_as_F2": same, "n_rows": len(rows)}
        c.log("%s: %s" % (run, info))
        if wc < 1 or same:
            c.log("%s: the config change did not take effect, chain stops" % run)
            return False
        (d / "f3_check.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    return True


def eval_list():
    """(run, snapshot, opponent name, spec, n_seeds). 20k for F3 and F2 per snapshot (final first), then S for F3."""
    out = []
    for s in SNAPS:
        for seed in SEEDS:
            for run in ("F3_s%d" % seed, "F2_s%d" % seed):
                out.append((run, s, K_SPEC, K_SPEC, K_SEEDS))
    for s in SNAPS:
        for seed in SEEDS:
            for opp, (spec, n) in c.S_OPPS.items():
                out.append(("F3_s%d" % seed, s, opp, spec, n))
    return out


def phase_eval():
    c.EVAL.mkdir(parents=True, exist_ok=True)
    pending = [e for e in eval_list() if c.complete(c.EVAL / ("%s.%d__vs__%s" % (e[0], e[1], e[2])), e[4]) is None]
    c.log("eval: %d evaluations to run" % len(pending))
    for attempt in (1, 2):
        failed = []
        for run, s, opp, spec, n_seeds in pending:
            if stop_requested():
                c.log("eval: STOP file found, chain stops")
                return False
            if time.time() >= DEADLINE_TS:
                c.log("eval: deadline reached, chain stops before the next evaluation (rerun --phase eval to resume)")
                return False
            free =shutil.disk_usage(str(c.EVAL)).free / 2 ** 30
            if free < c.MIN_FREE_GB:
                c.log("eval: stop, only %.1f GB free" % free)
                return False
            snap = RUN_DIR[run] / run / "pool" / ("snap_%012d.npz" % s)
            assert snap.is_file(), snap
            name = "%s.%d__vs__%s" % (run, s, opp)
            ed = c.EVAL / name
            aside = c.EVAL / "_failed_partial"
            if ed.exists():
                aside.mkdir(exist_ok=True)
                ed.rename(aside / ("%s.%s.stale" % (name, time.strftime("%Y%m%dT%H%M%S"))))
            cmd = [c.PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
                   "--label", "6f3-%s" % name, "--", c.PY, "-B", "selfplay/diag6/trace.py", "--run", name,
                   "--L", "%s=%s+guard" % (run, snap.relative_to(c.REPO).as_posix()), "--E", spec,
                   "--n-seeds", str(n_seeds), "--seed-start", "0", "--workers", "12", "--out-root", str(c.EVAL)]
            c.log("%s: eval (attempt %d)" % (name, attempt))
            r = subprocess.run(cmd, cwd=str(c.REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
            done = c.complete(ed, n_seeds)
            if r.returncode != 0 or done is None:
                if ed.exists():
                    aside.mkdir(exist_ok=True)
                    ed.rename(aside / ("%s.%s" % (name, time.strftime("%Y%m%dT%H%M%S"))))
                failed.append((run, s, opp, spec, n_seeds))
                c.log("%s: FAILED rc %d: %s" % (name, r.returncode, (r.stderr or "")[-400:]))
                continue
            n_del = 0
            for f in ed.glob("*.npz"):
                f.unlink()
                n_del += 1
            c.log("%s: done %d/%d, deleted %d npz" % (name, done[0], done[1], n_del))
        pending = failed
        if not pending:
            break
    c.log("eval done, failures=%d" % len(pending))
    return not pending


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--phase", default="all", choices=["train", "eval", "all"])
    ap.add_argument("--deadline", default="21:00", help="local hh:mm (next occurrence) after which the wait gives up")
    a = ap.parse_args()
    global DEADLINE_TS
    DEADLINE_TS = next_occurrence(a.deadline)
    check_config()
    for spec, _ in c.S_OPPS.values():
        assert (c.REPO / spec.split("=", 1)[1].rsplit("+", 1)[0]).is_file(), spec
    for seed in SEEDS:
        for s in SNAPS:
            assert (GPU / "train6f2" / ("F2_s%d" % seed) / "pool" / ("snap_%012d.npz" % s)).is_file(), (seed, s)
    if a.dry_run:
        print("train  :", " ".join(c.train_cmd("F3_s10", 10, c.TOTAL, None)[2:]))
        ev = eval_list()
        print("eval   : %d evaluations; first %s, last %s" % (len(ev), ev[0][:3], ev[-1][:3]))
        print("sha256 of env config:", hashlib.sha256(c.ENV_CONFIG.read_bytes()).hexdigest()[:16])
        print("other python on GPU now:", other_gpu_python())
        return
    c.log("chain_6f3 start, phase %s" % a.phase)
    if a.phase in ("train", "all"):
        if not a.no_wait and not wait_for_gpu():
            c.log("chain_6f3 not started")
            sys.exit(3)
        if not phase_train():
            c.log("chain stops after train")
            sys.exit(1)
    if a.phase in ("eval", "all"):
        ok = phase_eval()
        c.log("chain_6f3 done, eval ok=%s" % ok)
        sys.exit(0 if ok else 1)
    c.log("chain_6f3 phase done")


if __name__ == "__main__":
    main()
