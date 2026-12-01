"""6f section 12 (selfplay/gpu/DESIGN-6f.md): re-fly the 4,500 games of section 11 (15 current-setting runs x 3 last
snapshots x 100 games against korea_gylee20k_rg), keeping the per-game trajectory npz files. CPU only.
Output: selfplay/out/gpu/diag6f_shot/. Resumable; stops at the STOP file or at 06:40.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/diag_6f_shot_run.py [--dry-run]
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import datetime, json, pathlib, shutil, subprocess, sys, time

REPO = pathlib.Path(__file__).resolve().parents[2]
PY = sys.executable
GPU = REPO / "selfplay" / "out" / "gpu"
OUT = GPU / "diag6f_shot"
STOP = GPU / "train6f3" / "STOP"
K = "korea_gylee20k_rg"
N_SEEDS = 50
SNAPS = [300417024, 294010880, 288014336]
RUNS = {}
for _s in range(5, 10):
    RUNS["Q0_s%d" % _s] = GPU / "train6e"
for _s in range(10, 20):
    RUNS["F2_s%d" % _s] = GPU / "train6f2"
DEADLINE = "06:40"


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def complete(ed):
    p = ed / "results.json"
    if not p.is_file():
        return False
    js = json.loads(p.read_text(encoding="utf-8"))
    return len(js.get("games", [])) == 2 * N_SEEDS and not js.get("errors") and len(list(ed.glob("*.npz"))) == 2 * N_SEEDS


def main():
    jobs = [(run, s) for s in SNAPS for run in RUNS]
    for run, s in jobs:
        assert (RUNS[run] / run / "pool" / ("snap_%012d.npz" % s)).is_file(), (run, s)
    if "--dry-run" in sys.argv:
        print(len(jobs), jobs[0], jobs[-1])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    hh, mm = [int(x) for x in DEADLINE.split(":")]
    dl = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if dl <= now:
        dl += datetime.timedelta(days=1)
    log("diag_6f_shot start, %d jobs, deadline %s" % (len(jobs), dl.isoformat()))
    n_fail = 0
    for run, s in jobs:
        name = "%s.%d__vs__%s" % (run, s, K)
        ed = OUT / name
        if complete(ed):
            continue
        if STOP.is_file():
            log("STOP file found, stop")
            sys.exit(1)
        if datetime.datetime.now() >= dl:
            log("deadline reached, stop (rerun to resume)")
            sys.exit(1)
        if shutil.disk_usage(str(OUT)).free / 2 ** 30 < 20:
            log("less than 20 GB free, stop")
            sys.exit(1)
        if ed.exists():
            aside = OUT / "_failed_partial"
            aside.mkdir(exist_ok=True)
            ed.rename(aside / ("%s.%s" % (name, time.strftime("%Y%m%dT%H%M%S"))))
        snap = RUNS[run] / run / "pool" / ("snap_%012d.npz" % s)
        cmd = [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
               "--label", "6f12-%s" % name, "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
               "--L", "%s=%s+guard" % (run, snap.relative_to(REPO).as_posix()), "--E", K,
               "--n-seeds", str(N_SEEDS), "--seed-start", "0", "--workers", "12", "--out-root", str(OUT)]
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        good = r.returncode == 0 and complete(ed)
        log("%s: rc %d wall %.1f min -> %s" % (name, r.returncode, (time.time() - t0) / 60, "ok" if good else "FAILED"))
        if not good:
            n_fail += 1
            log("tail: " + ((r.stdout or "") + (r.stderr or ""))[-800:].replace("\n", " | "))
    log("ALL DONE failures=%d" % n_fail)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
