"""6d-2 driver (selfplay/gpu/DESIGN-6d2.md v0.2): the 20 reward-arm runs R{0,1,2,3}_s{0..4} (C1 setting, 3e8 samples,
round desync 3000), each followed by its five CPU evaluations, then the summary; once all 20 runs are trained and
evaluated, the two stratified exact permutation tests (4.2) and the adoption rule (4.3).  Meant to run detached
(Start-Process); every step is idempotent, so starting it again continues where it left off (a run with a
checkpoint is resumed, finished trainings / evaluations are skipped).

    .venv/Scripts/python.exe -B selfplay/gpu/chain_6d2.py [--only R0_s0,R1_s0] [--summary-only] [--dry-run]
    .venv/Scripts/python.exe -B selfplay/gpu/chain_6d2.py --write-configs | --check-configs
    .venv/Scripts/python.exe -B selfplay/gpu/chain_6d2.py --concentration <progress.jsonl> [--upto-samples N]

Output root selfplay/out/gpu/train6d2/: <run>/ (train_gpu.py run dirs), configs/R*.json (the arms), _launch/ (stdout
/ stderr of the trainings), eval/<run>__vs__<yardstick>/ (results.json, run_args.json, metrics.json/md; the per-game
.npz are deleted right after metrics.py), eval/summary.json, chain.log, chain_status.json.
Training check (DESIGN 4.4): exit code 0, state done, no non-finite loss, every game forced once, and
n_invalid_total <= 0.1 % of the rounds that ended; otherwise the run directory is renamed <run>__failed1 and the run
is trained once more from scratch; a second miss halts the chain.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import copy  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from typing import Dict, List, Sequence  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
TRAIN_ROOT = REPO / "selfplay" / "out" / "gpu" / "train6d2"
EVAL_ROOT = TRAIN_ROOT / "eval"
CONFIG_DIR = TRAIN_ROOT / "configs"
LAUNCH = TRAIN_ROOT / "_launch"
STATUS = TRAIN_ROOT / "chain_status.json"
LOG = TRAIN_ROOT / "chain.log"
BASE_CONFIG = REPO / "selfplay" / "out" / "sp-v6-p0" / "p0b" / "armN_s0" / "config.json"

# ---- fixed by DESIGN-6d2 (section 2, 3, 4) ----
TOTAL = 300_000_000
C1 = {"n_games": 16384, "n_steps": 32, "batch_size": 65536, "n_epochs": 4}
SNAPSHOT_EVERY = 6_000_000
SAVE_EVERY = 30_000_000
DESYNC = 3000
MAX_HOURS_PER_RUN = 3.0
ARMS = {"R0": {}, "R1": {"w_alt": 0.2}, "R2": {"w_timeout": 2.0, "w_kill": 5.0},
        "R3": {"w_alt": 0.2, "w_timeout": 2.0, "w_kill": 5.0}}          # reward fields only
ARM_LEVELS = {"R0": {"alt": 0, "kill": 0}, "R1": {"alt": 1, "kill": 0}, "R2": {"alt": 0, "kill": 1},
              "R3": {"alt": 1, "kill": 1}}
SEEDS = (0, 1, 2, 3, 4)
RUNS = [f"{arm}_s{s}" for s in SEEDS for arm in ARMS]       # interleaved by seed: R0_s0, R1_s0, R2_s0, R3_s0, R0_s1 ...
YARDSTICKS = {"straight": "straight", "a150": "a150", "dive_low": "dive_low",
              "sp5_50M": "sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard",
              "sp2_100M": "sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard"}
HEALTH_YARDSTICKS = ("straight", "a150", "dive_low")
HEALTH_MIN = 0.90
S_YARDSTICKS = ("sp5_50M", "sp2_100M")
ALPHA = 0.05
CRASH_FLOOR = 0.05
INVALID_FRAC_MAX = 0.001
FACTORS = {"alt": {"add": ("R1", "R3"), "base": ("R0", "R2"), "stratum": "kill"},
           "kill": {"add": ("R2", "R3"), "base": ("R0", "R1"), "stratum": "alt"}}
N_SEEDS_EVAL, SEED_START_EVAL = 100, 0
MIN_FREE_GB = 6.0
GPU_WAIT_MIN = 60
TOP_FRAC = 0.05


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(msg, alert=False):
    line = f"[{now()}] {'ALERT ' if alert else ''}{msg}"
    print(line, flush=True)
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def status(**kw):
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
    st.update(kw, last_update=now(), pid=os.getpid())
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, STATUS)


def free_gb():
    return shutil.disk_usage("C:/").free / 2**30


def check_disk(where):
    f = free_gb()
    if f < MIN_FREE_GB:
        log(f"halt: free disk {f:.2f} GB < {MIN_FREE_GB} GB before {where}", alert=True)
        status(state="halted_disk", where=where, free_gb=f)
        sys.exit(2)
    return f


def gpu_python_procs():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        return [x.strip() for x in r.stdout.splitlines() if "python" in x.lower()]
    except Exception as e:  # noqa: BLE001
        return [f"nvidia-smi not usable: {e!r}"]


def wait_gpu_free():
    t0 = time.time()
    while True:
        procs = gpu_python_procs()
        if not procs:
            log("GPU: no python process in nvidia-smi")
            return {"waited_min": (time.time() - t0) / 60, "busy_at_start": []}
        waited = (time.time() - t0) / 60
        if waited >= GPU_WAIT_MIN:
            log(f"GPU still has python processes after {waited:.0f} min, starting anyway: {procs}", alert=True)
            return {"waited_min": waited, "busy_at_start": procs}
        log(f"GPU busy ({procs}); waiting (waited {waited:.0f} min)")
        status(state="waiting_gpu", gpu_procs=procs, waited_min=waited)
        time.sleep(180)


def pid_alive(pid) -> bool:
    try:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/NH", "/FO", "CSV"], capture_output=True,
                           text=True, timeout=60)
        return f'"{int(pid)}"' in r.stdout
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ arm configs (DESIGN section 2)
def arm_config(arm: str) -> dict:
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    env = copy.deepcopy(base["env"])
    changes = {}
    for k, v in ARMS[arm].items():
        changes[f"reward.{k}"] = [env["reward"][k], v]
        env["reward"][k] = v
    return {"env": env, "arm": arm, "levels": ARM_LEVELS[arm], "changes_vs_base": changes,
            "base_config": BASE_CONFIG.relative_to(REPO).as_posix(),
            "base_sha256": hashlib.sha256(BASE_CONFIG.read_bytes()).hexdigest()}


def config_path(arm: str) -> Path:
    return CONFIG_DIR / f"{arm}.json"


def write_configs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        p = config_path(arm)
        c = arm_config(arm)
        if p.exists():
            if json.loads(p.read_text(encoding="utf-8")) != c:
                raise SystemExit(f"{p} exists with other content: inspect by hand")
            print(f"{p.name}: present, same content")
            continue
        p.write_text(json.dumps(c, indent=1), encoding="utf-8", newline="\n")
        print(f"{p.name}: written")


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def check_configs(verbose=True) -> dict:
    """Every pair of arm configs: the env fields that differ; R0's env == the base config's env; each arm differs
    from the base exactly in its ARMS fields.  Raises on a mismatch."""
    base_env = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))["env"]
    envs = {a: json.loads(config_path(a).read_text(encoding="utf-8"))["env"] for a in ARMS}
    flat = {a: _flat(e) for a, e in envs.items()}
    fb = _flat(base_env)
    rep = {"R0_env_equals_base": envs["R0"] == base_env, "vs_base": {}, "pairs": {}}
    for a in ARMS:
        diff = sorted(k for k in set(fb) | set(flat[a]) if fb.get(k, "<absent>") != flat[a].get(k, "<absent>"))
        rep["vs_base"][a] = {k: [fb.get(k), flat[a].get(k)] for k in diff}
        if diff != sorted(f"reward.{k}" for k in ARMS[a]) or any(flat[a][f"reward.{k}"] != v
                                                                for k, v in ARMS[a].items()):
            raise SystemExit(f"arm {a}: fields differing from the base {diff} != the design's {sorted(ARMS[a])}")
    for a, b in itertools.combinations(ARMS, 2):
        diff = sorted(k for k in set(flat[a]) | set(flat[b]) if flat[a].get(k) != flat[b].get(k))
        rep["pairs"][f"{a}-{b}"] = {k: [flat[a].get(k), flat[b].get(k)] for k in diff}
    if not rep["R0_env_equals_base"]:
        raise SystemExit("R0's env differs from the base config's env")
    if verbose:
        print(f"R0 env == base env ({rep['R0_env_equals_base']})")
        for pair, d in rep["pairs"].items():
            print(f"{pair}: " + ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in d.items()))
    return rep


# ------------------------------------------------------------------ commands
def run_parts(run):
    arm, s = run.split("_s")
    return arm, int(s)


def final_samples() -> int:
    per = C1["n_games"] * C1["n_steps"]
    return -(-TOTAL // per) * per


def train_cmd_new(run) -> List[str]:
    arm, seed = run_parts(run)
    return [PY, "-B", "selfplay/gpu/train_gpu.py", "--run", run, "--out-root", str(TRAIN_ROOT), "--seed", str(seed),
            "--total-samples", str(TOTAL), "--n-games", str(C1["n_games"]), "--n-steps", str(C1["n_steps"]),
            "--batch-size", str(C1["batch_size"]), "--n-epochs", str(C1["n_epochs"]),
            "--snapshot-every", str(SNAPSHOT_EVERY), "--save-every", str(SAVE_EVERY),
            "--max-hours", str(MAX_HOURS_PER_RUN), "--desync-steps", str(DESYNC), "--env-config", str(config_path(arm))]


def train_cmd_resume(run) -> List[str]:
    return [PY, "-B", "selfplay/gpu/train_gpu.py", "--resume", str(TRAIN_ROOT / run), "--total-samples", str(TOTAL),
            "--max-hours", str(MAX_HOURS_PER_RUN)]


def eval_cmd(run, final_snap, gname) -> List[str]:
    gspec = YARDSTICKS[gname]
    assert gspec in YARDSTICKS.values()          # allow-list: the five clean yardsticks only
    snap = (TRAIN_ROOT / run / "pool" / final_snap).relative_to(REPO).as_posix()
    name = f"{run}__vs__{gname}"
    # memory: 6d-1's evaluations peaked at 7.0 GB for the whole job (eval/_logs/*.log, peak_job)
    return [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000", "--label",
            f"6d2-{name}", "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
            "--L", f"{run}={snap}+guard", "--E", gspec, "--n-seeds", str(N_SEEDS_EVAL),
            "--seed-start", str(SEED_START_EVAL), "--workers", "12", "--out-root", str(EVAL_ROOT)]


# ------------------------------------------------------------------ training (with the 4.4 retry)
def run_status(run, d=None):
    p = (d or TRAIN_ROOT / run) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def progress_rows(d: Path) -> List[dict]:
    p = d / "progress.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def train_check(d: Path, rc=None) -> dict:
    """DESIGN 4.4 on a run directory: ok, and the reasons when not."""
    st = run_status(None, d)
    rows = progress_rows(d)
    why = []
    if rc not in (0, None):
        why.append(f"exit code {rc}")
    if not st or st.get("state") != "done":
        why.append(f"state {st and st.get('state')}")
    if not (d / "checkpoints" / "final.pt").exists():
        why.append("no final.pt")
    nonfinite = sum(1 for r in rows for k, v in r.items() if k.startswith("train/") and isinstance(v, float)
                    and not math.isfinite(v))
    if nonfinite:
        why.append(f"{nonfinite} non-finite train/* values")
    ended = sum(r["ep"]["episodes"] for r in rows)
    inv = rows[-1]["n_invalid_total"] if rows else None
    forced = rows[-1].get("n_forced_total") if rows else None
    if rows and inv > INVALID_FRAC_MAX * ended:
        why.append(f"n_invalid_total {inv} > {INVALID_FRAC_MAX} x {ended} ended rounds")
    if rows and forced != C1["n_games"]:
        why.append(f"n_forced_total {forced} != {C1['n_games']}")
    return {"ok": not why, "why": why, "ended_rounds": ended, "n_invalid_total": inv, "n_forced_total": forced,
            "nonfinite": nonfinite}


def _launch_files(run, suffix=""):
    return LAUNCH / f"{run}{suffix}.out", LAUNCH / f"{run}{suffix}.err"


def _set_aside(run, tag):
    """Rename the run directory (and its launch logs) to <run>__<tag>; returns the new directory."""
    d = TRAIN_ROOT / run
    dst = TRAIN_ROOT / f"{run}__{tag}"
    if dst.exists():
        dst = TRAIN_ROOT / f"{run}__{tag}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    os.replace(d, dst)
    for a, b in zip(_launch_files(run), _launch_files(run, "__" + dst.name.split("__", 1)[1])):
        if a.exists():
            os.replace(a, b)
    return dst


def _train_once(run):
    d = TRAIN_ROOT / run
    out, err = _launch_files(run)
    LAUNCH.mkdir(parents=True, exist_ok=True)
    if d.exists() and (d / "checkpoints" / "latest.json").exists():
        cmd, mode = train_cmd_resume(run), "a"
    else:
        cmd, mode = train_cmd_new(run), "w"
    check_disk(run)
    status(state="waiting_gpu", run=run)
    status(gpu_check=wait_gpu_free())
    log(f"{run}: train {' '.join(cmd[2:])}")
    status(state="training", run=run, run_status=str(d / "status.json"), cmd=cmd)
    with open(out, mode, encoding="utf-8") as fo, open(err, mode, encoding="utf-8") as fe:
        p = subprocess.Popen(cmd, cwd=str(REPO), stdout=fo, stderr=fe)
        status(train_pid=p.pid)
        rc = p.wait()
    st = run_status(run)
    log(f"{run}: train exit code {rc}, state {st and st.get('state')}")
    return rc


def _status_age_s(st) -> float:
    try:
        return (datetime.datetime.now() - datetime.datetime.fromisoformat(st["last_update"])).total_seconds()
    except Exception:  # noqa: BLE001
        return float("inf")


def train(run):
    """Train ``run`` to the end (resume / retry as DESIGN 4.4); returns its status.json."""
    d = TRAIN_ROOT / run
    failed1 = TRAIN_ROOT / f"{run}__failed1"
    while True:
        st = run_status(run)
        state = st.get("state") if st else None
        rc = None            # exit code of a training started in this pass (None: none started)
        rc_check = None      # exit code given to the 4.4 check when the run does not pass it (None: unknown)
        if not d.exists():
            rc = _train_once(run)                                    # fresh start
        elif state == "done" and (d / "checkpoints" / "final.pt").exists():
            chk = train_check(d)
            if chk["ok"]:
                log(f"{run}: trained ({chk['ended_rounds']} ended rounds, {chk['n_forced_total']} forced, "
                    f"{chk['n_invalid_total']} other inv. rounds)")
                for c in (d / "checkpoints").glob("ckpt_*.pt"):     # keep only final.pt of a finished run
                    c.unlink()
                return st
            rc_check = 0                                             # finished, but not passing the check
        elif state in ("running", "timeout", None):                  # interrupted (or a session time limit)
            if state == "running" and pid_alive(st.get("pid", -1)) and _status_age_s(st) < 600:
                log(f"{run}: its trainer (pid {st.get('pid')}) is still alive; leaving it alone", alert=True)
                status(state="halted_trainer_alive", run=run)
                sys.exit(6)
            if not (d / "checkpoints" / "latest.json").exists():
                aside = _set_aside(run, "interrupted")
                log(f"{run}: interrupted before its first checkpoint; moved to {aside.name}, starting again")
            rc = _train_once(run)                                    # resumes when a checkpoint exists
        if rc is not None:
            st2 = run_status(run)
            if rc == 0 and st2 and st2.get("state") == "done":
                continue                                             # -> the check above
            if st2 and st2.get("state") == "timeout":
                log(f"{run}: session time limit reached, resuming")
                continue
            rc_check = rc
        # a training that did not pass the 4.4 check (non-zero exit, NaN, too many invalid rounds, ...)
        chk = train_check(d, rc_check)
        if failed1.exists():
            log(f"{run}: second attempt did not pass the training check: {chk['why']}; halting", alert=True)
            status(state="halted_train_check", run=run, why=chk["why"])
            sys.exit(3)
        aside = _set_aside(run, "failed1")
        log(f"{run}: training check not passed ({chk['why']}); kept as {aside.name}, training once more", alert=True)
        status(state="retrying", run=run, why=chk["why"])


# ------------------------------------------------------------------ evaluation
def evaluate(run, final_snap):
    res = {}
    for gname in YARDSTICKS:
        name = f"{run}__vs__{gname}"
        ed = EVAL_ROOT / name
        mj = ed / "metrics.json"
        if mj.exists() and (ed / "results.json").exists():
            log(f"{name}: already evaluated")
        else:
            check_disk(name)
            if ed.exists():   # an interrupted evaluation of this driver: its own files only
                for f in ed.iterdir():
                    f.unlink()
                ed.rmdir()
            cmd = eval_cmd(run, final_snap, gname)
            log(f"{name}: eval")
            status(state="evaluating", run=run, eval=name)
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
            (EVAL_ROOT / "_logs").mkdir(parents=True, exist_ok=True)
            (EVAL_ROOT / "_logs" / f"{name}.log").write_text(r.stdout[-20000:] + "\n--stderr--\n" + r.stderr[-20000:],
                                                             encoding="utf-8")
            if r.returncode != 0:
                log(f"{name}: trace.py exit code {r.returncode}", alert=True)
                status(state="halted_eval", eval=name, rc=r.returncode)
                sys.exit(4)
            r2 = subprocess.run([PY, "-B", "selfplay/diag6/metrics.py", str(ed), "--out-json", str(mj),
                                 "--out-md", str(ed / "metrics.md")], cwd=str(REPO), capture_output=True, text=True)
            if r2.returncode != 0:
                log(f"{name}: metrics.py exit code {r2.returncode}: {r2.stderr[-500:]}", alert=True)
                status(state="halted_metrics", eval=name)
                sys.exit(5)
            n_del = 0
            for f in ed.glob("*.npz"):       # the per-game traces (disk: DESIGN section 7)
                f.unlink()
                n_del += 1
            log(f"{name}: done, deleted {n_del} npz, free {free_gb():.2f} GB")
        res[gname] = json.loads(mj.read_text(encoding="utf-8"))
    return res


# ------------------------------------------------------------------ statistics (DESIGN 4.2)
def stratified_perm_test(values: Sequence[float], treat: Sequence[int], strata: Sequence) -> dict:
    """Two-sided exact permutation test of mean(values | treat=1) - mean(values | treat=0), the treatment labels
    shuffled within each stratum (every stratum keeps its own number of treated units).  All distinct relabelings
    are enumerated (no sampling): the per-stratum sums of the treated units over all combinations are convolved.
    p = #(|stat| >= |observed| - 1e-9) / #relabelings."""
    values = [float(v) for v in values]
    treat = [int(t) for t in treat]
    if len(values) != len(treat) or len(values) != len(strata) or not set(treat) <= {0, 1}:
        raise ValueError("values, treat, strata: same length; treat 0/1")
    n1 = sum(treat)
    n0 = len(values) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("both levels need units")
    tot = sum(values)
    dist = Counter({0.0: 1})
    for s in dict.fromkeys(strata):
        idx = [i for i, x in enumerate(strata) if x == s]
        k = sum(treat[i] for i in idx)
        sums = Counter(round(sum(values[i] for i in c), 9) for c in itertools.combinations(idx, k))
        nd = Counter()
        for a, ca in dist.items():
            for b, cb in sums.items():
                nd[round(a + b, 9)] += ca * cb
        dist = nd

    def stat(s1):
        return s1 / n1 - (tot - s1) / n0
    s_obs = sum(v for v, t in zip(values, treat) if t)
    obs = stat(s_obs)
    n_perm = sum(dist.values())
    n_ext = sum(c for s1, c in dist.items() if abs(stat(s1)) >= abs(obs) - 1e-9)
    return {"stat": obs, "p": n_ext / n_perm, "n_extreme": n_ext, "n_relabelings": n_perm,
            "mean_treated": s_obs / n1, "mean_control": (tot - s_obs) / n0, "n_treated": n1, "n_control": n0}


def factor_test(runs: Dict[str, dict], factor: str) -> dict:
    f = FACTORS[factor]
    names = sorted(runs)
    vals = [runs[r]["S"] for r in names]
    treat = [ARM_LEVELS[run_parts(r)[0]][factor] for r in names]
    strata = [ARM_LEVELS[run_parts(r)[0]][f["stratum"]] for r in names]
    t = stratified_perm_test(vals, treat, strata)
    add = [r for r in names if run_parts(r)[0] in f["add"]]
    base = [r for r in names if run_parts(r)[0] in f["base"]]
    h_add, h_base = sum(runs[r]["healthy"] for r in add), sum(runs[r]["healthy"] for r in base)
    c_add = sum(runs[r]["self_crash_rate"] for r in add) / len(add)
    c_base = sum(runs[r]["self_crash_rate"] for r in base) / len(base)
    r1 = t["mean_treated"] > t["mean_control"] and t["p"] < ALPHA
    r2 = h_add >= h_base
    r3 = c_add <= max(CRASH_FLOOR, c_base)
    return {"add_arms": list(f["add"]), "base_arms": list(f["base"]), "stratified_by": f["stratum"],
            "test": t, "healthy_add": h_add, "healthy_base": h_base, "self_crash_mean_add": c_add,
            "self_crash_mean_base": c_base, "rule1_S_higher_and_p_lt_alpha": r1, "rule2_healthy_not_fewer": r2,
            "rule3_self_crash_ok": r3, "adopt": r1 and r2 and r3,
            "note": "two-sided exact stratified permutation test, alpha 0.05, no multiplicity correction; "
                    "low power (10 runs per level): no detected difference is not evidence of no effect"}


def conclusion(runs: Dict[str, dict], tests: Dict[str, dict]) -> dict:
    a, k = tests["alt"]["adopt"], tests["kill"]["adopt"]
    healthy = {arm: sum(runs[r]["healthy"] for r in runs if run_parts(r)[0] == arm) for arm in ARMS}
    if not a and not k:
        return {"adopted": [], "use_arm": "R0", "text": "neither knob shows a measurable difference; keep the N-arm "
                "reward; the next step is a new mechanism (separate design)", "healthy_per_arm": healthy}
    if a != k:
        f = "alt" if a else "kill"
        return {"adopted": [f], "use_arm": "R1" if a else "R2", "text": f"adopt only the {f} factor",
                "healthy_per_arm": healthy}
    r3 = {r: {"S": runs[r]["S"], "healthy": runs[r]["healthy"], "self_crash_rate": runs[r]["self_crash_rate"]}
          for r in sorted(runs) if run_parts(r)[0] == "R3"}
    if healthy["R3"] < healthy["R1"] and healthy["R3"] < healthy["R2"]:
        return {"adopted": ["alt", "kill"], "use_arm": None, "interaction_unclear": True, "R3_runs": r3,
                "text": "both factors pass, but R3 has fewer healthy runs than both R1 and R2: interaction "
                        "unclear, halt and report", "healthy_per_arm": healthy}
    return {"adopted": ["alt", "kill"], "use_arm": "R3", "R3_runs": r3, "text": "both factors adopted: use R3",
            "healthy_per_arm": healthy}


# ------------------------------------------------------------------ summary
def concentration(eps: Sequence[float], frac: float = TOP_FRAC) -> dict:
    """Share of all ended rounds that ended in the top ``frac`` of updates (m = ceil(frac * n) updates with the
    most ended rounds)."""
    n = len(eps)
    tot = float(sum(eps))
    m = max(1, math.ceil(frac * n)) if n else 0
    top = sum(sorted(eps, reverse=True)[:m])
    return {"n_updates": n, "top_m": m, "ended_total": tot, "share": (top / tot) if tot else None}


def concentration_of(progress: Path, upto_samples=None) -> dict:
    rows = [json.loads(x) for x in Path(progress).read_text(encoding="utf-8").splitlines()]
    if upto_samples:
        rows = [r for r in rows if r["samples"] <= upto_samples]
    c = concentration([r["ep"]["episodes"] for r in rows])
    c["samples_last"] = rows[-1]["samples"] if rows else None
    return c


def eval_row(m):
    L = m["runs"][0]["L"]
    o = L["outcomes"]
    return {"games": o["games"], "w": o["wins"], "l": o["losses"], "d": o["draws"], "win_rate": o["win_rate"],
            "self_crash": o["self_crash"], "collisions": o["collisions"], "kills": o["kills"], "killed": o["killed"],
            "timeout_wins": o["timeout_wins"], "ata_lt10": L["ata_lt10"]["share"],
            "ab_intent": L["afterburner_share"]["intent"]["share"],
            "ab_executed": L["afterburner_share"]["executed"]["share"],
            "low300_games": L["low_altitude"]["games_below_300m_allticks"],
            "low300_games_trace": L["low_altitude"]["games_below_300m_trace"]}


def curve(rows, every=30_000_000):
    out, edge = [], every

    def new():
        return {k: {"n": 0, "w": 0, "timeout_win": 0, "low300": 0} for k in ("straight", "a150", "dive_low",
                                                                            "selfplay")}
    acc = new()
    ent = None
    for r in rows:
        for k, v in r["ep"]["per_kind"].items():
            for f in ("n", "w", "timeout_win", "low300"):
                acc[k][f] += v[f]
        ent = r.get("train/entropy")
        if r["samples"] >= edge or r is rows[-1]:
            tot = {f: sum(acc[k][f] for k in acc) for f in ("n", "w", "timeout_win", "low300")}
            out.append({"samples_end": r["samples"],
                        "win": {k: (acc[k]["w"] / acc[k]["n"] if acc[k]["n"] else None) for k in acc},
                        "timeout_win_frac": tot["timeout_win"] / tot["n"] if tot["n"] else None,
                        "low300_frac": tot["low300"] / tot["n"] if tot["n"] else None, "episodes": tot["n"],
                        "entropy_last": ent})
            acc = new()
            while edge <= r["samples"]:
                edge += every
    return out


def summarize():
    summ = {"generated": now(), "design": "selfplay/gpu/DESIGN-6d2.md v0.2", "runs": {}}
    for run in RUNS:
        d = TRAIN_ROOT / run
        st = run_status(run)
        if not st or st.get("state") != "done":
            continue
        chk = train_check(d)
        ev = {}
        for g in YARDSTICKS:
            mj = EVAL_ROOT / f"{run}__vs__{g}" / "metrics.json"
            if mj.exists():
                ev[g] = eval_row(json.loads(mj.read_text(encoding="utf-8")))
        rows = progress_rows(d)
        last = rows[-1]
        complete = len(ev) == len(YARDSTICKS)
        n_games = sum(e["games"] for e in ev.values())
        arm, seed = run_parts(run)
        rec = {"arm": arm, "seed": seed, "final_snapshot": st.get("final_snapshot"), "samples": last["samples"],
               "wall_s": last["wall_s"], "samples_per_s": last["samples"] / last["wall_s"],
               "n_updates": last["n_updates"], "train_check": chk,
               "earlier_attempts": sorted(p.name for p in TRAIN_ROOT.glob(f"{run}__*") if p.is_dir()),
               "concentration": concentration([r["ep"]["episodes"] for r in rows]),
               "eval": ev, "eval_complete": complete, "curve": curve(rows)}
        if complete:
            rec["healthy"] = all(ev[g]["win_rate"] >= HEALTH_MIN for g in HEALTH_YARDSTICKS)
            rec["S"] = sum(ev[g]["win_rate"] for g in S_YARDSTICKS) / len(S_YARDSTICKS)
            rec["self_crash_rate"] = sum(e["self_crash"] for e in ev.values()) / n_games
        summ["runs"][run] = rec
    done = [r for r in RUNS if r in summ["runs"] and summ["runs"][r]["eval_complete"]]
    summ["complete_runs"] = len(done)
    if len(done) == len(RUNS):     # DESIGN 4.4: the tests only once all 20 runs are trained and evaluated
        runs = {r: summ["runs"][r] for r in RUNS}
        summ["tests"] = {f: factor_test(runs, f) for f in FACTORS}
        summ["conclusion"] = conclusion(runs, summ["tests"])
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = EVAL_ROOT / "summary.json.tmp"
    tmp.write_text(json.dumps(summ, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, EVAL_ROOT / "summary.json")
    return summ


# ------------------------------------------------------------------ main
def dry_run(runs):
    snap = f"snap_{final_samples():012d}.npz"
    print(f"# {len(runs)} trainings (fresh start; an existing run with a checkpoint is resumed instead)")
    for r in runs:
        print(" ".join(train_cmd_new(r)))
    print(f"# {len(runs) * len(YARDSTICKS)} evaluations (final snapshot of a {TOTAL} sample run: {snap})")
    for r in runs:
        for g in YARDSTICKS:
            print(" ".join(eval_cmd(r, snap, g)))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="comma list of runs (default: all 20, in the design's order)")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the 20 training and 100 evaluation commands only")
    p.add_argument("--write-configs", action="store_true")
    p.add_argument("--check-configs", action="store_true")
    p.add_argument("--concentration", default=None, help="a progress.jsonl: print its concentration")
    p.add_argument("--upto-samples", type=int, default=None)
    a = p.parse_args(argv)
    if a.write_configs:
        write_configs()
        check_configs()
        return
    if a.check_configs:
        check_configs()
        return
    if a.concentration:
        print(json.dumps(concentration_of(Path(a.concentration), a.upto_samples)))
        return
    runs = [r for r in RUNS if not a.only or r in a.only.split(",")]
    if a.dry_run:
        dry_run(runs)
        return
    if a.summary_only:
        summarize()
        return
    check_configs(verbose=False)
    status(state="starting", runs=runs, free_gb=free_gb())
    log(f"chain start, runs {runs}, free {free_gb():.2f} GB")
    for run in runs:
        check_disk(run)
        st = train(run)
        evaluate(run, st["final_snapshot"])
        summarize()
        status(state="run_done", run=run, free_gb=free_gb())
    s = summarize()
    status(state="all_done", complete_runs=s["complete_runs"], conclusion=s.get("conclusion"), free_gb=free_gb())
    cc = s.get("conclusion") or {}
    log(f"chain done: {s['complete_runs']} runs complete; conclusion {cc.get('text')}",
        alert=bool(cc.get("interaction_unclear")) or s["complete_runs"] < len(runs))


if __name__ == "__main__":
    main()
