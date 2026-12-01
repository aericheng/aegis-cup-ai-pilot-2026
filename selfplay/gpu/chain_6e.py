"""6e E1 driver (selfplay/gpu/DESIGN-6e.md section 4, BRIEF-6e1.md work package B): the ten runs Q{0,1}_s{5..9}
(C1 setting, 3e8 samples, round desync 3000), each followed by its 23 CPU evaluations, then the summary; once all ten
runs are trained and evaluated, the exact permutation test on P and the adoption rule (4.3).  Meant to run detached
(Start-Process); every step is idempotent, so starting it again continues where it left off (a run with a checkpoint
is resumed, finished trainings / evaluations are skipped).

    .venv/Scripts/python.exe -B selfplay/gpu/chain_6e.py [--only Q0_s5,Q1_s5] [--summary-only] [--dry-run]
    .venv/Scripts/python.exe -B selfplay/gpu/chain_6e.py --write-configs | --check-configs

Output root selfplay/out/gpu/train6e/: <run>/ (train_gpu.py run dirs), configs/Q*.json (the two arms), _launch/ (stdout
/ stderr of the trainings), eval/<run>__vs__<opponent>/ (results.json, run_args.json, metrics.json/md; the per-game
.npz are deleted right after metrics.py), eval/summary.json, chain.log, chain_status.json.
Training check (as 6d-2): exit code 0, state done, no non-finite loss, every game forced once, and
n_invalid_total <= 0.1 % of the rounds that ended; otherwise the run directory is renamed <run>__failed1 and the run
is trained once more from scratch; a second miss halts the chain.
Clean-room: the evaluation opponents are the three scripted yardsticks, sp5_50M / sp2_100M and the clean-room GPU
snapshots of the groups T and H only.  H never appears in a training config (guard in check_configs).
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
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
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from typing import Dict, List, Sequence  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
SRC_ROOT = REPO / "selfplay" / "out" / "gpu" / "train6d2"        # where the T / H snapshots and R0.json live (read-only)
R0_CONFIG = SRC_ROOT / "configs" / "R0.json"
TRAIN_ROOT = REPO / "selfplay" / "out" / "gpu" / "train6e"
CONFIG_DIR = TRAIN_ROOT / "configs"                              # fixed, also when --root points elsewhere
EVAL_ROOT = TRAIN_ROOT / "eval"
LAUNCH = TRAIN_ROOT / "_launch"
STATUS = TRAIN_ROOT / "chain_status.json"
LOG = TRAIN_ROOT / "chain.log"

# ---- fixed by DESIGN-6e (section 4) and BRIEF-6e1 ----
TOTAL = 300_000_000
C1 = {"n_games": 16384, "n_steps": 32, "batch_size": 65536, "n_epochs": 4}
SNAPSHOT_EVERY = 6_000_000
SAVE_EVERY = 30_000_000
DESYNC = 3000
MAX_HOURS_PER_RUN = 3.0
ARMS = ("Q0", "Q1")
SEEDS = (5, 6, 7, 8, 9)
RUNS = [f"{arm}_s{s}" for s in SEEDS for arm in ARMS]            # interleaved by seed: Q0_s5, Q1_s5, Q0_s6, ...
SNAP = "snap_000300417024.npz"
POP_T = ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]
POP_H = ["R0_s3", "R1_s3", "R2_s3", "R3_s3", "R0_s4", "R1_s4", "R2_s4", "R3_s4"]
Q1_OPPONENTS = {"selfplay": 0.28, "straight": 0.14, "a150": 0.175, "dive_low": 0.105, "population": 0.30}
SCRIPTED = ("straight", "a150", "dive_low")
SP_SPECS = {"sp5_50M": "sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard",
            "sp2_100M": "sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard"}
HEALTH_MIN = 0.90
ALPHA = 0.05
CRASH_FLOOR = 0.05
INVALID_FRAC_MAX = 0.001
TOL = 1e-12
SEED_START_EVAL = 0
MIN_FREE_GB = 6.0
GPU_WAIT_MIN = 60
LAST_SEGMENT_SAMPLES = 30_000_000
CONCLUSION_ADOPT = "採用 Q1"
CONCLUSION_NONE = "族群對手沒有可測到的差異"


def pop_path(name: str) -> str:
    return f"selfplay/out/gpu/train6d2/{name}/pool/{SNAP}"


def _eval_table():
    """The 23 evaluations of one run, in running order: (opponent name, kind, spec, n_seeds)."""
    t = [(g, "health", g, 100) for g in SCRIPTED]
    t += [(h, "H", f"{h}={pop_path(h)}+guard", 50) for h in POP_H]
    t += [(k, "S", s, 100) for k, s in SP_SPECS.items()]
    t += [(m, "T", f"{m}={pop_path(m)}+guard", 50) for m in POP_T]
    return t


EVALS = _eval_table()
EVAL_KIND = {n: k for n, k, _, _ in EVALS}
EVAL_NSEEDS = {n: s for n, _, _, s in EVALS}
ALLOWED_SPECS = {spec for _, _, spec, _ in EVALS}
FIVE = list(SCRIPTED) + list(SP_SPECS)                           # the five 6d-2 yardsticks (self_crash_rate)
FORBIDDEN = re.compile(r"korea|gylee|gpu_probe|sp-?v[34]\b|holdout|deck_bait|boom_zoom|evader|turn_fighter|\bace\b|"
                       r"20k|46k|eval20k", re.I)


def set_root(root: Path):
    """Point the output paths elsewhere (summary / tests on fake data); the arm configs stay where they are."""
    global TRAIN_ROOT, EVAL_ROOT, LAUNCH, STATUS, LOG
    TRAIN_ROOT = Path(root)
    EVAL_ROOT, LAUNCH = TRAIN_ROOT / "eval", TRAIN_ROOT / "_launch"
    STATUS, LOG = TRAIN_ROOT / "chain_status.json", TRAIN_ROOT / "chain.log"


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


# ------------------------------------------------------------------ arm configs (BRIEF B1)
def sha256_of(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config_path(arm: str) -> Path:
    return CONFIG_DIR / f"{arm}.json"


def q1_config() -> dict:
    c = json.loads(R0_CONFIG.read_text(encoding="utf-8"))
    c = copy.deepcopy(c)
    c["env"]["opponents"].update(Q1_OPPONENTS)
    c["population"] = [pop_path(n) for n in POP_T]
    return c


def _write_text(p: Path, text: str):
    p.write_text(text, encoding="utf-8", newline="\n")


def write_configs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    # Q0: byte for byte R0 (no new field)
    p0 = config_path("Q0")
    if p0.exists():
        if p0.read_bytes() != R0_CONFIG.read_bytes():
            raise SystemExit(f"{p0} exists with other content: inspect by hand")
        print("Q0.json: present, same content")
    else:
        p0.write_bytes(R0_CONFIG.read_bytes())
        print("Q0.json: written")
    p1 = config_path("Q1")
    c = q1_config()
    if p1.exists():
        if json.loads(p1.read_text(encoding="utf-8")) != c:
            raise SystemExit(f"{p1} exists with other content: inspect by hand")
        print("Q1.json: present, same content")
    else:
        _write_text(p1, json.dumps(c, indent=1))
        print("Q1.json: written")


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def run_dir_name(snap_path: str) -> str:
    """Population member name = the name of the run directory in <...>/<run>/pool/snap_*.npz."""
    parts = snap_path.replace("\\", "/").split("/")
    if len(parts) < 3 or parts[-2] != "pool":
        raise SystemExit(f"population path {snap_path!r} is not <run>/pool/snap_*.npz")
    return parts[-3]


def population_guard(cfg_path: Path, arm: str) -> List[str]:
    """Refuse a training config whose ``population`` holds a member of H (or anything outside T)."""
    c = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    pop = c.get("population") or []
    w = ((c.get("env") or {}).get("opponents") or {}).get("population", 0) or 0
    names = [run_dir_name(x) for x in pop]
    bad_h = [n for n in names if n in POP_H]
    if bad_h:
        raise SystemExit(f"{cfg_path}: population contains hold-out members {bad_h}: refusing to start")
    outside = [n for n in names if n not in POP_T]
    if outside:
        raise SystemExit(f"{cfg_path}: population members outside group T: {outside}: refusing to start")
    if w > 0 and not pop:
        raise SystemExit(f"{cfg_path}: opponents.population {w} > 0 with an empty population")
    if arm == "Q0" and (w or pop):
        raise SystemExit(f"{cfg_path}: the control arm Q0 must have no population")
    return names


def check_configs(verbose=True) -> dict:
    """Q0 vs R0, Q1 vs Q0: the fields that differ; the 10 member paths exist and are exactly T, in the listed order,
    no H anywhere.  Raises on a mismatch."""
    for a in ARMS:
        if not config_path(a).exists():
            raise SystemExit(f"{config_path(a)} missing: run --write-configs")
    r0 = json.loads(R0_CONFIG.read_text(encoding="utf-8"))
    q0 = json.loads(config_path("Q0").read_text(encoding="utf-8"))
    q1 = json.loads(config_path("Q1").read_text(encoding="utf-8"))
    fr0, fq0, fq1 = _flat(r0), _flat(q0), _flat(q1)

    def diff(x, y):
        return {k: [x.get(k, "<absent>"), y.get(k, "<absent>")] for k in sorted(set(x) | set(y))
                if x.get(k, "<absent>") != y.get(k, "<absent>")}
    d_q0_r0, d_q1_q0 = diff(fr0, fq0), diff(fq0, fq1)
    expect = {f"env.opponents.{k}": [fq0.get(f"env.opponents.{k}", "<absent>"), v] for k, v in Q1_OPPONENTS.items()
              if fq0.get(f"env.opponents.{k}", "<absent>") != v}
    expect["population"] = ["<absent>", [pop_path(n) for n in POP_T]]
    rep = {"Q0_sha256": sha256_of(config_path("Q0")), "R0_sha256": sha256_of(R0_CONFIG),
           "Q0_equals_R0_bytes": config_path("Q0").read_bytes() == R0_CONFIG.read_bytes(),
           "Q0_vs_R0": d_q0_r0, "Q1_vs_Q0": d_q1_q0, "members_exist": {}}
    if d_q0_r0:
        raise SystemExit(f"Q0 differs from R0: {d_q0_r0}")
    if d_q1_q0 != expect:
        raise SystemExit(f"Q1 vs Q0 fields {d_q1_q0} != the design's {expect}")
    names = population_guard(config_path("Q1"), "Q1")
    population_guard(config_path("Q0"), "Q0")
    if names != POP_T:
        raise SystemExit(f"Q1 population {names} != group T {POP_T}")
    for n, pth in zip(names, q1["population"]):
        ok = (REPO / pth).is_file()
        rep["members_exist"][n] = ok
        if not ok:
            raise SystemExit(f"population member file missing: {pth}")
    if q1["env"]["opponents"]["korea"] != 0 or q0["env"]["opponents"]["korea"] != 0:
        raise SystemExit("korea weight must stay 0")
    if verbose:
        print(f"Q0 sha256 {rep['Q0_sha256'][:16]}  R0 sha256 {rep['R0_sha256'][:16]}  bytes equal: "
              f"{rep['Q0_equals_R0_bytes']}")
        print("Q0 vs R0: " + (", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in d_q0_r0.items()) or "no difference"))
        print("Q1 vs Q0: " + ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in d_q1_q0.items()))
        print(f"population: {len(names)} members, all files exist, all in T, none in H ({POP_H})")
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


def eval_cmd(run, final_snap, oname) -> List[str]:
    kind, spec, n_seeds = next((k, s, n) for nm, k, s, n in EVALS if nm == oname)
    assert spec in ALLOWED_SPECS                       # allow-list: the 23 clean opponents only
    snap = (TRAIN_ROOT / run / "pool" / final_snap).relative_to(REPO).as_posix()
    name = f"{run}__vs__{oname}"
    # memory: 6d-1's evaluations peaked at 7.0 GB for the whole job (eval/_logs/*.log, peak_job)
    return [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000", "--label",
            f"6e-{name}", "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
            "--L", f"{run}={snap}+guard", "--E", spec, "--n-seeds", str(n_seeds),
            "--seed-start", str(SEED_START_EVAL), "--workers", "12", "--out-root", str(EVAL_ROOT)]


# ------------------------------------------------------------------ training (with the retry)
def run_status(run, d=None):
    p = (d or TRAIN_ROOT / run) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def progress_rows(d: Path) -> List[dict]:
    p = d / "progress.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def train_check(d: Path, rc=None) -> dict:
    """The training check on a run directory: ok, and the reasons when not."""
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
    """Train ``run`` to the end (resume / retry once); returns its status.json."""
    d = TRAIN_ROOT / run
    failed1 = TRAIN_ROOT / f"{run}__failed1"
    while True:
        st = run_status(run)
        state = st.get("state") if st else None
        rc = None            # exit code of a training started in this pass (None: none started)
        rc_check = None      # exit code given to the check when the run does not pass it (None: unknown)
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
        # a training that did not pass the check (non-zero exit, NaN, too many invalid rounds, ...)
        chk = train_check(d, rc_check)
        if failed1.exists():
            log(f"{run}: second attempt did not pass the training check: {chk['why']}; halting", alert=True)
            status(state="halted_train_check", run=run, why=chk["why"])
            sys.exit(3)
        aside = _set_aside(run, "failed1")
        log(f"{run}: training check not passed ({chk['why']}); kept as {aside.name}, training once more", alert=True)
        status(state="retrying", run=run, why=chk["why"])


# ------------------------------------------------------------------ evaluation
def load_ok(d: Path, a, b, n_games):
    """Completeness check of one evaluation (as xplay_6e.load_ok): game count, errors, opening, left / opponent."""
    f = Path(d) / "results.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text(encoding="utf-8"))
    g = r.get("games", [])
    if len(g) != n_games or r.get("errors"):
        return None
    if r.get("opening") != "host_1008" or any(x["left"] != a or x["opponent"] != b for x in g):
        return None
    return r


def eval_done(run, oname) -> bool:
    ed = EVAL_ROOT / f"{run}__vs__{oname}"
    return (ed / "metrics.json").exists() and load_ok(ed, run, oname, 2 * EVAL_NSEEDS[oname]) is not None


def evaluate(run, final_snap):
    for oname, kind, spec, n_seeds in EVALS:
        name = f"{run}__vs__{oname}"
        ed = EVAL_ROOT / name
        if eval_done(run, oname):
            log(f"{name}: already evaluated")
            continue
        for attempt in (1, 2):
            check_disk(name)
            if ed.exists():   # an interrupted evaluation of this driver: its own files only
                for f in ed.iterdir():
                    f.unlink()
                ed.rmdir()
            cmd = eval_cmd(run, final_snap, oname)
            log(f"{name}: eval")
            status(state="evaluating", run=run, eval=name)
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
            (EVAL_ROOT / "_logs").mkdir(parents=True, exist_ok=True)
            (EVAL_ROOT / "_logs" / f"{name}.log").write_text(r.stdout[-20000:] + "\n--stderr--\n" + r.stderr[-20000:],
                                                             encoding="utf-8")
            if r.returncode == 0 and load_ok(ed, run, oname, 2 * n_seeds) is not None:
                break
            log(f"{name}: trace.py exit code {r.returncode}, results incomplete (attempt {attempt})", alert=True)
            if attempt == 2:
                status(state="halted_eval", eval=name, rc=r.returncode)
                sys.exit(4)
        r2 = subprocess.run([PY, "-B", "selfplay/diag6/metrics.py", str(ed), "--out-json", str(ed / "metrics.json"),
                             "--out-md", str(ed / "metrics.md")], cwd=str(REPO), capture_output=True, text=True)
        if r2.returncode != 0:
            log(f"{name}: metrics.py exit code {r2.returncode}: {r2.stderr[-500:]}", alert=True)
            status(state="halted_metrics", eval=name)
            sys.exit(5)
        n_del = 0
        for f in ed.glob("*.npz"):       # the per-game traces
            f.unlink()
            n_del += 1
        log(f"{name}: done, deleted {n_del} npz, free {free_gb():.2f} GB")


# ------------------------------------------------------------------ statistics (DESIGN-6e 4.3)
def exact_perm_test(x1: Sequence[float], x0: Sequence[float]) -> dict:
    """Two-sided exact permutation test of mean(x1) - mean(x0): every way of choosing which len(x1) of the pooled
    values form the first group (C(10,5) = 252 for 5 + 5) is enumerated; equal values count as separate units, so ties
    only make more labelings reach the observed statistic.  p = #(|stat| >= |observed| - 1e-12) / #labelings."""
    x1 = [float(v) for v in x1]
    x0 = [float(v) for v in x0]
    n1, n0 = len(x1), len(x0)
    if n1 == 0 or n0 == 0:
        raise ValueError("both groups need values")
    pool = x1 + x0
    tot = math.fsum(pool)

    def stat(idx):
        s1 = math.fsum(pool[i] for i in idx)
        return s1 / n1 - (tot - s1) / n0
    obs = stat(range(n1))
    n_perm = n_ext = 0
    for idx in itertools.combinations(range(n1 + n0), n1):
        n_perm += 1
        if abs(stat(idx)) >= abs(obs) - TOL:
            n_ext += 1
    return {"stat": obs, "p": n_ext / n_perm, "n_extreme": n_ext, "n_relabelings": n_perm,
            "mean_q1": math.fsum(x1) / n1, "mean_q0": math.fsum(x0) / n0, "n_q1": n1, "n_q0": n0}


def compare_arms(runs: Dict[str, dict]) -> dict:
    """DESIGN-6e 4.3: the three adoption conditions for Q1 vs Q0, from the per-run records of the ten runs."""
    q0 = [runs[r] for r in sorted(runs) if run_parts(r)[0] == "Q0"]
    q1 = [runs[r] for r in sorted(runs) if run_parts(r)[0] == "Q1"]
    t = exact_perm_test([r["P"] for r in q1], [r["P"] for r in q0])
    h1, h0 = sum(bool(r["healthy"]) for r in q1), sum(bool(r["healthy"]) for r in q0)
    c1 = math.fsum(r["self_crash_rate"] for r in q1) / len(q1)
    c0 = math.fsum(r["self_crash_rate"] for r in q0) / len(q0)
    cond1 = t["mean_q1"] > t["mean_q0"] and t["p"] < ALPHA
    cond2 = h1 >= h0
    cond3 = c1 <= max(CRASH_FLOOR, c0)
    adopt = cond1 and cond2 and cond3
    return {"P_mean_Q1": t["mean_q1"], "P_mean_Q0": t["mean_q0"], "P_mean_diff": t["stat"], "perm_test": t,
            "healthy_Q1": h1, "healthy_Q0": h0, "self_crash_mean_Q1": c1, "self_crash_mean_Q0": c0,
            "cond1_P_higher_and_p_lt_alpha": cond1, "cond2_healthy_not_fewer": cond2, "cond3_self_crash_ok": cond3,
            "adopt": adopt, "text": CONCLUSION_ADOPT if adopt else CONCLUSION_NONE,
            "note": "two-sided exact permutation test over all 252 splits, alpha 0.05; 5 runs per arm only detect a "
                    "large effect: no detected difference is not evidence of no effect"}


# ------------------------------------------------------------------ summary
def eval_row(res: dict) -> dict:
    """Counts of one evaluation from its results.json (the learner is always the left side)."""
    g = res["games"]
    wins = sum(q["result"] == 1 for q in g)
    losses = sum(q["result"] == -1 for q in g)
    crash = sum(bool(q.get("learner_crashed")) and not bool(q.get("collision")) for q in g)
    return {"games": len(g), "wins": wins, "losses": losses, "draws": len(g) - wins - losses,
            "win_rate": wins / len(g) if g else None, "kills": sum(bool(q.get("kill")) for q in g),
            "killed": sum(bool(q.get("killed")) for q in g), "self_crash": crash,
            "collisions": sum(bool(q.get("collision")) for q in g),
            "timeout_wins": sum(q["result"] == 1 and q.get("reason") == "timeout" for q in g)}


def last_segment(rows: List[dict], span=LAST_SEGMENT_SAMPLES) -> dict:
    """Win rates per opponent kind (population included) over the last ``span`` samples of the training."""
    if not rows:
        return {}
    lo = rows[-1]["samples"] - span
    acc = {}
    for r in rows:
        if r["samples"] <= lo:
            continue
        for k, v in r["ep"]["per_kind"].items():
            a = acc.setdefault(k, {"n": 0, "w": 0})
            a["n"] += v["n"]
            a["w"] += v["w"]
    return {"samples_from": lo, "samples_to": rows[-1]["samples"],
            "per_kind": {k: {"n": a["n"], "w": a["w"], "win_rate": a["w"] / a["n"] if a["n"] else None}
                         for k, a in acc.items()}}


def summarize():
    summ = {"generated": now(), "design": "selfplay/gpu/DESIGN-6e.md 4.3 (BRIEF-6e1 B2)", "runs": {}}
    for run in RUNS:
        d = TRAIN_ROOT / run
        st = run_status(run)
        if not st or st.get("state") != "done":
            continue
        ev = {}
        for oname, kind, _, n_seeds in EVALS:
            ed = EVAL_ROOT / f"{run}__vs__{oname}"
            res = load_ok(ed, run, oname, 2 * n_seeds)
            if res is not None:
                row = eval_row(res)
                row["kind"] = kind
                ev[oname] = row
        rows = progress_rows(d)
        last = rows[-1]
        complete = len(ev) == len(EVALS)
        arm, seed = run_parts(run)
        rec = {"arm": arm, "seed": seed, "final_snapshot": st.get("final_snapshot"), "samples": last["samples"],
               "wall_s": last["wall_s"], "samples_per_s": last["samples"] / last["wall_s"],
               "n_updates": last["n_updates"], "train_check": train_check(d),
               "earlier_attempts": sorted(p.name for p in TRAIN_ROOT.glob(f"{run}__*") if p.is_dir()),
               "last_segment": last_segment(rows),
               "population_fields": {k: v for k, v in {**{f"status.{a}": b for a, b in st.items()},
                                                       **{f"progress.{a}": b for a, b in last.items()}}.items()
                                     if "popul" in k.lower()},
               "eval": ev, "eval_complete": complete}
        if complete:
            def grp(kinds, names=None):
                es = [e for n, e in ev.items() if e["kind"] in kinds and (names is None or n in names)]
                return sum(e["wins"] for e in es), sum(e["games"] for e in es), sum(e["self_crash"] for e in es)
            wH, nH, _ = grp(("H",))
            wS, nS, _ = grp(("S",))
            wT, nT, _ = grp(("T",))
            _, n5, c5 = grp(("health", "S"))
            _, nA, cA = grp(("health", "H", "S", "T"))
            rec.update({"healthy": all(ev[g]["win_rate"] >= HEALTH_MIN for g in SCRIPTED),
                        "P": wH / nH, "P_games": nH, "S": wS / nS, "S_games": nS, "PT": wT / nT, "PT_games": nT,
                        "self_crash_rate": c5 / n5, "self_crash_games": n5,
                        "self_crash_rate_all": cA / nA, "self_crash_games_all": nA})
        summ["runs"][run] = rec
    done = [r for r in RUNS if r in summ["runs"] and summ["runs"][r]["eval_complete"]]
    summ["complete_runs"] = len(done)
    if len(done) == len(RUNS):     # the test and the conclusion only once all ten runs are trained and evaluated
        summ["tests"] = compare_arms({r: summ["runs"][r] for r in RUNS})
        summ["conclusion"] = summ["tests"]["text"]
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = EVAL_ROOT / "summary.json.tmp"
    tmp.write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    os.replace(tmp, EVAL_ROOT / "summary.json")
    return summ


# ------------------------------------------------------------------ main
def all_commands(runs):
    snap = f"snap_{final_samples():012d}.npz"
    tr = [train_cmd_new(r) for r in runs]
    ev = [eval_cmd(r, snap, o) for r in runs for o, _, _, _ in EVALS]
    return snap, tr, ev


def dry_run(runs):
    snap, tr, ev = all_commands(runs)
    bad = [" ".join(c) for c in tr + ev if FORBIDDEN.search(" ".join(c))]
    if bad:
        raise SystemExit(f"forbidden token in a command: {bad[0]}")
    print(f"# population guard: ok (no member of H in any training config)")
    print(f"# {len(tr)} trainings (fresh start; an existing run with a checkpoint is resumed instead)")
    for c in tr:
        print(" ".join(c))
    print(f"# {len(ev)} evaluations ({len(EVALS)} per run; final snapshot of a {TOTAL} sample run: {snap})")
    for c in ev:
        print(" ".join(c))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="comma list of runs (default: all 10, in the design's order)")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the 10 training and 230 evaluation commands only")
    p.add_argument("--write-configs", action="store_true")
    p.add_argument("--check-configs", action="store_true")
    p.add_argument("--root", default=None, help="output root other than selfplay/out/gpu/train6e (tests on fake data)")
    a = p.parse_args(argv)
    if a.root:
        set_root(Path(a.root))
    if a.write_configs:
        write_configs()
        check_configs()
        return
    if a.check_configs:
        check_configs()
        return
    runs = [r for r in RUNS if not a.only or r in a.only.split(",")]
    if a.summary_only:
        summarize()
        return
    check_configs(verbose=False)                 # includes the guard: no member of H in a training config
    if a.dry_run:
        dry_run(runs)
        return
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
    log(f"chain done: {s['complete_runs']} runs complete; conclusion {s.get('conclusion')}",
        alert=s["complete_runs"] < len(runs))


if __name__ == "__main__":
    main()
