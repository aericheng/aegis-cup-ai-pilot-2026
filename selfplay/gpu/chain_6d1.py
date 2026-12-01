"""6d-1 driver: the six fixed comparison runs (BRIEF-6d1 point 5), one after the other, each followed by its four
CPU evaluations, then the summary and the fixed selection rule.  Meant to run detached (Start-Process); every step
is idempotent, so starting it again continues where it stopped (a run with a checkpoint is resumed).

    .venv/Scripts/python.exe -B selfplay/gpu/chain_6d1.py [--only C1_s0,C1_s1] [--summary-only]

Status: selfplay/out/gpu/train/chain_status.json (overwritten at every step), log chain.log.
Evaluations: selfplay/out/gpu/train/eval/<run>__vs__<yardstick>/ (results.json, run_args.json, metrics.json/md;
the per-game .npz are deleted right after metrics.py).  Summary: eval/summary.json + eval/summary.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
TRAIN_ROOT = REPO / "selfplay" / "out" / "gpu" / "train"
EVAL_ROOT = TRAIN_ROOT / "eval"
STATUS = TRAIN_ROOT / "chain_status.json"
LOG = TRAIN_ROOT / "chain.log"
TOTAL = 300_000_000
# fixed by BRIEF-6d1 point 5 (n_games, T, minibatch, epochs); seeds 0, 1; run one after the other
CONFIGS = {"C1": (16384, 32, 65536, 4), "C2": (16384, 128, 131072, 4), "C3": (8192, 64, 32768, 5)}
RUNS = [f"{c}_s{s}" for c in CONFIGS for s in (0, 1)]
YARDSTICKS = {"straight": "straight", "a150": "a150", "dive_low": "dive_low",
              "sp5_50M": "sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard"}
MIN_FREE_GB = 6.0
GPU_WAIT_MIN = 60
MAX_HOURS_PER_RUN = 3.0


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def status(**kw):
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
        log(f"STOP: free disk {f:.2f} GB < {MIN_FREE_GB} GB before {where}")
        status(state="stopped_disk", where=where, free_gb=f)
        sys.exit(2)
    return f


def gpu_python_procs():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        return [x.strip() for x in r.stdout.splitlines() if "python" in x.lower()]
    except Exception as e:  # noqa: BLE001
        return [f"nvidia-smi failed: {e!r}"]


def wait_gpu_free():
    t0 = time.time()
    while True:
        procs = gpu_python_procs()
        if not procs:
            log("GPU: no python process in nvidia-smi")
            return {"waited_min": (time.time() - t0) / 60, "busy_at_start": []}
        waited = (time.time() - t0) / 60
        if waited >= GPU_WAIT_MIN:
            log(f"GPU still has python processes after {waited:.0f} min, starting anyway: {procs}")
            return {"waited_min": waited, "busy_at_start": procs}
        log(f"GPU busy ({procs}); waiting (waited {waited:.0f} min)")
        status(state="waiting_gpu", gpu_procs=procs, waited_min=waited)
        time.sleep(180)


def run_status(run):
    p = TRAIN_ROOT / run / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def train(run):
    d = TRAIN_ROOT / run
    st = run_status(run)
    if st and st.get("state") == "done" and (d / "checkpoints" / "final.pt").exists():
        log(f"{run}: already trained")
        return st
    G, T, mb, ep = CONFIGS[run.split("_")[0]]
    seed = int(run.split("_s")[1])
    out, err = TRAIN_ROOT / "_launch" / f"{run}.out", TRAIN_ROOT / "_launch" / f"{run}.err"
    out.parent.mkdir(parents=True, exist_ok=True)
    if d.exists() and (d / "checkpoints" / "latest.json").exists():
        cmd = [PY, "-B", "selfplay/gpu/train_gpu.py", "--resume", str(d), "--total-samples", str(TOTAL),
               "--max-hours", str(MAX_HOURS_PER_RUN)]
        mode = "a"
    elif d.exists():
        raise SystemExit(f"{d} exists without a checkpoint: inspect by hand")
    else:
        cmd = [PY, "-B", "selfplay/gpu/train_gpu.py", "--run", run, "--seed", str(seed), "--total-samples", str(TOTAL),
               "--n-games", str(G), "--n-steps", str(T), "--batch-size", str(mb), "--n-epochs", str(ep),
               "--snapshot-every", "6000000", "--save-every", "30000000", "--max-hours", str(MAX_HOURS_PER_RUN)]
        mode = "w"
    log(f"{run}: train {' '.join(cmd[2:])}")
    status(state="training", run=run, run_status=str(d / "status.json"), cmd=cmd)
    with open(out, mode, encoding="utf-8") as fo, open(err, mode, encoding="utf-8") as fe:
        p = subprocess.Popen(cmd, cwd=str(REPO), stdout=fo, stderr=fe)
        status(train_pid=p.pid)
        rc = p.wait()
    st = run_status(run)
    log(f"{run}: train exit {rc}, state {st and st.get('state')}")
    if rc != 0 or not st or st.get("state") != "done":
        status(state="stopped_train_failed", run=run, rc=rc)
        sys.exit(3)
    # keep only the final checkpoint of a finished run
    for c in (d / "checkpoints").glob("ckpt_*.pt"):
        c.unlink()
    return st


def evaluate(run, final_snap):
    snap = (TRAIN_ROOT / run / "pool" / final_snap).relative_to(REPO).as_posix()
    res = {}
    for gname, gspec in YARDSTICKS.items():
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
            cmd = [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "30", "--timeout", "3000", "--label",
                   f"6d1-{name}", "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
                   "--L", f"{run}={snap}+guard", "--E", gspec, "--n-seeds", "100", "--seed-start", "0",
                   "--workers", "12", "--out-root", str(EVAL_ROOT)]
            log(f"{name}: eval")
            status(state="evaluating", run=run, eval=name)
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
            (EVAL_ROOT / "_logs").mkdir(parents=True, exist_ok=True)
            (EVAL_ROOT / "_logs" / f"{name}.log").write_text(r.stdout[-20000:] + "\n--stderr--\n" + r.stderr[-20000:],
                                                             encoding="utf-8")
            if r.returncode != 0:
                log(f"{name}: trace.py exit {r.returncode}")
                status(state="stopped_eval_failed", eval=name, rc=r.returncode)
                sys.exit(4)
            r2 = subprocess.run([PY, "-B", "selfplay/diag6/metrics.py", str(ed), "--out-json", str(mj),
                                 "--out-md", str(ed / "metrics.md")], cwd=str(REPO), capture_output=True, text=True)
            if r2.returncode != 0:
                log(f"{name}: metrics.py exit {r2.returncode}: {r2.stderr[-500:]}")
                status(state="stopped_metrics_failed", eval=name)
                sys.exit(5)
            n_del = 0
            for f in ed.glob("*.npz"):       # the per-game traces of this evaluation (disk: BRIEF-6d1 point 5)
                f.unlink()
                n_del += 1
            log(f"{name}: done, deleted {n_del} npz, free {free_gb():.2f} GB")
        res[gname] = json.loads(mj.read_text(encoding="utf-8"))
    return res


# ------------------------------------------------------------------ summary + selection rule (fixed)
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


def curve(run, every=30_000_000):
    rows = [json.loads(x) for x in (TRAIN_ROOT / run / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    out, acc, edge = [], None, every

    def new():
        return {k: {"n": 0, "w": 0, "timeout_win": 0, "low300": 0} for k in ("straight", "a150", "dive_low",
                                                                            "selfplay")}
    acc = new()
    for r in rows:
        for k, v in r["ep"]["per_kind"].items():
            for f in ("n", "w", "timeout_win", "low300"):
                acc[k][f] += v[f]
        if r["samples"] >= edge or r is rows[-1]:
            tot = {f: sum(acc[k][f] for k in acc) for f in ("n", "w", "timeout_win", "low300")}
            out.append({"samples_end": r["samples"],
                        "win": {k: (acc[k]["w"] / acc[k]["n"] if acc[k]["n"] else None) for k in acc},
                        "timeout_win_frac": tot["timeout_win"] / tot["n"] if tot["n"] else None,
                        "low300_frac": tot["low300"] / tot["n"] if tot["n"] else None, "episodes": tot["n"]})
            acc = new()
            while edge <= r["samples"]:
                edge += every
    return out


def summarize():
    summ = {"generated": now(), "runs": {}, "configs": {}}
    for run in RUNS:
        st = run_status(run)
        if not st or st.get("state") != "done":
            continue
        ev = {}
        for g in YARDSTICKS:
            mj = EVAL_ROOT / f"{run}__vs__{g}" / "metrics.json"
            if mj.exists():
                ev[g] = eval_row(json.loads(mj.read_text(encoding="utf-8")))
        rows = [json.loads(x) for x in (TRAIN_ROOT / run / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
        last = rows[-1]
        n_games = sum(e["games"] for e in ev.values())
        summ["runs"][run] = {"final_snapshot": st.get("final_snapshot"), "samples": last["samples"],
                             "wall_s": last["wall_s"], "samples_per_s": last["samples"] / last["wall_s"],
                             "n_updates": last["n_updates"], "n_invalid_total": last["n_invalid_total"],
                             "eval": ev, "eval_complete": len(ev) == 4,
                             "self_crash_rate_all4": (sum(e["self_crash"] for e in ev.values()) / n_games)
                             if n_games else None, "curve": curve(run)}
    for c in CONFIGS:
        rs = [summ["runs"].get(f"{c}_s{s}") for s in (0, 1)]
        if not all(r and r["eval_complete"] for r in rs):
            summ["configs"][c] = {"complete": False}
            continue
        q_straight = all(r["eval"]["straight"]["win_rate"] >= 0.90 for r in rs)
        q_crash = all(r["self_crash_rate_all4"] <= 0.05 for r in rs)
        summ["configs"][c] = {"complete": True, "score_sp5": sum(r["eval"]["sp5_50M"]["win_rate"] for r in rs) / 2,
                              "straight_ok": q_straight, "crash_ok": q_crash, "qualified": q_straight and q_crash,
                              "wall_s_mean": sum(r["wall_s"] for r in rs) / 2}
    cf = summ["configs"]
    if all(v.get("complete") for v in cf.values()):
        q = sorted([c for c in cf if cf[c]["qualified"]], key=lambda c: -cf[c]["score_sp5"])
        if not q:
            summ["selection"] = {"choice": None, "reason": "no configuration qualifies: stop and report"}
        elif len(q) == 1 or cf[q[0]]["score_sp5"] - cf[q[1]]["score_sp5"] >= 0.05:
            summ["selection"] = {"choice": q[0], "reason": "highest mean win rate vs sp5_50M+guard among the "
                                 "qualified" + ("" if len(q) == 1 else f" (lead {cf[q[0]]['score_sp5'] - cf[q[1]]['score_sp5']:.4f} >= 0.05)")}
        else:
            a, b = q[0], q[1]
            pick = a if cf[a]["wall_s_mean"] <= cf[b]["wall_s_mean"] else b
            summ["selection"] = {"choice": pick, "reason": f"top two {a} {cf[a]['score_sp5']:.4f} / {b} "
                                 f"{cf[b]['score_sp5']:.4f} differ by < 0.05: shorter training wall clock "
                                 f"({cf[a]['wall_s_mean']:.0f} s / {cf[b]['wall_s_mean']:.0f} s)"}
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    (EVAL_ROOT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8", newline="\n")
    return summ


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="", help="comma list of runs (default: all six)")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args(argv)
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    if a.summary_only:
        summarize()
        return
    runs = [r for r in RUNS if not a.only or r in a.only.split(",")]
    status(state="starting", runs=runs, free_gb=free_gb())
    log(f"chain start, runs {runs}, free {free_gb():.2f} GB")
    gpu_checked = False
    for run in runs:
        check_disk(run)
        st = run_status(run)
        if not (st and st.get("state") == "done") and not gpu_checked:
            status(gpu_check=wait_gpu_free())
            gpu_checked = True
        st = train(run)
        evaluate(run, st["final_snapshot"])
        summarize()
        status(state="run_done", run=run, free_gb=free_gb())
    s = summarize()
    status(state="all_done", selection=s.get("selection"), free_gb=free_gb())
    log(f"chain done: selection {s.get('selection')}")


if __name__ == "__main__":
    main()
