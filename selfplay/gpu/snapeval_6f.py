"""6f-F0 (selfplay/gpu/DESIGN-6f.md section 2): CPU-arena evaluation of the last snapshots of the five Q0 runs.
No training, no GPU. Opponents: the two clean-room yardsticks (S) and the ten population-T models (PT) only.
Never the holdout population H, never a Korean model.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/snapeval_6f.py [--dry-run] [--summary-only]
Each evaluation is the command chain_6e.py uses (tools/safe_run.py -> selfplay/diag6/trace.py, host_1008 opening,
argmax, learner snapshot + guard, --seed-start 0). Re-entrant: an evaluation whose results.json exists is skipped,
and S evaluations already done by diag6e_gap/snapvar.py are reused, not re-run. Per-game .npz traces are deleted
after each evaluation (only inside this script's own output directory).
Writes selfplay/out/gpu/eval6f/{<run>.<samples>__vs__<opp>/, snapeval.log, snapeval_summary.json}."""
import argparse, json, pathlib, shutil, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
REPO = pathlib.Path(__file__).resolve().parents[2]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
OUT = REPO / "selfplay" / "out" / "gpu" / "eval6f"
TRAIN = REPO / "selfplay" / "out" / "gpu" / "train6e"
SNAPVAR = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "snapvar"
RUNS = ["Q0_s5", "Q0_s6", "Q0_s7", "Q0_s8", "Q0_s9"]
SNAPS = [270008320, 276004864, 282001408, 288014336, 294010880, 300007424]
FINAL = 300417024
POP_T = ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]
S_OPPS = {"sp5_50M": ("sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard", 100),
          "sp2_100M": ("sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard", 100)}
T_OPPS = {m: (f"{m}=selfplay/out/gpu/train6d2/{m}/pool/snap_000300417024.npz+guard", 50) for m in POP_T}
OPPS = dict(S_OPPS, **T_OPPS)
MIN_FREE_GB = 6.0


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "snapeval.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def wins(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    g = d["games"]
    return sum(x["result"] == 1 for x in g), len(g)


def result_path(run, s, opp):
    """Where the results of (run, snapshot, opponent) live, or None if not evaluated yet."""
    if s == FINAL:
        p = TRAIN / "eval" / f"{run}__vs__{opp}" / "results.json"
        return p if p.is_file() else None
    for root in (OUT, SNAPVAR):
        p = root / f"{run}.{s}__vs__{opp}" / "results.json"
        if p.is_file():
            return p
    return None


def summary():
    summ = {}
    for run in RUNS:
        summ[run] = {}
        for s in SNAPS + [FINAL]:
            row = {}
            for opp, (_, n_seeds) in OPPS.items():
                p = result_path(run, s, opp)
                if p is not None:
                    w, n = wins(p)
                    assert n == 2 * n_seeds, (p, n)
                    row[opp] = [w, n]
            if all(o in row for o in S_OPPS):
                row["S"] = [sum(row[o][0] for o in S_OPPS), sum(row[o][1] for o in S_OPPS)]
            if all(o in row for o in T_OPPS):
                row["PT"] = [sum(row[o][0] for o in T_OPPS), sum(row[o][1] for o in T_OPPS)]
            summ[run][str(s)] = row
    (OUT / "snapeval_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for m in POP_T:
        assert (REPO / f"selfplay/out/gpu/train6d2/{m}/pool/snap_000300417024.npz").is_file(), m
    todo = [(run, s, opp) for opp in OPPS for run in RUNS for s in SNAPS if result_path(run, s, opp) is None]
    if a.dry_run or a.summary_only:
        print(f"todo {len(todo)} evaluations; first {todo[:3]}")
        if a.summary_only:
            summary()
        return
    log(f"start: {len(todo)} evaluations to run")
    fails = 0
    pending = list(todo)
    for attempt in (1, 2):
        # pass 2 retries what failed in pass 1, after everything else has been tried once
        failed = []
        for run, s, opp in pending:
            free = shutil.disk_usage(str(OUT)).free / 2 ** 30
            if free < MIN_FREE_GB:
                log(f"stop: only {free:.1f} GB free")
                failed = []
                break
            snap = TRAIN / run / "pool" / f"snap_{s:012d}.npz"
            assert snap.is_file(), snap
            spec, n_seeds = OPPS[opp]
            name = f"{run}.{s}__vs__{opp}"
            ed = OUT / name
            rel = snap.relative_to(REPO).as_posix()
            cmd = [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
                   "--label", f"6f-{name}", "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
                   "--L", f"{run}={rel}+guard", "--E", spec, "--n-seeds", str(n_seeds), "--seed-start", "0",
                   "--workers", "12", "--out-root", str(OUT)]
            log(f"{name}: eval (attempt {attempt})")
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
            why = None
            if r.returncode != 0:
                why = f"rc {r.returncode}: {(r.stderr or '')[-400:]}"
            elif not (ed / "results.json").is_file():
                why = "no results.json"
            else:
                d = json.loads((ed / "results.json").read_text(encoding="utf-8"))
                if len(d["games"]) != 2 * n_seeds or d.get("errors"):
                    why = f"incomplete: {len(d['games'])} games, {len(d.get('errors') or [])} errors"
            if why is not None:
                # a failed run can leave a partial results.json; move it away so it is never counted as done
                if ed.exists():
                    aside = OUT / "_failed_partial"
                    aside.mkdir(exist_ok=True)
                    ed.rename(aside / f"{name}.{time.strftime('%Y%m%dT%H%M%S')}")
                failed.append((run, s, opp))
                log(f"{name}: FAILED {why}")
                continue
            n_del = 0
            for f in ed.glob("*.npz"):
                f.unlink()
                n_del += 1
            w, n = wins(ed / "results.json")
            log(f"{name}: done {w}/{n}, deleted {n_del} npz")
        pending = failed
        if not pending:
            break
    fails = len(pending)
    summary()
    left = sum(result_path(run, s, opp) is None for opp in OPPS for run in RUNS for s in SNAPS)
    log(f"snapeval done, failures={fails}, remaining={left}")


if __name__ == "__main__":
    main()
