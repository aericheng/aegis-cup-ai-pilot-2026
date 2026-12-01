"""Snapshot-to-snapshot variance within one training run, measured on the CPU arena against the two clean-room
yardsticks (sp5_50M, sp2_100M). Diagnostic only: no training, no holdout opponents, no Korean model.

usage (repo root):  .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/snapvar.py [--runs Q0_s5,Q0_s7,Q0_s9]
Each evaluation is the same command chain_6e.py uses (tools/safe_run.py -> selfplay/diag6/trace.py, host_1008 opening,
100 seeds x 2 seats = 200 games, learner snapshot + guard). Re-entrant: an evaluation with results.json is skipped.
Per-game .npz traces are deleted after each evaluation (only inside this script's own output directory).
Writes selfplay/out/gpu/diag6e_gap/snapvar/{<run>.<samples>__vs__<opp>/, snapvar.log, snapvar_summary.json}."""
import argparse, json, pathlib, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
REPO = pathlib.Path(__file__).resolve().parents[3]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "snapvar"
TRAIN = REPO / "selfplay" / "out" / "gpu" / "train6e"
SNAPS = [270008320, 276004864, 282001408, 288014336, 294010880, 300007424]
FINAL = 300417024
OPPS = {"sp5_50M": "sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard",
        "sp2_100M": "sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard"}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "snapvar.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def wins(path):
    g = json.loads(path.read_text(encoding="utf-8"))["games"]
    return sum(x["result"] == 1 for x in g), len(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="Q0_s5,Q0_s7,Q0_s9")
    a = ap.parse_args()
    runs = a.runs.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"start runs {runs} snaps {SNAPS}")
    fails = 0
    for run in runs:
        for s in SNAPS:
            snap = TRAIN / run / "pool" / f"snap_{s:012d}.npz"
            assert snap.is_file(), snap
            for opp, spec in OPPS.items():
                name = f"{run}.{s}__vs__{opp}"
                ed = OUT / name
                if (ed / "results.json").is_file():
                    continue
                rel = snap.relative_to(REPO).as_posix()
                cmd = [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
                       "--label", f"snapvar-{name}", "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
                       "--L", f"{run}={rel}+guard", "--E", spec, "--n-seeds", "100", "--seed-start", "0",
                       "--workers", "12", "--out-root", str(OUT)]
                log(f"{name}: eval")
                r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0 or not (ed / "results.json").is_file():
                    fails += 1
                    log(f"{name}: FAILED rc {r.returncode}: {(r.stderr or '')[-400:]}")
                    continue
                n_del = 0
                for f in ed.glob("*.npz"):
                    f.unlink()
                    n_del += 1
                w, n = wins(ed / "results.json")
                log(f"{name}: done {w}/{n}, deleted {n_del} npz")
    summ = {}
    for run in runs:
        summ[run] = {}
        for s in SNAPS + [FINAL]:
            row = {}
            for opp in OPPS:
                p = (OUT / f"{run}.{s}__vs__{opp}" / "results.json") if s != FINAL else (TRAIN / "eval" / f"{run}__vs__{opp}" / "results.json")
                if p.is_file():
                    row[opp] = list(wins(p))
            if len(row) == len(OPPS):
                row["S"] = sum(v[0] for v in row.values()) / sum(v[1] for v in row.values())
            summ[run][str(s)] = row
    (OUT / "snapvar_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    log(f"snapvar done, failures={fails}")


if __name__ == "__main__":
    main()
