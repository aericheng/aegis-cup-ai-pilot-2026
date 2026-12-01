"""6e E0 (DESIGN-6e.md section 3): round robin between the 20 final snapshots of the 6d-2 runs, CPU arena only.

usage (from the repo root):
  python -B selfplay/gpu/xplay_6e.py run [--out-root DIR] [--n-seeds 50] [--only A,B,...] [--wait-for-log FILE TEXT]
  python -B selfplay/gpu/xplay_6e.py summary [--out-root DIR]

run:     for every unordered pair (A, B) plays selfplay/diag6/trace.py --L A --E B (n_seeds x 2 seats, host_1008, both with
         the ground guard) under tools/safe_run.py, checks results.json, deletes the per-game npz. Resumable: a pair with
         a complete results.json is skipped. Only the clean-room GPU runs take part; no other opponent is ever loaded.
summary: writes xplay_summary.json (win matrix, per-model score Q, how games end) from the results.json files.
"""
import argparse, itertools, json, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
BASE = REPO / "selfplay" / "out" / "gpu" / "train6d2"
SNAP = "snap_000300417024.npz"
RUNS = [f"{a}_s{s}" for a in ("R0", "R1", "R2", "R3") for s in range(5)]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def spec(run):
    return f"{run}=selfplay/out/gpu/train6d2/{run}/pool/{SNAP}+guard"


def load_ok(d: Path, a, b, n_games):
    f = d / "results.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text(encoding="utf-8"))
    g = r.get("games", [])
    if len(g) != n_games or r.get("errors"):
        return None
    if r.get("opening") != "host_1008" or any(x["left"] != a or x["opponent"] != b for x in g):
        return None
    return r


def cmd_run(a):
    out = Path(a.out_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logf = out.parent / "xplay.log" if out.name == "runs" else out / "xplay.log"

    def log(m):
        with open(logf, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{now()} {m}\n")

    if a.wait_for_log:
        p, text = Path(a.wait_for_log[0]), a.wait_for_log[1]
        log(f"waiting for '{text}' in {p}")
        t_wait = time.time()
        while not (p.exists() and text in p.read_text(encoding="utf-8", errors="replace")):
            if time.time() - t_wait > 6 * 3600:
                log("halt: waited 6 h, the text never appeared")
                return 3
            time.sleep(30)
    runs = [r for r in RUNS if not a.only or r in a.only.split(",")]
    for r in runs:
        if not (BASE / r / "pool" / SNAP).exists():
            log(f"MISSING snapshot {r}")
            return 2
    pairs = list(itertools.combinations(runs, 2))
    n_games = a.n_seeds * 2
    log(f"start: {len(runs)} models, {len(pairs)} pairs, {n_games} games each, out {out}")
    fail = streak = 0
    for i, (x, y) in enumerate(pairs, 1):
        name = f"{x}__vs__{y}"
        d = out / name
        if load_ok(d, x, y, n_games) is not None:
            continue
        if d.exists():
            d.rename(out / f"{name}.partial_{time.strftime('%H%M%S')}")
        t0 = time.time()
        c = [PY, "-B", "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000", "--label", "xplay_" + name,
             "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name, "--L", spec(x), "--E", spec(y),
             "--n-seeds", str(a.n_seeds), "--seed-start", "0", "--workers", "12", "--out-root", str(out)]
        r = subprocess.run(c, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        res = load_ok(d, x, y, n_games)
        n_del = 0
        if d.exists():
            for f in d.glob("*.npz"):
                f.unlink()
                n_del += 1
        if r.returncode != 0 or res is None:
            fail += 1
            streak += 1
            log(f"FAILED {i}/{len(pairs)} {name} exit {r.returncode}: {(r.stderr or '')[-300:]!r}")
            if streak >= 3:
                log("halt: 3 failures in a row")
                return 1
            continue
        streak = 0
        w = sum(g["result"] == 1 for g in res["games"])
        log(f"done {i}/{len(pairs)} {name} {w}-{n_games - w} in {time.time() - t0:.0f}s, deleted {n_del} npz")
    log(f"xplay done, failures={fail}")
    return 1 if fail else 0


def cmd_summary(a):
    out = Path(a.out_root).resolve()
    models = {r: dict(g=0, w=0, kills=0, killed=0, crash=0, opp_crash_win=0, timeout_win=0, timeout_loss=0, coll=0, low300=0) for r in RUNS}
    mat = {r: {} for r in RUNS}
    missing = []
    for x, y in itertools.combinations(RUNS, 2):
        ok = load_ok(out / f"{x}__vs__{y}", x, y, a.n_seeds * 2)   # same completeness check as the run loop
        if ok is None:
            missing.append(f"{x}__vs__{y}")
            continue
        g = ok["games"]
        wx = sum(q["result"] == 1 for q in g)
        wy = sum(q["result"] == -1 for q in g)
        mat[x][y] = dict(w=wx, l=wy, n=len(g))
        mat[y][x] = dict(w=wy, l=wx, n=len(g))
        for q in g:
            mx, my = models[x], models[y]
            mx["g"] += 1
            my["g"] += 1
            mx["w"] += q["result"] == 1
            my["w"] += q["result"] == -1
            coll = bool(q.get("collision"))
            mx["coll"] += coll
            my["coll"] += coll
            mx["kills"] += bool(q.get("kill"))
            my["killed"] += bool(q.get("kill"))
            mx["killed"] += bool(q.get("killed"))
            my["kills"] += bool(q.get("killed"))
            lc, ec = bool(q.get("learner_crashed")) and not coll, bool(q.get("enemy_crashed")) and not coll
            mx["crash"] += lc
            my["crash"] += ec
            mx["opp_crash_win"] += ec and q["result"] == 1
            my["opp_crash_win"] += lc and q["result"] == -1
            if q.get("reason") == "timeout":
                mx["timeout_win"] += q["result"] == 1
                mx["timeout_loss"] += q["result"] == -1
                my["timeout_win"] += q["result"] == -1
                my["timeout_loss"] += q["result"] == 1
            if q.get("min_alt_learner_m") is not None:
                mx["low300"] += q["min_alt_learner_m"] < 300
            if q.get("min_alt_enemy_m") is not None:
                my["low300"] += q["min_alt_enemy_m"] < 300
    for r, m in models.items():
        opp = [v["w"] / v["n"] for v in mat[r].values()]
        m["Q"] = sum(opp) / len(opp) if opp else None
        m["n_opponents"] = len(opp)
    res = dict(generated=now(), out_root=str(out), n_pairs_expected=190, n_pairs_found=190 - len(missing), missing_or_incomplete=missing,
               note="low300 = games in which the model went below 300 m", models=models, matrix=mat)
    (out.parent / "xplay_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print("pairs found", res["n_pairs_found"], "missing", len(missing))
    for r, m in sorted(models.items(), key=lambda kv: -(kv[1]["Q"] or 0)):
        if m["g"]:
            print(f"{r}  Q {100 * m['Q']:5.1f}%  games {m['g']}  kills {m['kills']}  killed {m['killed']}  self-crash {m['crash']}  "
                  f"opp-crash wins {m['opp_crash_win']}  timeout W/L {m['timeout_win']}/{m['timeout_loss']}  collisions {m['coll']}")
    return 0


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summary"])
    ap.add_argument("--out-root", default=str(BASE / "xplay" / "runs"))
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--only", default="")
    ap.add_argument("--wait-for-log", nargs=2, default=None)
    a = ap.parse_args()
    return cmd_run(a) if a.mode == "run" else cmd_summary(a)


if __name__ == "__main__":
    raise SystemExit(main())
