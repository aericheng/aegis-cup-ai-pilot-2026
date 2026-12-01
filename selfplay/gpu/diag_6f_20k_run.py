"""6f section 9 (selfplay/gpu/DESIGN-6f.md): re-fly F2_s18 (final snapshot, +guard) against korea_gylee20k_rg
(400 games, same seeds as the delivery evaluation) and against the two S opponents (200 games each), keeping the
per-game trajectory npz files. CPU only. Output: selfplay/out/gpu/diag6f_20k/.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/diag_6f_20k_run.py
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json, pathlib, subprocess, sys, time

REPO = pathlib.Path(__file__).resolve().parents[2]
PY = sys.executable
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6f_20k"
L_SPEC = "F2_s18=selfplay/out/gpu/train6f2/F2_s18/pool/snap_000300417024.npz+guard"
JOBS = [
    ("korea_gylee20k_rg", "korea_gylee20k_rg", 200),
    ("sp5_50M", "sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard", 100),
    ("sp2_100M", None, 100),  # spec filled from an existing run_args.json below
]


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def s_spec(opp):
    """Take the exact opponent spec that the F2 evaluation used (from its run_args.json)."""
    p = REPO / "selfplay" / "out" / "gpu" / "eval6f2" / ("F2_s18.300417024__vs__%s" % opp) / "run_args.json"
    return json.loads(p.read_text(encoding="utf-8"))["E"]["spec"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for opp, spec, n_seeds in JOBS:
        if opp != "korea_gylee20k_rg":
            spec = s_spec(opp)
        name = "F2_s18.300417024__vs__%s" % opp
        ed = OUT / name
        if (ed / "results.json").is_file():
            js = json.loads((ed / "results.json").read_text(encoding="utf-8"))
            if len(js.get("games", [])) == 2 * n_seeds and not js.get("errors"):
                log("%s: already complete, skip" % name)
                continue
        cmd = [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
               "--label", "6f9-%s" % opp, "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
               "--L", L_SPEC, "--E", spec, "--n-seeds", str(n_seeds), "--seed-start", "0",
               "--workers", "12", "--out-root", str(OUT)]
        log("%s: start (spec %s)" % (name, spec))
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        n_games, errs = -1, None
        if (ed / "results.json").is_file():
            js = json.loads((ed / "results.json").read_text(encoding="utf-8"))
            n_games, errs = len(js.get("games", [])), js.get("errors")
        n_npz = len(list(ed.glob("*.npz"))) if ed.is_dir() else 0
        good = r.returncode == 0 and n_games == 2 * n_seeds and not errs and n_npz == 2 * n_seeds
        ok = ok and good
        log("%s: rc %d games %d npz %d errors %s wall %.1f min -> %s" % (
            name, r.returncode, n_games, n_npz, bool(errs), (time.time() - t0) / 60, "ok" if good else "FAILED"))
        if not good:
            log("tail: " + (r.stdout or "")[-1500:].replace("\n", " | "))
    log("ALL DONE ok=%s" % ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
