"""6f-F1 (selfplay/gpu/DESIGN-6f.md section 5): train the five F1 runs (R0/Q0 settings + learning rate decayed
linearly to zero over the last ~30M samples), check them, then evaluate their last 7 snapshots on the CPU arena.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/chain_6f1.py [--dry-run] [--phase regress|train|eval|all] [--summary-only]

Phases
  regress  one short run with the schedule OFF (seed 5, 12M samples); its snapshots must equal Q0_s5's array for array.
           This shows the code change is inert when the option is off.
  train    F1_s5..F1_s9, one after another. Each must pass the training check, and its snap_000270008320.npz must
           equal the same-seed Q0 snapshot array for array (the schedule has not started yet at that point).
           Any mismatch stops the chain before any evaluation.
  eval     S (2 x 200 games) and PT (10 x 100 games) for snapshots 276.0M..300.4M of each F1 run, plus the three
           scripted opponents (200 games each) for the final snapshot. Final snapshots first. The 270.0M snapshot is
           identical to Q0's, so Q0's results are reused by the analysis. A failed evaluation is moved to
           _failed_partial/ and retried once at the end.
Opponents: the two clean-room yardsticks, the ten population-T models and the three scripted opponents only.
Never the holdout population H, never a Korean model.
Writes selfplay/out/gpu/train6f/ (runs, chain.log) and selfplay/out/gpu/eval6f1/ (evaluations, eval_summary.json)."""
import argparse, hashlib, json, math, pathlib, shutil, subprocess, sys, time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
REPO = pathlib.Path(__file__).resolve().parents[2]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
TRAIN6E = REPO / "selfplay" / "out" / "gpu" / "train6e"
TRAIN = REPO / "selfplay" / "out" / "gpu" / "train6f"
EVAL = REPO / "selfplay" / "out" / "gpu" / "eval6f1"
ENV_CONFIG = TRAIN6E / "configs" / "Q0.json"
SEEDS = [5, 6, 7, 8, 9]
TOTAL = 300_000_000
N_GAMES, N_STEPS = 16384, 32
DECAY_START = 270008320
SNAPS = [276004864, 282001408, 288014336, 294010880, 300007424]
FINAL = 300417024
REG_TOTAL = 12_000_000
POP_T = ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]
S_OPPS = {"sp5_50M": ("sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard", 100),
          "sp2_100M": ("sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard", 100)}
T_OPPS = {m: (f"{m}=selfplay/out/gpu/train6d2/{m}/pool/snap_000300417024.npz+guard", 50) for m in POP_T}
SCRIPTED = {g: (g, 100) for g in ("straight", "a150", "dive_low")}
OPPS = dict(S_OPPS, **T_OPPS)
MIN_FREE_GB = 6.0
INVALID_FRAC_MAX = 0.001


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    TRAIN.mkdir(parents=True, exist_ok=True)
    with open(TRAIN / "chain.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def same_arrays(p, q):
    """True when two .npz files hold the same keys and bit-identical arrays (zip timestamps are ignored)."""
    with np.load(p, allow_pickle=False) as a, np.load(q, allow_pickle=False) as b:
        if sorted(a.files) != sorted(b.files):
            return False
        return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()
                   for k in a.files)


def train_cmd(run, seed, total, decay_start):
    cmd = [PY, "-B", "selfplay/gpu/train_gpu.py", "--run", run, "--out-root", str(TRAIN), "--seed", str(seed),
           "--total-samples", str(total), "--n-games", str(N_GAMES), "--n-steps", str(N_STEPS),
           "--batch-size", "65536", "--n-epochs", "4", "--snapshot-every", "6000000", "--save-every", "30000000",
           "--max-hours", "3.0", "--desync-steps", "3000", "--env-config", str(ENV_CONFIG)]
    if decay_start is not None:
        cmd += ["--lr-decay-start", str(decay_start)]
    return cmd


def train_check(d, rc):
    """Same checks as chain_6e.train_check."""
    why = []
    st = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").exists() else None
    pp = d / "progress.jsonl"
    rows = [json.loads(x) for x in pp.read_text(encoding="utf-8").splitlines()] if pp.exists() else []
    if rc != 0:
        why.append(f"exit code {rc}")
    if not st or st.get("state") != "done":
        why.append(f"state {st and st.get('state')}")
    if not (d / "checkpoints" / "final.pt").exists():
        why.append("no final.pt")
    nonfinite = sum(1 for r in rows for k, v in r.items() if k.startswith("train/") and isinstance(v, float)
                    and not math.isfinite(v))
    if nonfinite:
        why.append(f"{nonfinite} non-finite train/* values")
    if rows:
        ended = sum(r["ep"]["episodes"] for r in rows)
        if rows[-1]["n_invalid_total"] > INVALID_FRAC_MAX * ended:
            why.append(f"n_invalid_total {rows[-1]['n_invalid_total']} > {INVALID_FRAC_MAX} x {ended}")
        if rows[-1].get("n_forced_total") != N_GAMES:
            why.append(f"n_forced_total {rows[-1].get('n_forced_total')} != {N_GAMES}")
    else:
        why.append("no progress rows")
    return why, rows


def run_training(run, cmd):
    d = TRAIN / run
    if d.exists():
        raise SystemExit(f"{d} already exists; refusing to overwrite (move it away first)")
    (TRAIN / "_launch").mkdir(parents=True, exist_ok=True)
    log(f"{run}: train: {' '.join(cmd[2:])}")
    t0 = time.time()
    with open(TRAIN / "_launch" / f"{run}.stdout.log", "w", encoding="utf-8", newline="\n") as fo:
        rc = subprocess.run(cmd, cwd=str(REPO), stdout=fo, stderr=subprocess.STDOUT).returncode
    why, rows = train_check(d, rc)
    log(f"{run}: training ended rc {rc} wall {(time.time() - t0) / 60:.1f} min, check {'ok' if not why else why}")
    return why, rows


def phase_regress():
    run = "REG_s5"
    if (TRAIN / run / "regress_ok.json").exists():
        log("regress: already passed, skipped")
        return True
    cmd = train_cmd(run, 5, REG_TOTAL, None)
    why, _ = run_training(run, cmd)
    # n_forced_total etc. are checks for a full-length run; here only the run itself must have finished
    hard = [w for w in why if w.startswith(("exit code", "state", "no final.pt", "no progress"))]
    if hard:
        log(f"regress: FAILED to finish: {hard}")
        return False
    snaps = sorted(p.name for p in (TRAIN / run / "pool").glob("snap_*.npz"))
    ref = TRAIN6E / "Q0_s5" / "pool"
    common = [s for s in snaps if (ref / s).is_file()]
    ok = {s: same_arrays(TRAIN / run / "pool" / s, ref / s) for s in common}
    log(f"regress: snapshots {snaps}; compared with Q0_s5: {ok}")
    passed = len([s for s in common if s != "snap_000000000000.npz"]) >= 1 and all(ok.values())
    if passed:
        (TRAIN / run / "regress_ok.json").write_text(json.dumps(ok, indent=1), encoding="utf-8", newline="\n")
    log(f"regress: {'PASS' if passed else 'FAIL'}")
    return passed


def phase_train():
    for seed in SEEDS:
        run = f"F1_s{seed}"
        d = TRAIN / run
        if (d / "f1_check.json").exists():
            log(f"{run}: already trained and checked, skipped")
            continue
        why, rows = run_training(run, train_cmd(run, seed, TOTAL, DECAY_START))
        if why:
            log(f"{run}: training check FAILED, chain stops: {why}")
            return False
        need = [f"snap_{s:012d}.npz" for s in [DECAY_START] + SNAPS + [FINAL]]
        missing = [n for n in need if not (d / "pool" / n).is_file()]
        if missing:
            log(f"{run}: missing snapshots {missing}, chain stops")
            return False
        name270 = f"snap_{DECAY_START:012d}.npz"
        same270 = same_arrays(d / "pool" / name270, TRAIN6E / f"Q0_s{seed}" / "pool" / name270)
        namefin = f"snap_{FINAL:012d}.npz"
        samefin = same_arrays(d / "pool" / namefin, TRAIN6E / f"Q0_s{seed}" / "pool" / namefin)
        lrs = [r.get("lr") for r in rows]
        info = {"same_as_Q0_at_270M": same270, "same_as_Q0_at_final": samefin, "n_rows": len(rows),
                "lr_first": lrs[0], "lr_last": lrs[-1], "lr_min": min(lrs), "lr_max": max(lrs)}
        log(f"{run}: {info}")
        if not same270:
            log(f"{run}: 270.0M snapshot differs from Q0_s{seed}: the change touched the common part, chain stops")
            return False
        if samefin:
            log(f"{run}: final snapshot equals Q0's: the schedule had no effect, chain stops")
            return False
        (d / "f1_check.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    return True


def eval_list():
    """(run, snapshot, opponent name, spec, n_seeds); final snapshots first."""
    out = []
    for s in [FINAL] + SNAPS[::-1]:
        table = dict(OPPS, **SCRIPTED) if s == FINAL else OPPS
        for opp, (spec, n_seeds) in table.items():
            for seed in SEEDS:
                out.append((f"F1_s{seed}", s, opp, spec, n_seeds))
    return out


def complete(ed, n_seeds):
    p = ed / "results.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if len(d["games"]) != 2 * n_seeds or d.get("errors"):
        return None
    return sum(x["result"] == 1 for x in d["games"]), len(d["games"])


def summary():
    summ = {}
    for run, s, opp, _, n_seeds in eval_list():
        c = complete(EVAL / f"{run}.{s}__vs__{opp}", n_seeds)
        if c is not None:
            summ.setdefault(run, {}).setdefault(str(s), {})[opp] = list(c)
    for run in summ:
        for row in summ[run].values():
            for key, group in (("S", S_OPPS), ("PT", T_OPPS)):
                if all(o in row for o in group):
                    row[key] = [sum(row[o][0] for o in group), sum(row[o][1] for o in group)]
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "eval_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8",
                                            newline="\n")


def phase_eval():
    EVAL.mkdir(parents=True, exist_ok=True)
    pending = [e for e in eval_list() if complete(EVAL / f"{e[0]}.{e[1]}__vs__{e[2]}", e[4]) is None]
    log(f"eval: {len(pending)} evaluations to run")
    for attempt in (1, 2):
        failed = []
        for run, s, opp, spec, n_seeds in pending:
            free = shutil.disk_usage(str(EVAL)).free / 2 ** 30
            if free < MIN_FREE_GB:
                log(f"eval: stop, only {free:.1f} GB free")
                summary()
                return False
            snap = TRAIN / run / "pool" / f"snap_{s:012d}.npz"
            assert snap.is_file(), snap
            name = f"{run}.{s}__vs__{opp}"
            ed = EVAL / name
            if ed.exists():                      # leftovers of an interrupted evaluation
                aside = EVAL / "_failed_partial"
                aside.mkdir(exist_ok=True)
                ed.rename(aside / f"{name}.{time.strftime('%Y%m%dT%H%M%S')}.stale")
            cmd = [PY, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
                   "--label", f"6f1-{name}", "--", PY, "-B", "selfplay/diag6/trace.py", "--run", name,
                   "--L", f"{run}={snap.relative_to(REPO).as_posix()}+guard", "--E", spec,
                   "--n-seeds", str(n_seeds), "--seed-start", "0", "--workers", "12", "--out-root", str(EVAL)]
            log(f"{name}: eval (attempt {attempt})")
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
            c = complete(ed, n_seeds)
            if r.returncode != 0 or c is None:
                if ed.exists():
                    aside = EVAL / "_failed_partial"
                    aside.mkdir(exist_ok=True)
                    ed.rename(aside / f"{name}.{time.strftime('%Y%m%dT%H%M%S')}")
                failed.append((run, s, opp, spec, n_seeds))
                log(f"{name}: FAILED rc {r.returncode}: {(r.stderr or '')[-400:]}")
                continue
            n_del = 0
            for f in ed.glob("*.npz"):
                f.unlink()
                n_del += 1
            log(f"{name}: done {c[0]}/{c[1]}, deleted {n_del} npz")
        pending = failed
        if not pending:
            break
    summary()
    log(f"eval done, failures={len(pending)}")
    return not pending


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--phase", default="all", choices=["regress", "train", "eval", "all"])
    a = ap.parse_args()
    assert ENV_CONFIG.is_file(), ENV_CONFIG
    for spec, _ in OPPS.values():
        assert (REPO / spec.split("=", 1)[1].rsplit("+", 1)[0]).is_file(), spec
    if a.summary_only:
        summary()
        return
    if a.dry_run:
        print("regress:", " ".join(train_cmd("REG_s5", 5, REG_TOTAL, None)[2:]))
        print("train  :", " ".join(train_cmd("F1_s5", 5, TOTAL, DECAY_START)[2:]))
        ev = eval_list()
        print(f"eval   : {len(ev)} evaluations; first {ev[0][:3]}, last {ev[-1][:3]}")
        print("sha256 of env config:", hashlib.sha256(ENV_CONFIG.read_bytes()).hexdigest()[:16])
        return
    log(f"chain_6f1 start, phase {a.phase}")
    if a.phase in ("regress", "all") and not phase_regress():
        log("chain stops after regress")
        sys.exit(1)
    if a.phase in ("train", "all") and not phase_train():
        log("chain stops after train")
        sys.exit(1)
    if a.phase in ("eval", "all"):
        ok = phase_eval()
        log(f"chain_6f1 done, eval ok={ok}")
        sys.exit(0 if ok else 1)
    log("chain_6f1 phase done")


if __name__ == "__main__":
    main()
