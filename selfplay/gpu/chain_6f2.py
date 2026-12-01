"""6f-F2 (selfplay/gpu/DESIGN-6f.md section 6): train ten new R0/Q0 runs (seeds 10..19, nothing else changed),
check them, then evaluate the last 7 snapshots of each on the CPU arena (S and PT), plus the three scripted
opponents for the final snapshot.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/chain_6f2.py [--dry-run] [--phase train|eval|all] [--summary-only]

Reuses the training / evaluation helpers of chain_6f1.py with its module settings replaced.
Opponents: the two clean-room yardsticks, the ten population-T models and the three scripted opponents only.
Never the holdout population H, never a Korean model.
Writes selfplay/out/gpu/train6f2/ (runs, chain.log) and selfplay/out/gpu/eval6f2/ (evaluations, eval_summary.json)."""
import argparse, hashlib, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chain_6f1 as c

SEEDS = list(range(10, 20))
ALL_SNAPS = [c.DECAY_START] + c.SNAPS + [c.FINAL]          # 270.0M .. 300.4M, the 7 positions of section 3a
c.TRAIN = c.REPO / "selfplay" / "out" / "gpu" / "train6f2"
c.EVAL = c.REPO / "selfplay" / "out" / "gpu" / "eval6f2"
c.SEEDS = SEEDS


def eval_list():
    """(run, snapshot, opponent name, spec, n_seeds); final snapshots first."""
    out = []
    for s in ALL_SNAPS[::-1]:
        table = dict(c.OPPS, **c.SCRIPTED) if s == c.FINAL else c.OPPS
        for opp, (spec, n_seeds) in table.items():
            for seed in SEEDS:
                out.append((f"F2_s{seed}", s, opp, spec, n_seeds))
    return out


c.eval_list = eval_list          # phase_eval() and summary() of chain_6f1 look this name up at call time


def phase_train():
    for seed in SEEDS:
        run = f"F2_s{seed}"
        d = c.TRAIN / run
        if (d / "f2_check.json").exists():
            c.log(f"{run}: already trained and checked, skipped")
            continue
        why, rows = c.run_training(run, c.train_cmd(run, seed, c.TOTAL, None))
        if why:
            c.log(f"{run}: training check FAILED, chain stops: {why}")
            return False
        missing = [s for s in ALL_SNAPS if not (d / "pool" / f"snap_{s:012d}.npz").is_file()]
        if missing:
            c.log(f"{run}: missing snapshots {missing}, chain stops")
            return False
        if any("lr" in r for r in rows):
            c.log(f"{run}: progress rows carry an lr column: the schedule is on, chain stops")
            return False
        info = {"n_rows": len(rows), "num_timesteps_last": rows[-1].get("num_timesteps"),
                "snapshots": [f"snap_{s:012d}.npz" for s in ALL_SNAPS]}
        c.log(f"{run}: {info}")
        (d / "f2_check.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--phase", default="all", choices=["train", "eval", "all"])
    a = ap.parse_args()
    assert c.ENV_CONFIG.is_file(), c.ENV_CONFIG
    for spec, _ in c.OPPS.values():
        assert (c.REPO / spec.split("=", 1)[1].rsplit("+", 1)[0]).is_file(), spec
    if a.summary_only:
        c.summary()
        return
    if a.dry_run:
        print("train  :", " ".join(c.train_cmd("F2_s10", 10, c.TOTAL, None)[2:]))
        ev = eval_list()
        print(f"eval   : {len(ev)} evaluations; first {ev[0][:3]}, last {ev[-1][:3]}")
        print("out    :", c.TRAIN, "|", c.EVAL)
        print("sha256 of env config:", hashlib.sha256(c.ENV_CONFIG.read_bytes()).hexdigest()[:16])
        return
    c.log(f"chain_6f2 start, phase {a.phase}")
    if a.phase in ("train", "all") and not phase_train():
        c.log("chain stops after train")
        sys.exit(1)
    if a.phase in ("eval", "all"):
        ok = c.phase_eval()
        c.log(f"chain_6f2 done, eval ok={ok}")
        sys.exit(0 if ok else 1)
    c.log("chain_6f2 phase done")


if __name__ == "__main__":
    main()
