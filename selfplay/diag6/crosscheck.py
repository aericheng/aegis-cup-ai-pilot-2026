"""Check that traced rounds reproduce earlier results of the same (seat, seed): gate JSON rows and/or the rows of an
older trace run (selfplay/out/research/diag/runs/<matchup>/results.json). Read-only.

Same compared fields and tolerance as selfplay/out/research/diag/crosscheck.py; games that the reference does not
contain (seeds beyond the reference's range) are counted as 'not in reference', not as mismatches.

    .venv/Scripts/python.exe -B selfplay/diag6/crosscheck.py RUN_DIR --gate GATE_JSON GATE_OPP_NAME [--old OLD_RUN_DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KEYS = ["result", "reason", "learner_crashed", "enemy_crashed", "length_s", "t_att_learner", "t_att_enemy", "guard_s"]
OLD_ONLY_KEYS = KEYS + ["kill", "killed", "collision", "min_alt_learner_m", "min_alt_enemy_m", "s_learner", "s_enemy",
                        "guard_s_enemy", "final_alt_l", "final_alt_e"]


def compare(mine, ref_idx, keys, label):
    n_in = bad = 0
    lines = []
    for r in mine:
        q = ref_idx.get((r["seat"], r["seed"]))
        if q is None:
            continue
        n_in += 1
        diff = [k for k in keys if (abs(r[k] - q[k]) > 1e-6 if isinstance(q[k], float) else r[k] != q[k])]
        if diff:
            bad += 1
            lines.append(f"MISMATCH {label} {r['seat']} {r['seed']} " + str({k: (r[k], q[k]) for k in diff}))
    return n_in, bad, lines


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gate", nargs=2, metavar=("GATE_JSON", "GATE_OPP_NAME"))
    ap.add_argument("--old", default=None, help="older trace run directory with the same matchup")
    a = ap.parse_args()
    run = Path(a.run)
    mine = json.loads((run / "results.json").read_text(encoding="utf-8"))["games"]
    total_bad = 0
    if a.gate:
        g = json.loads(Path(a.gate[0]).read_text(encoding="utf-8"))["games"]
        idx = {(r["seat"], r["seed"]): r for r in g if r["opponent"] == a.gate[1]}
        n_in, bad, lines = compare(mine, idx, KEYS, "gate")
        print(f"{run.name}: {len(mine)} games, {n_in} also in {Path(a.gate[0]).name}[{a.gate[1]}], "
              f"{len(mine) - n_in} not in reference, mismatches={bad}")
        print("\n".join(lines))
        total_bad += bad
    if a.old:
        o = json.loads((Path(a.old) / "results.json").read_text(encoding="utf-8"))["games"]
        idx = {(r["seat"], r["seed"]): r for r in o}
        n_in, bad, lines = compare(mine, idx, OLD_ONLY_KEYS, "old-trace")
        print(f"{run.name}: {n_in} games also in old trace {Path(a.old).name}, {len(idx) - n_in} old games missing here, mismatches={bad}")
        print("\n".join(lines))
        total_bad += bad
    sys.exit(1 if total_bad else 0)


if __name__ == "__main__":
    main()
