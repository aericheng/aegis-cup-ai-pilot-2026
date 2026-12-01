"""6f delivery evaluation (selfplay/gpu/DESIGN-6f.md section 7): the delivery candidate F2_s18 (final snapshot,
+guard) once against the holdout population H (8 models x 100 games) and once against korea_gylee20k_rg (400 games).
Report only: no threshold, enters no rule. 46k is never used.

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/deliver_6f.py [--dry-run]

Reuses the evaluation loop of chain_6f1.py. Writes selfplay/out/gpu/eval6f_deliver/ (evaluations,
eval_summary.json, deliver_summary.json); log lines go to selfplay/out/gpu/train6f2/chain.log.

Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chain_6f1 as c

RUN = "F2_s18"
POP_H = ["R0_s3", "R1_s3", "R2_s3", "R3_s3", "R0_s4", "R1_s4", "R2_s4", "R3_s4"]
H_OPPS = {m: (f"{m}=selfplay/out/gpu/train6d2/{m}/pool/snap_000300417024.npz+guard", 50) for m in POP_H}
K_OPPS = {"korea_gylee20k_rg": ("korea_gylee20k_rg", 200)}
c.TRAIN = c.REPO / "selfplay" / "out" / "gpu" / "train6f2"
c.EVAL = c.REPO / "selfplay" / "out" / "gpu" / "eval6f_deliver"


def eval_list():
    return [(RUN, c.FINAL, opp, spec, n) for opp, (spec, n) in dict(H_OPPS, **K_OPPS).items()]


c.eval_list = eval_list


def main():
    for spec, _ in H_OPPS.values():
        assert (c.REPO / spec.split("=", 1)[1].rsplit("+", 1)[0]).is_file(), spec
    assert (c.TRAIN / RUN / "pool" / f"snap_{c.FINAL:012d}.npz").is_file()
    if "--dry-run" in sys.argv:
        for e in eval_list():
            print(e)
        return
    c.log("deliver_6f start")
    ok = c.phase_eval()
    row = json.loads((c.EVAL / "eval_summary.json").read_text(encoding="utf-8")).get(RUN, {}).get(str(c.FINAL), {})
    out = {"run": RUN, "snapshot": c.FINAL, "per_opponent": row}
    if all(m in row for m in POP_H):
        out["H"] = [sum(row[m][0] for m in POP_H), sum(row[m][1] for m in POP_H)]
    (c.EVAL / "deliver_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    c.log(f"deliver_6f done, eval ok={ok}: {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
