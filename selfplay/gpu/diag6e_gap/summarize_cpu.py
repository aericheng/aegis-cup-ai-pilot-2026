"""diag6e_gap: summary of CPU trace.py runs under selfplay/out/gpu/diag6e_gap/cpu/<run>/results.json.

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/summarize_cpu.py [run ...]   (default: every run dir)
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding='utf-8', newline='\n')
REPO = Path(__file__).resolve().parents[3]
CPU = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "cpu"


def kind(g):
    if g["result"] == 1:
        return "timeout_win" if g["reason"] == "timeout" else "win_" + g["reason"]
    if g["result"] == -1:
        return "timeout_loss" if g["reason"] == "timeout" else "loss_" + g["reason"]
    return "draw_" + g["reason"]


def summ(run):
    f = CPU / run / "results.json"
    r = json.loads(f.read_text(encoding="utf-8"))
    g = r["games"]
    tl = [x["s_enemy"] - x["s_learner"] for x in g if kind(x) == "timeout_loss"]
    return {"run": run, "L": r["sides"]["L"]["spec"], "E": r["sides"]["E"]["spec"], "n": len(g),
            "errors": len(r.get("errors") or []), "win": sum(x["result"] == 1 for x in g),
            "win_rate": round(sum(x["result"] == 1 for x in g) / max(1, len(g)), 3),
            "kinds": dict(Counter(kind(x) for x in g)),
            "tl_margin_median": float(np.median(tl)) if tl else None,
            "low300_L": sum(x["min_alt_learner_m"] < 300 for x in g),
            "mean_guard_s_L": round(float(np.mean([x["guard_s"] for x in g])), 2)}


def main(runs):
    runs = runs or sorted(p.name for p in CPU.iterdir() if (p / "results.json").exists())
    out = [summ(x) for x in runs]
    (CPU.parent / "cpu_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for o in out:
        print(json.dumps(o))


if __name__ == "__main__":
    main(sys.argv[1:])
