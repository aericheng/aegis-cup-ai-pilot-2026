"""diag6e_gap: per-game agreement of a GPU run (gpu_duel.py, --pool gate) with the existing CPU eval
(selfplay/out/gpu/train6e/eval/Q1_s8__vs__<member>/results.json), matched on (member, gate seed index, seat).

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/compare_cpu_gpu.py deployA_A_gate_all
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', newline='\n')
REPO = Path(__file__).resolve().parents[3]
GPU = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "gpu"
EVAL = REPO / "selfplay" / "out" / "gpu" / "train6e" / "eval"


def main(tag):
    g = json.loads((GPU / f"{tag}.json").read_text(encoding="utf-8"))
    assert g["pool"] == "gate"
    cpu = {}
    for m in g["members"]:
        r = json.loads((EVAL / f"Q1_s8__vs__{m}" / "results.json").read_text(encoding="utf-8"))
        seeds = r["seeds"]
        for x in r["games"]:
            cpu[(m, seeds.index(x["seed"]), 0 if x["seat"] == "a" else 1)] = x
    same_res = same_reason = n = 0
    conf = Counter()
    dlen = []
    for x in g["games"]:
        c = cpu.get((x["member"], x["seed_k"], x["seat_L"]))
        if c is None:
            continue
        n += 1
        same_res += c["result"] == x["result"]
        same_reason += c["reason"] == x["reason"]
        conf[(c["result"], x["result"])] += 1
        dlen.append(abs(c["length_s"] - x["length_s"]))
    dlen.sort()
    out = {"tag": tag, "matched": n, "same_result": same_res, "same_reason": same_reason,
           "confusion_cpu_gpu": {f"{k[0]}->{k[1]}": v for k, v in sorted(conf.items())},
           "len_absdiff_median_s": dlen[len(dlen) // 2] if dlen else None,
           "len_exact_lt_0.1s": sum(d < 0.1 for d in dlen)}
    (GPU / f"{tag}__vs_cpu.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
