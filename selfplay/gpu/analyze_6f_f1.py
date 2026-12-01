"""6f-F1 analysis, following selfplay/gpu/DESIGN-6f.md section 5.4 (reading fixed before any F1 evaluation existed).
usage (repo root):
  .venv/Scripts/python.exe -I selfplay/gpu/analyze_6f_f1.py <eval6f/snapeval_summary.json> <eval6f1/eval_summary.json> <out_dir>
A = Q0_s5..9 (constant lr, from F0). B = F1_s5..9 (lr decayed to zero over the last ~30M samples).
B's 270.0M snapshot is bit-identical to A's (checked by chain_6f1.py), so A's results are used for it.
Pure standard library. Rates in percentage points; SD is sample SD. Writes <out_dir>/f1_analysis.json."""
import json, math, pathlib, sys

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
SEEDS = [5, 6, 7, 8, 9]
SNAPS = [270008320, 276004864, 282001408, 288014336, 294010880, 300007424, 300417024]
FINAL = 300417024
SCRIPTED = ["straight", "a150", "dive_low"]
EXPECT = {"S": 400, "PT": 1000}


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    a_sum = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    b_sum = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(sys.argv[3])
    A, B = {}, {}
    for seed in SEEDS:
        for s in SNAPS:
            for ruler in ("S", "PT"):
                w, n = a_sum[f"Q0_s{seed}"][str(s)][ruler]
                assert n == EXPECT[ruler]
                A[ruler, seed, s] = 100.0 * w / n
                if s == SNAPS[0]:
                    B[ruler, seed, s] = A[ruler, seed, s]          # identical snapshot
                else:
                    w, n = b_sum[f"F1_s{seed}"][str(s)][ruler]
                    assert n == EXPECT[ruler], (ruler, seed, s, n)
                    B[ruler, seed, s] = 100.0 * w / n
    health = {}
    for seed in SEEDS:
        row = b_sum[f"F1_s{seed}"][str(FINAL)]
        health[seed] = {}
        for g in SCRIPTED:
            w, n = row[g]
            assert n == 200, (seed, g, n)
            health[seed][g] = 100.0 * w / n
    per = {}
    for seed in SEEDS:
        a_pt7 = mean([A["PT", seed, s] for s in SNAPS])
        a_s7 = mean([A["S", seed, s] for s in SNAPS])
        b_pt7 = mean([B["PT", seed, s] for s in SNAPS])
        b_s7 = mean([B["S", seed, s] for s in SNAPS])
        last3 = SNAPS[-3:]
        per[seed] = {
            "B_final_PT": B["PT", seed, FINAL], "A_mean7_PT": a_pt7, "D": B["PT", seed, FINAL] - a_pt7,
            "B_final_S": B["S", seed, FINAL], "A_mean7_S": a_s7, "D_S": B["S", seed, FINAL] - a_s7,
            "A_final_PT": A["PT", seed, FINAL], "B_final_minus_A_final_PT": B["PT", seed, FINAL] - A["PT", seed, FINAL],
            "B_mean7_PT": b_pt7, "mean7_diff_PT": b_pt7 - a_pt7, "B_mean7_S": b_s7, "mean7_diff_S": b_s7 - a_s7,
            "B_last3_range_PT": max(B["PT", seed, s] for s in last3) - min(B["PT", seed, s] for s in last3),
            "A_last3_range_PT": max(A["PT", seed, s] for s in last3) - min(A["PT", seed, s] for s in last3),
            "B_PT_by_snapshot": [B["PT", seed, s] for s in SNAPS], "B_S_by_snapshot": [B["S", seed, s] for s in SNAPS],
            "health": health[seed], "healthy": all(v >= 90.0 for v in health[seed].values()),
        }
    D = [per[s]["D"] for s in SEEDS]
    DS = [per[s]["D_S"] for s in SEEDS]
    c1 = sum(d > 0 for d in D) >= 4 and mean(D) >= 3.0
    c2 = all(per[s]["healthy"] for s in SEEDS)
    c3 = mean(DS) >= -3.0
    reading = "甲" if (c1 and c2 and c3) else "乙"
    res = {"per_seed": {str(s): {k: (round(v, 3) if isinstance(v, float) else v) for k, v in per[s].items()}
                        for s in SEEDS},
           "n_D_positive": sum(d > 0 for d in D), "mean_D": round(mean(D), 3), "sd_D": round(sd(D), 3),
           "mean_D_S": round(mean(DS), 3), "cond1_PT": c1, "cond2_healthy": c2, "cond3_S": c3, "reading": reading,
           "mean_B_final_minus_A_final_PT": round(mean([per[s]["B_final_minus_A_final_PT"] for s in SEEDS]), 3),
           "mean_mean7_diff_PT": round(mean([per[s]["mean7_diff_PT"] for s in SEEDS]), 3),
           "mean_mean7_diff_S": round(mean([per[s]["mean7_diff_S"] for s in SEEDS]), 3),
           "sd_B_final_PT_across_seeds": round(sd([B["PT", s, FINAL] for s in SEEDS]), 3),
           "sd_A_final_PT_across_seeds": round(sd([A["PT", s, FINAL] for s in SEEDS]), 3)}
    for seed in SEEDS:
        p = per[seed]
        print(f"s{seed}: B PT by snapshot " + " ".join(f"{x:5.1f}" for x in p["B_PT_by_snapshot"]))
        print(f"     B S  by snapshot " + " ".join(f"{x:6.2f}" for x in p["B_S_by_snapshot"]))
        print(f"     D {p['D']:+.2f} (B final PT {p['B_final_PT']:.1f} vs A mean7 {p['A_mean7_PT']:.2f}); "
              f"D_S {p['D_S']:+.2f}; B-A final PT {p['B_final_minus_A_final_PT']:+.1f}; "
              f"last3 range PT B {p['B_last3_range_PT']:.1f} / A {p['A_last3_range_PT']:.1f}; "
              f"health {p['health']} healthy={p['healthy']}")
    print(f"D>0: {res['n_D_positive']}/5, mean D {res['mean_D']:+.3f} (sd {res['sd_D']}), mean D_S {res['mean_D_S']:+.3f}")
    print(f"cond1 {c1}, cond2 {c2}, cond3 {c3} -> reading {reading}")
    print(f"mean(B final - A final) PT {res['mean_B_final_minus_A_final_PT']:+.3f}; "
          f"mean7 diff PT {res['mean_mean7_diff_PT']:+.3f}, S {res['mean_mean7_diff_S']:+.3f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "f1_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8",
                                              newline="\n")


if __name__ == "__main__":
    main()
