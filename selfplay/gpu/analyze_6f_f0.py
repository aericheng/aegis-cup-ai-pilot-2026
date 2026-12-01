"""6f-F0 analysis, following selfplay/gpu/DESIGN-6f.md section 3 (reading fixed before F0 finished).
usage: python -I analyze_6f_f0.py <snapeval_summary.json> <out_dir> [--allow-partial]
Pure standard library. Writes <out_dir>/f0_analysis.json and prints a text report.
Conventions: rates in percentage points; standard deviations are sample SD (ddof=1)."""
import json, math, pathlib, sys

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
RUNS = ["Q0_s5", "Q0_s6", "Q0_s7", "Q0_s8", "Q0_s9"]
SNAPS = [270008320, 276004864, 282001408, 288014336, 294010880, 300007424, 300417024]
FINAL = 300417024


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def mean(xs):
    return sum(xs) / len(xs)


def ranks(xs):
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def main():
    src, out_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    partial = "--allow-partial" in sys.argv
    summ = json.loads(src.read_text(encoding="utf-8"))
    rate, cnt, missing = {}, {}, []
    for ruler in ("S", "PT"):
        expect_n = 400 if ruler == "S" else 1000
        for run in RUNS:
            for s in SNAPS:
                row = summ.get(run, {}).get(str(s), {})
                if ruler not in row:
                    missing.append((ruler, run, s))
                    continue
                w, n = row[ruler]
                assert n == expect_n, (ruler, run, s, n)
                rate[ruler, run, s] = 100.0 * w / n
                cnt[ruler, run, s] = [w, n]
    if missing and not partial:
        print(f"INCOMPLETE: {len(missing)} of 70 cells missing, first {missing[:3]}")
        sys.exit(2)
    res = {"missing_cells": len(missing), "q1": {}, "q2": None}
    print(f"cells present {70 - len(missing)}/70")
    # Question 1: noise of the score (descriptive only)
    for ruler in ("S", "PT"):
        full = [run for run in RUNS if all((ruler, run, s) in rate for s in SNAPS)]
        if len(full) < 2:
            print(f"[{ruler}] fewer than 2 complete runs, skipped")
            continue
        within = {run: sd([rate[ruler, run, s] for s in SNAPS]) for run in full}
        means = {run: mean([rate[ruler, run, s] for s in SNAPS]) for run in full}
        spread = {run: max(rate[ruler, run, s] for s in SNAPS) - min(rate[ruler, run, s] for s in SNAPS) for run in full}
        q = {"runs": full,
             "table": {run: {str(s): round(rate[ruler, run, s], 2) for s in SNAPS} for run in full},
             "within_sd_per_run": {r: round(v, 3) for r, v in within.items()},
             "within_range_per_run": {r: round(v, 2) for r, v in spread.items()},
             "within_sd_pooled": round(math.sqrt(mean([v * v for v in within.values()])), 3),
             "within_sd_min": round(min(within.values()), 3), "within_sd_max": round(max(within.values()), 3),
             "mean7_per_run": {r: round(v, 3) for r, v in means.items()},
             "between_sd_of_mean7": round(sd(list(means.values())), 3),
             "between_sd_of_final": round(sd([rate[ruler, run, FINAL] for run in full]), 3)}
        res["q1"][ruler] = q
        print(f"\n[{ruler}] runs={len(full)}")
        for run in full:
            cells = " ".join(f"{rate[ruler, run, s]:6.2f}" for s in SNAPS)
            print(f"  {run}: {cells} | mean7 {means[run]:6.2f} sd {within[run]:5.2f} range {spread[run]:5.2f}")
        print(f"  within SD pooled {q['within_sd_pooled']} (min {q['within_sd_min']}, max {q['within_sd_max']})")
        print(f"  between SD of mean7 {q['between_sd_of_mean7']}; between SD of final {q['between_sd_of_final']}")
    # Question 2: can S pick a snapshot that is better on PT
    if not missing:
        per, gains, vs_final = {}, [], []
        for run in RUNS:
            # highest S wins, ties -> later snapshot
            pick = max(SNAPS, key=lambda s: (cnt["S", run, s][0], s))
            pt_mean = mean([rate["PT", run, s] for s in SNAPS])
            gain = rate["PT", run, pick] - pt_mean
            d_final = rate["PT", run, pick] - rate["PT", run, FINAL]
            n_tied = sum(cnt["S", run, s][0] == cnt["S", run, pick][0] for s in SNAPS)
            per[run] = {"picked": pick, "S_picked": round(rate["S", run, pick], 2), "S_ties_at_max": n_tied,
                        "PT_picked": round(rate["PT", run, pick], 2), "PT_mean7": round(pt_mean, 3),
                        "gain": round(gain, 3), "PT_final": round(rate["PT", run, FINAL], 2),
                        "picked_minus_final": round(d_final, 3)}
            gains.append(gain)
            vs_final.append(d_final)
        ds, dp = [], []
        for run in RUNS:
            ms = mean([rate["S", run, s] for s in SNAPS])
            mp = mean([rate["PT", run, s] for s in SNAPS])
            for s in SNAPS:
                ds.append(rate["S", run, s] - ms)
                dp.append(rate["PT", run, s] - mp)
        n_pos = sum(g > 0 for g in gains)
        mg = mean(gains)
        reading = "甲" if (n_pos >= 4 and mg >= 3.0) else "乙"
        res["q2"] = {"per_run": per, "n_gain_positive": n_pos, "mean_gain": round(mg, 3),
                     "reading": reading, "mean_picked_minus_final": round(mean(vs_final), 3),
                     "spearman_demeaned_35": round(spearman(ds, dp), 4), "n_points": len(ds)}
        print("\n[Q2]")
        for run in RUNS:
            p = per[run]
            print(f"  {run}: pick {p['picked']} S {p['S_picked']} (ties {p['S_ties_at_max']}) PT {p['PT_picked']} "
                  f"mean7 {p['PT_mean7']} gain {p['gain']:+} | final {p['PT_final']} pick-final {p['picked_minus_final']:+}")
        print(f"  gains>0: {n_pos}/5, mean gain {mg:+.3f} -> reading {reading}")
        print(f"  mean(pick-final) {mean(vs_final):+.3f}; Spearman(demeaned, n={len(ds)}) {res['q2']['spearman_demeaned_35']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "f0_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
