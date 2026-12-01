"""6f-F2 analysis (selfplay/gpu/DESIGN-6f.md section 6.4). Written before any F2 evaluation existed.

usage (repo root):
  .venv/Scripts/python.exe -I selfplay/gpu/analyze_6f_f2.py <eval6f2/eval_summary.json> <eval6f/f0_analysis.json> <out dir>

Reading (fixed in advance): with the ten new runs only,
  rho = Spearman rank correlation of S7 and PT7 (7-snapshot means), p = exact one-sided permutation p-value;
  G5  = mean over the 252 five-run subsets of (PT7 of the subset's highest-S7 run - subset mean PT7),
        ties on S7 go to the lower seed number.
  A ("can pick") when p <= 0.05 and G5 >= 5 percentage points; otherwise B.
Writes f2_analysis.json into the out dir and prints it."""
import itertools, json, pathlib, sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", newline="\n")
SNAPS = ["270008320", "276004864", "282001408", "288014336", "294010880", "300007424", "300417024"]
FINAL = SNAPS[-1]
SEEDS = list(range(10, 20))
SCRIPTED = ["straight", "a150", "dive_low"]
P_MAX, G5_MIN = 0.05, 5.0


def ranks(x):
    """Average ranks (1-based), ties share the mean rank."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def perm_p(a, b):
    """Exact one-sided p: share of all pairings whose rank cross-product is at least the observed one."""
    ra, rb = ranks(a), ranks(b)
    n = len(ra)
    obs = float(ra @ rb)
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    stat = (ra[None, :] * rb[perms]).sum(axis=1)
    return float((stat >= obs - 1e-9).mean()), int(len(perms))


def pick_gain(sel, pt, k):
    """Mean over all k-subsets of pt[chosen] - mean(pt[subset]); chosen = highest sel, ties to the lower index.
    Also returns the same with the subset's best pt chosen (upper bound)."""
    n = len(sel)
    g, best = [], []
    for sub in itertools.combinations(range(n), k):
        ch = max(sub, key=lambda i: (sel[i], -i))
        m = sum(pt[i] for i in sub) / k
        g.append(pt[ch] - m)
        best.append(max(pt[i] for i in sub) - m)
    return float(np.mean(g)), float(np.mean(best)), len(g)


def pct(cell):
    return 100.0 * cell[0] / cell[1]


def main():
    summ = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    f0 = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(sys.argv[3])
    runs = [f"F2_s{s}" for s in SEEDS]
    missing = [(r, s, k) for r in runs for s in SNAPS for k in ("S", "PT")
               if k not in summ.get(r, {}).get(s, {})]
    missing += [(r, FINAL, o) for r in runs for o in SCRIPTED if o not in summ.get(r, {}).get(FINAL, {})]
    if missing:
        raise SystemExit(f"incomplete: {len(missing)} cells missing, first {missing[:5]}")
    for r in runs:
        for s in SNAPS:
            assert summ[r][s]["S"][1] == 400 and summ[r][s]["PT"][1] == 1000, (r, s, summ[r][s]["S"], summ[r][s]["PT"])
    per = {}
    for r in runs:
        s_tab = {s: pct(summ[r][s]["S"]) for s in SNAPS}
        pt_tab = {s: pct(summ[r][s]["PT"]) for s in SNAPS}
        per[r] = {"S": s_tab, "PT": pt_tab,
                  "S7": float(np.mean(list(s_tab.values()))), "PT7": float(np.mean(list(pt_tab.values()))),
                  "S_final": s_tab[FINAL], "PT_final": pt_tab[FINAL],
                  "scripted": {o: pct(summ[r][FINAL][o]) for o in SCRIPTED}}
    s7 = [per[r]["S7"] for r in runs]
    pt7 = [per[r]["PT7"] for r in runs]
    sfin = [per[r]["S_final"] for r in runs]
    rho = spearman(s7, pt7)
    p, n_perm = perm_p(s7, pt7)
    g5, g5_best, n_sub = pick_gain(s7, pt7, 5)
    reading = "A" if (p <= P_MAX and g5 >= G5_MIN) else "B"
    top = max(range(len(runs)), key=lambda i: (s7[i], -i))
    pt_rank_desc = sorted(range(len(runs)), key=lambda i: -pt7[i]).index(top) + 1
    rho_fin = spearman(sfin, pt7)
    p_fin, _ = perm_p(sfin, pt7)
    g5_fin, _, _ = pick_gain(sfin, pt7, 5)
    old_s7 = [f0["q1"]["S"]["mean7_per_run"][f"Q0_s{s}"] for s in range(5, 10)]
    old_pt7 = [f0["q1"]["PT"]["mean7_per_run"][f"Q0_s{s}"] for s in range(5, 10)]
    res = {
        "runs": runs, "per_run": per,
        "primary": {"rho": rho, "p_one_sided": p, "n_permutations": n_perm, "G5": g5, "n_subsets": n_sub,
                    "p_max": P_MAX, "G5_min": G5_MIN, "cond_p": bool(p <= P_MAX), "cond_G5": bool(g5 >= G5_MIN),
                    "reading": reading},
        "extra": {
            "top_S7_run": runs[top], "top_S7_run_PT7_rank_of_10": pt_rank_desc,
            "top_S7_run_PT7_minus_mean": pt7[top] - float(np.mean(pt7)),
            "final_S_only": {"rho": rho_fin, "p_one_sided": p_fin, "G5": g5_fin},
            "rho_15_with_old_runs": spearman(s7 + old_s7, pt7 + old_pt7),
            "old_runs": {"S7": old_s7, "PT7": old_pt7, "rho_5": spearman(old_s7, old_pt7)},
            "PT7_mean": float(np.mean(pt7)), "PT7_between_sd": float(np.std(pt7, ddof=1)),
            "S7_between_sd": float(np.std(s7, ddof=1)), "G5_upper_bound": g5_best,
            "min_scripted": min(v for r in runs for v in per[r]["scripted"].values()),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(res, ensure_ascii=False, indent=1)
    (out_dir / "f2_analysis.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
