"""Summarize tools/diagnose_near_miss.py output into markdown tables.
Usage: python tools/summarize_near_miss.py runs/analysis-near-miss-2026-10-04/per_round.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

BUCKETS = ("cone", "near", "mid", "wide", "far", "close")  # same order as the table header
res = json.loads(open(sys.argv[1], encoding="utf-8").read())
print(f"rounds={len(res)}  TA check median|diff| max over rounds = {max(r['ta_check_med_abs'] for r in res):.4f} deg\n")

for side in ("candidate", "baseline"):
    print(f"### {side}（{'V2' if side == 'candidate' else '0929b'}）每局平均秒數與 near 段拆解\n")
    print("| 對手 | 錐內 | near(1–5°) | mid(5–30°) | wide(>30°) | 太遠 >914m | 太近 <152m | near 中 el>0 | near 中 \\|el\\|>\\|az\\| | el 中位 | az 中位 | elevator 中位 | elev≤−0.9 | G 中位 | near 中安全層 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    agg = defaultdict(lambda: defaultdict(list))
    for r in res:
        if r["side"] != side:
            continue
        a = agg[r["opp"]]
        for k in BUCKETS:
            a[k].append(r[f"n_{k}"] / 60)
        for k in ("near_el", "near_az", "near_elev_cmd", "near_g"):
            a[k] += r[k]
        a["near_safety"].append(r["near_safety"])
        a["n_near"].append(r["n_near"])
    tot = defaultdict(list)
    for opp in sorted(agg):
        a = agg[opp]
        el, az = np.array(a["near_el"]), np.array(a["near_az"])
        ec, g = np.array(a["near_elev_cmd"]), np.array(a["near_g"])
        for k in BUCKETS:
            tot[k] += a[k]
        for k in ("near_el", "near_az", "near_elev_cmd", "near_g"):
            tot[k] += a[k]
        tot["near_safety"] += a["near_safety"]
        tot["n_near"] += a["n_near"]

        def f(x, fmt="{:.2f}"):
            return fmt.format(x) if np.isfinite(x) else "—"
        n = len(el)
        print(f"| {opp} | " + " | ".join(f"{np.mean(a[k]):.1f}" for k in BUCKETS) + " | "
              + (f"{np.mean(el > 0):.0%} | {np.mean(np.abs(el) > np.abs(az)):.0%} | {np.median(el):+.2f} | {np.median(az):+.2f} | "
                 f"{np.median(ec):+.2f} | {np.mean(ec <= -0.9):.0%} | {np.median(g):.2f} | "
                 f"{sum(a['near_safety']) / max(1, sum(a['n_near'])):.0%} |" if n else "— | — | — | — | — | — | — | — |"))
    el, az = np.array(tot["near_el"]), np.array(tot["near_az"])
    ec, g = np.array(tot["near_elev_cmd"]), np.array(tot["near_g"])
    print(f"| **全部** | " + " | ".join(f"{np.mean(tot[k]):.1f}" for k in BUCKETS) + " | "
          f"{np.mean(el > 0):.0%} | {np.mean(np.abs(el) > np.abs(az)):.0%} | {np.median(el):+.2f} | {np.median(az):+.2f} | "
          f"{np.median(ec):+.2f} | {np.mean(ec <= -0.9):.0%} | {np.median(g):.2f} | "
          f"{sum(tot['near_safety']) / max(1, sum(tot['n_near'])):.0%} |\n")
