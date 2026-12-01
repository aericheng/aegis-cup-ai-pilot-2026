"""Summarize tools/diagnose_bottlenecks.py output (markdown to stdout).
Usage: python tools/summarize_bottlenecks.py runs/analysis-bottlenecks-2026-10-04/per_round.json [cand_label base_label]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

res = json.loads(open(sys.argv[1], encoding="utf-8").read())
CATS = ("far_point_closing", "far_point_opening", "far_notpoint_closing", "far_notpoint_opening")
LABEL = {"far_point_closing": "指著、拉近", "far_point_opening": "指著、拉開",
         "far_notpoint_closing": "沒指著、拉近", "far_notpoint_opening": "沒指著、拉開"}

for side in ("candidate", "baseline"):
    labels = sys.argv[2:4] if len(sys.argv) >= 4 else ["V2", "0929b"]
    name = labels[0] if side == "candidate" else labels[1]
    rs = [r for r in res if r["side"] == side]

    # ---- A: fine-mode loop test, binned by G_needed
    ta = np.concatenate([r["A"]["ta"] for r in rs])
    gn = np.concatenate([r["A"]["g_needed"] for r in rs])
    nz = np.concatenate([r["A"]["nz"] for r in rs])
    tg = np.concatenate([r["A"]["target_g"] for r in rs])
    el = np.concatenate([r["A"]["elev"] for r in rs])
    print(f"## {name}\n\n### A. fine 模式（乾淨 tick、152–914 m）共 {len(ta)} 個取樣 tick\n")
    print(f"- 全體：TA 中位 {np.median(ta):.2f}°、所需 G 中位 {np.median(gn):.2f}、實際 nz 中位 {np.median(nz):.2f}、"
          f"目標 G 中位 {np.median(tg):.2f}、nz−目標G 中位 {np.median(nz - tg):+.2f}、elevator 中位 {np.median(el):+.2f}")
    print(f"- 實際 nz 與所需 G 的相關係數 {np.corrcoef(nz, gn)[0, 1]:.3f}；|nz−所需G| 中位 {np.median(np.abs(nz - gn)):.2f}")
    print(f"- 目標G 公式預測的平衡 TA（3·(所需G−1.3)/1.2）中位 {np.median(3 * (gn - 1.3) / 1.2):.2f}° vs 實際 {np.median(ta):.2f}°\n")
    print("| 所需 G 區間 | tick 數 | TA 中位 | TA ≤1° 比例 | 實際 nz 中位 | 目標 G 中位 | nz−目標G 中位 | elevator 中位 |")
    print("|---|---|---|---|---|---|---|---|")
    edges = [0, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (gn >= lo) & (gn < hi)
        if m.sum() < 30:
            continue
        print(f"| {lo:.1f}–{hi:.1f} | {m.sum()} | {np.median(ta[m]):.2f} | {np.mean(ta[m] <= 1):.0%} | {np.median(nz[m]):.2f} | "
              f"{np.median(tg[m]):.2f} | {np.median(nz[m] - tg[m]):+.2f} | {np.median(el[m]):+.2f} |")

    # ---- B: far breakdown
    print(f"\n### B. 太遠（>914 m）時間拆解（每局平均秒數）\n")
    print("| 對手 | 太遠合計 | " + " | ".join(LABEL[c] for c in CATS) + " | 指著拉開時 油門滿 | 指著拉開時 我−敵速度中位 (m/s) | 沒指著拉開時 AA 中位 | 安全層/高度守衛占太遠 | GI 介入占太遠 |")
    print("|---|---|" + "---|" * len(CATS) + "---|---|---|---|---|")
    by = defaultdict(list)
    for r in rs:
        by[r["opp"]].append(r["B"])
    allB = []
    for opp in sorted(by) + ["**全部**"]:
        Bs = allB if opp == "**全部**" else by[opp]
        if opp != "**全部**":
            allB += Bs
        nfar = np.mean([b["n_far"] for b in Bs]) / 60
        cells = [np.mean([b[f"n_{c}"] for b in Bs]) / 60 for c in CATS]
        po = sum(b["n_far_point_opening"] for b in Bs)
        thr_full = sum(b["far_point_opening_thr_full"] for b in Bs) / po if po else float("nan")
        dv = np.concatenate([b["far_point_opening_dv"] for b in Bs]) if po else np.array([])
        npo = sum(b["n_far_notpoint_opening"] for b in Bs)
        aa = np.concatenate([b["far_notpoint_opening_aa"] for b in Bs]) if npo else np.array([])
        tot_far = sum(b["n_far"] for b in Bs)
        guard = sum(b[f"{c}_guard"] for b in Bs for c in CATS) / tot_far if tot_far else float("nan")
        gi = sum(b[f"{c}_gi"] for b in Bs for c in CATS) / tot_far if tot_far else float("nan")
        f = lambda x, s="{:.0%}": s.format(x) if np.isfinite(x) else "—"  # noqa: E731
        print(f"| {opp} | {nfar:.1f} | " + " | ".join(f"{c:.1f}" for c in cells) + f" | {f(thr_full)} | "
              f"{(f'{np.median(dv):+.1f}' if len(dv) else '—')} | {(f'{np.median(aa):.0f}°' if len(aa) else '—')} | {f(guard)} | {f(gi)} |")
    print()
