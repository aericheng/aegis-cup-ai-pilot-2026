"""Pool the geometric_intercept V2 (dynamic_horizon) full matrix and compare it
with 0929b (its own baseline side) and with V1 (runs/eval-gi-1004-*/candidate).

Usage: python tools/analyze_gi2_matrix.py
Reads runs/eval-gi2-1004-<opp>/ and runs/eval-gi-1004-<opp>/; prints markdown.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OPPS = ("bfm_v0 climb_spiral dive_spiral host_p2 official_sac rl_v1 rl_v2 rl_v3 self speed_cycle "
        "turn_l2g turn_l4g turn_r2g turn_r4g turn_r6g vertical_s weave_p16 weave_p8").split()
DISTS = (3000, 6000, 9000)
ROUNDS = 10


def load(run: str, side: str, opp: str):
    out = []
    for d in DISTS:
        for r in range(ROUNDS):
            p = ROOT / "runs" / f"{run}-{opp}" / side / f"{opp}_{d}ft" / f"round_{r}.json"
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def kill(j) -> int:
    return int(j["reason"] == "kill" and j["winner"] == "a")


def t_att(j) -> float:
    return float(j["scores"]["a"]["t_att_s"])


def boot_ci(diff: np.ndarray, stat=np.sum, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    s = stat(diff[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def summary_rows(opp: str):
    txt = (ROOT / "runs" / f"eval-gi2-1004-{opp}" / "summary.txt").read_text(encoding="utf-8")
    tot = {}
    for side in ("candidate", "baseline"):
        m = re.search(rf"^{side}\s+TOTAL\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)", txt, re.M)
        tot[side] = m.groups()
    gate = re.search(r"-> (PASS|FAIL)", txt).group(1)
    verdict = "ADOPT" if re.search(r"^ADOPT", txt, re.M) else "REJECT"
    mm = re.search(r"^TOTAL .*margin\[.*CI95=\[([-+\d.]+),([-+\d.]+)\]\]", txt, re.M)
    return tot, gate, verdict, (float(mm.group(1)), float(mm.group(2)))


def main():
    print("## 各對手（V2 對 0929b，30 局合計；min_alt ft）\n")
    print("| 對手 | V2 kill | 0929b kill | V1 kill | V2 cone_any | 0929b cone_any | V2 t_att (s) | V1 t_att (s) | 0929b t_att (s) | V2 min_alt | V2 max\\|G\\| | crash | collide | gate | 判定 | margin d CI |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    K = {"v2": [], "base": [], "v1": []}
    T = {"v2": [], "base": [], "v1": []}
    base_mismatch = 0
    min_alt = []
    for opp in OPPS:
        v2 = load("eval-gi2-1004", "candidate", opp)
        b = load("eval-gi2-1004", "baseline", opp)
        v1 = load("eval-gi-1004", "candidate", opp)
        b_old = load("eval-gi-1004", "baseline", opp)
        base_mismatch += sum(x != y for x, y in zip(b, b_old))
        for key, rows in (("v2", v2), ("base", b), ("v1", v1)):
            K[key] += [kill(j) for j in rows]
            T[key] += [t_att(j) for j in rows]
        tot, gate, verdict, mci = summary_rows(opp)
        c, bb = tot["candidate"], tot["baseline"]
        min_alt.append((float(c[3]), opp))
        print(f"| {opp} | {c[1]} | {bb[1]} | {sum(kill(j) for j in v1)} | {c[2]} | {bb[2]} | "
              f"{np.mean([t_att(j) for j in v2]):.2f} | {np.mean([t_att(j) for j in v1]):.2f} | "
              f"{np.mean([t_att(j) for j in b]):.2f} | {c[3]} | {c[4]} | {c[5]} | {c[6]} | {gate} | {verdict} | "
              f"[{mci[0]:+.1f}, {mci[1]:+.1f}] |")

    print("\n## 合併 540 組配對（seed 0 bootstrap 10000 次，CI 為差的總和）\n")
    print("| 比較 | 擊殺 A | 擊殺 B | 差 | 95% CI | 錐內時間差 (s) | 95% CI | 只有 A 殺 | 只有 B 殺 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, a, bk in (("V2 對 0929b", "v2", "base"), ("V2 對 V1", "v2", "v1"), ("V1 對 0929b（重算）", "v1", "base")):
        ka, kb = np.array(K[a]), np.array(K[bk])
        ta, tb = np.array(T[a]), np.array(T[bk])
        kci, tci = boot_ci(ka - kb), boot_ci(ta - tb)
        print(f"| {name} | {ka.sum()} | {kb.sum()} | {ka.sum() - kb.sum():+d} | [{kci[0]:+.0f}, {kci[1]:+.0f}] | "
              f"{(ta - tb).sum():+.1f} | [{tci[0]:+.1f}, {tci[1]:+.1f}] | {int(((ka == 1) & (kb == 0)).sum())} | "
              f"{int(((ka == 0) & (kb == 1)).sum())} |")
    print(f"\n- baseline 決定性檢查：eval-gi2 與 eval-gi 的 baseline round JSON 不一致數 = {base_mismatch} / 540")
    lo = min(min_alt)
    print(f"- V2 全矩陣最低高度：{lo[0]} ft（{lo[1]}）")


if __name__ == "__main__":
    main()
