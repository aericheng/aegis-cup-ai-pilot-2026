"""Paired comparison of two (or three) eval_gate full-matrix runs that share
seed / rounds / distances, e.g. a new candidate vs an older candidate.

Usage:
  python tools/compare_matrices.py --a eval-pi-1004:candidate --b eval-gi2-1004:candidate \
      [--c eval-pi-1004:baseline] [--names V2+PI V2 0929b]
Each spec is <run prefix under runs/>:<side>; rounds are read from
runs/<prefix>-<opp>/<side>/<opp>_<dist>ft/round_<r>.json. Prints markdown:
per-opponent kills / cone_any-equivalent (t_att>0) / t_att mean, and pooled
paired kill and t_att differences with bootstrap CIs (seed 0, 10000 resamples).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OPPS = ("bfm_v0 climb_spiral dive_spiral host_p2 official_sac rl_v1 rl_v2 rl_v3 self speed_cycle "
        "turn_l2g turn_l4g turn_r2g turn_r4g turn_r6g vertical_s weave_p16 weave_p8").split()
DISTS = (3000, 6000, 9000)
ROUNDS = 10


def load(spec: str, opp: str):
    prefix, side = spec.split(":")
    out = []
    for d in DISTS:
        for r in range(ROUNDS):
            p = ROOT / "runs" / f"{prefix}-{opp}" / side / f"{opp}_{d}ft" / f"round_{r}.json"
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def kill(j):
    return int(j["reason"] == "kill" and j["winner"] == "a")


def tatt(j):
    return float(j["scores"]["a"]["t_att_s"])


def crash_a(j):
    return int(j["reason"] == "crash" and j["winner"] == "b")


def ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    s = diff[rng.integers(0, len(diff), size=(n, len(diff)))].sum(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--c")
    ap.add_argument("--names", nargs="+")
    a = ap.parse_args()
    specs = [s for s in (a.a, a.b, a.c) if s]
    names = a.names or specs
    data = {s: {o: load(s, o) for o in OPPS} for s in specs}

    print("| 對手 | " + " | ".join(f"{n} kill" for n in names) + " | " + " | ".join(f"{n} 有進錐局" for n in names)
          + " | " + " | ".join(f"{n} t_att 平均" for n in names) + " |")
    print("|---|" + "---|" * (3 * len(specs)))
    for o in OPPS:
        ks = [sum(kill(j) for j in data[s][o]) for s in specs]
        cs = [sum(tatt(j) > 0 for j in data[s][o]) for s in specs]
        ts = [np.mean([tatt(j) for j in data[s][o]]) for s in specs]
        print(f"| {o} | " + " | ".join(map(str, ks)) + " | " + " | ".join(map(str, cs)) + " | "
              + " | ".join(f"{t:.2f}" for t in ts) + " |")

    print("\n| 比較 | 擊殺 A | 擊殺 B | 差 | 95% CI | 錐內時間差 (s) | 95% CI | 只有 A 殺 | 只有 B 殺 | A 我方墜毀 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    flat = {s: [j for o in OPPS for j in data[s][o]] for s in specs}
    pairs = [(0, 1)] + ([(0, 2), (1, 2)] if len(specs) == 3 else [])
    for i, k in pairs:
        A, B = flat[specs[i]], flat[specs[k]]
        ka, kb = np.array([kill(j) for j in A]), np.array([kill(j) for j in B])
        ta, tb = np.array([tatt(j) for j in A]), np.array([tatt(j) for j in B])
        kc, tc = ci(ka - kb), ci(ta - tb)
        print(f"| {names[i]} 對 {names[k]} | {ka.sum()} | {kb.sum()} | {ka.sum() - kb.sum():+d} | [{kc[0]:+.0f}, {kc[1]:+.0f}] | "
              f"{(ta - tb).sum():+.1f} | [{tc[0]:+.1f}, {tc[1]:+.1f}] | {int(((ka == 1) & (kb == 0)).sum())} | "
              f"{int(((ka == 0) & (kb == 1)).sum())} | {sum(crash_a(j) for j in A)} |")


if __name__ == "__main__":
    main()
