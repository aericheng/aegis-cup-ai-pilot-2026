"""diag6e_gap step 2: read-only analysis of the existing CPU eval results and training progress of Q1_s8 / Q1_s9.

usage (repo root):  .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/analyze_existing.py
writes selfplay/out/gpu/diag6e_gap/existing_analysis.json and prints a summary.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding='utf-8', newline='\n')
REPO = Path(__file__).resolve().parents[3]
T6E = REPO / "selfplay" / "out" / "gpu" / "train6e"
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap"
POP = ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]


def q(a, ps=(0, 10, 25, 50, 75, 90, 100)):
    a = np.asarray(a, float)
    if a.size == 0:
        return None
    return {f"p{p}": round(float(np.percentile(a, p)), 1) for p in ps} | {"mean": round(float(a.mean()), 1), "n": int(a.size)}


def cpu_eval(run):
    games = []
    for m in POP:
        f = T6E / "eval" / f"{run}__vs__{m}" / "results.json"
        if not f.exists():
            print("missing", f)
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        for g in r["games"]:
            g = dict(g)
            g["member"] = m
            games.append(g)
    return games


def kind(g):
    if g["result"] == 1:
        return "timeout_win" if g["reason"] == "timeout" else f"win_{g['reason']}"
    if g["result"] == -1:
        return "timeout_loss" if g["reason"] == "timeout" else f"loss_{g['reason']}"
    return f"draw_{g['reason']}"


def summarize_cpu(games):
    out = {"n": len(games), "win": sum(g["result"] == 1 for g in games),
           "kinds": dict(Counter(kind(g) for g in games))}
    out["win_rate"] = out["win"] / max(1, out["n"])
    tl = [g for g in games if kind(g) == "timeout_loss"]
    tw = [g for g in games if kind(g) == "timeout_win"]
    out["timeout_loss_margin"] = q([g["s_enemy"] - g["s_learner"] for g in tl])  # >0: enemy ahead
    out["timeout_win_margin"] = q([g["s_learner"] - g["s_enemy"] for g in tw])
    out["timeout_loss_s_learner"] = q([g["s_learner"] for g in tl])
    out["timeout_loss_s_enemy"] = q([g["s_enemy"] for g in tl])
    out["timeout_loss_t_att_L"] = q([g["t_att_learner"] for g in tl])
    out["timeout_loss_t_att_E"] = q([g["t_att_enemy"] for g in tl])
    out["timeout_loss_both_t_att0"] = sum(g["t_att_learner"] == 0 and g["t_att_enemy"] == 0 for g in tl)
    # margin buckets of the timeout losses
    edges = [0, 100, 500, 1000, 2000, 5000, 10000, 1e9]
    mb = Counter()
    for g in tl:
        d = g["s_enemy"] - g["s_learner"]
        for lo, hi in zip(edges[:-1], edges[1:]):
            if lo <= d < hi:
                mb[f"[{lo:g},{hi:g})"] += 1
    out["timeout_loss_margin_buckets"] = dict(mb)
    out["by_member"] = {}
    for m in POP:
        gm = [g for g in games if g["member"] == m]
        out["by_member"][m] = {"n": len(gm), "win": sum(g["result"] == 1 for g in gm),
                               "timeout_loss": sum(kind(g) == "timeout_loss" for g in gm),
                               "timeout_win": sum(kind(g) == "timeout_win" for g in gm),
                               "kills": sum(kind(g) == "win_kill" for g in gm),
                               "killed": sum(kind(g) == "loss_kill" for g in gm)}
    out["by_seat"] = {}
    for s in ("a", "b"):
        gs = [g for g in games if g["seat"] == s]
        out["by_seat"][s] = {"n": len(gs), "win": sum(g["result"] == 1 for g in gs),
                             "timeout_loss": sum(kind(g) == "timeout_loss" for g in gs),
                             "timeout_win": sum(kind(g) == "timeout_win" for g in gs)}
    out["guard_s_L_mean"] = float(np.mean([g["guard_s"] for g in games]))
    out["guard_s_E_mean"] = float(np.mean([g["guard_s_enemy"] for g in games]))
    out["min_alt_L_lt300"] = sum(g["min_alt_learner_m"] < 300 for g in games)
    out["min_alt_E_lt300"] = sum(g["min_alt_enemy_m"] < 300 for g in games)
    # same seed both seats: does the learner lose both seats?
    pair = defaultdict(dict)
    for g in games:
        pair[(g["member"], g["seed"])][g["seat"]] = g["result"]
    out["seed_pairs_lost_both"] = sum(1 for v in pair.values() if v.get("a") == -1 and v.get("b") == -1)
    out["seed_pairs_won_both"] = sum(1 for v in pair.values() if v.get("a") == 1 and v.get("b") == 1)
    out["seed_pairs"] = len(pair)
    return out


def train_last(run, last_samples=30_000_000):
    rows = [json.loads(x) for x in (T6E / run / "progress.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    s_end = rows[-1]["samples"]
    sel = [r for r in rows if r["samples"] > s_end - last_samples]
    acc = Counter()
    mem = defaultdict(Counter)
    for r in sel:
        pk = r["ep"]["per_kind"].get("population")
        if pk:
            for k in ("n", "w", "l", "d", "timeout_win", "kill_win", "kill_loss", "learner_crash", "low300"):
                acc[k] += pk.get(k, 0)
        for m, v in (r["ep"].get("population_members") or {}).items():
            mem[m]["n"] += v["n"]
            mem[m]["w"] += v["w"]
    acc = dict(acc)
    acc["win_rate"] = acc["w"] / max(1, acc["n"])
    acc["timeout_loss_est"] = acc["l"] - acc["kill_loss"]  # l minus kill losses (crash/collision losses included)
    return {"rows": len(sel), "samples_from": sel[0]["samples"], "samples_to": s_end, "population": acc,
            "members": {m: dict(v) | {"wr": v["w"] / max(1, v["n"])} for m, v in mem.items()}}


def main():
    res = {}
    for run in ("Q1_s8", "Q1_s9"):
        g = cpu_eval(run)
        res[run] = {"cpu": summarize_cpu(g), "train_last30M": train_last(run)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "existing_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    for run, v in res.items():
        c, t = v["cpu"], v["train_last30M"]
        print(f"=== {run}")
        print(" train last30M population:", t["population"])
        print(" train members:", {m: (x["n"], round(x["wr"], 2)) for m, x in t["members"].items()})
        print(" cpu n/win/wr:", c["n"], c["win"], round(c["win_rate"], 3), c["kinds"])
        print(" timeout loss margin (s_E - s_L):", c["timeout_loss_margin"])
        print(" timeout loss margin buckets:", c["timeout_loss_margin_buckets"])
        print(" timeout win margin (s_L - s_E):", c["timeout_win_margin"])
        print(" TL s_L:", c["timeout_loss_s_learner"], " TL s_E:", c["timeout_loss_s_enemy"])
        print(" TL t_att L/E:", c["timeout_loss_t_att_L"], c["timeout_loss_t_att_E"], "both0:", c["timeout_loss_both_t_att0"])
        print(" by member:", c["by_member"])
        print(" by seat:", c["by_seat"])
        print(" guard mean L/E:", round(c["guard_s_L_mean"], 2), round(c["guard_s_E_mean"], 2),
              "minalt<300 L/E:", c["min_alt_L_lt300"], c["min_alt_E_lt300"])
        print(" seed pairs lost both/won both/total:", c["seed_pairs_lost_both"], c["seed_pairs_won_both"], c["seed_pairs"])


if __name__ == "__main__":
    main()
