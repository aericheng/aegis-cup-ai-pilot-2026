"""diag6e_gap restore: group the logged rounds of the restore runs and compare frozen (A) vs learning (B).

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/restore_analyze.py [tags ...]
reads  selfplay/out/gpu/diag6e_gap/restore/<tag>/{rounds.npz,meta.json}
writes selfplay/out/gpu/diag6e_gap/restore/restore_summary.json (merged with any "duel" entries already there)
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

import json  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "restore"
TAGS = ["Q1_s8_A", "Q1_s8_B", "Q1_s9_A", "Q1_s9_B"]
SAMPLES_30M_STEPS = 1831          # 30,000,000 / 16,384 decision steps (the progress.jsonl "last 30M" window)


def progress_ref(run):
    rows = [json.loads(x) for x in open(REPO / "selfplay/out/gpu/train6e" / run / "progress.jsonl", encoding="utf-8")]
    last = rows[-1]["samples"]
    res = {}
    for k in ("straight", "a150", "dive_low", "selfplay", "population"):
        n = w = 0
        for r in rows:
            if r["samples"] > last - 30_000_000:
                pk = r["ep"]["per_kind"].get(k)
                n += pk["n"]
                w += pk["w"]
        res[k] = {"n": n, "win_rate": round(w / n, 4) if n else None}
    return res


def group_stats(R, sel, cols, kinds, reasons, pop_names, pop_base):
    c = {nm: i for i, nm in enumerate(cols)}
    g = R[sel]
    out = {}
    for ki, kn in enumerate(kinds):
        x = g[g[:, c["kind"]] == ki]
        n = len(x)
        d = {"n": int(n), "win_rate": round(float((x[:, c["result"]] == 1).mean()), 4) if n else None}
        if kn == "population":
            res_name = {1: "win", -1: "loss", 0: "draw"}
            d["outcomes"] = dict(sorted(Counter(f"{res_name[int(r)]}_{reasons[int(q)]}"
                                               for r, q in zip(x[:, c["result"]], x[:, c["reason"]])).items()))
            d["low300_frac"] = round(float(x[:, c["low300"]].mean()), 4) if n else None
            d["mean_len_s"] = round(float(x[:, c["length_ds"]].mean()) / 10, 1) if n else None
            mem = {}
            for j, nm in enumerate(pop_names):
                y = x[x[:, c["slot"]] == pop_base + j]
                mem[nm] = {"n": int(len(y)),
                           "win_rate": round(float((y[:, c["result"]] == 1).mean()), 3) if len(y) else None}
            d["members"] = mem
        out[kn] = d
    out["_invalid"] = int(g[:, c["invalid"]].sum())
    return out


def analyze(tag):
    z = np.load(OUT / tag / "rounds.npz")
    meta = json.loads((OUT / tag / "meta.json").read_text(encoding="utf-8"))
    R, cols = z["rows"], [str(x) for x in z["cols"]]
    kinds, reasons = [str(x) for x in z["kind_names"]], [str(x) for x in z["reasons"]]
    pop_names, pop_base = [str(x) for x in z["pop_names"]], int(z["pop_base"])
    c = {nm: i for i, nm in enumerate(cols)}
    st, en = R[:, c["start_k"]], R[:, c["end_k"]]
    ip = st < 0
    groups = {
        "full_new_start_lt_3000": (~ip) & (st < 3000),
        "full_new_start_0_1000": (~ip) & (st < 1000),
        "full_new_start_1000_2000": (~ip) & (st >= 1000) & (st < 2000),
        "full_new_start_2000_3000": (~ip) & (st >= 2000) & (st < 3000),
        "inprogress_end_0_500": ip & (en < 500),
        "inprogress_end_500_1500": ip & (en >= 500) & (en < 1500),
        "inprogress_end_1500_3000": ip & (en >= 1500) & (en < 3000),
        "ended_in_window_first_1831": en < SAMPLES_30M_STEPS,
        "ended_in_window_all_6016": en >= 0,
        "ended_in_window_last_1831": en >= meta["steps"] - SAMPLES_30M_STEPS,
    }
    res = {"meta": {k: meta[k] for k in ("run", "mode", "steps", "G", "wall_s", "n_rows", "kind_mismatch",
                                         "snap_mismatch", "epid_mismatch", "steps_consistency",
                                         "unfinished_at_end", "pool_full_skips", "end_pool_size", "restore_state")},
           "groups": {nm: group_stats(R, s, cols, kinds, reasons, pop_names, pop_base) for nm, s in groups.items()}}
    return res


def main():
    tags = sys.argv[1:] or TAGS
    p = OUT / "restore_summary.json"
    summ = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    summ["progress_jsonl_last_30M"] = {r: progress_ref(r) for r in ("Q1_s8", "Q1_s9")}
    summ.setdefault("runs", {})
    for t in tags:
        if (OUT / t / "rounds.npz").exists():
            summ["runs"][t] = analyze(t)
    duel = {}
    for f in sorted((OUT / "duel").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        duel[d["tag"]] = {"learner": d["learner"], "G": d["G"], "win_rate": d["summary"]["win_rate"],
                          "kinds": d["summary"]["kinds"],
                          "by_member": {m: v["win_rate"] for m, v in d["summary"]["by_member"].items()}}
    summ["duel_frozen_B_params"] = duel
    rt = OUT / "rt_Q1_s8"
    if (rt / "fp_load.json").exists():
        a_, b_ = (json.loads((rt / f"fp_{x}.json").read_text(encoding="utf-8")) for x in ("save", "load"))
        summ["restore_roundtrip_Q1_s8"] = {"updates": len(a_), "identical": [x == y for x, y in zip(a_, b_)]}
    p.write_text(json.dumps(summ, indent=1), encoding="utf-8", newline="\n")
    print("duel:", json.dumps({k: v["win_rate"] for k, v in duel.items()}))
    print("progress.jsonl last 30M:", json.dumps({r: {k: v["win_rate"] for k, v in d.items()}
                                                   for r, d in summ["progress_jsonl_last_30M"].items()}))
    for t, r in summ["runs"].items():
        print(f"== {t}  checks: kind_mm {r['meta']['kind_mismatch']} snap_mm {r['meta']['snap_mismatch']} "
              f"epid_mm {r['meta']['epid_mismatch']} steps {r['meta']['steps_consistency']} "
              f"unfinished {r['meta']['unfinished_at_end']} pool_skips {r['meta']['pool_full_skips']}")
        for g, d in r["groups"].items():
            print(f"  {g:30s} " + " ".join(f"{k}:{v['n']}/{v['win_rate']}" for k, v in d.items() if k != "_invalid")
                  + f" inv:{d['_invalid']}")
        print("   pop outcomes full_new:", r["groups"]["full_new_start_lt_3000"]["population"]["outcomes"])


if __name__ == "__main__":
    main()
