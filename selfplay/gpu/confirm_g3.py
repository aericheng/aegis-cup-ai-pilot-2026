# -*- coding: utf-8 -*-
"""6f 第 18 節：被挑中的快照在沒用過的種子（編號 600 起；見 18.5）上重測，並照第 18.3 節的讀法出判定。只用 CPU。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/confirm_g3.py --run g3_s0 --snap 9000000 [--report-only]
輸出 selfplay/out/gpu/confirm6g3/：每場一個目錄（results.json），以及 REPORT-6g3-confirm-<run>.<snap>.md 與同名 .json。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import argparse
import json
import math
import pathlib
import re
import subprocess
import sys
import time
from collections import OrderedDict

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "selfplay" / "out" / "gpu" / "confirm6g3"
K = "korea_gylee20k_rg"
SEED0 = 600
OPPS = OrderedDict([
    (K, (K, 200)),
    ("sp5_50M", ("sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard", 100)),
    ("sp2_100M", ("sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard", 100)),
])
F2 = "selfplay/out/gpu/train6f2/F2_s18/pool/snap_000300417024.npz"
CATS = ["擊落對方", "被擊落", "相撞判贏", "相撞判輸", "自己墜地", "對方墜地", "逾時判贏", "逾時判輸", "其他"]


def classify(g):
    r, res = g.get("reason"), g.get("result")
    if r == "kill":
        return "擊落對方" if (g.get("kill") and res == 1) else ("被擊落" if (g.get("killed") and res == -1) else "其他")
    if r == "collision":
        return "相撞判贏" if res == 1 else ("相撞判輸" if res == -1 else "其他")
    if r == "crash":
        lc, ec = bool(g.get("learner_crashed")), bool(g.get("enemy_crashed"))
        return "自己墜地" if (lc and not ec) else ("對方墜地" if (ec and not lc) else "其他")
    if r == "timeout":
        return "逾時判贏" if res == 1 else ("逾時判輸" if res == -1 else "其他")
    return "其他"


def load(ed, n_games):
    p = ed / "results.json"
    if not p.is_file():
        return None
    js = json.loads(p.read_text(encoding="utf-8"))
    if len(js.get("games", [])) != n_games or js.get("errors"):
        return None
    return js["games"]


def tally(games):
    cnt = OrderedDict((k, 0) for k in CATS)
    for g in games:
        cnt[classify(g)] += 1
    return OrderedDict([("局數", len(games)), ("贏", sum(1 for g in games if g["result"] == 1)), ("九類", cnt)])


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--snap", type=int, required=True, help="target step; the first pool snapshot >= this is used")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--seed0", type=int, default=600, help="first seed index; >= 1000 goes through trace_seeds2k.py (section 26)")
    a = ap.parse_args()
    global SEED0
    SEED0 = a.seed0
    tracer = "selfplay/gpu/trace_seeds2k.py" if SEED0 >= 1000 else "selfplay/diag6/trace.py"
    OUT.mkdir(parents=True, exist_ok=True)
    pool = REPO / "selfplay" / "out" / a.run / "pool"
    have = sorted(int(m.group(1)) for f in pool.glob("snap_*.npz") for m in [re.fullmatch(r"snap_(\d+)\.npz", f.name)] if m)
    s = [x for x in have if x >= a.snap][0]
    models = OrderedDict([
        ("%s.%d" % (a.run, s), "%s=selfplay/out/%s/pool/snap_%012d.npz+guard" % (a.run, a.run, s)),
        ("F2_s18.300417024", "F2_s18=%s+guard" % F2),
    ])
    fails = 0
    if not a.report_only:
        for opp, (spec, n_seeds) in OPPS.items():
            for mname, mspec in models.items():
                name = "%s__vs__%s__seed%d" % (mname, opp, SEED0)
                ed = OUT / name
                if load(ed, 2 * n_seeds) is not None:
                    continue
                if ed.exists():
                    ed.rename(OUT / ("_stale.%s.%s" % (name, time.strftime("%H%M%S"))))
                cmd = [sys.executable, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3400",
                       "--label", "6g3c-%s" % name, "--", sys.executable, "-B", tracer, "--run", name,
                       "--L", mspec, "--E", spec, "--n-seeds", str(n_seeds), "--seed-start", str(SEED0),
                       "--workers", "12", "--out-root", str(OUT)]
                t0 = time.time()
                r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
                ok = r.returncode == 0 and load(ed, 2 * n_seeds) is not None
                if ok:
                    for f in ed.glob("*.npz"):
                        f.unlink()
                else:
                    fails += 1
                print("[%s] %s: rc %d wall %.1f min -> %s" % (time.strftime("%H:%M:%S"), name, r.returncode,
                                                             (time.time() - t0) / 60, "ok" if ok else "FAILED"), flush=True)

    res = OrderedDict()
    missing = []
    for mname in models:
        row = OrderedDict()
        for opp, (_, n_seeds) in OPPS.items():
            g = load(OUT / ("%s__vs__%s__seed%d" % (mname, opp, SEED0)), 2 * n_seeds)
            if g is None:
                missing.append("%s vs %s" % (mname, opp))
            row[opp] = tally(g) if g is not None else None
        res[mname] = row
    cand, base = list(models)
    verdict = "資料不齊，不出判定"
    main_ = None
    if not missing:
        c, b = res[cand], res[base]
        wr = c[K]["贏"] / c[K]["局數"]
        kr = c[K]["九類"]["擊落對方"] / c[K]["局數"]
        lo, hi = wilson(c[K]["贏"], c[K]["局數"])
        sr = sum(c[o]["贏"] for o in ("sp5_50M", "sp2_100M")) / sum(c[o]["局數"] for o in ("sp5_50M", "sp2_100M"))
        bs = sum(b[o]["贏"] for o in ("sp5_50M", "sp2_100M")) / sum(b[o]["局數"] for o in ("sp5_50M", "sp2_100M"))
        ok = wr >= 0.80 and kr >= 0.15 and sr >= bs - 0.05
        verdict = "通過" if ok else "不通過"
        if ok and lo < 0.75:
            verdict += "（邊緣：勝率 95% 區間下界低於 75%）"
        main_ = OrderedDict([("對20k勝率", wr), ("對20k勝率95%區間", [lo, hi]), ("對20k擊落率", kr), ("對S勝率", sr),
                             ("F2_s18對S勝率_同種子", bs), ("F2_s18對20k勝率_同種子", b[K]["贏"] / b[K]["局數"])])
    out = OrderedDict([("種子起點", SEED0), ("結果", res), ("缺的評估", missing), ("主指標", main_), ("判定", verdict)])
    stem = "REPORT-6g3-confirm%s-%s" % ("" if SEED0 == 600 else "-seed%d" % SEED0, cand)
    (OUT / (stem + ".json")).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    L = ["# 6f 第 18 節：被挑中的快照在沒用過的種子上重測", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 18 節。本檔由 `selfplay/gpu/confirm_g3.py` 產生。"
         "種子從 %d 起；20k 是訓練對手，對它的勝率是訓練成績。" % SEED0, "", "## 判定", "", "- **%s**" % verdict]
    if main_:
        L.append("- `%s`：對 20k 勝率 %.1f%%（95%% 區間 %.1f%%–%.1f%%）、擊落對方 %.1f%%；對 S 勝率 %.1f%%（`F2_s18` 同一批種子 %.1f%%）；"
                 "`F2_s18` 同一批種子對 20k 勝率 %.1f%%" % (cand, 100 * main_["對20k勝率"], 100 * main_["對20k勝率95%區間"][0],
                                                   100 * main_["對20k勝率95%區間"][1], 100 * main_["對20k擊落率"],
                                                   100 * main_["對S勝率"], 100 * main_["F2_s18對S勝率_同種子"],
                                                   100 * main_["F2_s18對20k勝率_同種子"]))
    L += ["", "## 各場", "", "| 模型 | 對手 | 局數 | 勝率 | " + " | ".join(CATS) + " |", "|" + "---|" * (4 + len(CATS))]
    for mname, row in res.items():
        for opp, x in row.items():
            if x is None:
                L.append("| %s | %s | — |" % (mname, opp) + " — |" * (1 + len(CATS)))
            else:
                L.append("| %s | %s | %d | %.1f%% | %s |" % (mname, opp, x["局數"], 100.0 * x["贏"] / x["局數"],
                                                          " | ".join(str(x["九類"][c]) for c in CATS)))
    L.append("")
    (OUT / (stem + ".md")).write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("VERDICT", verdict, "missing", len(missing), "fails", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
