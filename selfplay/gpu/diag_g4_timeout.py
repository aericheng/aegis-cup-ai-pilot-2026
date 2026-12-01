# -*- coding: utf-8 -*-
"""6f 第 21 節：逾時判贏的局裡，我方各狀態佔整局時間的比例。只用 CPU。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/diag_g4_timeout.py [--report-only]
輸出：selfplay/out/gpu/diag6g4_timeout/（對局與軌跡、REPORT-6g4-timeout.md/.json）
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json
import pathlib
import subprocess
import sys
import time
from collections import OrderedDict

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "selfplay" / "gpu"))
from analyze_6f_20k import classify, cols  # noqa: E402

GPU = REPO / "selfplay" / "out" / "gpu"
OUT = GPU / "diag6g4_timeout"
K = "korea_gylee20k_rg"
SEED0, N_SEEDS = 600, 50
MODELS = OrderedDict([("g3_s2", 9000000), ("g4_s1", 11000000)])
DMIN, DMAX = 500.0 * 0.3048, 3000.0 * 0.3048       # arena/config.py:136-137
IDLE_A, ENGAGE_B = 0.40, 0.30                      # section 21.2


def name(run, snap):
    return "%s.%d__vs__%s__seed%d" % (run, snap, K, SEED0)


def complete(ed):
    p = ed / "results.json"
    if not p.is_file():
        return False
    js = json.loads(p.read_text(encoding="utf-8"))
    return len(js.get("games", [])) == 2 * N_SEEDS and not js.get("errors") and len(list(ed.glob("*.npz"))) == 2 * N_SEEDS


def run_all():
    fails = 0
    for run, snap in MODELS.items():
        ed = OUT / name(run, snap)
        if complete(ed):
            continue
        if ed.exists():
            ed.rename(OUT / ("_stale.%s.%s" % (ed.name, time.strftime("%H%M%S"))))
        cmd = [sys.executable, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
               "--label", "6g4to-%s" % run, "--", sys.executable, "-B", "selfplay/diag6/trace.py", "--run", ed.name,
               "--L", "%s=selfplay/out/%s/pool/snap_%012d.npz+guard" % (run, run, snap), "--E", K,
               "--n-seeds", str(N_SEEDS), "--seed-start", str(SEED0), "--workers", "12", "--out-root", str(OUT)]
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = r.returncode == 0 and complete(ed)
        fails += not ok
        print("[%s] %s: rc %d wall %.1f min -> %s" % (time.strftime("%H:%M:%S"), ed.name, r.returncode,
                                                     (time.time() - t0) / 60, "ok" if ok else "FAILED"), flush=True)
    return fails


def game_row(c, g):
    inr = (c["d"] >= DMIN) & (c["d"] <= DMAX)
    return OrderedDict([
        ("沒人接戰", float(np.mean(np.minimum(c["ata_l"], c["ata_e"]) > 30.0))),
        ("我方接戰", float(np.mean((c["ata_l"] <= 30.0) & inr))),
        ("接近開火", float(np.mean((c["ata_l"] <= 5.0) & inr))),
        ("距離過遠", float(np.mean(c["d"] > DMAX))),
        ("距離過近", float(np.mean(c["d"] < DMIN))),
        ("對方機頭30度內", float(np.mean(c["ata_e"] <= 30.0))),
        ("我方機頭30度內", float(np.mean(c["ata_l"] <= 30.0))),
        ("我方累計開火秒", float(g["t_att_learner"])),
        ("對方累計開火秒", float(g["t_att_enemy"])),
    ])


def med(rows, k):
    return float(np.median([r[k] for r in rows])) if rows else None


def q(rows, k, p):
    return float(np.percentile([r[k] for r in rows], p)) if rows else None


def analyze():
    res, pooled, problems = OrderedDict(), [], []
    for run, snap in MODELS.items():
        ed = OUT / name(run, snap)
        games = json.loads((ed / "results.json").read_text(encoding="utf-8"))["games"]
        og = json.loads((GPU / "confirm6g3" / ed.name / "results.json").read_text(encoding="utf-8"))["games"]
        omap = {(g["seed"], g["seat"]): (g["result"], g["reason"]) for g in og}
        n_diff = sum(1 for g in games if omap.get((g["seed"], g["seat"])) != (g["result"], g["reason"]))
        cats, rows = OrderedDict(), []
        for g in games:
            cat = classify(g)
            cats[cat] = cats.get(cat, 0) + 1
            if cat != "逾時判贏":
                continue
            tp = ed / ("%s_%s.npz" % (g["seat"], g["seed"]))
            if not tp.is_file():
                problems.append("缺軌跡：%s" % tp.name)
                continue
            with np.load(tp) as z:
                rows.append(game_row(cols(z["S"]), g))
        pooled += rows
        res[run] = OrderedDict([("快照", snap), ("局數", len(games)), ("與確認階段同種子結果不同的局數", n_diff),
                                ("九類", cats), ("逾時判贏局數", len(rows)), ("rows", rows)])
    return res, pooled, problems


def summ(rows):
    keys = list(rows[0].keys()) if rows else []
    return OrderedDict((k, OrderedDict([("中位數", med(rows, k)), ("第25百分位", q(rows, k, 25)), ("第75百分位", q(rows, k, 75))]))
                       for k in keys)


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0 if "--report-only" in sys.argv else run_all()
    res, pooled, problems = analyze()
    ps = summ(pooled)
    idle, eng = ps["沒人接戰"]["中位數"], ps["我方接戰"]["中位數"]
    verdict = "A" if idle >= IDLE_A else ("B" if eng >= ENGAGE_B else "C")
    out = OrderedDict([("判定", verdict), ("合併逾時判贏局數", len(pooled)), ("合併", ps), ("問題", problems), ("fails", fails)])
    for run, r in res.items():
        s = summ(r["rows"])
        t = [x["我方累計開火秒"] for x in r["rows"]]
        out[run] = OrderedDict([(k, v) for k, v in r.items() if k != "rows"])
        out[run]["各狀態"] = s
        out[run]["我方累計開火秒分布"] = OrderedDict([("0", sum(1 for x in t if x == 0)), ("0–1", sum(1 for x in t if 0 < x < 1)),
                                                 ("1–2", sum(1 for x in t if 1 <= x < 2)), ("2–3", sum(1 for x in t if 2 <= x < 3))])
        iv = s["沒人接戰"]["中位數"]
        out[run]["單獨判定"] = "A" if iv >= IDLE_A else ("B" if s["我方接戰"]["中位數"] >= ENGAGE_B else "C")
    (OUT / "REPORT-6g4-timeout.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    L = ["# 6f 第 21 節：逾時判贏的局裡我方為什麼沒擊落", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 21 節。本檔由 `selfplay/gpu/diag_g4_timeout.py` 產生。", "",
         "## 判定", "", "- **%s**（合併 %d 局逾時判贏：沒人接戰中位數 %.1f%%、我方接戰中位數 %.1f%%）" % (verdict, len(pooled), 100 * idle, 100 * eng), ""]
    for label, s, extra in [("合併", ps, "")] + [(run, out[run]["各狀態"], "；單獨判定 %s；與確認階段結果不同 %d 局；開火秒分布 %s" % (
            out[run]["單獨判定"], out[run]["與確認階段同種子結果不同的局數"], json.dumps(out[run]["我方累計開火秒分布"], ensure_ascii=False))) for run in res]:
        L += ["## %s%s" % (label, extra), "", "| 狀態 | 中位數 | 第 25 百分位 | 第 75 百分位 |", "|---|---|---|---|"]
        for k, v in s.items():
            f = "%.2f 秒" if "秒" in k else "%.1f%%"
            m = 1 if "秒" in k else 100
            L.append("| %s | %s | %s | %s |" % (k, f % (m * v["中位數"]), f % (m * v["第25百分位"]), f % (m * v["第75百分位"])))
        L.append("")
    if problems:
        L += ["## 問題", ""] + ["- " + x for x in problems] + [""]
    (OUT / "REPORT-6g4-timeout.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("VERDICT %s pooled %d idle %.3f engage %.3f problems %d fails %d" % (verdict, len(pooled), idle, eng, len(problems), fails))
    return 1 if (fails or problems) else 0


if __name__ == "__main__":
    sys.exit(main())
