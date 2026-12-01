# -*- coding: utf-8 -*-
"""6f 第 16 節：G1 後半（5,000／6,000 萬步快照）輸給 20k 的局是怎麼輸的。只用 CPU、不訓練。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/diag_g1_loss.py [--report-only]
輸出 selfplay/out/gpu/diag6g1_loss/：每場一個目錄（results.json＋每局軌跡 npz）、REPORT-6g1-loss.md、loss_analysis.json。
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
from analyze_6f_shot import TYPES, fire_idx, game_type, sample_class  # noqa: E402

GPU = REPO / "selfplay" / "out" / "gpu"
OUT = GPU / "diag6g1_loss"
K = "korea_gylee20k_rg"
N_SEEDS = 50
RUN = "g1_s0"
SNAPS = [50000000, 60000000]
for _i, _a in enumerate(sys.argv):      # --run NAME --snaps A,B
    if _a == "--run":
        RUN = sys.argv[_i + 1]
    if _a == "--snaps":
        SNAPS = [int(x) for x in sys.argv[_i + 1].split(",")]
SFX = "" if RUN == "g1_s0" else "-" + RUN
# group -> list of (trajectory dir, original results.json to reproduce)
GROUPS = OrderedDict([
    ("G1後半", [(OUT / ("%s.%d__vs__%s" % (RUN, s, K)), GPU / "eval6g1" / ("%s.%d__vs__%s" % (RUN, s, K))) for s in SNAPS]),
    ("F2_s18", [(GPU / "diag6f_shot" / ("F2_s18.300417024__vs__%s" % K),
                 GPU / "eval6f_20k15" / ("F2_s18.300417024__vs__%s" % K))]),
])


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def complete(ed):
    p = ed / "results.json"
    if not p.is_file():
        return False
    js = json.loads(p.read_text(encoding="utf-8"))
    return len(js.get("games", [])) == 2 * N_SEEDS and not js.get("errors") and len(list(ed.glob("*.npz"))) == 2 * N_SEEDS


def run_all():
    fails = 0
    for s in SNAPS:
        name = "%s.%d__vs__%s" % (RUN, s, K)
        ed = OUT / name
        if complete(ed):
            continue
        if ed.exists():
            ed.rename(OUT / ("_stale.%s.%s" % (name, time.strftime("%H%M%S"))))
        snap = "selfplay/out/%s/pool/snap_%012d.npz" % (RUN, s)
        cmd = [sys.executable, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
               "--label", "6g1loss-%s" % name, "--", sys.executable, "-B", "selfplay/diag6/trace.py", "--run", name,
               "--L", "%s=%s+guard" % (RUN, snap), "--E", K, "--n-seeds", str(N_SEEDS), "--seed-start", "0",
               "--workers", "12", "--out-root", str(OUT)]
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = r.returncode == 0 and complete(ed)
        fails += not ok
        log("%s: rc %d wall %.1f min -> %s" % (name, r.returncode, (time.time() - t0) / 60, "ok" if ok else "FAILED"))
    return fails


def med(xs):
    return float(np.median(xs)) if len(xs) else None


def analyze(group):
    n_games = n_diff = 0
    problems = []
    cats = OrderedDict()
    loss = []           # per game: dict
    my_kill_types = []
    to = []             # timeout games: (result, t_att_l, t_att_e, s_l, s_e)
    for ed, orig in GROUPS[group]:
        games = json.loads((ed / "results.json").read_text(encoding="utf-8"))["games"]
        og = json.loads((orig / "results.json").read_text(encoding="utf-8"))["games"]
        omap = {(g["seed"], g["seat"]): (g["result"], g["reason"]) for g in og}
        if len(games) != len(og):
            problems.append("局數不同：%s" % ed.name)
        for g in games:
            n_games += 1
            if omap.get((g["seed"], g["seat"])) != (g["result"], g["reason"]):
                n_diff += 1
            cat = classify(g)
            cats[cat] = cats.get(cat, 0) + 1
            if g["reason"] == "timeout":
                to.append((g["result"], g["t_att_learner"], g["t_att_enemy"], g["s_learner"], g["s_enemy"]))
            tp = ed / ("%s_%s.npz" % (g["seat"], g["seed"]))
            if not tp.is_file():
                problems.append("缺軌跡：%s/%s" % (ed.name, tp.name))
                continue
            with np.load(tp) as z:
                c = cols(z["S"])
            ie, il = fire_idx(c["att_e"]), fire_idx(c["att_l"])
            if cat in ("被擊落", "逾時判輸"):
                d = OrderedDict([("類別", cat), ("對方開火取樣點", int(len(ie))), ("對方累計咬住秒", g["t_att_enemy"]),
                                 ("我方累計咬住秒", g["t_att_learner"])])
                if len(ie):
                    d["型態"] = game_type(sample_class(c["ata_l"][ie]))
                    d["第一次開火秒"] = float(c["t"][ie[0]])
                    d["開火時我方高度中位"] = float(np.median(c["alt_l"][ie]))
                else:
                    d["型態"] = None
                loss.append(d)
            elif cat == "擊落對方" and len(il):
                my_kill_types.append(game_type(sample_class(c["ata_e"][il])))

    def tc(rows):
        return OrderedDict((k, sum(1 for r in rows if r == k)) for k in TYPES)

    out = OrderedDict([("局數", n_games), ("重現不一致", n_diff), ("問題", problems), ("九類", cats)])
    for label, sel in (("被擊落", ["被擊落"]), ("逾時判輸", ["逾時判輸"]), ("合計", ["被擊落", "逾時判輸"])):
        rows = [d for d in loss if d["類別"] in sel]
        has = [d for d in rows if d["型態"]]
        out[label] = OrderedDict([
            ("局數", len(rows)), ("有對方開火取樣點的局數", len(has)), ("型態", tc([d["型態"] for d in has])),
            ("第一次開火秒_中位", med([d["第一次開火秒"] for d in has])),
            ("第一次開火在60秒內的局數", sum(1 for d in has if d["第一次開火秒"] <= 60.0)),
            ("開火時我方高度_中位", med([d["開火時我方高度中位"] for d in has])),
            ("對方累計咬住秒_中位", med([d["對方累計咬住秒"] for d in rows])),
            ("我方累計咬住秒_中位", med([d["我方累計咬住秒"] for d in rows])),
        ])
    out["我方擊落對方的型態"] = tc(my_kill_types)
    tw = [x for x in to if x[0] == 1]
    tl = [x for x in to if x[0] == -1]
    out["逾時局"] = OrderedDict([
        ("局數", len(to)),
        ("與分數高者贏一致", sum(1 for x in to if (x[3] > x[4]) == (x[0] == 1))),
        ("與咬住秒數多者贏一致", sum(1 for x in to if x[1] != x[2] and (x[1] > x[2]) == (x[0] == 1))),
        ("雙方咬住秒數相同的局數", sum(1 for x in to if x[1] == x[2])),
        ("判贏局_對方咬住秒_中位", med([x[2] for x in tw])), ("判贏局_我方咬住秒_中位", med([x[1] for x in tw])),
        ("判輸局_對方咬住秒_中位", med([x[2] for x in tl])), ("判輸局_我方咬住秒_中位", med([x[1] for x in tl])),
        ("判贏局_對方咬住秒為0的局數", sum(1 for x in tw if x[2] == 0)), ("判贏局數", len(tw)), ("判輸局數", len(tl)),
    ])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0 if "--report-only" in sys.argv else run_all()
    res = OrderedDict((g, analyze(g)) for g in GROUPS)
    m = res["G1後半"]
    has = m["合計"]["有對方開火取樣點的局數"]
    if fails or m["問題"] or m["局數"] != 200:
        verdict = "資料不齊，不出結論"
    elif m["重現不一致"] > 0.05 * m["局數"]:
        verdict = "重現不一致超過 5%，不出結論"
    else:
        top = max(m["合計"]["型態"].items(), key=lambda kv: kv[1])
        verdict = ("主要型態是%s" % top[0]) if has and top[1] >= 0.6 * has else "沒有主要型態"
    res["主讀法"] = verdict
    (OUT / ("loss_analysis%s.json" % SFX)).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    f = lambda x: "—" if x is None else "%.1f" % x
    L = ["# 6f 第 16 節：G1 後半輸給 20k 的局是怎麼輸的", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 16 節。本檔由 `selfplay/gpu/diag_g1_loss.py` 產生。", "",
         "## 主讀法", "", "- **%s**（被擊落＋逾時判輸、有對方開火取樣點的 %d 局：%s）" % (
             verdict, has, "、".join("%s %d" % kv for kv in m["合計"]["型態"].items())), ""]
    for g, r in res.items():
        if g == "主讀法":
            continue
        L += ["## %s（%d 局；重現不一致 %d 局）" % (g if g != "G1後半" else "%s %s" % (RUN, SNAPS), r["局數"], r["重現不一致"]), "",
              "九類：" + "、".join("%s %d" % kv for kv in r["九類"].items()), "",
              "| 輸法 | 局數 | 有開火取樣 | " + " | ".join(TYPES) + " | 第一次開火秒（中位） | 60 秒內 | 開火時我方高度（中位，公尺） | 對方咬住秒（中位） | 我方咬住秒（中位） |",
              "|" + "---|" * (8 + len(TYPES))]
        for label in ("被擊落", "逾時判輸", "合計"):
            x = r[label]
            L.append("| %s | %d | %d | %s | %s | %d | %s | %s | %s |" % (
                label, x["局數"], x["有對方開火取樣點的局數"], " | ".join(str(x["型態"][k]) for k in TYPES),
                f(x["第一次開火秒_中位"]), x["第一次開火在60秒內的局數"], f(x["開火時我方高度_中位"]),
                f(x["對方累計咬住秒_中位"]), f(x["我方累計咬住秒_中位"])))
        t = r["逾時局"]
        L += ["", "- 我方擊落對方的局（依我方開火時對方機頭夾角）：" + "、".join("%s %d" % kv for kv in r["我方擊落對方的型態"].items()),
              "- 逾時局 %d 局：勝負與「分數高者贏」一致 %d 局；與「咬住秒數多者贏」一致 %d 局（另有 %d 局雙方秒數相同）" % (
                  t["局數"], t["與分數高者贏一致"], t["與咬住秒數多者贏一致"], t["雙方咬住秒數相同的局數"]),
              "- 逾時判贏 %d 局：對方咬住秒中位 %s、我方 %s；其中對方咬住秒為 0 的有 %d 局" % (
                  t["判贏局數"], f(t["判贏局_對方咬住秒_中位"]), f(t["判贏局_我方咬住秒_中位"]), t["判贏局_對方咬住秒為0的局數"]),
              "- 逾時判輸 %d 局：對方咬住秒中位 %s、我方 %s" % (
                  t["判輸局數"], f(t["判輸局_對方咬住秒_中位"]), f(t["判輸局_我方咬住秒_中位"])), ""]
    (OUT / ("REPORT-6g1-loss%s.md" % SFX)).write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("VERDICT", verdict, "fails", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
