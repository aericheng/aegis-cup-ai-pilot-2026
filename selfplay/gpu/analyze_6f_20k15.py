# -*- coding: utf-8 -*-
"""6f 第 11 節：15 條現行訓練對 20k 各自怎麼輸。只讀檔。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -I selfplay/gpu/analyze_6f_20k15.py
讀法見 selfplay/gpu/DESIGN-6f.md 第 11.3 節。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json
import pathlib
import sys
from collections import OrderedDict

REPO = pathlib.Path(__file__).resolve().parents[2]
GPU = REPO / "selfplay" / "out" / "gpu"
OUT = GPU / "eval6f_20k15"
SRC = OrderedDict()
for s in range(5, 10):
    SRC["Q0_s%d" % s] = OUT
for s in range(10, 15):
    SRC["F2_s%d" % s] = GPU / "eval6f3"
for s in range(15, 20):
    SRC["F2_s%d" % s] = OUT
SNAPS = [288014336, 294010880, 300417024]
K = "korea_gylee20k_rg"
CATS = ["擊落對方", "被擊落", "相撞判贏", "相撞判輸", "自己墜地", "對方墜地", "逾時判贏", "逾時判輸", "其他"]
LOSS = ["被擊落", "相撞判輸", "自己墜地", "逾時判輸"]


def classify(g):
    r, res = g.get("reason"), g.get("result")
    if r == "kill":
        if g.get("kill") and res == 1:
            return "擊落對方"
        if g.get("killed") and res == -1:
            return "被擊落"
        return "其他"
    if r == "collision":
        return "相撞判贏" if res == 1 else ("相撞判輸" if res == -1 else "其他")
    if r == "crash":
        lc, ec = bool(g.get("learner_crashed")), bool(g.get("enemy_crashed"))
        if lc and not ec:
            return "自己墜地"
        if ec and not lc:
            return "對方墜地"
        return "其他"
    if r == "timeout":
        return "逾時判贏" if res == 1 else ("逾時判輸" if res == -1 else "其他")
    return "其他"


def pc(x):
    return "—" if x is None else "%.1f%%" % (100.0 * x)


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    problems = []
    rows = OrderedDict()
    for run, root in SRC.items():
        cnt = OrderedDict((k, 0) for k in CATS)
        n = wins = losses = 0
        seen = set()
        for snap in SNAPS:
            p = root / ("%s.%d__vs__%s" % (run, snap, K)) / "results.json"
            if not p.is_file():
                problems.append("缺檔：%s" % p.parent.name)
                continue
            js = json.loads(p.read_text(encoding="utf-8"))
            games = js.get("games", [])
            if len(games) != 100 or "errors" not in js or js["errors"]:
                problems.append("局數或 errors 不對：%s（%d）" % (p.parent.name, len(games)))
            for g in games:
                key = (snap, g["seed"], g["seat"])
                if key in seen or g.get("left") != run or g.get("opponent") != K:
                    problems.append("重複或標籤不符：%s %s" % (p.parent.name, key))
                seen.add(key)
                cnt[classify(g)] += 1
                n += 1
                wins += g["result"] == 1
                losses += g["result"] == -1
        top = sorted(LOSS, key=lambda k: -cnt[k])
        main_loss = top[0] if cnt[top[0]] > cnt[top[1]] else None
        r = OrderedDict([("局數", n), ("贏", wins), ("輸", losses), ("勝率", wins / n if n else None)])
        r.update(cnt)
        r["最大宗輸法"] = main_loss
        rows[run] = r
    if problems:
        (OUT / "analysis_20k15.json").write_text(
            json.dumps({"問題": problems, "結論": "資料檢查未過，不出結論"}, ensure_ascii=False, indent=1),
            encoding="utf-8", newline="\n")
        print("DATA CHECK FAILED (%d)" % len(problems))
        for p in problems[:20]:
            print(" -", p)
        return 2

    tot_loss = OrderedDict((k, sum(r[k] for r in rows.values())) for k in LOSS)
    all_losses = sum(r["輸"] for r in rows.values())
    n_main = OrderedDict((k, sum(1 for r in rows.values() if r["最大宗輸法"] == k)) for k in LOSS)
    n_main["並列"] = sum(1 for r in rows.values() if r["最大宗輸法"] is None)
    best = max(LOSS, key=lambda k: n_main[k])
    share = tot_loss[best] / all_losses if all_losses else 0.0
    common = n_main[best] >= 10 and share >= 0.5
    verdict = ("有共通輸法：%s" % best) if common else "沒有共通輸法"

    res = OrderedDict()
    res["資料檢查"] = "通過：15 條 × 3 個快照共 45 個檔各 100 局、errors 皆空、無重複"
    res["判定"] = verdict
    res["最大宗輸法的條數"] = n_main
    res["四種輸法合計局數"] = tot_loss
    res["合計輸局"] = all_losses
    res["條數最多的輸法佔合計輸局"] = OrderedDict([("輸法", best), ("比例", share)])
    res["每條"] = rows
    (OUT / "analysis_20k15.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    L = ["# 6f 第 11 節：15 條現行訓練對 20k 各自怎麼輸", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 11 節。本檔由 `selfplay/gpu/analyze_6f_20k15.py` 產生。每條 3 個快照共 300 局。對 20k 的數字不是沒看過的對手的成績。", "",
         "## 判定", "",
         "- **%s**" % verdict,
         "- 最大宗輸法的條數：" + "、".join("%s %d 條" % (k, v) for k, v in n_main.items()),
         "- 15 條合計輸 %d 局：" % all_losses + "、".join("%s %d 局（%s）" % (k, tot_loss[k], pc(tot_loss[k] / all_losses)) for k in LOSS),
         "", "## 每條訓練（只回報；依勝率由高到低）", "",
         "| 訓練 | 勝率 | " + " | ".join(CATS) + " | 最大宗輸法 |", "|" + "---|" * (3 + len(CATS))]
    for run, r in sorted(rows.items(), key=lambda kv: -kv[1]["勝率"]):
        L.append("| %s | %s | %s | %s |" % (run, pc(r["勝率"]), " | ".join(str(r[k]) for k in CATS), r["最大宗輸法"] or "並列"))
    n_all = sum(r["局數"] for r in rows.values())
    L.append("| 合計 %d 局 | %s | %s | |" % (n_all, pc(sum(r["贏"] for r in rows.values()) / n_all),
             " | ".join(str(sum(r[k] for r in rows.values())) for k in CATS)))
    L.append("")
    (OUT / "REPORT-6f-20k15.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("OK", verdict, dict(n_main), "share %.3f" % share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
