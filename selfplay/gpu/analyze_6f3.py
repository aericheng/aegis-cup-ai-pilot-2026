# -*- coding: utf-8 -*-
"""6f 第 10 節（F3：w_collision 15 -> 45）的分析。只讀檔。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -I selfplay/gpu/analyze_6f3.py
讀法見 selfplay/gpu/DESIGN-6f.md 第 10.4 節。輸出 selfplay/out/gpu/eval6f3/f3_analysis.json 與 REPORT-6f-F3.md。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json
import pathlib
import sys
from collections import OrderedDict

REPO = pathlib.Path(__file__).resolve().parents[2]
GPU = REPO / "selfplay" / "out" / "gpu"
E3, E2 = GPU / "eval6f3", GPU / "eval6f2"
SEEDS = [10, 11, 12, 13, 14]
SNAPS = [288014336, 294010880, 300417024]
K = "korea_gylee20k_rg"
S_OPPS = ["sp5_50M", "sp2_100M"]
CATS = ["擊落對方", "被擊落", "相撞判贏", "相撞判輸", "自己墜地", "對方墜地", "逾時判贏", "逾時判輸", "其他"]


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


def load(root, run, snap, opp, n_want, problems):
    p = root / ("%s.%d__vs__%s" % (run, snap, opp)) / "results.json"
    if not p.is_file():
        problems.append("缺檔：%s" % p.parent.name)
        return []
    js = json.loads(p.read_text(encoding="utf-8"))
    if len(js.get("games", [])) != n_want or "errors" not in js or js["errors"]:
        problems.append("局數或 errors 不對：%s（%d）" % (p.parent.name, len(js.get("games", []))))
    return js.get("games", [])


def tally(games):
    c = OrderedDict((k, 0) for k in CATS)
    for g in games:
        c[classify(g)] += 1
    n = len(games)
    wins = sum(1 for g in games if g["result"] == 1)
    out = OrderedDict([("局數", n), ("贏", wins), ("勝率", wins / n if n else None)])
    out.update(c)
    out["相撞判輸率"] = c["相撞判輸"] / n if n else None
    out["相撞率"] = (c["相撞判輸"] + c["相撞判贏"]) / n if n else None
    out["被擊落率"] = c["被擊落"] / n if n else None
    out["擊落率"] = c["擊落對方"] / n if n else None
    out["逾時判贏率"] = c["逾時判贏"] / n if n else None
    return out


def mean(xs):
    return sum(xs) / len(xs)


def pc(x):
    return "—" if x is None else "%.1f%%" % (100.0 * x)


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    problems = []
    k20 = OrderedDict()
    s_row = OrderedDict()
    k20_snap = OrderedDict()
    for arm, s_root in (("F3", E3), ("F2", E2)):
        for seed in SEEDS:
            run = "%s_s%d" % (arm, seed)
            gk = []
            for snap in SNAPS:
                part = load(E3, run, snap, K, 100, problems)
                k20_snap["%s.%d" % (run, snap)] = tally(part)
                gk += part
            k20[run] = tally(gk)
            gs = []
            for snap in SNAPS:
                for opp in S_OPPS:
                    gs += load(s_root, run, snap, opp, 200, problems)
            s_row[run] = tally(gs)
    if problems:
        (E3 / "f3_analysis.json").write_text(
            json.dumps({"問題": problems, "結論": "資料檢查未過，不出結論"}, ensure_ascii=False, indent=1),
            encoding="utf-8", newline="\n")
        print("DATA CHECK FAILED (%d)" % len(problems))
        for p in problems[:20]:
            print(" -", p)
        return 2

    def arm_vals(arm, table, key):
        return [table["%s_s%d" % (arm, s)][key] for s in SEEDS]

    cl3, cl2 = arm_vals("F3", k20, "相撞判輸率"), arm_vals("F2", k20, "相撞判輸率")
    m3, m2 = mean(cl3), mean(cl2)
    lower = sum(1 for a, b in zip(cl3, cl2) if a < b)
    if m3 <= 0.5 * m2 and lower >= 4:
        verdict = "有效"
    elif m3 > 0.8 * m2 or lower < 3:
        verdict = "無效"
    else:
        verdict = "說不準"
    w3, w2 = mean(arm_vals("F3", k20, "勝率")), mean(arm_vals("F2", k20, "勝率"))
    sw3, sw2 = mean(arm_vals("F3", s_row, "勝率")), mean(arm_vals("F2", s_row, "勝率"))
    side_k = w3 >= w2
    side_s = sw3 >= sw2 - 0.05

    res = OrderedDict()
    res["資料檢查"] = "通過：對 20k 30 個檔各 100 局、對 S 60 個檔各 200 局、errors 皆空"
    res["判定"] = verdict
    res["相撞判輸率_F3平均"] = m3
    res["相撞判輸率_F2平均"] = m2
    res["F3較低的種子數"] = lower
    res["副作用_對20k勝率"] = OrderedDict([("F3平均", w3), ("F2平均", w2), ("通過", side_k)])
    res["副作用_對S勝率"] = OrderedDict([("F3平均", sw3), ("F2平均", sw2), ("通過", side_s)])
    res["對20k_每條300局"] = k20
    res["對S_每條1200局"] = s_row
    res["對20k_每個快照100局"] = k20_snap
    (E3 / "f3_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    L = ["# 6f-F3：相撞懲罰 15 → 45", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 10 節。本檔由 `selfplay/gpu/analyze_6f3.py` 產生。對 20k 的數字不是沒看過的對手的成績。", "",
         "## 判定", "",
         "- 對 20k 的相撞判輸率：F3 平均 %s、F2 平均 %s（F3 是 F2 的 %.2f 倍）；5 個種子裡 F3 較低的有 %d 個 → **%s**" % (
             pc(m3), pc(m2), (m3 / m2) if m2 else float("nan"), lower, verdict),
         "- 副作用（對 20k 的勝率，F3 不低於 F2）：F3 %s、F2 %s → %s" % (pc(w3), pc(w2), "通過" if side_k else "沒過"),
         "- 副作用（對 S 的勝率，F3 不比 F2 低超過 5 個百分點）：F3 %s、F2 %s → %s" % (pc(sw3), pc(sw2), "通過" if side_s else "沒過"),
         "", "## 對 20k（每條訓練 3 個快照共 300 局）", "",
         "| 訓練 | 贏 | 勝率 | " + " | ".join(CATS) + " | 相撞判輸率 | 相撞率 |", "|" + "---|" * (5 + len(CATS))]
    for seed in SEEDS:
        for arm in ("F3", "F2"):
            r = k20["%s_s%d" % (arm, seed)]
            L.append("| %s_s%d | %d | %s | %s | %s | %s |" % (arm, seed, r["贏"], pc(r["勝率"]),
                     " | ".join(str(r[k]) for k in CATS), pc(r["相撞判輸率"]), pc(r["相撞率"])))
    L += ["", "| 平均 | 勝率 | 相撞判輸率 | 相撞率 | 被擊落率 | 擊落率 | 逾時判贏率 |", "|---|---|---|---|---|---|---|"]
    for arm in ("F3", "F2"):
        L.append("| %s | %s |" % (arm, " | ".join(pc(mean(arm_vals(arm, k20, k))) for k in
                 ("勝率", "相撞判輸率", "相撞率", "被擊落率", "擊落率", "逾時判贏率"))))
    L += ["", "## 對量尺 S（每條訓練 3 個快照 × 2 個對手共 1,200 局；F2 用 `eval6f2/` 既有結果）", "",
          "| 訓練 | 勝率 | 擊落率 | 相撞率 | 相撞判輸率 |", "|---|---|---|---|---|"]
    for seed in SEEDS:
        for arm in ("F3", "F2"):
            r = s_row["%s_s%d" % (arm, seed)]
            L.append("| %s_s%d | %s | %s | %s | %s |" % (arm, seed, pc(r["勝率"]), pc(r["擊落率"]), pc(r["相撞率"]), pc(r["相撞判輸率"])))
    for arm in ("F3", "F2"):
        L.append("| %s 平均 | %s |" % (arm, " | ".join(pc(mean(arm_vals(arm, s_row, k))) for k in ("勝率", "擊落率", "相撞率", "相撞判輸率"))))
    L.append("")
    (E3 / "REPORT-6f-F3.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("OK", verdict, "F3 %.4f F2 %.4f lower %d | 20k win %.4f/%.4f | S win %.4f/%.4f" % (m3, m2, lower, w3, w2, sw3, sw2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
