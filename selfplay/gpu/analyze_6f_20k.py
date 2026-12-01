# -*- coding: utf-8 -*-
"""6f 第 9 節：F2_s18 對 20k（與對照組 S）的逐局軌跡分析。只讀檔。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -I selfplay/gpu/analyze_6f_20k.py
設計與事先寫好的讀法見 selfplay/gpu/DESIGN-6f.md 第 9 節。

軌跡 npz 的 S 陣列（selfplay/diag6/trace.py:245-260），每 0.1 秒一列：
  [t] + L 方 16 欄 + L 動作 + E 方 16 欄 + E 動作 + [距離, 相對位置 3 欄, tapL, tapE]
  每方 16 欄裡：第 0 欄高度(m)、第 13 欄機頭與對方的夾角(度)、第 14 欄累計咬住秒數、第 15 欄地面保護是否介入。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json
import pathlib
import sys
from collections import OrderedDict

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6f_20k"
ORIG = REPO / "selfplay" / "out" / "gpu" / "eval6f_deliver" / "F2_s18.300417024__vs__korea_gylee20k_rg" / "results.json"
MATCHUPS = [("20k", "korea_gylee20k_rg", 400), ("sp5_50M", "sp5_50M", 200), ("sp2_100M", "sp2_100M", 200)]
R_MIN, R_MAX = 500.0 * 0.3048, 3000.0 * 0.3048
CATS = ["擊落對方", "被擊落", "相撞判贏", "相撞判輸", "自己墜地", "對方墜地", "逾時判贏", "逾時判輸", "其他"]
GEO = ["對頭互衝", "我方朝對方衝", "對方朝我方衝", "都沒朝著對方"]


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


def q(xs, p):
    return None if len(xs) == 0 else float(np.percentile(np.asarray(xs, np.float64), p))


def dist(xs):
    return OrderedDict([("n", len(xs)), ("p10", q(xs, 10)), ("p50", q(xs, 50)), ("p90", q(xs, 90))])


def cols(S):
    na = (S.shape[1] - 39) // 2
    assert 1 + 2 * (16 + na) + 6 == S.shape[1], S.shape
    lo, eo = 1, 1 + 16 + na
    do = 1 + 2 * (16 + na)
    return {"t": S[:, 0], "ata_l": np.abs(S[:, lo + 13]), "att_l": S[:, lo + 14], "guard_l": S[:, lo + 15],
            "ata_e": np.abs(S[:, eo + 13]), "att_e": S[:, eo + 14], "alt_l": S[:, lo], "alt_e": S[:, eo],
            "d": S[:, do]}


def geo_class(al, ae):
    if al < 45 and ae < 45:
        return "對頭互衝"
    if al < 45:
        return "我方朝對方衝"
    if ae < 45:
        return "對方朝我方衝"
    return "都沒朝著對方"


def collision_row(c, g):
    n = len(c["t"])
    i2, i5 = max(0, n - 1 - 20), max(0, n - 1 - 50)
    d = c["d"]
    # 之前有沒有擦身而過：距離曾低於 300 m，之後又拉開到 600 m 以上（在最後 5 秒之前）
    passed = False
    below = np.where(d[:i5] < 300.0)[0]
    if len(below):
        passed = bool(np.any(d[below[0]:i5] > 600.0))
    return OrderedDict([
        ("seed", g["seed"]), ("seat", g["seat"]), ("length_s", g["length_s"]),
        ("類別", geo_class(float(c["ata_l"][i2]), float(c["ata_e"][i2]))),
        ("ata_l_2s", float(c["ata_l"][i2])), ("ata_e_2s", float(c["ata_e"][i2])),
        ("ata_l_5s", float(c["ata_l"][i5])), ("ata_e_5s", float(c["ata_e"][i5])),
        ("d_5s", float(d[i5])), ("d_2s", float(d[i2])), ("d_last", float(d[-1])),
        ("closing_mps_last2s", float((d[i2] - d[-1]) / max(1e-9, c["t"][-1] - c["t"][i2]))),
        ("guard_last2s", bool(np.any(c["guard_l"][i2:] > 0))),
        ("alt_l_last", float(c["alt_l"][-1])),
        ("passed_before", passed),
        ("s_learner", g["s_learner"]), ("s_enemy", g["s_enemy"]),
        ("t_att_learner", g["t_att_learner"]), ("t_att_enemy", g["t_att_enemy"]),
    ])


def coll_summary(rows):
    n = len(rows)
    out = OrderedDict([("局數", n)])
    for k in GEO:
        out[k] = sum(1 for r in rows if r["類別"] == k)
    out["各類比例"] = OrderedDict((k, (out[k] / n) if n else None) for k in GEO)
    for key, name in [("length_s", "相撞時間(秒)"), ("d_5s", "前5秒距離(m)"), ("d_2s", "前2秒距離(m)"),
                      ("closing_mps_last2s", "最後2秒接近速度(m/s)"), ("ata_l_2s", "前2秒我方夾角(度)"),
                      ("ata_e_2s", "前2秒對方夾角(度)"), ("alt_l_last", "相撞時我方高度(m)"),
                      ("s_learner", "我方優勢分數"), ("s_enemy", "對方優勢分數"),
                      ("t_att_learner", "我方累計咬住(秒)"), ("t_att_enemy", "對方累計咬住(秒)")]:
        out[name] = dist([r[key] for r in rows])
    out["最後2秒地面保護介入"] = sum(1 for r in rows if r["guard_last2s"])
    out["之前已擦身而過"] = sum(1 for r in rows if r["passed_before"])
    out["60秒內相撞"] = sum(1 for r in rows if r["length_s"] < 60.0)
    return out


def longest_streak_s(att):
    inc = np.diff(att) > 1e-9
    best = cur = 0
    for v in inc:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * 0.1


def aim_summary(tracks, games):
    """tracks: list of column dicts; pooled over all samples of these games."""
    if not tracks:
        return OrderedDict([("局數", 0)])
    d = np.concatenate([c["d"] for c in tracks])
    al = np.concatenate([c["ata_l"] for c in tracks])
    n = len(d)
    in_r = (d >= R_MIN) & (d <= R_MAX)
    out = OrderedDict([("局數", len(tracks)), ("取樣點", int(n))])
    out["在開火範圍內的時間比例"] = float(in_r.mean())
    out["太遠的時間比例"] = float((d > R_MAX).mean())
    out["太近的時間比例"] = float((d < R_MIN).mean())
    n_in = int(in_r.sum())
    out["範圍內且夾角<=5度_佔範圍內"] = float((al[in_r] <= 5.0).mean()) if n_in else None
    for a in (1.0, 2.0, 5.0, 10.0):
        out["夾角<=%g度_佔全部時間" % a] = float((al <= a).mean())
        out["範圍內且夾角<=%g度_佔全部時間" % a] = float(((al <= a) & in_r).mean())
    out["距離(m)"] = dist(d)
    out["每局累計咬住(秒)"] = dist([g["t_att_learner"] for g in games])
    out["每局最長連續咬住(秒)"] = dist([longest_streak_s(c["att_l"]) for c in tracks])
    out["每局對方累計咬住(秒)"] = dist([g["t_att_enemy"] for g in games])
    return out


def read_aim(s):
    pr = s.get("在開火範圍內的時間比例")
    if pr is None:
        return "沒有資料"
    if pr < 0.10:
        return "距離進不去"
    pc = s.get("範圍內且夾角<=5度_佔範圍內")
    if pc is None or pc < 0.10:
        return "距離夠、機頭對不上"
    return "大致對上但對不準 1 度"


def read_geo(s):
    if not s["局數"]:
        return "沒有相撞判輸的局"
    for k in GEO:
        if s["各類比例"][k] >= 0.60:
            return "主要型態是「%s」" % k
    return "混合"


def pc(x):
    return "—" if x is None else "%.1f%%" % (100.0 * x)


def f1(x):
    return "—" if x is None else "%.1f" % x


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    res = OrderedDict()
    problems = []
    data = OrderedDict()
    for key, opp, n_want in MATCHUPS:
        ed = OUT / ("F2_s18.300417024__vs__%s" % opp)
        js = json.loads((ed / "results.json").read_text(encoding="utf-8"))
        games = js["games"]
        if len(games) != n_want or js.get("errors"):
            problems.append("%s：局數 %d（應為 %d）或 errors 非空" % (key, len(games), n_want))
        rows = []
        for g in games:
            p = ed / ("%s_%s.npz" % (g["seat"], g["seed"]))
            if not p.is_file():
                problems.append("%s：缺軌跡 %s" % (key, p.name))
                continue
            with np.load(p) as z:
                c = cols(z["S"])
            rows.append((g, classify(g), c))
        data[key] = rows
    if problems:
        (OUT / "analysis_20k.json").write_text(
            json.dumps({"問題": problems, "結論": "資料檢查未過，不出結論"}, ensure_ascii=False, indent=1),
            encoding="utf-8", newline="\n")
        print("DATA CHECK FAILED")
        for p in problems:
            print(" -", p)
        return 2

    # 甲、重現檢查
    orig = json.loads(ORIG.read_text(encoding="utf-8"))["games"]
    omap = {(g["seed"], g["seat"]): (g["result"], g["reason"]) for g in orig}
    diff = [(g["seed"], g["seat"]) for g, _, _ in data["20k"] if omap.get((g["seed"], g["seat"])) != (g["result"], g["reason"])]
    res["甲_重現檢查"] = OrderedDict([("原始局數", len(orig)), ("重跑局數", len(data["20k"])),
                                  ("勝負或結束方式不同的局數", len(diff)), ("例", diff[:10])])

    for key, rows in data.items():
        m = OrderedDict()
        cnt = OrderedDict((k, 0) for k in CATS)
        for _, cat, _ in rows:
            cnt[cat] += 1
        m["局數"] = len(rows)
        m["贏"] = sum(1 for g, _, _ in rows if g["result"] == 1)
        m["九類"] = cnt
        cl = [collision_row(c, g) for g, cat, c in rows if cat == "相撞判輸"]
        cw = [collision_row(c, g) for g, cat, c in rows if cat == "相撞判贏"]
        m["相撞判輸"] = coll_summary(cl)
        m["相撞判贏"] = coll_summary(cw)
        m["相撞判輸_逐局"] = cl
        for label, pick in [("逾時判贏", lambda cat: cat == "逾時判贏"), ("逾時判輸", lambda cat: cat == "逾時判輸"),
                            ("擊落對方", lambda cat: cat == "擊落對方"), ("全部", lambda cat: True)]:
            sel = [(g, c) for g, cat, c in rows if pick(cat)]
            m["瞄準_" + label] = aim_summary([c for _, c in sel], [g for g, _ in sel])
        res[key] = m

    res["讀法"] = OrderedDict([
        ("乙_相撞判輸的型態（對 20k）", read_geo(res["20k"]["相撞判輸"])),
        ("丙_擊落不足的型態（對 20k 逾時判贏）", read_aim(res["20k"]["瞄準_逾時判贏"])),
    ])
    (OUT / "analysis_20k.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    keys = [k for k, _, _ in MATCHUPS]
    L = ["# 6f 第 9 節：F2_s18 對 20k 的對局長什麼樣", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 9 節。本檔由 `selfplay/gpu/analyze_6f_20k.py` 產生，數字都來自 `analysis_20k.json`。對 20k 的數字從本節起不算「沒看過的對手」的成績。", "",
         "## 甲、重現檢查", "",
         "- 原始 %d 局、重跑 %d 局，勝負或結束方式不同的有 %d 局。" % (len(orig), len(data["20k"]), len(diff)), "",
         "## 事先寫好的讀法", ""]
    for k, v in res["讀法"].items():
        L.append("- %s：**%s**" % (k, v))
    L += ["", "## 結束方式（只回報）", "", "| 對手 | 局數 | 贏 | " + " | ".join(CATS) + " |", "|" + "---|" * (3 + len(CATS))]
    for k in keys:
        m = res[k]
        L.append("| %s | %d | %d | %s |" % (k, m["局數"], m["贏"], " | ".join(str(m["九類"][c]) for c in CATS)))

    L += ["", "## 乙、相撞前 2 秒的相對姿態", "",
          "| 對手／結果 | 局數 | " + " | ".join(GEO) + " | 60 秒內相撞 | 之前已擦身而過 | 最後 2 秒地面保護介入 |", "|" + "---|" * (5 + len(GEO))]
    for k in keys:
        for lab in ("相撞判輸", "相撞判贏"):
            s = res[k][lab]
            if not s["局數"]:
                L.append("| %s %s | 0 |" % (k, lab) + " — |" * (3 + len(GEO)))
                continue
            L.append("| %s %s | %d | %s | %d | %d | %d |" % (
                k, lab, s["局數"], " | ".join("%d（%s）" % (s[c], pc(s["各類比例"][c])) for c in GEO),
                s["60秒內相撞"], s["之前已擦身而過"], s["最後2秒地面保護介入"]))
    L += ["", "相撞局的中位數（括號內是第 10 到第 90 百分位）：", "",
          "| 對手／結果 | 相撞時間（秒） | 前 5 秒距離（m） | 前 2 秒距離（m） | 最後 2 秒接近速度（m/s） | 前 2 秒我方夾角（度） | 前 2 秒對方夾角（度） | 相撞時我方高度（m） | 我方優勢分數 | 對方優勢分數 |",
          "|" + "---|" * 10]
    names = ["相撞時間(秒)", "前5秒距離(m)", "前2秒距離(m)", "最後2秒接近速度(m/s)", "前2秒我方夾角(度)", "前2秒對方夾角(度)",
             "相撞時我方高度(m)", "我方優勢分數", "對方優勢分數"]
    for k in keys:
        for lab in ("相撞判輸", "相撞判贏"):
            s = res[k][lab]
            if not s["局數"]:
                continue
            L.append("| %s %s | %s |" % (k, lab, " | ".join(
                "%s（%s–%s）" % (f1(s[nm]["p50"]), f1(s[nm]["p10"]), f1(s[nm]["p90"])) for nm in names)))

    L += ["", "## 丙、瞄準：距離與機頭夾角", "",
          "開火條件：距離 152.4 到 914.4 公尺，而且機頭與對方夾角 1 度以內；累計 3 秒算擊落。", "",
          "| 對手／哪些局 | 局數 | 在範圍內 | 太遠 | 太近 | 範圍內時夾角 ≤ 5 度 | 範圍內且 ≤ 10 度（佔全部時間） | 範圍內且 ≤ 5 度 | 範圍內且 ≤ 2 度 | 範圍內且 ≤ 1 度 | 每局累計咬住秒數中位數（10–90） | 每局最長連續咬住秒數中位數（10–90） | 對方每局累計咬住秒數中位數（10–90） |",
          "|" + "---|" * 13]
    for k in keys:
        for lab in ("逾時判贏", "逾時判輸", "擊落對方", "全部"):
            s = res[k]["瞄準_" + lab]
            if not s["局數"]:
                continue
            def d3(nm):
                return "%s（%s–%s）" % (f1(s[nm]["p50"]), f1(s[nm]["p10"]), f1(s[nm]["p90"]))
            L.append("| %s %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                k, lab, s["局數"], pc(s["在開火範圍內的時間比例"]), pc(s["太遠的時間比例"]), pc(s["太近的時間比例"]),
                pc(s["範圍內且夾角<=5度_佔範圍內"]), pc(s["範圍內且夾角<=10度_佔全部時間"]),
                pc(s["範圍內且夾角<=5度_佔全部時間"]), pc(s["範圍內且夾角<=2度_佔全部時間"]),
                pc(s["範圍內且夾角<=1度_佔全部時間"]), d3("每局累計咬住(秒)"), d3("每局最長連續咬住(秒)"),
                d3("每局對方累計咬住(秒)")))
    L.append("")
    (OUT / "REPORT-6f-20k.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("OK", json.dumps(res["讀法"], ensure_ascii=False), "diff", len(diff))
    return 0


if __name__ == "__main__":
    sys.exit(main())
