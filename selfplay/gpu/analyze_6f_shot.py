# -*- coding: utf-8 -*-
"""6f 第 12 節：對 20k 被擊落前長什麼樣。只讀檔。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -I selfplay/gpu/analyze_6f_shot.py
讀法見 selfplay/gpu/DESIGN-6f.md 第 12.3 節。軌跡欄位同 analyze_6f_20k.py 的 cols()。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import json
import pathlib
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_6f_20k import classify, cols, dist  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
GPU = REPO / "selfplay" / "out" / "gpu"
OUT = GPU / "diag6f_shot"
K = "korea_gylee20k_rg"
SNAPS = [288014336, 294010880, 300417024]
ORIG = OrderedDict()
for s in range(5, 10):
    ORIG["Q0_s%d" % s] = GPU / "eval6f_20k15"
for s in range(10, 15):
    ORIG["F2_s%d" % s] = GPU / "eval6f3"
for s in range(15, 20):
    ORIG["F2_s%d" % s] = GPU / "eval6f_20k15"
TYPES = ["對頭", "側面", "咬尾", "混合"]
MAX_DIFF = 45


def sample_class(a):
    """0 對頭 (<45)、1 側面、2 咬尾 (>135)。"""
    return np.where(a < 45.0, 0, np.where(a > 135.0, 2, 1))


def game_type(cls):
    n = len(cls)
    for k in range(3):
        if (cls == k).sum() >= 0.6 * n:
            return TYPES[k]
    return "混合"


def segments(idx):
    """連續開火段：回傳 (段數, 最長一段的秒數)。"""
    if len(idx) == 0:
        return 0, 0.0
    brk = np.where(np.diff(idx) > 1)[0]
    lens = np.diff(np.concatenate([[-1], brk, [len(idx) - 1]]))
    return int(len(lens)), float(lens.max() * 0.1)


def fire_idx(att):
    return np.where(np.diff(att) > 1e-9)[0] + 1


def pc(x):
    return "—" if x is None else "%.1f%%" % (100.0 * x)


def f1(x):
    return "—" if x is None else "%.1f" % x


def d3(d):
    return "%s（%s–%s）" % (f1(d["p50"]), f1(d["p10"]), f1(d["p90"]))


def type_counts(types):
    return OrderedDict((k, sum(1 for t in types if t == k)) for k in TYPES)


def sample_share(cls_list):
    if not cls_list:
        return None
    c = np.concatenate(cls_list)
    return OrderedDict((TYPES[k], float((c == k).mean())) for k in range(3)) if len(c) else None


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    problems, diffs = [], []
    n_games = 0
    per_run = OrderedDict()
    shot = []      # (run, type, cls, c, idx, g)
    tw_cls, tw_types, tw_att = [], [], []            # 對照一：逾時判贏局裡對方的開火時刻
    my_kill_types, my_kill_cls, my_all_cls = [], [], []  # 對照二：我方開火時刻（依對方夾角）
    for run, oroot in ORIG.items():
        rtypes = []
        for snap in SNAPS:
            name = "%s.%d__vs__%s" % (run, snap, K)
            p = OUT / name / "results.json"
            if not p.is_file():
                problems.append("缺檔：%s" % name)
                continue
            js = json.loads(p.read_text(encoding="utf-8"))
            games = js.get("games", [])
            if len(games) != 100 or js.get("errors"):
                problems.append("局數或 errors 不對：%s（%d）" % (name, len(games)))
            og = json.loads((oroot / name / "results.json").read_text(encoding="utf-8"))["games"]
            omap = {(g["seed"], g["seat"]): (g["result"], g["reason"]) for g in og}
            for g in games:
                n_games += 1
                if omap.get((g["seed"], g["seat"])) != (g["result"], g["reason"]):
                    diffs.append((name, g["seed"], g["seat"]))
                tp = OUT / name / ("%s_%s.npz" % (g["seat"], g["seed"]))
                if not tp.is_file():
                    problems.append("缺軌跡：%s/%s" % (name, tp.name))
                    continue
                with np.load(tp) as z:
                    c = cols(z["S"])
                cat = classify(g)
                ie = fire_idx(c["att_e"])
                il = fire_idx(c["att_l"])
                ce = sample_class(c["ata_l"][ie])
                cl = sample_class(c["ata_e"][il])
                my_all_cls.append(cl)
                if cat == "被擊落":
                    if len(ie) == 0:
                        problems.append("被擊落但沒有開火取樣：%s/%s" % (name, tp.name))
                        continue
                    t = game_type(ce)
                    rtypes.append(t)
                    shot.append((run, t, ce, c, ie, g))
                elif cat == "逾時判贏":
                    tw_att.append(g["t_att_enemy"])
                    if len(ie):
                        tw_cls.append(ce)
                        tw_types.append(game_type(ce))
                elif cat == "擊落對方" and len(il):
                    my_kill_cls.append(cl)
                    my_kill_types.append(game_type(cl))
        per_run[run] = type_counts(rtypes)
    if n_games != 4500 and not problems:
        problems.append("總局數 %d，應為 4500" % n_games)
    if len(diffs) > MAX_DIFF:
        problems.append("重現檢查：%d 局與第 11 節不同（上限 %d）" % (len(diffs), MAX_DIFF))
    if problems:
        (OUT / "analysis_shot.json").write_text(
            json.dumps({"問題": problems[:200], "不同局數": len(diffs), "結論": "資料檢查未過，不出結論"},
                       ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        print("DATA CHECK FAILED (%d)" % len(problems))
        for p in problems[:20]:
            print(" -", p)
        return 2

    n_shot = len(shot)
    tot = type_counts([t for _, t, _, _, _, _ in shot])
    share = OrderedDict((k, tot[k] / n_shot) for k in TYPES)
    top_runs = OrderedDict((k, 0) for k in TYPES + ["並列或無"])
    for run, cnt in per_run.items():
        order = sorted(TYPES, key=lambda k: -cnt[k])
        if sum(cnt.values()) and cnt[order[0]] > cnt[order[1]]:
            top_runs[order[0]] += 1
        else:
            top_runs["並列或無"] += 1
    best = max(TYPES[:3], key=lambda k: tot[k])
    major = share[best] >= 0.6 and top_runs[best] >= 10
    verdict = ("主要型態是「%s」" % best) if major else "沒有主要型態"

    def pooled(sel):
        d = np.concatenate([c["d"][ie] for _, _, _, c, ie, _ in sel])
        alt = np.concatenate([c["alt_l"][ie] for _, _, _, c, ie, _ in sel])
        grd = np.concatenate([c["guard_l"][ie] for _, _, _, c, ie, _ in sel])
        ae = np.concatenate([c["ata_e"][ie] for _, _, _, c, ie, _ in sel])
        segs = [segments(ie) for _, _, _, _, ie, _ in sel]
        return OrderedDict([
            ("局數", len(sel)), ("開火取樣點", int(len(d))),
            ("每局開火取樣點數", dist([len(ie) for _, _, _, _, ie, _ in sel])),
            ("開火時距離(m)", dist(d)), ("開火時我方高度(m)", dist(alt)),
            ("開火時我方地面保護介入的比例", float((grd > 0).mean())),
            ("開火時對方夾角(度)", dist(ae)),
            ("被擊落時間(秒)", dist([g["length_s"] for _, _, _, _, _, g in sel])),
            ("第一次被開火時間(秒)", dist([float(c["t"][ie[0]]) for _, _, _, c, ie, _ in sel])),
            ("開火段數", dist([s[0] for s in segs])), ("最長一段(秒)", dist([s[1] for s in segs])),
            ("一段打完的局數", sum(1 for s in segs if s[0] == 1)),
            ("60秒內被擊落的局數", sum(1 for _, _, _, _, _, g in sel if g["length_s"] < 60.0)),
        ])

    res = OrderedDict()
    res["資料檢查"] = "通過：45 個檔各 100 局、errors 皆空、軌跡齊全"
    res["重現檢查"] = OrderedDict([("局數", n_games), ("與第 11 節勝負或結束方式不同的局數", len(diffs)), ("例", diffs[:10])])
    res["判定"] = verdict
    res["被擊落局數"] = n_shot
    res["各型態局數"] = tot
    res["各型態比例"] = share
    res["以該型態為最多的訓練條數"] = top_runs
    res["開火取樣點的型態比例_被擊落局"] = sample_share([ce for _, _, ce, _, _, _ in shot])
    res["被擊落局_全部"] = pooled(shot)
    for k in TYPES:
        sel = [x for x in shot if x[1] == k]
        if sel:
            res["被擊落局_" + k] = pooled(sel)
    res["每條訓練"] = per_run
    res["對照一_逾時判贏局"] = OrderedDict([
        ("局數", len(tw_att)), ("對方曾開火的局數", len(tw_types)), ("各型態局數", type_counts(tw_types)),
        ("開火取樣點的型態比例", sample_share(tw_cls)), ("對方累計咬住(秒)", dist(tw_att))])
    res["對照二_我方開火時刻依對方夾角"] = OrderedDict([
        ("擊落對方的局數", len(my_kill_types)), ("擊落對方局_各型態局數", type_counts(my_kill_types)),
        ("擊落對方局_取樣點比例", sample_share(my_kill_cls)), ("全部局_取樣點比例", sample_share(my_all_cls)),
        ("全部局_我方開火取樣點", int(sum(len(x) for x in my_all_cls)))])
    (OUT / "analysis_shot.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    L = ["# 6f 第 12 節：對 20k 被擊落前長什麼樣", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 12 節。本檔由 `selfplay/gpu/analyze_6f_shot.py` 產生，數字都來自 `analysis_shot.json`。對 20k 的數字不是沒看過的對手的成績。", "",
         "型態依對方開火時我方機頭與對方的夾角：小於 45 度是對頭、45 到 135 度是側面、大於 135 度是咬尾；一局裡某一種佔 60% 以上就算那一種，否則算混合。", "",
         "## 重現檢查", "", "- 重跑 %d 局，和第 11 節勝負或結束方式不同的有 %d 局。" % (n_games, len(diffs)), "",
         "## 判定", "", "- **%s**" % verdict,
         "- 被擊落 %d 局：" % n_shot + "、".join("%s %d 局（%s）" % (k, tot[k], pc(share[k])) for k in TYPES),
         "- 以該型態為最多的訓練條數：" + "、".join("%s %d 條" % (k, v) for k, v in top_runs.items()),
         "- 以開火取樣點計：" + "、".join("%s %s" % (k, pc(v)) for k, v in res["開火取樣點的型態比例_被擊落局"].items()), "",
         "## 每條訓練被擊落局的型態（只回報）", "", "| 訓練 | " + " | ".join(TYPES) + " |", "|" + "---|" * (1 + len(TYPES))]
    for run, cnt in per_run.items():
        L.append("| %s | %s |" % (run, " | ".join(str(cnt[k]) for k in TYPES)))
    L += ["", "## 被擊落局的細節（只回報；中位數，括號內是第 10 到第 90 百分位）", "",
          "| 哪些局 | 局數 | 開火時距離（m） | 開火時我方高度（m） | 開火時地面保護介入 | 被擊落時間（秒） | 第一次被開火（秒） | 開火段數 | 最長一段（秒） | 一段打完的局數 | 60 秒內被擊落 |",
          "|" + "---|" * 11]
    for lab in ["全部"] + TYPES:
        s = res.get("被擊落局_" + lab)
        if not s:
            continue
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %d | %d |" % (
            lab, s["局數"], d3(s["開火時距離(m)"]), d3(s["開火時我方高度(m)"]), pc(s["開火時我方地面保護介入的比例"]),
            d3(s["被擊落時間(秒)"]), d3(s["第一次被開火時間(秒)"]), d3(s["開火段數"]), d3(s["最長一段(秒)"]),
            s["一段打完的局數"], s["60秒內被擊落的局數"]))
    c1, c2 = res["對照一_逾時判贏局"], res["對照二_我方開火時刻依對方夾角"]
    L += ["", "## 對照一：逾時判贏的局裡對方的開火時刻（只回報）", "",
          "- %d 局裡對方曾開火的有 %d 局；對方累計咬住秒數 %s。" % (c1["局數"], c1["對方曾開火的局數"], d3(c1["對方累計咬住(秒)"])),
          "- 各型態局數：" + "、".join("%s %d" % (k, v) for k, v in c1["各型態局數"].items()),
          "- 以開火取樣點計：" + ("、".join("%s %s" % (k, pc(v)) for k, v in c1["開火取樣點的型態比例"].items()) if c1["開火取樣點的型態比例"] else "—"),
          "", "## 對照二：我方開火時刻依對方機頭與我方的夾角（只回報）", "",
          "- 擊落對方的 %d 局：" % c2["擊落對方的局數"] + "、".join("%s %d" % (k, v) for k, v in c2["擊落對方局_各型態局數"].items()),
          "- 擊落對方局以取樣點計：" + ("、".join("%s %s" % (k, pc(v)) for k, v in c2["擊落對方局_取樣點比例"].items()) if c2["擊落對方局_取樣點比例"] else "—"),
          "- 全部局以取樣點計（共 %d 點）：" % c2["全部局_我方開火取樣點"] + ("、".join("%s %s" % (k, pc(v)) for k, v in c2["全部局_取樣點比例"].items()) if c2["全部局_取樣點比例"] else "—"),
          ""]
    (OUT / "REPORT-6f-shot.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("OK", verdict, dict(tot), dict(top_runs), "diff", len(diffs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
