# -*- coding: utf-8 -*-
"""6f 第 8 節：統計 eval6f2 既有結果檔的結束方式（只讀檔，不跑對局）。

用法：python analyze_6f_endings.py <eval6f2 目錄> <輸出目錄>
設計與事先寫好的讀法見 selfplay/gpu/DESIGN-6f.md 第 8 節。
"""
import json
import os
import sys
from collections import OrderedDict

S_OPPS = ["sp5_50M", "sp2_100M"]
T_OPPS = ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]
SCRIPT_OPPS = ["a150", "dive_low", "straight"]
RUNS = ["F2_s%d" % i for i in range(10, 20)]
FINAL_SNAP = "300417024"
N_GAMES = 100

CATS = ["擊落對方", "被擊落", "相撞判贏", "相撞判輸", "自己墜地", "對方墜地", "逾時判贏", "逾時判輸", "其他"]


def classify(g):
    r = g.get("reason")
    res = g.get("result")
    if r == "kill":
        if g.get("kill"):
            return "擊落對方"
        if g.get("killed"):
            return "被擊落"
        return "其他"
    if r == "collision":
        if res == 1:
            return "相撞判贏"
        if res == -1:
            return "相撞判輸"
        return "其他"
    if r == "crash":
        lc = bool(g.get("learner_crashed"))
        ec = bool(g.get("enemy_crashed"))
        if lc and not ec:
            return "自己墜地"
        if ec and not lc:
            return "對方墜地"
        return "其他"
    if r == "timeout":
        if res == 1:
            return "逾時判贏"
        if res == -1:
            return "逾時判輸"
        return "其他"
    return "其他"


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def dist(xs):
    return OrderedDict([
        ("n", len(xs)),
        ("p10", pct(xs, 0.10)),
        ("p50", pct(xs, 0.50)),
        ("p90", pct(xs, 0.90)),
    ])


def new_counter():
    c = OrderedDict((k, 0) for k in CATS)
    c["_n"] = 0
    c["_wins"] = 0
    c["_losses"] = 0
    return c


def add(c, cat, res):
    c[cat] += 1
    c["_n"] += 1
    if res == 1:
        c["_wins"] += 1
    elif res == -1:
        c["_losses"] += 1


def summarize(c):
    n = c["_n"]
    out = OrderedDict()
    out["局數"] = n
    out["贏"] = c["_wins"]
    out["輸"] = c["_losses"]
    for k in CATS:
        out[k] = c[k]
    out["相撞判輸率"] = (c["相撞判輸"] / n) if n else None
    out["擊落率"] = (c["擊落對方"] / n) if n else None
    out["擊落佔勝場比例"] = (c["擊落對方"] / c["_wins"]) if c["_wins"] else None
    return out


def fmt_pct(x):
    return "—" if x is None else "%.2f%%" % (100.0 * x)


def fmt_num(x):
    return "—" if x is None else "%.1f" % x


def table(title, rows):
    """rows: list of (label, summary dict)"""
    head = ["分組", "局數", "贏"] + CATS + ["相撞判輸率", "擊落率", "擊落佔勝場比例"]
    lines = ["### " + title, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, s in rows:
        cells = [label, str(s["局數"]), str(s["贏"])] + [str(s[k]) for k in CATS]
        cells += [fmt_pct(s["相撞判輸率"]), fmt_pct(s["擊落率"]), fmt_pct(s["擊落佔勝場比例"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    eval_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    problems = []
    main_files = 0
    script_files = 0
    unknown_dirs = []

    total = new_counter()
    by_run = OrderedDict((r, new_counter()) for r in RUNS)
    by_snap = OrderedDict()
    by_opp = OrderedDict((o, new_counter()) for o in S_OPPS + T_OPPS)
    by_seat = OrderedDict()
    by_group = OrderedDict([("S", new_counter()), ("T", new_counter())])
    by_run_final = OrderedDict((r, new_counter()) for r in RUNS)
    s18_final = new_counter()
    scripts = OrderedDict((o, new_counter()) for o in SCRIPT_OPPS)
    reasons_raw = OrderedDict()

    tatt_timeout_win = []
    tatt_timeout_win_zero = 0
    len_coll = []
    len_coll_win = []
    len_coll_loss = []
    tatt_e_coll_win = []
    tatt_e_coll_loss = []
    tatt_l_coll_win = []
    tatt_l_coll_loss = []

    for name in sorted(os.listdir(eval_dir)):
        d = os.path.join(eval_dir, name)
        if not os.path.isdir(d) or "__vs__" not in name:
            continue
        left, opp = name.split("__vs__", 1)
        if "." not in left:
            unknown_dirs.append(name)
            continue
        run, snap = left.rsplit(".", 1)
        is_main = opp in by_opp
        is_script = opp in scripts
        if run not in by_run or not (is_main or is_script):
            unknown_dirs.append(name)
            continue
        p = os.path.join(d, "results.json")
        if not os.path.isfile(p):
            problems.append("缺 results.json：" + name)
            continue
        with open(p, "r", encoding="utf-8") as f:
            js = json.load(f)
        games = js.get("games", [])
        want = N_GAMES if opp in T_OPPS else 2 * N_GAMES
        if len(games) != want:
            problems.append("局數不是 %d：%s（%d）" % (want, name, len(games)))
        if js.get("errors"):
            problems.append("errors 非空：" + name)
        if is_script:
            script_files += 1
            if snap != FINAL_SNAP:
                problems.append("腳本對手出現在非最後快照：" + name)
            for g in games:
                add(scripts[opp], classify(g), g.get("result"))
            continue
        main_files += 1
        if snap not in by_snap:
            by_snap[snap] = new_counter()
        grp = "S" if opp in S_OPPS else "T"
        for g in games:
            cat = classify(g)
            res = g.get("result")
            key = "%s/%s" % (g.get("reason"), res)
            reasons_raw[key] = reasons_raw.get(key, 0) + 1
            seat = str(g.get("seat"))
            if seat not in by_seat:
                by_seat[seat] = new_counter()
            for c in (total, by_run[run], by_snap[snap], by_opp[opp], by_seat[seat], by_group[grp]):
                add(c, cat, res)
            if snap == FINAL_SNAP:
                add(by_run_final[run], cat, res)
                if run == "F2_s18":
                    add(s18_final, cat, res)
            if cat == "逾時判贏":
                t = float(g.get("t_att_learner", 0.0))
                tatt_timeout_win.append(t)
                if t == 0.0:
                    tatt_timeout_win_zero += 1
            if cat in ("相撞判贏", "相撞判輸"):
                len_coll.append(float(g.get("length_s", 0.0)))
                if cat == "相撞判贏":
                    len_coll_win.append(float(g.get("length_s", 0.0)))
                    tatt_e_coll_win.append(float(g.get("t_att_enemy", 0.0)))
                    tatt_l_coll_win.append(float(g.get("t_att_learner", 0.0)))
                else:
                    len_coll_loss.append(float(g.get("length_s", 0.0)))
                    tatt_e_coll_loss.append(float(g.get("t_att_enemy", 0.0)))
                    tatt_l_coll_loss.append(float(g.get("t_att_learner", 0.0)))

    if main_files != 840:
        problems.append("主表檔數不是 840：%d" % main_files)
    if script_files != 30:
        problems.append("腳本對手檔數不是 30：%d" % script_files)
    if len(by_snap) != 7:
        problems.append("快照數不是 7：%d" % len(by_snap))
    if unknown_dirs:
        problems.append("不認得的資料夾 %d 個，例：%s" % (len(unknown_dirs), unknown_dirs[:3]))

    checks = OrderedDict([
        ("主表檔數", main_files), ("腳本對手檔數", script_files),
        ("快照", list(by_snap.keys())), ("問題", problems),
    ])
    if problems:
        with open(os.path.join(out_dir, "endings_analysis.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"資料檢查": checks, "結論": "資料檢查未過，不出結論"}, f, ensure_ascii=False, indent=1)
        print("DATA CHECK FAILED")
        for q in problems:
            print(" -", q)
        return 2

    tot = summarize(total)
    cl = tot["相撞判輸率"]
    kw = tot["擊落佔勝場比例"]
    if cl >= 0.05:
        read_coll = "看得到"
    elif cl < 0.02:
        read_coll = "看不到"
    else:
        read_coll = "說不準"
    if kw is None:
        read_kill = "說不準（沒有勝場）"
    elif kw < 0.10:
        read_kill = "看得到"
    elif kw >= 0.30:
        read_kill = "看不到"
    else:
        read_kill = "說不準"

    n_tw = len(tatt_timeout_win)
    result = OrderedDict()
    result["資料檢查"] = checks
    result["主表"] = tot
    result["讀法"] = OrderedDict([("相撞判輸", read_coll), ("擊落不足", read_kill)])
    result["原始 reason/result 計數"] = reasons_raw
    result["按訓練"] = OrderedDict((k, summarize(v)) for k, v in by_run.items())
    result["按快照"] = OrderedDict((k, summarize(v)) for k, v in sorted(by_snap.items(), key=lambda kv: int(kv[0])))
    result["按對手"] = OrderedDict((k, summarize(v)) for k, v in by_opp.items())
    result["按座位"] = OrderedDict((k, summarize(v)) for k, v in sorted(by_seat.items()))
    result["按 S 與 T"] = OrderedDict((k, summarize(v)) for k, v in by_group.items())
    result["各訓練最後快照"] = OrderedDict((k, summarize(v)) for k, v in by_run_final.items())
    result["F2_s18 最後快照"] = summarize(s18_final)
    result["腳本對手（最後快照，不進讀法）"] = OrderedDict((k, summarize(v)) for k, v in scripts.items())
    result["逾時判贏局的 t_att_learner"] = OrderedDict(
        list(dist(tatt_timeout_win).items())
        + [("等於 0 的局數", tatt_timeout_win_zero),
           ("等於 0 的比例", (tatt_timeout_win_zero / n_tw) if n_tw else None)])
    result["相撞局的 length_s"] = OrderedDict([
        ("全部相撞", dist(len_coll)), ("相撞判贏", dist(len_coll_win)), ("相撞判輸", dist(len_coll_loss))])
    result["相撞局的 t_att_enemy"] = OrderedDict([
        ("相撞判贏", dist(tatt_e_coll_win)), ("相撞判輸", dist(tatt_e_coll_loss))])
    result["相撞局的 t_att_learner"] = OrderedDict([
        ("相撞判贏", dist(tatt_l_coll_win)), ("相撞判輸", dist(tatt_l_coll_loss))])

    with open(os.path.join(out_dir, "endings_analysis.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    L = []
    L.append("# 6f 第 8 節：自家對手上的結束方式統計")
    L.append("")
    L.append("設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 8 節。本檔由 `selfplay/gpu/analyze_6f_endings.py` 產生，數字都來自 `endings_analysis.json`。")
    L.append("")
    L.append("## 資料檢查")
    L.append("")
    L.append("- 主表檔數 %d（應為 840）、腳本對手檔數 %d（應為 30）、快照 %d 個、S 與腳本對手每檔 200 局、T 每檔 100 局、`errors` 皆空：通過。主表合計 %d 局。" % (main_files, script_files, len(by_snap), tot["局數"]))
    L.append("")
    L.append("## 事先寫好的讀法")
    L.append("")
    L.append("| 問題 | 本次數字 | 門檻 | 判定 | 對 20k 的數字 |")
    L.append("|---|---|---|---|---|")
    L.append("| 相撞判輸（佔全部局數） | %s | 看得到 ≥ 5%%；看不到 < 2%% | %s | 16.75%% |" % (fmt_pct(cl), read_coll))
    L.append("| 擊落不足（擊落佔勝場比例） | %s | 看得到 < 10%%；看不到 ≥ 30%% | %s | 2.2%% |" % (fmt_pct(kw), read_kill))
    L.append("")
    L.append("## 表（以下只回報）")
    L.append("")
    L += table("主表（全部局數直接加總）", [("全部", tot)])
    L += table("按 S 與 T", list(result["按 S 與 T"].items()))
    L += table("按對手", list(result["按對手"].items()))
    L += table("按訓練（7 個快照合計）", list(result["按訓練"].items()))
    L += table("各訓練的最後快照", list(result["各訓練最後快照"].items()))
    L += table("按快照", list(result["按快照"].items()))
    L += table("按座位", list(result["按座位"].items()))
    L += table("腳本對手（最後快照，不進讀法）", list(result["腳本對手（最後快照，不進讀法）"].items()))

    def drow(label, dd):
        return "| %s | %d | %s | %s | %s |" % (label, dd["n"], fmt_num(dd["p10"]), fmt_num(dd["p50"]), fmt_num(dd["p90"]))

    L.append("### 逾時判贏的局：自己咬住對方的累計秒數（`t_att_learner`）")
    L.append("")
    L.append("| 分組 | 局數 | 第 10 百分位 | 中位數 | 第 90 百分位 |")
    L.append("|---|---|---|---|---|")
    L.append(drow("逾時判贏", dist(tatt_timeout_win)))
    L.append("")
    L.append("- 等於 0 秒的有 %d 局，佔 %s。" % (tatt_timeout_win_zero, fmt_pct((tatt_timeout_win_zero / n_tw) if n_tw else None)))
    L.append("")
    L.append("### 相撞的局：打了幾秒才相撞（`length_s`）")
    L.append("")
    L.append("| 分組 | 局數 | 第 10 百分位 | 中位數 | 第 90 百分位 |")
    L.append("|---|---|---|---|---|")
    L.append(drow("全部相撞", dist(len_coll)))
    L.append(drow("相撞判贏", dist(len_coll_win)))
    L.append(drow("相撞判輸", dist(len_coll_loss)))
    L.append("")
    L.append("### 相撞的局：相撞前雙方咬住對方的累計秒數")
    L.append("")
    L.append("| 分組 | 局數 | 第 10 百分位 | 中位數 | 第 90 百分位 |")
    L.append("|---|---|---|---|---|")
    L.append(drow("相撞判贏：對方咬住我", dist(tatt_e_coll_win)))
    L.append(drow("相撞判輸：對方咬住我", dist(tatt_e_coll_loss)))
    L.append(drow("相撞判贏：我咬住對方", dist(tatt_l_coll_win)))
    L.append(drow("相撞判輸：我咬住對方", dist(tatt_l_coll_loss)))
    L.append("")
    with open(os.path.join(out_dir, "REPORT-6f-endings.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))

    print("OK files=%d games=%d" % (main_files, tot["局數"]))
    print("collision_loss_rate=%.4f kill_share_of_wins=%s" % (cl, "None" if kw is None else "%.4f" % kw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
