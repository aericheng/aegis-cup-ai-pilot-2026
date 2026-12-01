# -*- coding: utf-8 -*-
"""6f 第 13 節：評估 G1（從 F2_s18 接著練、對手含 20k）的快照，並照第 13.3 節的讀法出判定。只用 CPU。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/eval_g1.py [--run g1_s0] [--targets 10000000,20000000,30000000] [--report-only]
輸出 selfplay/out/gpu/eval6g1/：每場一個目錄（results.json），以及 REPORT-6g1.md、g1_analysis.json。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
from collections import OrderedDict

REPO = pathlib.Path(__file__).resolve().parents[2]
GPU = REPO / "selfplay" / "out" / "gpu"
OUT = GPU / "eval6g1"
K = "korea_gylee20k_rg"
OPPS = OrderedDict([
    (K, (K, 50)),
    ("sp5_50M", ("sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard", 100)),
    ("sp2_100M", ("sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard", 100)),
])
BASE = OrderedDict([
    (K, GPU / "eval6f_20k15" / ("F2_s18.300417024__vs__%s" % K)),
    ("sp5_50M", GPU / "eval6f2" / "F2_s18.300417024__vs__sp5_50M"),
    ("sp2_100M", GPU / "eval6f2" / "F2_s18.300417024__vs__sp2_100M"),
])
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


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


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


def pick_snaps(run_dir, targets):
    have = sorted(int(m.group(1)) for f in (run_dir / "pool").glob("snap_*.npz")
                  for m in [re.fullmatch(r"snap_(\d+)\.npz", f.name)] if m)
    out = []
    for t in targets:
        ge = [s for s in have if s >= t]
        if ge:
            out.append((t, ge[0]))
    return out


def pc(a, b):
    return "—" if not b else "%.1f%%" % (100.0 * a / b)


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="g1_s0")
    ap.add_argument("--targets", default="10000000,20000000,30000000")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the report files (keeps earlier reports of the same run)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run_dir = REPO / "selfplay" / "out" / a.run
    targets = [int(x) for x in a.targets.split(",")]
    snaps = pick_snaps(run_dir, targets)
    fails = 0
    if not a.report_only:
        for opp, (spec, n_seeds) in OPPS.items():          # 20k first
            for t, s in snaps:
                name = "%s.%d__vs__%s" % (a.run, s, opp)
                ed = OUT / name
                if load(ed, 2 * n_seeds) is not None:
                    continue
                if ed.exists():
                    ed.rename(OUT / ("_stale.%s.%s" % (name, time.strftime("%H%M%S"))))
                snap = run_dir / "pool" / ("snap_%012d.npz" % s)
                cmd = [sys.executable, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3000",
                       "--label", "6g1-%s" % name, "--", sys.executable, "-B", "selfplay/diag6/trace.py", "--run", name,
                       "--L", "%s=%s+guard" % (a.run, snap.relative_to(REPO).as_posix()), "--E", spec,
                       "--n-seeds", str(n_seeds), "--seed-start", "0", "--workers", "12", "--out-root", str(OUT)]
                t0 = time.time()
                r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
                ok = r.returncode == 0 and load(ed, 2 * n_seeds) is not None
                if ok:
                    for f in ed.glob("*.npz"):
                        f.unlink()
                else:
                    fails += 1
                log("%s: rc %d wall %.1f min -> %s" % (name, r.returncode, (time.time() - t0) / 60, "ok" if ok else "FAILED"))
        log("eval done, failures=%d" % fails)

    # ---- report
    res = OrderedDict()
    base = OrderedDict()
    for opp, ed in BASE.items():
        g = load(ed, 2 * OPPS[opp][1])
        base[opp] = tally(g) if g is not None else None
    res["基準_F2_s18最後快照"] = base
    rows = OrderedDict()
    missing = []
    for t, s in snaps:
        row = OrderedDict()
        for opp, (_, n_seeds) in OPPS.items():
            g = load(OUT / ("%s.%d__vs__%s" % (a.run, s, opp)), 2 * n_seeds)
            if g is None:
                missing.append("%d vs %s" % (s, opp))
            row[opp] = tally(g) if g is not None else None
        rows[str(s)] = row
    res["快照"] = rows
    res["缺的評估"] = missing
    main_snaps = [str(s) for t, s in snaps if t in targets[-2:]]
    verdict = "資料不齊，不出判定"
    if not missing and len(main_snaps) == 2 and all(base.values()):
        kg = sum(rows[s][K]["局數"] for s in main_snaps)
        kw = sum(rows[s][K]["贏"] for s in main_snaps)
        kk = sum(rows[s][K]["九類"]["擊落對方"] for s in main_snaps)
        sg = sum(rows[s][o]["局數"] for s in main_snaps for o in ("sp5_50M", "sp2_100M"))
        sw = sum(rows[s][o]["贏"] for s in main_snaps for o in ("sp5_50M", "sp2_100M"))
        bs = sum(base[o]["贏"] for o in ("sp5_50M", "sp2_100M")) / sum(base[o]["局數"] for o in ("sp5_50M", "sp2_100M"))
        wr, kr, sr = kw / kg, kk / kg, sw / sg
        s_ok = sr >= bs - 0.05
        if wr < 0.75 or kr < 0.05:
            verdict = "無效"
        elif wr >= 0.80 and kr >= 0.15 and s_ok:
            verdict = "有效"
        else:
            verdict = "部分有效"
        if not s_ok:
            verdict += "（練偏：對 S 退步超過 5 個百分點）"
        res["主指標"] = OrderedDict([("快照", main_snaps), ("對20k局數", kg), ("對20k勝率", wr), ("對20k擊落率", kr),
                                  ("對S局數", sg), ("對S勝率", sr), ("F2_s18對S勝率", bs)])
    res["判定"] = verdict
    sfx = ("" if a.run == "g1_s0" else "-" + a.run) + ("-" + a.tag if a.tag else "")   # own report files
    (OUT / ("g1_analysis%s.json" % sfx)).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    L = ["# 6f 第 13 節：G1（從 F2_s18 接著練、對手含 20k）", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 13 節。本檔由 `selfplay/gpu/eval_g1.py` 產生。20k 是訓練對手，對它的勝率是訓練成績。", "",
         "## 判定", "", "- **%s**" % verdict]
    if "主指標" in res:
        m = res["主指標"]
        L.append("- 主指標（%s 兩個快照合計）：對 20k 勝率 %.1f%%、擊落對方 %.1f%%（%d 局）；對 S 勝率 %.1f%%（%d 局；`F2_s18` 是 %.1f%%）" % (
            "、".join(m["快照"]), 100 * m["對20k勝率"], 100 * m["對20k擊落率"], m["對20k局數"], 100 * m["對S勝率"], m["對S局數"],
            100 * m["F2_s18對S勝率"]))
    L += ["", "## 各快照（只回報）", "", "| 模型 | 對手 | 局數 | 勝率 | " + " | ".join(CATS) + " |", "|" + "---|" * (4 + len(CATS))]

    def add(label, row):
        for opp in OPPS:
            x = row.get(opp)
            if x is None:
                L.append("| %s | %s | — |" % (label, opp) + " — |" * (1 + len(CATS)))
            else:
                L.append("| %s | %s | %d | %s | %s |" % (label, opp, x["局數"], pc(x["贏"], x["局數"]),
                                                       " | ".join(str(x["九類"][c]) for c in CATS)))
    add("F2_s18（基準）", base)
    for s, row in rows.items():
        add("%s %s" % (a.run, s), row)
    L.append("")
    (OUT / ("REPORT-6g1%s.md" % sfx)).write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("VERDICT", verdict, "missing", len(missing), "fails", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
