# -*- coding: utf-8 -*-
"""6f 第 19.1 節：定案候選對 46k 的考卷（只考一次；黑盒對打，不讀 46k 的程式與權重）。只用 CPU。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/exam_46k.py --run g3_s0 --snap 9000000 [--report-only]
輸出 selfplay/out/gpu/exam46k/：每場一個目錄（results.json），以及 REPORT-6g3-exam46k-<run>.<snap>.md 與同名 .json。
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from confirm_g3 import CATS, F2, REPO, load, tally, wilson  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "exam46k"
E = "korea_gylee46k_rg"
SEED0, N_SEEDS = 600, 200


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = REPO / "selfplay" / "out" / a.run / "pool"
    have = sorted(int(m.group(1)) for f in pool.glob("snap_*.npz") for m in [re.fullmatch(r"snap_(\d+)\.npz", f.name)] if m)
    s = [x for x in have if x >= a.snap][0]
    cand = "%s.%d" % (a.run, s)
    models = OrderedDict([
        (cand, "%s=selfplay/out/%s/pool/snap_%012d.npz+guard" % (a.run, a.run, s)),
        ("F2_s18.300417024", "F2_s18=%s+guard" % F2),
        ("korea_gylee20k_rg", "korea_gylee20k_rg"),
    ])
    fails = 0
    if not a.report_only:
        for mname, mspec in models.items():
            name = "%s__vs__%s__seed%d" % (mname, E, SEED0)
            ed = OUT / name
            if load(ed, 2 * N_SEEDS) is not None:
                continue
            if ed.exists():
                ed.rename(OUT / ("_stale.%s.%s" % (name, time.strftime("%H%M%S"))))
            cmd = [sys.executable, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3400",
                   "--label", "46k-%s" % name, "--", sys.executable, "-B", "selfplay/gpu/trace_unsealed.py", "--run", name,
                   "--L", mspec, "--E", E, "--n-seeds", str(N_SEEDS), "--seed-start", str(SEED0),
                   "--workers", "12", "--out-root", str(OUT)]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
            ok = r.returncode == 0 and load(ed, 2 * N_SEEDS) is not None
            if ok:
                for f in ed.glob("*.npz"):
                    f.unlink()
            else:
                fails += 1
                print((r.stdout or "")[-600:], (r.stderr or "")[-600:], flush=True)
            print("[%s] %s: rc %d wall %.1f min -> %s" % (time.strftime("%H:%M:%S"), name, r.returncode,
                                                         (time.time() - t0) / 60, "ok" if ok else "FAILED"), flush=True)
    res = OrderedDict()
    missing = []
    for mname in models:
        g = load(OUT / ("%s__vs__%s__seed%d" % (mname, E, SEED0)), 2 * N_SEEDS)
        if g is None:
            missing.append(mname)
        res[mname] = tally(g) if g is not None else None
    verdict = "資料不齊，不出判定"
    ci = None
    if res[cand] is not None:
        lo, hi = wilson(res[cand]["贏"], res[cand]["局數"])
        ci = [lo, hi]
        verdict = "勝過 46k" if lo > 0.5 else ("輸給 46k" if hi < 0.5 else "分不出高下")
    out = OrderedDict([("種子起點", SEED0), ("對手", E), ("結果", res), ("缺的評估", missing), ("候選勝率95%區間", ci), ("判定", verdict)])
    stem = "REPORT-6g3-exam46k-%s" % cand
    (OUT / (stem + ".json")).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    L = ["# 6f 第 19.1 節：定案候選對 46k 的考卷", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 19.1 節。本檔由 `selfplay/gpu/exam_46k.py` 產生。"
         "種子編號 %d 起、%d 個種子、兩個座位。46k 從未當過訓練對手。" % (SEED0, N_SEEDS), "", "## 判定", "", "- **%s**" % verdict]
    if ci:
        x = res[cand]
        L.append("- `%s` 對 46k：勝率 %.1f%%（%d/%d；95%% 區間 %.1f%%–%.1f%%）" % (cand, 100.0 * x["贏"] / x["局數"], x["贏"], x["局數"],
                                                                          100 * ci[0], 100 * ci[1]))
    L += ["", "## 各場（後兩列只回報）", "", "| 模型 | 對手 | 局數 | 勝率 | " + " | ".join(CATS) + " |", "|" + "---|" * (4 + len(CATS))]
    for mname, x in res.items():
        if x is None:
            L.append("| %s | %s | — |" % (mname, E) + " — |" * (1 + len(CATS)))
        else:
            L.append("| %s | %s | %d | %.1f%% | %s |" % (mname, E, x["局數"], 100.0 * x["贏"] / x["局數"],
                                                      " | ".join(str(x["九類"][c]) for c in CATS)))
    L.append("")
    (OUT / (stem + ".md")).write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("VERDICT", verdict, "missing", len(missing), "fails", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
