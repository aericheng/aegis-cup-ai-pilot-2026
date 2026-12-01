# -*- coding: utf-8 -*-
"""6f 第 24 節：通過確認的快照在沒用過的種子（編號 800–999）上並列比較。只用 CPU。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/playoff_g.py [--report-only]
輸出：selfplay/out/gpu/playoff6g/（對局、REPORT-6g-playoff.md/.json）
"""
import json
import math
import pathlib
import subprocess
import sys
import time
from collections import OrderedDict

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "selfplay" / "gpu"))
from confirm_g3 import CATS, F2, K, OPPS, load, tally, wilson  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "playoff6g"
SEED0 = 800
INC = "g3_s0.9000000"
SNAPS = OrderedDict([("g3_s0", 9000000), ("g3_s1", 6000000), ("g3_s2", 9000000), ("g5_s1", 14000000), ("g6_s2", 15000000)])
Z99 = 2.575829


def models():
    m = OrderedDict(("%s.%d" % (r, s), "%s=selfplay/out/%s/pool/snap_%012d.npz+guard" % (r, r, s)) for r, s in SNAPS.items())
    m["F2_s18.300417024"] = "F2_s18=%s+guard" % F2
    return m


def run_all():
    fails = 0
    for opp, (spec, n_seeds) in OPPS.items():
        for mname, mspec in models().items():
            name = "%s__vs__%s__seed%d" % (mname, opp, SEED0)
            ed = OUT / name
            if load(ed, 2 * n_seeds) is not None:
                continue
            if ed.exists():
                ed.rename(OUT / ("_stale.%s.%s" % (name, time.strftime("%H%M%S"))))
            cmd = [sys.executable, "tools/safe_run.py", "--mem-gb", "8", "--job-mem-gb", "16", "--timeout", "3400",
                   "--label", "6gpo-%s" % mname, "--", sys.executable, "-B", "selfplay/diag6/trace.py", "--run", name,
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
    return fails


def paired(ga, gb):
    """win-rate difference a - b over the same (seed, seat) games, with a 99% interval."""
    mb = {(g["seed"], g["seat"]): (g["result"] == 1) for g in gb}
    d = [float(g["result"] == 1) - float(mb[(g["seed"], g["seat"])]) for g in ga]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = Z99 * sd / math.sqrt(n)
    return m, m - h, m + h


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0 if "--report-only" in sys.argv else run_all()
    G, missing = OrderedDict(), []
    for mname in models():
        G[mname] = OrderedDict()
        for opp, (_, n_seeds) in OPPS.items():
            g = load(OUT / ("%s__vs__%s__seed%d" % (mname, opp, SEED0)), 2 * n_seeds)
            if g is None:
                missing.append("%s vs %s" % (mname, opp))
            G[mname][opp] = g
    if missing:
        print("MISSING", missing, "fails", fails)
        return 1
    f2 = G["F2_s18.300417024"]
    f2s = sum(tally(f2[o])["贏"] for o in ("sp5_50M", "sp2_100M"))
    s_need = f2s - 20                                   # 5 points of 400 games
    rows = OrderedDict()
    for mname, g in G.items():
        t = tally(g[K])
        sw = sum(tally(g[o])["贏"] for o in ("sp5_50M", "sp2_100M"))
        lo, hi = wilson(t["贏"], t["局數"])
        r = OrderedDict([("對20k", t), ("對20k區間", [lo, hi]), ("sp5_50M", tally(g["sp5_50M"])["贏"]),
                         ("sp2_100M", tally(g["sp2_100M"])["贏"]), ("對S", sw),
                         ("18.3", bool(t["贏"] / t["局數"] >= 0.80 and t["九類"]["擊落對方"] / t["局數"] >= 0.15 and sw >= s_need))])
        if mname not in (INC, "F2_s18.300417024"):
            r["減現任定案"] = list(paired(g[K], G[INC][K]))
        rows[mname] = r
    cands = [(r["減現任定案"][0], m) for m, r in rows.items() if "減現任定案" in r and r["18.3"] and r["減現任定案"][1] > 0]
    winner = sorted(cands, reverse=True)[0][1] if cands else None
    verdict = ("更換為 %s" % winner) if winner else "定案維持"
    out = OrderedDict([("判定", verdict), ("對S門檻局數", s_need), ("F2_s18對S", f2s), ("各模型", rows), ("fails", fails)])
    (OUT / "REPORT-6g-playoff.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    L = ["# 6f 第 24 節：通過確認的快照在沒用過的種子上並列比較", "",
         "設計與事先寫好的讀法：`selfplay/gpu/DESIGN-6f.md` 第 24 節。本檔由 `selfplay/gpu/playoff_g.py` 產生。種子編號 %d 起；對 20k 400 局、對 S 400 局。" % SEED0, "",
         "## 判定", "", "- **%s**（對 S 門檻 %d/400；`F2_s18` 同種子 %d/400）" % (verdict, s_need, f2s), "",
         "## 各模型", "", "| 模型 | 對 20k 勝率 | " + " | ".join(CATS) + " | sp5 | sp2 | 對 S | 18.3 | 減現任定案（99% 區間） |",
         "|" + "---|" * (len(CATS) + 7)]
    for m, r in rows.items():
        t = r["對20k"]
        d = r.get("減現任定案")
        L.append("| %s | %.2f%%（%d；%.1f%%–%.1f%%） | %s | %d | %d | %d | %s | %s |" % (
            m, 100 * t["贏"] / t["局數"], t["贏"], 100 * r["對20k區間"][0], 100 * r["對20k區間"][1],
            " | ".join(str(t["九類"][c]) for c in CATS), r["sp5_50M"], r["sp2_100M"], r["對S"], "過" if r["18.3"] else "不過",
            ("%+.2f 點（%+.2f 到 %+.2f）" % tuple(100 * x for x in d)) if d else "—"))
    (OUT / "REPORT-6g-playoff.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("VERDICT %s fails %d" % (verdict, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
