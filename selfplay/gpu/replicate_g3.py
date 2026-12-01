# -*- coding: utf-8 -*-
"""6f 第 19.3 節：對每條重跑的訓練套第 18 節的流程（15 個快照挑一個 → 種子編號 600 起確認）。只用 CPU。

用法（repo 根目錄）：
  .venv/Scripts/python.exe -B selfplay/gpu/replicate_g3.py --runs g3_s1,g3n_s1,g3_s2
挑選規則（18.2）：對 S 勝率 >=89.5% 且對 20k 擊落 >=15% 者中，取對 20k 勝率最高；同分取對 S 高者；再同分取步數早者。
輸出：selfplay/out/gpu/eval6g1/pick-<run>.json，其餘同 eval_g1.py（--tag sel）與 confirm_g3.py。
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
import argparse
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
EV = REPO / "selfplay" / "out" / "gpu" / "eval6g1"
K = "korea_gylee20k_rg"
TARGETS = ",".join(str(i * 1000000) for i in range(1, 16))


def pick(run):
    js = json.loads((EV / ("g1_analysis-%s-sel.json" % run)).read_text(encoding="utf-8"))
    if js["缺的評估"]:
        raise SystemExit("%s: missing evaluations %s" % (run, js["缺的評估"]))
    rows = []
    for s, r in js["快照"].items():
        k = r[K]
        sw = r["sp5_50M"]["贏"] + r["sp2_100M"]["贏"]
        sg = r["sp5_50M"]["局數"] + r["sp2_100M"]["局數"]
        kill = k["九類"]["擊落對方"]
        rows.append({"snap": int(s), "win20k": k["贏"], "n20k": k["局數"], "kill20k": kill, "winS": sw, "nS": sg,
                     "eligible": bool(sw / sg >= 0.895 and kill / k["局數"] >= 0.15)})
    assert len(rows) == 15, len(rows)
    el = sorted([r for r in rows if r["eligible"]], key=lambda r: (-r["win20k"] / r["n20k"], -r["winS"] / r["nS"], r["snap"]))
    out = {"run": run, "rows": rows, "pick": el[0]["snap"] if el else None}
    (EV / ("pick-%s.json" % run)).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--seed0", type=int, default=600, help="first seed index of the confirmation (section 26 uses 1000)")
    ap.add_argument("--targets", default=TARGETS, help="15 comma-separated snapshot steps (section 28: 2M..30M)")
    a = ap.parse_args()
    for run in a.runs.split(","):
        r = subprocess.run([sys.executable, "-B", "selfplay/gpu/eval_g1.py", "--run", run, "--targets", a.targets, "--tag", "sel"],
                           cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(run, "eval rc", r.returncode, (r.stdout or "").strip().splitlines()[-1:], flush=True)
        p = pick(run)
        for x in p["rows"]:
            print("  %9d 20k %d/%d kill %d S %d/%d %s" % (x["snap"], x["win20k"], x["n20k"], x["kill20k"], x["winS"], x["nS"],
                                                        "elig" if x["eligible"] else ""), flush=True)
        print(run, "PICK", p["pick"], flush=True)
        if p["pick"] is None:
            continue
        r = subprocess.run([sys.executable, "-B", "selfplay/gpu/confirm_g3.py", "--run", run, "--snap", str(p["pick"]),
                            "--seed0", str(a.seed0)],
                           cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(run, "confirm rc", r.returncode, (r.stdout or "").strip().splitlines()[-1:], flush=True)


if __name__ == "__main__":
    main()
