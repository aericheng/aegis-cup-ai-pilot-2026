"""Read-only analysis: why cone-hold time (t_att_a_s) fails to accumulate to
the 3.0s kill threshold in candidate/safe_official_sac_* rounds.

Cone condition (arena/referee.py Referee.step, matches arena/config.py
defaults): abs(ta_a_deg) <= 1.0 and 152.4m <= distance_m <= 914.4m
(500-3000 ft, FT2M=0.3048). t_att_a_s accumulates dt=1/60s per in-cone tick,
non-continuous (does not reset on exit); kill at t_att_a_s >= 3.0s.

IMPORTANT column-alignment note (see arena/match.py run_round): within one
CSV row, the obs_a/obs_b columns (a_own_*, b_own_*) are captured BEFORE that
tick's action/physics step, while the metric columns (ta_a_deg, distance_m,
t_att_a_s, mode_a, ...) are computed AFTER the step. So obs at row index k
is physically the same instant as the metrics at row index k-1. This script
aligns obs to metrics by reading obs from row k+1 when it wants the obs
that is physically simultaneous with the metrics at row k.

Usage:
    .venv/Scripts/python.exe tools/analyze_cone_hold.py \
        --runs runs/eg-base0925-merge_lag_fix-2026-09-25 \
               runs/eg-base0925-merge_lag_fix-seed1-2026-09-25 \
        --out docs/cone-hold-analysis.md

Rerunning regenerates docs/cone-hold-analysis.md from the CSV/JSON files;
this script does not modify anything under runs/.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Optional

FT2M = 0.3048
TA_MAX_DEG = 1.0
DIST_MIN_M = 500.0 * FT2M   # 152.4
DIST_MAX_M = 3000.0 * FT2M  # 914.4
DT = 1.0 / 60.0
WIN_TICKS = 30  # +-0.5s at 60Hz

DEFAULT_RUNS = [
    "runs/eg-base0925-merge_lag_fix-2026-09-25",
    "runs/eg-base0925-merge_lag_fix-seed1-2026-09-25",
]


def find_rounds(run_dirs: list[str], project_root: Path) -> list[tuple[str, str, Path, Path]]:
    out = []
    for rd in run_dirs:
        base = (project_root / rd / "candidate")
        for dist_dir in sorted(base.glob("safe_official_sac_*ft")):
            csvs = sorted(dist_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
            for csv_path in csvs:
                json_path = csv_path.with_suffix(".json")
                if json_path.exists():
                    out.append((rd, dist_dir.name, csv_path, json_path))
    return out


def load_round(csv_path: Path):
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
    return rows


def ang_diff_deg(a: float, b: float) -> float:
    """b - a wrapped to [-180, 180]."""
    d = (b - a + 180.0) % 360.0 - 180.0
    return d


def classify_exit(ta_v: bool, near_v: bool, far_v: bool) -> str:
    if ta_v and (near_v or far_v):
        return "both"
    if ta_v:
        return "ta_only"
    if near_v:
        return "too_close"
    if far_v:
        return "too_far"
    return "unknown"


def analyze_round(run_dir: str, dist_name: str, csv_path: Path, json_path: Path) -> dict:
    rows = load_round(csv_path)
    with open(json_path) as f:
        meta = json.load(f)
    n = len(rows)

    ta = [float(r["ta_a_deg"]) for r in rows]
    dist = [float(r["distance_m"]) for r in rows]
    t_att = [float(r["t_att_a_s"]) for r in rows]
    mode_a = [r["mode_a"] for r in rows]
    roll = [float(r["a_own_roll_deg"]) for r in rows]
    g = [float(r["a_own_g_acc"]) for r in rows]

    in_cone = [abs(ta[i]) <= TA_MAX_DEG and DIST_MIN_M <= dist[i] <= DIST_MAX_M for i in range(n)]

    recomputed_s = sum(in_cone) * DT
    csv_final_s = t_att[-1]
    json_final_s = meta["scores"]["a"]["t_att_s"]
    tick_err_csv = abs(recomputed_s - csv_final_s) / DT
    tick_err_json = abs(recomputed_s - json_final_s) / DT

    is_kill = (meta.get("reason") == "kill") and (meta.get("winner") == "a")

    # contiguous in-cone segments
    segments = []
    i = 0
    while i < n:
        if in_cone[i]:
            j = i
            while j < n and in_cone[j]:
                j += 1
            segments.append((i, j - 1))
            i = j
        else:
            i += 1
    seg_len_ticks = [e - s + 1 for s, e in segments]

    # exit events (segment end e where e+1 exists, i.e. not truncated by round end)
    exits = []
    for s, e in segments:
        if e + 1 >= n:
            continue
        exit_idx = e + 1
        ta_v = abs(ta[exit_idx]) > TA_MAX_DEG
        near_v = dist[exit_idx] < DIST_MIN_M
        far_v = dist[exit_idx] > DIST_MAX_M
        cause = classify_exit(ta_v, near_v, far_v)

        w0 = max(0, exit_idx - WIN_TICKS)
        w1 = min(n - 1, exit_idx + WIN_TICKS)
        window = range(w0, w1 + 1)

        modes_in_win = Counter(mode_a[k] for k in window)
        safety_ticks = sum(1 for k in window if mode_a[k].startswith("safety:"))

        # TA / distance instantaneous rate at exit (central diff on metric-metric cols)
        lo = max(0, exit_idx - 1)
        hi = min(n - 1, exit_idx + 1)
        dtc = (hi - lo) * DT
        ta_rate = (ta[hi] - ta[lo]) / dtc if dtc > 0 else float("nan")
        dist_rate = (dist[hi] - dist[lo]) / dtc if dtc > 0 else float("nan")

        # obs (roll, G) aligned to metric row k via obs row k+1
        g_vals = [g[k + 1] for k in window if k + 1 < n]
        roll_start_idx = w0 + 1
        roll_end_idx = w1 + 1
        roll_change = None
        if roll_start_idx < n and roll_end_idx < n:
            roll_change = ang_diff_deg(roll[roll_start_idx], roll[roll_end_idx])

        exits.append({
            "exit_idx": exit_idx,
            "cause": cause,
            "modes": modes_in_win,
            "safety_frac": safety_ticks / len(window),
            "ta_rate_dps": ta_rate,
            "dist_rate_mps": dist_rate,
            "g_mean": st.mean(g_vals) if g_vals else float("nan"),
            "g_max_abs": max((abs(x) for x in g_vals), default=float("nan")),
            "roll_change_deg": roll_change,
        })

    # Q4: "near cone but not in" ticks: TA in (1,5], distance in band
    near_ticks = 0
    ta_hist_in_band = Counter()  # bins over TA magnitude when distance in band
    for i in range(n):
        if not (DIST_MIN_M <= dist[i] <= DIST_MAX_M):
            continue
        a = abs(ta[i])
        if a <= 1.0:
            ta_hist_in_band["0-1"] += 1
        elif a <= 2.0:
            ta_hist_in_band["1-2"] += 1
        elif a <= 3.0:
            ta_hist_in_band["2-3"] += 1
        elif a <= 5.0:
            ta_hist_in_band["3-5"] += 1
        else:
            ta_hist_in_band["5+"] += 1
        if 1.0 < a <= 5.0:
            near_ticks += 1

    return {
        "run_dir": run_dir,
        "dist_name": dist_name,
        "csv_path": str(csv_path),
        "n_ticks": n,
        "is_kill": is_kill,
        "reason": meta.get("reason"),
        "winner": meta.get("winner"),
        "recomputed_s": recomputed_s,
        "csv_final_s": csv_final_s,
        "json_final_s": json_final_s,
        "tick_err_csv": tick_err_csv,
        "tick_err_json": tick_err_json,
        "cone_ticks": sum(in_cone),
        "n_segments": len(segments),
        "seg_len_ticks": seg_len_ticks,
        "exits": exits,
        "near_ticks": near_ticks,
        "ta_hist_in_band": ta_hist_in_band,
    }


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def fmt_ticks_s(ticks: list[int]) -> str:
    if not ticks:
        return "n/a"
    secs = sorted(t * DT for t in ticks)
    med = st.median(secs)
    p90 = secs[min(len(secs) - 1, int(round(0.9 * (len(secs) - 1))))]
    mx = secs[-1]
    return f"median={med:.3f}s p90={p90:.3f}s max={mx:.3f}s (n={len(secs)})"


def write_report(results: list[dict], out_path: Path, run_dirs: list[str]):
    n_rounds = len(results)
    kill_r = [r for r in results if r["is_kill"]]
    nonkill_r = [r for r in results if not r["is_kill"]]

    # --- acceptance check 2: JSON vs recomputed ---
    mismatches = [r for r in results if r["tick_err_json"] >= 1.0 - 1e-6]

    lines = []
    add = lines.append

    # ---------- 5-line conclusion (filled after computing aggregates below) ----------
    # placeholder, appended at the end before writing file (need aggregate numbers first)

    # ---------- Q1 ----------
    kill_cone_ticks = [r["cone_ticks"] for r in kill_r]
    nonkill_cone_ticks = [r["cone_ticks"] for r in nonkill_r]
    kill_nseg = [r["n_segments"] for r in kill_r]
    nonkill_nseg = [r["n_segments"] for r in nonkill_r]
    kill_segs_pool = [t for r in kill_r for t in r["seg_len_ticks"]]
    nonkill_segs_pool = [t for r in nonkill_r for t in r["seg_len_ticks"]]

    # ---------- Q2 ----------
    all_exits = [e for r in results for e in r["exits"]]
    kill_exits = [e for r in kill_r for e in r["exits"]]
    nonkill_exits = [e for r in nonkill_r for e in r["exits"]]

    def cause_counts(exits):
        c = Counter(e["cause"] for e in exits)
        total = sum(c.values())
        return c, total

    c_all, n_all = cause_counts(all_exits)
    c_kill, n_kill_exits = cause_counts(kill_exits)
    c_nonkill, n_nonkill_exits = cause_counts(nonkill_exits)

    # ---------- Q3 (aggregate across exit events, split by cause) ----------
    def agg_exit_metric(exits, key):
        vals = [e[key] for e in exits if e[key] is not None and not (isinstance(e[key], float) and e[key] != e[key])]
        return vals

    def summarize_exits(exits, label):
        if not exits:
            return f"{label}: n=0"
        ta_rates = agg_exit_metric(exits, "ta_rate_dps")
        dist_rates = agg_exit_metric(exits, "dist_rate_mps")
        g_means = agg_exit_metric(exits, "g_mean")
        g_maxes = agg_exit_metric(exits, "g_max_abs")
        roll_changes = agg_exit_metric(exits, "roll_change_deg")
        safety_fracs = [e["safety_frac"] for e in exits]
        mode_counter = Counter()
        for e in exits:
            mode_counter.update(e["modes"])
        top_modes = mode_counter.most_common(3)
        return (
            f"{label}: n={len(exits)} | TA rate median={st.median(ta_rates):.1f} deg/s | "
            f"dist rate(closure) median={st.median(dist_rates):.1f} m/s | "
            f"own G mean(window) median={st.median(g_means):.2f} max(window) median={st.median(g_maxes):.2f} | "
            f"|roll change| median={st.median([abs(x) for x in roll_changes]):.1f} deg | "
            f"safety-intervened tick frac median={st.median(safety_fracs):.2f} (mean={st.mean(safety_fracs):.2f}) | "
            f"top mode_a in window: {top_modes}"
        )

    # ---------- Q4 ----------
    total_near = sum(r["near_ticks"] for r in results)
    total_cone = sum(r["cone_ticks"] for r in results)
    near_kill = sum(r["near_ticks"] for r in kill_r)
    cone_kill = sum(r["cone_ticks"] for r in kill_r)
    near_nonkill = sum(r["near_ticks"] for r in nonkill_r)
    cone_nonkill = sum(r["cone_ticks"] for r in nonkill_r)

    hist_all = Counter()
    hist_kill = Counter()
    hist_nonkill = Counter()
    for r in results:
        hist_all.update(r["ta_hist_in_band"])
        if r["is_kill"]:
            hist_kill.update(r["ta_hist_in_band"])
        else:
            hist_nonkill.update(r["ta_hist_in_band"])

    # ================= build document =================
    add("# Cone-hold (t_att_a_s) 累積分析：safe_official_sac 60 局")
    add("")
    add("純現象分析，不含控制律改法建議。腳本：`tools/analyze_cone_hold.py`（可重跑，見檔頭 docstring）。")
    add("")
    add("## 結論（5 行）")
    add(f"1. 60 局中 {len(kill_r)} 局擊殺、{len(nonkill_r)} 局未擊殺；非擊殺局並非「進不了錐」，"
        f"而是錐內時間被切成多段、單段普遍很短：非擊殺局所有段落長度中位數為 "
        f"{st.median([t*DT for t in nonkill_segs_pool]):.3f}s（p90={sorted(t*DT for t in nonkill_segs_pool)[min(len(nonkill_segs_pool)-1,int(round(0.9*(len(nonkill_segs_pool)-1))))]:.3f}s），"
        f"遠低於 3.0s 門檻，擊殺局中位數為 {st.median([t*DT for t in kill_segs_pool]):.3f}s。")
    add(f"2. 出錐主因是 TA 超過 1°（純 TA 導致佔全部出錐事件 {pct(c_all.get('ta_only',0)/n_all)}），"
        f"距離跑出帶外（太近+太遠）合計只佔 {pct((c_all.get('too_close',0)+c_all.get('too_far',0))/n_all)}，"
        f"同時違反兩條件佔 {pct(c_all.get('both',0)/n_all)}——瓶頸在角度收斂/保持，不是距離控制。")
    add(f"3. 「接近錐但沒進」(TA 1–5°、距離在帶內) 的 tick 數是真正在錐內 tick 數的 "
        f"{ (total_near/total_cone if total_cone else float('nan')):.2f} 倍（全部 60 局合計 {total_near} vs {total_cone}），"
        f"顯示大量時間停在錐邊緣、TA 收斂不進 1° 窗。")
    add(f"4. 出錐前後 ±0.5s 窗內，擊殺局與非擊殺局的量化差異見表 5；整體上出錐時 TA 變化率、"
        f"距離變化率（接近率）與安全介入比例是判別擊殺/非擊殺的主要訊號（見下表）。")
    add(f"5. JSON `scores.a.t_att_s` 與本腳本用 `ta_a_deg`/`distance_m` 逐 tick 重算的錐內秒數，"
        f"60 局中 {len(mismatches)} 局誤差 ≥ 1 tick（1/60s）。")
    add("")

    add("## 資料範圍")
    add(f"- run 目錄：{', '.join(run_dirs)}")
    add(f"- 對手：`safe_official_sac`，距離 3000/6000/9000 ft，每距離 10 局，共處理 **{n_rounds} 局**")
    add(f"- 擊殺局 {len(kill_r)}、非擊殺局 {len(nonkill_r)}（判定：json `reason==\"kill\" and winner==\"a\"`）")
    add(f"- 錐條件（與 `arena/referee.py` Referee.step 一致）：`abs(ta_a_deg) <= 1.0` 且 "
        f"`{DIST_MIN_M:.1f}m <= distance_m <= {DIST_MAX_M:.1f}m`（500–3000 ft），dt=1/60s，出錐不歸零，滿 3.0s 擊殺")
    add("")

    add("## 驗收條件 2：t_att_a_s 交叉核對")
    add(f"- 60 局全部核對；用 CSV 逐 tick 的 `ta_a_deg`/`distance_m` 重算錐內秒數，與 JSON `scores.a.t_att_s` 比對")
    add(f"- 誤差 ≥ 1 tick（1/60s ≈ 0.01667s）的局數：**{len(mismatches)}**")
    if mismatches:
        for r in mismatches:
            add(f"  - {r['csv_path']}: recomputed={r['recomputed_s']:.6f}s json={r['json_final_s']:.6f}s "
                f"誤差={r['tick_err_json']:.3f} ticks")
    else:
        add("  - 無不符局。")
    add("")

    # ---------------- Q1 ----------------
    add("## Q1：每局錐內 tick／段數／段長分佈")
    add("")
    add("| 分組 | 局數 | 每局錐內 tick 中位數 | 每局段數中位數 | 段長 median/p90/max |")
    add("|---|---|---|---|---|")
    add(f"| 擊殺局 | {len(kill_r)} | {st.median(kill_cone_ticks) if kill_cone_ticks else float('nan'):.1f} | "
        f"{st.median(kill_nseg) if kill_nseg else float('nan'):.1f} | {fmt_ticks_s(kill_segs_pool)} |")
    add(f"| 非擊殺局 | {len(nonkill_r)} | {st.median(nonkill_cone_ticks) if nonkill_cone_ticks else float('nan'):.1f} | "
        f"{st.median(nonkill_nseg) if nonkill_nseg else float('nan'):.1f} | {fmt_ticks_s(nonkill_segs_pool)} |")
    add("")
    add("逐局明細（局=csv 檔名，t=擊殺/O=未擊殺；tick=錐內 tick 數；段數；最長段秒數）：")
    add("")
    add("| 局 | 距離組 | 結果 | 錐內 ticks | 段數 | 最長段(s) |")
    add("|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda r: (r["dist_name"], r["csv_path"])):
        longest = max(r["seg_len_ticks"]) * DT if r["seg_len_ticks"] else 0.0
        mark = "擊殺" if r["is_kill"] else r["reason"]
        add(f"| {Path(r['csv_path']).parent.parent.parent.name}/{Path(r['csv_path']).name} | {r['dist_name']} | {mark} | "
            f"{r['cone_ticks']} | {r['n_segments']} | {longest:.3f} |")
    add("")

    # ---------------- Q2 ----------------
    add("## Q2：出錐當下哪個條件先不成立")
    add("")
    add(f"- 全部出錐事件數：{n_all}（不含在錄影結束時仍在錐內、未真正離開的段落）")
    add("")
    add("| 分組 | n | TA 超過1°(純) | 太近(純) | 太遠(純) | 兩者同時 |")
    add("|---|---|---|---|---|---|")
    def row_causes(c, n, label):
        if n == 0:
            add(f"| {label} | 0 | - | - | - | - |")
            return
        add(f"| {label} | {n} | {pct(c.get('ta_only',0)/n)} | {pct(c.get('too_close',0)/n)} | "
            f"{pct(c.get('too_far',0)/n)} | {pct(c.get('both',0)/n)} |")
    row_causes(c_all, n_all, "全部")
    row_causes(c_kill, n_kill_exits, "擊殺局")
    row_causes(c_nonkill, n_nonkill_exits, "非擊殺局")
    add("")

    # ---------------- Q3 ----------------
    add("## Q3：出錐前後 ±0.5s 窗（mode_a／TA 變化率／接近率／G／roll／safety 介入）")
    add("")
    add("（obs 欄 a_own_g_acc / a_own_roll_deg 依「同列 obs 與 metric 差 1 tick」對齊：取 row k+1 的 obs 對應 row k 的 metric，見腳本 docstring）")
    add("")
    add(f"- {summarize_exits(all_exits, '全部出錐事件')}")
    add(f"- {summarize_exits(kill_exits, '擊殺局出錐事件')}")
    add(f"- {summarize_exits(nonkill_exits, '非擊殺局出錐事件')}")
    add("")
    add("依出錐原因分組：")
    for cause in ("ta_only", "too_close", "too_far", "both"):
        sub = [e for e in all_exits if e["cause"] == cause]
        add(f"- {summarize_exits(sub, f'原因={cause}')}")
    add("")

    # ---------------- Q4 ----------------
    add("## Q4：接近錐但沒進 vs 真正在錐內")
    add("")
    add("| 分組 | 在帶內近錐(TA 1–5°) ticks | 真正錐內 ticks | 比例(近錐/錐內) |")
    add("|---|---|---|---|")
    add(f"| 全部 | {total_near} | {total_cone} | {(total_near/total_cone if total_cone else float('nan')):.2f} |")
    add(f"| 擊殺局 | {near_kill} | {cone_kill} | {(near_kill/cone_kill if cone_kill else float('nan')):.2f} |")
    add(f"| 非擊殺局 | {near_nonkill} | {cone_nonkill} | {(near_nonkill/cone_nonkill if cone_nonkill else float('nan')):.2f} |")
    add("")
    add("TA 在距離帶內時的分佈直方圖（tick 數，分箱依 |ta_a_deg|）：")
    add("")
    add("| 分組 | 0–1° | 1–2° | 2–3° | 3–5° | 5°+ |")
    add("|---|---|---|---|---|---|")
    def hist_row(h, label):
        total = sum(h.values())
        if total == 0:
            add(f"| {label} | - | - | - | - | - |")
            return
        add(f"| {label} | {pct(h.get('0-1',0)/total)} | {pct(h.get('1-2',0)/total)} | "
            f"{pct(h.get('2-3',0)/total)} | {pct(h.get('3-5',0)/total)} | {pct(h.get('5+',0)/total)} |")
    hist_row(hist_all, "全部")
    hist_row(hist_kill, "擊殺局")
    hist_row(hist_nonkill, "非擊殺局")
    add("")

    # ---------------- Q5 ----------------
    add("## Q5：擊殺局 vs 非擊殺局的主要差異（數字）")
    add("")
    add(f"1. 段長：擊殺局段長中位數 {st.median([t*DT for t in kill_segs_pool]):.3f}s，"
        f"非擊殺局 {st.median([t*DT for t in nonkill_segs_pool]):.3f}s"
        f"（p90 分別 {sorted(t*DT for t in kill_segs_pool)[min(len(kill_segs_pool)-1,int(round(0.9*(len(kill_segs_pool)-1))))]:.3f}s / "
        f"{sorted(t*DT for t in nonkill_segs_pool)[min(len(nonkill_segs_pool)-1,int(round(0.9*(len(nonkill_segs_pool)-1))))]:.3f}s）。")
    add(f"2. 每局段數中位數：擊殺局 {st.median(kill_nseg) if kill_nseg else float('nan'):.1f}，"
        f"非擊殺局 {st.median(nonkill_nseg) if nonkill_nseg else float('nan'):.1f}。")
    add(f"3. 出錐原因佔比：擊殺局純 TA 出錐 {pct(c_kill.get('ta_only',0)/n_kill_exits) if n_kill_exits else float('nan')}，"
        f"非擊殺局 {pct(c_nonkill.get('ta_only',0)/n_nonkill_exits) if n_nonkill_exits else float('nan')}。")
    add(f"4. 近錐/錐內比例：擊殺局 {(near_kill/cone_kill if cone_kill else float('nan')):.2f}，"
        f"非擊殺局 {(near_nonkill/cone_nonkill if cone_nonkill else float('nan')):.2f}。")
    kill_safety = [e["safety_frac"] for e in kill_exits]
    nonkill_safety = [e["safety_frac"] for e in nonkill_exits]
    add(f"5. 出錐窗內 safety 介入 tick 比例中位數：擊殺局 {st.median(kill_safety) if kill_safety else float('nan'):.2f}，"
        f"非擊殺局 {st.median(nonkill_safety) if nonkill_safety else float('nan'):.2f}。")
    add("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--out", default="docs/cone-hold-analysis.md")
    ap.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()

    project_root = Path(args.project_root)
    round_files = find_rounds(args.runs, project_root)
    if not round_files:
        raise SystemExit(f"no rounds found under {args.runs}")

    results = []
    for run_dir, dist_name, csv_path, json_path in round_files:
        results.append(analyze_round(run_dir, dist_name, csv_path, json_path))

    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(results, out_path, args.runs)

    print(f"processed {len(results)} rounds -> {out_path}")
    mismatches = [r for r in results if r["tick_err_json"] >= 1.0 - 1e-6]
    print(f"tick-mismatch rounds (>=1 tick vs json): {len(mismatches)}")


if __name__ == "__main__":
    main()
