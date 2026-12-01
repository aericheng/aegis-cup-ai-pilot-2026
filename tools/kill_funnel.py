"""擊殺漏斗／帶內追蹤 新舊開局對照（純讀、唯讀分析，不含任何控制律修改）。

可重用腳本：吃任意數量「run 目錄清單」分組（``--group NAME dir1 dir2 ...``，
可重複），每組目錄結構皆比照既有 eval_gate 輸出
（``<run_dir>/<side>/<opponent>_{dist}ft/round_{r}.{csv,json}``），輸出 6 組
markdown 對照表（同一支腳本同一套定義分別套用到每一組，互相可比）。

本次用法（2026-10-04，CAS 340 新開局 vs 10-01 舊開局）：

    .venv/Scripts/python.exe tools/kill_funnel.py \
        --group NEW runs/eg-cas340-0929b-s0-2026-10-04 runs/eg-cas340-0929b-s1-2026-10-04 \
                     runs/eg-cas340-0929b-s2-2026-10-04 runs/eg-cas340-0929b-s3-2026-10-04 \
                     runs/eg-cas340-0929b-s4-2026-10-04 runs/eg-cas340-0929b-s5-2026-10-04 \
        --group OLD runs/verify-safetyfix-s0 runs/verify-safetyfix-s1 runs/verify-safetyfix-s2 \
                     runs/verify-safetyfix-s3 runs/verify-safetyfix-s4 runs/verify-safetyfix-s5 \
        --side candidate --opponent safe_official_sac \
        --out-dir <scratchpad>/funnel_out --out-md <scratchpad>/funnel_tables.md

定義（取自 ``arena/config.py``／``arena/referee.py``，與
``tools/diagnose_inrange_0929b.py``／``tools/analyze_cone_exit.py`` 完全一致，
非本腳本自訂）：

- 攻擊錐（cone）＝ ``abs(ta_a_deg) <= 1.0`` 且 ``152.4 <= distance_m <= 914.4``。
- 距離帶（band）＝僅 ``152.4 <= distance_m <= 914.4``（不含角度）。
- 漏斗三分類：``kill``＝``reason=="kill" and winner=="a"``；其餘局中
  ``scores.a.t_att_s>0`` 為 ``nokill_cone``（進過錐但未達 3 s 累積），
  ``t_att_s==0`` 為 ``never_cone``（從未進錐）。
- 離錐出／入方向（above／below／side）沿用 ``tools/analyze_cone_exit.py``
  的 ``vertical_above``／``vertical_below``／``lateral`` 定義：在離錐那一
  tick 用 ``compute_geometry``＋``_ned_to_body`` 重算機身座標系下目標方位角
  az（+ 向右）與仰角 el（+ 向上），``el>0 且 |el|>=|az|``→above、
  ``el<0 且 |el|>=|az|``→below、``|az|>|el|``→side。

本腳本新定義的唯一指標（舊診斷文件未定義過）：「首次交會」
``t_merge``。這批資料的交戰不是單純迎頭對衝一次就結束，而是先拉開
（最遠可達數千公尺）、再多階段接近／盤旋，距離曲線本身會有很多小幅
起伏，因此「兩機第一次錯身」沒有唯一正確定義。本腳本採用簡化的
zigzag／prominence 演算法（見 ``find_first_merge_idx``）：對
``distance_m`` 做 31-tick（≈0.5 s）置中移動平均後，追蹤「上一個波峰」，
當距離從波峰拉近 ≥1000 m（略大於攻擊帶上限 914.4 m，即一個帶寬）判定
進入「接近段」，再從該段的最低點反彈 ≥1000 m 判定「已遠離」，回傳第一個
滿足此條件的最低點 tick，視為「第一次顯著接近並拉開」＝交會。這是較
粗的操作型定義，非唯一答案；報告中同時列出「全局最近距離」
（``t_global_min``／``d_global_min``，單純取整局最小值，定義明確、互為
對照）供交叉核對，任何單一局都可以直接開 CSV 肉眼核對。

輸出：
- ``--out-dir``：每組寫一份 ``rounds_<label>.csv``（逐局）、
  ``q4_exits_<label>.csv``（逐次離錐），供獨立重算。
- ``--out-md``（可省略，省略則只印到 stdout）：六個問題的 markdown 對照表。
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.agents.bfm_v1 import BfmV1Config, _ned_to_body, compute_geometry  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402

MIN_M, MAX_M = 152.4, 914.4
CONE_DEG = 1.0
HZ = 60.0
DT = 1.0 / HZ
FPS_TO_KTS = 0.5924838012959  # 1 ft/s in knots (1 kt = 1.68781 ft/s)
DOWNSAMPLE_EVERY = 6  # 60 Hz -> 10 Hz for pooled tick-level stats (Q5 vt)

TA_BIN_EDGES = [0.0, 1.0, 1.5, 3.0, 5.0, 10.0, 30.0, float("inf")]
TA_BIN_LABELS = ["<=1", "1-1.5", "1.5-3", "3-5", "5-10", "10-30", ">30"]

MODE_TOKENS = [
    "fine", "coarse", "merge_break", "safety:ground", "safety:g_limit",
    "safety:speed_floor", "alt_no_dive", "alt_hard_climb", "rl_tracking",
]
SAFETY_HIGHLIGHT_TOKENS = ["safety:ground", "alt_no_dive", "alt_hard_climb"]

MERGE_SMOOTH_WIN = 31       # ticks (~0.5s @60Hz), centered rolling mean
MERGE_PROMINENCE_M = 1000.0  # > band max range (914.4m); see module docstring

USECOLS = sorted(set([
    "tick", "t", "distance_m", "ta_a_deg", "mode_a",
    "a_own_alt_ft", "b_own_alt_ft", "a_own_vt_fps", "b_own_vt_fps",
] + [f"a_{k}" for k in OBS_ICD_KEY_NAMES]))

_GEOM_CFG = BfmV1Config()


# ---------------------------------------------------------------------------
# geometry / segment helpers (identical definitions to
# tools/diagnose_inrange_0929b.py and tools/analyze_cone_exit.py)
# ---------------------------------------------------------------------------

def geom_az_el(obs_row: np.ndarray):
    g = compute_geometry(obs_row, _GEOM_CFG)
    b = _ned_to_body(g.los_actual_ned, obs_row[5], obs_row[4], obs_row[3])  # psi, theta, phi
    az = float(np.degrees(np.arctan2(b[1], b[0])))
    el = float(np.degrees(np.arctan2(-b[2], b[0])))
    return az, el


def find_segments(mask: np.ndarray):
    """Contiguous True-runs of a boolean array -> list of (start, end), end exclusive."""
    if mask.size == 0:
        return []
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    starts = idx[0::2]
    ends = idx[1::2]
    return list(zip(starts.tolist(), ends.tolist()))


def find_first_merge_idx(d: np.ndarray, smooth_win: int = MERGE_SMOOTH_WIN,
                          prominence_m: float = MERGE_PROMINENCE_M) -> Optional[int]:
    """First confirmed distance trough (zigzag/prominence), see module docstring."""
    n = len(d)
    if n < 3:
        return None
    s = pd.Series(d).rolling(smooth_win, center=True, min_periods=1).mean().to_numpy()
    state = "up"
    peak = s[0]
    trough = s[0]
    trough_idx = 0
    for i in range(1, n):
        if state == "up":
            if s[i] > peak:
                peak = s[i]
            elif peak - s[i] >= prominence_m:
                state = "down"
                trough = s[i]
                trough_idx = i
        else:
            if s[i] < trough:
                trough = s[i]
                trough_idx = i
            elif s[i] - trough >= prominence_m:
                return trough_idx
    return None


def classify_round(j: dict) -> str:
    kill = (j["reason"] == "kill" and j["winner"] == "a")
    t_att = j["scores"]["a"]["t_att_s"]
    if kill:
        return "kill"
    return "nokill_cone" if t_att > 0 else "never_cone"


# ---------------------------------------------------------------------------
# data iteration
# ---------------------------------------------------------------------------

def iter_round_paths(run_roots: List[Path], side: str, opponent: str, dists: List[int], n_rounds: int):
    for run_root in run_roots:
        seed_label = run_root.name
        for dist in dists:
            cell = run_root / side / f"{opponent}_{dist}ft"
            for r in range(n_rounds):
                csv_path = cell / f"round_{r}.csv"
                json_path = cell / f"round_{r}.json"
                if not csv_path.exists() or not json_path.exists():
                    raise FileNotFoundError(f"missing round file: {csv_path}")
                yield dict(seed=seed_label, dist_ft=dist, round=r, csv=csv_path, json=json_path)


def process_round(info: dict, group_label: str, acc: dict):
    j = json.loads(info["json"].read_text(encoding="utf-8"))
    funnel = classify_round(j)
    df = pd.read_csv(info["csv"], usecols=USECOLS)
    n = len(df)
    t = df["t"].to_numpy()
    d = df["distance_m"].to_numpy()
    ta_abs = df["ta_a_deg"].abs().to_numpy()
    mode = df["mode_a"].astype(str).fillna("").to_numpy()
    alt_a = df["a_own_alt_ft"].to_numpy()
    alt_b = df["b_own_alt_ft"].to_numpy()
    vt_a_kts = df["a_own_vt_fps"].to_numpy() * FPS_TO_KTS
    vt_b_kts = df["b_own_vt_fps"].to_numpy() * FPS_TO_KTS

    inband = (d >= MIN_M) & (d <= MAX_M)
    cone = inband & (ta_abs <= CONE_DEG)

    round_key = f"{group_label}_{info['seed']}_{info['dist_ft']}ft_r{info['round']}"
    t_att_json = float(j["scores"]["a"]["t_att_s"])

    band_idxs = np.flatnonzero(d <= MAX_M)
    t_band_first = float(t[band_idxs[0]]) if band_idxs.size else float("nan")
    cone_idxs = np.flatnonzero(cone)
    t_cone_first = float(t[cone_idxs[0]]) if cone_idxs.size else float("nan")

    merge_idx = find_first_merge_idx(d)
    gmin_idx = int(np.argmin(d))
    t_merge = float(t[merge_idx]) if merge_idx is not None else float("nan")
    d_merge = float(d[merge_idx]) if merge_idx is not None else float("nan")

    acc["rounds"].append(dict(
        group=group_label, seed=info["seed"], dist_ft=info["dist_ft"], r=info["round"],
        round_key=round_key, funnel=funnel, reason=j["reason"], winner=j["winner"],
        t_att_json=t_att_json,
        band_entered=bool(band_idxs.size), t_band_first=t_band_first,
        cone_entered=bool(cone_idxs.size), t_cone_first=t_cone_first,
        merge_found=merge_idx is not None, t_merge=t_merge, d_merge=d_merge,
        t_global_min=float(t[gmin_idx]), d_global_min=float(d[gmin_idx]),
        t_merge_to_band=(t_band_first - t_merge) if (merge_idx is not None and band_idxs.size) else float("nan"),
        t_merge_to_cone=(t_cone_first - t_merge) if (merge_idx is not None and cone_idxs.size) else float("nan"),
        min_alt_a_ft=float(alt_a.min()), min_alt_b_ft=float(alt_b.min()),
    ))

    # Q3: TA-bin pooled time share within band
    ta_bin = np.digitize(ta_abs, TA_BIN_EDGES[1:-1])
    for b, label in enumerate(TA_BIN_LABELS):
        sel = inband & (ta_bin == b)
        acc["q3_bin_ticks"][(group_label, label)] += int(sel.sum())
    acc["q3_inband_ticks"][group_label] += int(inband.sum())

    # Q4: cone exit segments
    segs = find_segments(cone)
    obs_cols = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
    obs_mat = df[obs_cols].to_numpy(dtype=np.float64)
    for s, e in segs:
        if e >= n:
            end_kind, sub = "round_end", None
        else:
            d_end = d[e]
            if d_end > MAX_M or d_end < MIN_M:
                end_kind, sub = "distance", None
            else:
                end_kind = "angle"
                az_x, el_x = geom_az_el(obs_mat[e])
                if el_x > 0 and abs(el_x) >= abs(az_x):
                    sub = "above"
                elif el_x < 0 and abs(el_x) >= abs(az_x):
                    sub = "below"
                else:
                    sub = "side"
        acc["q4_exits"].append(dict(group=group_label, round=round_key, funnel=funnel,
                                     end_kind=end_kind, sub=sub))

    # Q5: pooled vt while inband (10 Hz downsample), mode-token tick share (all ticks),
    # per-round min altitude
    idxs_band = np.flatnonzero(inband)[::DOWNSAMPLE_EVERY]
    acc["q5_vt_a"][group_label].extend(vt_a_kts[idxs_band].tolist())
    acc["q5_vt_b"][group_label].extend(vt_b_kts[idxs_band].tolist())
    for tok in MODE_TOKENS:
        cnt = int(np.sum(np.char.find(mode.astype(str), tok) >= 0))
        acc["q5_mode_tok_ticks"][(group_label, tok)] += cnt
    acc["q5_total_ticks"][group_label] += n
    acc["q5_round_min_alt_a"][group_label].append(float(alt_a.min()))

    return round_key


# ---------------------------------------------------------------------------
# stats helpers
# ---------------------------------------------------------------------------

def median(xs):
    xs = [x for x in xs if x == x]
    return float(st.median(xs)) if xs else float("nan")


def pct(xs, p):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    k = max(0, min(len(xs) - 1, int(round(p * (len(xs) - 1)))))
    return float(xs[k])


def fmt(x, nd=2):
    if x != x:  # NaN
        return "n/a"
    return f"{x:.{nd}f}"


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                  description=__doc__)
    ap.add_argument("--group", action="append", nargs="+", metavar=("NAME", "RUN_DIRS"),
                     required=True,
                     help="--group NAME run_dir1 run_dir2 ... (repeatable; each run_dir "
                          "contains <side>/<opponent>_<dist>ft/round_*.{csv,json})")
    ap.add_argument("--side", default="candidate", choices=["candidate", "baseline"])
    ap.add_argument("--opponent", default="safe_official_sac")
    ap.add_argument("--dists", nargs="+", type=int, default=[3000, 6000, 9000])
    ap.add_argument("--n-rounds", type=int, default=10)
    ap.add_argument("--out-dir", default=None, help="directory to dump per-round / per-exit CSVs")
    ap.add_argument("--out-md", default=None, help="path to write the combined markdown tables")
    args = ap.parse_args()

    groups: Dict[str, List[Path]] = {}
    for g in args.group:
        name, dirs = g[0], g[1:]
        if not dirs:
            raise SystemExit(f"--group {name} needs at least one run dir")
        groups[name] = [Path(dd) for dd in dirs]
    group_labels = list(groups.keys())

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    acc = dict(
        rounds=[],
        q3_bin_ticks=defaultdict(int),
        q3_inband_ticks=defaultdict(int),
        q4_exits=[],
        q5_vt_a=defaultdict(list),
        q5_vt_b=defaultdict(list),
        q5_mode_tok_ticks=defaultdict(int),
        q5_total_ticks=defaultdict(int),
        q5_round_min_alt_a=defaultdict(list),
    )

    for label, run_roots in groups.items():
        rounds = list(iter_round_paths(run_roots, args.side, args.opponent, args.dists, args.n_rounds))
        print(f"[info] group {label}: processing {len(rounds)} rounds from {len(run_roots)} run dirs ...")
        for i, info in enumerate(rounds):
            process_round(info, label, acc)
            if (i + 1) % 60 == 0:
                print(f"[info]   {label}: {i + 1}/{len(rounds)} done")

    round_df = pd.DataFrame(acc["rounds"])
    exits_df = pd.DataFrame(acc["q4_exits"])

    if out_dir:
        round_df.to_csv(out_dir / "rounds.csv", index=False)
        exits_df.to_csv(out_dir / "q4_exits.csv", index=False)
        print(f"[info] wrote {out_dir / 'rounds.csv'} ({len(round_df)} rows), "
              f"{out_dir / 'q4_exits.csv'} ({len(exits_df)} rows)")

    md_parts = []

    # ---- Q1: funnel ----
    print("\n" + "=" * 70 + "\nQ1: kill funnel (counts)\n" + "=" * 70)
    rows = []
    for label in group_labels:
        g = round_df[round_df.group == label]
        n_total = len(g)
        counts = g["funnel"].value_counts().to_dict()
        k = counts.get("kill", 0)
        nk = counts.get("nokill_cone", 0)
        nc = counts.get("never_cone", 0)
        rows.append([label, n_total, f"{k} ({100*k/n_total:.1f}%)",
                     f"{nk} ({100*nk/n_total:.1f}%)", f"{nc} ({100*nc/n_total:.1f}%)"])
    t1 = md_table(["group", "n_rounds", "kill", "nokill_cone (進過錐未成)", "never_cone (從未進錐)"], rows)
    print(t1)
    md_parts.append("### Q1a: 漏斗三段局數\n\n" + t1)

    rows = []
    for label in group_labels:
        g = round_df[(round_df.group == label) & (round_df.funnel == "nokill_cone")]
        t_att = g["t_att_json"]
        n = len(t_att)
        lt1 = int((t_att < 1).sum())
        b12 = int(t_att.between(1, 2, inclusive="left").sum())
        ge2 = int((t_att >= 2).sum())
        rows.append([label, n, f"{lt1} ({100*lt1/n:.1f}%)" if n else "n/a",
                     f"{b12} ({100*b12/n:.1f}%)" if n else "n/a",
                     f"{ge2} ({100*ge2/n:.1f}%)" if n else "n/a",
                     fmt(median(t_att.tolist()), 3)])
    t1b = md_table(["group", "n_nokill_cone", "t_att<1s", "1s<=t_att<2s", "t_att>=2s", "median t_att(s)"], rows)
    print("\n" + t1b)
    md_parts.append("\n### Q1b: 未成局累積 t_att 分佈\n\n" + t1b)

    # ---- Q2: timing ----
    print("\n" + "=" * 70 + "\nQ2: engagement timing (median [p25,p75], seconds)\n" + "=" * 70)

    def timing_row(label, dist_label, sub):
        def q(col, filt=None):
            xs = sub[col]
            if filt is not None:
                xs = sub.loc[filt, col]
            xs = xs.tolist()
            return f"{fmt(median(xs),1)} [{fmt(pct(xs,0.25),1)},{fmt(pct(xs,0.75),1)}] (n={sum(x==x for x in xs)}/{len(sub)})"
        return [label, dist_label, q("t_merge"), q("t_merge_to_band"), q("t_merge_to_cone"), q("t_cone_first")]

    rows = []
    for label in group_labels:
        g = round_df[round_df.group == label]
        rows.append(timing_row(label, "ALL", g))
        for dist in args.dists:
            rows.append(timing_row(label, f"{dist}ft", g[g.dist_ft == dist]))
    t2 = md_table(["group", "dist", "t_merge", "t_merge->band", "t_merge->cone", "t_cone_first(abs)"], rows)
    print(t2)
    md_parts.append("\n### Q2: 交會／入帶／進錐時間\n\n" + t2)

    rows = []
    for label in group_labels:
        g = round_df[round_df.group == label]
        rows.append([label, int(g.merge_found.sum()), len(g),
                     int(g.band_entered.sum()), int(g.cone_entered.sum())])
    t2b = md_table(["group", "n_merge_found", "n_rounds", "n_band_entered", "n_cone_entered"], rows)
    print("\n" + t2b)
    md_parts.append("\n### Q2b: 交會偵測／入帶／進錐成功局數\n\n" + t2b)

    # t_merge_to_band / t_merge_to_cone can be bimodal (band/cone entry can
    # precede OR follow the confirmed merge trough -- see module docstring on
    # multi-phase engagements), so report the sign split alongside the
    # median/p25/p75 in Q2 above rather than relying on the median alone.
    rows = []
    for label in group_labels:
        g = round_df[round_df.group == label]
        for dist_label, sub in [("ALL", g)] + [(f"{dist}ft", g[g.dist_ft == dist]) for dist in args.dists]:
            for col, col_label in [("t_merge_to_band", "band"), ("t_merge_to_cone", "cone")]:
                xs = sub[col].tolist()
                valid = [x for x in xs if x == x]
                n = len(valid)
                neg = sum(1 for x in valid if x < 0)
                rows.append([label, dist_label, col_label, n,
                             f"{neg} ({100*neg/n:.1f}%)" if n else "n/a",
                             f"{n-neg} ({100*(n-neg)/n:.1f}%)" if n else "n/a"])
    t2c = md_table(["group", "dist", "metric", "n", "先入帶/進錐後才交會 (delta<0)", "先交會才入帶/進錐 (delta>=0)"], rows)
    print("\n" + t2c)
    md_parts.append("\n### Q2c: 入帶／進錐與交會的先後順序（上表 median 若橫跨正負值，以此表為準）\n\n" + t2c)

    # ---- Q3: TA bin time share within band ----
    print("\n" + "=" * 70 + "\nQ3: TA-bin share of in-band time (%)\n" + "=" * 70)
    rows = []
    for ta_label in TA_BIN_LABELS:
        row = [ta_label]
        for label in group_labels:
            total = acc["q3_inband_ticks"][label]
            ticks = acc["q3_bin_ticks"][(label, ta_label)]
            row.append(f"{100.0*ticks/total:.2f}" if total else "n/a")
        rows.append(row)
    t3 = md_table(["ta_bin(deg)"] + group_labels, rows)
    print(t3)
    md_parts.append("\n### Q3: 帶內 TA 分佈（占帶內時間 %）\n\n" + t3)

    # ---- Q4: cone exits ----
    print("\n" + "=" * 70 + "\nQ4: cone exits -- reason (angle/distance/round_end) and direction\n" + "=" * 70)
    rows = []
    for label in group_labels:
        e = exits_df[exits_df.group == label]
        n = len(e)
        counts = e["end_kind"].value_counts().to_dict()
        ang = counts.get("angle", 0)
        dist_ = counts.get("distance", 0)
        re_ = counts.get("round_end", 0)
        n_real = ang + dist_
        rows.append([label, n, n_real, f"{ang} ({100*ang/n_real:.1f}%)" if n_real else "n/a",
                     f"{dist_} ({100*dist_/n_real:.1f}%)" if n_real else "n/a",
                     f"{re_} (excl.)"])
    t4 = md_table(["group", "n_cone_segs_total", "n_exits(angle+distance)", "angle型", "distance型", "round_end(非離錐)"], rows)
    print(t4)
    md_parts.append("\n### Q4a: 離錐次數與原因\n\n" + t4)

    rows = []
    for label in group_labels:
        e = exits_df[(exits_df.group == label) & (exits_df.end_kind == "angle")]
        n = len(e)
        counts = e["sub"].value_counts().to_dict()
        ab = counts.get("above", 0)
        be = counts.get("below", 0)
        si = counts.get("side", 0)
        rows.append([label, n, f"{ab} ({100*ab/n:.1f}%)" if n else "n/a",
                     f"{be} ({100*be/n:.1f}%)" if n else "n/a",
                     f"{si} ({100*si/n:.1f}%)" if n else "n/a"])
    t4b = md_table(["group", "n_angle_exits", "above(上方)", "below(下方)", "side(側邊)"], rows)
    print("\n" + t4b)
    md_parts.append("\n### Q4b: 離錐時目標方位（僅 angle 型離錐）\n\n" + t4b)

    # ---- Q5: speed/altitude/safety ----
    print("\n" + "=" * 70 + "\nQ5: speed (in-band), safety-layer tick share, min altitude\n" + "=" * 70)
    rows = []
    for label in group_labels:
        va = acc["q5_vt_a"][label]
        vb = acc["q5_vt_b"][label]
        rows.append([label, f"{fmt(median(va),1)} [{fmt(pct(va,0.25),1)},{fmt(pct(va,0.75),1)}]",
                     f"{fmt(median(vb),1)} [{fmt(pct(vb,0.25),1)},{fmt(pct(vb,0.75),1)}]"])
    t5 = md_table(["group", "A vt median[p25,p75] (kt)", "B vt median[p25,p75] (kt)"], rows)
    print(t5)
    md_parts.append("\n### Q5a: 帶內速度（CAS/TAS 皆取自 CSV vt，單位 kt）\n\n" + t5)

    rows = []
    for tok in MODE_TOKENS:
        row = [tok + (" **" if tok in SAFETY_HIGHLIGHT_TOKENS else "")]
        for label in group_labels:
            total = acc["q5_total_ticks"][label]
            cnt = acc["q5_mode_tok_ticks"][(label, tok)]
            row.append(f"{100.0*cnt/total:.2f}%" if total else "n/a")
        rows.append(row)
    t5b = md_table(["mode_a token"] + group_labels, rows)
    print("\n" + t5b)
    md_parts.append("\n### Q5b: mode_a 各 token 觸發 tick 占全部 tick 比例（** = 使用者點名的安全層標籤）\n\n" + t5b)

    rows = []
    for label in group_labels:
        mins = acc["q5_round_min_alt_a"][label]
        rows.append([label, fmt(min(mins), 1) if mins else "n/a", fmt(median(mins), 1)])
    t5c = md_table(["group", "全局最低高度(ft)", "逐局最低高度中位數(ft)"], rows)
    print("\n" + t5c)
    md_parts.append("\n### Q5c: A 側最低高度\n\n" + t5c)

    # ---- Q6: loss/non-win reason distribution ----
    print("\n" + "=" * 70 + "\nQ6: non-kill-by-A round reason/winner distribution\n" + "=" * 70)
    rows = []
    reasons = sorted(round_df.loc[round_df.funnel != "kill", "reason"].unique().tolist())
    for label in group_labels:
        g = round_df[(round_df.group == label) & (round_df.funnel != "kill")]
        n = len(g)
        counts = g["reason"].value_counts().to_dict()
        wcounts = g["winner"].value_counts().to_dict()
        row = [label, n]
        for rs in reasons:
            c = counts.get(rs, 0)
            row.append(f"{c} ({100*c/n:.1f}%)" if n else "n/a")
        row.append(f"a={wcounts.get('a',0)} b={wcounts.get('b',0)} none={wcounts.get(None,0)+g['winner'].isna().sum()}")
        rows.append(row)
    t6 = md_table(["group", "n_nonkill_rounds"] + reasons + ["winner"], rows)
    print(t6)
    md_parts.append("\n### Q6: 未由 A 擊殺局的 reason／winner 分佈\n\n" + t6)

    if args.out_md:
        out_md_path = Path(args.out_md)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text("\n".join(md_parts) + "\n", encoding="utf-8")
        print(f"\n[done] wrote markdown tables to {out_md_path}")


if __name__ == "__main__":
    main()
