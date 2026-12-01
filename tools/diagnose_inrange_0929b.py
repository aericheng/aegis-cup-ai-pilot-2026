"""0929b 距離帶內追蹤診斷（純讀、唯讀分析，不含任何控制律修改）。

資料：``runs/verify-safetyfix-s{0..5}/candidate/safe_official_sac_{3000,6000,9000}ft/
round_{0..9}.{csv,json}``，共 180 局，A 側＝0929b
（``bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,
alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150,
g_loop_v3=True``）。所有定義直接取自 ``arena/config.py``／``arena/referee.py``：

- 攻擊錐（cone）＝ ``abs(ta_a_deg) <= 1.0`` 且 ``152.4 <= distance_m <= 914.4``
  （``cone_half_angle_deg=1.0``、``attack_min/max_range_ft=500/3000``，
  ``referee.py`` 第 202-205 行）。
- 距離帶（band）＝僅 ``152.4 <= distance_m <= 914.4``（不含角度）。
- ``t_att_a_s`` 累積不歸零（``kill_requires_continuous=False``），每 tick
  在錐內 += dt＝1/60 s（``referee.py`` 第 208-210、232 行）；因此單局 CSV 內
  cone==True 的 tick 數 / 60 應等於該局 json 的 ``scores.a.t_att_s``（§6 會
  驗證，誤差 ≤1 tick）。

本腳本只讀取既有的 round CSV/JSON 與 ``arena/agents/bfm_v1.py`` 的
``compute_geometry``（唯讀呼叫，不修改任何檔案），用來在 Q2 的錐段結束
時刻重算機頭偏軸角的方位/仰角分量（az/el），藉此判斷 lateral_drift／
crossed_through_center（定義見 ``classify_cone_exit()`` docstring）。

輸出：預設把所有表格（CSV）寫到 ``--out-dir``（預設在 scratchpad，不進
repo，見執行說明），並把關鍵數字印到 stdout，供人工謄寫進
``docs/diagnosis-0929b-inrange.md``。

重跑指令：
    .venv/Scripts/python.exe tools/diagnose_inrange_0929b.py \
        --out-dir "<scratch>"
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.agents.bfm_v1 import BfmV1Config, _ned_to_body, compute_geometry  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402

MIN_M, MAX_M = 152.4, 914.4
CONE_DEG = 1.0
HZ = 60.0
DT = 1.0 / HZ
KILL_SECONDS = 3.0
DOWNSAMPLE_EVERY = 6  # 60 Hz -> 10 Hz for pooled tick-level stats (Q1/Q4/Q5)

SEEDS = range(6)
DISTS = (3000, 6000, 9000)
N_ROUNDS = 10

RUN_DIR_FMT = "runs/verify-safetyfix-s{seed}/candidate/safe_official_sac_{dist}ft"

TA_BIN_EDGES = [0.0, 1.0, 1.5, 3.0, 5.0, 10.0, 30.0, float("inf")]
TA_BIN_LABELS = ["<=1", "1-1.5", "1.5-3", "3-5", "5-10", "10-30", ">30"]

MODE_TOKENS = [
    "fine", "coarse", "merge_break", "safety:ground", "safety:g_limit",
    "safety:speed_floor", "alt_no_dive", "alt_hard_climb", "rl_tracking",
]

USECOLS = sorted(set([
    "tick", "t", "distance_m", "ta_a_deg", "aa_a_deg", "mode_a", "t_att_a_s",
    "a_own_g_acc", "a_own_roll_deg", "a_own_alpha_deg", "a_elevator", "a_throttle", "a_own_q_radps",
    "b_own_vn_fps", "b_own_ve_fps",
] + [f"a_{k}" for k in OBS_ICD_KEY_NAMES]))

# compute_geometry only reads 7 BfmV1Config fields (lead_time_s, fine_track_deg,
# g_target_fine_min/max, g_target_max, elev_full_deg, coarse_lead_v1); the 0929b
# override set used in this dataset touches none of them (verified in
# docs/diagnosis-0929b-tracking.md §2.1 for the identical spec string), so the
# plain default BfmV1Config() reproduces 0929b's own geometry exactly for az/el.
_GEOM_CFG = BfmV1Config()


def iter_round_paths(run_root: Path = ROOT):
    for seed in SEEDS:
        for dist in DISTS:
            cell = run_root / RUN_DIR_FMT.format(seed=seed, dist=dist)
            for r in range(N_ROUNDS):
                csv_path = cell / f"round_{r}.csv"
                json_path = cell / f"round_{r}.json"
                if not csv_path.exists() or not json_path.exists():
                    raise FileNotFoundError(f"missing round file: {csv_path}")
                yield dict(seed=seed, dist_ft=dist, round=r, csv=csv_path, json=json_path)


def classify_round(j: dict) -> str:
    """Same rule as scratchpad/kill_funnel.py (已驗證對上任務給定的 55/82/43)."""
    kill = (j["reason"] == "kill" and j["winner"] == "a")
    t_att = j["scores"]["a"]["t_att_s"]
    if kill:
        return "kill"
    return "nokill_cone" if t_att > 0 else "never_cone"


def find_segments(mask: np.ndarray):
    """Contiguous True-runs of a boolean array -> list of (start, end) with
    end exclusive. O(n), used for both cone segments (Q2) and distance-band
    segments (Q3)."""
    if mask.size == 0:
        return []
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    starts = idx[0::2]
    ends = idx[1::2]
    return list(zip(starts.tolist(), ends.tolist()))


def wrap_deg(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def geom_az_el(obs_row: np.ndarray):
    """Recompute off-boresight azimuth/elevation (body frame, deg) for one
    tick's 26-value ICD obs row, reusing tools/analyze_cone_exit.py's method
    (compute_geometry + _ned_to_body on the *actual* target LOS, not the
    lead point) -- identical formula, re-derived here instead of imported
    because that tool's tick_features() expects csv.DictReader string rows,
    not a numpy array."""
    g = compute_geometry(obs_row, _GEOM_CFG)
    b = _ned_to_body(g.los_actual_ned, obs_row[5], obs_row[4], obs_row[3])  # psi, theta, phi
    az = math.degrees(math.atan2(b[1], b[0]))
    el = math.degrees(math.atan2(-b[2], b[0]))
    return az, el, g.off_boresight_actual_deg


def classify_cone_exit(obs_mat: np.ndarray, seg_start: int, exit_idx: int, pre_n: int = 30) -> str:
    """Sub-classify an (a)-type cone exit (TA>1 but still in distance band)
    as ``crossed_through_center`` vs ``lateral_drift`` vs ``other_vertical``,
    reusing tools/analyze_cone_exit.py's definitions (own diagnosis doc,
    docs/diagnosis-0929b-tracking.md §2):

    - az/el = off-boresight error's azimuth/elevation body-frame components
      (recomputed via compute_geometry+_ned_to_body on the *exit* tick and
      a short pre-window).
    - crossed_through_center: the error-vector direction (atan2(el,az)) at
      the exit tick has rotated >90 deg from its direction ``pre_n`` ticks
      (or however many are available back to the segment start) earlier,
      AND the minimum off-boresight angle seen in that pre-window was
      <0.5 deg -- i.e. the track briefly passed almost exactly through
      bore-sight and re-emerged on (roughly) the opposite side, rather than
      sliding off to one side.
    - lateral_drift: not crossed, and the exit error is azimuth-dominated
      (|az| > |el|) -- the miss is mostly left/right, not up/down.
    - other_vertical: everything else (elevation-dominated miss, i.e. the
      target slipped above/below the nose rather than to a side).
    """
    lo = max(seg_start, exit_idx - pre_n)
    az0, el0, ta_min = None, None, float("inf")
    for i in range(lo, exit_idx):
        az_i, el_i, ta_i = geom_az_el(obs_mat[i])
        if az0 is None:
            az0, el0 = az_i, el_i
        ta_min = min(ta_min, ta_i)
    az_x, el_x, _ = geom_az_el(obs_mat[exit_idx])
    if az0 is None:
        # exit is the very first tick of the round (no pre-window available)
        az0, el0 = az_x, el_x
    a0 = math.degrees(math.atan2(el0, az0))
    a1 = math.degrees(math.atan2(el_x, az_x))
    dir_change = abs(wrap_deg(a1 - a0))
    crossed = dir_change > 90.0 and ta_min < 0.5
    if crossed:
        return "crossed_through_center"
    if abs(az_x) > abs(el_x):
        return "lateral_drift"
    return "other_vertical"


def process_round(info: dict, acc: dict):
    j = json.loads(info["json"].read_text(encoding="utf-8"))
    group = classify_round(j)
    df = pd.read_csv(info["csv"], usecols=USECOLS)
    n = len(df)
    t = df["t"].to_numpy()
    d = df["distance_m"].to_numpy()
    ta = df["ta_a_deg"].to_numpy()
    ta_abs = np.abs(ta)
    aa = df["aa_a_deg"].to_numpy()
    mode = df["mode_a"].astype(str).fillna("").to_numpy()
    inband = (d >= MIN_M) & (d <= MAX_M)
    cone = inband & (ta_abs <= CONE_DEG)

    round_key = f"s{info['seed']}_{info['dist_ft']}ft_r{info['round']}"
    t_att_json = float(j["scores"]["a"]["t_att_s"])
    t_att_csv = float(cone.sum()) / HZ
    acc["round_rows"].append(dict(
        round=round_key, seed=info["seed"], dist_ft=info["dist_ft"], r=info["round"],
        group=group, reason=j["reason"], winner=j["winner"], n_ticks=n,
        t_att_json=t_att_json, t_att_csv=t_att_csv,
        diff_ticks=(t_att_csv - t_att_json) * HZ,
    ))

    # ---- Q1: TA histogram within in-band time + mode_a token presence per TA bin ----
    ta_bin = np.digitize(ta_abs, TA_BIN_EDGES[1:-1])  # 0..6, only meaningful where inband
    for b in range(len(TA_BIN_LABELS)):
        sel = inband & (ta_bin == b)
        secs = float(sel.sum()) / HZ
        acc["q1_round_bin_secs"][(group, TA_BIN_LABELS[b])].append(secs)
        acc["q1_pool_bin_ticks"][(group, TA_BIN_LABELS[b])] += int(sel.sum())
        if sel.any():
            sub_mode = mode[sel]
            for tok in MODE_TOKENS:
                acc["q1_mode_tok_ticks"][(group, TA_BIN_LABELS[b], tok)] += int(np.sum(np.char.find(sub_mode.astype(str), tok) >= 0))
    acc["q1_inband_ticks"][group] += int(inband.sum())

    # ---- Q2: cone segments ----
    obs_cols = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
    obs_mat = df[obs_cols].to_numpy(dtype=np.float64)
    segs = find_segments(cone)
    acc["q2_round_nseg"][group].append(len(segs))
    seg_lens = [(e - s) / HZ for s, e in segs]
    acc["q2_round_seglens"][group].append(seg_lens)
    for s, e in segs:
        seg_len_s = (e - s) / HZ
        end_kind = None
        sub = None
        if e >= n:
            end_kind = "round_end"
        else:
            d_end = d[e]
            if d_end < MIN_M:
                end_kind = "b_dist_lt_152"
            elif d_end > MAX_M:
                end_kind = "a_dist_gt_914"
            else:
                end_kind = "a_ta_gt1_inband"
                sub = classify_cone_exit(obs_mat, s, e, pre_n=30)
        acc["q2_exit_rows"].append(dict(
            round=round_key, group=group, seg_start_t=float(t[s]), seg_len_s=seg_len_s,
            end_kind=end_kind, sub=sub,
        ))

    # ---- Q3: distance-band segments ----
    bsegs = find_segments(inband)
    for s, e in bsegs:
        if e >= n:
            bend = "round_end"
        elif d[e] > MAX_M:
            bend = "opened_gt_914"
        elif d[e] < MIN_M:
            bend = "closed_lt_152"
        else:
            bend = "other"  # should not happen given band == contiguous inband run
        acc["q3_band_rows"].append(dict(
            round=round_key, group=group, len_s=(e - s) / HZ, end_kind=bend,
        ))

    # ---- closure rate (distance rate, m/s, positive = closing) while inband & TA in [1,5) ----
    closure = np.empty(n)
    closure[:] = np.nan
    closure[1:] = -(d[1:] - d[:-1]) / DT
    sel15 = inband & (ta_abs >= 1.0) & (ta_abs < 5.0)
    idxs = np.flatnonzero(sel15)[::DOWNSAMPLE_EVERY]
    acc["q3_closure_pool"][group].extend(closure[idxs][~np.isnan(closure[idxs])].tolist())
    acc["q3_closure_pool"]["all"].extend(closure[idxs][~np.isnan(closure[idxs])].tolist())

    # ---- Q4: B turn rate + AA, within in-band ticks ----
    vn_b = df["b_own_vn_fps"].to_numpy()
    ve_b = df["b_own_ve_fps"].to_numpy()
    hdg_b = np.degrees(np.unwrap(np.arctan2(ve_b, vn_b)))
    turn_rate_b = np.empty(n)
    turn_rate_b[:] = np.nan
    turn_rate_b[1:] = (hdg_b[1:] - hdg_b[:-1]) / DT

    ta_rate = np.empty(n)
    ta_rate[:] = np.nan
    ta_rate[1:] = (ta_abs[1:] - ta_abs[:-1]) / DT

    sel_increasing = inband & (ta_rate > 0.0)
    sel_stable = inband & (ta_abs <= 1.0) & (np.abs(np.nan_to_num(ta_rate, nan=0.0)) <= 0.5)
    for name, sel in (("increasing", sel_increasing), ("stable_le1", sel_stable)):
        idxs = np.flatnonzero(sel)[::DOWNSAMPLE_EVERY]
        valid = ~np.isnan(turn_rate_b[idxs])
        acc["q4_turnrate_pool"][(group, name)].extend(np.abs(turn_rate_b[idxs][valid]).tolist())
        acc["q4_turnrate_pool"][("all", name)].extend(np.abs(turn_rate_b[idxs][valid]).tolist())
        acc["q4_aa_pool"][(group, name)].extend(aa[idxs][valid].tolist())
        acc["q4_aa_pool"][("all", name)].extend(aa[idxs][valid].tolist())

    # ---- Q5: own state while inband & TA in [1,5); and TA<1.5 decay-zone stats ----
    sel15b = inband & (ta_abs >= 1.0) & (ta_abs < 5.0)
    idxs5 = np.flatnonzero(sel15b)[::DOWNSAMPLE_EVERY]
    nz = df["a_own_g_acc"].to_numpy()
    roll = df["a_own_roll_deg"].to_numpy()
    alpha = df["a_own_alpha_deg"].to_numpy()
    elev = df["a_elevator"].to_numpy()
    thr = df["a_throttle"].to_numpy()
    for name, arr in (("abs_nz", np.abs(nz)), ("abs_roll", np.abs(roll)), ("alpha", alpha),
                      ("elevator", elev), ("throttle", thr)):
        acc["q5_state_pool"][(group, name)].extend(arr[idxs5].tolist())
        acc["q5_state_pool"][("all", name)].extend(arr[idxs5].tolist())

    sel_decay = inband & (ta_abs < 1.5)
    acc["q5_decay_ticks"][group] += int(sel_decay.sum())
    acc["q5_inband_ticks"][group] += int(inband.sum())
    sel_decay_upper = inband & (ta_abs >= 1.0) & (ta_abs < 1.5)
    idxs_du = np.flatnonzero(sel_decay_upper)[::DOWNSAMPLE_EVERY]
    valid = ~np.isnan(ta_rate[idxs_du])
    acc["q5_ta_rate_decay_pool"][group].extend(ta_rate[idxs_du][valid].tolist())
    acc["q5_ta_rate_decay_pool"]["all"].extend(ta_rate[idxs_du][valid].tolist())

    return round_key


# ---------------------------------------------------------------------------
# Q6（選做）：對 5 局近失局（t_att in [1,3)）做逐位元可重現的重播，monkeypatch
# instance-level 的 `_hook_g_loop`（純觀察、傳回值不變，與
# scratchpad/replay_safety_hyp.py 的 instrument() 手法相同）記錄每個呼叫到
# g_loop hook 的 tick 的 target_g／own_nz／roll_error_deg／decay 前後
# elevator，藉此回答「TA 在 1-3 度時，要求的 G 與實際 nz 差多少」。
# 只在加 --q6 旗標時執行（需要 import arena.sim/arena.referee，啟動
# JSBSim，比主分析慢很多）。seed 推導與 round_seed_for 完全比照
# scratchpad/replay_safety_hyp.py（SeedSequence(seed).spawn(n_rounds)，
# round index 的 seed 即該 cell 的第 round_index 個子 seed，attempt=0 因為
# 這批資料都不是 void 局）。
# ---------------------------------------------------------------------------

Q6_CANDIDATE_SPEC = (
    "bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,"
    "alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,"
    "merge_break_safety_radius_m=150,g_loop_v3=True"
)
Q6_OPPONENT_SPEC = "safe_official_sac"

# 從主分析 Q2b（48 局近失）挑的 5 局，涵蓋 3 個距離與不同段數（2~7 段）：
Q6_ROUNDS = [
    dict(seed=4, dist_ft=3000.0, round_index=4, t_att_json=1.033333),
    dict(seed=3, dist_ft=6000.0, round_index=3, t_att_json=1.233333),
    dict(seed=2, dist_ft=3000.0, round_index=9, t_att_json=1.333333),
    dict(seed=4, dist_ft=9000.0, round_index=5, t_att_json=1.650000),
    dict(seed=1, dist_ft=3000.0, round_index=3, t_att_json=2.950000),
]


def _q6_round_seed_for(seed: int, n_rounds: int, round_index: int, attempt: int) -> int:
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_rounds)]
    return seeds[round_index] + attempt * 100_000


def run_q6(out_dir: Path):
    import importlib.util

    from arena.agents.base import InitInfo
    from arena.config import ArenaConfig
    from arena.referee import Referee
    from arena.sim import DualSim

    spec = importlib.util.spec_from_file_location("compare_agents", ROOT / "tools" / "compare_agents.py")
    compare_agents = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(compare_agents)

    all_rows = []
    verify_rows = []
    for rinfo in Q6_ROUNDS:
        seed, dist_ft, round_index = rinfo["seed"], rinfo["dist_ft"], rinfo["round_index"]
        label = f"s{seed}_{int(dist_ft)}ft_r{round_index}"
        round_seed = _q6_round_seed_for(seed, N_ROUNDS, round_index, attempt=0)
        cfg = ArenaConfig()
        cfg.init_dist_ft = dist_ft
        cfg.init_dist_random = False
        agent_a = compare_agents.build_agent(Q6_CANDIDATE_SPEC)
        agent_b = compare_agents.build_agent(Q6_OPPONENT_SPEC)

        core = agent_a._core
        rec = []
        orig_hook = core._hook_g_loop

        def traced(g, obs, own_nz, target_g, default_elevator, _orig=orig_hook, _rec=rec):
            out = _orig(g, obs, own_nz, target_g, default_elevator)
            _rec.append((g.off_boresight_actual_deg, g.roll_error_deg, target_g, own_nz, default_elevator, out))
            return out

        core._hook_g_loop = traced

        sim = DualSim(cfg)
        plan_a, plan_b = sim.reset(seed=round_seed)
        ref = Referee(cfg)
        agent_a.reset(0, InitInfo(plan_a.lat_deg, plan_a.lon_deg, plan_a.alt_ft, plan_a.psi_deg, plan_a.speed_kts, cfg.sim_hz))
        agent_b.reset(1, InitInfo(plan_b.lat_deg, plan_b.lon_deg, plan_b.alt_ft, plan_b.psi_deg, plan_b.speed_kts, cfg.sim_hz))

        result = None
        tick = 0
        max_ticks = int(cfg.round_seconds * cfg.sim_hz) + cfg.sim_hz * 5
        while result is None:
            obs_a = sim.icd_obs("a")
            obs_b = sim.icd_obs("b")
            action_a = np.asarray(agent_a.act(obs_a), dtype=np.float64)
            action_b = np.asarray(agent_b.act(obs_b), dtype=np.float64)
            sim.step(action_a, action_b)
            tick += 1
            state_a = sim.aircraft_state("a")
            state_b = sim.aircraft_state("b")
            result = ref.step(state_a, state_b, cfg.dt)
            if tick > max_ticks:
                raise RuntimeError(f"{label}: did not terminate within {max_ticks} ticks")

        t_att_replay = ref.attack_time_s("a")
        verify_rows.append(dict(
            round=label, reason=result.reason, winner=result.winner,
            t_att_replay=t_att_replay, t_att_json=rinfo["t_att_json"],
            diff_ticks=(t_att_replay - rinfo["t_att_json"]) * HZ,
        ))

        for ta, roll_err, target_g, own_nz, default_elev, final_elev in rec:
            all_rows.append(dict(
                round=label, ta=ta, roll_err=roll_err, target_g=target_g, own_nz=own_nz,
                g_gap=target_g - own_nz, default_elev=default_elev, final_elev=final_elev,
                decay_applied=abs(final_elev - default_elev) > 1e-9,
            ))
        print(f"[q6] {label}: round_seed={round_seed} reason={result.reason} winner={result.winner} "
              f"t_att_replay={t_att_replay:.6f} t_att_json={rinfo['t_att_json']:.6f} "
              f"n_g_loop_calls={len(rec)}")

    verify_df = pd.DataFrame(verify_rows)
    verify_df.to_csv(out_dir / "q6_replay_verify.csv", index=False)
    print("\n=== Q6 replay verification (must match original json within 1 tick) ===")
    print(verify_df.to_string(index=False))

    rows_df = pd.DataFrame(all_rows)
    rows_df.to_csv(out_dir / "q6_g_loop_trace.csv", index=False)
    sel = rows_df[(rows_df.ta >= 1.0) & (rows_df.ta < 3.0)]
    print("\n=== Q6: target_g vs own_nz gap while off_boresight in [1,3) deg (per round) ===")
    for label, g in sel.groupby("round"):
        print(f"{label:16s} n={len(g):5d}  g_gap median={g.g_gap.median():6.3f} p90={g.g_gap.quantile(0.9):6.3f}  "
              f"target_g median={g.target_g.median():6.3f}  own_nz median={g.own_nz.median():6.3f}  "
              f"decay_applied_pct={100.0*g.decay_applied.mean():5.1f}%  "
              f"|final-default| elev median={np.abs(g.final_elev-g.default_elev).median():6.4f}")
    print(f"{'ALL':16s} n={len(sel):5d}  g_gap median={sel.g_gap.median():6.3f} p90={sel.g_gap.quantile(0.9):6.3f}  "
          f"target_g median={sel.target_g.median():6.3f}  own_nz median={sel.own_nz.median():6.3f}  "
          f"decay_applied_pct={100.0*sel.decay_applied.mean():5.1f}%")


def median(xs):
    xs = [x for x in xs if x == x]  # drop NaN
    return float(st.median(xs)) if xs else float("nan")


def pct(xs, p):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    k = max(0, min(len(xs) - 1, int(round(p * (len(xs) - 1)))))
    return float(xs[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(
        Path(r"<scratch>")))
    ap.add_argument("--limit-rounds", type=int, default=None, help="debug: only process first N rounds")
    ap.add_argument("--q6", action="store_true", help="只跑 Q6（5 局近失重播＋g_loop 內部量），跳過 Q1-Q5 主分析")
    ap.add_argument("--skip-q6", action="store_true", help="跑 Q1-Q5 主分析但跳過 Q6（預設兩者都跑）")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.q6:
        run_q6(out_dir)
        return

    acc = dict(
        round_rows=[],
        q1_round_bin_secs=defaultdict(list),
        q1_pool_bin_ticks=defaultdict(int),
        q1_mode_tok_ticks=defaultdict(int),
        q1_inband_ticks=defaultdict(int),
        q2_round_nseg=defaultdict(list),
        q2_round_seglens=defaultdict(list),
        q2_exit_rows=[],
        q3_band_rows=[],
        q3_closure_pool=defaultdict(list),
        q4_turnrate_pool=defaultdict(list),
        q4_aa_pool=defaultdict(list),
        q5_state_pool=defaultdict(list),
        q5_decay_ticks=defaultdict(int),
        q5_inband_ticks=defaultdict(int),
        q5_ta_rate_decay_pool=defaultdict(list),
    )

    rounds = list(iter_round_paths())
    if args.limit_rounds:
        rounds = rounds[: args.limit_rounds]
    print(f"[info] processing {len(rounds)} rounds ...")
    for i, info in enumerate(rounds):
        process_round(info, acc)
        if (i + 1) % 30 == 0:
            print(f"[info] {i + 1}/{len(rounds)} done")

    round_df = pd.DataFrame(acc["round_rows"])
    round_df.to_csv(out_dir / "rounds.csv", index=False)
    counts = round_df["group"].value_counts().to_dict()
    print("\n=== baseline funnel check ===")
    print("group counts:", counts)
    nokill_tatt = round_df.loc[round_df.group == "nokill_cone", "t_att_json"]
    print(f"nokill_cone t_att median={nokill_tatt.median():.3f}s  "
          f"1-2s={(nokill_tatt.between(1, 2, inclusive='left')).sum()}  "
          f">=2s={(nokill_tatt >= 2).sum()}  <1s={(nokill_tatt < 1).sum()}")

    print("\n=== §6 verification: cone-segment sum vs json t_att_s (60Hz, tol 1 tick) ===")
    diffs = round_df["diff_ticks"].abs()
    print(f"max |diff| (ticks) = {diffs.max():.4f}, n rounds with diff>1 tick = {int((diffs > 1.0 + 1e-6).sum())}")
    bad = round_df[diffs > 1.0 + 1e-6]
    if len(bad):
        print(bad[["round", "group", "t_att_json", "t_att_csv", "diff_ticks"]].to_string())

    print("\n=== Q1: TA bin time share (within in-band) + median seconds/round ===")
    q1_rows = []
    for group in ("kill", "nokill_cone", "never_cone"):
        inband_total = acc["q1_inband_ticks"][group]
        for label in TA_BIN_LABELS:
            ticks = acc["q1_pool_bin_ticks"][(group, label)]
            share = 100.0 * ticks / inband_total if inband_total else float("nan")
            med_s = median(acc["q1_round_bin_secs"][(group, label)])
            row = dict(group=group, ta_bin=label, pct_of_inband_time=round(share, 2),
                       median_s_per_round=round(med_s, 3), pooled_ticks=ticks)
            for tok in MODE_TOKENS:
                tok_ticks = acc["q1_mode_tok_ticks"][(group, label, tok)]
                row[f"mode_{tok}_pct"] = round(100.0 * tok_ticks / ticks, 1) if ticks else float("nan")
            q1_rows.append(row)
    q1_df = pd.DataFrame(q1_rows)
    q1_df.to_csv(out_dir / "q1_ta_bins.csv", index=False)
    print(q1_df.to_string(index=False))

    print("\n=== Q2: cone segment counts & lengths per round ===")
    for group in ("kill", "nokill_cone", "never_cone"):
        nseg = acc["q2_round_nseg"][group]
        all_lens = [x for lens in acc["q2_round_seglens"][group] for x in lens]
        max_lens = [max(lens) if lens else 0.0 for lens in acc["q2_round_seglens"][group]]
        print(f"{group:12s} n_rounds={len(nseg):3d}  segs/round median={median(nseg):.1f}  "
              f"seg_len median={median(all_lens):.3f}s p90={pct(all_lens, 0.9):.3f}s  "
              f"max_seg_len/round median={median(max_lens):.3f}s")

    exits_df = pd.DataFrame(acc["q2_exit_rows"])
    exits_df.to_csv(out_dir / "q2_exits.csv", index=False)
    print("\n--- Q2 exit-kind breakdown by group ---")
    print(exits_df.groupby(["group", "end_kind"]).size().unstack(fill_value=0).to_string())
    print("\n--- Q2 sub-classification of a_ta_gt1_inband exits, by group ---")
    sub_df = exits_df[exits_df.end_kind == "a_ta_gt1_inband"]
    print(sub_df.groupby(["group", "sub"]).size().unstack(fill_value=0).to_string())

    print("\n=== Q2b: 48 near-miss rounds (t_att in [1,3)) -- segment pattern ===")
    nm = round_df[(round_df.group == "nokill_cone") & (round_df.t_att_json >= 1.0) & (round_df.t_att_json < 3.0)]
    nm_keys = set(nm["round"])
    nm_exits = exits_df[exits_df["round"].isin(nm_keys)]
    seg_counts = nm_exits.groupby("round").size()
    print(f"n near-miss rounds={len(nm)}  segs/round median={seg_counts.median():.1f} "
          f"mean={seg_counts.mean():.2f} max={seg_counts.max()}")
    print(nm[["round", "t_att_json"]].merge(
        seg_counts.rename("n_segs"), left_on="round", right_index=True).sort_values("t_att_json").to_string(index=False))

    print("\n=== Q3: distance-band segment end reasons ===")
    band_df = pd.DataFrame(acc["q3_band_rows"])
    band_df.to_csv(out_dir / "q3_band_segments.csv", index=False)
    print(band_df.groupby(["group", "end_kind"]).size().unstack(fill_value=0).to_string())
    print("\n--- Q3 closure rate (m/s, +=closing) while inband & TA in [1,5) ---")
    for group in ("kill", "nokill_cone", "never_cone", "all"):
        xs = acc["q3_closure_pool"][group]
        print(f"{group:12s} n={len(xs):7d} median={median(xs):8.2f} p10={pct(xs,0.1):8.2f} p90={pct(xs,0.9):8.2f}")

    print("\n=== Q4: B turn rate (deg/s, abs) & AA(deg) -- TA increasing vs TA<=1 stable, inband ===")
    for group in ("kill", "nokill_cone", "never_cone", "all"):
        for name in ("increasing", "stable_le1"):
            tr = acc["q4_turnrate_pool"][(group, name)]
            aa = acc["q4_aa_pool"][(group, name)]
            print(f"{group:12s} {name:12s} n={len(tr):7d} turnrate median={median(tr):6.2f} p90={pct(tr,0.9):6.2f}  "
                  f"AA median={median(aa):7.2f} p90={pct(aa,0.9):7.2f}")

    print("\n=== Q5: own state while inband & TA in [1,5) ===")
    for group in ("kill", "nokill_cone", "never_cone", "all"):
        parts = []
        for name in ("abs_nz", "abs_roll", "alpha", "elevator", "throttle"):
            xs = acc["q5_state_pool"][(group, name)]
            parts.append(f"{name}: med={median(xs):6.3f} p90={pct(xs,0.9):6.3f}")
        print(f"{group:12s} n={len(acc['q5_state_pool'][(group,'abs_nz')]):7d}  " + "  ".join(parts))

    print("\n--- Q5 TA<1.5 decay-zone time share & TA-rate trend in [1,1.5) ---")
    for group in ("kill", "nokill_cone", "never_cone"):
        decay = acc["q5_decay_ticks"][group]
        inband_t = acc["q5_inband_ticks"][group]
        rate_pool = acc["q5_ta_rate_decay_pool"][group]
        neg_pct = 100.0 * sum(1 for x in rate_pool if x < 0) / len(rate_pool) if rate_pool else float("nan")
        print(f"{group:12s} TA<1.5 share of inband time={100.0*decay/inband_t:5.2f}%  "
              f"n_ta[1,1.5)_samples={len(rate_pool):6d}  median dTA/dt={median(rate_pool):7.3f} deg/s  "
              f"pct_converging(dTA/dt<0)={neg_pct:5.1f}%")

    round_df.to_csv(out_dir / "rounds_full.csv", index=False)
    print(f"\n[done] wrote tables to {out_dir}")

    if not args.skip_q6:
        print("\n" + "=" * 70)
        print("Q6 (5 近失局重播 + g_loop 內部量)")
        print("=" * 70)
        run_q6(out_dir)


if __name__ == "__main__":
    main()
