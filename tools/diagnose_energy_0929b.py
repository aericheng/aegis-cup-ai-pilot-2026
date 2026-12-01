"""Read-only energy/throttle diagnosis for candidate spec V1_BASE_0929b,
against the SAME fixed eval-gate logs and (c)-class round definition as
``tools/diagnose_tracking_0929b.py`` (imported, not copied), restricted to
opponents ``safe_official_sac`` and ``official_sac`` only.

Answers six purely descriptive questions about the ``(c) 保持不住`` ticks
where ``ta_a_deg <= 1.0`` but ``distance_m > 914.4`` (see module docstring
of ``tools/diagnose_tracking_0929b.py`` for the (a)/(b)/(c) classification
and docs/diagnosis-0929b-tracking.md §1.3 for the pooled-opponent version of
this same distance-out-of-range stat). No control-law suggestions; never
touches arena/, player/, tests/, or any existing tools/ file.

--- Tick alignment (read this before reading any number below) -----------

Each CSV row (tick i, 1-indexed via the ``tick`` column) logs, in order:
  1. ``a_*``/``b_*`` obs -- the raw ICD observation BEFORE this tick's
     action is applied. This is exactly the physical state left over from
     the previous row's ``sim.step()`` (or the round's initial reset state,
     for tick 1).
  2. ``a_*``/``b_*`` action (incl. ``a_throttle``) and ``mode_a``/``mode_b``
     -- computed from that same obs, in the same ``agent.act()`` call.
  3. the metric columns (``distance_m``, ``ta_a_deg``, ...) -- computed
     from ``sim.aircraft_state()`` AFTER ``sim.step()`` has applied the
     action, i.e. they describe the state at the END of this tick.

So row i's obs/action/mode describe state S(i-1), while row i's metrics
describe state S(i) -- a one-tick offset, exactly as the task described.
Row (i+1)'s obs/action/mode, in turn, describe that SAME state S(i) (just
in raw-ICD form rather than derived TA/distance form): ``sim.icd_obs()``
at the top of iteration i+1 reads whatever state ``sim.step()`` left behind
at the end of iteration i, with no physics in between.

This script therefore selects ticks by row i's metric columns (referee
ground truth: ``ta_a_deg<=1.0`` and ``distance_m>914.4``), then reads the
paired obs/action/mode from row (i+1) -- i.e. "what did the controller see
and command in response to reaching this exact state". The row-i distance
value itself is still used for distance binning (it IS the state in
question). The one round-final edge case (state S(i) selected but i is the
round's last row, so no row i+1 exists) is dropped and counted separately
(``n_dropped_no_next_row`` in manifest.json) -- negligible in practice
since 300 s timeout rounds almost never end mid-selection.

For Q6 (throttle-formula check), the geometry inputs (``range_m``,
``closure_mps``) fed to ``_throttle_for_range`` are recomputed from that
SAME row (i+1) obs via a vectorized re-derivation of
``arena.agents.bfm_v1.compute_geometry`` -- i.e. compared against
``a_throttle`` from the SAME row, so this check is internally self
consistent regardless of the 1-tick metric/obs offset (it asks "did the
controller's own arithmetic, on its own actual inputs, match the formula",
not "does the formula match the referee's distance"). The vectorized
NED/range formula is identical to the one ``tools/diagnose_tracking_0929b.py``
already cross-validated against the scalar ``compute_geometry`` to 1e-14
deg on off_boresight (same underlying los_actual_ned computation); this
script re-verifies range_m/closure_mps specifically against the scalar
function before trusting the vectorized pass (see ``main()``).

For Q2's "closure" (task's own definition: "距離的時間微分，m/s，正＝拉近"),
this script uses a direct finite difference of the metric ``distance_m``
column (``-(dist[i+1]-dist[i])/dt``), NOT the agent's analytic
``compute_geometry`` closure_mps -- simpler, matches the task's literal
wording, and does not depend on trusting the geometry re-derivation at all
for that question. Q5's per-segment "avg closure" uses the same
distance-finite-difference definition for consistency.

Rerun:
  .venv/Scripts/python.exe tools/diagnose_energy_0929b.py \
      --out-dir runs/diagnosis-0929b-energy-2026-09-30
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena import geometry as geo  # noqa: E402
from arena.agents.bfm_v1 import BfmV1Config, _throttle_for_range, compute_geometry  # noqa: E402
from arena.config import ArenaConfig  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402
from tools.diagnose_tracking_0929b import (  # noqa: E402
    ALL_RUN_DIRS,
    CellKey,
    OBS_A_COLS,
    build_0929b_config,
    classify_round,
    enumerate_cells,
    mode_base,
)

FT2M = geo.FT2M
KT_PER_FPS = 1.0 / 1.68781
G_MPS2 = 9.80665
CONE_DEG = 1.0
MAX_M = 914.4
DT_S = ArenaConfig().dt  # 1/60 s; cross-checked against round_*.csv 't' column diffs in main()

OPPONENTS = ("safe_official_sac", "official_sac")

DIST_BINS_M: List[Tuple[float, float, str]] = [
    (900.0, 1500.0, "0.9-1.5km"),
    (1500.0, 3000.0, "1.5-3km"),
    (3000.0, 5000.0, "3-5km"),
    (5000.0, float("inf"), ">5km"),
]

# OBS_A_COLS index positions (matches OBS_ICD_KEY_NAMES order exactly).
IDX = {name: i for i, name in enumerate(OBS_ICD_KEY_NAMES)}

READ_COLS = (["tick", "t"] + OBS_A_COLS
             + ["a_throttle", "distance_m", "ta_a_deg", "t_att_a_s", "mode_a"])

KILL_SECONDS = 3.0


def dist_bin_of(dist: np.ndarray) -> np.ndarray:
    lab = np.full(dist.shape, "other", dtype=object)
    for lo, hi, name in DIST_BINS_M:
        lab[(dist >= lo) & (dist < hi)] = name
    return lab


def range_closure_vectorized(obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized re-derivation of ``compute_geometry``'s ``range_m`` /
    ``closure_mps`` for an (N, 26) obs array (column order = OBS_A_COLS /
    OBS_ICD_KEY_NAMES). Same NED formula ``tools/diagnose_tracking_0929b.py``
    already validated to 1e-14 deg for off_boresight (same los_actual_ned);
    ``main()`` re-checks range_m/closure_mps specifically against the scalar
    function before this is trusted for the full pass."""
    own_lat = np.radians(obs[:, IDX["own_lat_deg"]])
    own_lon = np.radians(obs[:, IDX["own_lon_deg"]])
    own_alt_m = obs[:, IDX["own_alt_ft"]] * FT2M
    enemy_lat = np.radians(obs[:, IDX["enemy_lat_deg"]])
    enemy_lon = np.radians(obs[:, IDX["enemy_lon_deg"]])
    enemy_alt_m = obs[:, IDX["enemy_alt_ft"]] * FT2M

    earth_r = 6378137.0
    los_n = (enemy_lat - own_lat) * earth_r
    los_e = (enemy_lon - own_lon) * earth_r * np.cos(own_lat)
    los_d = own_alt_m - enemy_alt_m
    range_m = np.sqrt(los_n ** 2 + los_e ** 2 + los_d ** 2)

    own_vn = obs[:, IDX["own_vn_fps"]] * FT2M
    own_ve = obs[:, IDX["own_ve_fps"]] * FT2M
    own_vd = obs[:, IDX["own_vd_fps"]] * FT2M
    enemy_vn = obs[:, IDX["enemy_vn_fps"]] * FT2M
    enemy_ve = obs[:, IDX["enemy_ve_fps"]] * FT2M
    enemy_vd = obs[:, IDX["enemy_vd_fps"]] * FT2M
    rel_n, rel_e, rel_d = enemy_vn - own_vn, enemy_ve - own_ve, enemy_vd - own_vd

    range_safe = np.where(range_m > 1e-6, range_m, 1.0)
    range_rate = (los_n * rel_n + los_e * rel_e + los_d * rel_d) / range_safe
    range_rate = np.where(range_m > 1e-6, range_rate, 0.0)
    closure_mps = -range_rate
    return range_m, closure_mps


def throttle_for_range_vectorized(range_m: np.ndarray, closure_mps: np.ndarray, cfg: BfmV1Config) -> np.ndarray:
    """Vectorized ``arena.agents.bfm_v1._throttle_for_range`` (unmodified
    formula, just batched)."""
    range_error_m = range_m - cfg.standoff_m
    desired_closure_mps = np.clip(range_error_m / cfg.station_tau_s, -cfg.max_closure_mps, cfg.max_closure_mps)
    closure_err = desired_closure_mps - closure_mps
    throttle = np.clip(cfg.station_base_throttle + cfg.station_kp * closure_err, 0.0, 1.0)

    denom = np.maximum(range_m - cfg.standoff_m, 1.0)
    a_required = (closure_mps ** 2) / (2.0 * denom)
    brake_cap = np.clip(1.0 - a_required / cfg.safe_decel_mps2, 0.0, 1.0)
    need_brake = (closure_mps > 0.0) & (a_required > cfg.safe_decel_mps2)
    throttle = np.where(need_brake, np.minimum(throttle, brake_cap), throttle)

    throttle = np.where(range_m < cfg.lag_range_m, 0.0, throttle)
    return throttle


@dataclass
class TickPool:
    """Flat accumulator across all selected ticks (all rounds, both
    opponents pooled unless noted)."""
    dist_i: List[np.ndarray] = field(default_factory=list)          # row-i metric distance_m
    throttle: List[np.ndarray] = field(default_factory=list)        # row-(i+1) a_throttle
    mode: List[np.ndarray] = field(default_factory=list)            # row-(i+1) mode_a (object array)
    obs_next: List[np.ndarray] = field(default_factory=list)        # row-(i+1) full 26-col obs
    closure_fd: List[np.ndarray] = field(default_factory=list)      # -(dist[i+1]-dist[i])/dt
    opponent: List[np.ndarray] = field(default_factory=list)

    def add(self, dist_i, throttle, mode, obs_next, closure_fd, opponent):
        n = len(dist_i)
        self.dist_i.append(dist_i)
        self.throttle.append(throttle)
        self.mode.append(mode)
        self.obs_next.append(obs_next)
        self.closure_fd.append(closure_fd)
        self.opponent.append(np.full(n, opponent, dtype=object))

    def finalize(self) -> Dict[str, np.ndarray]:
        return {
            "dist_i": np.concatenate(self.dist_i) if self.dist_i else np.array([]),
            "throttle": np.concatenate(self.throttle) if self.throttle else np.array([]),
            "mode": np.concatenate(self.mode) if self.mode else np.array([], dtype=object),
            "obs_next": np.concatenate(self.obs_next, axis=0) if self.obs_next else np.zeros((0, 26)),
            "closure_fd": np.concatenate(self.closure_fd) if self.closure_fd else np.array([]),
            "opponent": np.concatenate(self.opponent) if self.opponent else np.array([], dtype=object),
        }


def pctiles(arr: np.ndarray) -> Dict[str, float]:
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/diagnosis-0929b-energy-2026-09-30")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg, safety_cfg = build_0929b_config()
    print(f"V1_BASE_0929b BfmV1Config range-mgmt fields: standoff_m={cfg.standoff_m} "
          f"station_tau_s={cfg.station_tau_s} max_closure_mps={cfg.max_closure_mps} "
          f"station_base_throttle={cfg.station_base_throttle} station_kp={cfg.station_kp} "
          f"safe_decel_mps2={cfg.safe_decel_mps2} lag_range_m={cfg.lag_range_m} "
          f"far_throttle_v1={cfg.far_throttle_v1} merge_break_v1={cfg.merge_break_v1}")
    print(f"SafetyConfig: min_speed_kt={safety_cfg.min_speed_kt} floor_m={safety_cfg.floor_m} g_soft={safety_cfg.g_soft}")
    print(f"DT_S={DT_S!r} (ArenaConfig().dt)")

    # --- sanity check: vectorized range/closure vs scalar compute_geometry -
    cells_all = enumerate_cells()
    check_cell = next(ck for ck in cells_all if ck.opponent == "safe_official_sac" and ck.geometry == "beam_passing")
    check_csv = sorted(check_cell.cell_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1]))[0]
    check_df = pd.read_csv(check_csv, usecols=["tick", "t"] + OBS_A_COLS, low_memory=False)
    check_obs = check_df[OBS_A_COLS].to_numpy(dtype=np.float64)
    vec_range, vec_closure = range_closure_vectorized(check_obs)
    idxs = np.linspace(0, len(check_df) - 1, 200).astype(int)
    max_err_range, max_err_closure = 0.0, 0.0
    for i in idxs:
        obs_row = check_obs[i]
        g = compute_geometry(obs_row, cfg)
        max_err_range = max(max_err_range, abs(g.range_m - vec_range[i]))
        max_err_closure = max(max_err_closure, abs(g.closure_mps - vec_closure[i]))
    print(f"vectorized-vs-scalar range/closure check (200 rows, {check_cell.cell_dir}): "
          f"max|range_m diff|={max_err_range:.3e} m, max|closure_mps diff|={max_err_closure:.3e} m/s")
    assert max_err_range < 1e-6 and max_err_closure < 1e-6, "vectorized range/closure does not match scalar compute_geometry"
    # also check DT_S against the CSV's own t column
    dt_check = float(check_df["t"].iloc[1] - check_df["t"].iloc[0])
    print(f"DT_S vs round_0.csv t-diff: {DT_S:.6f} vs {dt_check:.6f}")
    assert abs(DT_S - dt_check) < 1e-6

    # --- no-wind sanity check: A's own vt_fps vs its own ground-speed magnitude
    own_vt_mps = check_df["a_own_vt_fps"].to_numpy(dtype=np.float64) * FT2M
    own_gs_mps = np.sqrt(
        (check_df["a_own_vn_fps"].to_numpy(dtype=np.float64) * FT2M) ** 2
        + (check_df["a_own_ve_fps"].to_numpy(dtype=np.float64) * FT2M) ** 2
        + (check_df["a_own_vd_fps"].to_numpy(dtype=np.float64) * FT2M) ** 2
    )
    wind_diff = np.abs(own_vt_mps - own_gs_mps)
    print(f"no-wind check (A's own true-airspeed vt_fps vs ground-speed magnitude, same round, {len(wind_diff)} ticks): "
          f"max diff={float(wind_diff.max()):.4f} m/s, median diff={float(np.median(wind_diff)):.4f} m/s "
          "(near-zero => no wind modeled => ground speed is a valid airspeed proxy for B, which has no ICD airspeed field)")

    # --- main pass: enumerate cells for the two target opponents only -----
    cells = [ck for ck in cells_all if ck.opponent in OPPONENTS]
    print(f"cells for {OPPONENTS}: {len(cells)} (of {len(cells_all)} total)")

    pool = TickPool()
    round_summaries: List[Dict] = []
    longest_segments: List[Dict] = []
    n_dropped_no_next_row = 0
    n_c_rounds = 0
    n_c_rounds_with_selected_ticks = 0

    seen_round_hashes: Dict[str, Dict[str, str]] = {}
    dedup_excluded: List[Dict] = []
    import hashlib

    n_rounds_seen = {opp: 0 for opp in OPPONENTS}
    n_rounds_done = 0
    for ck in cells:
        seen_round_hashes.setdefault(ck.opponent, {})
        round_csvs = sorted(ck.cell_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
        for csv_path in round_csvs:
            round_idx = int(csv_path.stem.split("_")[1])
            round_tag = f"{ck.group}/{ck.cell_dir.name}/round_{round_idx}"
            csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            dup_of = seen_round_hashes[ck.opponent].get(csv_hash)
            if dup_of is not None:
                dedup_excluded.append({"excluded_round": round_tag, "opponent": ck.opponent,
                                        "duplicate_of": dup_of, "sha256": csv_hash})
                continue
            seen_round_hashes[ck.opponent][csv_hash] = round_tag
            n_rounds_seen[ck.opponent] += 1

            df = pd.read_csv(csv_path, usecols=READ_COLS, low_memory=False)
            n = len(df)
            final_t_att_a = float(df["t_att_a_s"].iloc[-1])
            kill_by_a = final_t_att_a >= KILL_SECONDS - 1e-9
            if kill_by_a:
                continue

            cls_info = classify_round(df, final_t_att_a)
            if cls_info["class"] != "c_closed_cant_hold":
                continue
            n_c_rounds += 1

            dist = df["distance_m"].to_numpy(dtype=np.float64)
            ta = df["ta_a_deg"].to_numpy(dtype=np.float64)
            throttle = df["a_throttle"].to_numpy(dtype=np.float64)
            mode = df["mode_a"].astype(str).to_numpy()
            obs = df[OBS_A_COLS].to_numpy(dtype=np.float64)

            sel = (ta <= CONE_DEG) & (dist > MAX_M)

            # --- Q5: longest contiguous run of `sel` in this round (metric-
            # column only, no i+1 shift needed -- the condition is defined
            # purely on row-i metrics for consecutive row indices). --------
            if sel.any():
                # run-length encode `sel`
                change = np.flatnonzero(np.diff(np.concatenate(([0], sel.astype(int), [0]))))
                starts, ends = change[0::2], change[1::2] - 1  # inclusive [start, end] in 0-indexed row space
                lengths = ends - starts + 1
                best = int(np.argmax(lengths))
                s, e = int(starts[best]), int(ends[best])
                seg_len = int(lengths[best])
                seg_dist_start, seg_dist_end = float(dist[s]), float(dist[e])
                seg_duration_s = (e - s) * DT_S
                if e > s:
                    seg_avg_closure = (seg_dist_start - seg_dist_end) / seg_duration_s
                else:
                    seg_avg_closure = float("nan")
                longest_segments.append({
                    "round": round_tag, "opponent": ck.opponent, "distance_ft": ck.distance_ft,
                    "geometry": ck.geometry, "seg_len_ticks": seg_len, "seg_duration_s": round(seg_duration_s, 3),
                    "start_row": s, "end_row": e,
                    "seg_dist_start_m": round(seg_dist_start, 1), "seg_dist_end_m": round(seg_dist_end, 1),
                    "seg_dist_delta_m": round(seg_dist_end - seg_dist_start, 1),
                    "trend": ("shrinking" if seg_dist_end < seg_dist_start
                              else ("growing" if seg_dist_end > seg_dist_start else "flat")),
                    "seg_avg_closure_mps": round(seg_avg_closure, 3) if seg_duration_s > 0 else None,
                    "n_selected_ticks_this_round": int(sel.sum()),
                })
                n_c_rounds_with_selected_ticks += 1

            # --- Q1/Q2/Q3/Q4/Q6 pooled ticks: shift to row i+1 -----------
            idx = np.flatnonzero(sel)
            drop_mask = idx == (n - 1)
            n_dropped_no_next_row += int(drop_mask.sum())
            idx = idx[~drop_mask]
            if len(idx) == 0:
                n_rounds_done += 1
                continue

            dist_i = dist[idx]
            throttle_next = throttle[idx + 1]
            mode_next = mode[idx + 1]
            obs_next = obs[idx + 1]
            closure_fd = -(dist[idx + 1] - dist[idx]) / DT_S

            pool.add(dist_i, throttle_next, mode_next, obs_next, closure_fd, ck.opponent)

            round_summaries.append({
                "round": round_tag, "opponent": ck.opponent, "distance_ft": ck.distance_ft,
                "geometry": ck.geometry, "n_ticks": n, "n_selected": int(len(idx)),
                "final_t_att_a_s": final_t_att_a,
            })
            n_rounds_done += 1
            if n_rounds_done % 50 == 0:
                print(f"  ...{n_rounds_done} (c)-class rounds processed ({sum(len(a) for a in pool.dist_i)} ticks pooled so far)")

    print(f"done: {n_rounds_seen} rounds seen per opponent, {n_c_rounds} (c)-class non-kill rounds, "
          f"{n_c_rounds_with_selected_ticks} of those have >=1 selected tick, "
          f"{n_dropped_no_next_row} ticks dropped (selected but at round's last row, no row i+1)")
    pd.DataFrame(dedup_excluded).to_csv(out_dir / "dedup_excluded_rounds.csv", index=False)
    print(f"dedup: {len(dedup_excluded)} rounds excluded as exact-duplicate reruns (sha256, scoped per-opponent)")

    data = pool.finalize()
    n_total = len(data["dist_i"])
    print(f"total pooled selected ticks (both opponents): {n_total}")
    pd.DataFrame({"round": [r["round"] for r in round_summaries]}).to_csv(out_dir / "rounds_used.csv", index=False)
    if n_total == 0:
        raise SystemExit("no selected ticks found -- check inputs")

    dist_i = data["dist_i"]
    throttle = data["throttle"]
    mode = data["mode"]
    obs_next = data["obs_next"]
    closure_fd = data["closure_fd"]
    opponent = data["opponent"]
    dbin = dist_bin_of(dist_i)

    # =================== Q1: throttle distribution ========================
    q1_overall = {
        "median": round(float(np.median(throttle)), 4),
        "p10": round(float(np.percentile(throttle, 10)), 4),
        "p90": round(float(np.percentile(throttle, 90)), 4),
        "pct_eq_1_0": round(float((throttle >= 0.999999).mean()), 5),
        "pct_lt_0_5": round(float((throttle < 0.5).mean()), 5),
        "n": int(n_total),
    }
    q1_by_bin = []
    for lo, hi, name in DIST_BINS_M:
        m = dbin == name
        if not m.any():
            q1_by_bin.append({"dist_bin": name, "n": 0})
            continue
        t = throttle[m]
        q1_by_bin.append({
            "dist_bin": name, "n": int(m.sum()),
            "median": round(float(np.median(t)), 4), "p10": round(float(np.percentile(t, 10)), 4),
            "p90": round(float(np.percentile(t, 90)), 4),
            "pct_eq_1_0": round(float((t >= 0.999999).mean()), 5), "pct_lt_0_5": round(float((t < 0.5).mean()), 5),
        })
    pd.DataFrame(q1_by_bin).to_csv(out_dir / "q1_throttle_by_distbin.csv", index=False)
    print("Q1 overall:", json.dumps(q1_overall, indent=2))
    print("Q1 by dist bin:", json.dumps(q1_by_bin, indent=2))

    # per-opponent breakdown too
    q1_by_opp = []
    for opp in OPPONENTS:
        m = opponent == opp
        if not m.any():
            continue
        t = throttle[m]
        q1_by_opp.append({"opponent": opp, "n": int(m.sum()), "median": round(float(np.median(t)), 4),
                           "pct_eq_1_0": round(float((t >= 0.999999).mean()), 5),
                           "pct_lt_0_5": round(float((t < 0.5).mean()), 5)})
    pd.DataFrame(q1_by_opp).to_csv(out_dir / "q1_throttle_by_opponent.csv", index=False)

    # =================== Q2: speeds, speed diff, closure ===================
    a_vc_mps = obs_next[:, IDX["own_vc_fps"]] * FT2M
    a_vt_mps = obs_next[:, IDX["own_vt_fps"]] * FT2M
    a_gs_mps = np.sqrt(
        (obs_next[:, IDX["own_vn_fps"]] * FT2M) ** 2
        + (obs_next[:, IDX["own_ve_fps"]] * FT2M) ** 2
        + (obs_next[:, IDX["own_vd_fps"]] * FT2M) ** 2
    )
    b_gs_mps = np.sqrt(
        (obs_next[:, IDX["enemy_vn_fps"]] * FT2M) ** 2
        + (obs_next[:, IDX["enemy_ve_fps"]] * FT2M) ** 2
        + (obs_next[:, IDX["enemy_vd_fps"]] * FT2M) ** 2
    )
    speed_diff_gs = a_gs_mps - b_gs_mps  # A ground speed minus B ground speed (only apples-to-apples pair; B has no airspeed field)

    q2_overall = {
        "a_vc_mps (calibrated airspeed)": pctiles(a_vc_mps),
        "a_vt_mps (true airspeed)": pctiles(a_vt_mps),
        "a_ground_speed_mps": pctiles(a_gs_mps),
        "b_ground_speed_mps (no airspeed field for B in ICD; ~=TAS, no-wind check above)": pctiles(b_gs_mps),
        "speed_diff_A_minus_B_groundspeed_mps": pctiles(speed_diff_gs),
        "closure_mps_from_distance_fd (positive=closing)": pctiles(closure_fd),
        "pct_closure_negative (opening, i.e. losing ground)": round(float((closure_fd < 0).mean()), 5),
    }
    print("Q2 overall:", json.dumps(q2_overall, indent=2, default=str))

    q2_by_bin = []
    for lo, hi, name in DIST_BINS_M:
        m = dbin == name
        if not m.any():
            q2_by_bin.append({"dist_bin": name, "n": 0})
            continue
        q2_by_bin.append({
            "dist_bin": name, "n": int(m.sum()),
            "a_vc_mps_median": round(float(np.median(a_vc_mps[m])), 2),
            "a_vt_mps_median": round(float(np.median(a_vt_mps[m])), 2),
            "a_gs_mps_median": round(float(np.median(a_gs_mps[m])), 2),
            "b_gs_mps_median": round(float(np.median(b_gs_mps[m])), 2),
            "speed_diff_median_mps": round(float(np.median(speed_diff_gs[m])), 2),
            "closure_mps_median": round(float(np.median(closure_fd[m])), 3),
            "closure_mps_p10": round(float(np.percentile(closure_fd[m], 10)), 3),
            "closure_mps_p90": round(float(np.percentile(closure_fd[m], 90)), 3),
            "pct_closure_negative": round(float((closure_fd[m] < 0).mean()), 5),
        })
    pd.DataFrame(q2_by_bin).to_csv(out_dir / "q2_speed_closure_by_distbin.csv", index=False)
    print("Q2 by dist bin:", json.dumps(q2_by_bin, indent=2))

    # =================== Q3: altitude, alt diff, specific energy ==========
    a_alt_m = obs_next[:, IDX["own_alt_ft"]] * FT2M
    b_alt_m = obs_next[:, IDX["enemy_alt_ft"]] * FT2M
    alt_diff = a_alt_m - b_alt_m
    e_s_a = a_alt_m + (a_vt_mps ** 2) / (2.0 * G_MPS2)
    e_s_b_proxy = b_alt_m + (b_gs_mps ** 2) / (2.0 * G_MPS2)  # B: ground-speed proxy, see no-wind check
    e_s_diff = e_s_a - e_s_b_proxy

    q3_overall = {
        "a_alt_m": pctiles(a_alt_m), "b_alt_m": pctiles(b_alt_m), "alt_diff_A_minus_B_m": pctiles(alt_diff),
        "E_s_a_m (h + vt^2/2g)": pctiles(e_s_a),
        "E_s_b_proxy_m (h + groundspeed^2/2g)": pctiles(e_s_b_proxy),
        "E_s_diff_A_minus_B_m": pctiles(e_s_diff),
        "pct_alt_diff_negative (A below B)": round(float((alt_diff < 0).mean()), 5),
        "pct_Es_diff_negative (A lower total energy)": round(float((e_s_diff < 0).mean()), 5),
    }
    print("Q3 overall:", json.dumps(q3_overall, indent=2, default=str))

    q3_by_bin = []
    for lo, hi, name in DIST_BINS_M:
        m = dbin == name
        if not m.any():
            q3_by_bin.append({"dist_bin": name, "n": 0})
            continue
        q3_by_bin.append({
            "dist_bin": name, "n": int(m.sum()),
            "a_alt_m_median": round(float(np.median(a_alt_m[m])), 1),
            "b_alt_m_median": round(float(np.median(b_alt_m[m])), 1),
            "alt_diff_median_m": round(float(np.median(alt_diff[m])), 1),
            "Es_diff_median_m": round(float(np.median(e_s_diff[m])), 1),
            "pct_alt_diff_negative": round(float((alt_diff[m] < 0).mean()), 5),
            "pct_Es_diff_negative": round(float((e_s_diff[m] < 0).mean()), 5),
        })
    pd.DataFrame(q3_by_bin).to_csv(out_dir / "q3_altitude_energy_by_distbin.csv", index=False)
    print("Q3 by dist bin:", json.dumps(q3_by_bin, indent=2))

    # =================== Q4: mode_a shares =================================
    mode_series = pd.Series(mode)
    base = mode_base(mode_series)
    q4 = {
        "top_20_full_mode_strings": {k: int(v) for k, v in mode_series.value_counts().head(20).items()},
        "share_base_fine": round(float((base == "fine").mean()), 5),
        "share_base_coarse": round(float((base == "coarse").mean()), 5),
        "share_base_merge_break": round(float((base == "merge_break").mean()), 5),
        "share_base_safety_ground": round(float((base == "safety:ground").mean()), 5),
        "share_base_safety_g_limit": round(float((base == "safety:g_limit").mean()), 5),
        "share_base_safety_speed_floor": round(float((base == "safety:speed_floor").mean()), 5),
        "share_contains_lag_range": round(float(mode_series.str.contains("lag_range", regex=False).mean()), 5),
        "share_contains_merge_lag_v1": round(float(mode_series.str.contains("merge_lag_v1", regex=False).mean()), 5),
        "share_contains_extend": round(float(mode_series.str.contains(":extend", regex=False).mean()), 5),
        "share_contains_alt_no_dive": round(float(mode_series.str.contains("alt_no_dive", regex=False).mean()), 5),
        "share_contains_alt_hard_climb": round(float(mode_series.str.contains("alt_hard_climb", regex=False).mean()), 5),
        "share_contains_g_loop_v3": round(float(mode_series.str.contains("g_loop_v3", regex=False).mean()), 5),
        "n": int(n_total),
    }
    (out_dir / "q4_mode_shares.json").write_text(json.dumps(q4, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Q4:", json.dumps(q4, indent=2, ensure_ascii=False))

    # =================== Q5: longest-segment aggregate =====================
    seg_df = pd.DataFrame(longest_segments)
    seg_df.to_csv(out_dir / "q5_longest_segments_per_round.csv", index=False)
    valid = seg_df[seg_df["seg_avg_closure_mps"].notna()]
    q5_summary = {
        "n_c_rounds": n_c_rounds,
        "n_c_rounds_with_any_selected_tick": n_c_rounds_with_selected_ticks,
        "seg_len_ticks": {"median": float(seg_df["seg_len_ticks"].median()), "p90": float(seg_df["seg_len_ticks"].quantile(0.9)),
                           "max": float(seg_df["seg_len_ticks"].max())},
        "seg_duration_s": {"median": float(seg_df["seg_duration_s"].median()), "p90": float(seg_df["seg_duration_s"].quantile(0.9)),
                            "max": float(seg_df["seg_duration_s"].max())},
        "trend_counts": seg_df["trend"].value_counts().to_dict(),
        "pct_trend_shrinking": round(float((seg_df["trend"] == "shrinking").mean()), 4),
        "pct_trend_growing": round(float((seg_df["trend"] == "growing").mean()), 4),
        "seg_avg_closure_mps_median": round(float(valid["seg_avg_closure_mps"].median()), 3) if len(valid) else None,
        "seg_avg_closure_mps_p10_p90": [round(float(valid["seg_avg_closure_mps"].quantile(0.1)), 3),
                                         round(float(valid["seg_avg_closure_mps"].quantile(0.9)), 3)] if len(valid) else None,
    }
    (out_dir / "q5_summary.json").write_text(json.dumps(q5_summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("Q5 summary:", json.dumps(q5_summary, indent=2, ensure_ascii=False, default=str))

    # =================== Q6: throttle-formula agreement =====================
    range_m, closure_geo = range_closure_vectorized(obs_next)
    formula_throttle = throttle_for_range_vectorized(range_m, closure_geo, cfg)
    vc_kt = obs_next[:, IDX["own_vc_fps"]] * KT_PER_FPS

    is_merge_break = np.char.startswith(mode.astype(str), "merge_break")
    is_ground = (mode == "safety:ground")
    is_speed_floor_condition = vc_kt < safety_cfg.min_speed_kt  # catches the silent-override edge case too, see module docstring

    category = np.full(n_total, "formula", dtype=object)
    category[is_speed_floor_condition] = "speed_floor_override"
    category[is_merge_break & ~is_speed_floor_condition] = "merge_break"
    category[is_ground] = "ground_override"  # highest priority, overrides any of the above labels

    expected = np.where(category == "formula", formula_throttle,
                 np.where(category == "merge_break", 1.0,
                 np.where(category == "speed_floor_override", 1.0,
                 np.where(category == "ground_override", 1.0, np.nan))))
    abs_diff = np.abs(throttle - expected)
    # CSV stores obs/action with 10 significant digits (arena/logging.py
    # `.10g`), not full float64; the station_kp=0.01 gain in
    # _throttle_for_range amplifies the resulting ~1e-8-deg-level lat/lon
    # round-trip noise in range_m/closure_mps into ~1e-5-level throttle
    # noise (see q6_disagreement_examples.csv from the 1e-6 pass: every
    # example differs only in the 5th-6th decimal). Report multiple
    # tolerances so this text round-trip noise doesn't get counted as a
    # real formula/override mismatch.
    agree_1e6 = abs_diff < 1e-6
    agree_1e4 = abs_diff < 1e-4
    agree_1e3 = abs_diff < 1e-3
    agree = agree_1e3  # primary tolerance used for the by-category table below

    q6_rows = []
    for cat in np.unique(category):
        m = category == cat
        q6_rows.append({
            "category": cat, "n": int(m.sum()),
            "agree_rate_tol1e-6": round(float(agree_1e6[m].mean()), 5),
            "agree_rate_tol1e-4": round(float(agree_1e4[m].mean()), 5),
            "agree_rate_tol1e-3": round(float(agree_1e3[m].mean()), 5),
            "actual_throttle_median": round(float(np.median(throttle[m])), 4),
            "expected_throttle_median": round(float(np.median(expected[m])), 4),
            "max_abs_disagreement": round(float(np.max(abs_diff[m])), 5) if m.any() else None,
        })
    q6_overall_agree = round(float(agree.mean()), 5)
    q6 = {
        "overall_agree_rate_tol1e-3": q6_overall_agree,
        "overall_agree_rate_tol1e-6": round(float(agree_1e6.mean()), 5),
        "overall_agree_rate_tol1e-4": round(float(agree_1e4.mean()), 5),
        "by_category": q6_rows,
        "cfg_far_throttle_v1": cfg.far_throttle_v1,
        "cfg_merge_break_v1": cfg.merge_break_v1,
        "safety_min_speed_kt": safety_cfg.min_speed_kt,
        "bfm_v1_config_range_mgmt_fields": {
            "standoff_m": cfg.standoff_m, "station_tau_s": cfg.station_tau_s,
            "max_closure_mps": cfg.max_closure_mps, "station_base_throttle": cfg.station_base_throttle,
            "station_kp": cfg.station_kp, "safe_decel_mps2": cfg.safe_decel_mps2, "lag_range_m": cfg.lag_range_m,
        },
    }
    pd.DataFrame(q6_rows).to_csv(out_dir / "q6_throttle_formula_agreement.csv", index=False)
    (out_dir / "q6_summary.json").write_text(json.dumps(q6, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Q6:", json.dumps(q6, indent=2, ensure_ascii=False))

    # disagreement examples for spot-checking (if any)
    disagree_idx = np.flatnonzero(~agree)
    if len(disagree_idx):
        n_show = min(20, len(disagree_idx))
        rows = []
        for i in disagree_idx[:n_show]:
            rows.append({
                "opponent": opponent[i], "category": category[i], "dist_i_m": round(float(dist_i[i]), 1),
                "range_m_recomputed": round(float(range_m[i]), 1), "closure_geo_mps": round(float(closure_geo[i]), 2),
                "actual_throttle": round(float(throttle[i]), 5), "expected_throttle": round(float(expected[i]), 5),
                "mode": mode[i], "vc_kt": round(float(vc_kt[i]), 1),
            })
        pd.DataFrame(rows).to_csv(out_dir / "q6_disagreement_examples.csv", index=False)
        print(f"Q6: {len(disagree_idx)} disagreements ({len(disagree_idx)/n_total:.4%}); first {n_show} written to q6_disagreement_examples.csv")

    # =================== manifest ===========================================
    manifest = {
        "opponents": list(OPPONENTS),
        "n_rounds_seen_per_opponent": n_rounds_seen,
        "n_c_class_nonkill_rounds": n_c_rounds,
        "n_c_class_rounds_with_selected_ticks": n_c_rounds_with_selected_ticks,
        "n_dedup_excluded_rounds": len(dedup_excluded),
        "n_selected_ticks_total": n_total,
        "n_dropped_no_next_row": n_dropped_no_next_row,
        "dt_s": DT_S,
        "cone_deg": CONE_DEG, "max_m": MAX_M,
        "geometry_vectorized_vs_scalar_check": {"max_err_range_m": max_err_range, "max_err_closure_mps": max_err_closure},
        "no_wind_check_max_diff_mps": float(wind_diff.max()),
        "q1_overall": q1_overall, "q4": q4, "q5_summary": q5_summary, "q6_overall_agree_rate": q6_overall_agree,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("manifest:", json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    print(f"wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
