"""Read-only tracking/lock-on diagnosis for candidate spec V1_BASE_0929b,
against the fixed eval-gate logs listed under ``RUN_SPECS`` below (all
confirmed by the main-thread orchestrator to be 0929b's ``candidate/``
cells).

Purely descriptive -- answers three questions, no control-law suggestions:

  Q1 -- for every round side A (0929b) did *not* kill, classify which stage
        it stalled at: never closed to TA<5 deg (a_never_fine), closed to
        <5 deg but TA never reached the referee's 1 deg cone (b_fine_not_
        closed), or TA did reach <=1 deg at least once but cumulative T_att
        never reached 3 s (c_closed_cant_hold). Mutually exclusive, covers
        100% of non-kill rounds. A continuous "distance factor" stat (TA<=1
        but range outside [152.4, 914.4] m) is reported alongside, not as a
        4th bucket -- see docstring on classify_round(). Mode-tag time
        shares (mode_a column) are tallied per round and aggregated
        tick-weighted per (opponent, distance, class).

  Q2 -- re-runs tools/analyze_cone_exit.py's own classify()/tick_features()
        (imported, not copied) over 0929b's safe_official_sac / beam_passing
        cells (eg-gl3-s0..s5, 180 rounds) with a properly-built 0929b
        BfmV1Config, for a side-by-side table against docs/cone-exit-
        analysis.md's g_loop_v3-era distribution. See
        ``check_cone_exit_tool_assumptions()`` for whether the tool's own
        hardcoded ``cfg = BfmV1Config()`` (default, not 0929b) actually
        matters here.

  Q3 -- recomputes, for every tick of every round in every cell listed in
        RUN_SPECS, the aim-point off-boresight angle (``off_boresight_deg``,
        against the lead point) vs the actual-position off-boresight angle
        (``off_boresight_actual_deg``), using the same formulas as
        ``arena.agents.bfm_v1.compute_geometry`` (reimplemented here in
        vectorized numpy form -- see ``geometry_diff_vectorized()`` --
        because 0929b does not set ``coarse_lead_v1``, so this is
        numerically identical to calling ``compute_geometry`` row-by-row).
        Binned by fine/coarse (mode_a base) x TA interval, plus a pooled
        "0.5s before a cone exit" bin reusing Q2's exit ticks.

Never touches arena/ or player/. Only reads round_*.csv/round_*.json under
the fixed RUN_SPECS list and writes tables/plots under --out-dir.

Rerun:
  .venv/Scripts/python.exe tools/diagnose_tracking_0929b.py \
      --out-dir runs/diagnosis-0929b-tracking-2026-09-30
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena import geometry as geo  # noqa: E402
from arena.agent_spec import apply_overrides, parse_agent_spec  # noqa: E402
from arena.agents.bfm_v1 import BfmV1Config  # noqa: E402
from arena.agents.safety import SafetyConfig  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402
from tools.analyze_cone_exit import PRE as CE_PRE  # noqa: E402
from tools.analyze_cone_exit import POST as CE_POST  # noqa: E402
from tools.analyze_cone_exit import classify as ce_classify  # noqa: E402
from tools.analyze_cone_exit import in_cone as ce_in_cone  # noqa: E402
from tools.analyze_cone_exit import tick_features as ce_tick_features  # noqa: E402

FT2M = geo.FT2M
CONE_DEG = 1.0
MIN_M, MAX_M = 152.4, 914.4
FINE5_DEG = 5.0
KILL_SECONDS = 3.0

# --- fixed input list (spec given by main-thread orchestrator; every
# candidate/ cell under these dirs is confirmed 0929b) -----------------------
SAFE_SAC_DIRS = [f"runs/eg-gl3-s{s}-2026-09-29" for s in range(6)]
ROB_OPP_DIRS = [f"runs/eg-rob-opp-s{s}-2026-09-29" for s in (0, 1, 2)]
OTHERS_DIRS = [f"runs/eg-gl3-others-s{s}-2026-09-29" for s in (0, 1)]
GEOM_DIRS: Dict[str, List[str]] = {
    "abeam_neutral": [f"runs/eg-rob-abeam_neutral-s{s}-2026-09-29" for s in (0, 1)],
    "diverging": [f"runs/eg-rob-diverging-s{s}-2026-09-29" for s in (0, 1)],
    "tail_to_tail": [f"runs/eg-rob-tail_to_tail-s{s}-2026-09-29" for s in (0, 1)],
}

# run_dir -> geometry label (all of SAFE_SAC/ROB_OPP/OTHERS used the default
# beam_passing geometry -- confirmed via each run's summary.json meta.geometry
# being null, i.e. ArenaConfig default).
RUN_GEOMETRY: Dict[str, str] = {}
for _d in SAFE_SAC_DIRS + ROB_OPP_DIRS + OTHERS_DIRS:
    RUN_GEOMETRY[_d] = "beam_passing"
for _geom, _dirs in GEOM_DIRS.items():
    for _d in _dirs:
        RUN_GEOMETRY[_d] = _geom

ALL_RUN_DIRS = list(RUN_GEOMETRY.keys())

CELL_RE = re.compile(r"^(?P<opp>.+)_(?P<dist>\d+)ft$")

OBS_A_COLS = [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
# ta_b_deg/aa_a_deg are read for every round (not just bfm_v0) because the
# class-(c) distance-out tail-chase/head-on stat in classify_round's caller
# needs them across all opponents -- see the "c_dist_out" accumulation in
# main().
BASE_COLS = (["tick", "t"] + OBS_A_COLS
             + ["a_aileron", "a_elevator", "distance_m", "ta_a_deg", "ta_b_deg", "aa_a_deg",
                "t_att_a_s", "mode_a"])
BFMV0_EXTRA_COLS = ["aa_b_deg", "mode_b"]

TA_BINS: List[Tuple[float, float, str]] = [
    (0.0, 1.0, "<1"),
    (1.0, 3.0, "1-3"),
    (3.0, 5.0, "3-5"),
    (5.0, 15.0, "5-15"),
]


def build_0929b_config() -> Tuple[BfmV1Config, SafetyConfig]:
    name, overrides = parse_agent_spec("V1_BASE_0929b")
    assert name == "bfm_v1", name
    bfm_cfg = BfmV1Config()
    safety_cfg = SafetyConfig()
    apply_overrides({"BfmV1Config": bfm_cfg, "SafetyConfig": safety_cfg}, overrides, name)
    return bfm_cfg, safety_cfg


def check_cone_exit_tool_assumptions(cfg_0929b: BfmV1Config) -> Dict:
    """analyze_cone_exit.py hardcodes ``cfg = BfmV1Config()`` (default, line
    147) rather than building the 0929b override set. Its own functions
    (``tick_features``/``fine_target_g``/``compute_geometry`` call site) only
    ever read ``cfg.lead_time_s``, ``cfg.fine_track_deg``, ``cfg.
    g_target_fine_min``, ``cfg.g_target_fine_max``, ``cfg.g_target_max``,
    ``cfg.elev_full_deg`` and ``cfg.coarse_lead_v1`` -- none of which
    V1_BASE_0929b overrides (its override set is merge_break_v1/merge_lag_v1/
    elev_g_kp/alt_no_dive_m/alt_hard_climb_m/merge_break_warning_s/
    merge_break_safety_radius_m/g_loop_v3). This function checks that
    equivalence explicitly rather than assuming it."""
    default = BfmV1Config()
    fields = ["lead_time_s", "fine_track_deg", "g_target_fine_min", "g_target_fine_max",
              "g_target_max", "elev_full_deg", "coarse_lead_v1"]
    diffs = {f: (getattr(default, f), getattr(cfg_0929b, f)) for f in fields
             if getattr(default, f) != getattr(cfg_0929b, f)}
    return {
        "fields_the_tool_reads": fields,
        "differs_between_default_and_0929b": diffs,
        "tool_hardcoded_default_is_equivalent_to_0929b_for_these_fields": len(diffs) == 0,
    }


def _rotate_ned_to_body(n: np.ndarray, e: np.ndarray, d: np.ndarray,
                         psi_deg: np.ndarray, theta_deg: np.ndarray, phi_deg: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized form of ``arena.agents.bfm_v1._ned_to_body``: r = Rx(phi) @
    Ry(theta) @ Rz(psi), applied to (n, e, d) elementwise. Verified against
    the scalar function on real data in ``main()`` before being trusted for
    the full 10M-tick pass (see ``--verify-n`` below)."""
    psi, theta, phi = np.radians(psi_deg), np.radians(theta_deg), np.radians(phi_deg)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    cth, sth = np.cos(theta), np.sin(theta)
    cphi, sphi = np.cos(phi), np.sin(phi)
    # Rz(psi)
    x1 = cpsi * n + spsi * e
    y1 = -spsi * n + cpsi * e
    z1 = d
    # Ry(theta)
    x2 = cth * x1 - sth * z1
    y2 = y1
    z2 = sth * x1 + cth * z1
    # Rx(phi)
    x3 = x2
    y3 = cphi * y2 + sphi * z2
    z3 = -sphi * y2 + cphi * z2
    return x3, y3, z3


def geometry_diff_vectorized(df: pd.DataFrame, cfg: BfmV1Config) -> Dict[str, np.ndarray]:
    """Vectorized re-derivation of ``compute_geometry``'s
    ``off_boresight_deg`` (lead point) and ``off_boresight_actual_deg``
    (actual enemy position) for every row of ``df`` at once. Only valid
    because 0929b leaves ``coarse_lead_v1=False`` (compute_geometry's only
    state-dependent hook); a config with that switch on would need the
    scalar per-row function instead."""
    own_lat = np.radians(df["a_own_lat_deg"].to_numpy(dtype=np.float64))
    own_lon = np.radians(df["a_own_lon_deg"].to_numpy(dtype=np.float64))
    own_alt_m = df["a_own_alt_ft"].to_numpy(dtype=np.float64) * FT2M
    enemy_lat = np.radians(df["a_enemy_lat_deg"].to_numpy(dtype=np.float64))
    enemy_lon = np.radians(df["a_enemy_lon_deg"].to_numpy(dtype=np.float64))
    enemy_alt_m = df["a_enemy_alt_ft"].to_numpy(dtype=np.float64) * FT2M

    earth_r = 6378137.0
    los_n = (enemy_lat - own_lat) * earth_r
    los_e = (enemy_lon - own_lon) * earth_r * np.cos(own_lat)
    los_d = own_alt_m - enemy_alt_m  # enemy_pos_d(-enemy_alt) - own_pos_d(-own_alt)

    psi = df["a_own_yaw_deg"].to_numpy(dtype=np.float64)
    theta = df["a_own_pitch_deg"].to_numpy(dtype=np.float64)
    phi = df["a_own_roll_deg"].to_numpy(dtype=np.float64)

    xa, ya, za = _rotate_ned_to_body(los_n, los_e, los_d, psi, theta, phi)
    off_boresight_actual_deg = np.degrees(np.arctan2(np.hypot(ya, za), xa))

    enemy_vn = df["a_enemy_vn_fps"].to_numpy(dtype=np.float64) * FT2M
    enemy_ve = df["a_enemy_ve_fps"].to_numpy(dtype=np.float64) * FT2M
    enemy_vd = df["a_enemy_vd_fps"].to_numpy(dtype=np.float64) * FT2M

    lead_scale = np.minimum(1.0, off_boresight_actual_deg / cfg.fine_track_deg)
    lead_time_eff = cfg.lead_time_s * lead_scale
    aim_n = los_n + enemy_vn * lead_time_eff
    aim_e = los_e + enemy_ve * lead_time_eff
    aim_d = los_d + enemy_vd * lead_time_eff

    xb, yb, zb = _rotate_ned_to_body(aim_n, aim_e, aim_d, psi, theta, phi)
    off_boresight_deg = np.degrees(np.arctan2(np.hypot(yb, zb), xb))

    return {
        "off_boresight_actual_deg": off_boresight_actual_deg,
        "off_boresight_deg": off_boresight_deg,
        "diff_signed_deg": off_boresight_deg - off_boresight_actual_deg,
        "diff_abs_deg": np.abs(off_boresight_deg - off_boresight_actual_deg),
    }


def mode_base(mode_series: pd.Series) -> pd.Series:
    is_safety = mode_series.str.startswith("safety:")
    first_tag = mode_series.str.split("+").str[0]
    return first_tag.where(~is_safety, mode_series)


@dataclass
class CellKey:
    run_dir: str
    group: str
    geometry: str
    opponent: str
    distance_ft: int
    cell_dir: Path


def enumerate_cells() -> List[CellKey]:
    out: List[CellKey] = []
    missing = []
    for run_dir in ALL_RUN_DIRS:
        cand = Path(run_dir, "candidate")
        if not cand.is_dir():
            missing.append(run_dir)
            continue
        group = Path(run_dir).name
        geometry = RUN_GEOMETRY[run_dir]
        for cell_dir in sorted(p for p in cand.iterdir() if p.is_dir()):
            m = CELL_RE.match(cell_dir.name)
            if not m:
                continue
            out.append(CellKey(run_dir, group, geometry, m.group("opp"), int(m.group("dist")), cell_dir))
    if missing:
        print(f"WARNING: {len(missing)} run dirs missing: {missing}", file=sys.stderr)
    return out


def read_round_df(csv_path: Path, need_bfmv0_extra: bool) -> pd.DataFrame:
    cols = list(BASE_COLS)
    if need_bfmv0_extra:
        cols = cols + BFMV0_EXTRA_COLS
    return pd.read_csv(csv_path, usecols=cols, low_memory=False)


def classify_round(df: pd.DataFrame, final_t_att_a: float) -> Dict:
    """Mutually-exclusive 3-way split for a non-kill round (see module
    docstring Q1). ``entered_fine5``/``entered_cone_angle`` use the
    *referee's* ``ta_a_deg`` column (not a recomputed value) at the 5 deg /
    1 deg thresholds respectively -- 5 deg is this classification's own
    looser "closing" checkpoint, distinct from the controller's own
    ``fine_track_deg=3.0`` gate (reported separately via mode_a shares).
    The "distance factor" (task's bucket (d)) is NOT a 4th mutually
    exclusive class here -- it's a continuous time-share, reported
    alongside as ``pct_ta_le1_dist_out_of_range_of_all`` (share of *all*
    ticks) and ``..._given_ta_le1`` (conditional on TA already <=1 deg,
    i.e. "of the ticks where the angle was already right, how often was
    range the reason it didn't count")."""
    ta = df["ta_a_deg"].to_numpy(dtype=np.float64)
    dist = df["distance_m"].to_numpy(dtype=np.float64)
    ta_le1 = ta <= CONE_DEG
    in_range = (dist >= MIN_M) & (dist <= MAX_M)
    dist_out = ~in_range

    entered_fine5 = bool((ta < FINE5_DEG).any())
    entered_cone_angle = bool(ta_le1.any())
    entered_full_cone = bool((ta_le1 & in_range).any())

    if not entered_fine5:
        cls = "a_never_fine"
    elif not entered_cone_angle:
        cls = "b_fine_not_closed"
    else:
        cls = "c_closed_cant_hold"

    n = len(df)
    n_ta_le1 = int(ta_le1.sum())
    d_all = int((ta_le1 & dist_out).sum())
    return {
        "class": cls,
        "entered_fine5": entered_fine5,
        "entered_cone_angle": entered_cone_angle,
        "entered_full_cone": entered_full_cone,
        "n_ticks": n,
        "n_ta_le1_ticks": n_ta_le1,
        "n_ta_le1_dist_out_ticks": d_all,
        "pct_ta_le1_dist_out_of_all": round(d_all / n, 5) if n else None,
        "pct_ta_le1_dist_out_given_ta_le1": round(d_all / n_ta_le1, 5) if n_ta_le1 else None,
        "final_t_att_a_s": final_t_att_a,
    }


def mode_share_counts(mode_a: pd.Series) -> Dict[str, int]:
    base = mode_base(mode_a)
    return {
        "n_base_fine": int((base == "fine").sum()),
        "n_base_coarse": int((base == "coarse").sum()),
        "n_base_merge_break": int((base == "merge_break").sum()),
        "n_base_safety_ground": int((base == "safety:ground").sum()),
        "n_base_safety_g_limit": int((base == "safety:g_limit").sum()),
        "n_base_safety_speed_floor": int((base == "safety:speed_floor").sum()),
        "n_tag_lag_range": int(mode_a.str.contains("lag_range", regex=False).sum()),
        "n_tag_alt_no_dive": int(mode_a.str.contains("alt_no_dive", regex=False).sum()),
        "n_tag_alt_hard_climb": int(mode_a.str.contains("alt_hard_climb", regex=False).sum()),
        "n_tag_merge_lag_extend": int(mode_a.str.contains("merge_lag_v1:extend", regex=False).sum()),
    }


def ta_bin_of(ta: np.ndarray) -> np.ndarray:
    lab = np.full(ta.shape, "other", dtype=object)
    for lo, hi, name in TA_BINS:
        lab[(ta >= lo) & (ta < hi)] = name
    return lab


# docs/cone-exit-analysis.md's non-kill primary-class distribution (2026-09-26,
# pre-g_loop_v3, safe_official_sac / beam_passing, 60 rounds, 104 non-kill
# exits) -- hand-transcribed from that doc's table for the side-by-side plot.
OLD_CONE_EXIT_NONKILL_PCT: Dict[str, float] = {
    "crossed_through_center": 43.3,
    "lateral_drift_no_osc": 28.8,
    "target_below_nose": 10.6,
    "aileron_chatter": 7.7,
    "vertical_above_other": 5.8,
    "safety_override": 2.9,
    "g_starvation": 1.0,
}


def make_plots(out_dir: Path, q1_df: pd.DataFrame, ce_df: pd.DataFrame, q3_df: pd.DataFrame) -> None:
    plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

    # --- Q1: non-kill class counts by opponent (stacked bar) ---------------
    nk = q1_df[~q1_df["kill_by_a"]]
    piv = pd.pivot_table(nk, index="opponent", columns="class", values="round_idx", aggfunc="count", fill_value=0)
    for c in ("a_never_fine", "b_fine_not_closed", "c_closed_cant_hold"):
        if c not in piv.columns:
            piv[c] = 0
    piv = piv[["a_never_fine", "b_fine_not_closed", "c_closed_cant_hold"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bottom = np.zeros(len(piv))
    colors = {"a_never_fine": "#d62728", "b_fine_not_closed": "#ff7f0e", "c_closed_cant_hold": "#1f77b4"}
    for c in piv.columns:
        ax.bar(piv.index, piv[c], bottom=bottom, label=c, color=colors[c])
        bottom += piv[c].to_numpy()
    ax.set_ylabel("non-kill rounds")
    ax.set_title("Q1: non-kill round class by opponent (V1_BASE_0929b, side A)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "q1_class_by_opponent.png")
    plt.close(fig)

    # --- Q2: old vs new cone-exit primary-class distribution ---------------
    non_kill_ce = ce_df[~ce_df["killed_round"]] if len(ce_df) else ce_df
    if len(non_kill_ce):
        new_pct = (non_kill_ce["primary"].value_counts(normalize=True) * 100).to_dict()
    else:
        new_pct = {}
    labels = sorted(set(OLD_CONE_EXIT_NONKILL_PCT) | set(new_pct), key=lambda k: -OLD_CONE_EXIT_NONKILL_PCT.get(k, 0))
    old_vals = [OLD_CONE_EXIT_NONKILL_PCT.get(k, 0.0) for k in labels]
    new_vals = [new_pct.get(k, 0.0) for k in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, old_vals, width=0.4, label="old (pre-g_loop_v3, 2026-09-26, n=104)", color="#888888")
    ax.bar(x + 0.2, new_vals, width=0.4, label=f"0929b (n={len(non_kill_ce)})", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("% of non-kill cone exits")
    ax.set_title("Q2: cone-exit primary class, old vs 0929b (non-kill rounds)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "q2_cone_exit_old_vs_new.png")
    plt.close(fig)

    # --- Q3: aim-point angle diff by mode x TA bin --------------------------
    plot_rows = q3_df[q3_df["mode"].isin(["fine", "coarse"])].copy()
    plot_rows = plot_rows.sort_values(["ta_bin_deg", "mode"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels2 = [f"{r['mode']}\n{r['ta_bin_deg']}deg" for _, r in plot_rows.iterrows()]
    x2 = np.arange(len(plot_rows))
    ax.bar(x2, plot_rows["abs_median_deg"], color="#1f77b4", label="median |diff|")
    ax.scatter(x2, plot_rows["abs_p90_deg"], color="#d62728", zorder=3, label="p90 |diff|")
    pre = q3_df[q3_df["mode"] == "n/a"]
    if len(pre):
        row = pre.iloc[0]
        xp = len(plot_rows)
        ax.bar([xp], [row["abs_median_deg"]], color="#2ca02c", label="pre-exit 0.5s median")
        ax.scatter([xp], [row["abs_p90_deg"]], color="#d62728", zorder=3)
        labels2.append("pre_exit\n0.5s")
        x2 = np.arange(len(labels2))
    ax.set_xticks(x2)
    ax.set_xticklabels(labels2, fontsize=7)
    ax.set_ylabel("off-boresight angle diff, deg (lead point vs actual)")
    ax.set_title("Q3: aim-point vs actual-position off-boresight angle diff")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "q3_aim_point_angle_diff.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/diagnosis-0929b-tracking-2026-09-30")
    ap.add_argument("--verify-n", type=int, default=200,
                     help="rows to cross-check the vectorized geometry against the scalar compute_geometry")
    ap.add_argument("--plots-only", action="store_true",
                     help="skip the full round scan and just (re)build the PNGs from the CSVs already in --out-dir "
                          "(fast; use after editing make_plots())")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        q1_df = pd.read_csv(out_dir / "q1_rounds.csv")
        ce_df = pd.read_csv(out_dir / "q2_cone_exits_0929b.csv")
        q3_df = pd.read_csv(out_dir / "q3_aim_point_angle_diff.csv")
        make_plots(out_dir, q1_df, ce_df, q3_df)
        print(f"wrote plots to {out_dir}")
        return

    cfg_0929b, safety_cfg = build_0929b_config()
    print(f"V1_BASE_0929b: elev_g_kp={cfg_0929b.elev_g_kp} alt_no_dive_m={cfg_0929b.alt_no_dive_m} "
          f"alt_hard_climb_m={cfg_0929b.alt_hard_climb_m} g_loop_v3={cfg_0929b.g_loop_v3} "
          f"merge_break_v1={cfg_0929b.merge_break_v1} merge_lag_v1={cfg_0929b.merge_lag_v1} "
          f"lead_time_s={cfg_0929b.lead_time_s} fine_track_deg={cfg_0929b.fine_track_deg} "
          f"coarse_lead_v1={cfg_0929b.coarse_lead_v1}")

    assumptions = check_cone_exit_tool_assumptions(cfg_0929b)
    print("cone-exit tool cfg assumption check:", json.dumps(assumptions, indent=2, ensure_ascii=False))

    # --- sanity check: vectorized geometry vs scalar compute_geometry ------
    from arena.agents.bfm_v1 import compute_geometry as scalar_compute_geometry
    verify_cell = None
    for ck in enumerate_cells():
        if ck.opponent == "safe_official_sac" and ck.geometry == "beam_passing":
            verify_cell = ck
            break
    assert verify_cell is not None
    vround = sorted(verify_cell.cell_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1]))[0]
    vdf = read_round_df(vround, need_bfmv0_extra=False)
    n_verify = min(args.verify_n, len(vdf))
    idx = np.linspace(0, len(vdf) - 1, n_verify).astype(int)
    vec = geometry_diff_vectorized(vdf, cfg_0929b)
    max_err_actual = 0.0
    max_err_lead = 0.0
    for i in idx:
        row = vdf.iloc[int(i)]
        obs = np.array([float(row["a_" + k]) for k in OBS_ICD_KEY_NAMES])
        g = scalar_compute_geometry(obs, cfg_0929b)
        max_err_actual = max(max_err_actual, abs(g.off_boresight_actual_deg - vec["off_boresight_actual_deg"][int(i)]))
        max_err_lead = max(max_err_lead, abs(g.off_boresight_deg - vec["off_boresight_deg"][int(i)]))
    print(f"vectorized-vs-scalar geometry check ({n_verify} rows, cell={verify_cell.cell_dir}): "
          f"max|off_boresight_actual_deg diff|={max_err_actual:.3e} deg, max|off_boresight_deg diff|={max_err_lead:.3e} deg")
    assert max_err_actual < 1e-6 and max_err_lead < 1e-6, "vectorized geometry does not match scalar compute_geometry"

    # ---------------------------------------------------------------------
    cells = enumerate_cells()
    print(f"enumerated {len(cells)} cells across {len(ALL_RUN_DIRS)} run dirs")

    q1_rows: List[Dict] = []
    q3_bins: Dict[str, List[np.ndarray]] = defaultdict(list)
    bfmv0_rows: List[Dict] = []
    ce_exits: List[Dict] = []
    data_anomalies: List[Dict] = []

    # --- exact-duplicate-round dedup ---------------------------------------
    # Some cells were re-run under two different eval-gate batches with the
    # same seed against the same opponent, producing byte-identical
    # round_*.csv files (confirmed via sha256; see docs/diagnosis-0929b-
    # tracking.md §0). Dedup is scoped to "same opponent" only (a hash match
    # across *different* opponents, e.g. the 3 official_sac/safe_official_sac
    # coincidences, is kept -- those are different conditions, not reruns).
    # Cells are visited in ALL_RUN_DIRS order (SAFE_SAC, ROB_OPP, OTHERS,
    # GEOM), so for bfm_v0 the first-seen copies are runs/eg-rob-opp-s{0,1,2}
    # (all 90 rounds kept) and the later runs/eg-gl3-others-s{0,1} bfm_v0
    # cells are dropped as duplicates (60 rounds excluded).
    seen_round_hashes: Dict[str, Dict[str, str]] = defaultdict(dict)
    dedup_excluded: List[Dict] = []
    # class-(c) distance-out-of-range ticks: pooled distance/aa_a/ta_b for
    # tail-chase (aa_a_deg<60) vs head-on (aa_a_deg>150 and ta_b_deg<30)
    # share, see docs/diagnosis-0929b-tracking.md §1.3.
    c_dist_out_dist: List[np.ndarray] = []
    c_dist_out_aa_a: List[np.ndarray] = []
    c_dist_out_ta_b: List[np.ndarray] = []

    n_rounds_done = 0
    for ck in cells:
        need_bfmv0_extra = ck.opponent == "bfm_v0"
        is_safe_sac_default = ck.opponent == "safe_official_sac" and ck.geometry == "beam_passing"
        round_csvs = sorted(ck.cell_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
        for csv_path in round_csvs:
            round_idx = int(csv_path.stem.split("_")[1])
            round_tag_str = f"{ck.group}/{ck.cell_dir.name}/round_{round_idx}"
            csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            dup_of = seen_round_hashes[ck.opponent].get(csv_hash)
            if dup_of is not None:
                dedup_excluded.append({
                    "excluded_round": round_tag_str, "csv_path": str(csv_path),
                    "opponent": ck.opponent, "duplicate_of": dup_of, "sha256": csv_hash,
                })
                continue
            seen_round_hashes[ck.opponent][csv_hash] = round_tag_str

            json_path = csv_path.with_suffix(".json")
            meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
            df = read_round_df(csv_path, need_bfmv0_extra)
            n = len(df)

            final_t_att_a = float(df["t_att_a_s"].iloc[-1])
            kill_by_a = final_t_att_a >= KILL_SECONDS - 1e-9
            json_says_kill_a = meta.get("reason") == "kill" and meta.get("winner") == "a"
            if kill_by_a != json_says_kill_a:
                data_anomalies.append({
                    "round": f"{ck.group}/{ck.cell_dir.name}/round_{round_idx}",
                    "issue": "final t_att_a_s kill threshold disagrees with json winner/reason "
                             "(expected only on a kill_a-and-kill_b tiebreak edge case)",
                    "final_t_att_a_s": final_t_att_a, "json_reason": meta.get("reason"), "json_winner": meta.get("winner"),
                })

            gdiff = geometry_diff_vectorized(df, cfg_0929b)
            ta = df["ta_a_deg"].to_numpy(dtype=np.float64)
            mode_a = df["mode_a"].astype(str)
            base = mode_base(mode_a).to_numpy()
            fine_coarse_mask = np.isin(base, ["fine", "coarse"])
            bins = ta_bin_of(ta)
            for _, _, name in TA_BINS:
                for fc in ("fine", "coarse"):
                    sel = fine_coarse_mask & (base == fc) & (bins == name)
                    if sel.any():
                        q3_bins[f"{fc}|{name}"].append(gdiff["diff_abs_deg"][sel].astype(np.float32))
                        q3_bins[f"{fc}|{name}|signed"].append(gdiff["diff_signed_deg"][sel].astype(np.float32))

            # --- Q1 (only meaningful for non-kill rounds) -------------------
            row: Dict = {
                "group": ck.group, "geometry": ck.geometry, "opponent": ck.opponent,
                "distance_ft": ck.distance_ft, "round_idx": round_idx,
                "csv_path": str(csv_path), "acmi_path": str(csv_path.with_suffix(".acmi")),
                "round_time_s": meta.get("round_time_s"), "reason": meta.get("reason"), "winner": meta.get("winner"),
                "kill_by_a": kill_by_a,
            }
            if not kill_by_a:
                row.update(classify_round(df, final_t_att_a))
                row.update(mode_share_counts(mode_a))
                if row["class"] == "c_closed_cant_hold":
                    dist_arr = df["distance_m"].to_numpy(dtype=np.float64)
                    sel = (ta <= CONE_DEG) & ~((dist_arr >= MIN_M) & (dist_arr <= MAX_M))
                    if sel.any():
                        c_dist_out_dist.append(dist_arr[sel])
                        c_dist_out_aa_a.append(df["aa_a_deg"].to_numpy(dtype=np.float64)[sel])
                        c_dist_out_ta_b.append(df["ta_b_deg"].to_numpy(dtype=np.float64)[sel])
            else:
                row.update({"class": "kill_by_a"})
            q1_rows.append(row)

            # --- Q2: cone-exit reclassification (safe_official_sac, default
            # geometry only, matches docs/cone-exit-analysis.md's scope) ----
            if is_safe_sac_default:
                cone = ce_in_cone_vec(ta, df["distance_m"].to_numpy(dtype=np.float64))
                exit_idx = np.where(cone[:-1] & ~cone[1:])[0] + 1  # tick i: cone[i-1] True, cone[i] False
                if len(exit_idx):
                    records = df.to_dict("records")
                    for i in exit_idx:
                        i = int(i)
                        if i - CE_PRE < 0 or i + CE_POST >= n:
                            continue
                        feats = [ce_tick_features(records[j], cfg_0929b) for j in range(i - CE_PRE, min(n, i + CE_POST + 1))]
                        pre, ex, post = feats[:CE_PRE], feats[CE_PRE], feats[CE_PRE + 1:]
                        c = ce_classify(pre, ex, post)
                        c.update({
                            "group": ck.group, "cell": ck.cell_dir.name, "round": csv_path.stem, "tick": i,
                            "killed_round": kill_by_a,
                        })
                        ce_exits.append(c)
                        pre_window = gdiff["diff_abs_deg"][i - CE_PRE:i]
                        q3_bins["pre_exit_0.5s"].append(pre_window.astype(np.float32))
                        q3_bins["pre_exit_0.5s|signed"].append(gdiff["diff_signed_deg"][i - CE_PRE:i].astype(np.float32))

            # --- bfm_v0 deep dive --------------------------------------
            if need_bfmv0_extra:
                bshare = mode_share_counts(df["mode_b"].astype(str))
                bfmv0_rows.append({
                    "group": ck.group, "distance_ft": ck.distance_ft, "round_idx": round_idx,
                    "n_ticks": n, "kill_by_a": kill_by_a,
                    "kill_by_b": meta.get("reason") == "kill" and meta.get("winner") == "b",
                    "ta_a_deg": df["ta_a_deg"].to_numpy(dtype=np.float64),
                    "ta_b_deg": df["ta_b_deg"].to_numpy(dtype=np.float64),
                    "aa_a_deg": df["aa_a_deg"].to_numpy(dtype=np.float64),
                    "aa_b_deg": df["aa_b_deg"].to_numpy(dtype=np.float64),
                    "distance_m": df["distance_m"].to_numpy(dtype=np.float64),
                    **{f"a_{k}": v for k, v in mode_share_counts(mode_a).items()},
                    **{f"b_{k}": v for k, v in bshare.items()},
                })

            n_rounds_done += 1
            if n_rounds_done % 100 == 0:
                print(f"  ...{n_rounds_done} rounds processed")

    print(f"done: {n_rounds_done} rounds total")
    print(f"dedup: {len(dedup_excluded)} rounds excluded as exact-duplicate reruns "
          f"(sha256 match within same opponent)")
    pd.DataFrame(dedup_excluded).to_csv(out_dir / "dedup_excluded_rounds.csv", index=False)

    # class-(c) distance-out-of-range tick stats (tail-chase vs head-on share)
    if c_dist_out_dist:
        all_dist_c = np.concatenate(c_dist_out_dist)
        all_aa_a_c = np.concatenate(c_dist_out_aa_a)
        all_ta_b_c = np.concatenate(c_dist_out_ta_b)
        class_c_dist_out_stats = {
            "n_ticks": int(len(all_dist_c)),
            "n_below_152_4m": int((all_dist_c < MIN_M).sum()),
            "n_above_914_4m": int((all_dist_c > MAX_M).sum()),
            "dist_m_p10": round(float(np.percentile(all_dist_c, 10)), 1),
            "dist_m_median": round(float(np.median(all_dist_c)), 1),
            "dist_m_p90": round(float(np.percentile(all_dist_c, 90)), 1),
            "pct_aa_a_lt60_tail_chase": round(float((all_aa_a_c < 60).mean()), 4),
            "pct_head_on_aa_a_gt150_and_ta_b_lt30": round(float(((all_aa_a_c > 150) & (all_ta_b_c < 30)).mean()), 4),
        }
    else:
        class_c_dist_out_stats = {"n_ticks": 0}
    print("class-(c) distance-out-of-range tick stats:", json.dumps(class_c_dist_out_stats, indent=2))

    # ======================= write Q1 outputs ============================
    q1_df = pd.DataFrame(q1_rows)
    q1_df.to_csv(out_dir / "q1_rounds.csv", index=False)

    non_kill = q1_df[~q1_df["kill_by_a"]].copy()
    class_counts = non_kill["class"].value_counts().to_dict()
    group_cols = ["opponent", "geometry", "distance_ft"]
    count_cols = [c for c in non_kill.columns if c.startswith("n_")]

    summary_rows = []
    for keys, sub in non_kill.groupby(group_cols + ["class"]):
        opp, geom, dist, cls = keys
        total_ticks = int(sub["n_ticks"].sum())
        d_all = int(sub["n_ta_le1_dist_out_ticks"].sum())
        d_denom = int(sub["n_ta_le1_ticks"].sum())
        row = {
            "opponent": opp, "geometry": geom, "distance_ft": dist, "class": cls, "n_rounds": len(sub),
            "total_ticks": total_ticks,
            "pct_ta_le1_dist_out_of_all": round(d_all / total_ticks, 5) if total_ticks else None,
            "pct_ta_le1_dist_out_given_ta_le1": round(d_all / d_denom, 5) if d_denom else None,
        }
        for c in count_cols:
            row[c.replace("n_", "share_", 1)] = round(float(sub[c].sum()) / total_ticks, 5) if total_ticks else None
        summary_rows.append(row)
    q1_summary = pd.DataFrame(summary_rows).sort_values(group_cols + ["class"])
    q1_summary.to_csv(out_dir / "q1_summary_by_group.csv", index=False)

    # opponent-only rollup (all distances/geometries pooled) for the report's
    # headline table
    opp_rows = []
    for keys, sub in non_kill.groupby(["opponent", "class"]):
        opp, cls = keys
        opp_rows.append({"opponent": opp, "class": cls, "n_rounds": len(sub)})
    opp_totals = pd.DataFrame(opp_rows)
    opp_totals.to_csv(out_dir / "q1_summary_by_opponent.csv", index=False)

    # ======================= bfm_v0 deep dive =============================
    if bfmv0_rows:
        bdf = pd.DataFrame(bfmv0_rows)
        agg = {
            "n_rounds": len(bdf), "n_kill_by_a": int(bdf["kill_by_a"].sum()), "n_kill_by_b": int(bdf["kill_by_b"].sum()),
            "n_total_ticks": int(bdf["n_ticks"].sum()),
        }
        for col in [c for c in bdf.columns if c.startswith("a_n_") or c.startswith("b_n_")]:
            agg[col.replace("_n_", "_share_", 1)] = round(float(bdf[col].sum()) / agg["n_total_ticks"], 5)
        all_ta_a = np.concatenate(bdf["ta_a_deg"].to_numpy())
        all_ta_b = np.concatenate(bdf["ta_b_deg"].to_numpy())
        all_aa_a = np.concatenate(bdf["aa_a_deg"].to_numpy())
        all_aa_b = np.concatenate(bdf["aa_b_deg"].to_numpy())
        all_dist = np.concatenate(bdf["distance_m"].to_numpy())

        def pctiles(arr):
            return {"p10": round(float(np.percentile(arr, 10)), 2), "median": round(float(np.median(arr)), 2),
                    "p90": round(float(np.percentile(arr, 90)), 2), "mean": round(float(np.mean(arr)), 2)}

        agg["ta_a_deg"] = pctiles(all_ta_a)
        agg["ta_b_deg"] = pctiles(all_ta_b)
        agg["aa_a_deg"] = pctiles(all_aa_a)
        agg["aa_b_deg"] = pctiles(all_aa_b)
        agg["distance_m"] = pctiles(all_dist)
        agg["pct_ticks_ta_a_lt30"] = round(float((all_ta_a < 30).mean()), 5)
        agg["pct_ticks_ta_b_lt30"] = round(float((all_ta_b < 30).mean()), 5)
        agg["pct_ticks_aa_a_lt30_A_has_position_edge"] = round(float((all_aa_a < 30).mean()), 5)
        agg["pct_ticks_aa_b_lt30_B_has_position_edge"] = round(float((all_aa_b < 30).mean()), 5)
        agg["pct_ticks_A_pointed_and_behind"] = round(float(((all_ta_a < 30) & (all_aa_a < 60)).mean()), 5)
        agg["pct_ticks_B_pointed_and_behind"] = round(float(((all_ta_b < 30) & (all_aa_b < 60)).mean()), 5)
        (out_dir / "bfm_v0_deep_dive.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
        bdf.drop(columns=["ta_a_deg", "ta_b_deg", "aa_a_deg", "aa_b_deg", "distance_m"]).to_csv(
            out_dir / "bfm_v0_rounds.csv", index=False)
        print("bfm_v0 deep dive:", json.dumps(agg, indent=2, ensure_ascii=False))

    # ======================= Q2 cone-exit outputs ==========================
    ce_df = pd.DataFrame(ce_exits)
    ce_df.to_csv(out_dir / "q2_cone_exits_0929b.csv", index=False)

    def ce_summarize(sub: pd.DataFrame) -> Dict:
        n = len(sub)
        if n == 0:
            return {"n_exits": 0}
        prim = sub["primary"].value_counts()
        return {
            "n_exits": n,
            "primary": {k: [int(v), round(100 * v / n, 1)] for k, v in prim.items()},
        }

    ce_summary = {
        "opponent": "safe_official_sac", "geometry": "beam_passing",
        "runs": SAFE_SAC_DIRS, "rounds_seen": int(ce_df[["group", "cell", "round"]].drop_duplicates().shape[0]) if len(ce_df) else 0,
        "cfg_used": "V1_BASE_0929b (see check_cone_exit_tool_assumptions in summary.json)",
        "all": ce_summarize(ce_df),
        "non_kill_rounds": ce_summarize(ce_df[~ce_df["killed_round"]]) if len(ce_df) else {"n_exits": 0},
        "kill_rounds": ce_summarize(ce_df[ce_df["killed_round"]]) if len(ce_df) else {"n_exits": 0},
    }
    (out_dir / "q2_summary_0929b.json").write_text(json.dumps(ce_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Q2 cone-exit summary:", json.dumps(ce_summary, indent=2, ensure_ascii=False))

    # ======================= Q3 aim-point angle diff ========================
    q3_rows = []
    for key, arrs in q3_bins.items():
        if key.endswith("|signed"):
            continue
        arr = np.concatenate(arrs) if arrs else np.array([], dtype=np.float32)
        signed_arrs = q3_bins.get(f"{key}|signed", [])
        signed = np.concatenate(signed_arrs) if signed_arrs else np.array([], dtype=np.float32)
        if key == "pre_exit_0.5s":
            fc, ta_bin = "n/a", "pre_exit_0.5s (30 ticks before a cone exit)"
        else:
            fc, ta_bin = key.split("|")
        n = len(arr)
        q3_rows.append({
            "mode": fc, "ta_bin_deg": ta_bin, "n_ticks": n,
            "abs_median_deg": round(float(np.median(arr)), 4) if n else None,
            "abs_p90_deg": round(float(np.percentile(arr, 90)), 4) if n else None,
            "abs_mean_deg": round(float(np.mean(arr)), 4) if n else None,
            "signed_median_deg": round(float(np.median(signed)), 4) if len(signed) else None,
            "signed_p10_deg": round(float(np.percentile(signed, 10)), 4) if len(signed) else None,
            "signed_p90_deg": round(float(np.percentile(signed, 90)), 4) if len(signed) else None,
        })
    q3_df = pd.DataFrame(q3_rows)
    q3_df.to_csv(out_dir / "q3_aim_point_angle_diff.csv", index=False)
    print(q3_df.to_string(index=False))

    # ======================= manifest / anomalies ===========================
    manifest = {
        "n_cells": len(cells), "n_rounds": n_rounds_done,
        "run_dirs": ALL_RUN_DIRS, "run_geometry": RUN_GEOMETRY,
        "cone_exit_tool_assumption_check": assumptions,
        "vectorized_geometry_verification": {
            "n_rows_checked": n_verify, "max_abs_err_off_boresight_actual_deg": max_err_actual,
            "max_abs_err_off_boresight_deg": max_err_lead,
        },
        "non_kill_class_counts": class_counts,
        "n_non_kill_rounds": int(len(non_kill)),
        "n_kill_by_a_rounds": int(len(q1_df) - len(non_kill)),
        "data_anomalies": data_anomalies,
        "n_rounds_excluded_as_duplicate": len(dedup_excluded),
        "dedup_excluded_rounds_csv": "dedup_excluded_rounds.csv",
        "class_c_dist_out_stats": class_c_dist_out_stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

    make_plots(out_dir, q1_df, ce_df, q3_df)
    print(f"wrote tables and plots to {out_dir}")


def ce_in_cone_vec(ta: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return (ta <= CONE_DEG) & (dist >= MIN_M) & (dist <= MAX_M)


if __name__ == "__main__":
    main()
