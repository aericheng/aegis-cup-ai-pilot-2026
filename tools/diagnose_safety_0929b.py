"""Pure diagnostics over existing V1_BASE_0929b eval logs, read-only.

Answers two questions about the 0929b candidate side's already-logged
behavior (no re-simulation, no arena/player code touched):

  Q1 -- low-altitude events: every contiguous stretch where a 0929b side's
       altitude drops below 600 m (and, separately, below 1000 m), with
       mode_a/mode_b-derived control-layer attribution at the 1800/1500/600 m
       threshold crossings and at the segment minimum.
  Q2 -- merge_break entries: for every contiguous mode_a/mode_b "merge_break"
       stretch, the entry geometry (roll, target bank, bank error, distance,
       time_to_cpa_s/predicted_miss_m recomputed from the logged obs with the
       V1_BASE_0929b config) and the outcome (closest approach, time to bank
       error <45 deg/<15 deg, how the stretch ended, collision or not).

This script only reads round_*.csv / round_*.json under the fixed
``CANDIDATE_DIRS`` list below and writes tables under --out-dir. It does not
modify anything under arena/ or player/, and draws no conclusions about what
to change -- see docs/diagnosis-0929b-safety.md for the narrative writeup.

Rerun:
  .venv/Scripts/python.exe tools/diagnose_safety_0929b.py \
      --out-dir runs/diagnosis-0929b-safety-2026-09-30
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena import geometry as geo  # noqa: E402
from arena.agent_spec import apply_overrides, parse_agent_spec  # noqa: E402
from arena.agents.bfm_v1 import BfmV1Config, compute_geometry  # noqa: E402
from arena.agents.safety import SafetyConfig  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402

HZ = 60.0
FT2M = geo.FT2M
KT_PER_FPS = 1.0 / 1.68781

FLOOR_M = 600.0
L1000_M = 1000.0
ALT_HARD_CLIMB_M = 1500.0
ALT_NO_DIVE_M = 1800.0
COLLISION_DIST_M = 15.0  # arena/config.py ArenaConfig.collision_dist_m
BANK_ERROR_BINS = [(0.0, 15.0), (15.0, 45.0), (45.0, 90.0), (90.0, 135.0), (135.0, 180.01)]

# --- fixed input list (spec confirmed by main-thread orchestrator) ---------
CANDIDATE_DIRS: List[str] = (
    [f"runs/eg-gl3-s{s}-2026-09-29/candidate" for s in range(6)]
    + [f"runs/eg-rob-opp-s{s}-2026-09-29/candidate" for s in range(3)]
    + [f"runs/eg-gl3-others-s{s}-2026-09-29/candidate" for s in range(2)]
    + ["runs/eg-gl3-headon-2026-09-29/candidate"]
    + [
        f"runs/eg-rob-{geom}-s{s}-2026-09-29/candidate"
        for geom in ("abeam_neutral", "diverging", "tail_to_tail")
        for s in range(2)
    ]
)


def build_0929b_config() -> Tuple[BfmV1Config, SafetyConfig]:
    name, overrides = parse_agent_spec("V1_BASE_0929b")
    assert name == "bfm_v1", name
    bfm_cfg = BfmV1Config()
    safety_cfg = SafetyConfig()
    apply_overrides({"BfmV1Config": bfm_cfg, "SafetyConfig": safety_cfg}, overrides, name)
    return bfm_cfg, safety_cfg


def wrap_deg(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def find_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous True runs in ``mask`` as inclusive (start, end) index pairs."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    runs: List[Tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
        else:
            runs.append((start, prev))
            start = prev = i
    runs.append((start, prev))
    return runs


def layer_of(mode_str: str) -> str:
    if "safety:ground" in mode_str:
        return "safety:ground"
    if "merge_break" in mode_str:
        return "merge_break"
    if "alt_hard_climb" in mode_str:
        return "core:alt_hard_climb"
    if "alt_no_dive" in mode_str:
        return "core:alt_no_dive"
    if mode_str == "":
        return "(not bfm_v1 / no mode)"
    return "core:pursuit(no guard)"


def classify_segment_end(mode_after: str) -> str:
    """Buckets ``segment_end_mode_after`` into mutually-exclusive categories
    that partition every merge_break segment (see docs/diagnosis-0929b-
    safety.md §2.2 "段落如何結束"). Purely descriptive string classification,
    no judgement about whether the transition is desirable."""
    if mode_after == "(round ended)":
        return "round_end"
    if mode_after.startswith("safety:"):
        return "safety_takeover"
    has_alt = ("alt_no_dive" in mode_after) or ("alt_hard_climb" in mode_after)
    if mode_after.startswith("fine"):
        return "fine_extend_with_alt_guard" if has_alt else "fine_extend"
    if mode_after.startswith("coarse"):
        return "coarse_extend_with_alt_guard" if has_alt else "coarse_extend"
    return "other"


def find_descent_crossing(alt_m: np.ndarray, entry_idx: int, thr: float) -> int:
    """Earliest index j<=entry_idx s.t. alt_m[j..entry_idx] are all < thr --
    i.e. the start of the contiguous below-``thr`` stretch that contains
    ``entry_idx``. entry_idx must already satisfy alt_m[entry_idx] < thr."""
    j = entry_idx
    while j - 1 >= 0 and alt_m[j - 1] < thr:
        j -= 1
    return j


def compress_modes(t: np.ndarray, modes: np.ndarray, anchor_t: float) -> List[Dict]:
    if len(modes) == 0:
        return []
    segs = []
    start = 0
    n = len(modes)
    for i in range(1, n + 1):
        if i == n or modes[i] != modes[start]:
            segs.append(
                {
                    "t_start_s": round(float(t[start] - anchor_t), 3),
                    "t_end_s": round(float(t[i - 1] - anchor_t), 3),
                    "mode": str(modes[start]),
                }
            )
            start = i
    return segs


def fmt_rle(segs: Sequence[Dict]) -> str:
    return " | ".join(f"[{s['t_start_s']:+.2f},{s['t_end_s']:+.2f}]{s['mode']}" for s in segs)


def obs_vec(row: pd.Series, side: str) -> np.ndarray:
    return np.array([float(row[f"{side}_{k}"]) for k in OBS_ICD_KEY_NAMES], dtype=np.float64)


@dataclass
class RoundKey:
    group: str
    opponent_dir: str
    round_idx: int
    csv_path: Path
    json_path: Path
    acmi_path: Path
    sides_0929b: List[str]


def enumerate_rounds() -> List[RoundKey]:
    out: List[RoundKey] = []
    missing_dirs = []
    for cdir in CANDIDATE_DIRS:
        cpath = Path(cdir)
        if not cpath.is_dir():
            missing_dirs.append(cdir)
            continue
        group = cpath.parent.name  # e.g. eg-gl3-s0-2026-09-29
        for opp_dir in sorted(p for p in cpath.iterdir() if p.is_dir()):
            sides = ["a", "b"] if opp_dir.name.startswith("self_") else ["a"]
            for csvf in sorted(opp_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1])):
                ridx = int(csvf.stem.split("_")[1])
                out.append(
                    RoundKey(
                        group=group,
                        opponent_dir=opp_dir.name,
                        round_idx=ridx,
                        csv_path=csvf,
                        json_path=csvf.with_suffix(".json"),
                        acmi_path=csvf.with_suffix(".acmi"),
                        sides_0929b=sides,
                    )
                )
    if missing_dirs:
        print(f"WARNING: {len(missing_dirs)} candidate dirs missing: {missing_dirs}", file=sys.stderr)
    return out


def round_tag(rk: RoundKey) -> str:
    return f"{rk.group}/{rk.opponent_dir}/round_{rk.round_idx}"


def analyze_round(
    rk: RoundKey,
    bfm_cfg: BfmV1Config,
    events600: List[Dict],
    events1000_only: List[Dict],
    crossings: List[Dict],
    mb_segments: List[Dict],
) -> Dict:
    """Loads one round CSV once, appends findings into the shared lists.
    Returns a small per-round summary dict for the manifest."""
    df = pd.read_csv(rk.csv_path, low_memory=False)
    result = json.loads(rk.json_path.read_text(encoding="utf-8")) if rk.json_path.exists() else {}
    t = df["t"].to_numpy(dtype=float)
    n = len(df)
    n_events600 = 0
    n_events1000_only = 0
    n_mb_segments = 0

    for side in rk.sides_0929b:
        other = "b" if side == "a" else "a"
        alt_ft = df[f"{side}_own_alt_ft"].to_numpy(dtype=float)
        alt_m = alt_ft * FT2M
        mode = df[f"mode_{side}"].astype(str).to_numpy()
        roll = df[f"{side}_own_roll_deg"].to_numpy(dtype=float)
        pitch = df[f"{side}_own_pitch_deg"].to_numpy(dtype=float)
        vd_mps = df[f"{side}_own_vd_fps"].to_numpy(dtype=float) * FT2M  # positive down
        vc_kt = df[f"{side}_own_vc_fps"].to_numpy(dtype=float) * KT_PER_FPS
        distance_m = df["distance_m"].to_numpy(dtype=float)

        ground_segs = find_runs(np.array(["safety:ground" in m for m in mode]))

        segs600 = find_runs(alt_m < FLOOR_M)
        segs1000 = find_runs(alt_m < L1000_M)

        # map each 600 segment to its containing 1000 segment (for the
        # "1000-only" table, i.e. 1000 segments that never reach 600).
        covers_600 = set()
        for (i0, i1) in segs600:
            for j, (k0, k1) in enumerate(segs1000):
                if k0 <= i0 and i1 <= k1:
                    covers_600.add(j)
                    break

        for (i0, i1) in segs600:
            n_events600 += 1
            min_rel = int(np.argmin(alt_m[i0 : i1 + 1]))
            min_idx = i0 + min_rel
            min_alt = float(alt_m[min_idx])
            entry_idx = i0

            pre_start_t = t[entry_idx] - 10.0
            pre_mask = (t >= pre_start_t) & (t <= t[entry_idx])
            pre_rle = compress_modes(t[pre_mask], mode[pre_mask], t[entry_idx])

            thr_layers = {}
            for thr in (ALT_NO_DIVE_M, ALT_HARD_CLIMB_M, FLOOR_M):
                cidx = find_descent_crossing(alt_m, entry_idx, thr)
                lyr = layer_of(mode[cidx])
                thr_layers[thr] = lyr
                crossings.append(
                    {
                        "round": round_tag(rk),
                        "group": rk.group,
                        "opponent_dir": rk.opponent_dir,
                        "round_idx": rk.round_idx,
                        "side": side,
                        "event_entry_idx": entry_idx,
                        "threshold_m": thr,
                        "cross_idx": cidx,
                        "cross_t_s": round(float(t[cidx]), 3),
                        "alt_m": round(float(alt_m[cidx]), 1),
                        "descent_rate_mps": round(float(vd_mps[cidx]), 2),
                        "pitch_deg": round(float(pitch[cidx]), 2),
                        "vc_kt": round(float(vc_kt[cidx]), 1),
                        "mode": mode[cidx],
                        "layer": lyr,
                    }
                )

            # merge_break bypass vs guard-triggered-too-late classification
            # (purely from the logged mode string at each crossing -- no
            # judgement about what should change).
            if any(v == "merge_break" for v in thr_layers.values()):
                category = "merge_break bypass (core alt guards skipped)"
            elif any(v in ("core:alt_hard_climb", "core:alt_no_dive") for v in thr_layers.values()):
                category = "core guard triggered before floor"
            elif any(v == "safety:ground" for v in thr_layers.values()):
                category = "safety:ground already active at 1800 m crossing"
            else:
                category = "no guard/merge_break tag at any crossing (other)"

            # safety:ground onset covering the segment (search overlap with
            # [entry_idx, min_idx], else nearest ground stretch ending at or
            # after entry_idx).
            covering = None
            for (gs, ge) in ground_segs:
                if ge >= entry_idx and gs <= min_idx:
                    covering = (gs, ge)
                    break
            if covering is None:
                for (gs, ge) in ground_segs:
                    if gs >= entry_idx:
                        covering = (gs, ge)
                        break
            if covering is not None:
                gs, _ge = covering
                onset_t = float(t[gs])
                onset_alt = float(alt_m[gs])
                takeover_to_min_s = round(float(t[min_idx] - onset_t), 3)
                takeover_alt_loss_m = round(onset_alt - min_alt, 1)
            else:
                takeover_to_min_s = None
                takeover_alt_loss_m = None

            end_reason = result.get("reason", "")
            end_winner = result.get("winner", "")
            collision_round = end_reason == "collision"
            reaches_last_tick = i1 >= n - 1

            events600.append(
                {
                    "round": round_tag(rk),
                    "group": rk.group,
                    "opponent_dir": rk.opponent_dir,
                    "round_idx": rk.round_idx,
                    "side": side,
                    "entry_idx": entry_idx,
                    "entry_t_s": round(float(t[entry_idx]), 3),
                    "min_idx": min_idx,
                    "min_t_s": round(float(t[min_idx]), 3),
                    "min_alt_m": round(min_alt, 1),
                    "exit_idx": i1,
                    "exit_t_s": round(float(t[i1]), 3),
                    "duration_s": round(float(t[i1] - t[entry_idx]), 3),
                    "reaches_round_end": reaches_last_tick,
                    "round_reason": end_reason,
                    "round_winner": end_winner,
                    "layer_at_1800m": thr_layers[ALT_NO_DIVE_M],
                    "layer_at_1500m": thr_layers[ALT_HARD_CLIMB_M],
                    "layer_at_600m": thr_layers[FLOOR_M],
                    "category": category,
                    "ground_takeover_to_min_s": takeover_to_min_s,
                    "ground_takeover_alt_loss_m": takeover_alt_loss_m,
                    "pre10s_mode_rle": fmt_rle(pre_rle),
                }
            )

        for j, (k0, k1) in enumerate(segs1000):
            if j in covers_600:
                continue
            n_events1000_only += 1
            min_rel = int(np.argmin(alt_m[k0 : k1 + 1]))
            min_idx = k0 + min_rel
            events1000_only.append(
                {
                    "round": round_tag(rk),
                    "group": rk.group,
                    "opponent_dir": rk.opponent_dir,
                    "round_idx": rk.round_idx,
                    "side": side,
                    "entry_idx": k0,
                    "entry_t_s": round(float(t[k0]), 3),
                    "min_alt_m": round(float(alt_m[min_idx]), 1),
                    "min_t_s": round(float(t[min_idx]), 3),
                    "exit_t_s": round(float(t[k1]), 3),
                    "duration_s": round(float(t[k1] - t[k0]), 3),
                    "entry_mode": mode[k0],
                    "entry_layer": layer_of(mode[k0]),
                    "min_layer": layer_of(mode[min_idx]),
                }
            )

        # --- Q2: merge_break segments ---
        merge_segs = find_runs(np.array(["merge_break" in m for m in mode]))
        for (i0, i1) in merge_segs:
            n_mb_segments += 1
            row0 = df.iloc[i0]
            obs0 = obs_vec(row0, side)
            g0 = compute_geometry(obs0, bfm_cfg, core=None)
            break_side = -1.0 if abs(g0.break_side_signed) < 2.0 else (1.0 if g0.break_side_signed > 0 else -1.0)
            target_roll_deg = -80.0 * break_side
            entry_roll_deg = float(obs0[3])
            entry_pitch_deg = float(obs0[4])
            entry_yaw_deg = float(obs0[5])
            roll_err_signed = wrap_deg(target_roll_deg - entry_roll_deg)
            roll_err_abs = abs(roll_err_signed)

            other_roll = float(row0[f"{other}_own_roll_deg"])
            other_pitch = float(row0[f"{other}_own_pitch_deg"])
            other_yaw = float(row0[f"{other}_own_yaw_deg"])

            seg_roll = roll[i0 : i1 + 1]
            diffs = np.array([abs(wrap_deg(target_roll_deg - r)) for r in seg_roll])
            idx_lt45 = np.where(diffs < 45.0)[0]
            idx_lt15 = np.where(diffs < 15.0)[0]
            t_to_45 = round(float(t[i0 + idx_lt45[0]] - t[i0]), 3) if len(idx_lt45) else None
            t_to_15 = round(float(t[i0 + idx_lt15[0]] - t[i0]), 3) if len(idx_lt15) else None

            seg_dist = distance_m[i0 : i1 + 1]
            min_dist_seg = float(np.min(seg_dist))
            min_dist_idx = i0 + int(np.argmin(seg_dist))

            end_reason = result.get("reason", "")
            collision_round = end_reason == "collision"
            reaches_last_tick = i1 >= n - 1
            collision_in_segment = collision_round and reaches_last_tick
            end_mode_after = mode[i1 + 1] if i1 + 1 < n else "(round ended)"

            bin_label = None
            for (lo, hi) in BANK_ERROR_BINS:
                if lo <= roll_err_abs < hi:
                    bin_label = f"[{lo:g},{hi if hi<180 else 180:g})"
                    break

            mb_segments.append(
                {
                    "round": round_tag(rk),
                    "group": rk.group,
                    "opponent_dir": rk.opponent_dir,
                    "round_idx": rk.round_idx,
                    "side": side,
                    "entry_idx": i0,
                    "entry_t_s": round(float(t[i0]), 3),
                    "exit_idx": i1,
                    "exit_t_s": round(float(t[i1]), 3),
                    "duration_s": round(float(t[i1] - t[i0]), 3),
                    "entry_roll_deg": round(entry_roll_deg, 2),
                    "entry_pitch_deg": round(entry_pitch_deg, 2),
                    "entry_yaw_deg": round(entry_yaw_deg, 2),
                    "target_bank_deg": target_roll_deg,
                    "bank_error_deg": round(roll_err_abs, 2),
                    "bank_error_bin": bin_label,
                    "distance_m_entry": round(float(distance_m[i0]), 1),
                    "time_to_cpa_s": round(float(g0.time_to_cpa_s), 3),
                    "predicted_miss_m": round(float(g0.predicted_miss_m), 2),
                    "break_side_signed_m": round(float(g0.break_side_signed), 2),
                    "other_side_roll_deg": round(other_roll, 2),
                    "other_side_pitch_deg": round(other_pitch, 2),
                    "other_side_yaw_deg": round(other_yaw, 2),
                    "min_distance_in_segment_m": round(min_dist_seg, 2),
                    "min_distance_idx": min_dist_idx,
                    "min_distance_t_s": round(float(t[min_dist_idx]), 3),
                    "time_to_bank_lt45_s": t_to_45,
                    "time_to_bank_lt15_s": t_to_15,
                    "segment_end_mode_after": end_mode_after,
                    "round_end_reason": end_reason,
                    "round_ends_in_segment": reaches_last_tick,
                    "collision_in_segment": collision_in_segment,
                }
            )

    return {
        "round": round_tag(rk),
        "sides_0929b": ",".join(rk.sides_0929b),
        "n_rows": n,
        "round_reason": result.get("reason", ""),
        "round_winner": result.get("winner", ""),
        "n_events600": n_events600,
        "n_events1000_only": n_events1000_only,
        "n_mb_segments": n_mb_segments,
    }


def export_collision_last3s(rounds: List[RoundKey], out_dir: Path) -> List[Dict]:
    """For every round whose json reason == 'collision', dump the last 3 s
    (180 ticks @ 60 Hz) of both sides' key columns to its own CSV, and
    return a summary row per collision round."""
    out_rows = []
    coll_dir = out_dir / "collision_last3s"
    for rk in rounds:
        if not rk.json_path.exists():
            continue
        result = json.loads(rk.json_path.read_text(encoding="utf-8"))
        if result.get("reason") != "collision":
            continue
        df = pd.read_csv(rk.csv_path, low_memory=False)
        n = len(df)
        window = df.iloc[max(0, n - 180) :].copy()
        cols = [
            "tick", "t", "mode_a", "mode_b", "distance_m", "ta_a_deg", "ta_b_deg",
            "a_own_alt_ft", "b_own_alt_ft", "a_own_roll_deg", "b_own_roll_deg",
            "a_own_pitch_deg", "b_own_pitch_deg", "a_own_yaw_deg", "b_own_yaw_deg",
            "a_own_vc_fps", "b_own_vc_fps",
        ]
        coll_dir.mkdir(parents=True, exist_ok=True)
        out_csv = coll_dir / f"{rk.group}__{rk.opponent_dir}__round_{rk.round_idx}_last3s.csv"
        window[cols].to_csv(out_csv, index=False)
        last = df.iloc[-1]
        out_rows.append(
            {
                "round": round_tag(rk),
                "group": rk.group,
                "opponent_dir": rk.opponent_dir,
                "round_idx": rk.round_idx,
                "winner": result.get("winner", ""),
                "round_time_s": round(float(result.get("round_time_s", float("nan"))), 3),
                "final_distance_m": round(float(last["distance_m"]), 2),
                "final_a_alt_ft": round(float(last["a_own_alt_ft"]), 1),
                "final_b_alt_ft": round(float(last["b_own_alt_ft"]), 1),
                "last3s_csv": str(out_csv),
                "acmi": str(rk.acmi_path) if rk.acmi_path.exists() else "",
            }
        )
    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/diagnosis-0929b-safety-2026-09-30")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bfm_cfg, safety_cfg = build_0929b_config()
    print(
        f"V1_BASE_0929b: alt_no_dive_m={bfm_cfg.alt_no_dive_m} alt_hard_climb_m={bfm_cfg.alt_hard_climb_m} "
        f"merge_break_warning_s={bfm_cfg.merge_break_warning_s} "
        f"merge_break_safety_radius_m={bfm_cfg.merge_break_safety_radius_m} "
        f"merge_break_v1={bfm_cfg.merge_break_v1} floor_m={safety_cfg.floor_m} g_soft={safety_cfg.g_soft}"
    )

    rounds_all = enumerate_rounds()
    print(f"enumerated {len(rounds_all)} rounds across {len(CANDIDATE_DIRS)} candidate dirs")

    # --- exact-duplicate-round dedup ----------------------------------------
    # Some cells were re-run under two different eval-gate batches with the
    # same seed against the same opponent, producing byte-identical
    # round_*.csv files (confirmed via sha256; see docs/diagnosis-0929b-
    # safety.md §0). Dedup is scoped to "same opponent_dir" only (opponent +
    # distance, e.g. bfm_v0_3000ft), so a hash match across different
    # conditions is kept, not dropped. Rounds are visited in CANDIDATE_DIRS
    # order (gl3-s0..s5, rob-opp-s0..s2, gl3-others-s0..s1, ...), so for
    # bfm_v0 the first-seen copies are runs/eg-rob-opp-s{0,1,2} (all 90
    # rounds kept) and the later runs/eg-gl3-others-s{0,1} bfm_v0 rounds are
    # dropped as duplicates (60 rounds excluded).
    seen_round_hashes: Dict[str, Dict[str, str]] = {}
    dedup_excluded: List[Dict] = []
    rounds: List[RoundKey] = []
    for rk in rounds_all:
        csv_hash = hashlib.sha256(rk.csv_path.read_bytes()).hexdigest()
        bucket = seen_round_hashes.setdefault(rk.opponent_dir, {})
        dup_of = bucket.get(csv_hash)
        if dup_of is not None:
            dedup_excluded.append({
                "excluded_round": round_tag(rk), "csv_path": str(rk.csv_path),
                "opponent_dir": rk.opponent_dir, "duplicate_of": dup_of, "sha256": csv_hash,
            })
            continue
        bucket[csv_hash] = round_tag(rk)
        rounds.append(rk)
    print(f"dedup: {len(dedup_excluded)} rounds excluded as exact-duplicate reruns "
          f"(sha256 match within same opponent_dir); {len(rounds)} rounds kept for analysis")
    pd.DataFrame(dedup_excluded).to_csv(out_dir / "dedup_excluded_rounds.csv", index=False)

    manifest: List[Dict] = []
    events600: List[Dict] = []
    events1000_only: List[Dict] = []
    crossings: List[Dict] = []
    mb_segments: List[Dict] = []

    for i, rk in enumerate(rounds):
        summary = analyze_round(rk, bfm_cfg, events600, events1000_only, crossings, mb_segments)
        manifest.append(summary)
        if (i + 1) % 100 == 0:
            print(f"  ...{i + 1}/{len(rounds)} rounds")

    collisions = export_collision_last3s(rounds, out_dir)

    pd.DataFrame(manifest).to_csv(out_dir / "rounds_manifest.csv", index=False)
    pd.DataFrame(events600).to_csv(out_dir / "low_alt_600_events.csv", index=False)
    pd.DataFrame(events1000_only).to_csv(out_dir / "low_alt_1000_only_events.csv", index=False)
    pd.DataFrame(crossings).to_csv(out_dir / "low_alt_threshold_crossings.csv", index=False)
    pd.DataFrame(mb_segments).to_csv(out_dir / "merge_break_segments.csv", index=False)
    pd.DataFrame(collisions).to_csv(out_dir / "collision_rounds.csv", index=False)

    # bank-error-bin aggregate table
    mb_df = pd.DataFrame(mb_segments)
    bin_rows = []
    if len(mb_df):
        for (lo, hi) in BANK_ERROR_BINS:
            label = f"[{lo:g},{hi if hi < 180 else 180:g})"
            sub = mb_df[mb_df["bank_error_bin"] == label]
            bin_rows.append(
                {
                    "bank_error_bin_deg": label,
                    "n_segments": len(sub),
                    "mean_min_distance_m": round(float(sub["min_distance_in_segment_m"].mean()), 2) if len(sub) else None,
                    "median_min_distance_m": round(float(sub["min_distance_in_segment_m"].median()), 2) if len(sub) else None,
                    "min_min_distance_m": round(float(sub["min_distance_in_segment_m"].min()), 2) if len(sub) else None,
                    "n_collision_in_segment": int(sub["collision_in_segment"].sum()) if len(sub) else 0,
                    "collision_rate": round(float(sub["collision_in_segment"].mean()), 4) if len(sub) else None,
                    "mean_time_to_bank_lt45_s": round(float(sub["time_to_bank_lt45_s"].dropna().mean()), 3) if sub["time_to_bank_lt45_s"].notna().any() else None,
                    "mean_time_to_bank_lt15_s": round(float(sub["time_to_bank_lt15_s"].dropna().mean()), 3) if sub["time_to_bank_lt15_s"].notna().any() else None,
                }
            )
    pd.DataFrame(bin_rows).to_csv(out_dir / "merge_break_bank_error_bins.csv", index=False)

    # segment-end breakdown: mutually-exclusive categories that partition
    # every merge_break segment (see classify_segment_end docstring / docs
    # §2.2 "段落如何結束"). Written separately from the raw
    # segment_end_mode_after value_counts so the categories always sum to
    # n_merge_break_segments.
    end_breakdown_rows = []
    if len(mb_df):
        end_cat = mb_df["segment_end_mode_after"].map(classify_segment_end)
        for cat, n in end_cat.value_counts().items():
            end_breakdown_rows.append({
                "end_category": cat, "n_segments": int(n),
                "example_mode_after_values": sorted(
                    mb_df.loc[end_cat == cat, "segment_end_mode_after"].unique().tolist()),
            })
    end_breakdown_df = pd.DataFrame(end_breakdown_rows)
    end_breakdown_df.to_csv(out_dir / "merge_break_segment_end_breakdown.csv", index=False)

    # top-level counts summary
    ev_df = pd.DataFrame(events600)
    summary = {
        "n_rounds_scanned_before_dedup": len(rounds_all),
        "n_rounds_excluded_as_duplicate": len(dedup_excluded),
        "dedup_excluded_rounds_csv": "dedup_excluded_rounds.csv",
        "n_rounds_scanned": len(rounds),
        "n_candidate_dirs": len(CANDIDATE_DIRS),
        "candidate_dirs": CANDIDATE_DIRS,
        "n_low_alt_600_events": len(events600),
        "n_low_alt_1000_only_events": len(events1000_only),
        "n_merge_break_segments": len(mb_segments),
        "n_collision_rounds": len(collisions),
        "events600_by_category": (ev_df["category"].value_counts().to_dict() if len(ev_df) else {}),
        "events600_by_group": (ev_df["group"].value_counts().to_dict() if len(ev_df) else {}),
        "merge_break_segment_end_breakdown": {r["end_category"]: r["n_segments"] for r in end_breakdown_rows},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote tables to {out_dir}")


if __name__ == "__main__":
    main()
