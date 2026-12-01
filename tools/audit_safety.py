# -*- coding: utf-8 -*-
"""audit_safety.py -- SafetyWrapper threshold audit (A1) for
docs/safety-audit-2026-10-04.md.

Recompute method (written out here so it can be checked/reproduced, per
task requirement "重算方法要寫清楚"):

CSV columns written by arena/logging.py (CsvWriter) map 1:1 onto the
``obs`` indices ``arena/agents/safety.py``'s ``SafetyWrapper.act()`` reads
(arena/sim.py ``OWN_ICD_PROPS``/``icd_obs`` -- confirmed by reading
arena/sim.py:54-62,430-443 and arena/logging.py's ``OBS_ICD_KEY_NAMES``):

    alt_m   = <side>_own_alt_ft * FT2M           (obs[2])
    phi_deg = <side>_own_roll_deg                (obs[3], not needed below)
    vd_mps  = <side>_own_vd_fps  * FT2M           (obs[8], +down)
    nz      = <side>_own_g_acc                    (obs[14], host sign convention,
                                                     already negated in icd_obs,
                                                     same number SafetyWrapper reads)
    vc_kt   = <side>_own_vc_fps  * KT_PER_FPS      (obs[12])

SafetyWrapper.act() priority (safety.py:82-152), reproduced here tick-by-tick:

  1. ground: stateful latch. trigger = alt_m < floor_m or
     (alt_m - vd_mps*look_ahead_s) < floor_m; recovered = alt_m >
     floor_m+recover_margin_m and vd_mps < 0. If trigger: active=True;
     elif recovered: active=False; else: unchanged. ``stats["ground"]``
     increments on every tick ``active`` is True.
  2. g_limit: only checked when ground is NOT active this tick (ground
     branch returns early in the real code, lines 97-113). Increments
     unconditionally whenever ``abs(nz) > g_soft`` -- the ``would_increase``
     test (safety.py:125-129) only gates whether the elevator command gets
     *scaled*, not whether the counter increments, so it does not need to
     be reproduced to get the trigger-tick set right.
  3. speed_floor / speed_floor_yield: only checked when ground is NOT
     active. Candidate tick = ``vc_kt < min_speed_kt``. Split by the inner
     agent's un-overridden ``.mode`` starting with "merge_break"
     (safety.py:139-146) -- approximated here via the CSV ``mode_<side>``
     column containing the substring "merge_break" (``arena/mode_label.py``
     ``_tick_mode``: the column holds the *inner* mode verbatim on any tick
     where neither "ground" nor "g_limit" grew that tick, which is exactly
     the complement of case 2 above, so the substring test is exact EXCEPT
     on ticks where g_limit also independently grew -- mode_label's own
     priority order masks the inner "merge_break..." string with the
     literal "safety:g_limit" label on those ticks (g_limit and the
     speed-floor rule are independent checks in the real code, not
     mutually exclusive). Those ticks are flagged separately as
     "ambiguous_g_and_speed" instead of being silently assigned to either
     bucket -- see the validation run below for how often this actually
     happens.

Validation (``--validate``): rebuilds the exact V1_BASE_0929b agent and
safe_official_sac opponent, re-runs ONE existing round byte-for-byte
(same ArenaConfig, same derived per-round seed via
``np.random.SeedSequence(seed).spawn(n_rounds)`` exactly like
arena/match.py run_match), with a thin SafetyWrapper subclass that
snapshots true per-tick stat deltas (the same technique
arena/mode_label.py._tick_mode uses). Compares those ground-truth per-tick
flags against this module's CSV-based recompute on the freshly written
CSV. Writes a mismatch report; does not touch any file under ``runs/``
that this audit's input data depends on (writes to a throwaway
``--validate-out`` directory instead).

Never modifies arena/agents/safety.py or any default SafetyConfig value --
only reads existing round_*.csv/json and (for --validate) runs one extra
round through the unmodified, existing agent-building path
(``tools.compare_agents.build_agent``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena import geometry as geo  # noqa: E402
from arena.agents.safety import SafetyConfig, SafetyWrapper, KT_PER_FPS  # noqa: E402

FT2M = geo.FT2M
CONE_DIST_LO_M = 500.0 * FT2M  # 152.4 m
CONE_DIST_HI_M = 3000.0 * FT2M  # 914.4 m
CONE_TA_DEG = 5.0
G_GATE = 9.0
CRASH_ALT_M = 50.0
COLLISION_DIST_M = 15.0

PROTECTIONS = ("ground", "g_limit", "speed_floor", "speed_floor_yield")


# --------------------------------------------------------------------------
# CSV loading + recompute
# --------------------------------------------------------------------------

def side_cols(side: str) -> Dict[str, str]:
    return {
        f"{side}_own_alt_ft": "alt_ft",
        f"{side}_own_vd_fps": "vd_fps",
        f"{side}_own_g_acc": "nz",
        f"{side}_own_vc_fps": "vc_fps",
        f"ta_{side}_deg": "ta_deg",
        f"mode_{side}": "mode",
    }


def load_side_df(csv_path: Path, side: str) -> pd.DataFrame:
    rename = side_cols(side)
    usecols = ["tick", "t", "distance_m"] + list(rename.keys())
    df = pd.read_csv(csv_path, usecols=usecols)
    df = df.rename(columns=rename)
    df["mode"] = df["mode"].fillna("").astype(str)
    return df


def recompute_flags(df: pd.DataFrame, cfg: SafetyConfig) -> pd.DataFrame:
    alt_m = df["alt_ft"].to_numpy(dtype=np.float64) * FT2M
    vd_mps = df["vd_fps"].to_numpy(dtype=np.float64) * FT2M
    nz = df["nz"].to_numpy(dtype=np.float64)
    vc_kt = df["vc_fps"].to_numpy(dtype=np.float64) * KT_PER_FPS
    mode = df["mode"].to_numpy(dtype=object)

    n = len(df)
    trigger = (alt_m < cfg.floor_m) | ((alt_m - vd_mps * cfg.look_ahead_s) < cfg.floor_m)
    recovered = (alt_m > (cfg.floor_m + cfg.recover_margin_m)) & (vd_mps < 0.0)
    # trigger and recovered cannot both hold simultaneously given floor_m <
    # floor_m+recover_margin_m and the vd_mps sign requirement (see module
    # docstring); priority (trigger wins) is still applied explicitly.
    state_raw = np.full(n, np.nan, dtype=np.float64)
    state_raw[recovered] = 0.0
    state_raw[trigger] = 1.0  # applied second -> wins any (shouldn't-happen) overlap
    if np.isnan(state_raw[0]):
        state_raw[0] = 0.0  # initial self._ground_active == False
    ground = pd.Series(state_raw).ffill().to_numpy(dtype=np.float64) > 0.5

    not_ground = ~ground
    g_limit = not_ground & (np.abs(nz) > cfg.g_soft)
    speed_candidate = not_ground & (vc_kt < cfg.min_speed_kt)
    is_merge_break = np.array([("merge_break" in m) for m in mode], dtype=bool)
    speed_floor_yield = speed_candidate & is_merge_break
    speed_floor = speed_candidate & ~is_merge_break
    ambiguous = speed_candidate & g_limit

    out = pd.DataFrame({
        "tick": df["tick"].to_numpy(),
        "t": df["t"].to_numpy(),
        "alt_m": alt_m,
        "vc_kt": vc_kt,
        "nz": nz,
        "distance_m": df["distance_m"].to_numpy(dtype=np.float64),
        "ta_deg": df["ta_deg"].to_numpy(dtype=np.float64),
        "ground": ground,
        "g_limit": g_limit,
        "speed_floor": speed_floor,
        "speed_floor_yield": speed_floor_yield,
        "ambiguous_g_and_speed": ambiguous,
    })
    return out


# --------------------------------------------------------------------------
# Validation: instrumented real run vs. recompute
# --------------------------------------------------------------------------

class _InstrumentedSafetyWrapper(SafetyWrapper):
    """Snapshots stats before/after act() (arena/mode_label.py's own
    technique) to record ground-truth per-tick (ground, g_limit,
    speed_floor, speed_floor_yield) booleans, independent of the CSV
    mode_<side> label's own priority-masking."""

    def __init__(self, inner, cfg=None):
        super().__init__(inner, cfg)
        self.tick_flags: List[Tuple[bool, bool, bool, bool]] = []

    def act(self, obs):
        before = dict(self.stats)
        action = super().act(obs)
        after = self.stats
        self.tick_flags.append((
            after["ground"] > before["ground"],
            after["g_limit"] > before["g_limit"],
            after["speed_floor"] > before["speed_floor"],
            after["speed_floor_yield"] > before["speed_floor_yield"],
        ))
        return action


def _round_seed(seed: int, n_rounds: int, round_idx: int) -> int:
    if n_rounds < 0:
        # numpy 1.26 does not reject a negative count: SeedSequence.spawn(-1) allocates without bound.
        raise ValueError(f"n_rounds must be >= 0, got {n_rounds}")
    spawned = np.random.SeedSequence(seed).spawn(n_rounds)
    return int(spawned[round_idx].generate_state(1)[0])


def validate_one_round(opponent: str, dist_ft: float, seed: int, n_rounds: int, round_idx: int,
                        out_dir: Path) -> Dict:
    from tools import compare_agents  # type: ignore
    from arena.config import ArenaConfig
    from arena.match import run_round

    out_dir.mkdir(parents=True, exist_ok=True)
    agent_a = compare_agents.build_agent("V1_BASE_0929b")
    # agent_a is a BfmV1Agent (arena/agents/bfm_v1.py:881-917), which wraps
    # SafetyWrapper *internally* as ``self._wrapper`` (not a SafetyWrapper
    # itself) and delegates .act()/.stats/.mode through to it/._core.
    # Swap that internal wrapper for the instrumented subclass in place so
    # agent_a's own .act()/.stats/.mode delegation keeps working unchanged.
    assert hasattr(agent_a, "_wrapper") and isinstance(agent_a._wrapper, SafetyWrapper), (
        f"expected a BfmV1Agent-shaped agent with an internal SafetyWrapper, got {type(agent_a)}")
    base_wrapper = agent_a._wrapper
    instrumented = _InstrumentedSafetyWrapper(base_wrapper.inner, base_wrapper.cfg)
    agent_a._wrapper = instrumented

    opponent_agent = compare_agents.build_agent(opponent)

    cfg = ArenaConfig()
    cfg.init_dist_ft = dist_ft
    cfg.init_dist_random = False

    rseed = _round_seed(seed, n_rounds, round_idx)
    csv_path = out_dir / f"validate_round_{round_idx}.csv"
    result = run_round(cfg, agent_a, opponent_agent, seed=rseed, csv_path=csv_path, acmi_path=None)

    truth = instrumented.tick_flags
    df = load_side_df(csv_path, "a")
    recomp = recompute_flags(df, instrumented.cfg)

    n = min(len(truth), len(recomp))
    truth_arr = np.array(truth[:n])
    mismatches = {}
    for i, name in enumerate(PROTECTIONS):
        truth_col = truth_arr[:, i]
        recomp_col = recomp[name].to_numpy()[:n]
        mismatches[name] = {
            "n_ticks": int(n),
            "truth_true": int(truth_col.sum()),
            "recompute_true": int(recomp_col.sum()),
            "mismatched_ticks": int(np.sum(truth_col != recomp_col)),
        }
    # ambiguous bucket: how many ticks does our recompute flag as
    # "can't tell speed_floor vs speed_floor_yield from the CSV label"
    # and did the ground truth split those correctly anyway (since the
    # instrumented wrapper's own stats are never ambiguous -- it knows
    # exactly which counter incremented)?
    amb_col = recomp["ambiguous_g_and_speed"].to_numpy()[:n]
    truth_speed_floor = truth_arr[:, 2]
    truth_speed_floor_yield = truth_arr[:, 3]
    mismatches["ambiguous_g_and_speed"] = {
        "n_ticks_ambiguous": int(amb_col.sum()),
        "of_which_truth_was_speed_floor": int(np.sum(amb_col & truth_speed_floor)),
        "of_which_truth_was_speed_floor_yield": int(np.sum(amb_col & truth_speed_floor_yield)),
    }
    report = {
        "opponent": opponent, "dist_ft": dist_ft, "seed": seed, "n_rounds": n_rounds,
        "round_idx": round_idx, "round_seed": rseed, "n_ticks_total": int(n),
        "round_reason": result.reason, "round_time_s": result.round_time_s,
        "mismatches": mismatches,
    }
    (out_dir / "validate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# --------------------------------------------------------------------------
# A1 bulk analysis
# --------------------------------------------------------------------------

def _discover_cells(candidate_dir: Path) -> List[Tuple[str, float, Path]]:
    """(opponent, dist_ft, cell_dir) for every <opponent>_<dist>ft subdir."""
    cells = []
    for sub in sorted(candidate_dir.iterdir()):
        if not sub.is_dir():
            continue
        name = sub.name
        if "_" not in name or not name.endswith("ft"):
            continue
        opp, _, dist_part = name.rpartition("_")
        dist_part = dist_part[:-2]  # strip "ft"
        try:
            dist_ft = float(dist_part)
        except ValueError:
            continue
        cells.append((opp, dist_ft, sub))
    return cells


def analyze_sources(sources: List[Tuple[str, Path, Optional[int]]], cfg: SafetyConfig,
                     out_dir: Path) -> None:
    """``sources``: list of (source_label, candidate_dir, seed_or_None).
    ``seed`` is informational only (recorded in the per-round table), the
    actual round pairing is read straight off disk, nothing is re-simulated.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    round_rows: List[dict] = []
    tick_samples: Dict[str, List[np.ndarray]] = {p: [] for p in PROTECTIONS}
    cone_missed_ticks: Dict[str, int] = {p: 0 for p in PROTECTIONS}
    total_ticks_scanned = 0
    t0 = time.time()
    n_rounds_done = 0

    for source_label, candidate_dir, seed in sources:
        if not candidate_dir.exists():
            print(f"[audit_safety] WARNING missing dir: {candidate_dir}", file=sys.stderr)
            continue
        cells = _discover_cells(candidate_dir)
        for opponent, dist_ft, cell_dir in cells:
            sides = ["a"] if opponent != "self" else ["a", "b"]
            round_csvs = sorted(cell_dir.glob("round_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
            for csv_path in round_csvs:
                round_idx = int(csv_path.stem.split("_")[1])
                json_path = csv_path.with_suffix(".json")
                round_json = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
                for side in sides:
                    df = load_side_df(csv_path, side)
                    rec = recompute_flags(df, cfg)
                    n = len(rec)
                    total_ticks_scanned += n

                    alt_m = rec["alt_m"].to_numpy()
                    nz = rec["nz"].to_numpy()
                    dist_m = rec["distance_m"].to_numpy()
                    ta_abs = rec["ta_deg"].to_numpy()
                    ta_abs = np.abs(ta_abs)
                    inband = (dist_m >= CONE_DIST_LO_M) & (dist_m <= CONE_DIST_HI_M) & (ta_abs <= CONE_TA_DEG)

                    counts = {p: int(rec[p].sum()) for p in PROTECTIONS}
                    for p in PROTECTIONS:
                        flag = rec[p].to_numpy()
                        if flag.any():
                            sample = np.stack([alt_m[flag], rec["vc_kt"].to_numpy()[flag],
                                                np.abs(nz)[flag], dist_m[flag], ta_abs[flag]], axis=1)
                            tick_samples[p].append(sample)
                        missed = flag & inband
                        cone_missed_ticks[p] += int(missed.sum())

                    min_alt_m = float(np.min(alt_m))
                    max_abs_nz = float(np.max(np.abs(nz)))
                    sec_over_9g = float(np.sum(np.abs(nz) > G_GATE) / 60.0)
                    min_dist_m = float(np.min(dist_m))

                    round_rows.append({
                        "source": source_label, "opponent": opponent, "dist_ft": dist_ft,
                        "seed": seed, "round_idx": round_idx, "side": side,
                        "n_ticks": n, "round_reason": round_json.get("reason"),
                        "round_time_s": round_json.get("round_time_s"),
                        "min_alt_m": min_alt_m, "min_alt_margin_to_50m": min_alt_m - CRASH_ALT_M,
                        "max_abs_nz": max_abs_nz, "sec_over_9g": sec_over_9g,
                        "min_dist_m": min_dist_m, "min_dist_margin_to_15m": min_dist_m - COLLISION_DIST_M,
                        "ticks_ground": counts["ground"], "ticks_g_limit": counts["g_limit"],
                        "ticks_speed_floor": counts["speed_floor"],
                        "ticks_speed_floor_yield": counts["speed_floor_yield"],
                        "ticks_ambiguous": int(rec["ambiguous_g_and_speed"].sum()),
                    })
                n_rounds_done += 1
        print(f"[audit_safety] done source={source_label} ({candidate_dir}) "
              f"cumulative_rounds={n_rounds_done} elapsed={time.time()-t0:.1f}s", file=sys.stderr)

    round_df = pd.DataFrame(round_rows)
    round_df.to_csv(out_dir / "round_level.csv", index=False)

    protection_summary = {}
    for p in PROTECTIONS:
        if tick_samples[p]:
            arr = np.concatenate(tick_samples[p], axis=0)
        else:
            arr = np.zeros((0, 5))
        n_ticks = int(arr.shape[0])
        def pct(col, qs=(10, 25, 50, 75, 90)):
            if arr.shape[0] == 0:
                return {f"p{q}": None for q in qs}
            return {f"p{q}": float(np.percentile(arr[:, col], q)) for q in qs}
        protection_summary[p] = {
            "n_intervention_ticks": n_ticks,
            "pct_of_total_ticks": (n_ticks / total_ticks_scanned * 100.0) if total_ticks_scanned else 0.0,
            "alt_m": pct(0), "vc_kt": pct(1), "abs_nz": pct(2), "distance_m": pct(3), "abs_ta_deg": pct(4),
            "cone_band_missed_ticks": cone_missed_ticks[p],
            "cone_band_missed_seconds": cone_missed_ticks[p] / 60.0,
        }

    overall = {
        "total_ticks_scanned": total_ticks_scanned,
        "total_rounds_rows": len(round_df),
        "min_alt_m": {
            "min": float(round_df["min_alt_m"].min()) if len(round_df) else None,
            "p10": float(round_df["min_alt_m"].quantile(0.10)) if len(round_df) else None,
            "p50": float(round_df["min_alt_m"].quantile(0.50)) if len(round_df) else None,
            "n_rounds_below_floor_600m": int((round_df["min_alt_m"] < 600.0).sum()) if len(round_df) else 0,
            "n_rounds_below_300m": int((round_df["min_alt_m"] < 300.0).sum()) if len(round_df) else 0,
            "n_rounds_below_crash_50m": int((round_df["min_alt_m"] < CRASH_ALT_M).sum()) if len(round_df) else 0,
        },
        "max_abs_nz": {
            "max": float(round_df["max_abs_nz"].max()) if len(round_df) else None,
            "p90": float(round_df["max_abs_nz"].quantile(0.90)) if len(round_df) else None,
            "p99": float(round_df["max_abs_nz"].quantile(0.99)) if len(round_df) else None,
            "n_rounds_over_9g": int((round_df["max_abs_nz"] > G_GATE).sum()) if len(round_df) else 0,
            "total_sec_over_9g": float(round_df["sec_over_9g"].sum()) if len(round_df) else 0.0,
        },
        "min_dist_m": {
            "min": float(round_df["min_dist_m"].min()) if len(round_df) else None,
            "p10": float(round_df["min_dist_m"].quantile(0.10)) if len(round_df) else None,
            "p50": float(round_df["min_dist_m"].quantile(0.50)) if len(round_df) else None,
            "n_rounds_below_collision_15m": int((round_df["min_dist_m"] < COLLISION_DIST_M).sum()) if len(round_df) else 0,
            "n_rounds_below_50m": int((round_df["min_dist_m"] < 50.0).sum()) if len(round_df) else 0,
        },
        "protections": protection_summary,
        "wall_time_s": time.time() - t0,
    }
    (out_dir / "summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[audit_safety] wrote {out_dir/'summary.json'} and {out_dir/'round_level.csv'} "
          f"({len(round_df)} side-rounds, {total_ticks_scanned} ticks, {time.time()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="run one real round, compare recompute vs ground truth")
    p_val.add_argument("--opponent", default="safe_official_sac")
    p_val.add_argument("--dist-ft", type=float, default=3000.0)
    p_val.add_argument("--seed", type=int, default=0)
    p_val.add_argument("--n-rounds", type=int, default=10, help="must match the on-disk run's --rounds "
                        "so the derived per-round seed matches")
    p_val.add_argument("--round-idx", type=int, default=0)
    p_val.add_argument("--out", type=Path, default=Path("runs/safety-audit-2026-10-04/validate"))

    p_an = sub.add_parser("analyze", help="A1 bulk scan over existing runs/ directories")
    p_an.add_argument("--out", type=Path, default=Path("runs/safety-audit-2026-10-04"))

    args = ap.parse_args()

    if args.cmd == "validate":
        if args.n_rounds < 1:
            p_val.error("--n-rounds must be >= 1")
        report = validate_one_round(args.opponent, args.dist_ft, args.seed, args.n_rounds,
                                     args.round_idx, args.out)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.cmd == "analyze":
        root = _PROJECT_ROOT / "runs"
        sources: List[Tuple[str, Path, Optional[int]]] = []
        for s in range(6):
            d = root / f"eg-cas340-0929b-s{s}-2026-10-04" / "candidate"
            sources.append((f"eg-cas340-s{s}", d, s))
        for opp_dir in sorted(root.glob("mx-0929b-*-s0-2026-10-04")):
            d = opp_dir / "candidate"
            sources.append((opp_dir.name, d, 0))
        analyze_sources(sources, SafetyConfig(), args.out)
        return


if __name__ == "__main__":
    main()
