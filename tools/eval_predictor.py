"""tools/eval_predictor.py -- offline evaluation of a user-written opponent
state predictor against already-recorded arena round CSVs
(arena/logging.py's CsvWriter output).

Motivation: this is a pure measurement harness. It never runs a match and
contains no predictor model, guidance law, or control law of its own --
the only predictor logic it ships is tools/predictors/hold_last.py, a
content-free "zero-order hold" baseline used solely as the comparison point
for "relative improvement over hold-last %". The predictor under test is
whatever ``class Predictor`` the user provides via ``--predictor``; this
file never designs, suggests, or fixes one.

See docs/eval-predictor.md for the ``Predictor`` interface contract (what
``update``/``predict`` receive and must return, the NED coordinate
convention, and all the alignment/grouping assumptions below), and for
worked CLI examples.

Usage::

    .venv/Scripts/python.exe tools/eval_predictor.py \\
        --predictor tools/predictors/hold_last.py \\
        --run self-baseline runs/mx-0929b-self-s0-2026-10-04/baseline \\
        --run self-candidate runs/mx-0929b-self-s0-2026-10-04/candidate \\
        --out runs/analysis-predictor-holdlast-2026-10-04

Key design points (see docs/eval-predictor.md for the full rationale):

- **obs fidelity**: the 26-dim vector handed to ``Predictor.update()`` is
  built by selecting exactly the evaluated side's ``{a,b}_<OBS_ICD_KEY_NAMES
  entry>`` CSV columns, in arena/sim.py's OBS_ICD_KEY_NAMES order -- byte
  for byte the same vector ``Agent.act(obs)`` receives in a real match
  (docs/arena-spec.md section 4). No other column is ever read into the
  predictor; this is what makes the no-leakage guarantee structural rather
  than a convention someone could forget.
- **UDP packet simulation** (``--drop-rate``/``--delay-ticks``): one call to
  ``update()`` corresponds to exactly one UDP packet (docs/udp-selftest.md
  confirms the real host ICD packet IS the 26-float64 obs, 208 bytes) --
  own and enemy fields arrive or are lost together, there is no separate
  "own state is always fresh" channel. A dropped tick's packet is lost
  forever; a non-dropped tick's packet arrives exactly ``--delay-ticks``
  ticks late (constant latency, so delivery order is preserved and no
  reordering logic is needed). The predictor is re-queried every wall-clock
  tick (not only on delivery ticks), using whatever its most-recently
  delivered packet was -- this is what makes ``--delay-ticks``/
  ``--drop-rate`` actually move the error numbers: the forecast target is
  anchored to the TRUE current tick + horizon_s, while the predictor's own
  frame/basis is anchored to its last delivered packet, so staleness shows
  up as extra effective lookahead, exactly as it would for a real UDP link.
- **NED frame**: ``enemy_pos_ned_m`` (both the predictor's output and the
  ground truth used to score it) is relative to the OWN aircraft's lat/lon
  from that same last-delivered packet, down = -alt_m (absolute, not
  origin-relative) -- the same convention arena/agents/bfm_v1.py's
  ``compute_geometry`` already uses (docs/bfm-v1-control-reference.md
  section 4), built only from ``arena.geometry.latlon_alt_to_ned_m``
  (unmodified reuse, not a new model).
- **1-tick obs/metric offset** (docs/diagnosis-0929b-energy.md section 0):
  this tool scores and bins ENTIRELY from the obs columns (self-consistent
  within a row), never from the CSV's own ``distance_m``/``ta_*`` metric
  columns -- except ``find_first_merge_idx``'s input, which intentionally
  keeps its established calling convention (tools/kill_funnel.py always
  takes the raw ``distance_m`` column). Because that metric column is one
  tick AHEAD of the obs row it is physically simultaneous with, the merge
  boundary it returns is converted with a ``+1`` row-index shift before
  being compared against an obs-row index -- see ``phase_label()``.
- **"opponent" grouping**: there is no per-round "opponent name" field
  anywhere in the CSV or round JSON for an arbitrary run directory, so this
  tool reuses the one convention already established by
  tools/analyze_energy_timeline.py: ``opponent = csv_path.parent.name``
  (the round file's immediate parent directory name, e.g. ``self_3000ft``).
  Baseline vs. candidate (or any other top-level split) is therefore the
  CALLER's job via separate ``--run NAME PATH`` invocations (one per
  variant), exactly as ``analyze_energy_timeline.py --group NAME PATH``
  already works.
- **distance buckets**: reuses ``arena/geometry.py``'s existing R19 DF-table
  breakpoints (150/500/1500/3000 m) purely as grouping edges (the DF values
  themselves are not used here) -- an existing, documented codebase
  convention rather than a new one invented for this tool.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena import geometry as geo  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402

FT2M = geo.FT2M

# Fixed indices into the 26-dim obs vector -- arena/sim.py:42-52
# OBS_ICD_KEY_NAMES. Asserted against the imported list below so this file
# fails loudly (not silently) if that order ever changes.
IDX_OWN_LAT = 0
IDX_OWN_LON = 1
IDX_OWN_ALT_FT = 2
IDX_ENEMY_LAT = 20
IDX_ENEMY_LON = 21
IDX_ENEMY_ALT_FT = 22
IDX_ENEMY_VN = 23
IDX_ENEMY_VE = 24
IDX_ENEMY_VD = 25

_EXPECTED = {
    IDX_OWN_LAT: "own_lat_deg", IDX_OWN_LON: "own_lon_deg", IDX_OWN_ALT_FT: "own_alt_ft",
    IDX_ENEMY_LAT: "enemy_lat_deg", IDX_ENEMY_LON: "enemy_lon_deg", IDX_ENEMY_ALT_FT: "enemy_alt_ft",
    IDX_ENEMY_VN: "enemy_vn_fps", IDX_ENEMY_VE: "enemy_ve_fps", IDX_ENEMY_VD: "enemy_vd_fps",
}
for _idx, _name in _EXPECTED.items():
    assert OBS_ICD_KEY_NAMES[_idx] == _name, (
        f"arena/sim.py OBS_ICD_KEY_NAMES[{_idx}] = {OBS_ICD_KEY_NAMES[_idx]!r}, "
        f"expected {_name!r} -- tools/eval_predictor.py's fixed indices are stale."
    )

DEFAULT_HORIZONS_S: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)

# Grouping edges only, reusing arena/geometry.py distance_factor's R19 buckets.
DIST_BUCKET_EDGES_M: Tuple[float, ...] = (150.0, 500.0, 1500.0, 3000.0)
DIST_BUCKET_LABELS: Tuple[str, ...] = ("lt150m", "150to500m", "500to1500m", "1500to3000m", "ge3000m")

METRIC_COLS: Tuple[str, ...] = (
    "cand_err_total_m", "cand_err_along_m", "cand_err_perp_m",
    "ref_err_total_m", "ref_err_along_m", "ref_err_perp_m",
)

_KILL_FUNNEL = None


def _kill_funnel():
    """Lazy-load tools/kill_funnel.py (same pattern as
    tools/analyze_energy_timeline.py's ``_kill_funnel()``) purely to reuse
    ``find_first_merge_idx`` without re-implementing the zigzag/prominence
    logic a second time."""
    global _KILL_FUNNEL
    if _KILL_FUNNEL is None:
        spec = importlib.util.spec_from_file_location("_eval_predictor_kill_funnel", Path(__file__).with_name("kill_funnel.py"))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _KILL_FUNNEL = mod
    return _KILL_FUNNEL


def load_predictor_class(path: Path) -> type:
    """Load a user predictor file's ``class Predictor`` by file path
    (same importlib technique as arena/sim.py / arena/agents/official_sac.py
    / tests/test_event_slicer.py -- ``tools/`` and the predictor's own
    directory have no ``__init__.py``, so this cannot be a normal import)."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"_eval_predictor_user_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"無法載入 predictor 檔案：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # register before exec_module (see tests/test_event_slicer.py docstring)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Predictor"):
        raise AttributeError(f"{path} 沒有定義 class Predictor（見 docs/eval-predictor.md 介面規格）")
    return mod.Predictor


def load_hold_last_class() -> type:
    return load_predictor_class(Path(__file__).with_name("predictors") / "hold_last.py")


# ---------------------------------------------------------------------------
# Pure numeric core -- no file I/O, fully unit-testable (tests/test_eval_predictor.py)
# ---------------------------------------------------------------------------

def horizon_to_ticks(horizon_s: float, dt_s: float) -> int:
    return int(round(horizon_s / dt_s))


def target_row_for_horizon(row_idx: int, horizon_s: float, dt_s: float) -> int:
    """Row index ``horizon_s`` seconds after ``row_idx``, on the obs-row grid."""
    return row_idx + horizon_to_ticks(horizon_s, dt_s)


def phase_label(obs_row_idx: int, merge_idx_metric: Optional[int]) -> str:
    """``merge_idx_metric``: the row index ``tools.kill_funnel.find_first_merge_idx``
    returned from the round's raw ``distance_m`` metric column. Per
    docs/diagnosis-0929b-energy.md section 0, metric row i describes the
    state that is physically simultaneous with OBS row (i+1) -- not obs row
    i -- so the obs-row boundary is ``merge_idx_metric + 1``, not
    ``merge_idx_metric``."""
    if merge_idx_metric is None:
        return "no_merge_detected"
    boundary_obs_row = merge_idx_metric + 1
    return "before_first_merge" if obs_row_idx < boundary_obs_row else "after_first_merge"


def distance_bucket_label(distance_m: float) -> str:
    edges = DIST_BUCKET_EDGES_M
    if distance_m < edges[0]:
        return DIST_BUCKET_LABELS[0]
    if distance_m < edges[1]:
        return DIST_BUCKET_LABELS[1]
    if distance_m < edges[2]:
        return DIST_BUCKET_LABELS[2]
    if distance_m < edges[3]:
        return DIST_BUCKET_LABELS[3]
    return DIST_BUCKET_LABELS[4]


def _safe_pct_improve(ref: float, cand: float) -> float:
    """% improvement of ``cand`` over ``ref`` (positive = cand's error is
    smaller). NaN (not an exception) when ``ref`` is 0 or NaN -- both are
    legitimate "can't express as a relative percentage" cases, not bugs."""
    if ref != ref or ref == 0.0:  # ref is NaN, or exactly zero
        return float("nan")
    return 100.0 * (ref - cand) / ref


def decompose_error(predicted_ned_m: np.ndarray, true_ned_m: np.ndarray, los_hat: np.ndarray) -> Tuple[float, float, float]:
    """(total, along, perp) m. ``along`` is signed: positive means the
    predicted point lies further along the own->enemy line-of-sight
    (measured at the prediction's own basis tick) than the truth;
    ``perp`` is an unsigned magnitude in the plane perpendicular to that
    line. ``total == hypot(along, perp)`` by construction."""
    err_vec = np.asarray(predicted_ned_m, dtype=np.float64) - np.asarray(true_ned_m, dtype=np.float64)
    along = float(np.dot(err_vec, los_hat))
    perp_vec = err_vec - along * los_hat
    perp = float(np.linalg.norm(perp_vec))
    total = float(np.linalg.norm(err_vec))
    return total, along, perp


def evaluate_round(
    candidate: Any,
    reference: Any,
    obs: np.ndarray,
    t_s: np.ndarray,
    dt_s: float,
    horizons_s: Sequence[float],
    drop_rate: float,
    delay_ticks: int,
    rng: np.random.Generator,
    merge_idx_metric: Optional[int],
) -> List[dict]:
    """Drive ``candidate``/``reference`` tick by tick over one round and
    return one evaluation sample per (wall-clock tick with a usable basis,
    horizon). This is the function tests/test_eval_predictor.py exercises
    directly with synthetic data and a recording dummy predictor -- see its
    module docstring for what each test proves.

    ``obs``: (n, 26) float64, exactly what ``update()`` receives (own[0:20]
    + enemy[20:26], arena/sim.py OBS_ICD_KEY_NAMES order) for ONE side.
    ``t_s``: (n,) seconds, same rows.

    No-leakage guarantee (by construction, not convention): the only data
    ever passed to ``candidate.update``/``reference.update`` is
    ``obs[src], t_s[src]`` for a ``src <= j`` (the current wall-clock tick);
    nothing at index > j is ever read before iteration reaches j.
    """
    if delay_ticks < 0:
        raise ValueError("delay_ticks must be >= 0")
    if not (0.0 <= drop_rate <= 1.0):
        raise ValueError("drop_rate must be in [0, 1]")
    n = obs.shape[0]
    if n != len(t_s):
        raise ValueError("obs and t_s row counts differ")
    dropped = (rng.random(n) < drop_rate) if drop_rate > 0.0 else np.zeros(n, dtype=bool)
    candidate.reset()
    reference.reset()
    horizon_ticks = {h: horizon_to_ticks(h, dt_s) for h in horizons_s}

    samples: List[dict] = []
    last_src: Optional[int] = None
    cached_L: Optional[int] = None
    cached_ctx: Dict[str, Any] = {}
    cached_pred: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}

    for j in range(n):
        src = j - delay_ticks
        if src >= 0 and not dropped[src]:
            candidate.update(obs[src], float(t_s[src]))
            reference.update(obs[src], float(t_s[src]))
            last_src = src
        if last_src is None:
            continue  # no packet has ever arrived yet -- nothing to score
        L = last_src
        if L != cached_L:
            own_lat = float(obs[L, IDX_OWN_LAT])
            own_lon = float(obs[L, IDX_OWN_LON])
            own_alt_m = float(obs[L, IDX_OWN_ALT_FT]) * FT2M
            own_pos_ned = np.array([0.0, 0.0, -own_alt_m], dtype=np.float64)
            enemy_lat = float(obs[L, IDX_ENEMY_LAT])
            enemy_lon = float(obs[L, IDX_ENEMY_LON])
            enemy_alt_m = float(obs[L, IDX_ENEMY_ALT_FT]) * FT2M
            enemy_pos_ned = geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)
            los_vec = enemy_pos_ned - own_pos_ned
            range_m = float(np.linalg.norm(los_vec))
            los_hat = los_vec / range_m if range_m > 1e-6 else np.zeros(3, dtype=np.float64)
            cached_ctx = dict(
                own_lat=own_lat, own_lon=own_lon, range_m=range_m, los_hat=los_hat,
                phase=phase_label(L, merge_idx_metric),
                distance_bucket=distance_bucket_label(range_m),
            )
            cached_L = L
            cached_pred = {}
        ctx = cached_ctx

        for h in horizons_s:
            target = j + horizon_ticks[h]
            if target >= n:
                continue
            if h not in cached_pred:
                cand_out = candidate.predict(h)
                ref_out = reference.predict(h)
                cached_pred[h] = (
                    np.asarray(cand_out["enemy_pos_ned_m"], dtype=np.float64),
                    np.asarray(ref_out["enemy_pos_ned_m"], dtype=np.float64),
                )
            cand_pos, ref_pos = cached_pred[h]

            t_enemy_lat = float(obs[target, IDX_ENEMY_LAT])
            t_enemy_lon = float(obs[target, IDX_ENEMY_LON])
            t_enemy_alt_m = float(obs[target, IDX_ENEMY_ALT_FT]) * FT2M
            true_pos = geo.latlon_alt_to_ned_m(t_enemy_lat, t_enemy_lon, t_enemy_alt_m, ctx["own_lat"], ctx["own_lon"])

            c_total, c_along, c_perp = decompose_error(cand_pos, true_pos, ctx["los_hat"])
            r_total, r_along, r_perp = decompose_error(ref_pos, true_pos, ctx["los_hat"])
            samples.append({
                "tick": j, "basis_tick": L, "t_s": float(t_s[j]), "horizon_s": h, "target_tick": target,
                "distance_m": ctx["range_m"], "phase": ctx["phase"], "distance_bucket": ctx["distance_bucket"],
                "cand_err_total_m": c_total, "cand_err_along_m": c_along, "cand_err_perp_m": c_perp,
                "ref_err_total_m": r_total, "ref_err_along_m": r_along, "ref_err_perp_m": r_perp,
            })
    return samples


# ---------------------------------------------------------------------------
# CSV loading glue
# ---------------------------------------------------------------------------

def required_csv_columns() -> List[str]:
    cols = ["tick", "t", "distance_m"]
    for side in ("a", "b"):
        cols += [f"{side}_{k}" for k in OBS_ICD_KEY_NAMES]
    return cols


def load_round_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=required_csv_columns(), low_memory=False)


def extract_obs_matrix(df: pd.DataFrame, side: str) -> np.ndarray:
    """Exactly the side's 26 obs columns, in OBS_ICD_KEY_NAMES order --
    structurally the only thing this tool ever hands to a predictor."""
    cols = [f"{side}_{k}" for k in OBS_ICD_KEY_NAMES]
    return df[cols].to_numpy(dtype=np.float64)


def measure_dt_s(t_s: np.ndarray) -> float:
    n = len(t_s)
    if n < 2:
        raise ValueError("round too short to measure dt (need >= 2 rows)")
    return float((t_s[-1] - t_s[0]) / (n - 1))


def compute_merge_idx_metric(df: pd.DataFrame) -> Optional[int]:
    distance_m = df["distance_m"].to_numpy(dtype=np.float64)
    return _kill_funnel().find_first_merge_idx(distance_m)


def find_round_files(run_dir: Path) -> List[Path]:
    return sorted(run_dir.rglob("round_*.csv"))


# ---------------------------------------------------------------------------
# Streaming aggregation (by_group is the finest partition; by_run/overall are
# derived by re-grouping the SAME chunk arrays, so raw samples are only ever
# held once, not duplicated per aggregation level).
# ---------------------------------------------------------------------------

GroupKey = Tuple[str, str, str, str, float]  # run, scenario, phase, distance_bucket, horizon_s


class Aggregator:
    def __init__(self) -> None:
        self._chunks: Dict[GroupKey, Dict[str, List[np.ndarray]]] = {}

    def add_round_samples(self, run_label: str, scenario: str, samples: List[dict]) -> None:
        if not samples:
            return
        dfp = pd.DataFrame(samples)
        for (phase, bucket, horizon_s), g in dfp.groupby(["phase", "distance_bucket", "horizon_s"], sort=False):
            key: GroupKey = (run_label, scenario, str(phase), str(bucket), float(horizon_s))
            slot = self._chunks.setdefault(key, {m: [] for m in METRIC_COLS})
            for m in METRIC_COLS:
                slot[m].append(g[m].to_numpy(dtype=np.float64))

    def _regroup(self, key_fn) -> Dict[Any, Dict[str, List[np.ndarray]]]:
        out: Dict[Any, Dict[str, List[np.ndarray]]] = {}
        for key, slot in self._chunks.items():
            new_key = key_fn(key)
            dst = out.setdefault(new_key, {m: [] for m in METRIC_COLS})
            for m in METRIC_COLS:
                dst[m].extend(slot[m])
        return out

    @staticmethod
    def _stats_row(slot: Dict[str, List[np.ndarray]]) -> dict:
        arrs = {m: (np.concatenate(slot[m]) if slot[m] else np.zeros(0)) for m in METRIC_COLS}
        n = int(arrs["cand_err_total_m"].size)

        def pct(a: np.ndarray, q: float) -> float:
            return float(np.percentile(a, q)) if a.size else float("nan")

        def rmse(a: np.ndarray) -> float:
            return float(np.sqrt(np.mean(np.square(a)))) if a.size else float("nan")

        cand_total, cand_along, cand_perp = arrs["cand_err_total_m"], arrs["cand_err_along_m"], arrs["cand_err_perp_m"]
        ref_total, ref_along, ref_perp = arrs["ref_err_total_m"], arrs["ref_err_along_m"], arrs["ref_err_perp_m"]
        cand_rmse_total, ref_rmse_total = rmse(cand_total), rmse(ref_total)
        cand_med_total, ref_med_total = pct(cand_total, 50), pct(ref_total, 50)
        row = {
            "n": n,
            "cand_median_total_m": cand_med_total,
            "cand_p90_total_m": pct(cand_total, 90),
            "cand_rmse_total_m": cand_rmse_total,
            "cand_along_bias_m": float(np.mean(cand_along)) if n else float("nan"),
            "cand_median_abs_along_m": pct(np.abs(cand_along), 50),
            "cand_p90_abs_along_m": pct(np.abs(cand_along), 90),
            "cand_median_perp_m": pct(cand_perp, 50),
            "cand_p90_perp_m": pct(cand_perp, 90),
            "ref_median_total_m": ref_med_total,
            "ref_p90_total_m": pct(ref_total, 90),
            "ref_rmse_total_m": ref_rmse_total,
            "improve_vs_holdlast_median_pct": _safe_pct_improve(ref_med_total, cand_med_total),
            "improve_vs_holdlast_rmse_pct": _safe_pct_improve(ref_rmse_total, cand_rmse_total),
        }
        return row

    def finalize_by_group(self) -> pd.DataFrame:
        rows = []
        for (run, scenario, phase, bucket, horizon_s), slot in self._chunks.items():
            row = {"run": run, "scenario": scenario, "phase": phase, "distance_bucket": bucket, "horizon_s": horizon_s}
            row.update(self._stats_row(slot))
            rows.append(row)
        return pd.DataFrame(rows).sort_values(["run", "scenario", "phase", "distance_bucket", "horizon_s"]).reset_index(drop=True)

    def finalize_by_run(self) -> pd.DataFrame:
        regrouped = self._regroup(lambda k: (k[0], k[4]))
        rows = []
        for (run, horizon_s), slot in regrouped.items():
            row = {"run": run, "horizon_s": horizon_s}
            row.update(self._stats_row(slot))
            rows.append(row)
        return pd.DataFrame(rows).sort_values(["run", "horizon_s"]).reset_index(drop=True)

    def finalize_overall(self) -> pd.DataFrame:
        regrouped = self._regroup(lambda k: (k[4],))
        rows = []
        for (horizon_s,), slot in regrouped.items():
            row = {"horizon_s": horizon_s}
            row.update(self._stats_row(slot))
            rows.append(row)
        return pd.DataFrame(rows).sort_values(["horizon_s"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_horizons(s: str) -> Tuple[float, ...]:
    vals = sorted({float(x) for x in s.split(",") if x.strip()})
    if not vals:
        raise argparse.ArgumentTypeError("--horizons 不能是空字串")
    for v in vals:
        if v <= 0:
            raise argparse.ArgumentTypeError(f"horizon 必須 > 0，收到 {v}")
    return tuple(vals)


def _markdown_table(df: pd.DataFrame, float_cols: Sequence[str]) -> str:
    """Hand-rolled (no ``tabulate`` dependency) GFM table."""
    if df.empty:
        return "(無資料)\n"
    d = df.copy()
    for c in float_cols:
        if c in d.columns:
            d[c] = d[c].map(lambda v: f"{v:.3g}" if v == v else "nan")  # NaN != NaN
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in d.columns) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictor", required=True, help="使用者的 Predictor .py 檔路徑")
    ap.add_argument("--run", nargs=2, metavar=("NAME", "PATH"), action="append", required=True,
                     help="可重複；NAME 是這個 run 的標籤（例如 self-baseline），PATH 下會遞迴找 round_*.csv")
    ap.add_argument("--side", choices=["a", "b", "both"], default="both")
    ap.add_argument("--horizons", type=_parse_horizons, default=DEFAULT_HORIZONS_S, help="逗號分隔秒數，預設 0.5,1,2,3")
    ap.add_argument("--drop-rate", type=float, default=0.0, help="每個 tick 封包獨立遺失機率 [0,1]，預設 0")
    ap.add_argument("--delay-ticks", type=int, default=0, help="封包固定延遲幾個 tick，預設 0")
    ap.add_argument("--seed", type=int, default=0, help="drop/delay 模擬用的 RNG 種子")
    ap.add_argument("--max-rounds-per-scenario", type=int, default=None, help="debug 用：每個 (run,scenario) 最多處理幾個 round")
    ap.add_argument("--out", required=True, help="輸出目錄")
    args = ap.parse_args()

    if not (0.0 <= args.drop_rate <= 1.0):
        ap.error("--drop-rate 必須在 [0,1]")
    if args.delay_ticks < 0:
        ap.error("--delay-ticks 必須 >= 0")

    predictor_path = Path(args.predictor)
    CandidateCls = load_predictor_class(predictor_path)
    ReferenceCls = load_hold_last_class()
    candidate = CandidateCls()
    reference = ReferenceCls()

    sides = ["a", "b"] if args.side == "both" else [args.side]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    agg = Aggregator()

    n_files = 0
    n_rounds_processed = 0
    per_scenario_round_count: Dict[Tuple[str, str], int] = {}

    for run_label, run_path_s in args.run:
        run_path = Path(run_path_s)
        if not run_path.exists():
            raise FileNotFoundError(f"--run {run_label} 指到的路徑不存在：{run_path}")
        for csv_path in find_round_files(run_path):
            scenario = csv_path.parent.name
            key = (run_label, scenario)
            cnt = per_scenario_round_count.get(key, 0)
            if args.max_rounds_per_scenario is not None and cnt >= args.max_rounds_per_scenario:
                continue
            per_scenario_round_count[key] = cnt + 1
            n_files += 1

            df = load_round_csv(csv_path)
            merge_idx_metric = compute_merge_idx_metric(df)
            t_s_full = df["t"].to_numpy(dtype=np.float64)
            dt_s = measure_dt_s(t_s_full)

            for side in sides:
                obs = extract_obs_matrix(df, side)
                samples = evaluate_round(
                    candidate, reference, obs, t_s_full, dt_s,
                    args.horizons, args.drop_rate, args.delay_ticks, rng, merge_idx_metric,
                )
                agg.add_round_samples(run_label, scenario, samples)
                n_rounds_processed += 1
            print(f"[eval_predictor] {run_label}/{scenario}/{csv_path.name} 完成（累計 {n_files} 個檔案）", file=sys.stderr)

    by_group = agg.finalize_by_group()
    by_run = agg.finalize_by_run()
    overall = agg.finalize_overall()

    by_group.to_csv(out_dir / "by_group.csv", index=False)
    by_run.to_csv(out_dir / "by_run.csv", index=False)
    overall.to_csv(out_dir / "overall.csv", index=False)

    float_cols = [c for c in by_group.columns if c not in ("run", "scenario", "phase", "distance_bucket", "horizon_s", "n")]
    md_lines = [
        "# tools/eval_predictor.py 評估報告",
        "",
        f"- predictor: `{predictor_path.as_posix()}`（對照：`tools/predictors/hold_last.py` 零階保持空模型）",
        f"- side: {args.side}；horizons_s: {list(args.horizons)}；drop_rate: {args.drop_rate}；delay_ticks: {args.delay_ticks}；seed: {args.seed}",
        f"- 處理 {n_files} 個 round CSV（{n_rounds_processed} 個 round x side 評估回合）",
        "",
        "座標系／對齊假設見 docs/eval-predictor.md（NED 原點＝最近一次送達封包時的本機經緯度；",
        "horizon 目標時間＝真實當下 tick + horizon_s；回合階段/距離區間分組皆以最近送達封包當下為準；",
        "`opponent`＝round CSV 的上層目錄名稱，baseline/candidate 等變體由各自 `--run NAME PATH` 區分）。",
        "",
        "## 整體（跨所有 run/scenario/phase/distance）",
        "",
        _markdown_table(overall, float_cols),
        "",
        "## 依 run",
        "",
        _markdown_table(by_run, float_cols),
        "",
        "## 依 run/對手(scenario)/回合階段/距離區間",
        "",
        "完整表格見 `by_group.csv`（本報告不內嵌，避免表格過大）。",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[eval_predictor] 輸出完成：{out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
