"""遠距（distance_m > 914.4 m）拉不近，是「速度天花板」還是「路徑幾何（視線
效率）」？——純量測，不含任何控制律／導引律／門檻修改建議。

對象：候選 spec ``V1_BASE_0929b``（固定當 CSV 的 "a" 側／``candidate/`` 目錄），
CAS 340 新開局基準資料（見 ``TASK-STATE.md`` 10-04 條目）。本檔不修改
``arena/``、``player/``、``tests/``、任何既有 ``tools/`` 檔案；沿用
``tools/diagnose_energy_0929b.py`` 已建立並交叉驗證過的 1-tick 對齊規則與
常數（直接 import，不重寫），沿用 ``tools/energy_probe.py`` 的控制器
元件做新的「天花板」量測（同樣只 import，不改動該檔）。

--- Tick 對齊規則（直接沿用 docs/diagnosis-0929b-energy.md §0，未更動）--------

CSV 同一列（tick=i）的 ``a_*`` obs/action（含 ``a_throttle``）是「施加動作
前」的狀態，而同一列的 ``distance_m`` 是「施加動作、模擬步進後」的狀態
S(i)。第 (i+1) 列的 obs/action 才是「對 S(i) 這個物理瞬間」的實際輸入/輸出
（sim.step() 結束後留下的狀態，中間沒有再步進）。所以：

  - 用第 i 列的 ``distance_m`` 篩選「遠距」tick（> 914.4 m）；
  - 用第 (i+1) 列的 obs（TAS/CAS/高度/nz/vd/throttle/位置/速度向量）回答
    「這個物理瞬間，我方實際的速度/姿態/操作是什麼」；
  - 篩到的 tick 若恰好是該局最後一列（無第 i+1 列可用）直接捨棄並計數
    （``n_dropped_no_next_row``），可忽略（見
    ``docs/diagnosis-0929b-energy.md`` 的先例，同量級 <0.01%）。
  - 每局在發生擊殺的那一刻即終止（``arena/referee.py`` 的 ``_finish("kill",
    ...)`` 立即回傳，不再多記一個 tick），所以 CSV 天然不含擊殺後的 tick，
    不需要額外排除「已擊殺」的資料。

--- 接近率分解（任務指定）---------------------------------------------------

``closure = -(distance_m[i+1]-distance_m[i])/dt``（任務字面定義，直接對
referee 的 ``distance_m`` 做有限差分，不經過幾何重算）。

另外用與 ``distance_m`` 同一個物理瞬間 S(i) 的位置/速度向量（即第 (i+1) 列
obs）重算視線（LOS）方向分解，交叉驗證上面的 ``closure``：

  los_hat = (enemy_pos - own_pos) / |enemy_pos - own_pos|     （指向敵機）
  v_own_los   = los_hat . own_v     （我方速度在視線方向的分量，正=朝敵機）
  v_enemy_los = los_hat . enemy_v   （敵機速度在視線方向的分量，正=遠離我方）
  closure_los = v_own_los - v_enemy_los

  d(range)/dt = los_hat.(enemy_v-own_v) 的鏈式法則展開就是上式（標準 LOS
  closing-rate 公式），與 ``closure``（對 distance_m 的有限差分）理論上應幾
  乎相等，差異只來自「相鄰兩點的平均變化率」vs「單點瞬時速度投影」這個離散
  化差異（dt=1/60 s，差異應落在浮點/離散化誤差量級——main() 會報實測差）。

  視線效率 = v_own_los / |own_v|（|own_v| 用同一組速度向量的向量長度，即地
  速——§0 已確認本模擬無風場，地速≈真空速，max diff ~2.8e-7 m/s，
  ``docs/diagnosis-0929b-energy.md`` §0 的既有結論，main() 會在本資料集上
  重新量一次）。

  理論接近率（視線效率=1、速度不變）= |own_v| - v_enemy_los
  多出的理論接近率 = 理論接近率 - closure_los = |own_v| - v_own_los
  （= 我方速度中「沒有」投影在視線方向上的那一部分大小，純算術對照，不是
  建議）。

--- 天花板 v_max(h) 的量測方法 -----------------------------------------------

``tools/energy_probe.py`` 既有的量測（``runs/energy-probe-2026-10-01/``）只
在單一高度（3300 m）、只跑 15 s hold，量的是「加速度」不是「穩態天花板」
（g0 組 15 s 後仍在加速，342 m/s 還沒收斂）。本檔用同一套元件（
``RollController``、``GammaController``、``read_state``，全部從
``tools/energy_probe.py`` import，不複製邏輯）在多個高度各跑 1200 s、油門
全開（1.0）、wings-level + γ=0（平飛）配平，每個高度各跑兩個不同初始 CAS
（250/450 kt）驗證收斂到同一個平衡速度（和初始條件無關，才算「天花板」而
非「還在加速」），取最後 10 s 的平均 TAS 當 v_max(h)。輸出
``ceiling_table.csv`` + 每個 (高度,初始CAS) 的全程時序 CSV（可回放稽核）。
全部高度×兩個初始條件的模擬總時長 < 10 分鐘（見 main() 印出的實際耗時）。

--- Plant and CLI (Freeze Gate C, 2026-10-09; tools/probe_plant.py) ----------

Every aircraft is built by ``tools.probe_plant.build_probe_plant`` from the
required ``--plant {host_exact,official_fdm}``, ``--fuel-mode`` and
``--gear-mode``; ``--out`` (alias ``--out-dir``) is required too. None has a
default. ``--out`` must be a new or empty directory outside the protected
historical results folders (``probe_plant.PROTECTED_RESULT_DIRS``):
anything else is refused before anything runs. The run claims it
exclusively (``probe_plant.prepare_out_dir``), every function here that
writes output accepts only such a claimed, still running directory
(``probe_plant.require_claimed_out_dir``), and the sweep always
re-simulates (no ``ceiling_table.csv`` cache, no ``--force-ceiling``).
Every run writes ``run_manifest.json`` (plant, modes, model file and
sha256, versions, git).

The 250/450 kt starts are written to ic/vc-kts. Under ``host_exact`` (vc
written last, after the altitude, as the 10/08 HOST does) they are the true CAS at
each altitude, so the start TAS grows with altitude. Under
``official_fdm`` (ic/vc-kts written first, the 10-04 table) they are not
the CAS at the altitude: the calibration note above arena/sim.py's
``_CAS_KTS_FROM_TAS_MPS_QUAD_A`` measured the resulting TAS to depend on
the value alone, not on the altitude, but only for 440-660 kt at
8,000-22,000 ft (2,438-6,706 m). Outside that range -- the 250 kt starts,
and every altitude of ``CEILING_ALTS_M`` but 3,000-6,000 m -- that is an
assumption, not a measurement. run_manifest.json states which and lists
the measured start TAS of every run (``plant_log``).

Stage 2 analyses the 10-04 games, flown on the old aircraft, so it runs
only with ``--plant official_fdm --fuel-mode legacy_fdm --gear-mode
legacy_fdm`` and only if its inputs exist (checked, relative to the project
root, before ``--out`` is created); ``--ceiling-only`` runs Stage 1 alone.

  Stage 1 as in the 10-04 table / 10-05 ceiling_legacy:
    .venv/Scripts/python.exe tools/diagnose_speed_ceiling.py --plant official_fdm
        --fuel-mode legacy_fdm --gear-mode legacy_fdm --ceiling-only --out runs/<new dir>
  Stage 1 as in 10-05 ceiling_host (remeasure.py MatchFdm):
    ... --plant official_fdm --fuel-mode host_full --gear-mode host_up --ceiling-only --out runs/<new dir>
  Stage 1 + 2 as on 10-04 (needs runs/eg-cas340-0929b-s{0..5}-2026-10-04/ and
  runs/mx-0929b-*-s0-2026-10-04/):
    ... --plant official_fdm --fuel-mode legacy_fdm --gear-mode legacy_fdm --out runs/<new dir>
  New measurement:
    ... --plant host_exact --fuel-mode host_full --gear-mode host_up --ceiling-only --out runs/<new dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---- reuse, do not re-derive: constants + helpers already validated in
# tools/diagnose_energy_0929b.py (itself importing from arena/*, not copying).
from tools.diagnose_energy_0929b import FT2M, KT_PER_FPS, G_MPS2, DT_S, pctiles  # noqa: E402

# ---- reuse, do not re-derive: flight controllers + state read already
# validated in tools/energy_probe.py (single-aircraft JSBSim probe harness).
from tools.energy_probe import (  # noqa: E402
    ORIGIN_LAT_DEG, ORIGIN_LON_DEG, INIT_HEADING_DEG,
    RollController, GammaController, read_state, SIM_HZ, DT,
)

# ---- the plant (Freeze Gate C): named by the required CLI flags, built by
# tools/probe_plant.py; this module never builds an aircraft itself.
from tools.probe_plant import (  # noqa: E402
    MANIFEST_NAME, PlantSpec, RunManifest, add_plant_arguments, aircraft_model, announce,
    build_probe_plant, prepare_out_dir, require_claimed_out_dir, same_aircraft_model, spec_from_args,
)

EARTH_R = 6378137.0
MAX_M = 914.4  # task threshold = 3000 ft, same bucket name the engagement configs use

NEEDED_COLS = [
    "tick", "t",
    "a_own_lat_deg", "a_own_lon_deg", "a_own_alt_ft",
    "a_own_vn_fps", "a_own_ve_fps", "a_own_vd_fps",
    "a_own_vc_fps", "a_own_vt_fps", "a_own_g_acc",
    "a_enemy_lat_deg", "a_enemy_lon_deg", "a_enemy_alt_ft",
    "a_enemy_vn_fps", "a_enemy_ve_fps", "a_enemy_vd_fps",
    "a_throttle", "distance_m",
]

CATEGORIES: Dict[str, List[str]] = {
    "safe_official_sac": ["safe_official_sac"],
    "self": ["self"],
    "host_p2": ["host_p2"],
    "turn_盤旋靶機": ["turn_l2g", "turn_l4g", "turn_r2g", "turn_r4g", "turn_r6g"],
    "其他腳本靶機": [
        "climb_spiral", "dive_spiral", "weave_p8", "weave_p16", "speed_cycle", "vertical_s",
    ],
    # 任務未指名要求的補充類別（不在 5 個指定類別內，額外列出以免遺漏可用資料）：
    "其他同儕對手_補充": ["bfm_v0", "official_sac", "rl_v1", "rl_v2", "rl_v3"],
}

POOL_FIELDS = [
    "vt_mps", "vc_kt", "alt_m", "v_ratio", "throttle", "nz", "climb_mps", "Es",
    "closure_fd", "closure_los", "v_own_los", "v_enemy_los", "los_eff", "excess_speed",
    "own_speed",
]

CEILING_ALTS_M = [200, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000,
                   9000, 10000, 11000, 12000, 13000, 14000]
CEILING_RUN_S = 1200.0
CEILING_CONVERGE_WINDOW_S = 10.0
CEILING_INIT_CAS_LOW_KT = 250.0
CEILING_INIT_CAS_HIGH_KT = 450.0

# Stage 2 reads the 10-04 games, flown on the old aircraft: it runs on this
# plant spec only (anything else must pass --ceiling-only).
STAGE2_SPEC = PlantSpec(plant="official_fdm", fuel_mode="legacy_fdm", gear_mode="legacy_fdm")
# The round whose 't' column cross-checks DT_S (relative to PROJECT_ROOT).
STAGE2_SAMPLE_ROUND = Path("runs/eg-cas340-0929b-s0-2026-10-04/candidate/safe_official_sac_3000ft/round_0.csv")

# What measure_ceiling_at_altitude() returns besides the ceiling_raw_per_ic.csv
# columns; run_ceiling_sweep() moves them into ``plant_log``
# (run_manifest.json), so the CSV keeps its 10-04 columns.
PLANT_LOG_KEYS = ("initial_vt_mps", "aircraft_model")


# ===========================================================================
# Stage 1: v_max(h) ceiling sweep (short JSBSim probe; the plant comes from
# tools/probe_plant.py, the controllers from energy_probe.py).
# ===========================================================================
def measure_ceiling_at_altitude(alt_m: float, cas_kt: float, run_s: float,
                                 csv_path: Path, *, spec: PlantSpec) -> Dict:
    """One level-flight run; writes its 10 Hz time series to ``csv_path``,
    which must lie inside an output directory claimed by
    ``probe_plant.prepare_out_dir()`` in this process and still running:
    otherwise ``probe_plant.OutDirNotClaimedError`` before any plant is
    built or anything written."""
    require_claimed_out_dir(csv_path)
    plant = build_probe_plant(
        spec, lat_deg=ORIGIN_LAT_DEG, lon_deg=ORIGIN_LON_DEG, alt_ft=alt_m / FT2M,
        psi_deg=INIT_HEADING_DEG, ic_v_kts=cas_kt, sim_hz=SIM_HZ,
    )
    # Read before the first step (reads leave the state untouched): what
    # cas_kt means depends on the plant's IC order (module docstring).
    initial_vt_mps = plant.fdm["velocities/vt-fps"] * FT2M
    model = aircraft_model(plant.fdm)
    roll_ctrl = RollController()
    gamma_ctrl = GammaController()
    n_ticks = int(round(run_s * SIM_HZ))
    log_every = max(1, SIM_HZ // 10)  # 10 Hz log

    rows = []
    h_min = float("inf")
    for k in range(n_ticks):
        pre = read_state(plant)
        aileron = roll_ctrl.compute(pre["phi_deg"], pre["p_radps"])
        elevator = gamma_ctrl.compute(0.0 - pre["gamma_deg"], pre["q_radps"], DT)
        plant.step(aileron, elevator, 0.0, 1.0)
        post = read_state(plant)
        h_min = min(h_min, post["h_m"])
        if k % log_every == 0:
            rows.append((
                round((k + 1) * DT, 4), post["h_m"], post["vt_mps"], post["mach"],
                post["alpha_deg"], post["nz_g"], elevator, post["gamma_deg"],
            ))

    cols = ["t_s", "h_m", "vt_mps", "mach", "alpha_deg", "nz_g", "elevator_cmd", "gamma_deg"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(csv_path, index=False)

    win_n = int(round(CEILING_CONVERGE_WINDOW_S * 10))
    last = df["vt_mps"].to_numpy()[-win_n:]
    prev = df["vt_mps"].to_numpy()[-2 * win_n:-win_n]
    converged = bool(abs(last.mean() - prev.mean()) < 0.1) if len(prev) else False

    return {
        "alt_m": alt_m, "init_cas_kt": cas_kt, "run_s": run_s,
        "v_max_mps": float(last.mean()), "v_max_mach": float(df["mach"].to_numpy()[-win_n:].mean()),
        "v_std_last_window_mps": float(last.std()),
        "converged": converged,
        "delta_vs_prev_window_mps": float(last.mean() - prev.mean()) if len(prev) else float("nan"),
        "alpha_deg_last_window": float(df["alpha_deg"].to_numpy()[-win_n:].mean()),
        "nz_g_last_window": float(df["nz_g"].to_numpy()[-win_n:].mean()),
        "elevator_abs_mean_last_window": float(np.abs(df["elevator_cmd"].to_numpy()[-win_n:]).mean()),
        "h_drift_m": float(df["h_m"].to_numpy()[-1] - df["h_m"].to_numpy()[0]),
        "h_min_m": float(h_min),
        "csv_path": str(csv_path),
        "initial_vt_mps": initial_vt_mps,
        "aircraft_model": model,
    }


def run_ceiling_sweep(out_dir: Path, *, spec: PlantSpec,
                      plant_log: Optional[List[Dict]] = None) -> pd.DataFrame:
    """The Stage 1 sweep on ``spec``'s plant. If ``plant_log`` is given, one
    entry per run is appended to it: altitude, IC label and CAS, the TAS
    right after the build, and the aircraft model file loaded. ``out_dir``
    must be claimed by ``probe_plant.prepare_out_dir()`` in this process
    and still running (``probe_plant.OutDirNotClaimedError`` otherwise,
    before anything is written)."""
    require_claimed_out_dir(out_dir)
    raw_dir = out_dir / "ceiling_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    records = []
    for alt_m in CEILING_ALTS_M:
        for label, cas_kt in (("low", CEILING_INIT_CAS_LOW_KT), ("high", CEILING_INIT_CAS_HIGH_KT)):
            csv_path = raw_dir / f"alt{int(alt_m)}m_cas{label}.csv"
            rec = measure_ceiling_at_altitude(alt_m, cas_kt, CEILING_RUN_S, csv_path, spec=spec)
            extra = {key: rec.pop(key) for key in PLANT_LOG_KEYS}
            rec["ic_label"] = label
            records.append(rec)
            if plant_log is not None:
                plant_log.append({"alt_m": alt_m, "ic_label": label, "init_cas_kt": cas_kt, **extra})
    elapsed = time.time() - t0
    print(f"[ceiling] sweep of {len(CEILING_ALTS_M)} altitudes x 2 initial CAS values "
          f"took {elapsed:.1f} s wall-clock (sim time per run = {CEILING_RUN_S:.0f} s)")

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(out_dir / "ceiling_raw_per_ic.csv", index=False)

    # Combine the two initial-CAS runs per altitude: v_max(h) = mean of both
    # (if they agree, this is just "the" equilibrium; the per-IC disagreement
    # itself is reported as a cross-check, not papered over).
    combined = []
    for alt_m in CEILING_ALTS_M:
        sub = raw_df[raw_df["alt_m"] == alt_m]
        low = sub[sub["ic_label"] == "low"].iloc[0]
        high = sub[sub["ic_label"] == "high"].iloc[0]
        combined.append({
            "alt_m": alt_m,
            "v_max_mps": float((low["v_max_mps"] + high["v_max_mps"]) / 2.0),
            "v_max_mach": float((low["v_max_mach"] + high["v_max_mach"]) / 2.0),
            "ic_agreement_abs_diff_mps": float(abs(low["v_max_mps"] - high["v_max_mps"])),
            "converged_low": bool(low["converged"]), "converged_high": bool(high["converged"]),
            "nz_g_last_window": float((low["nz_g_last_window"] + high["nz_g_last_window"]) / 2.0),
            "alpha_deg_last_window": float((low["alpha_deg_last_window"] + high["alpha_deg_last_window"]) / 2.0),
            "h_min_m": float(min(low["h_min_m"], high["h_min_m"])),
        })
    ceiling_df = pd.DataFrame(combined)
    ceiling_df.to_csv(out_dir / "ceiling_table.csv", index=False)
    return ceiling_df


def make_vmax_interp(ceiling_df: pd.DataFrame) -> Callable[[np.ndarray], Tuple[np.ndarray, int, int]]:
    order = np.argsort(ceiling_df["alt_m"].to_numpy())
    alts = ceiling_df["alt_m"].to_numpy()[order]
    vmax = ceiling_df["v_max_mps"].to_numpy()[order]

    def interp(alt_m_arr: np.ndarray) -> Tuple[np.ndarray, int, int]:
        n_below = int((alt_m_arr < alts[0]).sum())
        n_above = int((alt_m_arr > alts[-1]).sum())
        v = np.interp(alt_m_arr, alts, vmax)  # clips to endpoint values outside range
        return v, n_below, n_above

    return interp


def make_vmax_interp_sensitivity_v1(ceiling_df: pd.DataFrame, pin_below_m: float = 1000.0,
                                     pin_value_mps: float = 360.0) -> Callable[[np.ndarray], Tuple[np.ndarray, int, int]]:
    """Sensitivity variant 1 (narrowest): applied tick-by-tick -- only ticks
    with alt_m strictly below ``pin_below_m`` get a flat v_max override of
    ``pin_value_mps``; the measured 1000 m anchor point (328.22 m/s) is kept
    as-is, so the 1000-2000 m interpolation segment is completely
    unaffected (still interpolates between the measured 1000 m and 2000 m
    points). This isolates "what if just the <1000 m ticks used a fixed
    ceiling" without touching anything else. Does not replace/modify the
    measured ceiling_table.csv."""
    base = make_vmax_interp(ceiling_df)

    def interp(alt_m_arr: np.ndarray) -> Tuple[np.ndarray, int, int]:
        v, n_below, n_above = base(alt_m_arr)
        v = np.where(alt_m_arr < pin_below_m, pin_value_mps, v)
        return v, n_below, n_above

    return interp


def make_vmax_interp_sensitivity_v2(ceiling_df: pd.DataFrame,
                                     pin_alts_m: Tuple[float, ...] = (200.0, 500.0, 1000.0),
                                     pin_value_mps: float = 360.0) -> Callable[[np.ndarray], Tuple[np.ndarray, int, int]]:
    """Sensitivity variant 2 (more conservative, per the 200/500/1000 m
    ceiling-measurement points all showing converged=False in §0.4): edits
    the ceiling TABLE itself, overwriting ``v_max_mps`` at alt_m in
    ``pin_alts_m`` to ``pin_value_mps``, then re-builds a fresh piecewise-
    linear interpolator over the modified table. Because the 1000 m anchor
    itself is now 360 instead of the measured 328.22, this also changes the
    interpolated values for every tick strictly between 1000 m and 2000 m
    (unlike variant 1, which leaves that segment untouched) -- a wider,
    more conservative sensitivity range. Does not replace/modify the
    measured ceiling_table.csv (operates on an in-memory copy)."""
    modified = ceiling_df.copy()
    mask = modified["alt_m"].isin(pin_alts_m)
    modified.loc[mask, "v_max_mps"] = pin_value_mps
    return make_vmax_interp(modified)


# ===========================================================================
# Stage 2: per-tick analysis over the fixed list of existing round CSVs.
# ===========================================================================
def round_csv_paths(run_dir: Path, opponent: str) -> List[Tuple[str, int, Path]]:
    out = []
    for bucket in ("3000ft", "6000ft", "9000ft"):
        sub = Path(run_dir) / f"{opponent}_{bucket}"
        if not sub.is_dir():
            continue
        for p in sorted(sub.glob("round_*.csv"), key=lambda x: int(x.stem.split("_")[1])):
            out.append((bucket, int(p.stem.split("_")[1]), p))
    return out


def opponent_run_dirs(opponent: str) -> List[Tuple[str, Path]]:
    """Stage 2's input run directories, under PROJECT_ROOT (not the cwd)."""
    if opponent == "safe_official_sac":
        return [(f"s{s}", PROJECT_ROOT / "runs" / f"eg-cas340-0929b-s{s}-2026-10-04" / "candidate")
                for s in range(6)]
    return [("s0", PROJECT_ROOT / "runs" / f"mx-0929b-{opponent}-s0-2026-10-04" / "candidate")]


def _project_rel(path: Path) -> str:
    """How the outputs record an input path: relative to PROJECT_ROOT (the
    same string the 10-04 run, started from the project root, wrote)."""
    return str(Path(path).relative_to(PROJECT_ROOT))


def stage2_input_paths() -> List[Path]:
    """Stage 2's inputs: the sample round that cross-checks DT_S and every
    run directory iter_all_rounds() reads."""
    paths = [PROJECT_ROOT / STAGE2_SAMPLE_ROUND]
    for opponents in CATEGORIES.values():
        for opponent in opponents:
            paths.extend(run_dir for _, run_dir in opponent_run_dirs(opponent))
    return paths


def missing_stage2_inputs() -> List[str]:
    """The Stage 2 inputs that do not exist (PROJECT_ROOT-relative)."""
    return [_project_rel(p) for p in stage2_input_paths() if not p.exists()]


def iter_all_rounds():
    for category, opponents in CATEGORIES.items():
        for opponent in opponents:
            for seed_label, run_dir in opponent_run_dirs(opponent):
                for bucket, ridx, path in round_csv_paths(run_dir, opponent):
                    yield category, opponent, seed_label, bucket, ridx, path


def process_round(path: Path, category: str, opponent: str, seed_label: str, bucket: str,
                   ridx: int, vmax_interp, pools: Dict[str, Dict[str, list]],
                   round_rows: List[dict], counters: Dict) -> None:
    df = pd.read_csv(path, usecols=NEEDED_COLS)
    n = len(df)
    counters["n_rounds"] += 1
    counters["n_ticks_total"] += n

    if n < 2:
        counters["n_rounds_too_short"] += 1
        round_rows.append(dict(
            category=category, opponent=opponent, seed=seed_label, dist_bucket=bucket,
            round_idx=ridx, path=_project_rel(path), n_ticks=n, t_round_s=float("nan"),
            n_far_ticks=0, t_far_s=0.0, frac_far=float("nan"),
            t_closure_le0_s=0.0, frac_closure_le0_within_far=float("nan"),
            es_trend_slope_mps=float("nan"), es_trend_endpoint_mps=float("nan"),
        ))
        return

    dist = df["distance_m"].to_numpy()
    t = df["t"].to_numpy()
    t_round_s = float(t[-1] + DT_S)  # t[0] is DT_S (tick 1 is the first post-step row); matches round_time_s in json to within 1 tick

    far_mask_all = dist > MAX_M
    n_far_all = int(far_mask_all.sum())
    t_far_s = n_far_all * DT_S

    sel = far_mask_all[:-1]
    idx_sel = np.nonzero(sel)[0]
    if far_mask_all[-1]:
        counters["n_dropped_no_next_row"] += 1

    es_trend_slope = float("nan")
    es_trend_endpoint = float("nan")
    t_closure_le0_s = 0.0
    frac_closure_le0 = float("nan")

    if len(idx_sel) > 0:
        nxt = idx_sel + 1
        closure_fd = -(dist[nxt] - dist[idx_sel]) / DT_S
        t_closure_le0_s = float((closure_fd <= 0).sum() * DT_S)
        frac_closure_le0 = t_closure_le0_s / (len(idx_sel) * DT_S)

        vt_mps = df["a_own_vt_fps"].to_numpy()[nxt] * FT2M
        vc_kt = df["a_own_vc_fps"].to_numpy()[nxt] * KT_PER_FPS
        alt_m = df["a_own_alt_ft"].to_numpy()[nxt] * FT2M
        nz = df["a_own_g_acc"].to_numpy()[nxt]
        throttle = df["a_throttle"].to_numpy()[nxt]
        own_vn = df["a_own_vn_fps"].to_numpy()[nxt] * FT2M
        own_ve = df["a_own_ve_fps"].to_numpy()[nxt] * FT2M
        own_vd = df["a_own_vd_fps"].to_numpy()[nxt] * FT2M
        climb_mps = -own_vd
        Es = alt_m + (vt_mps ** 2) / (2.0 * G_MPS2)

        v_max_h, n_below, n_above = vmax_interp(alt_m)
        counters["n_alt_below_table"] += n_below
        counters["n_alt_above_table"] += n_above
        v_ratio = vt_mps / v_max_h

        own_lat = np.radians(df["a_own_lat_deg"].to_numpy()[nxt])
        own_lon = np.radians(df["a_own_lon_deg"].to_numpy()[nxt])
        en_lat = np.radians(df["a_enemy_lat_deg"].to_numpy()[nxt])
        en_lon = np.radians(df["a_enemy_lon_deg"].to_numpy()[nxt])
        en_alt_m = df["a_enemy_alt_ft"].to_numpy()[nxt] * FT2M
        en_vn = df["a_enemy_vn_fps"].to_numpy()[nxt] * FT2M
        en_ve = df["a_enemy_ve_fps"].to_numpy()[nxt] * FT2M
        en_vd = df["a_enemy_vd_fps"].to_numpy()[nxt] * FT2M

        los_n = (en_lat - own_lat) * EARTH_R
        los_e = (en_lon - own_lon) * EARTH_R * np.cos(own_lat)
        los_d = alt_m - en_alt_m
        range_m = np.sqrt(los_n ** 2 + los_e ** 2 + los_d ** 2)
        range_safe = np.where(range_m > 1e-6, range_m, 1.0)
        los_hat_n, los_hat_e, los_hat_d = los_n / range_safe, los_e / range_safe, los_d / range_safe

        v_own_los = los_hat_n * own_vn + los_hat_e * own_ve + los_hat_d * own_vd
        v_enemy_los = los_hat_n * en_vn + los_hat_e * en_ve + los_hat_d * en_vd
        closure_los = v_own_los - v_enemy_los
        own_speed = np.sqrt(own_vn ** 2 + own_ve ** 2 + own_vd ** 2)
        own_speed_safe = np.where(own_speed > 1e-6, own_speed, 1.0)
        los_eff = v_own_los / own_speed_safe
        excess_speed = own_speed - v_own_los

        # sanity checks (accumulated, reported once in manifest.json)
        range_diff = np.abs(range_m - dist[idx_sel])
        counters["range_diff_abs_max"] = max(counters["range_diff_abs_max"], float(range_diff.max()))
        closure_absdiff = np.abs(closure_fd - closure_los)
        counters["closure_fd_vs_los_absdiff_sum"] += float(closure_absdiff.sum())
        counters["closure_fd_vs_los_absdiff_max"] = max(
            counters["closure_fd_vs_los_absdiff_max"], float(closure_absdiff.max()))
        counters["closure_n"] += len(idx_sel)
        nowind_diff = np.abs(own_speed - vt_mps)
        counters["nowind_check_max_diff_mps"] = max(counters["nowind_check_max_diff_mps"], float(nowind_diff.max()))

        pools[category]["vt_mps"].append(vt_mps)
        pools[category]["vc_kt"].append(vc_kt)
        pools[category]["alt_m"].append(alt_m)
        pools[category]["v_ratio"].append(v_ratio)
        pools[category]["throttle"].append(throttle)
        pools[category]["nz"].append(nz)
        pools[category]["climb_mps"].append(climb_mps)
        pools[category]["Es"].append(Es)
        pools[category]["closure_fd"].append(closure_fd)
        pools[category]["closure_los"].append(closure_los)
        pools[category]["v_own_los"].append(v_own_los)
        pools[category]["v_enemy_los"].append(v_enemy_los)
        pools[category]["los_eff"].append(los_eff)
        pools[category]["excess_speed"].append(excess_speed)
        pools[category]["own_speed"].append(own_speed)

        if len(idx_sel) >= 60:
            t_sel = t[idx_sel]
            es_trend_slope = float(np.polyfit(t_sel, Es, 1)[0])
            dt_span = t_sel[-1] - t_sel[0]
            es_trend_endpoint = float((Es[-1] - Es[0]) / dt_span) if dt_span > 1e-6 else float("nan")
        else:
            counters["n_rounds_far_segment_lt_1s"] += 1

    round_rows.append(dict(
        category=category, opponent=opponent, seed=seed_label, dist_bucket=bucket,
        round_idx=ridx, path=_project_rel(path), n_ticks=n, t_round_s=t_round_s,
        n_far_ticks=n_far_all, t_far_s=t_far_s,
        frac_far=(t_far_s / t_round_s if t_round_s > 0 else float("nan")),
        t_closure_le0_s=t_closure_le0_s, frac_closure_le0_within_far=frac_closure_le0,
        es_trend_slope_mps=es_trend_slope, es_trend_endpoint_mps=es_trend_endpoint,
    ))


def pctiles_row(label: str, arr: np.ndarray) -> dict:
    d = pctiles(arr)
    d["field"] = label
    return d


def concat_pools(pools: Dict[str, Dict[str, list]]) -> Dict[str, Dict[str, np.ndarray]]:
    cat_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    for cat, fields in pools.items():
        cat_arrays[cat] = {
            f: (np.concatenate(chunks) if chunks else np.array([])) for f, chunks in fields.items()
        }
    return cat_arrays


def build_pooled_all_ticks_table(cat_arrays: Dict[str, Dict[str, np.ndarray]], ceiling_df: pd.DataFrame,
                                  out_dir: Path) -> pd.DataFrame:
    """All 6 categories' selected far-range ticks merged into one pool
    (NOT a per-category average) -- answers "what's the v/v_max distribution
    across every far-range tick", as opposed to t1's per-category breakdown.
    Also reports two sensitivity variants against the (noisy/unconverged,
    see docs/diagnosis-speed-ceiling-2026-10-04.md §0.4/§5) 200/500/1000 m
    ceiling points, to check whether that measurement noise changes the
    pooled conclusion; see make_vmax_interp_sensitivity_v1/_v2 docstrings
    for exactly what each variant changes and why they affect different
    tick fractions. ``out_dir``: as for ``run_ceiling_sweep``."""
    require_claimed_out_dir(out_dir)
    vt_all =np.concatenate([a["vt_mps"] for a in cat_arrays.values()]) if cat_arrays else np.array([])
    alt_all = np.concatenate([a["alt_m"] for a in cat_arrays.values()]) if cat_arrays else np.array([])
    v_ratio_all = np.concatenate([a["v_ratio"] for a in cat_arrays.values()]) if cat_arrays else np.array([])
    v_max_base, _, _ = make_vmax_interp(ceiling_df)(alt_all)

    def row(variant: str, v_ratio_arr: np.ndarray, v_max_arr: np.ndarray) -> dict:
        p = pctiles(v_ratio_arr)
        frac_affected = (
            float((~np.isclose(v_max_arr, v_max_base, rtol=0, atol=1e-6)).mean())
            if len(v_max_arr) else float("nan")
        )
        return {
            "variant": variant, "n_ticks": int(len(v_ratio_arr)),
            "v_ratio_p10": p.get("p10"), "v_ratio_median": p.get("median"),
            "v_ratio_mean": p.get("mean"), "v_ratio_p90": p.get("p90"),
            "frac_v_ratio_ge_0.95": float((v_ratio_arr >= 0.95).mean()) if len(v_ratio_arr) else float("nan"),
            "frac_ticks_with_different_v_max": frac_affected,
        }

    rows = [row("measured_ceiling_all_ticks_pooled", v_ratio_all, v_max_base)]

    sens_v1 = make_vmax_interp_sensitivity_v1(ceiling_df)
    v_max_v1, _, _ = sens_v1(alt_all)
    rows.append(row("sensitivity_v1_tickwise_pin_lt1000m_360mps", vt_all / v_max_v1, v_max_v1))

    sens_v2 = make_vmax_interp_sensitivity_v2(ceiling_df)
    v_max_v2, _, _ = sens_v2(alt_all)
    rows.append(row("sensitivity_v2_table_edit_200_500_1000m_to_360mps_reinterp", vt_all / v_max_v2, v_max_v2))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "t1b_speed_ceiling_all_ticks_pooled.csv", index=False)
    return df


def build_category_tables(cat_arrays: Dict[str, Dict[str, np.ndarray]], round_df: pd.DataFrame, out_dir: Path) -> dict:
    """Writes t1/t2/t3/t3b/t4 into ``out_dir``: as for ``run_ceiling_sweep``,
    a claimed, still running output directory only."""
    require_claimed_out_dir(out_dir)
    # ---- t1: speed ceiling -------------------------------------------------
    t1_rows = []
    for cat, arrs in cat_arrays.items():
        n = len(arrs["vt_mps"])
        row = {"category": cat, "n_ticks": n}
        for f in ("vt_mps", "vc_kt", "v_ratio"):
            p = pctiles(arrs[f])
            for k in ("p10", "median", "mean", "p90"):
                row[f"{f}_{k}"] = p.get(k)
        row["frac_v_ratio_ge_0.95"] = float((arrs["v_ratio"] >= 0.95).mean()) if n else float("nan")
        t1_rows.append(row)
    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(out_dir / "t1_speed_ceiling_by_category.csv", index=False)

    # ---- t2: throttle / nz / climb rate / Es trend -------------------------
    t2_rows = []
    for cat, arrs in cat_arrays.items():
        n = len(arrs["vt_mps"])
        row = {"category": cat, "n_ticks": n}
        for f in ("throttle",):
            p = pctiles(arrs[f])
            for k in ("p10", "median", "mean", "p90"):
                row[f"{f}_{k}"] = p.get(k)
        abs_nz = np.abs(arrs["nz"]) if n else arrs["nz"]
        p = pctiles(abs_nz)
        for k in ("p10", "median", "mean", "p90"):
            row[f"abs_nz_{k}"] = p.get(k)
        p = pctiles(arrs["climb_mps"])
        for k in ("p10", "median", "mean", "p90"):
            row[f"climb_mps_{k}"] = p.get(k)
        row["frac_climbing"] = float((arrs["climb_mps"] > 0).mean()) if n else float("nan")
        p = pctiles(arrs["Es"])
        for k in ("p10", "median", "mean", "p90"):
            row[f"Es_{k}"] = p.get(k)
        sub = round_df[(round_df["category"] == cat) & round_df["es_trend_slope_mps"].notna()]
        row["n_rounds_with_es_trend"] = len(sub)
        if len(sub):
            row["es_trend_slope_mps_median"] = float(sub["es_trend_slope_mps"].median())
            row["es_trend_slope_mps_p10"] = float(sub["es_trend_slope_mps"].quantile(0.10))
            row["es_trend_slope_mps_p90"] = float(sub["es_trend_slope_mps"].quantile(0.90))
            row["frac_rounds_es_increasing"] = float((sub["es_trend_slope_mps"] > 0).mean())
        t2_rows.append(row)
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(out_dir / "t2_throttle_energy_by_category.csv", index=False)

    # ---- t3: LOS efficiency / closure decomposition ------------------------
    t3_rows = []
    for cat, arrs in cat_arrays.items():
        n = len(arrs["vt_mps"])
        row = {"category": cat, "n_ticks": n}
        for f in ("closure_fd", "closure_los", "v_own_los", "v_enemy_los", "los_eff",
                  "excess_speed", "own_speed"):
            p = pctiles(arrs[f])
            for k in ("p10", "median", "mean", "p90"):
                row[f"{f}_{k}"] = p.get(k)
        if n:
            theoretical_closure = arrs["own_speed"] - arrs["v_enemy_los"]
            row["theoretical_closure_median"] = float(np.median(theoretical_closure))
            row["theoretical_minus_actual_median"] = float(
                np.median(theoretical_closure) - np.median(arrs["closure_los"]))
            row["theoretical_minus_actual_per_tick_median"] = float(
                np.median(theoretical_closure - arrs["closure_los"]))
            row["frac_closure_le0"] = float((arrs["closure_fd"] <= 0).mean())
        t3_rows.append(row)
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(out_dir / "t3_los_efficiency_by_category.csv", index=False)

    # ---- t3b: conditional on whether distance is opening or closing at that
    # tick (closure_fd<=0 vs >0) -- does "not closing" line up more with "at
    # the speed ceiling" (high v_ratio) or "not aimed at LOS" (low los_eff)?
    t3b_rows = []
    for cat, arrs in cat_arrays.items():
        n = len(arrs["vt_mps"])
        if n == 0:
            continue
        opening = arrs["closure_fd"] <= 0
        for label, mask in (("closure_le0_opening", opening), ("closure_gt0_closing", ~opening)):
            sub_n = int(mask.sum())
            row = {"category": cat, "subset": label, "n_ticks": sub_n,
                   "frac_of_category": sub_n / n if n else float("nan")}
            for f in ("v_ratio", "los_eff", "excess_speed", "own_speed", "v_own_los", "v_enemy_los"):
                p = pctiles(arrs[f][mask])
                for k in ("p10", "median", "mean", "p90"):
                    row[f"{f}_{k}"] = p.get(k)
            row["frac_v_ratio_ge_0.95"] = float((arrs["v_ratio"][mask] >= 0.95).mean()) if sub_n else float("nan")
            t3b_rows.append(row)
    t3b = pd.DataFrame(t3b_rows)
    t3b.to_csv(out_dir / "t3b_los_speed_by_closure_sign.csv", index=False)

    # ---- t4: time budget (round-level, then aggregated by category) -------
    round_df.to_csv(out_dir / "t4_time_budget_by_round.csv", index=False)
    t4_rows = []
    for cat in CATEGORIES:
        sub = round_df[round_df["category"] == cat]
        row = {"category": cat, "n_rounds": len(sub)}
        row["t_round_s_sum"] = float(sub["t_round_s"].sum())
        row["t_far_s_sum"] = float(sub["t_far_s"].sum())
        row["t_far_s_median_per_round"] = float(sub["t_far_s"].median()) if len(sub) else float("nan")
        row["frac_far_median_per_round"] = float(sub["frac_far"].median()) if len(sub) else float("nan")
        row["frac_closure_le0_within_far_median_per_round"] = (
            float(sub["frac_closure_le0_within_far"].median()) if sub["frac_closure_le0_within_far"].notna().any()
            else float("nan")
        )
        row["t_closure_le0_s_sum"] = float(sub["t_closure_le0_s"].sum())
        row["overall_frac_closure_le0_within_far"] = (
            row["t_closure_le0_s_sum"] / row["t_far_s_sum"] if row["t_far_s_sum"] > 0 else float("nan")
        )
        t4_rows.append(row)
    t4 = pd.DataFrame(t4_rows)
    t4.to_csv(out_dir / "t4_time_budget_by_category.csv", index=False)

    return {"t1": t1, "t2": t2, "t3": t3, "t4": t4}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="diagnose_speed_ceiling.py", allow_abbrev=False,
        description="Stage 1: level-flight v_max(h) sweep (16 altitudes x 250/450 kt starts, 1200 s each, "
                    "full throttle). Stage 2: the 10-04 far-range analysis against that table. Plant, fuel "
                    "mode, gear mode and output directory are required (Freeze Gate C).",
    )
    add_plant_arguments(ap, out_aliases=("--out-dir",))
    ap.add_argument(
        "--ceiling-only", action="store_true",
        help="run Stage 1 only. Stage 2 analyses the 10-04 games, flown on the old aircraft, and runs only "
             "with --plant official_fdm --fuel-mode legacy_fdm --gear-mode legacy_fdm",
    )
    return ap


def _ceiling_ic_meaning(spec: PlantSpec) -> str:
    if spec.plant == "host_exact":
        return ("host_exact writes ic/vc-kts last, after the altitude: 250/450 kt are the true CAS at each altitude, "
                "so the start TAS grows with altitude (plant_log.initial_vt_mps). This is not the meaning the "
                "10-04 table's starts had.")
    return ("official_fdm writes ic/vc-kts before the altitude (the old vc-first meaning of the 10-04 "
            "table): 250/450 kt are not the CAS at the altitude. The calibration note above arena/sim.py's "
            "_CAS_KTS_FROM_TAS_MPS_QUAD_A measured the resulting TAS to depend on the value alone, not on the "
            "altitude, for 440-660 kt at 8,000-22,000 ft only; outside that range (the 250 kt starts, and "
            "altitudes below 8,000 ft or above 22,000 ft) this is an assumption, not a measurement. "
            "plant_log.initial_vt_mps has the measured start TAS of every run.")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    spec = spec_from_args(args)
    run_stage2 = not args.ceiling_only
    if run_stage2:
        # Both checks come before --out is created: a refusal writes nothing.
        if spec != STAGE2_SPEC:
            ap.error("Stage 2 analyses the 10-04 games, flown on the old aircraft, so it runs only with "
                     "--plant official_fdm --fuel-mode legacy_fdm --gear-mode legacy_fdm; pass "
                     "--ceiling-only to run the Stage 1 sweep alone")
        missing = missing_stage2_inputs()
        if missing:
            ap.error("Stage 2 inputs not found (nothing was written): " + ", ".join(missing)
                     + "; pass --ceiling-only to run the Stage 1 sweep alone")
    manifest = RunManifest(tool_file=__file__, argv=sys.argv[1:] if argv is None else argv, spec=spec,
                           sim_hz=SIM_HZ)
    out_dir = prepare_out_dir(args.out, manifest)
    announce("diagnose_speed_ceiling", spec, out_dir)
    manifest.update(
        stages="1+2" if run_stage2 else "1 (--ceiling-only)",
        ic={
            "lat_deg": ORIGIN_LAT_DEG, "lon_deg": ORIGIN_LON_DEG, "psi_deg": INIT_HEADING_DEG,
            "alt_m": list(CEILING_ALTS_M),
            "init_cas_kt": {"low": CEILING_INIT_CAS_LOW_KT, "high": CEILING_INIT_CAS_HIGH_KT},
            "init_cas_meaning": _ceiling_ic_meaning(spec),
        },
        settings={
            "run_s": CEILING_RUN_S, "converge_window_s": CEILING_CONVERGE_WINDOW_S,
            "converged_if_window_mean_change_below_mps": 0.1, "log_hz": 10, "throttle_cmd": 1.0,
            "rudder_cmd": 0.0, "gamma_target_deg": 0.0,
        },
        calibration="none: every run starts at the fixed ic/vc-kts value (250 or 450 kt), no TAS calibration",
        controller_gains={"roll": asdict(RollController()), "gamma": asdict(GammaController())},
        stage2_inputs=[_project_rel(p) for p in stage2_input_paths()] if run_stage2 else None,
    )
    try:
        _run(spec, out_dir, run_stage2, manifest)
    except BaseException as exc:
        manifest.fail(exc)
        raise
    manifest.finish()


def _run(spec: PlantSpec, out_dir: Path, run_stage2: bool, run_manifest: RunManifest) -> None:
    require_claimed_out_dir(out_dir)  # writes the Stage 1 and Stage 2 outputs
    t_start = time.time()

    if run_stage2:
        # cross-check DT_S against an actual round CSV's 't' column, once (same
        # practice as tools/diagnose_energy_0929b.py's module docstring).
        sample_t = pd.read_csv(PROJECT_ROOT / STAGE2_SAMPLE_ROUND, usecols=["t"])["t"].to_numpy()
        dt_measured = float(np.median(np.diff(sample_t)))

    plant_log: List[Dict] = []
    ceiling_df = run_ceiling_sweep(out_dir, spec=spec, plant_log=plant_log)
    model = same_aircraft_model([entry.pop("aircraft_model") for entry in plant_log])
    run_manifest.update(aircraft_model=model, plant_log=plant_log)
    if not run_stage2:
        print(ceiling_df.to_string(index=False))
        print(f"\nWrote outputs to {out_dir}")
        return

    vmax_interp = make_vmax_interp(ceiling_df)

    pools = {cat: {f: [] for f in POOL_FIELDS} for cat in CATEGORIES}
    round_rows: List[dict] = []
    counters = {
        "n_rounds": 0, "n_ticks_total": 0, "n_rounds_too_short": 0,
        "n_dropped_no_next_row": 0, "n_alt_below_table": 0, "n_alt_above_table": 0,
        "range_diff_abs_max": 0.0, "closure_fd_vs_los_absdiff_sum": 0.0,
        "closure_fd_vs_los_absdiff_max": 0.0, "closure_n": 0,
        "nowind_check_max_diff_mps": 0.0, "n_rounds_far_segment_lt_1s": 0,
    }

    manifest_rounds_used = []
    for category, opponent, seed_label, bucket, ridx, path in iter_all_rounds():
        process_round(path, category, opponent, seed_label, bucket, ridx, vmax_interp,
                       pools, round_rows, counters)
        manifest_rounds_used.append({
            "category": category, "opponent": opponent, "seed": seed_label,
            "dist_bucket": bucket, "round_idx": ridx, "path": _project_rel(path),
        })

    round_df = pd.DataFrame(round_rows)
    cat_arrays = concat_pools(pools)
    tables = build_category_tables(cat_arrays, round_df, out_dir)
    pooled_table = build_pooled_all_ticks_table(cat_arrays, ceiling_df, out_dir)

    rounds_used_df = pd.DataFrame(manifest_rounds_used)
    rounds_used_df.to_csv(out_dir / "rounds_used.csv", index=False)

    n_total_selected_ticks = sum(len(v["vt_mps"]) for v in cat_arrays.values())

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": time.time() - t_start,
        "max_m_threshold": MAX_M,
        "dt_s_constant": DT_S,
        "dt_s_measured_from_sample_round": dt_measured,
        "n_rounds_processed": counters["n_rounds"],
        "n_rounds_too_short": counters["n_rounds_too_short"],
        "n_ticks_total_all_rows": counters["n_ticks_total"],
        "n_selected_far_ticks_total": n_total_selected_ticks,
        "n_dropped_no_next_row": counters["n_dropped_no_next_row"],
        "n_rounds_far_segment_lt_1s_for_es_trend": counters["n_rounds_far_segment_lt_1s"],
        "ceiling_table_alt_range_m": [min(CEILING_ALTS_M), max(CEILING_ALTS_M)],
        "n_selected_ticks_alt_below_ceiling_table_range": counters["n_alt_below_table"],
        "n_selected_ticks_alt_above_ceiling_table_range": counters["n_alt_above_table"],
        "sanity_range_vs_distance_m_max_abs_diff_m": counters["range_diff_abs_max"],
        "sanity_closure_fd_vs_closure_los_max_abs_diff_mps": counters["closure_fd_vs_los_absdiff_max"],
        "sanity_closure_fd_vs_closure_los_mean_abs_diff_mps": (
            counters["closure_fd_vs_los_absdiff_sum"] / counters["closure_n"] if counters["closure_n"] else None
        ),
        "sanity_no_wind_check_max_abs_diff_mps": counters["nowind_check_max_diff_mps"],
        "categories": {cat: opponents for cat, opponents in CATEGORIES.items()},
        "n_rounds_by_category": {
            cat: int((round_df["category"] == cat).sum()) for cat in CATEGORIES
        } if len(round_df) else {},
        # Freeze Gate C: the plant the ceiling table (Stage 1) was measured on.
        "physics": {
            "plant": spec.plant, "fuel_mode": spec.fuel_mode, "gear_mode": spec.gear_mode,
            "purpose": spec.purpose, "run_manifest": MANIFEST_NAME,
        },
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
