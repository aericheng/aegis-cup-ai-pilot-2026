"""BfmV1Agent: engineering scaffold for v1 (docs/bfm-v1-diagnosis.md §4).

This file is a **copy of ``arena/agents/bfm_v0.py``** (``bfm_v0.py`` itself is
never modified -- it stays the A/B baseline) with five boolean switches added
to the config, all defaulting to ``False``. With every switch ``False``,
``BfmV1Agent`` must compute *bit-for-bit* the same actions as ``BfmV0Agent``
on the same obs sequence (see ``tests/test_bfm_v1.py``'s equivalence test) --
this file changes no v0 numerics, it only adds optional interception points.

Turning a switch on routes that piece of the control law through a ``_hook_*``
method on ``_BfmV1Core`` instead. Hook bodies are the user's own work
(2026-09-25/26: merge_break, merge_lag, far_throttle (pass-through),
coarse_lead and rudder written by the user; g_loop still raises
``NotImplementedError``). Current baseline spec is recorded in TASK-STATE.md
§2j (V1_BASE_0926).

Switches -> diagnosis §4 suggestion -> hook (see each hook's own docstring
for the exact call-site inputs/outputs):

    far_throttle_v1  -> §4 建議 1 (遠距/追趕油門不被站位邏輯節流) -> _hook_far_throttle
    g_loop_v1        -> §4 建議 2 (target_g 與實際 G 落差)        -> _hook_g_loop
    coarse_lead_v1   -> §4 建議 3 (粗追階段更積極的前置/落後追蹤) -> _hook_coarse_lead
    merge_lag_v1     -> §4 建議 4 (merge 後轉尾追)                -> _hook_merge_lag
    use_rudder       -> (獨立開關，不對應 §4 任何一條)            -> _hook_rudder

Full switch/hook/mode-label reference: docs/bfm-v1-scaffold.md.

State rule (read this before implementing any hook): any cross-tick
accumulator/integral/memory a hook needs belongs *only* in ``self._state``
(a plain dict), and ``self._state`` is only ever (re)created inside
``_BfmV1Core.reset()`` -- never in ``__init__``. Reason: ``player/
player_bfm.py``'s start gate (announcement §6.2) only calls ``agent.reset()``
once lat/lon has actually started changing from the round's own init packet
-- not at process start, not at every UDP packet -- so any state seeded in
``__init__`` would silently survive across a round boundary the competition
protocol expects to be a hard reset. ``tests/test_bfm_v1.py`` has a
regression test for this (same instance, two rounds, second round's output
must match a fresh instance).

Mode label rule: every ``_BfmV1Core.act()`` call sets ``self.mode`` (a
plain ``str``) before returning, so per-tick CSV logging (``arena/match.py``
-> ``arena/logging.py`` ``mode_a``/``mode_b`` columns) can show which branch
ran. ``mode`` is a "+"-joined tag list, built in code order:

    base:      "merge_break" | "fine" | "coarse"
    modifiers: "lag_range" (g.range_m < cfg.lag_range_m)
               "alt_no_dive" (own_alt_m < cfg.alt_no_dive_m)
               "alt_hard_climb" (own_alt_m < cfg.alt_hard_climb_m)
               "coarse_lead_v1" (cfg.coarse_lead_v1 and coarse mode)
               "merge_lag_v1" (cfg.merge_lag_v1, non-merge-break branch)
               "g_loop_v1" (cfg.g_loop_v1)
               "far_throttle_v1" (cfg.far_throttle_v1)
               "rudder_v1" (cfg.use_rudder)

A "*_v1" modifier means *that hook was consulted this tick* (the switch was
on and the call site was reached) -- it does NOT mean the hook actually
overrode anything; once a hook is implemented for real, whether it chose to
intervene or pass through is a decision for that hook's own docstring/tests
to describe, this framework only guarantees "consulted" is reported
honestly and mechanically (same boolean the code branches on, not a guess).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .. import geometry as geo
from .base import Agent, InitInfo
from .directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN, RUDDER_YAW_SIGN
from .safety import SafetyConfig, SafetyWrapper

KT_PER_FPS = 1.0 / 1.68781


@dataclass
class BfmV1Config:
    # Roll-and-pull (§1b step 2). Values unchanged from BfmV0Config -- see
    # bfm_v0.py for the tuning history behind each default.
    lead_time_s: float = 0.5
    fine_track_deg: float = 3.0
    roll_kp: float = 1.0 / 90.0
    roll_kd: float = 0.15
    roll_kp_fine: float = 1.0 / 120.0
    roll_kd_fine: float = 0.30
    elev_full_deg: float = 20.0
    g_target_fine_min: float = 1.3
    g_target_fine_max: float = 2.5
    g_target_max: float = 6.5
    elev_g_kp: float = 0.16

    # Range management (§1b step 3). See bfm_v0.py BfmV0Config for the full
    # station-keeping-vs-stopping-distance rationale.
    standoff_m: float = 300.0
    station_tau_s: float = 10.0
    max_closure_mps: float = 80.0
    station_base_throttle: float = 0.5
    station_kp: float = 0.01
    safe_decel_mps2: float = 3.5
    lag_range_m: float = 150.0

    # Merge-break (B4 self-play investigation, docs/bfm-v0-progress.md). See
    # bfm_v0.py BfmV0Config for the full tuning history of this warning
    # window -- unchanged here; v1's merge_lag_v1 switch (below) is a
    # *different*, later-stage behavior (what to do once the merge is
    # already past), not a replacement of this warning/break mechanism.
    merge_break_warning_s: float = 5.0
    merge_break_safety_radius_m: float = 50.0

    # Altitude (§1b step 4). Unchanged from BfmV0Config.
    alt_no_dive_m: float = 1000.0
    alt_hard_climb_m: float = 900.0
    alt_hard_climb_pull: float = 0.7
    alt_hard_climb_roll_kp: float = 1.0 / 60.0
    alt_hard_climb_roll_kd: float = 0.15

    # --- v1 scaffold switches (docs/bfm-v1-diagnosis.md §4) -----------------
    # All default False. With every switch False, BfmV1Agent must be
    # bit-for-bit identical to BfmV0Agent (tests/test_bfm_v1.py equivalence
    # test) -- these fields only gate whether a _hook_* method gets called;
    # they carry no numeric behavior of their own.

    far_throttle_v1: bool = False
    """§4 建議 1: 遠距/追趕時油門不被 300 m 站位邏輯節流。Hook: _hook_far_throttle."""

    g_loop_v1: bool = False
    """§4 建議 2: 提高/改良 G 追蹤律，縮小 target_g 與實際 G 的落差。Hook: _hook_g_loop."""

    g_loop_v2: bool = False
    """2026-09-28 使用者 V2：只在 off_boresight_actual_deg < g_loop_ta 時加俯仰率阻尼，
    錐外完全不介入。Hook: _hook_g_loop（與 g_loop_v1 共用；兩者都開時走 v1）。"""
    g_loop_kd: float = 0.3
    """g_loop_v2 的阻尼係數（elevator / (rad/s)）。"""
    g_loop_ta: float = 5.0
    """g_loop_v2 的作用門檻（deg，off_boresight_actual_deg 小於此值才介入）。"""

    g_loop_v3: bool = False
    """2026-09-29 使用者 V3：TA < 3° 才介入；TA < 1.5° 時拉桿指令乘上 TA/1.5 衰減，
    再加 kd_q=0.8 的俯仰率阻尼。Hook: _hook_g_loop（g_loop_v1／v2 任一開啟時優先走它們）。"""

    coarse_lead_v1: bool = False
    """§4 建議 3: 粗追階段（未進 fine_track_deg）改用更積極的前置/落後追蹤。
    Hook: _hook_coarse_lead（呼叫點在 compute_geometry 內部）。"""

    merge_lag_v1: bool = False
    """§4 建議 4: 偵測到剛通過近距高 AA（merge 後）時切換到落後追蹤，避免反覆
    大距離 merge-overshoot。Hook: _hook_merge_lag。"""

    merge_break_v1: bool = False
    """交會脫離分支（v0 的 merge-break：time_to_cpa_s／predicted_miss_m 觸發、
    提早 return）。2026-09-25 eval_gate --quick 自打 9000 ft 相撞局最後 3 s
    （1117 m → 12 m）雙方全程都在這個分支裡，_hook_merge_lag 在此分支不會被
    呼叫。Hook: _hook_merge_break。"""

    use_rudder: bool = False
    """方向舵開關，獨立於 diagnosis §4（v0 從未輸出非零 rudder，恆為 0.0）。
    Hook: _hook_rudder。False 時 rudder 恆為 0.0，同 v0。"""
    rudder_beta_kp: float = 0.5
    """_hook_rudder 消側滑增益（9/25 原式的 kp_rudder=0.5，10-04 改為可設定，
    預設值不變）。"""
    rudder_az_kp: float = 0.0
    """_hook_rudder 近距橫向對準增益（2026-10-04 使用者設計）。
    off_boresight_actual_deg < 1.5 時 rudder = az_deg*rudder_az_kp*RUDDER_YAW_SIGN
    （az = 真實視線在機體座標的左右夾角，+＝目標在右），取代消側滑項。
    預設 0.0 時與 9/25 版逐位元相同。"""

    # --- geometric_intercept（2026-10-04 使用者設計，Claude 只接線）------
    geometric_intercept: bool = False
    """使用者設計的幾何截擊律。True 時：每個 tick（含 merge_break 分支）都
    把 obs 餵給 ``tools/predictors/kinematic_predictor.py``；非 merge_break
    分支、且 ``g.range_m > intercept_min_dist_m`` 時，在高度守衛**之後**
    以 ``_hook_geometric_intercept`` 的輸出覆寫 aileron／elevator（油門、
    方向舵不變）。兩個接線位置都是使用者 10-04 指定。Hook:
    _hook_geometric_intercept。"""
    pred_horizon_s: float = 1.0
    intercept_min_dist_m: float = 1000.0
    k_roll: float = 1.5
    k_pitch: float = 2.0
    dynamic_horizon: bool = False
    """geometric_intercept V2（2026-10-04 使用者設計，Claude 只接線）。True 時
    預測視距改為 ``clip(g.range_m / 2000, 0.3, 1.5)`` 秒，取代
    ``pred_horizon_s``；只在 geometric_intercept=True 時有作用。"""

    # --- gated_gi_v33（2026-10-16 使用者設計 V3.3，Claude 只接線）--------
    gated_gi_v33: bool = False
    """V3.3 threat-aware gated GI2。True 時（須 geometric_intercept=True，否則
    RuntimeError）：平常走 base；在原 GI 那一段（非 merge_break、
    ``g.range_m > intercept_min_dist_m``）把 aileron／elevator 改成
    ``base + w * (GI2 - base)``，base＝進入該段前（高度守衛之後）的值，
    GI2＝``_hook_geometric_intercept`` 的輸出；油門、方向舵、merge_break、
    高度守衛、SafetyWrapper 不變。w＝own-TA gate × adv gate，見
    ``gi_v33_*`` 函式。預設 False 時與沒有這個欄位的版本逐位元相同。"""
    gated_gi_margin_deg: float = 0.0
    """V3.3 adv gate 的 M（度）：adv ≤ M → 0；M..M+20 → smoothstep；≥ M+20 → 1。"""

    # --- fine_pi_control（2026-10-04 使用者設計，Claude 只接線）----------
    fine_pi_control: bool = False
    """使用者設計的 fine 追瞄 PI 律。True 時每個非 merge_break tick 呼叫
    ``_hook_fine_pi_tracking``：off_boresight_actual_deg < 3.0 時以
    ``0.3*e + fine_ki*∫e + 0.8*q``（e = nz − (1.3 + TA/3*1.2)，elevator 負＝拉）
    取代 g_loop 算出的 elevator（不套用 g_loop_v3 的 TA<1.5° 衰減）；
    ≥ 3.0 時積分歸零。位置在高度守衛**之前**（使用者 10-04 裁決），阻尼
    符號同 g_loop_v3 的 +0.8q（使用者 10-04 裁決，草稿寫 −0.8q 視為筆誤）。"""
    fine_ki: float = 0.5
    fine_integral_clip: float = 1.0

    # --- fine_pd_control（2026-10-04 使用者設計，Claude 只接線）----------
    fine_pd_control: bool = False
    """使用者設計的 fine 追瞄 PD 律。True 時 off_boresight_actual_deg < 3.0
    以 ``fine_kp*e + fine_kd*q``（e = nz − (1.3 + TA/3*1.2)，q = obs[10]，
    elevator 負＝拉，+kd·q 為機頭上仰時推桿）取代 g_loop 算出的 elevator；
    無積分、無 TA<1.5° 衰減。位置同 fine_pi_control（高度守衛之前）。
    與 fine_pi_control 互斥（兩者同開時 act() 拋錯）。Hook:
    _hook_fine_pd_tracking。"""
    fine_kp: float = 2.0
    fine_kd: float = 0.0

    # --- RL 接手點（docs/rl-spec.md §1/§2，2026-09-30 使用者裁決）--------
    # 兩個開關皆預設 False；False 時 act() 完全不讀取下面兩個欄位與
    # _BfmV1Core.set_rl_action() 存的值，行為與其他開關全 False 時位元相同
    # （tests/test_bfm_v1.py 的既有 equivalence test 覆蓋這點）。

    rl_tracking: bool = False
    """docs/rl-spec.md §1：True 時，coarse/fine 追擊律原本的 target_g 分段
    公式、滾轉誤差來源（compute_geometry 的前置瞄準點）、以及近距軟化
    （lag_range_m）全部不用，改用外部（RL env）透過
    ``_BfmV1Core.set_rl_action()`` 注入、已依 spec §2 映射成物理量的
    target_g／roll_error_deg。roll_kp/roll_kd 的 fine/coarse 內插仍依真實
    off_boresight_actual_deg（spec §9-1 default，未變）。roll_track_gate
    （cos(roll_error_deg) 折減）：RL-V1 決策 4（2026-09-30 使用者拍板）
    改為 rl_tracking=True 時**不套用**在 RL 給的 target_g 上（False 時原樣
    保留、位元相同），見 act() 內 `if not fine and not cfg.rl_tracking:`
    的註解。merge_break／SafetyWrapper／alt_no_dive／alt_hard_climb／
    g_loop_v3 完全不受影響（spec §1「保留」；merge_break 分支提早 return，
    本開關對其無效，符合 spec §9-6）。"""

    rl_throttle: bool = False
    """docs/rl-spec.md §2「油門開關」：True 時油門改用
    ``_BfmV1Core.set_rl_action()`` 注入的值，取代 ``_throttle_for_range``
    （與 far_throttle_v1 是各自獨立的開關；兩者都開時 rl_throttle 優先，
    far_throttle_v1 的 hook 該 tick 不會被呼叫）。False（預設）時油門邏輯
    不變（far_throttle_v1 若開仍照舊生效）。"""

    rl_model: Optional[str] = None
    """docs/rl-spec.md §8 部署：SB3 SAC checkpoint 路徑（``.zip``）。只在
    ``rl_tracking=True`` 且透過 ``arena.agent_spec.build_light_agent`` 的
    spec 字串（例：``"bfm_v1:...,rl_tracking=True,rl_model=<path>"``）建構
    時才有作用 -- 這個欄位本身只是資料，``_BfmV1Core``/``BfmV1Agent`` 從不
    讀它；實際載入模型、決策頻率換算（每 4 tick 一次）與觀測特徵萃取由
    ``arena/rl/deploy.py`` 的包裝類別負責（stable_baselines3 的 import 延
    後到那裡，本檔／``arena/agent_spec.py`` 保持不需要 torch 就能 import，
    見 agent_spec.py 模組 docstring）。"""

    # --- far_aim_v3（V3.1 Far-range predictive aim blending）-----------------
    far_aim_v3: bool = False
    """使用者設計（2026-10-15），Claude 只接線。True 時 ``compute_geometry``
    把 base 的瞄準點（``aim_ned``）依距離換成預測方向：
    p_pred = p_target + v_target*τ + 0.5*a_filt*τ²（a_filt = 對方速度差分的
    EMA，定義同 relative_motion.target_acceleration，首筆為零）；
    w = smoothstep((R-near)/(far-near))；d_cmd = normalize((1-w)*d_base +
    w*d_v3)，d_base = normalize(base aim_ned)，d_v3 = normalize(p_pred - p_own)。
    R ≥ far 全用預測方向、R ≤ near 完全恢復 base。**不依 coarse/fine 模式
    gating**，fine 區也套用；只換瞄準點，其餘控制律、下游優先序不動。保留 base
    aim 的長度（下游只用方向）。與 coarse_lead_v1／geometric_intercept 互斥。
    狀態（``fa3_*`` 鍵）與 relative_motion_shadow 的 ``rms_*`` 完全分開。
    False（預設）時與加入本開關前逐位元相同。"""
    far_aim_tau_s: float = 1.0
    far_aim_blend_near_m: float = 1000.0
    far_aim_blend_far_m: float = 2000.0
    far_aim_accel_ema_alpha: float = 0.2

    # --- relative_motion_shadow（2026-10-05，shadow-only 診斷；估測式由使用者
    # 指定，Claude 只接線）-------------------------------------------------
    relative_motion_shadow: bool = False
    """True 時 ``reset()`` 建立 ``rms_*`` 狀態鍵，``act()`` 每個 tick（含
    merge_break 分支）呼叫 ``arena/agents/relative_motion.py`` 的
    ``shadow_step``，把相對位置／速度、接近率、視線角速度、對方機加速度估計
    （速度差分＋EMA）、等加速度外推與方向誤差記成一筆紀錄，放進
    ``_state["rms_buffer"]``。**只算不用**：不改四個指令、mode、obs、g；
    計算出錯只會停用該回合的 shadow（``rms_ok``／``rms_error``），不會拋出。
    False（預設）時 ``reset()``／``act()`` 與加入本開關前逐位元相同，
    ``_state`` 沒有任何 ``rms_*`` 鍵。匯出工具：
    ``tools/export_relative_motion_shadow.py``。"""
    rms_accel_ema_alpha: float = 0.2
    """對方機加速度的 EMA 係數 α（0 < α ≤ 1）：a_f = α·a_raw + (1−α)·a_f_prev。"""
    rms_pred_horizon_s: float = 1.0
    """等加速度外推的單一預測視距 τ（秒，≥ 0）。"""
    rms_blend_near_m: float = 1000.0
    rms_blend_far_m: float = 2000.0
    """距離混合權重 w（預測方向所佔權重）：R ≤ near 時 0（純直視方向）、
    R ≥ far 時 1（純預測方向），中間為 smoothstep。須 far > near。"""


def _ned_to_body(v_ned: np.ndarray, psi_deg: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    """Standard aerospace 3-2-1 (yaw-pitch-roll) direction cosine matrix,
    NED -> body. Copied unchanged from bfm_v0.py (independent re-derivation,
    not imported from geometry.py, which is on the "do not modify" list);
    only uses plain trig, matching ``geometry.nose_direction_ned``'s
    convention (body +x = nose, +y = right, +z = down)."""
    psi = math.radians(psi_deg)
    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    cpsi, spsi = math.cos(psi), math.sin(psi)
    cth, sth = math.cos(theta), math.sin(theta)
    cphi, sphi = math.cos(phi), math.sin(phi)
    r_z = np.array([[cpsi, spsi, 0.0], [-spsi, cpsi, 0.0], [0.0, 0.0, 1.0]])
    r_y = np.array([[cth, 0.0, -sth], [0.0, 1.0, 0.0], [sth, 0.0, cth]])
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cphi, sphi], [0.0, -sphi, cphi]])
    r = r_x @ r_y @ r_z
    return r @ np.asarray(v_ned, dtype=np.float64)


# --- V3.3 gated GI2 gate（使用者設計 2026-10-16；Claude 只接線）----------
# 45 / 60 / 20 是使用者拍板的常數，不掃描。
GI_V33_TA_FULL_DEG = 45.0     # own-TA gate：TA <= 45 -> 1
GI_V33_TA_ZERO_DEG = 60.0     # own-TA gate：TA >= 60 -> 0
GI_V33_ADV_RAMP_DEG = 20.0    # adv gate：M -> M + 20 的 smoothstep 寬度


def gi_v33_smoothstep(x: float) -> float:
    """S(x) = 3x^2 - 2x^3，x 先夾在 [0, 1]（S(0)=0、S(1)=1 皆精確）。"""
    x = min(1.0, max(0.0, float(x)))
    return 3.0 * x * x - 2.0 * x * x * x


def gi_v33_own_gate(ta_own_deg: float) -> float:
    """TA <= 45 -> 1；45..60 -> 1 - S((TA-45)/15)；TA >= 60 -> 0。"""
    return 1.0 - gi_v33_smoothstep((ta_own_deg - GI_V33_TA_FULL_DEG) / (GI_V33_TA_ZERO_DEG - GI_V33_TA_FULL_DEG))


def gi_v33_adv_gate(adv_deg: float, margin_deg: float) -> float:
    """adv <= M -> 0；M..M+20 -> S((adv-M)/20)；adv >= M+20 -> 1。"""
    return gi_v33_smoothstep((adv_deg - margin_deg) / GI_V33_ADV_RAMP_DEG)


def gi_v33_ta_opp_vel_deg(enemy_vel_ned: np.ndarray, los_own_to_enemy_ned: np.ndarray) -> float:
    """敵機速度向量與「敵機指向我方」LOS（= -los_actual_ned，同 compute_geometry
    的 NED 座標系）的夾角，度。0＝敵機速度朝向我方，180＝背離。敵機速率或
    LOS 長度 < 1e-6 時回 NaN（方向未定義）。"""
    v = np.asarray(enemy_vel_ned, dtype=np.float64)
    los = -np.asarray(los_own_to_enemy_ned, dtype=np.float64)
    if float(np.linalg.norm(v)) < 1e-6 or float(np.linalg.norm(los)) < 1e-6:
        return float("nan")
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(v, los))), float(np.dot(v, los))))


@dataclass
class _Geometry:
    los_actual_ned: np.ndarray
    range_m: float
    closure_mps: float
    roll_error_deg: float
    off_boresight_deg: float
    off_boresight_actual_deg: float
    time_to_cpa_s: float
    predicted_miss_m: float
    break_side_signed: float


def compute_geometry(obs: np.ndarray, cfg: BfmV1Config, core: Optional["_BfmV1Core"] = None) -> _Geometry:
    """Same geometry as bfm_v0.py's ``compute_geometry`` (identical formulas
    throughout), with one v1 interception point: when ``core`` is given and
    ``cfg.coarse_lead_v1`` is True and the aim point is in "coarse" mode
    (``lead_scale`` saturated to 1.0, i.e. ``off_boresight_actual_deg >=
    cfg.fine_track_deg`` -- the same condition ``_BfmV1Core.act()`` uses for
    its own ``fine``/``coarse`` mode label), the default lead-point
    (``los_actual_ned + enemy_vel_ned * lead_time_eff``) is handed to
    ``core._hook_coarse_lead`` for a possible replacement. ``core=None``
    (the default) always reproduces bfm_v0.py's own aim point exactly --
    used directly by any test that wants v0-equivalent geometry with no v1
    involvement at all.
    """
    own_lat, own_lon, own_alt_ft = float(obs[0]), float(obs[1]), float(obs[2])
    own_phi, own_theta, own_psi = float(obs[3]), float(obs[4]), float(obs[5])
    own_vn, own_ve, own_vd = float(obs[6]), float(obs[7]), float(obs[8])  # fps
    enemy_lat, enemy_lon, enemy_alt_ft = float(obs[20]), float(obs[21]), float(obs[22])
    enemy_vn, enemy_ve, enemy_vd = float(obs[23]), float(obs[24]), float(obs[25])  # fps

    own_alt_m = own_alt_ft * geo.FT2M
    enemy_alt_m = enemy_alt_ft * geo.FT2M
    own_pos_ned = np.array([0.0, 0.0, -own_alt_m])
    enemy_pos_ned = geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)
    los_actual_ned = enemy_pos_ned - own_pos_ned
    range_m = float(np.linalg.norm(los_actual_ned))

    own_vel_ned = np.array([own_vn, own_ve, own_vd]) * geo.FT2M
    enemy_vel_ned = np.array([enemy_vn, enemy_ve, enemy_vd]) * geo.FT2M
    rel_vel_ned = enemy_vel_ned - own_vel_ned  # d(los_actual_ned)/dt
    if range_m > 1e-6:
        range_rate = float(np.dot(los_actual_ned, rel_vel_ned) / range_m)
    else:
        range_rate = 0.0
    closure_mps = -range_rate

    aim_body_actual = _ned_to_body(los_actual_ned, own_psi, own_theta, own_phi)
    xa_b, ya_b, za_b = float(aim_body_actual[0]), float(aim_body_actual[1]), float(aim_body_actual[2])
    off_boresight_actual_deg = math.degrees(math.atan2(math.hypot(ya_b, za_b), xa_b))

    lead_scale = min(1.0, off_boresight_actual_deg / cfg.fine_track_deg)
    lead_time_eff = cfg.lead_time_s * lead_scale
    aim_ned = los_actual_ned + enemy_vel_ned * lead_time_eff
    if core is not None and cfg.coarse_lead_v1 and lead_scale >= 1.0:
        # v1 interception point (§4 建議 3): coarse-mode aim point only --
        # fine-mode tracking (lead_scale < 1.0) always keeps bfm_v0's own
        # lead-taper-to-0 formula above, per the diagnosis doc's own risk
        # note ("需保留現有『趨近真實目標時前置量收斂到 0』的 lead_scale 機制").
        aim_ned = core._hook_coarse_lead(obs, los_actual_ned, enemy_vel_ned, off_boresight_actual_deg, aim_ned)
    if core is not None and cfg.far_aim_v3:
        # V3.1 interception point: every mode (no coarse/fine gating); only the
        # aim direction changes, weighted by range (see BfmV1Config.far_aim_v3).
        aim_ned = core._far_aim_v3_aim(own_pos_ned, enemy_pos_ned, enemy_vel_ned, range_m, aim_ned)
    aim_body = _ned_to_body(aim_ned, own_psi, own_theta, own_phi)
    x_b, y_b, z_b = float(aim_body[0]), float(aim_body[1]), float(aim_body[2])
    lateral_mag = math.hypot(y_b, z_b)
    roll_error_deg = 0.0 if lateral_mag < 1e-6 else math.degrees(math.atan2(y_b, -z_b))
    off_boresight_deg = math.degrees(math.atan2(lateral_mag, x_b))

    rel_speed_sq = float(np.dot(rel_vel_ned, rel_vel_ned))
    if rel_speed_sq > 1e-6:
        time_to_cpa_s = float(-np.dot(los_actual_ned, rel_vel_ned) / rel_speed_sq)
        miss_vec_ned = los_actual_ned + rel_vel_ned * time_to_cpa_s
        predicted_miss_m = float(np.linalg.norm(miss_vec_ned))
    else:
        time_to_cpa_s = -1.0
        miss_vec_ned = los_actual_ned
        predicted_miss_m = range_m

    psi_rad = math.radians(own_psi)
    right_hat_ned = np.array([-math.sin(psi_rad), math.cos(psi_rad), 0.0])
    break_side_signed = float(np.dot(miss_vec_ned[:2], right_hat_ned[:2]))

    return _Geometry(
        los_actual_ned=los_actual_ned,
        range_m=range_m,
        closure_mps=closure_mps,
        roll_error_deg=roll_error_deg,
        off_boresight_deg=off_boresight_deg,
        off_boresight_actual_deg=off_boresight_actual_deg,
        time_to_cpa_s=time_to_cpa_s,
        predicted_miss_m=predicted_miss_m,
        break_side_signed=break_side_signed,
    )


def _throttle_for_range(range_m: float, closure_mps: float, cfg: BfmV1Config) -> float:
    """Unchanged from bfm_v0.py -- station-keep around ``standoff_m``. v1's
    ``far_throttle_v1`` switch does not modify this function; it intercepts
    its *result* in ``_BfmV1Core.act()`` instead (see ``_hook_far_throttle``),
    so this default station-keeping law stays available unmodified for a
    hook implementation to call back into if it wants to blend with it."""
    range_error_m = range_m - cfg.standoff_m
    desired_closure_mps = float(np.clip(range_error_m / cfg.station_tau_s, -cfg.max_closure_mps, cfg.max_closure_mps))
    closure_err = desired_closure_mps - closure_mps
    throttle = float(np.clip(cfg.station_base_throttle + cfg.station_kp * closure_err, 0.0, 1.0))

    if closure_mps > 0.0:
        denom = max(range_m - cfg.standoff_m, 1.0)
        a_required = (closure_mps ** 2) / (2.0 * denom)
        if a_required > cfg.safe_decel_mps2:
            throttle = min(throttle, float(np.clip(1.0 - a_required / cfg.safe_decel_mps2, 0.0, 1.0)))

    if range_m < cfg.lag_range_m:
        throttle = 0.0
    return throttle


class _BfmV1Core(Agent):
    """Unsafeguarded v1 scaffold pursuit law: bfm_v0's roll-and-pull logic
    with five optional hook interception points (see module docstring).
    Still wrapped in ``SafetyWrapper`` by ``BfmV1Agent`` below, same as v0.
    """

    def __init__(self, cfg: Optional[BfmV1Config] = None) -> None:
        self.cfg = cfg or BfmV1Config()
        # NOT self._state here -- see module docstring's "State rule". mode
        # is not cross-tick memory (fully recomputed every act() call), so
        # it is safe to pre-initialize for inspection before the first act().
        self.mode: str = ""
        self._check_far_aim_v3_config()
        self._check_gated_gi_v33_config()

    def _check_gated_gi_v33_config(self) -> None:
        if self.cfg.gated_gi_v33 and not self.cfg.geometric_intercept:
            raise RuntimeError("gated_gi_v33 requires geometric_intercept=True (it only gates the GI output)")

    def _gated_gi_weight(self, g: "_Geometry", obs: np.ndarray) -> float:
        """V3.3 gate weight w = own-TA gate x adv gate. Reads only ``obs`` (enemy
        velocity, indices 23-25, fps) and the ``_Geometry`` that compute_geometry
        built from obs (``off_boresight_actual_deg``, ``los_actual_ned``); no
        referee, simulator or ground-truth state. Records w, adv, ta_opp_vel and
        ta_own in ``self._state`` (recording only, never read by the control law).
        NaN ta_opp_vel (undefined direction) gives w = 0."""
        cfg = self.cfg
        enemy_vel_ned = np.array([float(obs[23]), float(obs[24]), float(obs[25])]) * geo.FT2M
        ta_own = float(g.off_boresight_actual_deg)
        ta_opp_vel = gi_v33_ta_opp_vel_deg(enemy_vel_ned, g.los_actual_ned)
        adv = ta_opp_vel - ta_own
        if math.isnan(adv):
            w = 0.0
        else:
            w = gi_v33_own_gate(ta_own) * gi_v33_adv_gate(adv, float(cfg.gated_gi_margin_deg))
        st = self._state
        st["gv33_w"], st["gv33_adv"], st["gv33_ta_opp_vel"], st["gv33_ta_own"] = w, adv, ta_opp_vel, ta_own
        return w

    def _check_far_aim_v3_config(self) -> None:
        cfg = self.cfg
        if not cfg.far_aim_v3:
            return
        if cfg.coarse_lead_v1 or cfg.geometric_intercept:
            raise RuntimeError("far_aim_v3 is mutually exclusive with coarse_lead_v1 and geometric_intercept")
        if not 0.0 < cfg.far_aim_accel_ema_alpha <= 1.0:
            raise ValueError(f"far_aim_accel_ema_alpha must be in (0, 1], got {cfg.far_aim_accel_ema_alpha}")
        if not 0.0 <= cfg.far_aim_tau_s < math.inf:
            raise ValueError(f"far_aim_tau_s must be finite and >= 0, got {cfg.far_aim_tau_s}")
        if not -math.inf < cfg.far_aim_blend_near_m < cfg.far_aim_blend_far_m < math.inf:
            raise ValueError("far_aim_blend_far_m must be > far_aim_blend_near_m, both finite")

    def _far_aim_v3_aim(
        self,
        own_pos_ned: np.ndarray,
        enemy_pos_ned: np.ndarray,
        enemy_vel_ned: np.ndarray,
        range_m: float,
        base_aim_ned: np.ndarray,
    ) -> np.ndarray:
        """V3.1 (user design 2026-10-15; Claude only wired it). Called once per
        tick from compute_geometry when cfg.far_aim_v3. Updates the fa3_* EMA
        state, returns the blended aim vector (direction d_cmd, length of
        base_aim_ned -- downstream only uses the direction)."""
        from .relative_motion import RANGE_EPS_M, blend_direction, blend_factor, predict_position, target_acceleration, unit_or_zero

        cfg = self.cfg
        st = self._state
        _a_raw, a_filt = target_acceleration(
            enemy_vel_ned, st["fa3_prev_target_vel_ned"], st["fa3_accel_filt_ned"], float(cfg.far_aim_accel_ema_alpha), 1.0 / 60.0
        )
        st["fa3_prev_target_vel_ned"] = np.array(enemy_vel_ned, dtype=np.float64)
        st["fa3_accel_filt_ned"] = a_filt

        aim_len = float(np.linalg.norm(base_aim_ned))
        if aim_len <= RANGE_EPS_M:
            return base_aim_ned
        p_pred = predict_position(enemy_pos_ned, enemy_vel_ned, a_filt, float(cfg.far_aim_tau_s))
        d_base = unit_or_zero(base_aim_ned)
        d_v3 = unit_or_zero(p_pred - own_pos_ned)
        w = blend_factor(range_m, float(cfg.far_aim_blend_near_m), float(cfg.far_aim_blend_far_m))
        st["fa3_last_w"] = w
        d_cmd = blend_direction(d_base, d_v3, w)
        return d_cmd * aim_len

    def reset(self, side: int, init: InitInfo) -> None:
        # The only place any hook's cross-tick memory may be (re)created --
        # see module docstring's "State rule" for why (player_bfm.py's start
        # gate calls reset() once lat/lon starts changing, not at process
        # start and not every packet).
        self._state: Dict[str, Any] = {
            "merge_active": False,
            "merge_side": 1.0,
            "extend_ticks": 0,
        }
        if self.cfg.geometric_intercept:
            from tools.predictors.kinematic_predictor import Predictor
            predictor = Predictor()
            predictor.reset()
            self._state["gi_predictor"] = predictor
            self._state["gi_tick_count"] = 0
        if self.cfg.gated_gi_v33:
            # V3.3 recording keys (read by recorders only; never by the control law).
            self._state["gv33_active"] = False
            self._state["gv33_w"] = 0.0
            self._state["gv33_adv"] = float("nan")
            self._state["gv33_ta_opp_vel"] = float("nan")
            self._state["gv33_ta_own"] = float("nan")
        if self.cfg.fine_pi_control:
            self._state["g_error_int"] = 0.0
        if self.cfg.relative_motion_shadow:
            # Shadow-only diagnostics state (arena/agents/relative_motion.py
            # STATE_KEYS). Plain values only, so this block cannot fail.
            self._state["rms_tick_count"] = 0
            self._state["rms_prev_target_vel_ned"] = None
            self._state["rms_accel_filt_ned"] = np.zeros(3)
            self._state["rms_buffer"] = []
            self._state["rms_ok"] = True
            self._state["rms_error"] = None
        if self.cfg.far_aim_v3:
            # V3.1 state (separate from the rms_* shadow keys).
            self._state["fa3_prev_target_vel_ned"] = None
            self._state["fa3_accel_filt_ned"] = np.zeros(3)
            self._state["fa3_last_w"] = 0.0
        self.mode = ""

    # --- v1 hooks: docstring + NotImplementedError only. No control-law ----
    # content lives in this file -- see each hook's docstring for exactly
    # what it is given and expected to return; implementation is out of
    # scope for this scaffold (docs/bfm-v1-diagnosis.md §4 is the design
    # doc; the user implements these by hand).

    def _hook_far_throttle(self, g: _Geometry, obs: np.ndarray, default_throttle: float) -> float:
        """v1 接點：遠距/追趕油門邏輯（diagnosis §4 建議 1）。

        呼叫時機：``_BfmV1Core.act()`` 已算出 v0 原本會用的站位油門
        ``default_throttle = _throttle_for_range(g.range_m, g.closure_mps,
        cfg)``，且 ``cfg.far_throttle_v1`` 為 True（每個非 merge-break tick
        都會呼叫一次，不預先做任何"是否該接管"的判斷 -- 那個判斷本身就是
        建議 1 要做的事）。

        輸入：
          g -- 本 tick 的 _Geometry（range_m／closure_mps／
               off_boresight_actual_deg 等，見 compute_geometry）。
          obs -- 原始 26 值 ICD 觀測（索引定義見 arena/agents/base.py
               Agent.act 與 arena/sim.py OBS_ICD_KEY_NAMES）。
          default_throttle -- v0 站位 P 控制器＋煞停距離安全鉗算出的油門，
               已經是 [0, 1]。

        輸出：最終油門指令，float，呼叫端會再 clip 到 [0, 1]。

        可用狀態：self._state（見 reset()；任何跨 tick 記憶只能放這裡，
        __init__ 不建狀態）、self.cfg（BfmV1Config，可讀 standoff_m 等既有
        欄位）。

        由使用者實作，見 docs/bfm-v1-diagnosis.md §4 建議 1。
        """
        # 使用者撰寫（2026-09-25 修正）：本 hook 每個非 merge-break tick 都會
        # 被呼叫，恆 1.0 會連近距站位減速一起拿掉 -> 先不干涉油門。
        return float(default_throttle)

    def _hook_g_loop(
        self, g: _Geometry, obs: np.ndarray, own_nz: float, target_g: float, default_elevator: float
    ) -> float:
        """v1 接點：G 追蹤迴路（diagnosis §4 建議 2）。

        呼叫時機：``_BfmV1Core.act()`` 已算出 v0 原本的純 P 控制 elevator
        （``default_elevator = clip(cfg.elev_g_kp * (own_nz - target_g), -1,
        1)``，已含 §1b 的 roll_track_gate 修正），且 ``cfg.g_loop_v1`` 為
        True。**在**高度守衛（alt_no_dive_m／alt_hard_climb_m）**之前**呼叫
        -- 這兩個高度安全鉗會在這個 hook 回傳之後、act() 回傳之前，無條件
        對其輸出再套用一次（同 v0，不可繞過，也不屬於這個 hook 的職責）。

        輸入：
          g -- 本 tick 的 _Geometry。
          obs -- 原始 26 值 ICD 觀測。
          own_nz -- obs[14]，host ICD 慣例（拉 G 為正，見 directions.py
               ELEVATOR_PULL_SIGN docstring）。
          target_g -- v0 算好的目標 G（fine/coarse 分段公式，已含
               roll_track_gate），即 elevator P 控制的目標值。
          default_elevator -- v0 的 P 控制輸出，已 clip 到 [-1, 1]。

        輸出：最終 elevator 指令（v1 core 內部值，尚未過高度守衛），float，
        呼叫端會再 clip 到 [-1, 1]。

        可用狀態：self._state（例如 diagnosis §4 建議 2 提到的「對 target_g
        變化率的前饋項」需要記住上一 tick 的 target_g，只能存這裡）、
        self.cfg。

        由使用者實作（2026-09-28 第一版，使用者撰寫：俯仰率 q 阻尼，
        off_boresight_actual_deg < 5° 時 kd_q=0.8、其餘 0.3；見
        docs/cone-exit-analysis.md 的機頭上仰穿心結論）。
        V2（同日，使用者撰寫）：只在 off_boresight_actual_deg < cfg.g_loop_ta 時
        加 cfg.g_loop_kd 的阻尼。主對話介面修正：使用者稿的 (obs, action) 簽章、
        obs[1]（實為 own_lon_deg）當 TA、action[0]（實為 aileron）當 elevator、
        self.spec／merge_break_active 在本程式都不存在，改用既有簽章、
        g.off_boresight_actual_deg、default_elevator、self.cfg；阻尼符號依使用者
        稿註解的意圖（q>0 推桿，即 -ELEVATOR_PULL_SIGN）。merge_break 分支本來就
        提早 return、不會呼叫此 hook。
        """
        own_q_radps = float(obs[10])
        off_boresight = g.off_boresight_actual_deg

        if self.cfg.g_loop_v3 and not (self.cfg.g_loop_v1 or self.cfg.g_loop_v2):
            # V3（2026-09-29 使用者撰寫）：僅在 fine 模式區間內進行穩定控制
            elevator = default_elevator
            if off_boresight < 3.0:
                # 1. 消除 1.3G「向上的彈簧」：TA < 1.5° 時拉桿指令依 TA/1.5 衰減到 0
                if off_boresight < 1.5 and elevator * ELEVATOR_PULL_SIGN > 0:
                    elevator *= off_boresight / 1.5
                # 2. 強力俯仰阻尼：q > 0（機頭上仰）→ 推桿
                elevator += own_q_radps * 0.8 * (-ELEVATOR_PULL_SIGN)
            return float(max(min(elevator, 1.0), -1.0))

        if self.cfg.g_loop_v2 and not self.cfg.g_loop_v1:
            # V2（2026-09-28 使用者撰寫）：錐外完全不介入，保留原始強勢轉彎
            if off_boresight >= self.cfg.g_loop_ta:
                return float(default_elevator)
            # 錐內輕度阻尼：q > 0（機頭上仰）→ 推桿（與 ELEVATOR_PULL_SIGN 相反）
            elevator = default_elevator + self.cfg.g_loop_kd * own_q_radps * (-ELEVATOR_PULL_SIGN)
            return float(max(min(elevator, 1.0), -1.0))

        # V1（2026-09-28 第一版，保留供回溯對照）
        elevator = default_elevator

        # 1. 動態阻尼係數：預設 0.3 輕微阻尼維持姿態穩定
        kd_q = 0.3

        # 目標進入 5 度以內（即將或已經細追）時拉高成「機頭煞車」，避免穿心
        if off_boresight < 5.0:
            kd_q = 0.8

        # 2. 阻尼舵面：q > 0（機頭上仰）→ 推桿；推桿方向與 ELEVATOR_PULL_SIGN 相反
        damping_term = own_q_radps * kd_q * (-ELEVATOR_PULL_SIGN)

        # 3. 疊加並限制輸出
        elevator += damping_term
        elevator = max(min(elevator, 1.0), -1.0)

        return float(elevator)

    def _hook_coarse_lead(
        self,
        obs: np.ndarray,
        los_actual_ned: np.ndarray,
        enemy_vel_ned: np.ndarray,
        off_boresight_actual_deg: float,
        default_aim_ned: np.ndarray,
    ) -> np.ndarray:
        """v1 接點：粗追階段的前置/落後追蹤（diagnosis §4 建議 3）。

        呼叫時機：``compute_geometry()`` 內部，僅在**粗追模式**（
        ``off_boresight_actual_deg >= cfg.fine_track_deg``，即 v0 的
        ``lead_scale`` 已飽和到 1.0）且 ``cfg.coarse_lead_v1`` 為 True 時
        呼叫。細追階段（off_boresight_actual_deg < fine_track_deg）永遠使用
        v0 原本「前置量收斂到 0」的公式，不經過這個 hook -- 這是刻意的框架
        保證，不是需要使用者自己重做的事（診斷文件的風險註記：前置太多會
        重演 F3 修復前『瞄準預測點而非真實目標』的問題）。

        輸入：
          obs -- 原始 26 值 ICD 觀測。
          los_actual_ned -- 目前（非前置）的相對位置向量，NED 公尺，
               enemy - own。
          enemy_vel_ned -- 敵機速度，NED 公尺/秒。
          off_boresight_actual_deg -- 對*目前*（非前置）目標的全 3D 偏軸角。
          default_aim_ned -- v0 原本會用的前置瞄準點（NED 公尺，相對本機，
               即 ``los_actual_ned + enemy_vel_ned * lead_time_eff``）。

        輸出：取代用的瞄準點，NED 公尺，相對本機（同 default_aim_ned 的
        座標約定）。回傳後會直接餵進 ``_ned_to_body`` 算 roll_error_deg／
        off_boresight_deg，所以無論是「更大前置時間」「PN 式角速率轉換出的
        等效瞄準點」或任何其他建議 3 的作法，最終都要收斂成這一個 NED 向量。

        可用狀態：self._state（例如要做 PN 式導引通常需要記住上一 tick 的
        LOS 方向來估角速率，只能存這裡）、self.cfg。**注意**：此 hook 定義
        在 ``_BfmV1Core`` 上，但呼叫方是模組層級函式 ``compute_geometry``
        （透過 ``core`` 參數），不是 ``act()`` 內部。

        由使用者實作，見 docs/bfm-v1-diagnosis.md §4 建議 3。
        """
        # 使用者撰寫（2026-09-25）。
        # 設定預測前置時間 (秒)。
        # 粗追時設定 1.0~1.5 秒的前置量，能有效切內圈又不至於過度修正
        lead_time_s = 1.2

        pos_vec = np.asarray(los_actual_ned, dtype=np.float64)
        vel_vec = np.asarray(enemy_vel_ned, dtype=np.float64)

        # 新瞄準點 = 目前相對位置 + (敵機速度向量 * 前置時間)
        new_aim_point = pos_vec + (vel_vec * lead_time_s)
        return new_aim_point

    def _hook_merge_lag(
        self, g: _Geometry, obs: np.ndarray, default_roll_error_deg: float, default_target_g: float
    ) -> Tuple[float, float]:
        """v1 接點：merge 後轉尾追（diagnosis §4 建議 4）。

        呼叫時機：``_BfmV1Core.act()`` 已確認**不在** merge-break 分支
        （``g.time_to_cpa_s``／``g.predicted_miss_m`` 沒有觸發 v0 既有的
        merge-break 逃逸機動 -- 那個機制完全不變，見 BfmV1Config.
        merge_break_warning_s docstring），且已算出 v0 原本的
        default_roll_error_deg／default_target_g（fine/coarse 分段公式＋
        lag_range_m 近距軟化，皆已套用），且 ``cfg.merge_lag_v1`` 為 True。
        **每個**符合上述條件的 tick 都會呼叫（不預先判斷「是否剛結束一次
        merge」-- 那個偵測本身、以及要不要接管，就是建議 4 要做的事：診斷
        文件原話「需要新的幾何判斷＋模式切換狀態機」，這個狀態機是這個
        hook 的職責，不是這支骨架檔的職責）。

        輸入：
          g -- 本 tick 的 _Geometry（range_m／predicted_miss_m／
               time_to_cpa_s／off_boresight_actual_deg 等都在裡面，可用來
               判斷「剛從近距高偏軸通過」）。
          obs -- 原始 26 值 ICD 觀測。
          default_roll_error_deg -- v0 原本會用的 clock-angle 轉向誤差
               （度），fine/coarse 分段增益＋lag_range_m 軟化後的值。
          default_target_g -- v0 原本會用的目標 G（fine/coarse 分段公式，
               尚未套用 roll_track_gate -- 那一步在這個 hook 回傳之後、
               aileron 算完之後才做，見 act()）。

        輸出：``(roll_error_deg, target_g)`` -- 取代 v0 預設值的一組轉向
        目標。回傳後下游沿用 v0 原本的 aileron/elevator 換算公式（roll_kp/
        roll_kd 控制律、roll_track_gate、elev_g_kp P 控制或 g_loop_v1 hook）
        不變，這個 hook 只換「要往哪個方向、拉多少 G」這兩個目標值，不重做
        「怎麼把目標值變成舵面指令」。

        可用狀態：self._state（偵測「剛通過」通常需要記住最近幾 tick 的
        range_m/off_boresight 才能判斷是不是「剛從近距通過」，只能存這裡）、
        self.cfg。

        由使用者實作，見 docs/bfm-v1-diagnosis.md §4 建議 4。
        """
        # 使用者撰寫（2026-09-25）。主對話介面修正：tick 是 1/60 s（不是
        # 0.05 s），「約 2 秒」＝120 ticks；extend_ticks 在 reset() 初始化。
        # 1. 狀態機：檢查是否剛從 merge_break 分支出來
        if self._state.get("merge_active", False):
            # 剛脫離交會，設定延伸期 (Extend) 的 tick 數：120 ticks ≈ 2 秒
            self._state["extend_ticks"] = 120
            self._state["merge_active"] = False  # 關閉 break 標記

        # 2. 判斷是否在延伸期內
        extend_ticks = self._state.get("extend_ticks", 0)
        if extend_ticks > 0:
            self._state["extend_ticks"] = extend_ticks - 1

            # 延伸期策略：不急著對準敵機，強制卸載並保持原方向飛行
            # 將目標 G 限制在 1.5，避免過早拉起導致能量流失或轉回危險區
            target_g = 1.5
            # 目標坡度 0°：誤差 = 0 - 目前坡度（obs[3] own_roll_deg），把機翼轉回水平
            roll_error_deg = -float(obs[3])

            return float(roll_error_deg), float(target_g)

        # 3. 延伸期結束，正常進入追擊
        return float(default_roll_error_deg), float(default_target_g)

    def _hook_merge_break(
        self,
        g: _Geometry,
        obs: np.ndarray,
        default_aileron: float,
        default_elevator: float,
        default_throttle: float,
    ) -> Tuple[float, float, float]:
        """v1 接點：交會脫離分支（``cfg.merge_break_v1``）。

        呼叫時機：``_BfmV1Core.act()`` 的 merge-break 條件成立
        （``0 < g.time_to_cpa_s < cfg.merge_break_warning_s`` 且
        ``g.predicted_miss_m < cfg.merge_break_safety_radius_m``）時，每個
        tick 呼叫一次；此分支之後直接 return，不經過其他 hook（rudder 除外）
        與高度守衛。觸發條件本身不在 hook 內，要改門檻用
        ``merge_break_warning_s``／``merge_break_safety_radius_m`` 覆寫。
        ``_hook_merge_lag`` 在這些 tick 不會被呼叫；兩個 hook 共用
        ``self._state``，交會狀態機若要跨兩個分支追蹤，兩邊都要更新它。

        輸入：
          g -- 本 tick 的 _Geometry（time_to_cpa_s、predicted_miss_m、
               break_side_signed、range_m、closure_mps 等）。
          obs -- 原始 26 值 ICD 觀測。
          default_aileron -- v0 的脫離副翼（±1，依 break_side_signed 取向）。
          default_elevator -- v0 的脫離升降舵（ELEVATOR_PULL_SIGN * 1.0＝滿拉）。
          default_throttle -- v0 的脫離油門（0.0）。

        輸出：``(aileron, elevator, throttle)``，呼叫端再 clip 到
        [-1, 1]／[-1, 1]／[0, 1]；之後仍經 SafetyWrapper（G 上限、地面規則）。

        可用狀態：self._state、self.cfg。

        由使用者實作（2026-09-26 第三版，使用者撰寫：第二版的 Unload-Roll-Pull
        加上 break 側鎖存＋2 m 死區，死區內固定向右滾（Port-to-port）；主對話只做
        介面修正：AILERON_ROLL_SIGN／ELEVATOR_PULL_SIGN 用模組頂端既有的 import
        （使用者稿寫的 arena.utils.directions 不存在），obs[3] 是 own_roll_deg（度））。
        """
        # 1. 狀態鎖存與死區判斷：只在剛進入 merge_break 的第一個 tick 決定 break 側
        if not self._state.get("merge_active", False):
            self._state["merge_active"] = True

            # 死區：預測 CPA 橫向距離小於 2.0 m（幾乎正迎頭且充滿雜訊）
            if abs(g.break_side_signed) < 2.0:
                # 強制 -1.0 → 目標坡度 +80°（向右滾），雙方都向右滾即錯開
                self._state["merge_side"] = -1.0
            else:
                # 敵機在右（正值）往左滾（1.0）；敵機在左（負值）往右滾（-1.0）
                self._state["merge_side"] = 1.0 if g.break_side_signed > 0 else -1.0

        # 讀出鎖存的閃避方向，整個交會期間不再改變
        break_side = self._state.get("merge_side", -1.0)

        # 目標設定為反向 80 度
        target_roll_deg = -80.0 * break_side
        target_roll_rad = math.radians(target_roll_deg)

        # obs[3] 是 own_roll_deg
        obs_roll_rad = math.radians(float(obs[3]))

        diff = target_roll_rad - obs_roll_rad
        roll_error_rad = math.atan2(math.sin(diff), math.cos(diff))

        # 副翼 P Controller
        kp_roll = 1.5
        aileron = roll_error_rad * kp_roll * AILERON_ROLL_SIGN
        aileron = max(min(aileron, 1.0), -1.0)

        # 2. 解決滿拉導致副翼失效的問題 (Unload to Roll)
        # 利用 roll_error 來決定拉桿力道：誤差越大，拉桿越少 (卸載)。
        roll_error_deg = math.degrees(abs(roll_error_rad))

        if roll_error_deg > 45.0:
            # 滾轉角還差很遠，大幅卸載以恢復副翼效能 (保留 0.1 避免完全放平掉高度)
            elevator_pull = 0.1
        elif roll_error_deg < 15.0:
            # 滾轉已經到位，全力拉起進行 3D 閃避
            elevator_pull = 1.0
        else:
            # 15 到 45 度之間，拉桿力道從 1.0 線性遞減至 0.1
            elevator_pull = 1.0 - ((roll_error_deg - 15.0) / 30.0) * 0.9

        elevator = elevator_pull * ELEVATOR_PULL_SIGN

        # 保持最大推力
        throttle = 1.0

        return float(aileron), float(elevator), float(throttle)

    def set_rl_action(
        self, target_g: float, roll_error_deg: float, throttle: Optional[float] = None
    ) -> None:
        """RL 接手點（docs/rl-spec.md §1/§2）：由 RL env 每 4 tick（一個決策
        步）呼叫一次，注入已依 spec §2 映射成物理量的 target_g（[0,7] G）／
        roll_error_deg（[-60,60] 度），act() 在 ``cfg.rl_tracking`` 為 True
        時讀取這兩個值取代原本 fine/coarse 分段公式。``throttle`` 只在呼叫端
        知道 ``cfg.rl_throttle`` 為 True 時才需要傳（[0,1]，act() 在
        ``cfg.rl_throttle`` 為 True 時讀取）；傳 None（預設）就不更新油門值
        -- 讓呼叫端在 rl_throttle 關閉時可以省略這個引數，不影響已存的值。

        存在 self._state（module docstring 的「State rule」：任何跨 tick
        記憶只能放這裡，reset() 才會清掉），所以同一個值會在接下來的 4 個
        tick（同一決策步）持續被 act() 讀到，直到下一次呼叫這個方法 -- 這
        就是 spec §2「action 保持 4 tick」的實作位置：由呼叫端（RL env）
        決定何時呼叫，本方法只負責存值。

        reset() 不會預先塞入這幾個 key（見 module docstring：新 key 只在
        這裡、由 RL 呼叫端第一次呼叫時建立），所以 cfg.rl_tracking=True 卻
        忘記呼叫這個方法就直接呼叫 act() 會在 act() 內因讀不到值而丟出
        RuntimeError -- 刻意 fail fast，不要靜默飛在陳舊/預設值上。
        """
        self._state["rl_target_g"] = float(target_g)
        self._state["rl_roll_error_deg"] = float(roll_error_deg)
        if throttle is not None:
            self._state["rl_throttle"] = float(throttle)

    def _hook_rudder(self, g: _Geometry, obs: np.ndarray) -> float:
        """v1 接點：方向舵（獨立開關，不對應 diagnosis §4 任何一條 -- v0
        從未輸出過非零 rudder）。

        呼叫時機：``_BfmV1Core.act()`` 的**每一個**分支（包含 merge-break
        分支）在回傳之前，只要 ``cfg.use_rudder`` 為 True 就會呼叫一次。

        輸入：
          g -- 本 tick 的 _Geometry。
          obs -- 原始 26 值 ICD 觀測。

        輸出：rudder 指令，float，呼叫端會再 clip 到 [-1, 1]
        （``SafetyWrapper`` 之後還會再 clip 一次，見 safety.py）。

        可用狀態：self._state、self.cfg。

        由使用者實作，見 docs/bfm-v1-diagnosis.md（此開關不在 §4 清單內，
        獨立設計；用法慣例見 docs/bfm-v1-scaffold.md）。
        """
        # 使用者撰寫（2026-09-25）；使用者授權主對話填 index：
        # obs[19] = own_beta_deg（側滑角，度；arena/sim.py OBS_ICD_KEY_NAMES）。
        # 方向舵效應太弱，無法用於交會避讓，主要用於細微修正或消除側滑
        ERROR_INDEX = 19
        yaw_error_deg = float(obs[ERROR_INDEX])

        rudder = yaw_error_deg * self.cfg.rudder_beta_kp * RUDDER_YAW_SIGN

        # 2026-10-04 使用者設計：近距橫向對準（取代消側滑項）。介面對應：
        # g.track_angle_deg -> g.off_boresight_actual_deg；g.azimuth_deg ->
        # atan2(y_b, x_b) of the actual LOS (no lead) in body axes.
        if self.cfg.rudder_az_kp != 0.0 and g.off_boresight_actual_deg < 1.5:
            x_b, y_b, _z_b = _ned_to_body(g.los_actual_ned, float(obs[5]), float(obs[4]), float(obs[3]))
            az_deg = math.degrees(math.atan2(y_b, x_b))
            rudder = az_deg * self.cfg.rudder_az_kp * RUDDER_YAW_SIGN

        rudder = max(min(rudder, 1.0), -1.0)
        return float(rudder)

    def _hook_geometric_intercept(self, obs: np.ndarray, range_m: float | None = None) -> tuple:
        """Called only when ``geometric_intercept=True``, outside merge_break,
        and ``g.range_m > intercept_min_dist_m``. Ported from the user's
        2026-10-04 draft; interface mapping: ``self.config`` ->
        ``self.cfg``, ``state_info['distance_to_target']`` -> ``g.range_m``
        (gate lives in act()), predictor/tick state kept in ``self._state``,
        and the draft's inline Z-Y-X DCM is ``_ned_to_body`` (same matrix,
        checked in tests/test_geometric_intercept.py). Returns
        ``(aileron, elevator)``. ``range_m`` is ``g.range_m`` from act(),
        needed only when ``dynamic_horizon=True`` (user's V2 draft maps
        ``distance`` -> ``range_m``)."""
        cfg = self.cfg
        if cfg.dynamic_horizon:
            horizon_s = float(np.clip(range_m / 2000.0, 0.3, 1.5))
        else:
            horizon_s = cfg.pred_horizon_s
        pred_res = self._state["gi_predictor"].predict(horizon_s)
        target_ned = pred_res["enemy_pos_ned_m"]

        # Own position in the predictor's NED frame (origin = own lat/lon,
        # down = -alt_m), so only the down component is non-zero.
        own_alt_m = float(obs[2]) * 0.3048
        own_pos_ned = np.array([0.0, 0.0, -own_alt_m])
        rel_vec_ned = target_ned - own_pos_ned

        x_b, y_b, z_b = _ned_to_body(rel_vec_ned, float(obs[5]), float(obs[4]), float(obs[3]))

        err_bank = np.arctan2(y_b, -z_b)
        err_pitch = np.arctan2(-z_b, x_b)

        aileron_cmd = float(np.clip(err_bank * cfg.k_roll, -1.0, 1.0))
        # Negative elevator = pull (ELEVATOR_PULL_SIGN = -1).
        elevator_cmd = float(np.clip(-err_pitch * cfg.k_pitch, -1.0, 1.0))
        return aileron_cmd, elevator_cmd

    def _hook_fine_pi_tracking(self, obs: np.ndarray, ta_deg: float, elevator: float) -> float:
        """Called only when ``fine_pi_control=True``, every non-merge_break
        tick, after the g_loop elevator and before the altitude guards.
        Ported from the user's 2026-10-04 draft; interface mapping:
        ``state_info['track_angle_deg']`` -> ``g.off_boresight_actual_deg``
        (passed as ``ta_deg``), ``action[1]`` in/out -> ``elevator`` argument /
        return value, ``self.config`` -> ``self.cfg``. Damping sign follows
        g_loop_v3 (``+0.8*q``, push when nose rising); the draft's ``-0.8*q``
        was ruled a typo by the user on 10-04. Returns the elevator."""
        nz = float(obs[14])
        q = float(obs[10])
        if ta_deg < 3.0:
            target_g = 1.3 + (ta_deg / 3.0) * 1.2
            error = nz - target_g
            self._state["g_error_int"] += error * (1.0 / 60.0)
            self._state["g_error_int"] = float(np.clip(
                self._state["g_error_int"], -self.cfg.fine_integral_clip, self.cfg.fine_integral_clip))
            elevator = 0.3 * error + self.cfg.fine_ki * self._state["g_error_int"] + 0.8 * q * (-ELEVATOR_PULL_SIGN)
            return float(np.clip(elevator, -1.0, 1.0))
        self._state["g_error_int"] = 0.0
        return elevator

    def _hook_fine_pd_tracking(self, obs: np.ndarray, ta_deg: float, elevator: float) -> float:
        """Called only when ``fine_pd_control=True``, every non-merge_break
        tick, at the same place as the PI hook (after the g_loop elevator,
        before the altitude guards). Ported from the user's 2026-10-04 draft;
        interface mapping as for ``_hook_fine_pi_tracking``. Damping is
        ``+fine_kd*q`` (push when nose rising), as the draft states."""
        if ta_deg < 3.0:
            nz = float(obs[14])
            q = float(obs[10])
            target_g = 1.3 + (ta_deg / 3.0) * 1.2
            error = nz - target_g
            return float(np.clip(self.cfg.fine_kp * error + self.cfg.fine_kd * q, -1.0, 1.0))
        return elevator

    def act(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        own_p_radps = float(obs[9])
        own_alt_m = float(obs[2]) * geo.FT2M
        own_phi_deg = float(obs[3])
        own_nz = float(obs[14])

        self._check_far_aim_v3_config()
        self._check_gated_gi_v33_config()
        g = compute_geometry(obs, cfg, core=self)
        if cfg.gated_gi_v33:
            # Recording only: this tick's gate record starts as "GI not acting".
            self._state["gv33_active"] = False
            self._state["gv33_w"] = 0.0
            self._state["gv33_adv"] = float("nan")
            self._state["gv33_ta_opp_vel"] = float("nan")
            self._state["gv33_ta_own"] = float("nan")

        if cfg.geometric_intercept:
            # User decision 10-04: feed the predictor every tick, including
            # merge_break ticks (that branch returns early below).
            self._state["gi_tick_count"] += 1
            self._state["gi_predictor"].update(obs, self._state["gi_tick_count"] / 60.0)

        if cfg.relative_motion_shadow:
            # Shadow-only diagnostics: reads obs/cfg, writes only the rms_*
            # keys of self._state; nothing computed here is used below.
            # shadow_step records its own failures; this guard catches the
            # rest (e.g. the import), so a shadow error can never reach the
            # live action or player_bfm.py's exception fallback.
            try:
                if self._state["rms_ok"]:
                    from .relative_motion import shadow_step
                    shadow_step(self._state, obs, cfg)
            except Exception as exc:
                try:
                    self._state["rms_ok"] = False
                    self._state["rms_error"] = type(exc).__name__
                    self._state["rms_error"] = f"{type(exc).__name__}: {exc}"
                except Exception:
                    pass  # recorded what it could; the live path goes on

        # Merge-break: identical to bfm_v0.py -- see BfmV1Config.
        # merge_break_warning_s docstring. Fires before any pursuit-law
        # gains and returns immediately. Only the rudder hook (independent
        # switch) is allowed to touch this branch.
        if 0.0 < g.time_to_cpa_s < cfg.merge_break_warning_s and g.predicted_miss_m < cfg.merge_break_safety_radius_m:
            mode = "merge_break"
            break_aileron = -AILERON_ROLL_SIGN * (1.0 if g.break_side_signed >= 0.0 else -1.0)
            break_elevator = ELEVATOR_PULL_SIGN * 1.0
            break_throttle = 0.0
            if cfg.merge_break_v1:
                mode += "+merge_break_v1"
                break_aileron, break_elevator, break_throttle = self._hook_merge_break(
                    g, obs, break_aileron, break_elevator, break_throttle
                )
                break_aileron = float(np.clip(break_aileron, -1.0, 1.0))
                break_elevator = float(np.clip(break_elevator, -1.0, 1.0))
                break_throttle = float(np.clip(break_throttle, 0.0, 1.0))
            rudder = 0.0
            if cfg.use_rudder:
                mode += "+rudder_v1"
                rudder = float(np.clip(self._hook_rudder(g, obs), -1.0, 1.0))
            self.mode = mode
            return np.array([break_aileron, break_elevator, rudder, break_throttle], dtype=np.float64)

        fine = g.off_boresight_actual_deg < cfg.fine_track_deg
        blend = min(1.0, g.off_boresight_actual_deg / cfg.fine_track_deg)
        roll_kp = cfg.roll_kp_fine + blend * (cfg.roll_kp - cfg.roll_kp_fine)
        roll_kd = cfg.roll_kd_fine + blend * (cfg.roll_kd - cfg.roll_kd_fine)

        if cfg.rl_tracking:
            # RL 接手點（docs/rl-spec.md §1/§2）：取代下面 else 分支原本的
            # target_g 分段公式＋近距軟化（lag_range_m），兩者都被視為
            # spec §1「RL 取代... target_g 分段」的一部分（v0/v1 同一段
            # code 連續計算 roll_error_deg／target_g 再套用近距軟化，RL
            # 直接給最終值，env 的 obs 已含 range_m，讓 policy 自己學近距
            # 行為 -- 這是規格沒明寫、實作者採的解讀，未列在 docs/rl-spec.md
            # §9，已在任務回報中另外標註給使用者確認）。
            rl_target_g = self._state.get("rl_target_g")
            rl_roll_error_deg = self._state.get("rl_roll_error_deg")
            if rl_target_g is None or rl_roll_error_deg is None:
                raise RuntimeError(
                    "BfmV1Config.rl_tracking=True but _BfmV1Core.set_rl_action() "
                    "was never called before this act() -- the RL env/deploy "
                    "wrapper must call it once per 4-tick decision step before "
                    "stepping ticks (docs/rl-spec.md §1/§2)."
                )
            roll_error_deg = float(rl_roll_error_deg)
            target_g = float(rl_target_g)
            mode = "rl_tracking"
        else:
            roll_error_deg = g.roll_error_deg
            target_g = (
                cfg.g_target_fine_min
                + (g.off_boresight_actual_deg / cfg.fine_track_deg) * (cfg.g_target_fine_max - cfg.g_target_fine_min)
                if fine
                else cfg.g_target_fine_max
                + min(1.0, (g.off_boresight_actual_deg - cfg.fine_track_deg) / (cfg.elev_full_deg - cfg.fine_track_deg))
                * (cfg.g_target_max - cfg.g_target_fine_max)
            )

            mode = "fine" if fine else "coarse"

            if g.range_m < cfg.lag_range_m:
                lag_scale = max(0.2, g.range_m / cfg.lag_range_m)
                roll_error_deg *= lag_scale
                target_g *= lag_scale
                mode += "+lag_range"

        if cfg.coarse_lead_v1 and not fine:
            # Consulted inside compute_geometry() above (same lead_scale>=1.0
            # gate) -- recomputed here only as a label, not re-executed.
            mode += "+coarse_lead_v1"

        if cfg.far_aim_v3:
            mode += "+far_aim_v3"

        if cfg.merge_lag_v1:
            mode += "+merge_lag_v1"
            roll_error_deg, target_g = self._hook_merge_lag(g, obs, roll_error_deg, target_g)
            if self._state.get("extend_ticks", 0) > 0:
                # label only: this tick was inside the hook's extend window
                mode += ":extend"

        aileron = AILERON_ROLL_SIGN * roll_kp * roll_error_deg - roll_kd * own_p_radps
        aileron = float(np.clip(aileron, -1.0, 1.0))

        if not fine and not cfg.rl_tracking:
            # RL-V1 決策 4（2026-09-30 使用者拍板）：rl_tracking=True 時這個
            # cos(roll_error_deg) 折減不再套用在 RL 給的 target_g 上（讓
            # policy 直接控制的量不被底層舵面律二次折減）。rl_tracking=False
            # 時 `not cfg.rl_tracking` 恆真，條件退化回原本的 `if not fine:`
            # ——同一段程式碼、位元相同。
            roll_track_gate = max(0.0, math.cos(math.radians(roll_error_deg)))
            target_g *= roll_track_gate

        target_nz = target_g
        default_elevator = float(np.clip(cfg.elev_g_kp * (own_nz - target_nz), -1.0, 1.0))
        if cfg.g_loop_v1 or cfg.g_loop_v2 or cfg.g_loop_v3:
            mode += "+g_loop_v1" if cfg.g_loop_v1 else ("+g_loop_v2" if cfg.g_loop_v2 else "+g_loop_v3")
            elevator = float(np.clip(self._hook_g_loop(g, obs, own_nz, target_g, default_elevator), -1.0, 1.0))
        else:
            elevator = default_elevator

        if cfg.fine_pi_control:
            # User decision 10-04: before the altitude guards, replacing the
            # g_loop elevator while off-boresight < 3 deg.
            elevator = self._hook_fine_pi_tracking(obs, g.off_boresight_actual_deg, elevator)
            if g.off_boresight_actual_deg < 3.0:
                mode += "+fine_pi"
        if cfg.fine_pd_control:
            if cfg.fine_pi_control:
                raise RuntimeError("fine_pd_control and fine_pi_control are mutually exclusive")
            elevator = self._hook_fine_pd_tracking(obs, g.off_boresight_actual_deg, elevator)
            if g.off_boresight_actual_deg < 3.0:
                mode += "+fine_pd"

        if own_alt_m < cfg.alt_no_dive_m:
            elevator = min(elevator, 0.0)
            mode += "+alt_no_dive"
        if own_alt_m < cfg.alt_hard_climb_m:
            elevator = min(elevator, ELEVATOR_PULL_SIGN * cfg.alt_hard_climb_pull)
            aileron = float(np.clip(
                -cfg.alt_hard_climb_roll_kp * own_phi_deg - cfg.alt_hard_climb_roll_kd * own_p_radps,
                -1.0, 1.0,
            ))
            mode += "+alt_hard_climb"

        if cfg.geometric_intercept and g.range_m > cfg.intercept_min_dist_m:
            # User decision 10-04: placed after the altitude guards, so it
            # overrides them; only SafetyWrapper acts on its output.
            if cfg.gated_gi_v33:
                # V3.3: base + w * (GI2 - base) on aileron/elevator only. w = 0 keeps
                # base untouched, w = 1 is exactly GI2 (endpoints taken as-is so that
                # w = 0 / w = 1 are bitwise base / GI2); the GI hook is not consulted
                # when w = 0. State keys are recording only.
                self._state["gv33_active"] = True
                w = self._gated_gi_weight(g, obs)
                if w > 0.0:
                    gi_aileron, gi_elevator = self._hook_geometric_intercept(obs, g.range_m)
                    if w >= 1.0:
                        aileron, elevator = gi_aileron, gi_elevator
                    else:
                        aileron = aileron + w * (gi_aileron - aileron)
                        elevator = elevator + w * (gi_elevator - elevator)
                    mode += "+gated_gi_v33"
            else:
                aileron, elevator = self._hook_geometric_intercept(obs, g.range_m)
                mode += "+geometric_intercept"

        default_throttle = _throttle_for_range(g.range_m, g.closure_mps, cfg)
        if cfg.rl_throttle:
            # RL 接手點（docs/rl-spec.md §2 油門開關）：取代 _throttle_for_range
            # 與 far_throttle_v1（rl_throttle 優先，far_throttle_v1 的 hook
            # 該 tick 不會被呼叫）。
            rl_throttle = self._state.get("rl_throttle")
            if rl_throttle is None:
                raise RuntimeError(
                    "BfmV1Config.rl_throttle=True but _BfmV1Core.set_rl_action() "
                    "was never called with a throttle value before this act() "
                    "(docs/rl-spec.md §2)."
                )
            throttle = float(np.clip(rl_throttle, 0.0, 1.0))
            mode += "+rl_throttle"
        elif cfg.far_throttle_v1:
            mode += "+far_throttle_v1"
            throttle = float(np.clip(self._hook_far_throttle(g, obs, default_throttle), 0.0, 1.0))
        else:
            throttle = default_throttle

        rudder = 0.0
        if cfg.use_rudder:
            mode += "+rudder_v1"
            rudder = float(np.clip(self._hook_rudder(g, obs), -1.0, 1.0))

        self.mode = mode
        return np.array([aileron, elevator, rudder, throttle], dtype=np.float64)


class BfmV1Agent(Agent):
    """bfm_v0 roll-and-pull pursuit law + v1 hook scaffold (docs/bfm-v1-
    diagnosis.md §4), with SafetyWrapper applied by default -- same
    structure as BfmV0Agent. With every BfmV1Config switch False (the
    default), behaves identically to BfmV0Agent."""

    def __init__(self, cfg: Optional[BfmV1Config] = None, safety_cfg: Optional[SafetyConfig] = None) -> None:
        self._core = _BfmV1Core(cfg)
        self._wrapper = SafetyWrapper(self._core, safety_cfg or SafetyConfig())

    def reset(self, side: int, init: InitInfo) -> None:
        self._wrapper.reset(side, init)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._wrapper.act(obs)

    def set_rl_action(
        self, target_g: float, roll_error_deg: float, throttle: Optional[float] = None
    ) -> None:
        """Convenience passthrough to ``_BfmV1Core.set_rl_action`` (see its
        docstring) so RL callers (``arena/rl/env.py``, ``arena/rl/
        deploy.py``) don't need to reach into the private ``_core``
        attribute. Only meaningful when ``cfg.rl_tracking``/``cfg.rl_throttle``
        is True; a no-op as far as SafetyWrapper is concerned (it only reads
        ``self._wrapper.act(obs)``'s output, never this)."""
        self._core.set_rl_action(target_g, roll_error_deg, throttle)

    @property
    def stats(self) -> Dict[str, int]:
        return self._wrapper.stats

    @property
    def mode(self) -> str:
        """Per-tick diagnostics label set by the last act() call (module
        docstring's "Mode label rule"). Empty string before the first
        act()/after reset()."""
        return self._core.mode
