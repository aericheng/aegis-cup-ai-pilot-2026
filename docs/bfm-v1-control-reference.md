# BFM v1 控制器參考文件（現況，非設計文件）

> 本文件只描述 `arena/agents/bfm_v1.py` 等現有程式碼**目前實際做了什麼**、數值是多少、在哪一行——不含任何修改建議、不提新演算法。所有事實附 `檔案:行號`。基準版本：`V1_BASE_0926`（定義見 §3.1 與 `TASK-STATE.md:117`）：
>
> ```
> bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150
> ```
>
> 其餘 `BfmV1Config`／`SafetyConfig` 欄位在這個基準下維持 dataclass 預設值（`arena/agent_spec.py:103-107` `build_bfm_v1` 只把 `agent-spec` 字串裡列出的欄位覆寫進去，見 `arena/agent_spec.py:62-80` `apply_overrides`）。

## 目錄
1. obs 26 欄對照表
2. action 4 欄（含 player 第 5 欄 state）
3. Config 全欄位表（`BfmV1Config` + `SafetyConfig`）
4. `compute_geometry` 逐項
5. `_BfmV1Core.act()` 每 tick 執行流程
6. 目前 6 個 hook 開關狀態
7. `SafetyWrapper` 規則
8. 裁判規則（arena vs. host_exe_0919）
9. 已量測數據索引
10. 快速查詢索引

---

## 1. obs 26 欄對照表

來源：`arena/sim.py:41-51`（`OBS_ICD_KEY_NAMES`，順序與 `player1_Loadmodel.py:59-86` 一致）＋ `arena/sim.py:197-210`（`icd_obs()` 組裝方式）。`obs` 是 `np.ndarray`，`shape=(26,)`，`float64`（`arena/agents/base.py:35`）。

own 段落（index 0–19）由 `OWN_ICD_PROPS`（`arena/sim.py:53-61`）依序讀出，`enemy` 段落（index 20–25）由 `ENEMY_ICD_PROPS`（`arena/sim.py:63-66`）依序讀出：own 有 20 個欄位（含姿態），enemy 只有 6 個欄位（位置 3 個 + 速度 3 個，**沒有姿態**）。

| index | 名稱 | 對應 JSBSim property | 單位 | 備註 |
|---|---|---|---|---|
| 0 | own_lat_deg | `position/lat-gc-deg` | 度 | |
| 1 | own_lon_deg | `position/long-gc-deg` | 度 | |
| 2 | own_alt_ft | `position/h-sl-ft` | 呎 | `bfm_v1.py:201` 用 `*geo.FT2M` 轉公尺 |
| 3 | own_roll_deg (phi) | `attitude/phi-deg` | 度 | `bfm_v1.py:196,609` 讀作 `own_phi_deg` |
| 4 | own_pitch_deg (theta) | `attitude/theta-deg` | 度 | `bfm_v1.py:196` |
| 5 | own_yaw_deg (psi) | `attitude/psi-deg` | 度 | `bfm_v1.py:196` |
| 6 | own_vn_fps | `velocities/v-north-fps` | 呎/秒 | NED 北分量 |
| 7 | own_ve_fps | `velocities/v-east-fps` | 呎/秒 | NED 東分量 |
| 8 | own_vd_fps | `velocities/v-down-fps` | 呎/秒 | NED 下分量（正值＝向下）；`safety.py:87` |
| 9 | own_p_radps | `velocities/p-rad_sec` | rad/s | 滾轉角速度；`bfm_v1.py:607` |
| 10 | own_q_radps | `velocities/q-rad_sec` | rad/s | 俯仰角速度；本檔控制律未讀取 |
| 11 | own_r_radps | `velocities/r-rad_sec` | rad/s | 偏航角速度；本檔控制律未讀取 |
| 12 | own_vc_fps | `velocities/vc-fps` | 呎/秒 | 校正空速；`safety.py:89` 轉節（`KT_PER_FPS`） |
| 13 | own_vt_fps | `velocities/vt-fps` | 呎/秒 | 真空速；本檔控制律未讀取 |
| 14 | own_g_acc (own_nz) | `accelerations/n-pilot-z-norm`（**已取負**） | G | **host ICD 慣例**：平飛≈+1、拉桿為正（`arena/sim.py:200-208`、`arena/agents/directions.py:41-62`），與原始 JSBSim 屬性符號相反；`bfm_v1.py:610` 讀作 `own_nz` |
| 15 | own_u_fps | `velocities/u-fps` | 呎/秒 | 機身座標 x（前）；本檔控制律未讀取 |
| 16 | own_v_fps | `velocities/v-fps` | 呎/秒 | 機身座標 y（右）；本檔控制律未讀取 |
| 17 | own_w_fps | `velocities/w-fps` | 呎/秒 | 機身座標 z（下）；本檔控制律未讀取 |
| 18 | own_alpha_deg | `aero/alpha-deg` | 度 | 攻角；本檔控制律未讀取 |
| 19 | own_beta_deg | `aero/beta-deg` | 度 | 側滑角；`_hook_rudder` 讀作 `obs[19]`（`bfm_v1.py:596-598`） |
| 20 | enemy_lat_deg | `position/lat-gc-deg`（enemy FDM） | 度 | `bfm_v1.py:198` |
| 21 | enemy_lon_deg | `position/long-gc-deg`（enemy FDM） | 度 | |
| 22 | enemy_alt_ft | `position/h-sl-ft`（enemy FDM） | 呎 | |
| 23 | enemy_vn_fps | `velocities/v-north-fps`（enemy FDM） | 呎/秒 | |
| 24 | enemy_ve_fps | `velocities/v-east-fps`（enemy FDM） | 呎/秒 | |
| 25 | enemy_vd_fps | `velocities/v-down-fps`（enemy FDM） | 呎/秒 | |

敵機只有 index 20–25（位置 3 + 速度 3），沒有姿態角（roll/pitch/yaw）——`compute_geometry` 只能用敵機速度向量估計機頭方向（`arena/agents/bfm_v1.py:199,209,223`），無法直接讀取敵機姿態；裁判端算 AA 則可用敵機真實姿態（`aa_reference="attitude"`，見 §8）。

---

## 2. action 4 欄（含 player 第 5 欄 state）

`Agent.act(obs)` 回傳 `np.ndarray`，`shape=(4,)`：`(aileron, elevator, rudder, throttle)`（`arena/agents/base.py:34-38`）；`ACTION_PROPS`＝`fcs/aileron-cmd-norm`, `fcs/elevator-cmd-norm`, `fcs/rudder-cmd-norm`, `fcs/throttle-cmd-norm`（`arena/sim.py:68-71`）。

| index | 名稱 | 範圍 | 符號慣例（實測值） | 量測方式 |
|---|---|---|---|---|
| 0 | aileron | [-1, 1] | `AILERON_ROLL_SIGN = +1.0`：`aileron=+0.5` 1 秒後 `p-rad_sec` 到 +1.18（右滾）（`arena/agents/directions.py:12-24`） | DualSim side A，1 秒開環步階，seed 0 |
| 1 | elevator | [-1, 1] | `ELEVATOR_PULL_SIGN = -1.0`：`elevator=-0.5` 1 秒後 `theta` +8.33°（機頭上仰）、原始 JSBSim `n-pilot-z-norm` −1.67（拉桿）；**這是對原始 JSBSim 屬性的符號**，不是對 `obs[14]`（`arena/agents/directions.py:14,41-62`） | 同上 |
| 2 | rudder | [-1, 1] | `RUDDER_YAW_SIGN = -1.0`：`rudder=+0.5` 1 秒後 `r-rad_sec` −0.005（機頭左偏）、`psi` −0.32°；滿舵 3 秒僅改航向 −0.96°、偏航率 3 秒內衰減到約 1/3（效果很小，只測過此一飛行條件）（`arena/agents/directions.py:26-39`） | DualSim side A，~340 kt 平飛，seed 0/1/2，2026-09-25 量測 |
| 3 | throttle | [0, 1] | 無方向性，純油門量 | — |

`elevator`／`obs[14]` 的符號換算（供理解 §5、§7 的公式，非建議）：因為 `obs[14]`（own_g_acc）是「已取負」的 host 慣例（平飛≈+1、拉桿為正），要判斷「這個 elevator 指令是不是在拉桿」須算 `pull_cmd = elevator * ELEVATOR_PULL_SIGN`（`pull_cmd>0` 代表拉桿），再與 `obs[14]` 同號比較（`arena/agents/directions.py:59-62`，`arena/agents/safety.py:122-124` 實際用法）。

**player 第 5 欄 state（不由控制器產生）**：`player/player_bfm.py` 送出的 UDP CMD 封包是 30 bytes ＝ 5 個 little-endian float（aileron, elevator, rudder, throttle, `player_state`）+ 10-byte tail `b"PLAYER_CMD"`（`player/player_bfm.py:12-14`）。第 5 個 float `player_state` 是 `player_bfm.py` 自己的握手狀態機（0＝尚未收到有效位置、1＝收到第一筆有效經緯度、2＝本回合已收滿 60 個封包），與 `Agent.act()` 的 4 值輸出無關：`self.player_state = 0.0`（`player/player_bfm.py:292,340`）→ `1.0`（`player/player_bfm.py:357`）→ `2.0`（`player/player_bfm.py:359`），由 `_send_cmd(action, self.player_state)`（`player/player_bfm.py:582,591`）把控制器輸出的 4 值與這個獨立算出的第 5 值一起打包送出（`player/player_bfm.py:361-368`）。

---

## 3. Config 全欄位表

### 3.1 `BfmV1Config`（`arena/agents/bfm_v1.py:78-147`）

「V1_BASE_0926」欄標示此基準下的實際值（無標示＝沿用預設值）。

| 欄位 | 定義行 | 預設值 | V1_BASE_0926 | 單位 | 用到的行 | 該行做什麼 |
|---|---|---|---|---|---|---|
| `lead_time_s` | :82 | 0.5 | （預設） | s | `bfm_v1.py:222` | `lead_time_eff = lead_time_s * lead_scale`：前置時間上限 |
| `fine_track_deg` | :83 | 3.0 | （預設） | deg | `bfm_v1.py:221,638,639,646,649` | fine/coarse 分界角、`lead_scale`／`blend` 分母 |
| `roll_kp` | :84 | 1/90≈0.011111 | （預設） | 1/deg | `bfm_v1.py:640,673` | coarse 端（blend=1）滾轉比例增益上限 |
| `roll_kd` | :85 | 0.15 | （預設） | s/rad | `bfm_v1.py:641,673` | coarse 端滾轉角速度阻尼增益上限 |
| `roll_kp_fine` | :86 | 1/120≈0.008333 | （預設） | 1/deg | `bfm_v1.py:640` | fine 端（blend=0）滾轉比例增益下限 |
| `roll_kd_fine` | :87 | 0.30 | （預設） | s/rad | `bfm_v1.py:641` | fine 端滾轉角速度阻尼增益（比 coarse 端大） |
| `elev_full_deg` | :88 | 20.0 | （預設） | deg | `bfm_v1.py:649` | coarse 端 `target_g` 內插到 `g_target_max` 的偏軸角上限 |
| `g_target_fine_min` | :89 | 1.3 | （預設） | G | `bfm_v1.py:645` | fine 端 `target_g` 下限（正對目標時） |
| `g_target_fine_max` | :90 | 2.5 | （預設） | G | `bfm_v1.py:646,648` | fine 端上限 = coarse 端下限 |
| `g_target_max` | :91 | 6.5 | （預設） | G | `bfm_v1.py:650` | coarse 端 `target_g` 上限 |
| `elev_g_kp` | :92 | 0.16 | **0.3** | 1/G | `bfm_v1.py:681` | `default_elevator = clip(elev_g_kp*(own_nz-target_nz),-1,1)`：G 追蹤 P 增益 |
| `standoff_m` | :96 | 300.0 | （預設） | m | `bfm_v1.py:269` | 站位油門律法的目標距離 |
| `station_tau_s` | :97 | 10.0 | （預設） | s | `bfm_v1.py:270` | 距離誤差轉「期望接近率」的時間常數 |
| `max_closure_mps` | :98 | 80.0 | （預設） | m/s | `bfm_v1.py:270` | 期望接近率飽和上限 |
| `station_base_throttle` | :99 | 0.5 | （預設） | — | `bfm_v1.py:272` | 站位 P 控制器基準油門 |
| `station_kp` | :100 | 0.01 | （預設） | 1/(m/s) | `bfm_v1.py:272` | 接近率誤差轉油門的比例增益 |
| `safe_decel_mps2` | :101 | 3.5 | （預設） | m/s² | `bfm_v1.py:277-278` | 判斷是否需要提早減速的假設最大減速度 |
| `lag_range_m` | :102 | 150.0 | （預設） | m | `bfm_v1.py:280`（油門歸零）、`bfm_v1.py:655-659`（roll_error/target_g 軟化） | **同一欄位在兩處各自把守一個近距離行為**（見 §5） |
| `merge_break_warning_s` | :109 | 5.0 | **6.0** | s | `bfm_v1.py:618` | merge-break 分支觸發條件之一：`0 < time_to_cpa_s < 這個值` |
| `merge_break_safety_radius_m` | :110 | 50.0 | **150** | m | `bfm_v1.py:618` | merge-break 分支觸發條件之二：`predicted_miss_m < 這個值` |
| `alt_no_dive_m` | :113 | 1000.0 | **1800** | m | `bfm_v1.py:688` | 低於此高度時 elevator 禁止為正（禁止推桿） |
| `alt_hard_climb_m` | :114 | 900.0 | **1500** | m | `bfm_v1.py:691` | 低於此高度時強制至少一定拉桿量＋接管副翼 |
| `alt_hard_climb_pull` | :115 | 0.7 | （預設） | — | `bfm_v1.py:692` | `alt_hard_climb` 觸發時 elevator 至少 `ELEVATOR_PULL_SIGN*0.7` |
| `alt_hard_climb_roll_kp` | :116 | 1/60≈0.016667 | （預設） | 1/deg | `bfm_v1.py:694` | `alt_hard_climb` 觸發時接管副翼的比例增益 |
| `alt_hard_climb_roll_kd` | :117 | 0.15 | （預設） | s/rad | `bfm_v1.py:695` | 同上，角速度阻尼增益 |
| `far_throttle_v1` | :125 | False | （預設 False） | bool | `bfm_v1.py:700` | 是否呼叫 `_hook_far_throttle` |
| `g_loop_v1` | :128 | False | （預設 False） | bool | `bfm_v1.py:682` | 是否呼叫 `_hook_g_loop`（**目前該 hook 仍 raise NotImplementedError**，見 §6） |
| `coarse_lead_v1` | :131 | False | （預設 False） | bool | `bfm_v1.py:224`（compute_geometry 內實際換點）、`bfm_v1.py:661`（act 內僅加標籤） | 是否呼叫 `_hook_coarse_lead` |
| `merge_lag_v1` | :135 | False | **True** | bool | `bfm_v1.py:666-671` | 是否呼叫 `_hook_merge_lag` |
| `merge_break_v1` | :139 | False | **True** | bool | `bfm_v1.py:623-630` | 是否呼叫 `_hook_merge_break` |
| `use_rudder` | :145 | False | （預設 False） | bool | `bfm_v1.py:632-634`（merge_break 分支內）、`bfm_v1.py:707-709`（一般分支內） | 是否呼叫 `_hook_rudder` |

### 3.2 `SafetyConfig`（`arena/agents/safety.py:38-65`）

`BfmV1Agent` 一律用 `SafetyConfig()` 預設值（`arena/agent_spec.py:104-106`：`agent-spec` 沒有在覆寫目標裡指名 `SafetyConfig` 欄位時就是空 dataclass），V1_BASE_0926 的 spec 字串未覆寫任何 `SafetyConfig` 欄位，故全部為預設值。

| 欄位 | 定義行 | 預設值 | 單位 | 用到的行 | 該行做什麼 |
|---|---|---|---|---|---|
| `floor_m` | :51 | 600.0 | m | `safety.py:93` | 地面規則觸發高度門檻 |
| `look_ahead_s` | :52 | 5.0 | s | `safety.py:92` | 用目前下沉率外推 5 秒後高度，用於提早觸發 |
| `recover_margin_m` | :53 | 200.0 | m | `safety.py:94` | 解除地面規則所需的高度餘裕（`floor_m + recover_margin_m` 以上且正在爬升） |
| `ground_pull_g` | :54 | 8.0 | G | `safety.py:109` | 地面規則接管時的目標拉桿 G |
| `ground_roll_kp` | :55 | 1/60≈0.016667 | 1/deg | `safety.py:102` | 地面規則接管時副翼 P 增益（壓平坡度） |
| `ground_roll_kd` | :56 | 0.15 | s/rad | `safety.py:102` | 同上，角速度阻尼增益 |
| `ground_g_kp` | :57 | 0.6 | 1/G | `safety.py:110` | 地面規則接管時 elevator P 增益 |
| `g_soft` | :60 | 7.0 | G | `safety.py:114,126` | G 限制規則開始介入的門檻 |
| `g_hard` | :61 | 8.5 | G | `safety.py:126` | G 限制規則把 elevator 縮放到 0 的門檻 |
| `min_speed_kt` | :64 | 180.0 | kt | `safety.py:130` | 最低空速規則觸發門檻 |
| `min_speed_elevator_limit` | :65 | 0.3 | — | `safety.py:133` | 最低空速規則接管時把 elevator 夾到 `[-0.3, 0.3]` |

---

## 4. `compute_geometry` 逐項（`arena/agents/bfm_v1.py:182-260`）

函式簽章：`compute_geometry(obs, cfg, core=None)`。與 `bfm_v0.py` 的同名函式公式完全相同，唯一差異是當 `core` 不是 `None` 且 `cfg.coarse_lead_v1` 為 True 且 `lead_scale>=1.0`（粗追模式）時，會呼叫 `core._hook_coarse_lead(...)` 換掉預設前置瞄準點（`bfm_v1.py:224-229`）。座標系全程 NED（North-East-Down），距離公尺，角度度（`_deg` 後綴）或弧度（`_rad`／無後綴的三角函式中間值）。

| 量 | 定義（照程式碼） | 座標系/單位 | 正負號意義 |
|---|---|---|---|
| `own_pos_ned` | `[0, 0, -own_alt_m]`（`bfm_v1.py:203`） | NED，m | 以本機自身為原點，Down 分量＝負海拔 |
| `enemy_pos_ned` | `geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)`（`bfm_v1.py:204`） | NED，m（以「本機目前經緯度」為原點，每 tick 重算） | — |
| `los_actual_ned` | `enemy_pos_ned - own_pos_ned`（`bfm_v1.py:205`） | NED，m | 本機指向敵機的向量（非前置） |
| `range_m` | `norm(los_actual_ned)`（`bfm_v1.py:206`） | m | 純量距離 |
| `own_vel_ned` / `enemy_vel_ned` | `[vn,ve,vd]*FT2M`（`bfm_v1.py:208-209`） | NED，m/s | 由 obs 的 fps 值換算 |
| `rel_vel_ned` | `enemy_vel_ned - own_vel_ned`（`bfm_v1.py:210`） | NED，m/s | `= d(los_actual_ned)/dt` |
| `range_rate` | `dot(los_actual_ned, rel_vel_ned)/range_m`（`bfm_v1.py:211-214`，`range_m<=1e-6` 時為 0） | m/s | 正值＝距離變大（拉開） |
| `closure_mps` | `-range_rate`（`bfm_v1.py:215`） | m/s | 正值＝距離變小（接近） |
| `off_boresight_actual_deg` | 把 `los_actual_ned`（非前置）轉機身座標後 `atan2(hypot(y,z), x)`（`bfm_v1.py:217-219`） | deg，[0,180] | 機頭到「敵機目前實際位置」的全 3D 夾角（不含前置） |
| `lead_scale` | `min(1.0, off_boresight_actual_deg / fine_track_deg)`（`bfm_v1.py:221`） | 無因次，[0,1] | 0＝正對目標，1＝已達/超過 `fine_track_deg`（粗追飽和） |
| `lead_time_eff` | `lead_time_s * lead_scale`（`bfm_v1.py:222`） | s | 隨 `lead_scale` 從 0 線性升到 `lead_time_s`（0.5s） |
| `aim_ned`（預設） | `los_actual_ned + enemy_vel_ned * lead_time_eff`（`bfm_v1.py:223`） | NED，m | 敵機位置沿其目前速度外推 `lead_time_eff` 秒的線性前置點 |
| `aim_ned`（`coarse_lead_v1` 開啟且 `lead_scale>=1.0` 時） | 被 `core._hook_coarse_lead(obs, los_actual_ned, enemy_vel_ned, off_boresight_actual_deg, aim_ned)` 的回傳值取代（`bfm_v1.py:224-229`） | 同上 | 見 §6 |
| `roll_error_deg` | 把 `aim_ned`（前置點）轉機身座標得 `(x_b,y_b,z_b)`，`lateral_mag=hypot(y_b,z_b)`；`0.0` 若 `lateral_mag<1e-6`，否則 `atan2(y_b, -z_b)`（`bfm_v1.py:230-233`） | deg，(-180,180] | 前置瞄準點在機身 y-z 平面（右／上）的方位角：正值傾向「向右滾」方向 |
| `off_boresight_deg` | `atan2(lateral_mag, x_b)`（`bfm_v1.py:234`） | deg，[0,180] | 機頭到**前置瞄準點**（非 `off_boresight_actual_deg` 的實際目標）的全 3D 夾角 |
| `time_to_cpa_s` | `rel_speed_sq>1e-6` 時 `-dot(los_actual_ned, rel_vel_ned)/rel_speed_sq`；否則 `-1.0`（`bfm_v1.py:236-244`） | s | 假設等速度直線運動下，距離最近點（CPA）發生的時間（可能為負＝已過 CPA） |
| `miss_vec_ned` | `los_actual_ned + rel_vel_ned * time_to_cpa_s`（`bfm_v1.py:239`，`rel_speed_sq<=1e-6` 時為 `los_actual_ned`） | NED，m | CPA 當下的相對位置向量 |
| `predicted_miss_m` | `norm(miss_vec_ned)`（`bfm_v1.py:240`，`rel_speed_sq<=1e-6` 時為 `range_m`） | m | 預測最近距離 |
| `right_hat_ned` | `[-sin(psi), cos(psi), 0]`（`bfm_v1.py:247`） | NED 單位向量 | 本機機身 +y（右翼）方向在水平面的分量 |
| `break_side_signed` | `dot(miss_vec_ned[:2], right_hat_ned[:2])`（`bfm_v1.py:248`） | m（帶號） | 正值＝CPA 時敵機在本機右側，負值＝左側；`0.0`＝正迎頭（見 `bfm_v1.py:532-533` 的處理） |

`off_boresight_actual_deg`（無前置）與 `off_boresight_deg`（有前置）是兩個不同的量：`target_g` 分段公式（§5）用前者，`roll_error_deg`／`aileron`（轉向目標）用後者所衍生的 `roll_error_deg`。`fine`/`coarse` 模式判斷（`bfm_v1.py:638`）也用 `off_boresight_actual_deg`，與 `coarse_lead_v1` 在 `compute_geometry` 內的觸發條件（`bfm_v1.py:224`：`lead_scale>=1.0` ⟺ `off_boresight_actual_deg>=fine_track_deg`）是同一個判斷式。

---

## 5. `_BfmV1Core.act()` 每 tick 執行流程（`arena/agents/bfm_v1.py:605-712`）

### 5.1 流程圖

```
act(obs)
 │  own_p_radps=obs[9]; own_alt_m=obs[2]*FT2M; own_phi_deg=obs[3]; own_nz=obs[14]   (:607-610)
 │  g = compute_geometry(obs, cfg, core=self)                                       (:612)
 │
 ├─[A] 0 < g.time_to_cpa_s < merge_break_warning_s(6.0)                             (:618)
 │      AND g.predicted_miss_m < merge_break_safety_radius_m(150) ?
 │        │YES
 │        ├─ mode="merge_break"                                                     (:619)
 │        ├─ 預設 break_aileron/elevator/throttle（v0 公式，見 5.2 節 A）             (:620-622)
 │        ├─ merge_break_v1=True → mode+="+merge_break_v1"；三值被 _hook_merge_break 取代並各自 clip (:623-630)
 │        ├─ use_rudder=False（V1_BASE_0926）→ rudder=0.0（若 True 才呼叫 _hook_rudder） (:631-634)
 │        └─ self.mode=mode; RETURN [aileron, elevator, rudder, throttle]           (:635-636)
 │        （提早 return：不經過下面 fine/coarse、增益、高度守衛、油門邏輯）
 │        │NO ↓
 │
 ├─[B] fine = off_boresight_actual_deg < fine_track_deg(3.0°)                       (:638)
 │      blend = min(1, off_boresight_actual_deg/fine_track_deg)                     (:639)
 │      roll_kp/roll_kd = 內插(fine↔coarse 兩組增益, blend)                          (:640-641)
 │      roll_error_deg = g.roll_error_deg; target_g = 分段公式（見 5.2 節 B）          (:643-651)
 │      mode = "fine" 或 "coarse"                                                    (:653)
 │
 ├─[C] g.range_m < lag_range_m(150) ?                                               (:655)
 │        │YES → lag_scale=max(0.2, range_m/150); roll_error_deg*=lag_scale;
 │        │      target_g*=lag_scale; mode+="+lag_range"                            (:656-659)
 │
 ├─[D] coarse_lead_v1 AND not fine → mode+="+coarse_lead_v1"（純標籤，換點已在 compute_geometry 做過）(:661-664)
 │
 ├─[E] merge_lag_v1=True（V1_BASE_0926）→ mode+="+merge_lag_v1";
 │      (roll_error_deg, target_g) = _hook_merge_lag(g, obs, roll_error_deg, target_g);
 │      若 self._state["extend_ticks"]>0 → mode+=":extend"                          (:666-671)
 │
 ├─[F] aileron = AILERON_ROLL_SIGN*roll_kp*roll_error_deg - roll_kd*own_p_radps; clip[-1,1] (:673-674)
 │
 ├─[G] not fine → target_g *= roll_track_gate = max(0, cos(radians(roll_error_deg))) (:676-678)
 │
 ├─[H] default_elevator = clip(elev_g_kp*(own_nz-target_g), -1, 1)                  (:680-681)
 │      g_loop_v1=False（V1_BASE_0926）→ elevator=default_elevator                   (:682-686)
 │      （若 True：呼叫 _hook_g_loop——目前仍 raise NotImplementedError，見 §6）
 │
 ├─[I] own_alt_m < alt_no_dive_m(1800) ?  → elevator=min(elevator,0.0); mode+="+alt_no_dive" (:688-690)
 │
 ├─[J] own_alt_m < alt_hard_climb_m(1500) ?
 │        → elevator=min(elevator, ELEVATOR_PULL_SIGN*0.7)
 │          aileron = clip(-alt_hard_climb_roll_kp*own_phi_deg - alt_hard_climb_roll_kd*own_p_radps, -1,1)
 │          （整個覆蓋 [F] 算出的 aileron）
 │          mode+="+alt_hard_climb"                                                 (:691-697)
 │
 ├─[K] default_throttle = _throttle_for_range(range_m, closure_mps, cfg)（見 5.3 節）  (:699)
 │      far_throttle_v1=False（V1_BASE_0926）→ throttle=default_throttle             (:700-704)
 │      （若 True：呼叫 _hook_far_throttle——目前是 pass-through，見 §6，結果仍等於 default_throttle）
 │
 ├─[L] use_rudder=False（V1_BASE_0926）→ rudder=0.0                                  (:706-709)
 │      （若 True：mode+="+rudder_v1"; rudder=_hook_rudder(g,obs)）
 │
 └─ self.mode=mode; RETURN [aileron, elevator, rudder, throttle]                    (:711-712)
```

### 5.2 節 A／B 公式細節

**A（merge_break 預設值，`bfm_v1.py:620-622`）**：
- `break_aileron = -AILERON_ROLL_SIGN * (1.0 if break_side_signed>=0 else -1.0)`：`AILERON_ROLL_SIGN=+1`，`break_side_signed>=0`（敵機在本機右側）時 `break_aileron=-1.0`（滿舵左滾，遠離敵機那一側）。
- `break_elevator = ELEVATOR_PULL_SIGN*1.0 = -1.0`（滿拉）。
- `break_throttle = 0.0`。

**B（`target_g` 分段公式，`bfm_v1.py:644-651`）**：
```
target_g =
  g_target_fine_min + (off_boresight_actual_deg/fine_track_deg)*(g_target_fine_max-g_target_fine_min)   若 fine
  g_target_fine_max + min(1, (off_boresight_actual_deg-fine_track_deg)/(elev_full_deg-fine_track_deg))
                        * (g_target_max-g_target_fine_max)                                              若 coarse
```
預設數值下：fine 段從 1.3G（正對目標）線性升到 2.5G（`off_boresight_actual_deg=3°`）；coarse 段從 2.5G（3°）線性升到 6.5G（20°），20° 以上飽和在 6.5G。`fine`/`blend`/`target_g` 三處都用 `off_boresight_actual_deg`（非前置角），與 `roll_error_deg`（用前置點算出）是兩條不同的量。

### 5.3 `_throttle_for_range`（`arena/agents/bfm_v1.py:263-282`，與 `bfm_v0.py` 相同，未被 v1 修改，只有其**回傳值**可能被 `_hook_far_throttle` 攔截）

```
range_error_m = range_m - standoff_m                                    # 300 m
desired_closure_mps = clip(range_error_m/station_tau_s, -max_closure_mps, max_closure_mps)  # ±80 m/s
closure_err = desired_closure_mps - closure_mps
throttle = clip(station_base_throttle + station_kp*closure_err, 0, 1)   # 基準 0.5

若 closure_mps > 0（正在接近）：
  denom = max(range_m - standoff_m, 1.0)
  a_required = closure_mps**2 / (2*denom)                               # 停在 standoff_m 所需減速度
  若 a_required > safe_decel_mps2(3.5)：
    throttle = min(throttle, clip(1 - a_required/safe_decel_mps2, 0, 1))

若 range_m < lag_range_m(150)：throttle = 0.0                            # 硬性歸零，不論上面算出多少
```

---

## 6. 目前 6 個 hook 開關狀態

6 個開關對應 `_BfmV1Core` 上的 6 個 `_hook_*` 方法；呼叫時機、簽章見各自 docstring（`bfm_v1.py`）。下表只描述**目前程式碼實際內容**，不是設計說明。

| 開關 | 定義行 | V1_BASE_0926 | hook 方法 | 呼叫時機（簡述） | 簽章 | 目前程式碼實際內容（逐行摘） | `self._state` 用到的鍵 |
|---|---|---|---|---|---|---|---|
| `far_throttle_v1` | `:125` | False | `_hook_far_throttle`（`:316-343`） | 非 merge-break 分支，每 tick 都呼叫 | `(g, obs, default_throttle) -> float` | `return float(default_throttle)`（`:343`）——純 pass-through，不改變任何值 | 未讀寫 `self._state` |
| `g_loop_v1` | `:128` | False | `_hook_g_loop`（`:345-375`） | act() 內 elevator P 控制算完 `default_elevator` 之後、高度守衛之前 | `(g, obs, own_nz, target_g, default_elevator) -> float` | `raise NotImplementedError(...)`（`:375`）——**若把 `g_loop_v1` 設 True 會直接拋例外**（事實描述，非建議） | 未讀寫（尚未實作） |
| `coarse_lead_v1` | `:131` | False | `_hook_coarse_lead`（`:377-426`） | `compute_geometry()` 內部，僅粗追模式（`lead_scale>=1.0`）時 | `(obs, los_actual_ned, enemy_vel_ned, off_boresight_actual_deg, default_aim_ned) -> np.ndarray` | `lead_time_s=1.2`（`:419`）；`new_aim_point = los_actual_ned + enemy_vel_ned*1.2`（`:421-426`），回傳固定 1.2 秒前置的瞄準點，取代 `default_aim_ned` | 未讀寫 `self._state` |
| `merge_lag_v1` | `:135` | **True** | `_hook_merge_lag`（`:428-489`） | act() 已算出 v0 版 `roll_error_deg`/`target_g`（含 lag_range 軟化）之後、且不在 merge-break 分支時，每 tick | `(g, obs, default_roll_error_deg, default_target_g) -> (roll_error_deg, target_g)` | 若 `self._state["merge_active"]` 為 True：設 `extend_ticks=120`、`merge_active=False`（`:470-473`）。若 `extend_ticks>0`：遞減、回傳 `target_g=1.5`、`roll_error_deg=-obs[3]`（把 roll 誤差設為「目前坡度的負值」＝目標讓機翼回到水平）（`:476-486`）。否則回傳未修改的 `default_roll_error_deg`/`default_target_g`（`:489`） | 讀寫 `merge_active`、寫入/遞減 `extend_ticks` |
| `merge_break_v1` | `:139` | **True** | `_hook_merge_break`（`:491-573`） | merge-break 分支觸發（`0<time_to_cpa_s<merge_break_warning_s` 且 `predicted_miss_m<merge_break_safety_radius_m`）時，每 tick，取代該分支的 `(aileron, elevator, throttle)` | `(g, obs, default_aileron, default_elevator, default_throttle) -> (aileron, elevator, throttle)` | 設 `self._state["merge_active"]=True`（`:528`）。`break_side = 1.0 if break_side_signed>0 else (預設1.0 若==0 else -1.0)`（`:531-535`），寫入 `self._state["merge_side"]`（`:537`）。`target_roll_deg = -80.0*break_side`（`:540`），與目前 `obs[3]`（roll，度）算出 `roll_error_rad`（`atan2(sin,cos)` 正規化，`:541-547`）。`aileron = roll_error_rad*1.5*AILERON_ROLL_SIGN`，clip[-1,1]（`:550-552`）。依 `abs(roll_error_deg)` 決定拉桿量（unload-to-roll）：>45°→0.1、<15°→1.0、中間線性內插（`:556-566`），`elevator = elevator_pull*ELEVATOR_PULL_SIGN`（`:568`）。`throttle=1.0`（`:571`） | 寫入 `merge_active`、`merge_side` |
| `use_rudder` | `:145` | False | `_hook_rudder`（`:575-603`） | merge-break 分支與一般分支都會在 return 前呼叫（若開關為 True） | `(g, obs) -> float` | `ERROR_INDEX=19`（`obs[19]`＝`own_beta_deg`，側滑角，度）（`:597-598`）；`rudder = clip(beta_deg*0.5*RUDDER_YAW_SIGN, -1, 1)`（`:600-602`） | 未讀寫 `self._state` |

`reset()`（`bfm_v1.py:298-308`）把 `self._state` 初始化為 `{"merge_active": False, "merge_side": 1.0, "extend_ticks": 0}`（`:304-306`）；這是唯一建立 `self._state` 的地方（`__init__` 不建立，見模組 docstring 的 "State rule"，`bfm_v1.py:28-38`）。目前只有 `_hook_merge_break` 與 `_hook_merge_lag` 實際讀寫 `self._state`；其餘三個 hook（`far_throttle`／`coarse_lead`／`rudder`）現有程式碼不讀寫它。

`mode` 字串組成規則（`bfm_v1.py:40-60`）：base 標籤（`"merge_break"`/`"fine"`/`"coarse"`）＋依程式執行順序附加的 modifier（`"lag_range"`／`"alt_no_dive"`／`"alt_hard_climb"`／`"coarse_lead_v1"`／`"merge_lag_v1"`（可能再加 `":extend"`）／`"g_loop_v1"`／`"far_throttle_v1"`／`"rudder_v1"`／`"merge_break_v1"`）；`"*_v1"` 標籤只代表「這個 tick 有呼叫到該 hook」，不代表 hook 有改變數值。

---

## 7. `SafetyWrapper` 規則（`arena/agents/safety.py:68-139`）

`BfmV1Agent.act()` 實際上是 `self._wrapper.act(obs)`（`bfm_v1.py:728-729`），`self._wrapper = SafetyWrapper(self._core, safety_cfg)`（`bfm_v1.py:723`）。`SafetyWrapper.act()` 先呼叫 `inner.act(obs)`（即 `_BfmV1Core.act()`，`safety.py:82`），再依下列優先序覆寫／夾限，**控制器本身無法繞過**：

| 規則 | 優先序 | 觸發條件 | 動作 | 數值 |
|---|---|---|---|---|
| 1. ground（地面規則） | 最高 | `alt_m < floor_m(600)` 或 `alt_m - vd_mps*look_ahead_s(5) < floor_m`（`safety.py:92-93`）；一旦觸發用 `self._ground_active` 鎖存，直到 `alt_m > floor_m+recover_margin_m(800)` 且 `vd_mps<0`（正在爬升）才解除（`safety.py:94-98`） | 整個 action 被取代：`aileron=clip(-ground_roll_kp(1/60)*phi_deg - ground_roll_kd(0.15)*own_p_radps,-1,1)`；`elevator=clip(ground_g_kp(0.6)*(nz-ground_pull_g(8.0)),-1,0)`（只允許拉桿方向）；`rudder=0.0`；`throttle=1.0`（`safety.py:100-111`） | `floor_m=600`／`ground_pull_g=8.0` |
| 2. g_limit（G 限制） | 次高（只在 rule 1 未觸發時檢查） | `abs(nz) > g_soft(7.0)`（`safety.py:114`），且 `pull_cmd=action[1]*ELEVATOR_PULL_SIGN`、`would_increase = pull_cmd*nz>0`（這個指令會讓 \|G\| 進一步變大）（`safety.py:122-124`） | 若 `would_increase`：`scale=clip((g_hard(8.5)-abs(nz))/(g_hard-g_soft),0,1)`；`action[1]*=scale`（elevator 按比例縮小到 0，在 `abs(nz)>=8.5` 時完全歸零）（`safety.py:125-127`） | `g_soft=7.0`／`g_hard=8.5` |
| 3. speed_floor（最低空速） | 最低（rule 1/2 之後仍檢查） | `vc_kt < min_speed_kt(180)`（`safety.py:130`） | `action[3]=1.0`（滿油門）；`action[1]=clip(action[1], -min_speed_elevator_limit(0.3), 0.3)`（elevator 夾限） | `min_speed_kt=180`／`min_speed_elevator_limit=0.3` |
| 最終 | — | 一律執行 | `action` 四欄各自再 clip 到合法範圍（`[-1,1]`/`[-1,1]`/`[-1,1]`/`[0,1]`）（`safety.py:135-138`） | — |

`self.stats = {"ground":0,"g_limit":0,"speed_floor":0}`（`safety.py:72,77`）每次觸發條件成立就 `+=1`（不論該規則有沒有實際改變輸出），`BfmV1Agent.stats` 屬性直接回傳它（`bfm_v1.py:731-733`）。三條規則彼此互斥執行（`ground` 觸發時直接 `return`，`g_limit`/`speed_floor` 不會再檢查同一 tick；`safety.py:100-111` 的 `return` 語句），`g_limit` 與 `speed_floor` 則可能同一 tick 都命中（`speed_floor` 在 `g_limit` 之後仍會檢查並可能再夾一次 `action[1]`）。

---

## 8. 裁判規則（`arena/referee.py`，與 host_exe_0919 一致部分）

裁判只吃兩機的 `AircraftState`（NED 位置/速度、`psi`/`theta`、高度、G），不經過 `obs` ICD（`arena/referee.py:22-36`）。

**TA / AA 定義**（`arena/geometry.py:56-100`）：
- `TA`（`track_angle_deg`）＝本機機頭方向（`nose_direction_ned(own_psi,own_theta)`）與「本機→敵機」LOS 向量的夾角，0°＝機頭正對敵機（`geometry.py:56-65`）。
- `AA`（`aspect_angle_deg`）＝敵機尾方向與「敵機→本機」LOS 向量的夾角，0°＝本機在敵機正後方（理想射擊位置），180°＝本機在敵機正前方（`geometry.py:68-100`）。`aa_reference="attitude"`（`config.py:124`，host 已確認用敵機姿態軸）時敵機尾方向＝`-nose_direction_ned(enemy_psi,enemy_theta)`；裁判可讀兩機完整 FDM 狀態故可用姿態，agent 只能靠敵機速度向量估計。

| 規則 | 條件 | 數值 |
|---|---|---|
| 攻擊錐（cone） | `abs(TA) <= cone_half_angle_deg` 且 `min_m<=distance_m<=max_m`（`referee.py:204-205`）；**只看 TA，不看 AA** | `cone_half_angle_deg=1.0°`（`config.py:68`）；`attack_min_range_ft=500`／`attack_max_range_ft=3000`（`config.py:69-70`）→ 152.4–914.4 m |
| 擊殺累積 | 每 tick 若在錐內，`t_att[side]+=dt`；`kill_requires_continuous=False`（預設）→ **出錐不歸零**，累積秒數達標即擊殺（`referee.py:207-212,232-238`） | `kill_seconds=3.0`（`config.py:73`） |
| G 罰（`|G|>9` 計時扣分） | 每 tick `abs(g) > g_limit(9.0)` 時 `t_g[side]+=dt`（`referee.py:195-198`）；`g_limit_mode="penalty"`（預設，非 `instant_loss`）→ 不直接判負，只累積秒數 | `g_limit=9.0`（`config.py:84`），扣分見下方 `s_adv` 公式 `w_g` 項 |
| 墜毀 | `alt_m < crash_alt_m` 判負（`referee.py:222-226`） | `crash_alt_m=50.0` m（`config.py:77`） |
| 相撞 | `distance_m < collision_dist_m` 雙方皆判負（`referee.py:228-230`），勝負由 `_tiebreak()`（`s_adv` 較高者）決定（Q30 補註：規則是作戰優勢分高者勝，不是雙方判負（`official/pdftxt_pypdf/announcement-0918.txt:184`；arena 是 `arena/referee.py:229-231`）。本列的 `referee.py:228-230`、`config.py:80` 是舊行號，現在是 `arena/referee.py:229-231`、`arena/config.py:147`。） | `collision_dist_m=15.0` m（`config.py:80`） |
| 計分權重 preset | `s_adv[side] = w_time*t_att - w_g*t_g + w_pos*sum_p`（`referee.py:96-99`）；`s_kill = w_base * (1 + (round_seconds - t_kill)/round_seconds)`（若該局擊殺成立，`referee.py:112-115`；2026-10-03 公告版）；`s_total=s_adv+s_kill`（`referee.py:125`） | 預設 `score_preset="official_1003"`（`config.py:115`）→ `(w_time,w_g,w_pos)=(10000.0,100.0,1.0)`（`config.py:30-34`，與 `host_exe_0919` 相同）；`w_base=30000.0`（`config.py:116`） |
| `distance_factor`（DF，位置分權重） | 距離分帶（`geometry.py:103-113`，左閉右開） | `<150m→0.1`；`150–500m→1.2`；`500–1500m→1.0`；`1500–3000m→0.5`；`>=3000m→0.1` |
| `P_t` 組成 | `attack_term = norm_angle_advantage(TA)*DF`；`position_term = norm_angle_advantage(AA)*DF`；`norm_angle_advantage(a) = (180-|a|)/180` 若 `|a|<90` 否則 `0`（`geometry.py:116-139,142-153`） | — |
| 判負優先序 | `g_limit`（僅 `instant_loss` 模式，本規格未啟用）＞墜毀＞相撞＞擊殺＞逾時（`referee.py:214-243`） | — |

---

## 9. 已量測數據索引

### 9.1 診斷文件 H1–H6 結論摘要（`docs/bfm-v1-diagnosis.md`，資料來源 `runs/bfm-v0-r3/vs-safe-sac/round_{0..4}.csv`，對照 `runs/bfm-v0-r3/vs-straight/`；此診斷針對 bfm_v0，是 v1 各開關/hook 的設計依據，見 §6 對照）

| 假設 | 結論 | 出處 |
|---|---|---|
| H1 速度劣勢 | 不成立；A 追擊段平均 TAS（428–567 kt）全高於 B（369–531 kt）。真正瓶頸是站位油門律法：52.5–68.7% 的 tick「站位控制器」算出的油門本身就 <1.0（與絕對距離無關，只看接近率是否已達 `max_closure_mps=80`） | `docs/bfm-v1-diagnosis.md:38-51` |
| H2 高度地板擋路 | 不成立；A 進入 900–1000m 以下的時間僅 1.1–9.3%，且 4/5 局中 B 反而更高（A 是自己 merge 中俯衝） | `docs/bfm-v1-diagnosis.md:53-64` |
| H3 轉向段太慢或方向錯 | 方向不成立；速度成立：5 局「TA 首次<10°」都花 25–32 秒，同段距離膨脹 483–2,568 m；轉向段平均 G 只有 3.16–3.31 | `docs/bfm-v1-diagnosis.md:66-78` |
| H4 中距離角度收不進 | 部分成立，根因與 H3/merge-overshoot 同源；1–3km 內 TA∈[5°,15°] 比例 18.1–38.1%，同段 G 中位數僅 2.23–2.97 | `docs/bfm-v1-diagnosis.md:80-90` |
| H5 G 上限讓轉彎半徑不夠 | 不成立；發現新問題：`target_g` 中位數 3.40–6.05（p90 全頂到 6.50）但實際 G 中位數僅 2.18–2.77，落差 1.36–2.38G，elevator 飽和比例僅 0.4–2.3%（不是舵面不夠、是 `elev_g_kp=0.16` 增益太弱） | `docs/bfm-v1-diagnosis.md:92-104` |
| H6 對手行為 | B（`safe_official_sac`）主要靠大幅垂直機動（高度變化 4,279–7,267 m、TAS 變化 244–489 kt）逃逸，偏航率中位數僅 2.7–4.6°/s，非水平纏鬥 | `docs/bfm-v1-diagnosis.md:106-117` |

診斷文件 §4 的 4 條建議與 hook 對應：建議1→`far_throttle_v1`、建議2→`g_loop_v1`、建議3→`coarse_lead_v1`、建議4→`merge_lag_v1`（`bfm_v1.py:20-23`）。

### 9.2 `docs/cone-hold-analysis.md`（60 局，對手 `safe_official_sac`，資料 `runs/eg-base0925-merge_lag_fix{,-seed1}-2026-09-25/`）5 行結論

1. 非擊殺局（49/60）並非進不了錐，是錐內時間被切成多段、單段很短：非擊殺局段長中位數 0.300s（p90=0.750s），遠低於 3.0s 門檻；擊殺局中位數 0.425s（`cone-hold-analysis.md:6`）。
2. 出錐主因 100.0% 是 TA 超過 1°，距離跑出帶外合計 0.0%——瓶頸在角度收斂，不是距離控制（`cone-hold-analysis.md:7`）。
3. 「接近錐但沒進」（TA 1–5°、距離在帶內）的 tick 數是真正錐內 tick 數的 10.43 倍（43,495 vs 4,172）（`cone-hold-analysis.md:8`）。
4. 出錐前後 ±0.5s 窗內，TA 變化率、接近率、safety 介入比例是判別擊殺/非擊殺的主要訊號（`cone-hold-analysis.md:9`）。
5. JSON `scores.a.t_att_s` 與逐 tick 重算的錐內秒數，60 局 0 局誤差 ≥1 tick（`cone-hold-analysis.md:10`）。

### 9.3 rudder 探測數值（2026-09-25，`TASK-STATE.md:103`；量測方法見 `arena/agents/directions.py:26-39`）

DualSim side A、~340 kt 平飛、seed 0/1/2、對零輸入基線：`+rudder` → 機頭左偏（`r` 負、`psi` 減）、`beta` 正、3 秒後向左滾約 1°；`+1.0` 滿舵 3 秒僅改航向 −0.96°，偏航率 3 秒內衰減到約 1/3——效果很小，只測過這一種飛行條件。

### 9.4 eval_gate 結果彙總（`TASK-STATE.md` §2j，全部 seed 固定、對手 straight/safe_official_sac/自打 × 3k/6k/9k ft × ≥10 局；閘門＝觸地 0、相撞 0、max\|G\|≤9；採用條件＝kill 比對照基準多且不觸閘門）

| run 目錄 | 相對基準的改動 | 結果 | 出處 |
|---|---|---|---|
| `runs/eval-gate-mbv1-2026-09-25/` | `_hook_merge_break` 第一版（80°×sign，往敵機那側滾） | REJECT；自打相撞 candidate 12/30 vs baseline 8/30（v0 自打相撞率其實 27%）；straight/safe_sac 六格與 baseline 相同 | `TASK-STATE.md:105` |
| `runs/eval-gate-mbv2-2026-09-25/` | `_hook_merge_break` 第二版（−80°×sign＋依滾轉誤差卸載升降舵） | 閘門 PASS（觸地0/相撞0/90，max\|G\|8.14）但 REJECT：kill 31=31；自打相撞 8/30→0/30；cone_any 9→3 | `TASK-STATE.md:106` |
| `runs/eval-gate-kp03-2026-09-25/` | `elev_g_kp=0.3`（單獨） | REJECT（觸地1、相撞1）；kill 38 vs 31（增量全在 safe_sac） | `TASK-STATE.md:107` |
| `runs/eval-gate-kp022-2026-09-25/` | `elev_g_kp=0.22`（單獨） | REJECT（觸地 2）；kill 33 vs 31 | `TASK-STATE.md:108` |
| `runs/eval-gate-kp03-alt1800-2026-09-25/` | `elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500` | REJECT（觸地0，相撞5）；kill 34 vs 31、cone_any 67 vs 56 | `TASK-STATE.md:110` |
| `runs/eval-gate-kp03-alt1800-mb8-400-2026-09-25/` | 同上＋`merge_break_warning_s=8.0,merge_break_safety_radius_m=400` | 閘門 PASS（相撞0、觸地0）但 REJECT：kill 31=31、cone_any 51 vs 56 | `TASK-STATE.md:111` |
| `runs/eval-gate-kp03-alt1800-mb6-150-2026-09-25/`（seed 0）＋`-seed1-` | `elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150` | ADOPT 兩 seed 皆通過；kill 33 vs 31（seed0）、34 vs 33（seed1）；合計 kill 67 vs 64，180 局零相撞零觸地 → **定為 `V1_BASE_0925`** | `TASK-STATE.md:112` |
| `runs/eg-base0925-{merge_lag,far_throttle,coarse_lead,rudder,all4}-2026-09-25/` | 對 `V1_BASE_0925` 分別單開（修正前版本） | merge_lag REJECT（33=33）；far_throttle **REJECT**（kill 8，兩側最低478ft）；coarse_lead 1.2s **REJECT**（kill 10、相撞2）；**rudder ADOPT**（kill 34 vs 33、最低852ft）；all4 REJECT（kill 4） | `TASK-STATE.md:116` |
| `runs/eg-base0925-{merge_lag_fix,all3_fix}-2026-09-25/` | 修正版 hook（merge_lag 延伸期改平機翼；far_throttle 改 pass-through） | **merge_lag_fix ADOPT**（kill 34 vs 33、最低1492ft）；all3_fix REJECT（kill 6，coarse_lead 拖累） | `TASK-STATE.md:117` |
| 兩 seed 合計（merge_lag_fix / rudder / merge_lag_fix+rudder） | — | merge_lag_fix 71（兩次 ADOPT）；rudder 69（兩次 ADOPT）；merge_lag_fix+rudder 67（seed1 REJECT）→ **merge_lag_fix 併入基準，定為 `V1_BASE_0926`**；rudder／coarse_lead 擱置 | `TASK-STATE.md:117` |
| 官方 host 端對端（`V1_BASE_0926`） | `--agent-spec`＋`--dump-raw` | 真擊殺 t=117.48s、winner=1、max\|G\|4.79（0 tick>9G）；本局只走 coarse/fine，未觸發 merge_break/extend | `TASK-STATE.md:118` |
| `V1_BASE_0926` 戰力盤點（merge_lag_fix seed0+seed1，各90局） | — | vs straight 60/60 kill；vs safe_official_sac 60/60 勝但僅11 kill（49局靠分數 timeout）；自打勝負26/34對半（純分數） | `TASK-STATE.md:119` |

---

## 10. 快速查詢索引（純位置，不含修改建議）

| 想找 | 位置 | 受什麼影響／影響什麼 |
|---|---|---|
| obs 26 欄定義 | `arena/sim.py:41-51`（名稱）、`:53-66`（JSBSim property）、`:197-210`（組裝＋`obs[14]` 取負） | 見 §1 |
| action 4 欄符號慣例 | `arena/agents/directions.py:23,26,41` | 見 §2 |
| player 第 5 欄 state 握手 | `player/player_bfm.py:12-17,292,340,357,359,361-368` | 與 `Agent.act()` 輸出無關 |
| fine/coarse 分界與判斷式 | `bfm_v1.py:638-639`（act 內）、`bfm_v1.py:221,224`（compute_geometry 內同一條件） | 影響 roll 增益內插、`target_g` 分段、`coarse_lead_v1` 觸發 |
| roll 增益內插（`roll_kp`/`roll_kd`） | `bfm_v1.py:640-641` | 受 `blend`（= `off_boresight_actual_deg/fine_track_deg` 飽和到1）影響 |
| `aileron` 最終公式 | `bfm_v1.py:673-674` | 輸入為 `roll_error_deg`（可能已被 `merge_lag_v1`/lag_range 改過）與 `own_p_radps` |
| `target_g` 分段公式 | `bfm_v1.py:644-651` | 受 `off_boresight_actual_deg`／`fine`／5 個 `g_target_*`／`elev_full_deg` 影響；下游再被 `lag_range`（:658）、`roll_track_gate`（:678）、`merge_lag_v1`（:668）依序影響 |
| `roll_track_gate` | `bfm_v1.py:676-678` | 只在 `not fine` 時套用，乘進 `target_g`（在 `_hook_merge_lag` 呼叫之後才算） |
| elevator P 控制（G 追蹤） | `bfm_v1.py:680-681`（預設）、`bfm_v1.py:682-686`（`g_loop_v1` 分歧點，目前必 raise） | 輸入 `own_nz`(obs[14])／`target_g`／`elev_g_kp` |
| 高度守衛（no_dive / hard_climb） | `bfm_v1.py:688-697` | 在 elevator/aileron 算完之後**無條件**套用，`alt_hard_climb` 會整個覆蓋 aileron |
| 油門站位律法 | `_throttle_for_range`：`bfm_v1.py:263-282`；呼叫點＋`far_throttle_v1` 分歧：`bfm_v1.py:699-704` | `lag_range_m` 在此處造成硬性歸零（:280），與 :655-659 的 roll/target_g 軟化是兩個獨立行為 |
| merge-break 觸發條件與分支 | `bfm_v1.py:618-636` | 觸發即整個 tick 提早 return，跳過 fine/coarse 與高度守衛 |
| `_hook_merge_break` 現有邏輯 | `bfm_v1.py:491-573` | 讀寫 `self._state["merge_active"/"merge_side"]` |
| `_hook_merge_lag` 現有邏輯 | `bfm_v1.py:428-489` | 讀寫 `self._state["merge_active"/"extend_ticks"]`；`merge_active` 由 `_hook_merge_break` 寫入、`_hook_merge_lag` 讀取並清除 |
| `_hook_coarse_lead` 現有邏輯 | `bfm_v1.py:377-426`；呼叫點在 `compute_geometry`：`bfm_v1.py:224-229` | 只影響粗追模式（`lead_scale>=1.0`）的瞄準點，細追永遠用 v0 公式 |
| `_hook_far_throttle` 現有邏輯 | `bfm_v1.py:316-343` | 目前 pass-through，結果與關閉開關時位元相同 |
| `_hook_rudder` 現有邏輯 | `bfm_v1.py:575-603` | 讀 `obs[19]`（own_beta_deg）；在 merge-break 與一般分支各有一個獨立呼叫點（`:632-634`／`:706-709`） |
| `reset()` 與 `self._state` 初始化 | `bfm_v1.py:298-308` | `player/player_bfm.py` 的開賽閘門決定何時真的呼叫（模組 docstring `bfm_v1.py:28-38`） |
| `mode` 字串組成規則 | `bfm_v1.py:40-60`（規則）、`bfm_v1.py:619,624,633,653,659,664,667,671,683,690,697,701,708`（各處 append 點） | CSV `mode_a`/`mode_b` 欄位來源 |
| `SafetyWrapper` 三條規則 | `arena/agents/safety.py:91-138` | 在 `_BfmV1Core.act()` 之後套用，見 §7；控制器輸出可被整個取代（ground）或部分夾限（g_limit/speed_floor） |
| 裁判攻擊錐／擊殺／G罰／計分權重 | `arena/referee.py:195-243`、`arena/config.py:26-29,66-101` | 見 §8 |
| TA／AA 幾何定義 | `arena/geometry.py:56-100` | 裁判 `aa_reference="attitude"`（`config.py:124`），agent 端只有敵機速度可用 |
| `V1_BASE_0926` 覆寫欄位怎麼套用進去 | `arena/agent_spec.py:62-80`（`apply_overrides`）、`:103-107`（`build_bfm_v1`） | CLI/`--agent-spec` 字串解析見 `arena/agent_spec.py:21-35` |
