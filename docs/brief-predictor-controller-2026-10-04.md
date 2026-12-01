# 參考資料包：敵機軌跡預測器與控制律（神盾盃 AI飛行員擂台賽）

> 這份文件是交給協作 AI 用的**事實資料包**，只包含介面、單位、符號、規則、評估方式與既有量測數據，**不包含任何預測方法、導引律或控制律的建議**。設計由使用者決定。所有事實都附上 repo 內的出處；如果與程式碼不一致，以程式碼為準。
> repo：本專案的 private 工作 repo，基準 commit `71d77fd`。Python 3.10，執行時一律用 `.venv/Scripts/python.exe`，cwd 為 repo 根目錄。

---

## 0. 交付物要求（交回來時要符合這些條件，否則無法評估）

### 0.1 預測器
- 單一 `.py` 檔，內含 `class Predictor`，提供以下三個方法：
  - `reset() -> None`
  - `update(obs: np.ndarray, t_s: float) -> None`
  - `predict(horizon_s: float) -> dict`
- `predict()` 回傳的 dict 必須有 `"enemy_pos_ned_m"`，`shape=(3,)`，單位公尺；可以另附 `"enemy_vel_ned_mps"`。
- 座標系依 §3 定義。
- 只依賴 numpy 與 `arena.geometry`（純數學模組，不含 JSBSim）。不讀檔、不連網，同樣輸入要得到同樣輸出。
- 可以直接參考的最小範例是 `tools/predictors/hold_last.py`（零階保持，也是評分用的對照組）。

### 0.2 控制律，二選一
- **(a) 獨立 agent**：一個 `.py` 檔，類別繼承 `arena.agents.base.Agent`，實作 `reset(side, init)` 與 `act(obs) -> np.ndarray(4,)`（§2）。
- **(b) 修改 `arena/agents/bfm_v1.py`**：在 `BfmV1Config` 新增開關，**預設值 False**，讓 `V1_BASE_0929b` 的行為保持逐位元不變。新的可調參數也要放在 config 欄位裡，評估時才能用 spec 字串覆寫，例如 `V1_BASE_0929b:你的開關=True,參數=值`。之前的 merge_preserve_v2 就是用這個方式接進來的。
- 兩種方式都要附上：每個門檻與參數的數值、它讀了 obs 的哪些 index、預期在哪些 tick 介入。
- 內部狀態**只能在 `reset()` 建立與清空**，`__init__` 不建立。這是 `bfm_v1.py` 模組 docstring 的 "State rule"。
- 每 tick 必須在 1/60 s 內算完（比賽 60 Hz 即時收發）。

### 0.3 禁止事項
- 不可修改 `official/`、`AirCombat_Train_Test/*.py`（有 sha256 只讀測試）。
- 不可修改 `arena/referee.py`、`arena/geometry.py`、`arena/agents/safety.py`、`tools/eval_*.py`。這些是裁判與量尺，改了以後評估結果就不能比較。
- 即時控制裡不能用任何需要未來資料的函式。例如 `tools/kill_funnel.py` 的 `find_first_merge_idx` 是離線定義，必須看到整局距離序列才算得出來。

---

## 1. obs：26 個 float64（`arena/sim.py` `OBS_ICD_KEY_NAMES`，順序與官方 `player1_Loadmodel.py:59-86` 相同）

| idx | 名稱 | 單位 | 備註 |
|---|---|---|---|
| 0 | own_lat_deg | 度 | |
| 1 | own_lon_deg | 度 | |
| 2 | own_alt_ft | 呎 | 海平面高 |
| 3 | own_roll_deg (phi) | 度 | |
| 4 | own_pitch_deg (theta) | 度 | |
| 5 | own_yaw_deg (psi) | 度 | |
| 6–8 | own_vn/ve/vd_fps | 呎/秒 | NED；vd 正值＝向下 |
| 9–11 | own_p/q/r_radps | rad/s | 滾轉／俯仰／偏航角速度 |
| 12 | own_vc_fps | 呎/秒 | 校正空速 |
| 13 | own_vt_fps | 呎/秒 | 真空速 |
| 14 | own_g_acc (nz) | G | **主機慣例：平飛約 +1、拉桿為正**（arena 已把 JSBSim 原始屬性取負對齊主機） |
| 15–17 | own_u/v/w_fps | 呎/秒 | 機體座標（前／右／下） |
| 18 | own_alpha_deg | 度 | 攻角 |
| 19 | own_beta_deg | 度 | 側滑角 |
| 20 | enemy_lat_deg | 度 | |
| 21 | enemy_lon_deg | 度 | |
| 22 | enemy_alt_ft | 呎 | |
| 23–25 | enemy_vn/ve/vd_fps | 呎/秒 | NED |

- **敵機只有 idx 20–25**（位置 3 個、速度 3 個），**沒有姿態、角速度、G、空速**。
- 裁判計算 AA 時用的是敵機**真實姿態軸**（主辦確認），agent 只能從速度向量去推。兩者的差就是敵機的攻角與側滑，通常在 2–10° 之間。
- 完整對照與每欄在程式中的用處：`docs/bfm-v1-control-reference.md` §1。
- 常見誤用：obs[0] 是緯度，不是距離；距離要自己由經緯高換算（§3）。

## 2. action：4 個值（`arena/agents/base.py`，寫入 JSBSim `fcs/*-cmd-norm`）

| idx | 名稱 | 範圍 | 實測符號（`arena/agents/directions.py`） |
|---|---|---|---|
| 0 | aileron | [-1, 1] | `AILERON_ROLL_SIGN=+1`：正值＝右滾 |
| 1 | elevator | [-1, 1] | `ELEVATOR_PULL_SIGN=-1`：**負值＝拉桿（機頭上仰）** |
| 2 | rudder | [-1, 1] | `RUDDER_YAW_SIGN=-1`：+0.5 時機頭左偏；效果很小，滿舵 3 秒航向只改 −0.96°（只在約 340 kt 平飛下量測過） |
| 3 | throttle | [0, 1] | |

- 要判斷某個指令是不是在拉桿：先算 `pull_cmd = elevator * ELEVATOR_PULL_SIGN`，`pull_cmd > 0` 就是拉桿，再與 obs[14] 同號比較。
- **主辦 Host 不會對 action 做任何處理**：沒有 deadband、平滑、變化率限制，也沒有 Mach 夾限，收到的值直接送進 JSBSim（`docs/arena-spec.md` §7 Q13、Q15）。需要平滑就得自己做。
- rudder 可以使用全範圍（主辦 09-22 確認）。
- 比賽送出的 UDP 封包第 5 個 float `player_state` 由 `player/player_bfm.py` 自己處理，控制律不用管。

## 3. 座標與幾何（`arena/geometry.py`）

- 經緯高轉 NED：`latlon_alt_to_ned_m(lat_deg, lon_deg, alt_m, origin_lat_deg, origin_lon_deg)`。`down = -alt_m`，是絕對高度，不是相對高度。
- **NED 原點要逐 tick 用本機當下的經緯度**（主機的做法）。固定原點會讓遠距離時的距離分帶邊界偏移（`docs/arena-spec.md` R19）。
- 預測器 `predict()` 的原點是**最近一次 `update()` 時的本機經緯度**（`docs/eval-predictor.md` §3）。
- 1 ft = 0.3048 m（`geo.FT2M`）。
- TA（`track_angle_deg`）：本機機頭方向與本機→敵機 LOS 的 3D 夾角，0° 代表機頭正對敵機。
- AA（`aspect_angle_deg`）：敵機機尾方向與敵機→本機 LOS 的夾角，0° 代表本機在敵機正後方。
- 本機機頭方向：`nose_direction_ned(psi, theta)`。

## 4. 比賽規則與計分（arena 裁判＝主機實測；`docs/bfm-v1-control-reference.md` §8、`docs/arena-spec.md` §2/§7）

| 項目 | 規則 |
|---|---|
| 回合 | 300 s，60 Hz |
| 開局 | 兩機同高（10,000–20,000 ft 隨機），**正側方平行反向**（航向互差 180°，主航向隨機），側向距離 3,000／6,000／9,000 ft 三選一，開局時 TA＝AA＝90°；兩機初始校正空速都是 340 kt（arena `init_speed_mode="host_cas"`，`arena/config.py`） |
| 攻擊錐 | \|TA\| ≤ 1°（全錐角 2°），且距離 500–3,000 ft（152.4–914.4 m）。**只看 TA，不看 AA** |
| 擊殺 | 在錐內**累積**滿 3 s（180 tick），出錐不歸零，回合立即結束 |
| 墜毀 | 高度 < 50 m，判負 |
| 相撞 | 兩機距離 < 15 m，回合結束，由優勢分高的一方勝（舊版 host exe 沒有這個判定，新版會有） |
| 9G | \|G\| > 9 的秒數 T_G，只扣分、不判負，正負 G 都算 |
| 邊界 | 沒有水平邊界，也沒有高度上限 |
| 優勢分 | `S_adv = W_time·T_att − W_G·T_G + W_pos·ΣP_t`，ΣP_t 每個 60 Hz 逐格直接加總（不乘 1/60 s、不是時間積分；W_pos 乘在逐格總和上，主辦 2026-10-06 確認） |
| P_t | `norm(TA)·DF + norm(AA)·DF`；`norm(a) = (180−|a|)/180`，只在 \|a\| < 90° 時成立，否則為 0（**分母是 180**，主機逐 tick 實測確認） |
| DF（公尺，左閉右開） | <150→0.1；150–500→1.2；500–1500→1.0；1500–3000→0.5；≥3000→0.1 |
| 權重（arena 預設 `official_1003`） | W_time=10000、W_G=100、W_pos=1；擊殺分 `S_kill = 30000 × (1 + (300 − T_kill)/300)` |
| 勝負 | 淘汰賽，以回合定勝負；判定優先序為墜毀 > 相撞 > 擊殺 > 時間到（時間到時比優勢分） |

⚠ 10/05 官網會發佈新公告與新版 host，權重和相撞判定可能變動。（2026-10-06 主辦確認新版 HOST 依此權重計算。）新版出來後會重做 parity，數值以那時候為準。
⚠ **主辦 10-04 已答：P_t 的角度正規化最終採 90 度**，也就是 `norm(a) = (90−|a|)/90`，隨 10/5 新 HOST 一起更新（`docs/arena-spec.md` Q20）。使用者 10-04 已裁決定案 90，arena 已改為預設 90（`ArenaConfig.angle_norm_denom_deg`）；上表的 180 是舊 0919 host 的值。

## 5. 安全層 `SafetyWrapper`（`arena/agents/safety.py`；採方式 (b) 時會自動套上，控制律無法繞過）

在控制律輸出之後執行，優先序如下：
1. **ground**：觸發條件是 `alt_m < 600`，或 `alt_m − vd_mps×5 < 600`。觸發後整個 action 被取代：機翼改平、拉到約 8G、滿油門。觸發會鎖存，直到 `alt_m > 600 + recover_margin_m（程式預設 200）` 且正在爬升才解除。
2. **g_limit**：\|nz\| > 7.0，而且指令會讓 \|G\| 再增加時，elevator 依比例縮小，\|nz\| ≥ 8.5 時歸零。
3. **speed_floor**：vc < 180 kt 時，油門設為 1，elevator 夾在 ±0.3。
4. 最後四個值各自 clip 到合法範圍。

門檻在 10-04 稽核後全部維持現值（`docs/safety-audit-2026-10-04.md`；min_speed_kt=180 是使用者裁決的值）。

## 6. 現行基準 `V1_BASE_0929b`

- 完整 spec：`bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150,g_loop_v3=True`（`arena/agent_spec.py` `NAMED_SPECS`）。
- 具名 spec 可以用 `V1_BASE_0929b:k=v` 覆寫參數。
- `bfm_v1.py` 的流程、6 個 hook（`_hook_far_throttle`／`_hook_g_loop`／`_hook_coarse_lead`／`_hook_merge_lag`／`_hook_merge_break`／`_hook_rudder`）的呼叫時機與簽章：`docs/bfm-v1-control-reference.md` §5、§6。該文件以 V1_BASE_0926 為基準，**行號可能已經漂移，以實際程式為準**。
- 每 tick 的 mode 標籤組成方式：同一文件 §6 末段。

## 7. 既有量測數據（只陳述事實，出處在括號內）

- **全對手矩陣基準**：0929b 對 18 個對手，各 3 種距離 × 10 局，總擊殺 198 局（`docs/merge-preserve-v2-eval-2026-10-04.md` §4.1）。
- 18 個對手：`bfm_v0, climb_spiral, dive_spiral, host_p2, official_sac, rl_v1, rl_v2, rl_v3, self, speed_cycle, turn_l2g, turn_l4g, turn_r2g, turn_r4g, turn_r6g, vertical_s, weave_p16, weave_p8`（定義在 `arena/agents/targets.py` `PRESETS` 與 `docs/opponent-pool.md`）。r6g 與 self 兩個對手在現行版本的進錐數為 0。
- **速度天花板診斷**（`docs/diagnosis-speed-ceiling-2026-10-04.md`）：遠距 tick 的速度／天花板比值中位數為 0.630，比值 ≥95% 的 tick 只占 4.74%。距離拉開時視線效率會大幅下降（以 safe_official_sac 為例，0.983→0.375）。82.6% 的時間在 914 m 以外，其中 36.7% 處於距離拉開中。
- **merge_preserve_v2**（已移除）：擊殺 198 對 198，18 個對手全部 REJECT（`docs/merge-preserve-v2-eval-2026-10-04.md`）。
- 交會前後的能量：r4g 是速度換高度（Es 約 +51 m）；r6g／self 是能量真的流失（−1760／−1582 m）（`tools/analyze_es_merge.py` 的輸出）。
- 開局距離本來就在拉開。任何以「closure ≤ 0」判定的邏輯，如果沒有先設武裝條件，第 2 個 tick 就會觸發。
- CSV 的同一列中，obs 欄位是施加動作前的狀態，`distance_m` 這類裁判欄位是步進後的狀態，兩者相差 1 tick。
- `float32` 轉型會讓軌跡出現混沌分岔，局與局的差異不全是控制律造成的。

## 8. 評估流程（Claude 負責執行，列出來讓設計者知道會怎麼被量）

### 8.1 預測器（`docs/eval-predictor.md`）
```
.venv/Scripts/python.exe tools/eval_predictor.py --predictor <檔> \
  --run <名稱> runs/mx-0929b-<對手>-s0-2026-10-04/candidate ... \
  --side both --horizons 0.5,1,2,3 --drop-rate 0.0 --delay-ticks 0 --seed 0 \
  --out runs/analysis-predictor-<名稱>-<日期>
```
- 誤差拆成三項：`total`、`along`（沿 LOS，有號，正值＝預測點比實際遠）、`perp`。各項報中位數／P90／RMSE，以及**相對 hold_last 的改善 %**。
- 分組維度：對手、first_merge 前或後、距離分帶（150/500/1500/3000 m）。
- 會另外跑 `--drop-rate`／`--delay-ticks` 模擬掉包與延遲。封包是整包遺失或整包延遲；`predict()` 拿不到「現在時間」，基準時間只有最近一次 `update()` 的 `t_s`。`predict()` 的結果在同一個基準下會被快取，所以**不要讓結果依賴呼叫次數**。

### 8.2 控制律（`tools/eval_gate.py`）
```
.venv/Scripts/python.exe tools/eval_gate.py \
  --candidate "<你的 spec>" --baseline "V1_BASE_0929b" \
  --opponents <對手> --distances 3000,6000,9000 --rounds 10 --seed 0 \
  --out runs/<名稱>-<對手>-s0-<日期>
```
- 18 個對手以 6 個 process 平行跑，約 30 分鐘。
- **閘門**（只檢查 candidate）：墜毀 = 0、相撞 = 0、max\|G\| ≤ 9.0。
- **採用規則（CLI 預設 `--adopt-rule kill_or_aux`，`tools/eval_gate.py:630`）**：通過閘門，**而且** candidate 的擊殺局數大於 baseline，就採用。若擊殺沒有增加，但擊殺差落在 bootstrap 雜訊內，且進錐時間與分差的 95% CI 都嚴格大於 0，也採用（09-29 使用者裁決）。用 `--adopt-rule kill` 時只看擊殺數。
- 另外會報逐局配對的 margin 差與 95% CI、各對手的 cone_any、min_alt、max\|G\|，並用 `tools/analyze_modes.py` 分析模式占比與 chattering。
- 合併前必須通過 `pytest -q`（現有 427 個測試全過），並且 `V1_BASE_0929b` 的回歸結果要逐位元不變。

## 9. 延伸閱讀（都在 repo 內）
- `docs/eval-predictor.md`：預測器框架完整說明
- `docs/bfm-v1-control-reference.md`：現行控制器逐項說明（現況描述，不是設計文件）
- `docs/arena-spec.md` §2、§7：規則對照與主辦逐題答覆
- `docs/host-scoring-reverse.md`：主機計分反推
- `docs/diagnosis-speed-ceiling-2026-10-04.md`、`docs/safety-audit-2026-10-04.md`、`docs/analyze-modes.md`
- `TASK-STATE.md`：專案的單一事實來源
