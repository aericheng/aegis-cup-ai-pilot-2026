# relative_motion_shadow 實作最終報告（2026-10-05）

相對運動 shadow 診斷已照規格做完並驗證：開關預設關閉；開啟時每個 tick 只算不用，live 的四個指令、mode、obs、安全層行為與關閉時逐位元相同。**控制律完全沒有接上這些診斷量，也沒有任何 commit。** 需要你決定的事集中在第 15 節。

> 2026-10-05 深夜補記：本報告定稿之後，方向舵那批與本功能已分成兩個 commit 推上 `origin/master`（`git log -- arena/agents/bfm_v1.py` 最新兩筆，方向舵在前）。內文所有「沒有 commit／尚未 commit／未追蹤」講的都是定稿當下的工作樹，不是現在的 repo；其餘內容沒有改。佐證裡的小型文字檔（改動前後的 manifest、比對結果、測試與突變批次紀錄、效能量測、規格原文）已逐位元組複製到 `runs/relative-motion-shadow-2026-10-05/`，對照表在該資料夾的 `README.md`；逐局輸出、變異體定義與各輪審查全文仍只在本機的 session 暫存區。

以下 15 節對應規格「Final report」的 15 項。行號以 2026-10-05 下午的工作樹為準。

## 1. 基準狀態與測試數（改動前）

- commit：`0163de739b74207c55606f4b440900eb65e30c93`（`master`）。
- 工作樹在動工前就有與本功能無關、尚未 commit 的方向舵改動（`arena/agents/bfm_v1.py` 對 HEAD +18／−2、`tools/gain_sweep.py`、`tests/test_rudder_az.py`、`runs/sweep-rudder-2026-10-04/`）。這批改動沒有被修改、還原、重排或併入本功能：`bfm_v1.py` 對改動前副本是純插入，方向舵的行都在原位；`tools/gain_sweep.py` 與 `tests/test_rudder_az.py` 的 sha256 與動工前相同。`runs/sweep-rudder-2026-10-04/` 沒有動工前的雜湊紀錄，無法逐檔比對。
- `pytest -q tests/`：**458 passed**（231.86 s）。
- 決定性基準回合：10 個情境、13 回合、A 方共 205,297 個 tick（其中 3,843 個是 merge_break tick），涵蓋預設 `bfm_v1`、`V1_BASE_0929b`、自打、`geometric_intercept`、方向舵、`fine_pd_control`、`fine_pi_control`、`rl_v1`。每個情境記錄輸出檔 sha256（共 49 檔）與雙方逐 tick 的位元串流雜湊（obs 進入前／後、動作、mode，共 80 條）。改動前連跑兩次，49 檔＋80 條全同。

## 2. 改動的檔案

| 檔案 | 狀態 | 內容 |
|------|------|------|
| `arena/agents/bfm_v1.py` | 修改 | 對改動前副本純插入 48 行、0 行刪除，分三段（見第 6 節） |
| `arena/agents/relative_motion.py` | 新增（285 行） | 全部估測數學與 `shadow_step` |
| `tools/export_relative_motion_shadow.py` | 新增（359 行） | 匯出工具：走既有 `run_round`，另寫 sidecar 檔 |
| `tests/test_relative_motion.py` | 新增 | 數學與模組行為 |
| `tests/test_relative_motion_shadow.py` | 新增 | 接線與隔離 |
| `tests/test_export_relative_motion_shadow.py` | 新增 | 匯出工具 |
| `docs/design-data-pack-2026-10-05.md` | 修改第 61 行 | 原文「目前未接入任何控制律或 RL」更正為「已接入一條控制律、未接入 RL」，並寫明是 `geometric_intercept=True`（預設關閉）時才接 |

`docs/design-data-pack-2026-10-05.md` 與 `docs/estimator-integration-map-2026-10-05.md` 都是未追蹤檔（untracked），`git diff` 看不到第 61 行的改動，只能對 session 暫存區裡的改動前副本比（1 行增、1 行刪）。

沒有動的檔案：`safety.py`、`sim.py`、`match.py`、`referee.py`、`logging.py`、`mode_label.py`、`agent_spec.py`、`cli.py`、`player_bfm.py`、`tools/preflight.py`、各 eval 工具等 22 個保護檔，雜湊與動工前的紀錄全同（本輪收尾時重查）。arena 的 CSV 格式沒有變。

## 3. 新增的 config 欄位

加在 `BfmV1Config` 最末端（`arena/agents/bfm_v1.py:244-263`），沿用既有的 spec 字串覆寫機制，名稱與 `SafetyConfig` 無衝突。

| 欄位 | 型別與預設 | 合法範圍 | 意義 |
|------|-----------|----------|------|
| `relative_motion_shadow` | `bool = False` | — | 總開關 |
| `rms_accel_ema_alpha` | `float = 0.2` | 0 < α ≤ 1 | 目標加速度 EMA（指數移動平均）係數 |
| `rms_pred_horizon_s` | `float = 1.0` | 有限且 ≥ 0 | 單一預測視距 τ（秒） |
| `rms_blend_near_m` | `float = 1000.0` | 有限 | 混合權重為 0 的距離上界 |
| `rms_blend_far_m` | `float = 2000.0` | 有限且 > near | 混合權重為 1 的距離下界 |

`rms` 是 relative_motion_shadow 的縮寫，不是均方根。四個數值預設是占位值（見第 15 節）。數值範圍在每個 tick 的 shadow 計算開頭檢查，不在建構時檢查；不合法時是一次 shadow 失敗（第 7 節），live 不受影響。

用法例：`bfm_v1:relative_motion_shadow=True,rms_pred_horizon_s=1.5`。

## 4. 新增的 `_state` 鍵

只在開關開啟時、只在 `reset()` 建立（`bfm_v1.py:432-440`）；開關關閉時 `_state` 沒有任何 `rms_` 鍵。

| 鍵 | 初值 | 內容 |
|----|------|------|
| `rms_tick_count` | `0` | 本回合 shadow 已處理的 tick 數 |
| `rms_prev_target_vel_ned` | `None` | 上一個 tick 的目標速度（NED，m/s）；`None` 表示還沒有上一筆 |
| `rms_accel_filt_ned` | `np.zeros(3)` | EMA 濾波後的目標加速度（NED，m/s²） |
| `rms_buffer` | `[]` | 每 tick 一筆的診斷紀錄 |
| `rms_ok` | `True` | 本回合 shadow 是否仍正常 |
| `rms_error` | `None` | 第一次失敗的描述（`"<型別>: <訊息>"`） |

`reset()`（`bfm_v1.py:435-440`）建立初值之後，會寫這六個鍵的只有 `relative_motion.py` 與 `act()` 裡包住呼叫的失敗處理（`bfm_v1.py:923-925`，只寫 `rms_ok`／`rms_error`）。

## 5. 估測公式與座標慣例

座標與單位，與 `bfm_v1.compute_geometry` 用的是同一套：

- 區域座標 NED（北、東、下），公尺。原點是自機當下經緯度的海平面點，每個 tick 重新定錨，所以 `p_own = [0, 0, −own_alt_m]`。
- 目標位置用既有的 `arena.geometry.latlon_alt_to_ned_m`（平面地球近似），沒有另寫一套轉換。
- 速度：自機 `obs[6:9]`、目標 `obs[23:26]`，NED ft/s 乘 `geometry.FT2M`（0.3048）。
- 讀取的 obs 索引只有 0–8（自機經緯高、滾轉／俯仰／偏航、三軸速度）與 20–25（目標經緯高、三軸速度）。9–19 不讀；不假設目標的姿態、角速度、攻角、側滑、G 或空速。obs 先複製再用，從不寫回。
- 時基固定 `dt = 1/60 s`（arena 的 tick），不讀 obs 的時間也不讀時鐘。`reset()` 後第一次 `act()` 是 tick 1，`t_s = tick × DT_S`（`DT_S = 1/60`，與 arena CSV 的 `t` 是同一個乘積）。

每 tick 的計算：

```
r        = p_target − p_own
R        = ‖r‖
v_rel    = v_target − v_own
Vc       = −v_rel · (r / R)                      接近率，接近為正
ω_LOS    = (r × v_rel) / R²                      視線角速度，rad/s，NED 軸
a_raw    = (v_target[k] − v_target[k−1]) / dt    第一筆為 0
a_filt   = α·a_raw + (1−α)·a_filt_prev           從 0 起，第一筆不更新
p_pred   = p_target + v_target·τ + ½·a_filt·τ²   只外推目標，不外推自機
d_direct = r / R
d_pred   = (p_pred − p_own) / ‖p_pred − p_own‖
w        = smoothstep(clamp((R − near)/(far − near), 0, 1))   預測方向的權重
d_blend  = normalize((1 − w)·d_direct + w·d_pred)
b        = NED→機體(d_blend)
水平誤差 = atan2(b_y, b_x)    度，目標在機鼻右側為正
垂直誤差 = atan2(−b_z, b_x)   度，目標在機鼻上方為正
```

- `smoothstep(s) = 3s² − 2s³`：R ≤ near 時 w = 0（純直視方向），R ≥ far 時 w = 1（純預測方向），中間平滑單調。
- 機體軸用既有的 `bfm_v1._ned_to_body(v, psi=obs[5], theta=obs[4], phi=obs[3])`（x 機鼻、y 右翼、z 向下，3-2-1 偏航→俯仰→滾轉）。兩個誤差角的正負號與 repo 既有慣例一致（`_hook_rudder` 的 az、`_hook_geometric_intercept` 的 err_pitch、`tools/diagnose_near_miss.py`）。
- 極小距離保護：向量長度 ≤ `RANGE_EPS_M = 1e-6 m` 時不做除法，Vc、ω_LOS 與單位向量回報 0。這個門檻與 `compute_geometry` 相同。
- 兩個方向剛好相消時，`d_blend` 退回 `d_direct`。
- 一筆紀錄不會帶非有限值：讀取欄位含 NaN／inf，或計算結果非有限，該 tick 算 shadow 失敗，濾波狀態不更新。

## 6. shadow 接入位置

`arena/agents/bfm_v1.py` 的三個插入點，與先前盤點的三個接入點一致：

1. **Config**：第 244–263 行（外加第 264 行空行），接在原本最後一個欄位 `rl_model` 之後。
2. **`reset()`**：第 432–440 行，在 `fine_pi_control` 的狀態之後、`self.mode = ""` 之前。
3. **`act()`**：第 911–927 行（外加第 928 行空行；三段合計 21＋9＋18＝48 行）。位置在 `compute_geometry` 與 `geometric_intercept` 預測器更新之後、merge_break 判斷（會提前 return）之前，所以含 merge_break 在內的每個 tick 都會跑。它拿到的是 `(self._state, obs, cfg)`，不拿幾何物件 `g`；`shadow_step` 沒有回傳值，後面的 live 程式不讀任何 `rms_` 鍵。

## 7. 例外行為

兩層保護，任何一層接住後 live 路徑照常往下走：

- **第一層**，`relative_motion.shadow_step`（`relative_motion.py:274-285`）：計算中的例外在這裡接住，設 `rms_ok = False`、`rms_error = "<型別>: <訊息>"`，並在 buffer 追加一筆失敗紀錄（只有 `tick`、`t_s`、`shadow_ok = False`、`shadow_error` 有值，其餘 16 欄為 `None`）。
- **第二層**，`act()` 裡包住 import 與呼叫的 try/except（`bfm_v1.py:917-927`）：接住第一層沒接到的（例如 import 失敗），只設 `rms_ok`／`rms_error`，不追加紀錄。

失敗之後：

- 該回合的 shadow 停用：之後每個 tick 直接略過，不再有紀錄，濾波狀態維持失敗前的值。`rms_tick_count` 在第一層失敗時停在失敗的那個 tick；只被第二層接住的失敗（例如 import 失敗）沒有進到計算，計數停在失敗前最後一個成功的 tick（第 1 個 tick 就失敗時是 0）。
- 下一次 `reset()` 重建六個鍵，下一回合恢復正常。
- live 動作、mode、obs 與開關關閉時相同；例外不會離開 `act()`，所以不會觸發 `player_bfm.py` 的 fallback。
- 例外的 `str()` 自己拋例外時，`rms_error` 只留型別名。

算 shadow 失敗的情況：讀取欄位（`obs[0:9]`、`obs[20:26]`）含 NaN／inf；obs 形狀不是 `(26,)`；`rms_*` 參數超出第 3 節的範圍；計算結果含非有限值。`obs[9:20]` 的 NaN 不算（沒讀）。只攔 `Exception`，`KeyboardInterrupt` 這類 `BaseException` 照常往外傳。

## 8. 診斷紀錄 schema

shadow 開啟且正常時，每次 `act()` 追加一筆 dict，20 個鍵，順序即 `relative_motion.RECORD_KEYS`。向量是 3 個 float 的 tuple。

| 鍵 | 型別／單位 | 說明 |
|----|-----------|------|
| `tick` | int | `reset()` 後第幾次 `act()`，從 1 起 |
| `t_s` | float，秒 | `tick × DT_S`（`DT_S = 1/60`） |
| `range_m` | float，m | R |
| `closing_speed_mps` | float，m/s | Vc，接近為正 |
| `relative_position_ned_m` | 向量，m | r |
| `relative_velocity_ned_mps` | 向量，m/s | v_rel |
| `los_rate_ned_radps` | 向量，rad/s | ω_LOS（NED 軸） |
| `los_rate_mag_radps` | float，rad/s | ‖ω_LOS‖ |
| `target_accel_raw_ned_mps2` | 向量，m/s² | a_raw |
| `target_accel_filt_ned_mps2` | 向量，m/s² | a_filt |
| `prediction_horizon_s` | float，秒 | τ |
| `direct_direction_ned` | 單位向量 | d_direct |
| `predicted_direction_ned` | 單位向量 | d_pred |
| `blend_factor` | float，0–1 | w |
| `blended_direction_ned` | 單位向量 | d_blend |
| `blended_direction_body` | 向量（x, y, z） | d_blend 在機體軸 |
| `horizontal_error_deg` | float，度 | 右為正 |
| `vertical_error_deg` | float，度 | 上為正 |
| `shadow_ok` | bool | 正常紀錄為 `True` |
| `shadow_error` | `None` 或 str | 失敗紀錄才有訊息 |

紀錄只留在記憶體，控制器不寫檔、不加 CSV 欄、不把 mode 或 event 當紀錄管道。

匯出工具 `tools/export_relative_motion_shadow.py` 走既有的 `run_round`（A 方自動補上開關），回合結束後取出 buffer，寫在 arena 原檔旁邊：

- `shadow_round_<i>.csv`：sidecar，38 欄，照 `RECORD_KEYS` 順序把向量攤平（NED 向量加 `_n`／`_e`／`_d`，機體向量加 `_x`／`_y`／`_z`）；float 用 `repr`（可無損讀回）、`None` 寫成空欄位（空字串）、LF 換行。用 `tick` 與 arena CSV 的列對齊：CSV 第 k 列的 obs／action 欄與 sidecar 的 tick k 是同一刻；CSV 的 metric 欄（例如 `distance_m`）是 step 之後才算的，第 k 列對應 sidecar 的 tick k+1。
- `shadow_summary.json`：spec、種子、每回合的 `records`／`csv_rows`／`rms_tick_count`／`rms_ok`／`rms_error`／`aligned`。
- `round_<i>.csv`／`round_<i>.json`：arena 原格式，未改。
- exit code：0＝每回合 `rms_ok` 且 紀錄數＝CSV 列數＝`rms_tick_count`；1＝回合有跑但上述檢查不過（檔案仍寫出）；2＝匯出做不成（參數或 spec 錯、檔案無法建立、非預期錯誤）。
- 一般的 `BfmV1Agent`（`agent._core`）與 `RLTrackingBfmV1Agent`（`agent._agent._core`）兩種 core 路徑都能解析。

例：`python tools/export_relative_motion_shadow.py --agent V1_BASE_0929b --opponent host_p2 --rounds 3 --seed 0 --init-dist 6000 --out runs/rms-export-2026-10-05`

## 9. 新增的測試

三個測試檔，共 177 個測試函式、**442 個案例**。數學測試的觀測資料都是合成的；接線與匯出工具的測試另有幾個會跑幾秒鐘的真實模擬回合。三個檔都不讀 gitignore 掉的 `runs/**/*.csv`。唯一依賴 gitignore 檔案的是 `test_real_rl_v1_named_spec_exports_sidecar`：它需要 `runs/rl/rl-v1-1m-2026-09-30/final_model.zip`，檔案不在時會 skip（這台機器上檔案存在，所以有跑，442 例沒有任何 skip）。（2026-10-06 補記：`rl_v1` 的權重已有一份進 git 的副本 `models/deploy/rl_v1.zip`，具名 spec 改讀那一份，這個測試不再依賴 gitignore 的檔案，也拿掉了 skip 條件。）

| 檔案 | 測試函式 | 案例 | 範圍 |
|------|---------|------|------|
| `tests/test_relative_motion.py` | 88 | 268 | 規格測試要求 3–14（靜止幾何、接近、遠離、橫向運動與視線角速度的正負號與大小、首筆加速度、等加速度、EMA、零加速度與等加速度外推、混合端點與連續性、極小距離）、決定性、輸入不被改寫、非有限值與設定檢查、失敗紀錄內容 |
| `tests/test_relative_motion_shadow.py` | 39 | 97 | 要求 1、2、15、16、17（開關關：無新鍵、動作與 mode 相同；開關開：逐 tick 動作、mode、obs 與關閉相同；`reset()` 後等同新物件；merge_break 路徑；強制例外不影響 live） |
| `tests/test_export_relative_motion_shadow.py` | 50 | 77 | 匯出工具：CLI、與 `run_match` 相同的種子與 void 重擲、core 解析、sidecar 格式與無損讀回、summary 與 exit code、arena CSV 不變 |

規格列的 17 項測試要求逐項都有對應測試（上一輪規格稽核：59 條規格條文與 17 項測試要求全部對得上）。

測試分三輪累積：第一版 322 例；第二輪獨立驗收後補 32 例（354）；本輪再補 88 例（442）。本輪的來源有兩個：突變測試的存活者，以及之後三次獨立唯讀審查指出的缺口。突變測試是故意把程式改壞一處再跑測試，測試沒有失敗就代表那個行為沒被守住。本輪補的是：

| 編號 | 守住的行為 |
|------|-----------|
| G8（45 例） | 15 個讀取欄位的任何一個出現 NaN／±inf，都由最前面的 obs 檢查擋下並回報它自己的訊息 |
| G9 | `reset()` 建的那個 buffer list 就是 `shadow_step` 整回合追加紀錄的 list（含失敗紀錄），不會中途被換掉 |
| G10（20 例） | `relative_motion.py` 不以名稱引用任何時鐘或亂數來源。查三處：已載入函式的 code object、模組命名空間裡的物件、整份原始碼（含模組層級敘述與類別本體）。另有 18 個片段與一組物件當對照，證明掃描抓得到各種寫法，也不會誤傷 numpy／math／typing |
| G11（2 例） | `bfm_v1.py` 裡只有開關開才執行的兩個區塊（`reset()`、`act()` 各一），不以名稱引用時鐘或亂數來源，用到的模組全域也不是換了名字的時鐘；兩個區塊都必須被掃到，少一個測試就失敗。區塊以外是 live 控制程式，不在檢查範圍。其中 1 例是對照：用假原始碼證明掃描只看區塊內、也認得換了名字的時鐘 |
| H11（4 例） | shadow 正常與失敗時，都不在 core 或 config 物件上做任何屬性賦值（沒有 `event`、沒有多寫的 `mode`、不回寫 config），也沒有繞過 `__setattr__` 塞進屬性，或寫到它們的類別（含基底類別）上。其中 1 例是對照：證明類別屬性的快照看得到新增的一般屬性，也不受 dunder 項目影響 |
| H12（3 例） | shadow 正常與失敗時，`time` 模組的時鐘呼叫次數、兩個全域亂數產生器的狀態，都與開關關的雙胞胎相同 |
| H13（3 例） | 經 `act()` 跑健康 tick、失敗 tick 與之後的 tick，`rms_buffer` 始終是 `reset()` 建的那個 list |
| K10（2 例） | core 的 tick 計數與紀錄數差 1（多或少）時，summary 如實回報且判為未對齊、exit 1 |
| K11 | 匯出工具每回合用的是同一組 agent 物件（與 `run_match` 相同），不重建 |
| K12（2 例） | `round_seeds()` 收到負的回合數時在碰到 numpy 之前就拋 `ValueError` |
| K13（2 例） | arena CSV 的列數與紀錄數差 1（多或少）時，同樣判為未對齊、exit 1 |
| K14（2 例） | 跑兩回合、只有其中一回合（第一或最後）未對齊時，summary 的 `all_aligned` 是 `False`、exit 1；不會只看最後一回合，也不會有一回合對齊就算通過 |
| K15 | 紀錄數比 CSV 列數與 tick 數多 1 時，判為未對齊 |

K12 對應本輪唯一的 production 改動：`tools/export_relative_motion_shadow.py` 的 `round_seeds()` 多了 3 行負值檢查。原因是 numpy 1.26 的 `SeedSequence.spawn(-1)` 不報錯而是無上限配置記憶體（10-05 兩次記憶體耗盡的根因；當天稍早在 2 GB 上限下重現過，紀錄在 `TASK-STATE.md`，本輪沒有再跑）。工具的 `--rounds` 原本就有 `>= 1` 的檢查，這是第二道防線。

## 10. 聚焦測試結果

- 三個測試檔：**442 passed**（約 10～11 秒，單一程序記憶體峰值 1.78 GB）。
- 測試差異面檢查（不需突變，最終版檔案）全部通過：
  - 對上一輪定稿（354 例版）是純新增：三個測試檔 +217／+201／+126 行、匯出工具 +3 行，**0 行刪除**。既有測試沒有被刪或改弱。
  - 收集到 442 個案例，ID 無重複；第一版的 322 個與上一輪的 354 個節點 ID 全部還在，新增 88 個。
  - `-W error`（警告當錯誤）442 passed；反序執行 442 passed；三個檔各自單跑 268／97／77 passed；88 個新案例單獨反序跑 88 passed。
  - 同一個直譯器連跑兩次都是 442 passed；測試裝的 audit hook 在關閉狀態下不記錄事件，沒有殘留副作用。
  - 四個檔（三個測試檔與匯出工具）都是 LF 換行、純 ASCII、無 tab、檔尾單一換行。
- 突變測試（最終版檔案；每個突變體單獨跑、每個程序 4 GB／5 分鐘硬上限、一次一個）：共 90 次（2026-10-05 18:40–18:58），結果全部如預期。
  - 未改動的對照組：442 passed。
  - 上一輪存活、被判定為測試缺口的 10 個突變體：10 個全部被偵測。
  - 已知等價的 3 個（`_state` 換成 dict 子類、多寫一個 stats、dtype 別名）：照舊存活，行為與原程式無法區分。
  - 針對規格條文的破壞 38 個（設定檢查、輸出管道、形狀檢查、回合數檢查、紀錄長度、例外描述、exit code）：38 個全部被偵測。
  - 本輪為新測試另寫的 38 個（負回合數檢查、屬性與類別寫入、時鐘與亂數、buffer 被換掉、對齊判定、跨回合彙總等）：38 個全部被偵測。
  - 資源：單一程序記憶體峰值最高 2.1 GB、最長一次 15.0 秒、每次跑完量到的可用實體記憶體最低 43.3 GB，沒有逾時；跑完後 6 個相關檔案的 sha256 與開跑前相同（突變只在記憶體內套用，不寫回工作樹）。

## 11. 全套測試結果

`pytest -q tests/`：**900 passed**（239.3 s），等於改動前的 458 個加上本功能的 442 個，沒有失敗或略過；單一程序記憶體峰值 4.78 GB。

跑全套時不要把 `--basetemp` 指到很深的資料夾。本輪第一次全套我把暫存根指到 session 暫存區，結果 `tests/test_plot_cone_exits.py` 有 3 個測試失敗：它輸出的 PNG 檔名很長，完整路徑 281 字元，超過 Windows 的 260 字元上限。這與本功能無關；改回 pytest 預設暫存根（同一個檔案路徑約 188 字元）之後就沒有失敗。

## 12. 開關關的回歸比對

用最終版檔案重跑改動前的同一組決定性基準（`run_baseline_rounds.py --mode baseline`：10 個情境、13 回合，開關維持預設的關），與改動前的基準 `pre1` 逐檔比對（2026-10-05 14:46）：

- **10 個情境、0 個不同**：49 個輸出檔的 sha256 與 80 條逐 tick 位元串流雜湊（obs 進入前／後、動作、mode）全部相同。
- 先前四次重跑（10-05 01:54 第一版完成後、02:31、03:40 第二輪驗收修正後、13:07 當機復原後）結果相同。本輪收尾時把這四次的輸出對 `pre1` 重新比過一遍（開關關、開各一組），八組都是 10 個情境、0 個不同。

## 13. 開關開 vs 關的 live 輸出比對

同一組情境改用 `--mode on` 重跑（每個情境的 A 方、以及 `0929b_self_9000` 的 B 方，spec 後面加上 `relative_motion_shadow=True`），同樣與改動前、開關關的基準 `pre1` 比對（2026-10-05 14:47）：

- **10 個情境、0 個不同**：49 檔＋80 條串流全部相同。打開 shadow 之後，逐 tick 的動作、mode、obs，以及 arena CSV 與回合結果，都與改動前逐位元相同。
- shadow 確實有在跑：10 個情境的 A 方與 `0929b_self_9000` 的 B 方都是 `rms_ok=True`、`rms_error=None`，最後一回合的 buffer 筆數＝`rms_tick_count`＝該回合的 tick 數（10,565～18,000 筆）。其中包含 `rl_v1`（RL 包裝的 core）與有 merge_break tick 的情境（`0929b_self_3000` 1,203 個、`0929b_self_9000` 2,441 個、`default_vs_bfm_v0_6000` 199 個）。

## 14. 每 tick 效能

在閒置機器上量（2026-10-05 14:43，量測前確認沒有其他 python 程序）：`bench_shadow.py` 把一個實際回合的 18,000 筆 obs（`pre1/0929b_self_3000/round_0.csv`）重放給 core，每個變體跑 9 趟，取最佳值與中位數。單位是 µs／tick。

| 量測 | 開關關（最佳／中位） | 開關開（最佳／中位） | 差（最佳／中位） |
|------|------|------|------|
| 預設 `bfm_v1` 的 `act()` | 29.5／30.2 | 79.3／81.7 | +49.8／+51.5 |
| `V1_BASE_0929b` 的 `act()` | 32.5／32.9 | 84.0／84.9 | +51.6／+52.0 |

- 開關開時每個 tick 多約 50～52 µs，是 1/60 s 控制週期（16,667 µs）的約 0.30～0.31%。`shadow_step` 單獨量是 43.5 µs（中位 43.9），約 0.26%。
- 上一輪（當機前）同一支腳本量到約 +48 µs；兩次相差 2～4 µs。
- 記憶體：每筆紀錄約 2,068 bytes；18,000 tick（5 分鐘回合）約 37.2 MB，到下一次 `reset()` 才釋放。
- 開關關時，`act()` 只多一個 `if cfg.relative_motion_shadow:` 判斷（`arena/agents/bfm_v1.py:911`）；這一項沒有另外量。

## 15. 未解決／待你決定的事項

需要你決定：

1. **`python -m arena --rounds` 沒有負值檢查。** `arena/cli.py:82` 的 `--rounds` 沒有檢查就傳進 `run_match`。同時給了 `--seed` 時（預設是 `None`），負值會走到 `arena/match.py:176` 的 `SeedSequence(seed).spawn(n_rounds)`，推定會像事故那樣無上限吃記憶體（沒有實測）；沒給 `--seed` 時不會呼叫 `spawn`，只是跑 0 回合。另有兩個工具會走到同樣的呼叫，也都沒有負值檢查：`tools/compare_agents.py` 的 `--rounds` 先傳給 `run_match`（第 468、472 行），而它的 `--seed` 預設是 0，所以負值不必另給 seed 就會走到 `match.py:176`（它自己在第 240 行還有一份相同的呼叫）；`tools/audit_safety.py validate` 的 `--n-rounds` 走第 195 行自己的 `spawn`，不經 `run_match`。這些檔案本輪都沒動。建議在 `run_match` 開頭加同樣的三行檢查（`compare_agents.py` 會一併被擋下），`audit_safety.py` 的 `_round_seed` 另外加。
2. **`tools/preflight.py` 不檢查新開關**（規格指定先不動）。`player/player_bfm.py --agent-spec 'bfm_v1:relative_motion_shadow=True'` 可以顯式打開它；player 端沒有人收割 buffer，每 tick 約 2 KB；`reset()` 會釋放上一回合的 buffer，10 分鐘都沒有回合邊界時上限約 75 MB。要不要讓 preflight 擋下或警告，由你決定。
3. **四個 `rms_*` 數值預設是占位值**（α 0.2、τ 1.0 s、near 1000 m、far 2000 m），等你定。
4. **方向舵那批改動與本功能共用 `bfm_v1.py`，兩者都未 commit。** 要 commit 時需要你決定怎麼分。工作樹另有一處與這兩批無關的未 commit 文件改動：`docs/arena-spec.md`（Q19 的兩處註記與新增的 Q21、Q22，主辦的鎖油與起落架公告）。`TASK-STATE.md` 也還沒 commit，裡面是這兩批工作的紀錄加上那兩則公告的待辦條目。
5. **讀取欄位含 NaN／inf 時的處理方式。** 目前是該 tick 算 shadow 失敗，並停用該回合剩下的 shadow（`rms_ok = False`，之後沒有紀錄）。規格沒有規定這一點，這是實作時的選擇；也可以改成只跳過那一個 tick、shadow 繼續運作。要不要改由你決定。

已知限制（照規格或屬低嚴重度，列出供參）：

- 部署端的 dt 未驗證（規格明訂不在本輪範圍）。shadow 的 `t_s` 是 `act()` 呼叫次數乘以 1/60；`player_bfm.py` 掉包 hold 時不呼叫 `act()`，那些 tick 不會有紀錄。
- 預測只外推目標，不外推自機（照規格）。
- `rms_*` 參數只在每 tick 檢查、建構時不檢查：設錯時第 1 個 tick 記一筆失敗、該回合 shadow 停用，匯出工具回 exit 1。
- shadow 失敗後該回合不再有紀錄，所以「每次 `act()` 一筆」只在 shadow 正常時成立；匯出工具會把這種回合標成未對齊。
- 極端輸入：距離在毫米等級時視線角速度數值很大但仍有限；`rms_pred_horizon_s` 設成 1e160 這種值時結果沒有意義，而且視輸入而定：濾波後的目標加速度恰為 0 時（例如第 1 個 tick），預測方向是零向量而 `shadow_ok` 仍為 `True`；加速度非零時 τ² 項溢位，該 tick 算 shadow 失敗（10-05 用未改動的模組實跑確認：目標速度不變的第 1、2 個 tick 預測方向是 (0, 0, 0)、`shadow_ok=True`，速度改變的第 3 個 tick 記一筆失敗、該回合 shadow 停用）；輸入達 1e308 時 shadow 會多發 numpy `RuntimeWarning`（仍被接住）。
- `reset()` 之後才把開關改成 `True`（不支援的用法）：`act()` 的保護會建立 `rms_ok`／`rms_error` 兩個鍵並停用 shadow，live 不受影響。
- 例外的 `__str__` 拋出 `BaseException` 時會逸出 `act()`；這類例外原本就不在攔截範圍。
- 匯出工具的 `--rounds` 沒有上限：極大的正數會在跑第一回合前配置大量記憶體（與 `run_match` 行為相同）。
- 時鐘／亂數的偵測範圍：`relative_motion.py`（G10）與 `bfm_v1.py` 的兩個接線區塊（G11）是依名稱掃描；H12 另做動態比對，只涵蓋 `time` 模組的 10 個時鐘函式與兩個全域亂數產生器。經字串取用（例如 `getattr(x, "perf_counter")`）、清單外的名稱（例如 `os.times`）或刻意偽裝的寫法，測試抓不到。G11 假設接線寫成正向的 `if ….relative_motion_shadow:`：日後若改寫成 `if not ….relative_motion_shadow: return` 之類的反向或複合條件，掃描會去看錯的分支，要同步改這個測試（本輪收尾的驗收指出，低嚴重度；目前的程式沒有這種寫法，測試檔沒有為此再改）。
- 突變測試沒有執行「讓負的 `--rounds` 通過」的兩個突變體（`T4b`、`T4e`），這是事故後訂的規則；負回合數的偵測改用「夾成合法值」的安全突變體示範。
- `docs/estimator-integration-map-2026-10-05.md` 引用的 `bfm_v1.py` 行號要位移：原行號 244–410 加 21、411–880 加 30、881 起加 48。
- 匯出工具遇到 `str()` 自己會拋例外的 `ValueError`／`RuntimeError`／`OSError` 子類時，會以 exit 1 結束而不是 2（改動前的例外處理就有這個性質）。
- 開關開啟時，player 端的封包迴圈（起始閘門、hold、錯誤 fallback）沒有自動測試；依據是 `act()` 內的保護與程式閱讀。

佐證檔的位置：改動前基準 `pre1`、回歸腳本 `run_baseline_rounds.py`、效能腳本 `bench_shadow.py`，以及本輪的測試紀錄與突變結果，都在 session 暫存區（`%TEMP%/claude/<scratch-slug>/` 底下三個 session 的 `scratchpad`），不在 repo 裡，也不保證長存；路徑記在 `TASK-STATE.md` 的 shadow 條目。之後要做的鎖油與開局收起落架（主辦公告，整理在 `docs/arena-spec.md` 的 Q21、Q22）都會改變模擬物理，屆時 `pre1` 不能再當回歸基準。
