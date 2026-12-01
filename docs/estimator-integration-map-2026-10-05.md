# 相對狀態估測器接線盤點（2026-10-05）

> 只讀盤點，未改任何程式。回答六個問題（觀測入口、指令計算、狀態初始化、致動路徑、安全限制、既有測試），並給出預設關閉的 shadow 估測器最小接線方案。估測器數學與控制律由使用者設計，本文件只講接在哪裡、怎麼驗證不變。
>
> 查驗：7 個 reader 盤點、4 個獨立 checker 審查草稿（查出 1 處錯誤、8 處不精確、11 項遺漏，已修正）、1 個 fresh verifier 對最終版 read-back（21 條修訂敘述加 16 條抽查全過）。派工全用 sonnet。
>
> 行號以 2026-10-05 的 working tree 為準。`arena/agents/bfm_v1.py` 之後若有改動，引用前先 Grep 確認。

描述對象是 working tree（HEAD `0163de7` 加上未 commit 的方向舵那批）。

## 1. 六個問題

### 1.1 觀測／狀態從哪裡進來

| 位置 | 內容 |
|---|---|
| `arena/sim.py:42-52` | `OBS_ICD_KEY_NAMES`：26 欄 float64。索引 0–19 是自機，20–25 是對方機（lat、lon、alt_ft、vn、ve、vd）。對方機沒有姿態與角速度（`sim.py:64-67`）。 |
| `arena/sim.py:430-443` | `DualSim.icd_obs`：arena 的唯一建構點，每次新建一個陣列。唯一的轉換是 `obs[14]` 取負（441 行）。沒有雜訊、量化、延遲。 |
| `arena/match.py:82-83`、`91-92` | 兩側 obs 先建好，再依序呼叫兩側 `act`。 |
| `player/player_bfm.py:504-516` | 部署端：封包必須恰為 208 bytes，`struct.unpack("<26d")` 後轉 float64。沒有 NaN 或範圍檢查。 |
| `arena/rl/env.py:358`、`379-384` | RL 訓練環境自己跑迴圈，不呼叫 `run_round`。 |
| `arena/agents/bfm_v1.py:868-873` | 控制器入口：讀自機 obs[9]、[2]、[3]、[14]，再呼叫 `compute_geometry`（`277-355`，其中 `290-294` 讀 obs[0..8] 與 obs[20..25]）。 |
| `arena/agents/base.py:10-38` | Agent 介面只有 `reset(side, InitInfo)` 與 `act(obs)`。`InitInfo` 不含對方機資訊。 |

### 1.2 高階控制指令在哪裡計算

| 位置 | 內容 |
|---|---|
| `bfm_v1.py:866-1037` | `_BfmV1Core.act`，主體（流程見第 2 節）。 |
| `bfm_v1.py:277-355` | `compute_geometry`：模組層級函式，每 tick 只用當下 obs，沒有跨 tick 差分或濾波。回傳 `_Geometry`（`264-274`）：視線向量、距離、接近率、滾轉誤差、偏軸角、CPA 時間與脫靶量。 |
| `bfm_v1.py:419`–`852` | hook：`_hook_far_throttle` 419、`_hook_g_loop` 448、`_hook_coarse_lead` 528、`_hook_merge_lag` 579、`_hook_merge_break` 642、`set_rl_action` 730、`_hook_rudder` 757、`_hook_geometric_intercept` 795、`_hook_fine_pi_tracking` 830、`_hook_fine_pd_tracking` 852。 |
| `arena/agent_spec.py:158-170` | `build_bfm_v1`：spec 字串變成 config。`apply_overrides`（`117-135`）以 dataclass 欄位名比對。`V1_BASE_0929b` 定義在 `27-31`、`47-52`。`rl_tracking` 且有 `rl_model` 時回傳的是 `RLTrackingBfmV1Agent`（`162-169`）。 |
| `bfm_v1.py:403-408`、`875-879`、`811` | 既有先例：`geometric_intercept=True` 時，`reset()` 建立 `tools/predictors/kinematic_predictor.py` 的 `Predictor`，`act()` 每 tick `update`，hook 內 `predict`。HEAD 就有這段。 |
| `arena/rl/features.py:177` | RL policy 的輸入特徵另外自己重算對方機相對量，是 `compute_geometry` 之外的平行消費者。 |

### 1.3 控制器狀態在哪裡初始化／重設

| 位置 | 內容 |
|---|---|
| `bfm_v1.py:386-391` | `_BfmV1Core.__init__` 只設 `self.cfg` 與 `self.mode`，刻意不建 `_state`。 |
| `bfm_v1.py:393-411` | `_BfmV1Core.reset` 整個重建 `self._state`：三個基本鍵（`398-402`）；`geometric_intercept` 開啟才建 `gi_predictor`、`gi_tick_count`（`403-408`）；`fine_pi_control` 開啟才建 `g_error_int`（`409-410`）。函式內沒有用到 `side` 與 `init`。 |
| `bfm_v1.py:28-38` | 模組 docstring 的 State rule：跨 tick 狀態只能放 `_state`，只能在 `reset()` 建立。 |
| `bfm_v1.py:752-755` | 既有例外：`set_rl_action` 在 reset 之外建立 `rl_*` 三個鍵（在 `_state` 內，下次 reset 會清掉）。 |
| `arena/agents/safety.py:74-80` | `SafetyWrapper` 的 `stats` 與 `_ground_active`，在 `__init__` 與 `reset` 都初始化。 |
| `arena/rl/deploy.py:95-99` | `RLTrackingBfmV1Agent._tick`，`__init__` 設 0、`reset` 歸零。 |
| 呼叫點 | `arena/match.py:70-71`（每回合）；`player/player_bfm.py:560-561`（每回合一次，在起跑閘門打開的那個封包）；`arena/rl/env.py:352`（每個 episode）。 |
| 物件壽命 | `arena/cli.py:106-107` 只建一次，`arena/match.py:185` 每回合（含 void 重抽）重用同一物件。`arena/rl/env.py:348` 則是每個 episode 重建。 |

### 1.4 致動指令怎麼送進模擬器

| 位置 | 內容 |
|---|---|
| `bfm_v1.py:1037`（merge_break 分支在 `903`） | core 回傳 `[aileron, elevator, rudder, throttle]`。 |
| `safety.py:84` | `SafetyWrapper.act` 先複製 core 輸出再處理。 |
| `arena/match.py:91-93` | 只做 `np.asarray(..., dtype=np.float64)`，然後 `sim.step`。 |
| `arena/sim.py:424-428` | `DualSim.step`：先對兩側 `sendAction`，再對兩側 `step`。 |
| `AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py:226-239`、`246-248` | 官方 `sendAction` 把 action[0..3] 寫入四個 `fcs/*-cmd-norm` 屬性；`step` 呼叫 `fdm.run()`。 |
| `AirCombat_Train_Test/aircraft/f16/f16.xml:521-528` | 機體模型內建的 FCS 還會再限幅，例如 elevator 指令夾在 [−1, +0.44]。整理在 `docs/design-data-pack-2026-10-05.md:67-83`。 |
| `player/player_bfm.py:570`、`586`、`365-375` | 部署端：呼叫 `act`，再由 `_send_cmd` 以 `"<fffff10s"` 打包成 float32 送出。 |
| `player/player_bfm.py:572-576`、`577-580`、`589-597` | 部署端三條不採用 agent 輸出的路徑：閘門未開送 `SAFE_DEFAULT_ACTION`；處理中拋例外時送上一筆動作（還沒有上一筆就送安全預設）；掉包的 hold tick 重送上一筆，超過 `STALE_TIMEOUT_S` 改送安全預設。 |
| 其他自跑迴圈 | `arena/rl/env.py:379-384`、`tools/diagnose_inrange_0929b.py:387-403`（後者還會替換 `core._hook_g_loop`）。 |

`match.py`、`sim.py`、`sendAction` 這三層 Python 程式都沒有 clip 或重映射。

### 1.5 安全限制在哪裡套用

| 位置 | 內容 |
|---|---|
| `safety.py:82-152` | `SafetyWrapper.act`，依序：規則 1 地面迴避（`93-113`，命中即 return，後面全跳過）；規則 2 G 上限（`115-129`）；規則 3 最低空速（`131-146`）；最終 clip（`148-152`）。 |
| `safety.py:53-67` | 門檻預設值：`floor_m=600`、`look_ahead_s=5.0`、`recover_margin_m=200`、`ground_pull_g=8.0`、`g_soft=7.0`、`g_hard=8.5`、`min_speed_kt=180`、`min_speed_elevator_limit=0.3`。 |
| `bfm_v1.py:1046-1048`、`1053-1054` | `BfmV1Agent` 用 `SafetyWrapper` 包住 `_BfmV1Core`，`act` 只轉給 wrapper。 |
| `safety.py:86-91` | 安全層只讀自機 obs[2]、[3]、[8]、[9]、[12]、[14]，而且是在 `inner.act(obs)` 之後才讀同一個 obs 物件。 |
| `safety.py:140-141` | 安全層對對方機的唯一依賴是間接的：讀 `inner.mode` 是否以 `merge_break` 開頭，決定規則 3 要不要讓位。 |
| `bfm_v1.py:885-903`、`642-728`、`994-1003` | 控制器內部的安全類邏輯：merge_break 分支（提早 return）、`_hook_merge_break`、高度守衛（沒有開關，`999-1002` 還會覆寫 aileron）。 |
| `bfm_v1.py:358-377`、`962`、`974`、`977`、`1023`、`1027`、`1034` | 其他限幅：`_throttle_for_range` 的煞停油門上限與近距歸零，以及 core 各通道自己的 clip。 |
| `arena/referee.py:196-244`、`arena/config.py:106-114` | 計分與終止規則（墜地、相撞、G 計時），不改指令。 |

`arena/` 與 `player/` 都沒有 NaN／inf 防護。唯一接近的是 `player_bfm.py:180-183` 的經緯度範圍檢查，只用在握手。

### 1.6 涵蓋控制器的既有測試

`tests/` 共 37 個測試檔、380 個 `def test_`（靜態計數），沒有 `pytest.ini`、`conftest.py`。跑法是 `.venv/Scripts/python.exe -m pytest -q tests/`（`tools/regress.py:48`）。

| 檔案 | `def test_` 數 | 涵蓋 |
|---|---|---|
| `tests/test_bfm_v1.py` | 27 | 預設 v1 對 v0 整回合等價（`66-109`）、狀態規則（`238-245`）、同一物件跨回合重用（`248-270`）、mode 標籤、RL 接手點 |
| `tests/test_geometric_intercept.py` | 11 | 開關關閉位元相同（`115-125`）、predictor 每 tick 更新與 reset 清除（`76-87`）、覆寫順序 |
| `tests/test_fine_pi.py`、`tests/test_fine_pd.py` | 7、7 | hook 數學、與高度守衛的順序、互斥、開關關閉位元相同 |
| `tests/test_rudder_az.py`（未追蹤） | 6 | 預設等於舊 hook、開關關閉位元相同 |
| `tests/test_safety.py` | 11 | 用合成 agent 測 `SafetyWrapper` 各規則與讓位 |
| `tests/test_agent_spec.py` | 11 | spec 解析、具名 spec、player CSV header 字面量（`124`） |
| `tests/test_bfm_v0.py` | 7 | v0 基準 |

- 「開關關閉等於原行為」目前的測法：兩個 `_BfmV1Core` 吃同一段記錄 obs，逐 tick 比 `np.array_equal(act)` 與 mode，並斷言關閉時 `_state` 沒有該功能的鍵。沒有任何測試拿控制器輸出與已 commit 的版本比。
- 釘死點：預設 `_state` 必須恰為三個鍵（`tests/test_bfm_v1.py:242`）；arena CSV 最後 4 欄的位置（`tests/test_bfm_v1.py:91`）；player CSV header 字面量（`tests/test_agent_spec.py:124`）；多處 mode 字串。
- 缺口：記錄 obs 的夾具是被 `.gitignore` 排除的 `runs/**/*.csv`，缺檔時 `pytest.skip`（`tests/test_geometric_intercept.py:27-31`）。player 路徑的測試只跑 `bfm_v0` 與 `straight`。開關開啟時只測了 reset 後狀態清空，沒有「第二回合輸出等於全新物件」的比對。`tests/test_readonly.py` 只保護 `official/` 與 `AirCombat_Train_Test`，不保護 `arena/sim.py`、`arena/agents/safety.py`。

## 2. 現行控制流程

```
arena:   DualSim.icd_obs (sim.py:430-443)
player:  UDP 208 bytes, unpack "<26d" (player_bfm.py:504-516), 起跑閘門 (529-547)
            | obs: 26 x float64
            v
BfmV1Agent.act (bfm_v1.py:1053-1054)
  SafetyWrapper.act (safety.py:82-152)
    inner.act(obs) = _BfmV1Core.act (bfm_v1.py:866-1037)
       868-871   讀自機 p、高度、滾轉角、nz
       873       compute_geometry (277-355)
       875-879   [geometric_intercept] 既有 predictor 每 tick update
       885-903   merge_break 分支（提早 return）
       905-908   fine/coarse 判定與增益內插
       910-947   target_g 與 roll_error（或 rl_tracking 注入值）
       949-959   coarse_lead 標籤、merge_lag hook
       961-971   aileron、roll_track_gate
       973-992   elevator（預設或 g_loop hook）、fine_pi / fine_pd
       994-1003  高度守衛
       1005-1009 [geometric_intercept] 覆寫 aileron / elevator
       1011-1034 throttle、rudder
       1036-1037 寫 self.mode、回傳 4 維指令
    規則 1 地面迴避 (93-113，命中即 return)
    規則 2 G 上限 (115-129)
    規則 3 最低空速 (131-146，merge_break 時讓位)
    最終 clip (148-152)
            | action: aileron, elevator, rudder, throttle
            v
arena:   match.py:91-93, DualSim.step (sim.py:424-428), JsbsimFdm.sendAction (jsbsimFdm.py:226-239)
player:  _send_cmd (player_bfm.py:586)
```

- arena 每 tick 的順序（`arena/match.py:82-110`）：建 obs、快照 `stats`、兩側 `act`、`sim.step`、tick 加一、裁判、寫 CSV。CSV 的 tick 從 1 起算；同一列的 obs／action 是 step 前，metric 欄是 step 後。
- match 層除了 `act`／`reset`，只會探測 agent 的 `stats`（`match.py:89-90`，用來推導 `safety:<規則>` 標籤）、`mode`（`arena/mode_label.py:44-50`）、`event`（`mode_label.py:73-81`，會沿 `.inner` 往內找）。寫進 CSV 的是最後四欄 `mode_a`、`mode_b`、`a_event`、`b_event`（`arena/logging.py:35-36`）。

## 3. 最小接線方案

### 階段 0：不改任何既有檔

估測器寫成既有的 `Predictor` 介面：`reset()`、`update(obs, t_s)`、`predict(horizon_s)`（`docs/brief-predictor-controller-2026-10-04.md:11-15`）。用 `tools/eval_predictor.py` 對既有回合 CSV 離線重播評分。它只取回傳 dict 的 `enemy_pos_ned_m`（`tools/eval_predictor.py:316-320`），多回傳其他鍵不會壞。限制是 CSV 的 obs 為 `.10g`、t 為 `.6f`（`arena/logging.py:69-70`），與線上的 float64 不是逐位元相同。

### 階段 1：shadow，只動 `arena/agents/bfm_v1.py` 三處

1. `BfmV1Config` 新增一個 bool 開關，預設 False，加在 dataclass 末端。欄位名不可與 `SafetyConfig` 的欄位同名：`arena/agent_spec.py:124-129` 會讓排在前面的 `BfmV1Config` 先取走，`SafetyConfig` 的同名欄位就再也覆寫不到。spec 字串自動可用，`agent_spec.py`、`player_bfm.py` 都不用改。
2. `_BfmV1Core.reset()`：在 `410` 行之後、`411` 行之前加 `if self.cfg.<開關>:` 區塊。區塊內 import 估測器（比照 `404` 行）、建構後呼叫它的 `reset()`（比照 `405-406`），把估測器、tick 計數、紀錄緩衝放進 `self._state`，鍵名用自己的前綴，不與 `gi_*` 共用。
3. `_BfmV1Core.act()`：在 `879` 行之後、`885` 行之前加 `if cfg.<開關>:` 區塊：tick 計數加一、把 obs 的副本餵給估測器、append 一筆紀錄。這個位置在 `compute_geometry` 之後、merge_break 提早 return 之前，所以每次 `act()` 呼叫都會經過。

能開啟開關的入口是吃 spec 字串的那些（`tools/compare_agents.py`、`tools/eval_gate.py`、`tools/gain_sweep.py`、`player_bfm.py --agent-spec`）。`python -m arena` 只收純名稱（`arena/cli.py:80-81`），開不了任何開關。

不需要動：`safety.py`、`sim.py`、`match.py`、`referee.py`、`geometry.py`、`logging.py`、`mode_label.py`、`agent_spec.py`、`cli.py`、`player_bfm.py`、`BfmV1Agent` 類別、`tools/eval_*.py`。

### 階段 2：debug log 匯出，只加新檔

- 新工具自己呼叫 `run_round`（`arena/match.py:58-65`），每回合回傳後讀 `_state` 內的緩衝，寫成該回合的旁路檔。`run_round` 結尾不會重設 agent，`_state` 要到下一次 `reset()` 才被換掉。
- 對齊方式：第 n 次 `act()` 對應回合 CSV 的 tick n。
- 取 core 的路徑：一般 spec 是 `agent._core`；`rl_v1`／`rl_v2`／`rl_v3` 建出的 `RLTrackingBfmV1Agent` 沒有 `_core`，要走 `agent._agent._core`（`arena/rl/deploy.py:79`）。工具讀 `agent._core.cfg` 有先例（`tools/preflight.py:378`、`tools/gain_sweep.py:191`），讀 `_state` 目前只有測試在做。
- 不走 CSV 加欄、`mode`、`event`，也不在控制器內做檔案 I/O。
- 實機 player 沒有任何接點可以把緩衝落檔（CSV header 是固定字面量，`player/player_bfm.py:281-285`）。實機資料的 shadow 評估改用 `--dump-raw` 的原始封包或 player CSV 離線重播。

### shadow 區塊的不變式

- 只讀不寫：`aileron`／`elevator`／`rudder`／`throttle`、`self.mode`、`self.cfg`、`g` 與 `g.los_actual_ned`（`_Geometry` 不是 frozen，之後 `_hook_rudder` 在 `788` 行還會讀這個陣列）、`_state` 裡不屬於自己的鍵。
- 不原地修改 obs，估測器拿到的是副本。`safety.py:86-91` 在 `inner.act` 之後才讀同一個 obs，`match.py:107-110` 與 `player_bfm.py:587` 之後還會把它寫進 log。
- 不新增 `event` 屬性，不動 `stats` 的鍵。
- 持久狀態只在 `reset()` 的開關區塊內建立。開關關閉時 `reset()` 不可讀 `init`（測試會傳 `None`：`tests/test_bfm_v1.py:241`、`tests/test_agent_spec.py:74-75`）。
- 不用亂數與 wall-clock。
- 例外不外洩（見第 4 節第 1 點）。

### 驗收

- T0 動手前先錄基準：固定 seed 跑預設 `bfm_v1` 與 `V1_BASE_0929b` 各數回合，存 CSV 的 sha256，並記下 `pytest -q tests/` 的通過／skip 數。改完後開關關閉重跑，雜湊必須相同。
- T1 開關關閉：兩個 core 吃同一段 obs，逐 tick 動作與 mode 相同，`_state` 沒有新鍵（比照 `tests/test_geometric_intercept.py:115-125`）。
- T2 開關開啟等於開關關閉：逐 tick 動作與 mode 完全相同。預設 config、`V1_BASE_0929b`、經 `BfmV1Agent` 三種各測。要有不依賴 `runs/` 的合成 obs，並涵蓋 merge_break 分支（`tests/test_bfm_v1.py` 已有合成幾何可借用）。
- T3 每 tick 比對 `act` 前後的 obs 沒被改動。
- T4 reset 語意：開關開啟下同一物件連跑兩回合，直接比對 `_state` 的新鍵（緩衝長度、tick 計數、估測器內部量）與全新物件相同。只比 CSV 抓不到，因為 shadow 本來就不影響 CSV。
- T5 同 seed 的 `run_round` CSV，開關開與關整檔逐位元組相同。
- T6 `pytest -q tests/` 與 T0 的基準一致；`git status --short` 相對 T0 只多 `bfm_v1.py` 的修改與新檔。
- T7 量 `act()` 在開關開啟時的每 tick 耗時（`docs/brief-predictor-controller-2026-10-04.md:25` 要求 1/60 s 內算完）。

## 4. 需要你決定的事

1. 例外策略。部署端 `act()` 內的例外會被吞掉、改送上一筆動作（`player_bfm.py:577-580`），等於 shadow 出錯會改到指令。`reset()` 失敗更糟：`agent_started` 還是 False（`560-562`），之後每個封包都重試並一直走 fallback。arena 則是直接中斷回合（`match.py:119-123`）。我建議 shadow 區塊自己 try/except，失敗就停用並在紀錄裡留旗標，測試再斷言旗標為空。
2. 時間基準。既有先例是 `tick 計數 / 60.0`（`bfm_v1.py:879`）。部署端閘門未開、hold tick、例外時都不呼叫 `act()`，obs 沒有時間戳，官方 host 實際送包頻率未量測（`docs/design-data-pack-2026-10-05.md:54`）。arena 內沿用先例沒有問題；部署端的 dt 建議先用既有 host 紀錄離線量測再定。
3. 紀錄內容：記哪些量、幾個 horizon。這屬於估測器設計。
4. 基準。working tree 現在有未 commit 的方向舵那批，T0 與 T6 的基準會混在一起。建議先決定那批要不要 commit。
5. 賽前防呆。`tools/preflight.py:362` 的「必須關閉」清單不含 `geometric_intercept`、`fine_pi_control`、`fine_pd_control`，新開關也不會自動被檢查。要補就得多動一個工具檔。

## 5. 附帶發現

- `docs/design-data-pack-2026-10-05.md:61` 寫預測器「目前未接入任何控制律或 RL」，與程式不符：`geometric_intercept` 開關下已經接了 `kinematic_predictor`（HEAD 就有）。這份資料包如果要交給協作 AI，這一行需要更正。
- 開關關閉的位元相同測試依賴被 gitignore 的記錄 CSV，在新 clone（例如決賽筆電）上會整批 skip。
- 讓控制律實際使用估測值是下一階段，不在這次範圍。屆時的消費點是 `bfm_v1.py:873` 的 `g` 之後各處；其中 merge_break 判斷（`885`）屬安全類邏輯，RL 特徵（`arena/rl/features.py:177`）是另一條平行路徑。
