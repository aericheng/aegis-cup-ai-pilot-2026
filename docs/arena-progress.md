# arena 實作進度

實作依 `docs/arena-spec.md` §8 四步驟，全部完成。`pytest -q tests/` → 14 passed（23.7s）。

## 步驟 1：geometry + referee + T1-T5、T7（完成）

- 檔案：`arena/geometry.py`、`arena/referee.py`、`arena/config.py`、`arena/paths.py`
- 測試：`tests/test_geometry.py`（T1、T7，5 tests）、`tests/test_referee.py`（T2、T3、T4、T5＋一個 reuse-guard，5 tests）
- 關鍵假設：
  - TA：`nose_direction_ned(psi,theta)`（3-2-1 尤拉角、與 roll 無關）跟本機→敵機視線的夾角。
  - AA：預設用敵機速度向量反向當「機尾」（Q8 預設 velocity），可切 `aa_reference="attitude"`。
  - DF：左閉右開（Q9 預設）：`<150→0.1 / [150,500)→1.2 / [500,1500)→1.0 / [1500,3000)→0.5 / >=3000→0.1`。
  - `ΣP_t` 同時累積 `sum_p_dt`（P_t·dt，預設進 S_adv）與 `sum_p_raw`（直接加總，供比較），對應 Q7；`ArenaConfig.p_tick_mode` 選哪個進 S_adv。（v0.1 當時的預設；v0.2 起預設改為 `sum_p_raw`／`p_tick_mode="raw_sum"`，主辦 2026-10-06 確認 ΣP_t 為純逐格加總、不乘 1/60 s，見 `docs/arena-spec.md` Q23。）
  - `S_kill` 公式用 `cfg.round_seconds` 取代寫死的 300。
  - 同刻雙方都達成 kill／crash／collision → `_tiebreak()` 比 S_adv，完全平手回傳 `None`（timeout 對應 reason=void；其餘場合是極端邊界，未實測到）。

## 步驟 2：sim + straight + T6（完成；T8 併入步驟 3）

- 檔案：`arena/sim.py`（`DualSim`）、`arena/agents/base.py`（`Agent`/`InitInfo`）、`arena/agents/straight.py`
- 測試：`tests/test_sim.py`（T6，1 test）
- **Fdm 初始化**：不 subclass，直接用 `JsbsimFdm.__init__` 已支援的建構參數（`fdm_ic_lat/long/h/psi/v/freq`），reset() 算好經緯高度航向速度一次傳入，`run_ic()` 由官方 `__init__` 內部呼叫，未改官方檔一個字。
- **cwd 處理**：`_chdir()` context manager 只在建構兩個 `Fdm()` 的當下切到 `AirCombat_Train_Test/`（模型載入用相對路徑找 `aircraft/f16`），建完立刻切回。
- **踩到的坑（已修正）**：原計畫用 `sys.path.insert` 後 `from envs.jsbsimEnv.jsbsimFdm import JsbsimFdm`，第一次實跑發現仍會印出 "Gym" 並卡 2 秒——因為 `envs/jsbsimEnv/__init__.py` 內容是 `from envs.jsbsimEnv.jsbsimEnv import JsbsimEnv` \ `from envs.jsbsimEnv.jsbsimFdm import JsbsimFdm`，任何 `envs.jsbsimEnv.*` 子模組 import 都會先跑這個 `__init__.py`，連帶觸發 `jsbsimEnv.py` 模組層級的 `time.sleep(2)`／`print("Gym")`。改用 `importlib.util.spec_from_file_location` 直接從檔案路徑載入 `jsbsimFdm.py`（完全繞過 `envs`/`envs.jsbsimEnv` 這兩層 package），驗證後不再印 "Gym"、不再卡 2 秒，`jsbsimFdm.py` 本身只 import `time/numpy/jsbsim/random/math`，standalone 載入安全。`agents/official_sac.py` 載入 `player1_Loadmodel.py` 沿用同一招（該檔其實無此問題，但統一手法）。
- **初始幾何三選一**（R5/Q5，公告圖 3 只示意）：`head_on`（對頭，南北向）、`abeam_neutral`（並列同向）、`diverging`（預設，模擬圖 3 藍西北紅東北的背離樣態，兩機東西並列、航向 315°/45°）。經緯度轉換是 `geometry.offset_latlon_deg`/`latlon_alt_to_ned_m`，arena 自己重新推導的平面近似，不是抄 `utils.CalculateCoordinates`（那個在 `envs.jsbsimEnv.utils` 底下，import 一樣會觸發上一條的 `envs.jsbsimEnv/__init__.py` 副作用）。
- **G 值正負號（重要，實測發現）**：`accelerations/n-pilot-z-norm` 在這個 f16 模型的 JSBSim build 裡，平飛穩定值約 **-1.14**（不是 +1.0），代表這個屬性的正負號慣例是「越用力拉杆／轉彎，數值越負」。公告的「超過 9G」是不分正負的力量上限，所以 `Referee` 一律比較 `abs(g)`（`referee.py` 的 `AircraftState.g` docstring已記錄實測值）。
- **StraightAgent**：完全用 obs 重新實作官方 `auto_run()`/`get_control_commands`/`get_throttle_command` 的 PID 邏輯（同增益值：`roll_kp=0.02` 等），不呼叫官方物件方法（Agent 介面本來就只給 obs，拿不到 Fdm 物件）。官方 `auto_run()` 的機動隨機清單已經被寫死成只剩 `["Straight"]`（`jsbsimFdm.py:360`），等價於無隨機性（見 `docs/env-analysis.md` 第5節），所以這個重新實作是行為等價、非近似，且完全確定性。
- T6：`Straight vs Straight`（`diverging` 幾何）跑滿 300 秒 timeout，無 NaN，雙方 T_att=0（兩機航向背離，從未進入彼此攻擊錐）。

## 步驟 3：official_sac + T8 + T9（完成）

- 檔案：`arena/agents/official_sac.py`
- 直接用 `importlib` 從檔案路徑載入 `AirCombat_Train_Test/player1_Loadmodel.py`（只 import 不改一字），重用其 `get_state()`／`process_joystick_action()` 兩個函式與 `MODEL_PATH`。這兩個函式在官方檔內部靠**模組層級全域變數**（`last_actual_action`、`prev_distance_m`）維持跨 tick 狀態；`OfficialSACAgent` 在每次 `act()` 呼叫前後手動存讀這兩個全域變數（save-and-restore 成 instance 屬性），讓每個 `OfficialSACAgent` 實例互相隔離，同時仍是「只 import 不改」。
- `SAC.load(path, device="cpu")` 寫死 CPU 推論（任務限制：GPU 被另一個訓練 job 佔用，絕不碰）；模型路徑用絕對路徑（`arena/paths.py:OFFICIAL_MODEL_PATH`），不依賴 cwd。
- obs 在 `OfficialSACAgent.act()` 內部轉 float32 才餵進 `get_state()`，複製 `player1_Loadmodel.py` 的 `receive_observation()` 量化行為（`docs/env-analysis.md` §7(K)）；Agent 介面對外仍是 float64（`docs/arena-spec.md` §4）。
- **T8**（`tests/test_official_sac.py`，1 test）：`official_sac vs straight`，同 seed 跑兩次，比較整份 tick-by-tick CSV 的 sha256（不只比 RoundResult），完全一致——確認 `DualSim`＋官方 SAC 推論鏈路整體無隱藏隨機性（單一 CPU 執行緒 SB3 deterministic predict）。單輪耗時約 6-8 秒（300 步/秒等級的 JSBSim + SAC 推論吞吐量）。
- **T9**：見任務回報的結果表；`runs/t9/` 下每回合 `.csv`（14–15 MB／回合，含 26+26 欄 ICD obs＋雙方 action＋TA/AA/DF/P_t/T_att/T_G）、`.acmi`（Tacview 2.1，頭兩行 `FileType=text/acmi/tacview`／`FileVersion=2.1` 確認）、`.json`（RoundResult）、`summary.json`（整批統計）。

## 步驟 4：udp_bridge + T10、logging、CLI、T11（完成）

- 檔案：`arena/agents/udp_bridge.py`、`arena/logging.py`、`arena/match.py`、`arena/cli.py`、`arena/__main__.py`
- `UDPBridgeAgent` 扮演 `tools/mock_host.py` 的「host」角色：收 CMD（30 bytes，`<fffff10s`）在 127.0.0.1:8099，送 OBS（208 bytes，`<26d`）到 127.0.0.1:8199，跟 `docs/udp-selftest.md` 記載的埠號與協定一致。與 `mock_host.py` 的獨立收送執行緒不同，`UDPBridgeAgent.act()` 是**同步收發**（送這一刻的 obs → block 等對應的 CMD 回應）以符合 arena `Agent.act()` 的同步介面；action 直接回傳 CMD 的 (roll,pitch,yaw,throttle) 當 (aileron,elevator,rudder,throttle)（`docs/env-analysis.md` §2 已確認是直通值非角速度指令）。
- **T10**（`tests/test_udp_bridge.py`，1 test）：真的用 `subprocess.Popen` 啟動未修改的 `player1_Loadmodel.py`（cwd=`AirCombat_Train_Test/`），輪詢 log 等 "Model loaded successfully" 再開始跑一個縮短版回合（`round_seconds=2.0`，只為讓測試快、不影響協定行為），驗證 `bridge.last_player_state == 2.0`（握手 0→1→2 完成）且 CSV 行數與預期 tick 數一致（1:1 收發）；`finally` 一律用 `taskkill /PID <pid> /T /F` 收工（Python `subprocess` 直呼叫非 Git Bash，不需要 `//PID` 雙斜線寫法，那個坑只發生在 Bash tool 裡）。測試後 `tasklist` 複查只剩其他專案本來就在跑的 `Image_Video_Generation/train.py`（PID 39360），未誤殺、無殘留。
- **ACMI 格式**：頭三行比照官方 `jsbsimEnv.py render()`（`FileType=text/acmi/tacview`／`FileVersion=2.1`／`0,ReferenceTime=...`），每 tick `#<time>` + 兩個 `T=lon|lat|alt(m)|roll|pitch|yaw` 物件列。**已知偏差**：官方 render() 混用大地緯度（`pose[7]`=`lat-geod-deg`）與地心經度（`pose[1]`=`long-gc-deg`），本實作統一用地心經緯度（`lat-gc-deg`/`long-gc-deg`），格式相容但未逐位元組複製這個官方小 bug。
- **T11**（`tests/test_readonly.py`，1 test）：對 `official/` 全目錄與 `AirCombat_Train_Test/*.py`＋`envs/**/*.py` 逐檔算 sha256，中間跑一次 T1/T2/T6 的 pytest 子行程，前後 hash 完全一致。

## 卡點與升級記錄

- 唯一卡點：`envs.jsbsimEnv` package 的 2 秒 sleep 副作用，第一次實作即命中，改用 `importlib` 直接載檔一次解決，不需要升級模型（sonnet 一次修正到位，未觸發「連錯兩次升 opus」門檻）。
- G 值正負號慣例（平飛≈-1.14）是實測發現後主動修正，不是被測試逼出來的 bug；已在 `referee.py` 的 `AircraftState.g` docstring 記錄依據。

## 步驟 5：對答案主機實測（`docs/host-scoring-reverse.md` 逐 tick 回歸，2026-09-19）

依 `docs/host-scoring-reverse.md`（18,002 tick 主機對戰錄影逐 tick 反推）修正 5 處與主機不符的慣例。攻擊錐（`referee.py:184-194`、`config.py:52-56`）本來就 44/44 全對，未動。

### 改動清單

- `arena/geometry.py:norm_angle_advantage`：分母 90→180，公式改成 `(180-|angle|)/180 if |angle|<90 else 0`；新增 `attack_advantage_term`/`position_advantage_term`；`position_advantage(ta,aa,df)` 回傳值由單一 float 改成 `(attack_term, position_term)` tuple。
- `arena/referee.py`：`SideScore` 新增 `attack_adv_sum`/`position_adv_sum` 兩欄；`reset()`/`step()`/`_side_score()` 同步累加拆分後的兩項；`_s_adv()` 公式本身不變（host 對兩項的係數同為 1.0）。
- `arena/match.py:_tick_metrics()`：改用 `sum(geo.position_advantage(...))` 相容新的 tuple 回傳值。
- `arena/sim.py`：`_ORIGIN_LAT_DEG`/`_ORIGIN_LON_DEG` 由 `23.0`/`121.0` 改成主機實測起始位置 `25.328313`/`121.216911`；`aircraft_state()` 改成每次呼叫都用 A 側**當下**經緯度即時算 NED 原點（不再用 `reset()` 時鎖定的固定原點）；`icd_obs()` 對 `obs[14]`（own_g_acc）取負號，讓輸出符合主機慣例（平飛≈+1、拉桿為正）。
- `arena/agents/directions.py`：改寫 `ELEVATOR_PULL_SIGN` docstring，區分「JSBSim 原始 `n-pilot-z-norm` 物理慣例」（不變）與「主機 ICD `obs[14]` 慣例」（已反號），並給出正確判斷式 `pull_cmd = elevator * ELEVATOR_PULL_SIGN; would_increase = pull_cmd * obs[14] > 0`。
- `arena/agents/safety.py`：G 上限判斷改成 `pull_cmd = action[1] * ELEVATOR_PULL_SIGN; would_increase = pull_cmd * nz > 0.0`（修正對真實主機從未觸發的 sign bug）；地面迴避 P 控制器改成主機慣例（`target_nz` 為正值目標 G、`elevator` 為負值代表拉桿）。
- `arena/agents/bfm_v0.py`（約 line 479-489）：G 目標 P 控制器公式改成主機慣例的 `own_nz`（`target_nz = target_g; elevator = clip(kp*(own_nz-target_nz), -1, 1)`），拿掉多餘的 `ELEVATOR_PULL_SIGN` 翻轉；line 417、503 的純方向常數（與 obs[14] 無關）維持不動。
- `arena/config.py`：新增 `ScorePreset` 型別與 `_SCORE_WEIGHT_PRESETS` 對照表（`host_exe_0919`→(10000,100,1)，`announced_ref`→(2000,1000,10)）；`w_time`/`w_g`/`w_pos` 改成 `Optional[float]=None`，由 `__post_init__` 依 `score_preset`（預設 `host_exe_0919`）補上，允許個別覆寫；`w_base=1000.0` 不變（未實測到，維持原值）。
- `arena/cli.py`：`build_config()` 依 `--score-preset` 建構 `ArenaConfig`；新增 `--score-preset {host_exe_0919,announced_ref}` 參數；`main()` 額外印出目前生效的 `score_preset`/`w_time`/`w_g`/`w_pos`/`w_base`。
- `tests/test_bfm_v0.py:75`：合成 obs 的 `obs[14]` 由 `-1.0` 改成 `1.0`（配合主機慣例）。
- `tests/test_safety.py`：`_make_obs()` 預設 `nz` 由 `-1.0` 改 `1.0`，並把既有測試案例的 `nz` 全部轉成主機慣例正負號；新增 3 個 G-cap 迴歸測試：`test_g_limit_scales_to_zero_above_hard_cap_pull`（`obs[14]=+9.0`、`elevator=-1.0`→硬上限 8.5，縮到 0）、`test_g_limit_partially_scales_a_pull_between_soft_and_hard_cap`（`obs[14]=+7.5`、`elevator=-1.0`→部分縮放）、`test_g_limit_does_not_scale_a_push_above_soft_cap_magnitude`（`obs[14]=+7.5`、`elevator=+0.5` push→不縮放）。
- `tests/test_host_parity.py`（新檔）：讀 `runs/official-host/2026-09-19-1640/host_record.csv`（缺檔則 skip），每 20 tick 取樣＋44 個 HP 掉血 tick 全取，驗證：(a) `arena.geometry` 重算的 AttackAdvantage/PositionAdvantage 與 CSV 欄位誤差 <1e-4；(b) 攻擊錐旗標與「該 tick 是否掉血」完全一致（含 44 這個總數的斷言）；(c) 用 CSV 自己的 AttackAdvantage/PositionAdvantage/GForceOverload/Kills 欄位＋`host_exe_0919` preset 權重回推的 FinalAdvantage 逐 tick delta 與 CSV 誤差 <1e-6。

### 測試輸出

```
.venv/Scripts/python.exe -m pytest -q tests
35 passed in 55.33s
```

（改動前基準：29 passed；過程中曾短暫出現 2 failed——`test_b1_enemy_dead_ahead_same_altitude_is_near_neutral`、`test_s2_g_limit_scales_down_reinforcing_pull_near_hard_cap`——皆因測試自己的合成 obs 還停留在舊符號慣例，改成主機慣例後即通過，屬預期中的「測試也要跟著慣例翻轉」而非新 bug。）

`official/`、`AirCombat_Train_Test/` 全程未被讀寫，`tests/test_readonly.py`（sha256 全目錄比對）在同一輪 35 passed 內通過，證明零異動。

### 回歸數字對照表

`--init-dist` 本輪未指定，走新預設 `init_dist_random=True`（每回合從 3000/6000/9000 ft 隨機抽），與舊參考跑法（固定距離）不是同一分佈，僅供參考、非同條件比較；回合數也由舊的 10/13 改成本輪的 5，統計雜訊更大。

| 對戰 | 舊參考值 | 本輪實測（`--rounds 5 --seed 0`，preset 預設 `host_exe_0919`） |
|------|----------|----------------------------------------------------------------|
| bfm_v0 vs straight | 10/10 達成攻擊錐條件 | rounds=5, win_rate_a=1.00, kills=5, crashes=0, collisions=0, max_G_seen=4.39（5/5 皆以 kill 收場，T_att_a=3.00 全滿） |
| bfm_v0 vs safe_official_sac | 13/13 win，其中 2/13 達成攻擊錐條件；max\|G\|≤8.5；最低高度 583 m | rounds=5, win_rate_a=1.00, kills=0, crashes=0, collisions=0, max_G_seen=7.99（5/5 皆以 timeout 收場靠分數贏，5/5 回合 T_att_a>0 但都 <2 秒、未達成擊殺） |

未對 `bfm_v0` 做任何參數調整以美化上述數字——上表為修正 5 項慣例後的如實結果，未回頭調校行為邏輯。
