# 新版 HOST（2026-10-08）執行期對照（runtime parity）

> 2026-10-08 晚間開始。本文只記錄實際執行新版官方 HOST 量到的結果；靜態分析在 `docs/package-diff-2026-10-08.md`。
> 每一條結論標明證據類型：**實測**（新 HOST 的封包或 Record CSV）、**重播**（用本機 JSBSim 重跑 HOST 套用的指令，逐位元比對）、**靜態**（讀程式碼或檔案）、**推論**（還沒直接觀察到）。
> 原始證據都在 `runs/host-parity-2026-10-08/`，每個 run 一個子資料夾 `rNN-*`。重現步驟、各 run 的產生指令與分析指令，都寫在該資料夾的 `README.md`。
> 量測期間沒有改任何控制律、安全邏輯、G 符號處理、模型路徑、RL 權重，也沒有碰 V3。

## 0. 量測方法

- **新 HOST 的位置**：把 `official/package-2026-10-08/ai-pilot-materials-2026-10-08.zip` 內層 zip 的 `AirCombat_Train_Test/` 解到 repo 下的 `pkg1008/`（已加進 `.gitignore`；解壓腳本 `runs/host-parity-2026-10-08/extract_pkg1008.py`，逐檔 sha256 在 `extract_pkg1008.out.txt`）。舊套件 `official/ai-pilot-materials.zip` 與 `AirCombat_Train_Test/` 沒動。
- **量測用 client**：`runs/host-parity-2026-10-08/probe_client.py`（只用於量測，不是比賽程式）。協定與 `player/player_bfm.py` 相同（OBS 26 個 float64、CMD `<fffff10s`＋`PLAYER_CMD`），另外：
  - 收到的每個 OBS、送出的每個 CMD 都以原始位元組存檔（`*_obs.bin`、`*_cmd.bin`，格式與 `player_bfm.py --dump-raw` 相同，`tools/read_raw_dump.py` 可讀）。
  - `player_state` 可由參數與腳本控制（`--handshake normal|direct2|stay1|stay0`；`normal` 逐行照抄 `player_bfm.py` 的 0→1→2）。
  - 送出的 CMD 序號編碼在方向舵：`rudder = enc_base + (seq % 1000) × 2e-5`（幅度不到 0.02），所以從 HOST Record CSV 的 `player1_rudder_cmd` 能解出 HOST 該 tick 套用的是哪一包、哪一個程序送的。
  - 控制不讀 `obs[14]`：平飛段用 `arena.agents.straight.StraightAgent`（滾轉、俯仰、高度、校正空速回授），拉桿／推桿段只換升降舵。腳本先在 arena 的 JSBSim 預飛過（`preflight_scripts.py`，結果在 `preflight/`）。
- **HOST 操作**：`launch_host.py`（啟動並記錄實際執行的 exe 與雜湊）、`host_gui.py`（`PrintWindow` 截圖、依顏色找按鈕、`AttachThreadInput`＋全域游標點擊，照 `docs/e2e-official-host.md` §6.2 的作法）。
- **重播**：`replay_host.py` 用本機 JSBSim 1.3.1（`.venv` 的 pip 套件）照 HOST 的初始化方式建 Player1 的飛機，逐列套用 Record CSV 記錄的指令，再和 CSV 比對。

## 1. Phase 1：新 HOST 啟動

| 項目 | 值 | 證據 |
|---|---|---|
| 啟動的 exe | `pkg1008/AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/JSB_host_GUI_publish.exe`，19,065,344 B，sha256 `751a938b…2abae5`（與靜態分析記錄相同） | 實測，`r01-gsign/host_launch.json` |
| 實際執行的程序 | Nuitka 自解壓到 `%LOCALAPPDATA%\JSBsimHost_1_0_0_0\JSB_host_GUI_publish.exe` 再執行；啟動前那裡是**舊 HOST** 的內層 exe（21,222,400 B，sha256 `00d29bf4…2a44`，09-18），啟動後被換成新版（21,328,384 B，sha256 `2a3066ad74ef04389ff2200e1acf7a879404759a4a6672f8d33860e6190aca42`，mtime 10-08 19:13:31）。執行中的 PID 37388 的映像就是這個檔，綁 UDP `0.0.0.0:8099`、`0.0.0.0:8101` | 實測，`host_launch.json` 的 `before_launch`／`after_launch_6s` |
| 防火牆 | **沒有跳出同意框**。Windows 防火牆既有的允許規則是綁內層 exe 的路徑（`%LOCALAPPDATA%\jsbsimhost_1_0_0_0\jsb_host_gui_publish.exe`，兩條），新版解到同一路徑，所以沿用。沒有用程式改防火牆設定 | 實測（`Get-NetFirewallApplicationFilter`；`host_gui.py windows` 沒有任何安全性對話框） |
| `Setting.txt` | 套件原檔，未修改（874 B，sha256 `d643c849…14e1`）：P1 收 `0.0.0.0:8099`、送 `127.0.0.1:8199`；P2 `8101`／`8201`；監看 `127.0.0.1:8000`、`:8010`；`RUN_FPS: 60`；`ENABLE_REALTIME_ANALYSIS: 0`；`HOST2IG_TARGET_IP: 192.168.1.5`、`HOST2IG_TARGET_PORT: 8800` | 實測（`extract_pkg1008.out.txt`；`host_launch.json` 的 `setting_txt_sha256`） |
| 工作目錄 | 每個 run 的資料夾（`Popen(cwd=...)`）；Record CSV 與 `output_acmi/` 寫進工作目錄，`player2_runtime.log` 寫在 exe 所在目錄（與舊版相同），每次 run 完複製一份 | 實測 |
| GUI | 標題 `JSBsim HOST - Match Control`；INIT（金）→ 兩個「Host已收到PlayerN回傳初始化完成」轉綠、按鈕變 `P1/P2 READY ... GO` → START（綠）→ `RUNNING` → STOP（紅，視窗內約 (380,359)）→ `STOPPED`。多了「SOP 流程」「功能說明」兩顆按鈕與「倒數計時器」勾選框（預設勾選） | 實測，`r01-gsign/gui_*.png` |
| 本機網路 | 本機 IPv4 不在 `192.168.1.0/24`；依路由表，送往 `192.168.1.5` 的封包經預設閘道送出（本機位址不寫進 repo）。r01–r08、r10 用原始 `Setting.txt`，所以那幾次 HOST 都在往外送 IG 封包（內容見 §5.3） | 實測（`Get-NetIPAddress`、`Find-NetRoute`） |

時間（r01，2026-10-08）：19:13:31 啟動；19:13:53 INIT；19:14:10.9 START；19:14:53.3 STOP（計時器停在 04:17.16）。

## 2. Phase 2：G 欄（obs[14]）符號——已實測確認改變

r01（`runs/host-parity-2026-10-08/r01-gsign/`）：probe 用 `gsign` 腳本，`--handshake normal`（與 `player_bfm.py` 相同的握手）。HOST Record CSV 共 2,570 列，每一列都能用經緯度（float64 完全相等）對到 probe 收到的某個 OBS。

**A. 平飛約多少？約 −1。**（實測）

| 段落（START 後秒數） | HOST 套用的升降舵（CSV 平均） | 原始 obs[14] 平均 | 最小 | 最大 | 段落最後 1 秒平均 |
|---|---|---|---|---|---|
| INIT 待機封包（1,008 包完全相同） | — | −0.4638 | | | |
| 平飛 0–12 s | −0.048 | −1.0048 | −1.1313 | −0.2806 | **−1.0231** |
| 拉桿 12–14 s（指令 −0.35） | −0.347 | −2.8299 | **−3.5895** | −1.0132 | **−3.4114** |
| 改平 14–22 s | +0.046 | −0.3632 | −3.5949 | +0.9983 | −1.0736 |
| 推桿 22–23 s（指令 +0.10） | +0.098 | −0.4665 | −1.1065 | **+0.0433** | −0.4665 |
| 平飛 23–42.85 s | −0.043 | −1.0871 | −1.5257 | +0.0722 | **−0.9965** |

（逐 tick 對照：`r01-gsign/gsign_aligned.csv`；產生方式：`analyze_gsign.py r01-gsign`。拉桿段的 pitch rate 平均 +0.136 rad/s、機頭仰角到 +17.1°，確認是拉起；推桿段 pitch rate −0.075 rad/s。）

**B. 拉桿時變正還是變負？變得更負**（−1 → −3.4）；推桿卸載時往 0 與正值走（最大 +0.043）。（實測）

**C. 是否等於 JSBSim 原始 `accelerations/n-pilot-z-norm`？是，逐位元相等。**（重播）
- `replay_host.py r01-gsign`：照下列方式在本機建 Player1 的飛機，INIT 封包的每個欄位都逐位元重現；再逐列套用 CSV 記錄的四個指令，**2,570 列裡 13 個欄位（經緯度、高度、三軸姿態、三軸速度、三軸角速度、g）全部和 CSV 位元相同**（最大誤差 0.0），原始 `n-pilot-z-norm` 與 HOST 的 `player1_g_acc`（＝原始 obs[14]）2,570/2,570 列位元相同。結果：`r01-gsign/replay_out.txt`，逐列：`replay_new_vs_host.csv`。
- 重現 HOST 需要的初始化（同時就是執行期證據）：`ic/lat-gc-deg`、`ic/long-gc-deg`、`ic/h-sl-ft` **先**設，**再**設 `ic/vc-kts = 340`（官方 Python `jsbsimFdm.py:66-72` 是先設速度，那樣在 14,146 ft 只有約 230 kt CAS；HOST 實際是 339.91 kt CAS）；`ic/psi-true-deg = 232`、theta＝phi＝0；`run_ic()`；starter；收起落架五個屬性；refuel；**四個油箱在第一次 `run()` 之前就寫滿**（不寫的話開局 g 差 0.003）；`run()`；之後每一步先寫滿油箱再 `run()`。
  - **10-09 補記**：上面的 IC 順序（位置 → vc → psi、theta、phi）只在一部分開局逐位元成立；commit `8ea17ab` 版的 `arena/host_plant.py`（`HostPlant`）也用這個順序。HOST 的順序是 **vc 最後寫、psi 在 theta 和 phi 前面**：120 種寫入順序全部試過，27 個 INIT 封包的 P1 20 欄都逐位元相同的只有 8 種，每一種都符合這兩點；資料分不出 HOST 實際用的是這 8 種的哪一種。上面的順序只有 7/27（`runs/opening-parity-2026-10-09/step0/p2_placement_table.txt:94-106`，`docs/opening-parity-2026-10-09.md` §3）。所以「先設高度、再設 vc」是必要條件，但還不夠。
    - 本文件逐位元相同的重播（§2 C 的 r01、§4 的 r03、§5.1 與 §5.4 的 r10 try3）都在那 7 個裡面，結論不受影響。
    - r04 不在裡面。§4 記的 r04 重播誤差 ≤ 1.6e-12，推論就是這個順序造成的：新順序下 r04 的第一步已逐位元相同，全程重播沒有重跑。
    - `arena/host_plant.py` 已改成 lat、lon、h、psi、theta、phi、vc（vc 最後寫）；`replay_host.py` 不改。
- 對照組都對不上：每步不鎖油（只開局滿油）→ 高度最多差 0.26 ft；起落架放下 → 395 ft；舊飛機（預設 3,000 lb 油、起落架放下）→ 1,600 ft；START 與第 0 列之間多跑 1 步 → 不再逐位元相同。

**D. arena 目前給的是相反符號嗎？是。**（靜態＋預飛）`arena/sim.py:484` 無條件 `own_vals[14] = -own_vals[14]`。同一套物理下，arena 預飛（`preflight/preflight_gsign_seed*.csv`）平飛時 arena 的 obs[14] 約 +1.0、拉桿 −0.35 時約 +2.7～+3.3，原始值則是 −1.0、−2.7～−3.3。換句話說，對同一個飛行狀態，arena 給 agent 的值是新 HOST 給 player 的值的相反數。舊 HOST 是平飛約 +1、拉桿為正（`docs/host-scoring-reverse.md` 約 `:73-90`；舊 Record CSV 第一列 `player1_g_acc` = +0.4678），新 HOST 開局同類封包是 −0.4638。

**E. `player_bfm.py` 是否原樣轉交？是。**（靜態＋實測）靜態：`player/player_bfm.py:510` `struct.unpack("<26d", data)` → `:516` `np.array(values)` → `:570` `self.agent.act(obs)`，中間沒有任何符號處理。實測：r06 的 D、D2 兩個程序就是 `python -m player --agent straight --dump-raw ...`。它們收到的原始封包，obs[14] 與 HOST CSV 同一 tick 的 `player1_g_acc` 逐位元相等（1,177/1,177、921/921）。它們自己 CSV 的 obs14 欄（`player_bfm.py:399`，記的就是交給 agent 的 obs），與同一 tick 原始封包的 obs[14] 在 `%.9g` 精度下完全相同（1,162/1,162、978/978），平均 −0.914、−0.569（`r06-reconnect/player_obs14_check.txt`，`check_player_obs14.py`）。

其他 r01 量到的事實（實測）：
- 每列 Record CSV 的 18 個本機／對手機欄位與 probe 收到的 OBS 欄位逐位元相等；`obs[12]/1.68781` 與 `player1_ias_kts` 最多差 3.5e-5 kt（`obs[12]` 是校正空速）。
- **指令時序**：每一列 HOST 套用的指令，都是 probe 對前一個 OBS 的回覆（方向舵解碼，2,570/2,570 列 lag = 1）；重播也證實第 i 列的狀態就是套用第 i 列記錄的指令後跑一步的結果。
- **CSV `time` 欄**＝(列號＋2)/60，等於 JSBSim 的模擬時間（含初始化那一次 `run()`）；第 0 列（0.033 s）是 START 後的第一步。
- **60 Hz**：飛行期間 OBS 間隔平均 16.667 ms（中位數 16.655、p99 18.48、最大 25.99 ms），接收端每秒 59.998 個 tick；待機期間間隔平均 17.47 ms（57.24 Hz）。其他 run 相同：回合中 59.993–59.999/s，待機 56.6–57.4 Hz（`timing_table.txt`，`analyze_timing.py`）。
- **START 時分數歸零**：第一列 `player1_Score_FinalAdvantage` = 0.00161（＝第一格的 P_t）；舊 HOST 第一列是 439.97（待機累積）。
- **ΣP_t 是逐格直接加總**：r01 全程兩機的 TA 都 > 90°，攻擊項為 0，所以 `Score_PositionAdvantage` 就等於 `score_position_advantage_frame` 的累加（2,570 列最大差 0.0）。完整的計分欄位語意見 §5.2。
- Record CSV 65 欄（舊版 53 欄），每機多 6 欄：`score_attack_advantage_frame`、`score_position_advantage_frame`、`score_advantage_accumulator`、`score_angle_advantage_deg`、`score_g_overload_frames`、`score_shot_damage_received`。沒有 `raw_n_pilot_z_norm`、`g_load` 欄。

## 3. Phase 3：讀 obs[14]／G 的程式（靜態、唯讀）

符號確實變了（§2），所以照指示只做唯讀追蹤，**沒有改任何程式、沒有調增益**。方法：5 個唯讀追蹤（safety、BFM 控制、介面與計分、診斷與 RL、全 repo 掃描）加 4 個對抗式複核，全部只用 Read/Grep/Glob。結果共 137 處（含 tests、tools、RL）：54 處假設拉桿為正、60 處與符號無關、19 處只記錄、1 處不確定、3 處兩類兼具。複核結果：106 筆確認、4 筆更正（後果描述或分類細節）、0 筆推翻，另補進 9 處漏列。全表在 `runs/host-parity-2026-10-08/phase3_g_consumers.tsv`，每列有檔案:行號、分類、比賽日是否執行、在新 HOST 下的後果。

### 3.1 比賽日（V1_BASE_0929b）的資料流

`player_bfm.py:510` 解包 → `:516` `np.array`（不改值）→ `:570` `agent.act(obs)` → `BfmV1Agent.act`（`bfm_v1.py:1101-1102`）→ `SafetyWrapper.act`（`safety.py:84`；`nz = obs[14]` 在 `:90`）→ `_BfmV1Core.act`（`own_nz = obs[14]` 在 `bfm_v1.py:901`）。`SafetyConfig` 全用預設（`g_soft` 7.0、`g_hard` 8.5、地面改出目標 8.0、`floor_m` 600）。

### 3.2 依賴圖（比賽日會執行的部分）

| 使用點 | 位置 | 分類 | 在新 HOST（raw，拉桿為負）下的後果 |
|---|---|---|---|
| G 追蹤 P 迴路 | `bfm_v1.py:901` → `:1022` `clip(0.3·(nz − target), −1, 1)` | 假設拉桿為正 | 誤差變成 −(g＋target)，永遠是負的，形成正回授：g＋target ≥ 3.33 就飽和在 −1.0（全拉），只有 g ≤ 0 才會卸載 |
| G 目標與卸載設計 | `bfm_v1.py:980-995`、`:1018-1019`（target、近距軟化、roll gate）；`:651-667`（merge_lag「卸載到 1.5 G」） | 假設拉桿為正（衍生項，不直接讀 obs[14]） | 原本設計要卸載的情況（target → 0、merge_lag 1.5 G）都變成拉桿 |
| g_loop_v3 | `bfm_v1.py:520-529` | 與符號無關 | 本身沒錯，但輸入來自 `:1022`，救不回負回授 |
| 高度守衛 | `bfm_v1.py:1042-1051` | 與符號無關（不讀 obs[14]） | 照常運作；本身沒有 G 上限 |
| merge_break 開迴路拉桿 | `bfm_v1.py:741-753` | 與符號無關 | 指令不變，但下游的 8.5 G 上限失效 |
| G 限制器 | `safety.py:90` → `:125-129` `would_increase = pull_cmd·nz > 0` | 假設拉桿為正 | **方向反了**：拉桿時乘積 < 0，不縮放，過 G 的拉桿照放行；推桿時乘積 > 0，推桿反而被縮小（\|nz\| ≥ 8.5 時歸零），卸載被擋 |
| 限制器觸發與計數 | `safety.py:116`、`:128` | 與符號無關（abs） | 計數與 `safety:g_limit` 標籤照常出現，看不出限制器已經反向 |
| 地面改出 | `safety.py:112` `clip(0.6·(nz − 8), −1, 0)` | 假設拉桿為正 | 輸出永遠 −1.0：仍會全拉改出，但不再調節到 8 G；`:113` 直接 return，跳過 G 限制器 |
| mode 標籤 | `mode_label.py:44-48` | 只記錄 | 同上，只寫進 CSV |
| client CSV | `player_bfm.py:399` | 只記錄 | obs14 是 raw 符號（平飛約 −1），與 arena CSV 的 `a_own_g_acc` 相反 |
| 入口 | `player_bfm.py:510/516/570` | 與符號無關（原樣轉交） | 邊界上沒有任何正規化 |

### 3.3 退路、非比賽日與測試

- SOP 退回順序是 V1_BASE_0929b → `bfm_v0` → `straight`（`docs/finals-day-sop.md:179-188`）。`bfm_v0` 的 P 迴路（`bfm_v0.py:489`）和它包的 SafetyWrapper（`:520`）同樣反向；`straight` 不讀 obs[14]、也沒有 SafetyWrapper，不受影響。
- 沒有啟用、但可以用 spec 覆寫打開的：fine_pi／fine_pd（`bfm_v1.py:869`、`:889`）、`targets.py:190`、`rl_*` 的 `features.py`（obs[14] 是策略輸入，SAC 權重是用舊符號訓練的）。
- arena 內部一切照舊：`arena/sim.py:484` 把 raw 取負後才交給 agent；referee 用 `abs(state.g)`（`referee.py:196-201`），g 取自 raw 值（`sim.py:517`）；tools 讀的 arena CSV 也是舊符號。
- 現有測試和賽前檢查都抓不到這個問題：沒有任何測試用負的 obs[14] 去驅動 SafetyWrapper 或 bfm_v1；`tools/mock_host.py:76` 送 +1.0±0.05；`tools/preflight.py:397` 用 +1.0。

### 3.4 和實測的關聯（推論）

- §5.4 實測到新 HOST 在拉桿 raw ≤ −9 時就計過 G、每秒扣 100，所以 `safety.py:126` 反向放行過 G 拉桿，比賽中會直接扣分。
- 不過滿油的飛機要拉到 9 G，大約要 650 kt 以上（r10 第一個過 G 的 tick 在 671.5 kt；arena 預飛時 600–650 kt 全拉只到 −8.3～−8.8 G）。在一般 BFM 速度下，主要影響應該是 `:1022` 的正回授造成一直全拉、掉速，而不是過 G。V1_BASE_0929b 在新 HOST 上實際會怎麼飛**沒有實測**：本次照指示沒有改控制器，也沒有拿它上新 HOST 飛。

## 4. Phase 4：HOST 的 state 0/1/2 與重連（實測）

r02–r06。方向舵編碼可以從 Record CSV 判斷每個 tick 套用的是哪個程序的哪一包（`analyze_states.py`，`rNN/states_timeline.txt`）。注意：`player_bfm.py --agent straight` 送的方向舵剛好是 0.0，會被解碼成 A 的第 500 包；判讀 D、D2 時以 `HOST_p1_state` 與 `obs_receiver` 兩欄為準。

| 問題 | 答案 | 證據 |
|---|---|---|
| 1. INIT 階段接受哪些 state？ | HOST 畫面上 P1 的 READY 只有在收到 state=2 之後才亮：r05（第一包就送 2）和 r02（照 player_bfm 0→1→2）都亮了；r03（只送 0）、r04（只送 1）在 INIT 後 4 s 都沒亮。P1 沒 READY 也能按 START，回合照跑（r03、r04 各 624 列）。CSV 的 `player1_state` 就是 HOST 收到的那一包的 state | `driver.log` 的 `STATUS after_init*`、`gui/` 截圖、`states_timeline.txt` |
| 2. START 之後 state≠2 會被忽略嗎？ | **不會**。r02 送 state=1（副翼 +0.1）的 120 tick 與 state=0（副翼 −0.1）的 120 tick 都被套用：滾轉從 +0.04° 到 +35.90°、從 −0.03° 到 −35.00°。r03（全程 0）、r04（全程 1）每一 tick 都被套用，重播結果 r03 逐位元相同、r04 誤差 ≤ 1.6e-12 | `r02-statesw/states_timeline.txt`；`r03`、`r04` 的 `replay_out.txt` |
| 3. 重連後第一包可以直接是 2 嗎？ | 可以。C（direct2）第一包就是 2；B 和 player_bfm 的 D、D2 前 60 包是 1。三者的第一包都在下一個 tick 就被套用，不需要先經過 state=1 | `r06-reconnect/states_timeline.txt` |
| 4. 現行 player_bfm 實際被拒的窗口 | **0 tick**：它的 state=1 指令照樣被套用。真正的空窗是程序重啟本身，本次（砍掉後停 2 s 再啟動）是 127–130 tick | `r06-reconnect/reconnect_gaps.txt` |
| 5. 空窗期間 HOST 套用什麼？ | 一直沿用最後收到的那一包：A 死後副翼 0.04 被沿用 128 tick，滾轉從 48.8° 繼續滾到 84.1°。CSV 的 `player1_state` 從沒有新 CMD 的第一個 tick 起就記 0。player_bfm（D）自己也停過一次 10 tick（80.350–80.500 s）沒送 CMD，HOST 一樣沿用上一包、state 記 0 | 同上 |
| 6. 和 Q26 一致嗎？ | **不一致**。主辦 10-06 對 Q26 的答覆是「回合開始後只採用 state=2 的 CMD」（`docs/arena-spec.md:122`、`:139`），這個 build 不是這樣做的。Q28（重連可以直接送 2，`:141`）則一致 | 上列各項 |

推論（沒有直接觀察到）：決賽用的 HOST 可能是另一個 build，或由裁判程序執行 Q26，所以不能把「state≠2 也會被套用」當成可以依賴的行為。

（2026-10-10 主辦答：這一版是測試版，尚未加入限制；正式比賽版只接受 `player_state = 2` 的 CMD。第 6 列的不一致與上面的推論由此有了答案，見 `docs/arena-spec.md` Q29。）

## 5. Phase 5：其他執行期項目

### 5.1 總表

| 項目 | 結果 | 證據 | 類型 |
|---|---|---|---|
| 燃油與全滿鎖定 | 開局四個油箱已滿（在第一次 `run()` 之前寫入），之後每一步 `run()` 前再寫滿 | 重播：r01、r03、r10 逐位元相同；不鎖油的變體在 r01、r09、r10 分別差 0.26、0.03、0.11 ft | 重播 |
| 起落架 | 收起（五個屬性 = 0，在第一次 `run()` 之前寫入） | 起落架放下的變體在 r01、r09 分別差 395、136 ft | 重播 |
| 初始距離 | 3000／6000／9000 ft 三選一；以 WGS84 橢球計算的距離誤差 ≤ 0.17 ft；23 次 INIT 分別出現 11／5／7 次 | `geometry_table.txt` | 實測 |
| 初始高度 | 兩機同高、整數 ft；觀察到的範圍是 10,659–19,372 ft | 同上 | 實測 |
| 初始航向與相對位置 | 航向是整數度；兩機航向相反；P2 一律在 P1 的**左側**正橫（相對方位 −90.1°～−90.6°）（Q30 補註，使用者 10-12 轉貼：主辦說固定初始位置是為了方便分析；正式比賽敵機隨機出現在左側或右側，見 `docs/arena-spec.md` Q30。9 月舊版 HOST 的 5 個 session 也都是左側（`docs/arena-spec.md` Q30 (1) 第 2 點）。）；P1 的初始經緯度每次都相同（25.32828342360086, 121.21690255898146，由重播反解） | 同上；`replay_out.txt` | 實測＋重播 |
| 初始速度 | 兩機 CAS 339.91–339.93 kt（TAS 隨高度在 393.9–446.2 kt）；HOST 先設高度、再設 `ic/vc-kts = 340`（**10-09 補記**：HOST 是 vc 最後寫、psi 在 theta 和 phi 前面，符合這兩點的 8 種順序都能逐位元重現 27 個 INIT 封包的 P1 20 欄，資料分不出是哪一種；`arena/host_plant.py` 採 lat、lon、h、psi、theta、phi、vc。「先設高度、再設 vc」是必要條件，但還不夠。見 §2 C 的補記、`docs/opening-parity-2026-10-09.md` §3、`runs/opening-parity-2026-10-09/step0/p2_placement_table.txt:94-106`） | 同上；§2 C | 實測＋重播 |
| 60 Hz | 回合中每秒 59.993–59.999 tick，待機 56.6–57.4 Hz；CSV 的 `time` 等於 (列號＋2)/60（誤差 ≤ 3.3e-4 s） | `timing_table.txt` | 實測 |
| obs 語意 | obs[0..11]、[14]、[20..25] 與 CSV 對應欄位逐位元相等；obs[12] 是 CAS（ft/s）；obs[14] 是 raw `n-pilot-z-norm` | `r01-gsign/gsign_analysis.txt` | 實測 |
| 指令時序 | 第 i 列套用的是 client 對第 i−1 個 OBS 的回覆（lag 1）；沒有新指令就沿用上一包 | 同上；§4 | 實測 |
| START | Record CSV 第一列就是 START 後的第一步；P1 沒 READY 也能 START | §2、§4 | 實測 |
| 待機期間的分數在 START 時歸零 | 是（第一列等於第一格的 P_t） | §2 | 實測 |
| 計分欄位語意、ΣP_t | 見 §5.2；ΣP_t 是逐格直接加總 | `scoring_analysis.txt` | 實測 |
| kill 分數、T_kill 的起算點 | 10-08 未測：本次沒有任何一個 tick 進入攻擊錐（`score_shot_damage_received` 全部為 0）。**10-09 已用正式 player 路徑量到**：S_kill 寫在 `Score_Kills`（kill 列），不在 FinalAdvantage；T_kill＝(K＋1)/60，沒有量化（前提是每場用同一種步長），與 arena 相同（四場 P1 kill；§9） | `runs/host-kill-2026-10-09/` | 實測（10-09） |
| 過 G 的時機與判定值 | 見 §5.4 | `r10-overg/overg_analysis.txt` | 實測 |
| 墜毀 | 見 §5.5 | `r08-crash/crash_summary.txt` | 實測 |
| 相撞、同時擊落 | **未測**：需要兩機互相配合，內建 Player2 是隨機轉向的 PID，沒辦法安排 | — | 未測 |
| HOST CSV 與 arena 的對照 | 見 §5.6 | — | 實測＋靜態 |
| IG 輸出（192.168.1.5:8800） | 見 §5.3 | `r09-ig/ig_analysis.txt` | 實測 |

### 5.2 計分欄位（新 HOST，每架飛機各一組）

- `score_attack_advantage_frame` = n90(TA)·DF；`score_position_advantage_frame` = n90(AA)·DF。其中 n90(x) = (90 − |x|)/90（|x| < 90 時），否則為 0。**AA 用的是對手的姿態（機頭方向）**，不是速度向量。DF 是 R19 的階梯表，實測到三段：914–1,497 m 為 1.0、1,500–2,999 m 為 0.5、≥ 3,000 m 為 0.1。< 500 m（1.2）與 < 150 m（0.1）這兩段本次沒遇到。
- 誤差：20 個 CSV（r01–r06、r07 的 12 次、r08、r09；共 18,360 tick，兩機合計 36,720 筆）中：
  - 攻擊項最大誤差 1.0e-5。只有 r06 的 P2 有非零值（1,643 列）；其餘各 run 雙方的 TA 都 > 90°。
  - 位置項最大誤差：P1 2.7e-5、P2 5.6e-9。
  - 改用分母 180，誤差變成 0.05（攻擊項）與 0.50（位置項）；位置項改用速度向量，誤差是 0.031／0.048。
  - r10 單獨驗證結果相同（`r10-overg/scoring_r10.txt`）。
- `Score_AttackAdvantage` 等於攻擊項的累計，`Score_PositionAdvantage` 等於位置項的累計，誤差都是 0。這兩欄現在是**累計值**；舊 HOST 這兩欄是當格的值。
- `score_advantage_accumulator` 等於兩項合計的累計（誤差 ≤ 1.5e-12）。
- `Score_FinalAdvantage` = accumulator − 100 × `Score_GForceOverload`（§5.4）。本次沒有 kill，所以 kill 項沒有驗證到。10-09 有 kill 的四場補上：每個錐內 tick 另加 10000/60，S_kill 不進這欄，而是寫在 `Score_Kills`（§9.3 第 1、2 點）。
- `score_angle_advantage_deg` = 180° − 本機 TA，也就是對手看本機的 AA（P1 誤差 1.5e-6°、P2 0.024°），不參與計分。
- 與 arena 一致：`angle_norm_denom_deg=90`（`arena/config.py:149`）、`p_tick_mode="raw_sum"`（`:170`）、`aa_reference="attitude"`（`:176`）。

### 5.3 IG 輸出（r09；HOST 用 `pkg1008-ig/`，IG 目標改成 127.0.0.1:8800）

- **送什麼**：每個 tick 送一包 96 B 的 `<12d`，依序是 P1 的 lat、lon、alt_ft、roll、pitch、yaw（角度單位為 deg），接著是 P2 的同樣六項。內容與同一 tick 的 CSV 欄位逐位元相等（1,225/1,225 列，每列剛好一包）。
- **什麼時候送**：
  - 從 INIT 開始送；啟動後、INIT 之前沒有。
  - 待機期間也送，243 包內容完全相同（就是待機狀態）。
  - 回合中每個 tick 一包；STOP 之後就沒有了。
  - 和送給 P1 的 OBS 在同一個 tick 送出：收到的時間差中位數 0 ms，有 193 次 IG 先到（最多早 6.7 ms），從來沒有比 OBS 晚到。
  - 待機和回合中的送包頻率都和 OBS 相同。
- **對模擬與裁判的影響：沒有觀察到。**
  - r09（IG 送到本機、有程式在收）的重播精度與其他 run 相同：位置誤差 0、姿態 ≤ 7.9e-13。計分公式一樣成立。回合 tick 速率 59.999/s，與其他 run 相同。
  - r09 的間隔 p99 是 21.4 ms，其他 run 是 17.9–18.5 ms。只量了一次，無法判斷是不是 IG 造成的。
  - r01–r08、r10 用原始設定（送往 192.168.1.5，本機不在該網段），HOST 照常運作。
- 改 `Setting.txt` 的 IP 會生效（r09）。沒找到可以關閉 IG 輸出的設定。依照指示，本次沒有針對 IG 輸出寫任何程式。

### 5.4 過 G（r10）

- 先反覆 INIT，直到抽到 17,544 ft（前兩次抽到 13,303、10,659 ft，只做 START 1 s／STOP 就放棄）。接著 −60° 俯衝到 660 kt 後全拉 4 s。raw g 最低到 −10.04，有 181 個 tick ≤ −9。第一個過 G 的 tick 在 671.5 kt、7,250 ft；整段最大 CAS 686.9 kt，最低高度 4,775 ft。
- `score_g_overload_frames` 正好在這 181 個 tick 各加 1：同一個 tick 生效，沒有延遲、沒有遲滯，也沒有最短持續時間的限制。改用 `g ≥ +9` 當條件，一個 tick 都解釋不了。`Score_GForceOverload` = frames/60（單位是秒）。`Score_FinalAdvantage` − accumulator = −100 × `Score_GForceOverload` = −301.667，所以 W_G = 每秒 100。
- 過 G 不扣 HP，也不影響勝負（HP 維持 180，`whoiswinner` 為 0）。
- **結論**：HOST 送出的 obs[14] 是 raw（拉桿為負），但裁判是在**拉桿方向**判過 G，效果等同 |g| > 9 或 −raw > 9。推桿要到 +9 G 物理上做不到，所以無法區分這兩種寫法。這與主辦答覆一致（`docs/arena-spec.md:124`：以絕對值判定，±9 G 都計）。
- 滿油飛機能拉出多少 G：r08 全程最大 7.70 G（580.8 kt、5,408 ft）；r10 要到 671.5 kt 才第一次過 9 G；arena 預飛 600–650 kt 全拉只到 −8.3～−8.8 G（`preflight/preflight_overg_hi_summary.txt`）。
- r10 的重播也逐位元相同：1,719/1,719 列、所有欄位誤差 0（`r10-overg/replay_out.txt`）。

### 5.5 墜毀（r08）

- 回合在 P1 **第一個低於 50 m 的 tick** 結束（49.96 m；前一個 tick 是 52.51 m）。該 tick P1 的 RemainingHP 從 180 變 0、`whoiswinner` 變 2，HOST 自動停止。
- 兩機的 FinalAdvantage 都沒有因墜毀而另外加減；P2 的 Kills 仍是 0。
- ACMI（Tacview 檔）裡沒有事件行。內建 Player2 的 log 記了 `[P2] Stopping: Host state changed to STOPPED` 與 `[P2] Process exited with code 1`。arena 的墜毀門檻也是 50 m（`referee.py:223-224`、`config.py:126`）。

### 5.6 新 HOST 與 arena 的差異

| 項目 | 新 HOST（實測） | arena 現況（靜態） |
|---|---|---|
| obs[14] 符號 | raw：平飛 −1，拉桿更負 | 取負：平飛 +1，拉桿為正（`sim.py:484`） |
| P2 的初始位置 | 在 P1 的**左側**正橫 | `beam_passing` 把 B 放在 A 的**右側**正橫（`sim.py:403-406`，方位 main+90）（Q30 補註：這一列不再是要消除的差異，正式比賽左右都會出現。`sim.py:403-406` 是 commit `6766f75` 之前的行號；`beam_passing` 現在在 `arena/sim.py:461-466`，`:402` 是 `host_1008` 的左側放置。） |
| 初始位置的算法 | 以橢球計算的距離剛好是 3000/6000/9000 ft | 等距圓柱近似（R = 6378137 m，`geometry.py:164-186`）：在這個緯度，南北向實際距離少 0.49%、東西向多 0.06%（用 WGS84 的子午圈與卯酉圈曲率半徑計算） |
| 初始速度 | 先設高度、再設 vc 340 → CAS 339.91–339.93 kt（**10-09 補記**：vc 最後寫，見 §2 C 的補記） | 用官方 `Fdm`（先設速度）加上校正過的 `fdm_ic_v`，誤差 < 0.07 m/s（`sim.py:191-211`） |
| 收輪、加油的時機 | 第一次 `run()` 之前就已收輪、滿油 | 官方 `Fdm` 建構時就跑了第一次 `run()`（舊套件 `jsbsimFdm.py:93`），arena 在那之後才收輪（`sim.py:450-452`）；油在每次 step 前寫滿（`:466-469`）。所以開局第一步和 HOST 不同（重播：開局不寫油時 g 差 0.003） |
| 計分公式、過 G、墜毀門檻 | §5.2、§5.4、§5.5 | 一致 |
| Player2 | 內建「Random level-flight PID controller (SAC disabled)」，每次的轉向模式是隨機的（r01 左轉、r02 右轉加左轉、r08 左轉……，見各 run 的 `player2_runtime.log`） | arena 的對手池 |

## 6. Phase 6：官方訓練套件的改變（只記錄，不處理）

- 新套件的模型是 `model/jsbsim_sac_140800000_steps.zip`（3,266,866 B，sha256 `d0a16a51de6deeffddb37e6d852f823cc3ef911991f5d572add671fece3e2b88`，`extract_pkg1008.out.txt:38`），新的 `player1_Loadmodel.py:51` 指向它。舊模型 `jsbsim_sac_314400000_steps.zip` 不在新套件裡。
- `arena/paths.py:14` 仍指向舊工作副本 `AirCombat_Train_Test/model/jsbsim_sac_314400000_steps.zip`。這個檔還在，所以 arena 的 official_sac 對手照常載入舊模型。
- 依照指示：沒有改 `arena/paths.py`，沒有匯入或追蹤新模型，沒有重訓或替換任何權重，也沒有碰 V3。要不要匯入、評估新模型，留到 §7 第 (7) 項決定。

## 7. Phase 7：決策關卡（只有建議，都還沒實作）

> 10-08 晚：使用者已定案，實作紀錄在 §8。本節保留決策當時的原文。

### 7.1 執行期實測確認的

1. 新 HOST 的 obs[14] 是 JSBSim raw `n-pilot-z-norm`：平飛約 −1，拉桿更負，與本機 JSBSim 逐位元相等。舊 HOST 平飛是 +1。`player_bfm.py` 原樣轉交給 agent。
2. 新 HOST 的物理可以用本機 JSBSim 1.3.1 逐位元重現：滿油並每步鎖油、收輪、先設高度再設速度。
3. 過 G 是在拉桿方向（raw ≤ −9）逐 tick 計入，每秒扣 100，同一個 tick 生效。
4. 計分：分母 90、AA 用對手姿態、DF 階梯表、ΣP_t 逐格加總；攻擊項和位置項分欄累計；START 時歸零。
5. 這個 build 在 START 之後也套用 state 0/1 的指令；沒有新指令時沿用上一包；重連的第一包（state 1 或 2）在下一個 tick 就生效。這與 Q26 的答覆不一致。
6. 墜毀：第一個低於 50 m 的 tick 結束回合，HP 歸 0，對方勝，不另外扣分。
7. 初始條件：同高；距離 3000/6000/9000 ft；航向相反；P2 在左側正橫；CAS 340 kt。
8. IG 輸出：每個 tick 一包 `<12d`（兩機的位置與姿態），從 INIT 開始送，沒有觀察到對模擬或裁判的影響。

### 7.2 靜態分析確認的

1. 比賽日會用到、而且假設拉桿為正的地方共三處，在新 HOST 下全部反向：`bfm_v1.py:1022`（G 迴路變正回授）、`safety.py:126`（限制器放行過 G、擋住卸載）、`safety.py:112`（地面改出失去 8 G 調節）。退路的 `bfm_v0` 也一樣反向；`straight` 不受影響。
2. arena 內部是一致的（`sim.py:484` 取負後交給 agent），所以 arena 的評估與測試都看不出問題；`mock_host.py` 與 `tools/preflight.py` 也還是送舊符號。
3. 新官方模型和路徑的變更（§6）。

### 7.3 推論（還沒直接觀察到）

1. V1_BASE_0929b 若不處理就上新 HOST，G 迴路會一直全拉、掉速，追擊品質會大幅下降。過 G 只有在 650 kt 以上才會發生。
2. 決賽的 HOST 或裁判程序可能會執行 Q26，與這個 build 不同。
3. IG 輸出可能讓送包的 p99 抖動略增，但只量了一次，無法確認。

### 7.4 建議（都還沒實作，等使用者決定）

1. **G 符號在哪裡正規化**：建議在**介面邊界只做一次**，也就是 `player_bfm.py` 的 `:516` 到 `:570` 之間，把交給 agent 的那一份 obs 的 index 14 取負。`--dump-raw` 和 CSV 則保留線上原值（或另外加一欄記錄轉換後的值）。這一處就能同時涵蓋 V1、`bfm_v0` 退路與 SafetyWrapper。同時加上：
   - 用負的 obs[14] 驅動的測試（agent 收到的應該是拉桿為正）。
   - 開局的合理性檢查：開門後平飛時轉換後的值應約為 +1，不符就在 log 警告。不建議自動判斷符號。
2. **arena 要不要改**：給 agent 的 obs **不要改**，保留 `sim.py:484`，arena 繼續作為內部的標準慣例。但 arena 對外的介面應該改成送 HOST 的格式：`udp_bridge.py:68` 往外送的 obs 和 `tools/mock_host.py:76` 送的 nz，都應改送 raw（平飛 −1）。否則在 player 加上邊界正規化之後，本機用 mock_host 或 udp_bridge 測 player 時會被反兩次。另外 `sim.py:477-483`、`directions.py:47-62` 等註解要改成「這是內部標準慣例，HOST 送的是 raw」。初始化細節（收輪、加油時機，P2 在左側，橢球距離）列為之後的 parity 調整候選，不急。（Q30 補註：P2 在左側不再列為 parity 調整候選；正式比賽左右隨機。）
3. **player／協定轉接層要不要正規化**：要，就是第 1 點，只在一個地方做，而且有測試覆蓋。
4. **safety 與控制器要不要保留拉桿為正的慣例**：**保留**。有 54 處以上（含測試與 RL 權重）假設拉桿為正；全部改寫範圍大、風險高，而且 arena 的評估結果都是建立在這個慣例上。過 G 的判定本來就看絕對值，不受影響。
5. **重連邏輯要不要改**：這個 build 下現行 player_bfm 的被拒窗口是 0。但 Q26 是主辦明講的規則，而 Q28 允許第一包直接送 2。建議照 10-06 的定案，加一個明確的重連模式（例如 `--resume`，第一包就送 2）；正常開局維持 0→1→2。這在本 build 沒有代價，在執行 Q26 的環境下可以省掉約 1 秒。
6. **mock_host 要不要加「START 後只收 state==2」的嚴格模式**：可以加成**選用**模式，用來測 client 在 Q26 規則下的行為。預設行為應該照本次實測：任何 state 都套用、沒有新指令就沿用上一包、state 欄記 0。比這更優先的是讓 mock_host 改送 raw 的 obs[14]（第 2 點）。
7. **新官方 SAC 模型**：維持現狀，只記錄。它只是陪練對手，不是決賽對手；要不要把它加進對手池並評估，等第 1–4 點做完、arena 的初始化對齊之後再決定。

**對指定問題的回答**（「協定或 JSBSim 特有的符號慣例，是否應該只在介面邊界正規化一次，而內部所有控制與安全程式保持同一個標準慣例？」）：**實測與靜態證據都支持「是」**。

- HOST 送的是 raw，但它自己的裁判是用 G 的大小、在拉桿方向判過 G。
- 我方內部從 arena、控制器、安全層、測試到 RL 權重，全部建立在拉桿為正的慣例上。
- 比賽日只有一個入口（`player_bfm.py:516→570`）。在這裡轉一次就能涵蓋主程式與退路，而 arena 與既有評估都不必重做。

### 7.5 需要使用者決定的事

1. 上面第 1–7 點，哪些照做、順序如何。
2. **kill 分數與 T_kill 起算點還沒量到**，可選：
   - (a) 只在量測 harness 裡加符號轉接，用 V1_BASE_0929b 上新 HOST 打出 kill（不動正式程式）；
   - (b) 用新官方 SAC 當 Player1 試試看；
   - (c) 等第 1 點修完，用正式程式量。
3. Q26 與實測不一致：要不要向主辦確認決賽的 HOST 是否執行 Q26（可以代擬 LINE 問題）。
   （2026-10-10 主辦答：測試版尚未加入限制，正式比賽版只接受 state=2；見 `docs/arena-spec.md` Q29。）

## 8. 使用者定案與實作（10-08 晚）

### 8.0 定案

使用者對 §7.5 的定案（轉貼的定案文）：

- 第 1–4 點現在做，算同一個「HOST 相容修正」（§8.1）。
- 第 6 點（mock_host 嚴格模式）接著做，預設不嚴格、照 10/08 實測。
- 第 5 點（`--resume`）要做，獨立 commit。
- 第 7 點只記錄。
- kill 分數與 T_kill 選 (c)：修正完成、回歸全過之後，用正式 player 路徑量。
- Q26 與實測不一致：由使用者向主辦確認。
  （2026-10-10 主辦答：測試版尚未加入限制，正式比賽版只接受 state=2；見 `docs/arena-spec.md` Q29。）
- 相撞與同時擊落不硬測：runtime 尚未建立可控重現條件；static diff 已確認新增 event handling，待有合適 controlled setup 再驗。

架構原則：HOST 特有的語意不得滲進控制器。新版 HOST 的原值只在協定轉接層轉換一次；轉換之後，BFM、Safety、退路與測試全部維持「拉桿為正」。

### 8.1 G 符號介面修正（第 1–4 點）

**改了什麼**

- 新增 `arena/host_obs.py`：
  - `host_obs_to_agent_obs`：HOST → agent，回傳 obs[14] 取負後的複本。
  - `agent_obs_to_host_obs`：反函式。
  - 兩種慣例只在這裡轉換。
- `player/player_bfm.py`：
  - 每個封包先算出 `agent_obs`；agent 的 `reset()`（InitInfo）與 `act()` 只拿 `agent_obs`。
  - CSV、`--dump-raw`、握手、開賽閘門、斷線 hold 列，仍用 HOST 原值。
  - 每次 agent 重置時印一行 `[GSIGN]`，原值與轉換後的值都印；轉換後不是正的，再印一行 `[WARN]`。只記錄，不自動判斷或修正符號。
  - 開局檢查不用「約等於 1」：新版 HOST 開局 2 秒內的原值在 −0.89～−0.28，INIT 約 −0.46（21 份 HOST CSV）。
- `arena/agents/udp_bridge.py`：送出前先轉成 HOST 格式，和新版 HOST 一樣送原值。
- `tools/mock_host.py`：G 值改送原值，平飛約 −1。
- 只改註解：`arena/sim.py` 的 `icd_obs`、`arena/agents/directions.py`。內容是「arena 給 agent 的是內部標準慣例，新版 HOST 送原值」。
- `docs/player-client.md` 新增第 6 節：現場怎麼看 `[GSIGN]` 與 `[WARN]`。
- **沒有改**：
  - `bfm_v1.py`、`bfm_v0.py`、`safety.py`、`targets.py` 一行都沒動；`sim.py` 只改了註解，程式碼沒動。
  - 模型路徑、RL 權重沒動。
  - 既有測試沒動。

`safety.py` 註解裡的「host ICD convention」，現在指的是內部標準慣例，也就是舊版 HOST 的慣例。這個檔照指示一行都沒動。

**測試**：`tests/test_host_gsign.py`，共 23 個。

- 介面函式：
  - raw −1.0 → +1.0；−3.4 → +3.4；−9.5 → +9.5；+0.25 → −0.25。
  - 其他 25 個值逐位元不變；輸入沒被改；反函式還原回原封包。
- player：
  - agent 收到的是 +1.0 與 +3.4。
  - CSV 的 `obs14` 是 `-1`、`-3.4`，hold 列也是 −3.4。
  - `--dump-raw` 記下的資料，與送進來的封包逐位元相同。
- `[GSIGN]` 記錄：
  - raw −0.46：印 +0.460，沒有警告。
  - raw +0.46（舊慣例的 HOST）：印 −0.460，並且警告。
- SafetyWrapper 經過 player：

  | HOST 原值 | 內層指令 | 結果 |
  |---|---|---|
  | −9.0 | 全拉 | 縮到 0 |
  | −7.5 | 全拉 | 縮小 |
  | −7.5 | 推桿 +0.5 | 不受限 |
  | −3.4 | 全拉 | 不受限 |

- 假 HOST：
  - mock_host 的 G 落在 −1.06～−0.94。
  - udp_bridge 送出 −3.4（arena 給的是 +3.4），輸入沒被改。
  - arena → bridge → player → agent 跑一圈，agent 看到的值與 arena 給的逐位元相同。這是防止只改一邊、造成反兩次。
- 控制器回歸，對照改碼前錄的基準 `tests/data/gsign_controller_golden.json`（HEAD `2fb8b33` 時產生）：
  - 輸入是 600 tick 的 arena 序列，加上 7 個 G 值。
  - V1_BASE_0929b、bfm_v0、straight 吃同樣的標準慣例 obs，動作與改碼前逐位元相同。
  - 同一批 obs 改成 HOST 格式、經 player 送進去，動作也逐位元相同。
  - straight 的動作與 G 無關。
  - arena 自己的閉迴路（600 tick）sha256 `e02be6e4…` 不變。

**結果**

- 改碼前先跑新測試：15 個失敗、8 個通過，失敗原因都在預期內。
  - 其中 SafetyWrapper 經 player 那組，在執行期重現了 §3 讀碼推論的反向：raw −9.0 的全拉原樣放行（−1.0），raw −7.5 的卸載推桿 +0.5 反而被縮成 0.333。
- 改碼後新測試 23 個全過；基準 `--check` 四部分都與改碼前逐位元相同。
- 全套測試：976 個全過，含新增的 23 個；沒有失敗、沒有跳過。用 `tools/safe_run.py --mem-gb 8 --job-mem-gb 12 --timeout 900` 包著跑，耗時 4 分 4 秒，單一程序峰值 4.79 GB。
- 證據在 `runs/host-gsign-patch-2026-10-08/`。

commit `5a7ee69`（已 push）。

### 8.2 mock_host 的 player_state 嚴格模式（第 6 點）

**改了什麼**（只有 `tools/mock_host.py`）：

- 新增選用旗標 `--strict-player-state`，照主辦 Q26 答覆的文字：回合 START 之後，state≠2 的 CMD 不採用，沿用上一筆採用的 CMD。
- 預設不嚴格，照 10/08 實測：任何 state 都採用。
- mock 不飛，只計數。`[SUMMARY]` 新增四行：`player-state mode`、`CMD after START`、`CMD ignored after START`（按 state 分開）、`last applied CMD`。
- START 的定義：mock 的 `--hold-init-s` 靜止期結束（`--hold-init-s 0` 時一開始就是 START）。回合送完（STOP）就歸零。
- 判斷寫成獨立函式 `cmd_applied(state, started, strict)`。

**測試**：`tests/test_mock_host_player_state.py`，11 個。

- 判斷函式的真值表。
- 在程序內對 `recv_loop` 送真的 UDP CMD：
  - START 前送 state 0、1、2；START 後送 1、0、2、2、1。
  - 嚴格模式：拒 3 筆（state 0 一筆、state 1 兩筆），最後採用的是 START 後第 4 筆（整體第 7 筆）的 state 2。
  - 預設模式：0 筆被拒，最後採用的是最後一筆 state 1。
- 子程序端到端：嚴格模式、立即 START，配一個正常啟動的 player。被拒的至少 50 筆、全都不是 state 2，握手到 2 之後的指令都被採用。

**實際計數**（`runs/mock-strict-2026-10-08/demo_summary.txt`，player 用 `--agent straight`，mock 每次跑 4 秒）：

| 設定 | START 後的 CMD | 被拒 |
|---|---|---|
| 嚴格模式、立即 START | 240 | 60（全是 state 1，即握手的那約 1 秒） |
| 嚴格模式、`--hold-init-s 1.5`（正常開局） | 150 | 0 |
| 預設（照 10/08 實測） | 241 | 0 |

用法寫在 `docs/player-client.md` 第 2 節。

改動之後全套測試 985 個全過，耗時 4 分 5 秒；當時這個新測試檔有 9 個。驗收之後真值表又補了兩格（START 前的預設模式、START 前的 state 2），這個檔單獨重跑 11 個全過。

commit `9b5ac45`（已 push）。

### 8.3 `--resume`（第 5 點）

**改了什麼**（程式只有 `player/player_bfm.py`）：

- 新增旗標 `--resume`，只在回合進行中、經裁判獲准重啟時用。
  - 重啟當下那一回合，第一個有效封包就把 player_state 設成 2（主辦 Q28：重新連線可直接用 2）。
  - 不加時照舊走 0→1→2，第 61 個封包才到 2，約 1 秒。
- 只對那一回合有效。下一次 STOP→INIT（封包中斷超過 2 秒）開始的新回合，自動恢復正常握手。
- 仍要等到第一個有效位置；位置無效時照舊送 0。
- 不自動判斷是不是重連，只看操作員有沒有加這個旗標。
- log 的變化：`[BOOT]` 多一個 `resume=on/off`；回合開始時多一行 `[RESUME] round N: ...`。
- 更新的文件：
  - `docs/finals-day-sop.md`：§3、§5 的重啟步驟與指令。
  - `docs/player-client.md`：參數表、第 3 節三列、第 4、5 節。
  - `docs/arena-spec.md`：Q26、Q28 與摘要。
  - `docs/line-questions.md`：10-06 第 4 點。
  - 「待新版 HOST 實測」「目前的程式仍是前 60 個 CMD 送 1」這類句子，都改成實測結果與 `--resume` 的用法。

**測試**

- `tests/test_player_resume.py`：程序內，5 個。
  - 預設關閉。
  - 正常開局：60 個 state 1，之後才是 2。
  - `--resume`：70 個全是 2，log 有一行 `[RESUME] round 1`。
  - STOP→INIT 之後的第 2 回合恢復正常（60 個 1 之後才是 2），而且沒有 `[RESUME] round 2`。
  - 位置無效時仍送 0，下一個有效封包才送 2。
- `tests/test_player_reconnect.py` 新增 `test_restart_under_a_strict_q26_host`：子程序，2 個。
  - 情境：mock 用嚴格模式、INIT 靜止 2.5 秒；player1 正常開局，6 秒時硬砍，1.5 秒後重啟。
  - 正常重啟：被拒至少 50 筆，都不是 state 2，log 有 `resume=off`。
  - `--resume`：被拒 0 筆，log 有 `resume=on` 與 `[RESUME] round 1`。
- 改碼前：6 個失敗、1 個通過，通過的是描述現行正常開局的那個。
  - 失敗原因都是 `--resume` 還不存在。
  - 正常重啟那組只卡在 `resume=off` 那條；「被拒至少 50 筆」那條已經成立。
- 改碼後：7 個全過。

**實際計數**（`runs/resume-2026-10-08/demo_summary.txt`，同一個情境）：

| 重啟方式 | 被拒的 CMD |
|---|---|
| 正常重啟 | 60（全是 state 1） |
| `--resume` | 0 |

兩次 player1 都在 START 前完成握手，所以被拒的全是重啟後那支 player 送的。重啟後的 `[GSIGN]` 是 +1.03，沒有警告。

全套測試：994 個全過，耗時 4 分 47 秒（pytest 計時）。這個數字是上次的 985，加上 mock 真值表補的 2 格，再加這次新增的 7 個。

### 8.4 接下來

用正式 player 路徑（`--agent-spec V1_BASE_0929b`）上新 HOST，量 kill 分數與 T_kill（§7.5 第 2 點的 (c)）。這一步要執行官方 HOST。（10-09 已完成，見 §9。）

## 9. kill 分數與 T_kill 起算點（10-09，正式 player 路徑）

> 依 §7.5 第 2 點 (c)、§8.4。原始證據、量測程式與重跑指令在 `runs/host-kill-2026-10-09/`（先讀 `README.md`）。
> 量測期間沒有改任何控制程式：r01–r03 時 HEAD 是 `353094a`，r04、r05 時是 `43f174e`（兩者只差文件與 `runs/` 下的檔案），`player/`、`arena/` 都與 HEAD 相同。`session.log` 每次執行都記了 player、host_obs、agent_spec、bfm_v1、safety 五個檔的 sha256，四次執行都相同。
> 證據類型沿用檔頭的標法（實測、推論），另加一類「重算」：用 CSV 或封包記錄的數值重新計算。

### 9.1 量測方式

- **HOST**：從 `pkg1008/` 執行，`Setting.txt` 未改。每回合重開一次 HOST，各回合有自己的工作目錄 `rNN/`。
- **P1**：正式比賽 client，`python -m player --agent-spec V1_BASE_0929b`。
  - 用預設埠，開賽閘門開、`--resume` 關。
  - 另加每回合的 `--log-dir`、`--dump-raw`、`--stop-file` 與 `--duration 1200`，這些參數都不影響協定與控制。
  - 啟動時的 `[BOOT]` 與預期字串逐項相符。
- **P2**：HOST 內建。
- **回合數**：所有執行合計最多 4 回合，以有按 START 的回合計。實際飛了 4 回合，4 場都是 P1 kill，都由 HOST 在 kill 那一 tick 自己停下。
  - r01、r02（10-09 01:01–01:07）：原計畫拿到 2 場 P1 kill 就停。
  - 補量的原因：這兩場 kill 的 K＋1 都是 3 的倍數，「T_kill 量化到 0.05 s」的解讀因此排除不了。所以在總上限內補量，直到出現一場 K＋1 不是 3 的倍數的 kill。
  - r03（01:24）在 INIT 就中止，沒有按 START，不計入上限（見下一項）。
  - r04（03:54–03:57）：P1 kill，K＋1 又是 3 的倍數。
  - r05（04:00–04:04）：上限內最後一回合，P1 kill，K＋1＝12,566 不是 3 的倍數，量化的解讀就此排除（§9.3 第 3 點）。
  - r04、r05 都在使用者同意讓出電腦後才跑，開跑前先確認鍵盤滑鼠已連續閒置 15 s 以上（`GetLastInputInfo`；輸出在 `rNN/idle_guard.txt`）。
- **r03 中止**：
  - 按 INIT 前後的 HOST 截圖逐位元相同，8000 埠收到 0 包，player 收到 0 個 OBS（實測）。其他回合在 INIT 後約 1 秒內（最晚 +1.006 s）就收到 60 包，所以 HOST 應該沒有進入 INIT（推論）。
  - 時間上和使用者用電腦重疊：中止後人工查程序與前景視窗，看到 01:11:58 起有另一個全螢幕程式在執行並佔住前景，r01、r02 都在它啟動之前跑完。這次查詢沒有存檔，程式名稱刻意不記。
  - 點擊為什麼沒有生效，機制還沒確認：driver 點 INIT 前的前景檢查是成功的（`r03/driver.log` 的 `foreground_ok=True`；`host_gui.click_at` 只在 HOST 成為前景視窗後才點）。游標在點擊前被移走、點擊被其他程式攔下，都只是可能，沒有證據。（推論）
  - 不論機制，driver 會移動真實游標、搶前景視窗，使用者在用電腦時跑會互相干擾，所以之後等使用者讓出電腦才跑。
- **INIT→START 間隔**：r01、r05 是 3 s，r02、r04 是 10 s。
- **driver**：`run_kill.py` 在 `tools/safe_run.py` 裡執行，共 4 次，都沒有殘留程序：
  - r01、r02：結束碼 0，耗時 355 s；單一程序峰值 0.54 GB、整棵程序樹 2.01 GB。
  - r03：中止，結束碼 3，43.9 s；0.51 GB／1.51 GB。
  - r04：結束碼 0，159.4 s；0.52 GB／2.01 GB。
  - r05：結束碼 0，248.0 s；0.55 GB／2.01 GB。
- **顯示面板串流**：同時被動收 `127.0.0.1:8000`、`:8010`。這兩個是 `Setting.txt` 裡「飛行狀態顯示面板」的目的地位址；HOST 啟動後只綁 8099／8101。

### 9.2 四場 kill 的數據（實測＋重算）

| | r01 | r02 | r04 | r05 |
|---|---|---|---|---|
| INIT→START（兩個 READY 亮後再等） | 3 s | 10 s | 10 s | 3 s |
| 開局高度、P1 航向、P1 真空速（player log 的 `[ROUND] round 1 reset` 行） | 12,353 ft、85°、403.4 kt | 15,216 ft、215°、420.2 kt | 14,527 ft、240°、416.1 kt | 15,341 ft、350°、421.0 kt |
| 第一個錐內 tick／kill 列 K（0 起算資料列） | 3,815／**5,828** | 5,070／**10,427** | 3,239／**6,815** | 5,940／**12,565** |
| K＋1 除以 3 的餘數 | 0 | 0 | 0 | **2** |
| kill 列的 `time` 欄＝(K＋2)/60 | 97.167 | 173.817 | 113.617 | 209.45 |
| `player1_Score_Kills`：K 之前全部為 0，在 K 列變成 | **50285.0** | **42619.99999999999** | **48640.0** | **39056.666666666664** |
| 由公式反推 T＝300×(2 − S/30000) | 97.15 | 173.8 | 113.6 | 209.4333… |
| (K＋1)/60 | 97.15 | 173.8 | 113.6 | 209.4333… |
| 牆鐘：300 − `system_time_remaining[K]` | 97.1197 | 173.7705 | 113.5822 | 209.4093 |
| GUI 倒數計時器停在（剩餘 → 已過） | 03:22.86 → 97.14 s | 02:06.21 → 173.79 s | 03:06.41 → 113.59 s | 01:30.58 → 209.42 s |
| `system_Final_whoiswinner`（kill 列）；kill 列是否為 CSV 最後一列 | 1；是 | 1；是 | 1；是 | 1；是 |
| P1 `Score_FinalAdvantage`（最後一列） | 37,336.867 | 46,922.633 | 38,369.004 | 52,017.721 |

各候選起算點預測的 S_kill，以及與實測值的差（實測 − 預測）：

| 候選 | r01 | r02 | r04 | r05 |
|---|---|---|---|---|
| A：`time` 欄＝(K＋2)/60 | 50283.333（+1.667） | 42618.333（+1.667） | 48638.333（+1.667） | 39055.000（+1.667） |
| A′：`time` 欄寫出的值（3 位小數） | 50283.300（+1.700） | 42618.300（+1.700） | 48638.300（+1.700） | 39055.000（+1.667） |
| **B：(K＋1)/60** | **50285.000（0）** | **42620.000（0）** | **48640.000（0）** | **39056.667（0）** |
| C：K/60 | 50286.667（−1.667） | 42621.667（−1.667） | 48641.667（−1.667） | 39058.333（−1.667） |
| D：牆鐘 300 − `system_time_remaining[K]` | 50288.028（−3.028） | 42622.954（−2.954） | 48641.780（−1.780） | 39059.065（−2.399） |

（`rNN/analysis.txt`，由 `analyze_kill.py` 產生。）

### 9.3 結論

1. **S_kill 寫在 `player{N}_Score_Kills`。** 這欄在 kill 之前一直是 0，只有 kill 那一列被設成 S_kill。（實測，四場）
   - **這欄的語意和舊 HOST 不同。** 舊 HOST 的 `Score_Kills` 是累計錐內秒數：每個錐內 tick 加 1/60，到 3.0 就 kill。拿舊 HOST 4 場 kill 的 CSV 乾跑也確認了這點（`dryrun_old_host_kills.txt`；`docs/host-scoring-reverse.md`）。
   - `arena/`、`player/`、`tools/`、`tests/` 裡讀這欄的只有 `tests/test_host_parity.py:173`。它讀的是 09-19 一份、09-25 兩份，共三份舊 HOST 的 CSV（`tests/test_host_parity.py:27-31`），所以目前沒有讀錯；以後拿新 HOST 的 CSV 對拍時要改讀法。
   - `runs/` 下也有讀這欄的分析腳本：
     - `runs/host-parity-2026-10-08/analyze_scoring.py:62`、`analyze_crash.py:29`：只印出這欄的值或計數非零列，沒有解讀語意。
     - 本次的 `analyze_kill.py`、`run_kill.py:201`：已照新語意寫。
2. **`Score_FinalAdvantage` 不含 S_kill。**（實測）
   - 四場的每一列（含 kill 列），FinalAdvantage 的增量都等於下面三項之和，餘項最大 9.1e-12（r05）：
     - 當格 P_t（`score_advantage_accumulator` 的增量）；
     - 該列在錐內時加 10000/60；
     - 減 100 × `Score_GForceOverload` 的增量。
   - 四場都沒有過 G，第三項全程是 0；係數 100 是 §5.4（r10）量到的。
   - 舊 HOST 的 FinalAdvantage 也不含 S_kill（同一份乾跑，餘項 ≤ 1.1e-11）。
   - 所以公告的總分 S＝S_advantage＋S_kill，在新 HOST 的 CSV 裡是 `Score_FinalAdvantage + Score_Kills`。這是推論：HOST 實際怎麼用這兩欄排名或顯示，CSV 看不到。
     - 照這個算法，P1 的總分是 r01 37,336.867＋50,285.0＝87,621.867，r02 46,922.633＋42,620.0＝89,542.633，r04 38,369.004＋48,640.0＝87,009.004，r05 52,017.721＋39,056.667＝91,074.387。
3. **T_kill＝(K＋1)/60 秒，沒有量化，與 arena 相同。**（實測＋重算）
   - K 是 kill 那一列的 0 起算資料列號。換句話說，T_kill＝START 後的步數（含 kill 那一步）÷60，也等於 `time` 欄 − 1/60。
   - 四場的 δ＝60·T − K 都是 1.000000；直接用其他候選（不量化）至少差 1.67 分（一個 tick）。
   - arena 的 `T_kill` 是裁判時鐘：第一個 tick 為 1/60 s，第 k 個 tick 為 k/60（`arena/referee.py:76,165,239`）。HOST 第 K 列就是 arena 的第 K＋1 個 tick，所以起算點相同，arena 不用改。
   - **量化的解讀已排除**，前提見本點最後一項。（重算，`rNN/analysis.txt` 最後的量化表）
     - 量化表試了 0.05、0.025、0.01、1/30、0.1 s 五種步長，每種都試四捨五入、無條件捨去、無條件進位，候選是 §9.2 的 A、A′（`time` 欄寫出的值）、B、C、C′（(K−1)/60）、D 六個。「相符」指和實測值相差不到 1e-6。
     - r01、r02、r04 的 K＋1（5,829、10,428、6,816）剛好都是 3 的倍數。這三場在 0.05 s 下都有好幾個候選相符，包括 B、牆鐘 D 進位，所以只靠這三場排除不了「HOST 先算出某個時間，再量化到 0.05 s（3 個 tick）」的解讀，才需要補量。
     - r05 的 K＋1＝12,566，除以 3 餘 2：
       - 0.05、0.025、0.01、0.1 s 四種步長下，三種取整方式都沒有任何候選相符（例如 B 在 0.01 s 下會變成 209.43 或 209.44 s）。
       - 1/30 s 有幾個組合相符，但 r01 在 1/30 s 下沒有任何候選相符。
     - 所以表中沒有任何一種步長、取整方式與候選的組合能讓四場都相符；四場都相符的只有不量化的 B。
     - 這個排除要四場合起來看。r05 單場就排除了 1/30 s 以外的四種步長（任何取整方式、任何候選都不相符），r01 單場排除了 1/30 s。所以前提是 HOST 每場用同一種步長，取整方式不必相同。如果允許每場換步長，例如牆鐘進位在 r01、r02、r04 用 0.05 s、r05 用 1/30 s，四場也都相符；但這要多出隨場改變的參數，B 則不需要任何參數（推論）。
     - 前三場的 K＋1 都是 3 的倍數，看成巧合即可：如果餘數平均分布，三場都是 0 的機率是 1/27（推論）。
4. **不是從 INIT 起算，也不是牆鐘或 GUI 計時器。**（實測＋重算；牆鐘與 GUI 的量化版本要靠第 3 點的前提才排除）
   - 直接用牆鐘倒數（`system_time_remaining`）推的話，四場分別差 3.03、2.95、1.78、2.40 分。
   - 量化過的牆鐘：進位到 0.05 s 時 r01、r02、r04 相符、r05 不符；進位到 1/30 s 時 r05 相符、r01 不符（第 3 點的量化表）。所以要在「每場用同一種步長」的前提下才排除。
   - GUI 計時器停在 97.14／173.79／113.59／209.42 s，比 CSV 的牆鐘倒數（97.120／173.770／113.582／209.409 s）多約 0.008–0.02 s，直接用對不上。用第 3 點的五種步長量化這幾個讀值（直接算）：
     - 0.05 s 或 0.025 s，四捨五入或進位：前三場剛好變成 (K＋1)/60，r05 不符（209.40／209.45 s 或 209.425 s，不是 209.4333 s）；
     - 1/30 s，四捨五入或進位：r02、r04、r05 相符，r01 不符（97.133 或 97.167 s，不是 97.15 s）；
     - 0.01 s、0.1 s，以及任何步長的無條件捨去：r01 都不符。
     - 所以 GUI 計時器也是在同一個前提下排除。
   - INIT→START 間隔有 3 s、10 s 兩種，各兩場（INIT 點擊分別在 START 前 4.8、11.8、11.8、4.8 s），結果都和 (K＋1)/60 相符。如果是從 INIT 起算，S_kill 會少約 480～1,180 分。
5. **公式逐位元相同，S_kill 沒有取整。**（重算，`rNN/analysis.txt` 的 `float64 forms` 段）
   - `30000*(1+(300-n/60)/300)`（n＝K＋1）在 Python float64 下和四場的實測值都逐位元相同。
   - 改寫成 `30000+100*(300-n/60)`：r01、r04、r05 仍相同，r02 會得到 42620.0，對不上。
   - r02、r05 的值（42619.99999999999、39056.666666666664）都不是整數，所以 HOST 沒有把 S_kill 取整。
   - 在公告公式的結構下（T_kill 以 300 s 為基準），四個不同的 K 同時符合 W_base＝30000、每秒 100 分。
   - arena 的 `Referee.t` 是逐步累加 1/60。照這個寫法重算，S_kill 和 HOST 差 4.2e-10（r01）、3.0e-9（r02）、5.2e-10（r04）、5.9e-9 分（r05）。數值上可以忽略，但不是逐位元相同；要逐位元對拍，得改成 `t_kill＝tick/60`（建議，未改）。
6. **攻擊錐與 HP 累計制和舊 HOST 一致：角度門檻與距離上限都有驗到，距離下限沒有驗到。**（實測＋重算）
   - 用 CSV 記錄的狀態重算攻擊錐：以姿態算的 |TA| ≤ 1°，距離 500–3,000 ft，距離用 P1 經緯度為原點的平面 NED 計算（`analyze_scoring.side()`）。
   - 四場各 180 個錐內 tick，與對手 HP 下降的列在 lag 0 完全一致（180/180，沒有多也沒有少）。
   - 改用 HOST 自己的 TA（8000 串流的 f25，見第 8 點）判錐內，四場也都是 180/180（`rNN/monitor8000_analysis.txt` 的 `cone from f25` 行）。
   - 各門檻被數據檢驗到的程度（`rNN/analysis.txt` 的 `threshold margins` 段）：
     - **角度有直接驗到**：四場錐內列的 |TA| 最大 0.9991°（r02）；距離在 500–3,000 ft 內但不在錐內的列，|TA| 最小 1.0004°（r01）。以我方重算的 TA，門檻只能落在 0.9991°～1.0004° 之間；以 f25 則是 0.9992°～1.0006°。兩者都包含 1°。
     - **距離上限有驗到（r04）**：r04 剛好從上限外飛進上限內。第 3238 列距離 914.53 m、|TA| 0.83°，沒有扣血；下一列（第 3239 列）913.35 m，開始扣血。這兩列的 |TA| 都離 1° 很遠（HOST 自己的 TA，也就是 f25，和我方最多差 0.003°，見第 8 點），而四場的攻擊錐只用 TA 與距離兩個條件就 180/180 吻合，所以差別只在距離（推論）。照我方的距離算法，上限落在 913.35–914.53 m（約 2,996.5–3,000.4 ft）之間，3,000 ft＝914.4 m 在其中。（重算，`df_boundary.txt` 的 `cap` 行）
       - HOST 沒有輸出它自己算的距離，HOST 端的上限要再加上兩邊算法的差 e（HOST 距離 − 我方距離）。10-08 的 DF 階梯表（§5.2）可以框住 e。假設 HOST 的 DF 分界就在 R19 表的 1,500 m、3,000 m，21 份 10-08 CSV 給出（重算，`df_boundary.txt`）：
         - 3,000 m 分界：我方距離 2,999.362 m 的列 HOST 給 DF 0.5，3,000.346 m 的列給 0.1，所以 e 介於 −0.35～+0.64 m；
         - 1,500 m 分界：1,497.451 m 給 1.0，1,500.324 m 給 0.5，所以 e 介於 −0.32～+2.55 m；
         - 兩個分界都沒有任何一列落在錯的一側。
       - 再假設攻擊錐和 DF 用同一套距離算法，而且 e 在這些距離是同一個常數，HOST 的上限在 913.02–915.17 m（2,995.5–3,002.5 ft）之間；若 e 與距離成正比，則在 913.24–914.73 m 之間。兩種情況 3,000 ft 都在其中。（推論，靠上面三項假設）
       - 其他三場在上限附近沒有數據：|TA| ≤ 1° 但沒有扣血的列，最近在 1,821.2 m（r01）、3,044.0 m（r02）、1,065.1 m（r05）。
     - **距離下限沒有驗到**：四場都沒有 |TA| ≤ 1° 且近於 152.4 m 的列；錐內列最近 160.2 m（r05）。所以下限只能確定不超過 160.2 m（約 526 ft）。
     - 靜態比對的線索：舊版 `calc_angle_distance` 的常數表有 `3000`，新版沒有（`docs/package-diff-2026-10-08.md:155`，同檔第 261 行列為待查）。r04 顯示新 HOST 執行時的上限仍約是 3,000 ft（上一項）；常數表少了 `3000` 的原因沒有查。
   - 對手的 `score_shot_damage_received` 每個錐內 tick 加 1，`Score_RemainingHP`＝180 − 這個值。
   - 錐內 tick 是累計計算，不必連續：r01 從第 3,815 列到第 5,828 列才累計滿 180。
   - 新 HOST 沒有 T_att 的專欄；T_att＝對手的 `score_shot_damage_received`／60（推論，依上一點與第 2 點的 10000/60）。
7. **kill 那一 tick 的處理。**（實測，四場）
   - 該 tick 的 P_t 與 W_time（10000/60）都照常計入 FinalAdvantage。
   - `whoiswinner` 在同一列變成 1，HOST 自動停止，kill 列就是 CSV 最後一列。
   - GUI 上沒有分數面板，計時器凍結。
8. **顯示面板串流。**（實測＋重算，`rNN/monitor8000_analysis.txt`，由 `analyze_monitor.py` 產生）
   - **8000**：每包 440 B（55 個 float64）。
     - START 前先收到 60 包。它們在 driver 記下的 INIT 點擊時刻 −0.04～+1.01 s 之間到達（driver 在放開滑鼠後才記時刻），位置全部相同，剩餘時間欄（f52）是 0。
     - 之後一個 tick 一包：第 60＋j 包的 P1 經緯度和 CSV 第 j 列逐位元相同，每一列都對得上，最後一列之後沒有多的包（r01 5,889＝60＋5,829；r02 10,488＝60＋10,428；r04 6,876＝60＋6,816；r05 12,626＝60＋12,566）。
     - 55 欄裡有 50 欄，每一列都和同一列的某個 CSV 欄逐位元相等。這些欄包括：兩機的位置、姿態、速度、角速度、g、IAS、指令，`Score_FinalAdvantage`、`Score_RemainingHP`、`Score_Kills`、`Score_AttackAdvantage`、`Score_PositionAdvantage`，`system_time_remaining`、`whoiswinner`。
       - 有 6 欄（f17、f24、f43、f47、f48、f50）全程是 0，同時等於好幾個全 0 的 CSV 欄，光看數據定不出是哪一欄。照排列位置，f17、f43 是兩機的方向舵指令。
       - P2 的 FinalAdvantage、PositionAdvantage、accumulator 這四場數值都完全相同，所以 f45、f49 只能確定是這三欄之一。
     - 5 欄沒有對應的 CSV 欄：
       - f14、f40：和用 CSV 重算的兩機速度大小 √(vn²＋ve²＋vd²)（ft/s）最多差 1.7e-7（重算），所以就是速度大小（推論）。
       - f25、f51：和 `analyze_scoring.side()` 重算的兩機對另一機的 TA 最多差 0.0029°、0.0059°（重算），應該是 HOST 自己算的 TA，算法和我方略有不同（推論）。kill 那一包的 f25 是 0.971°、0.993°、0.042°、0.994°，都在 1° 以內；用 f25 判錐內也是 180/180（第 6 點）。
       - f54：全程是 0，在 kill 那一包變成 11，沒有任何重算量對得上。靜態分析曾看到 `FinalResultCode` 的配對 (1,11)，這欄可能就是它。（推論）
     - 結論：串流裡沒有 CSV 以外的 kill 分數。
   - **8010**：四場都收到 0 包。
   - **回合中各程序綁的 UDP 埠**（`launch_host.py --status`，記在 `rNN/host_launch.json`）：
     - HOST 主程序：8099、8101，另有兩個送出用的暫時埠。
     - 內建 Player2：另一組同名的 `JSB_host_GUI_publish.exe` 程序，綁 `127.0.0.1:8201` 與一個暫時埠。
     - 沒有任何程序綁 8000／8010，所以我方被動收這兩個埠不會和 HOST 搶埠。
     - 停止後，HOST 與 Player2 的程序都已結束。
9. **正式 player 路徑全程正常。**（實測，`player_path_check.txt`）
   - HOST 的每一列都能用經緯度逐位元對到 player 收到的封包：從開閘那一包起，一列對一包、順序一致（5,829/5,829、10,428/10,428、6,816/6,816、12,566/12,566）。
   - 回合中沒有 hold；hold 共 184／185／221／170 個，全部在 HOST 停止之後。
   - HOST 套用的指令就是 player 對前一個 OBS 的回覆（lag 1），誤差 ≤ 5.3e-7（float32），`player_state` 全部是 2。
   - `[GSIGN]` 為 +0.309／+0.306／+0.307／+0.306（HOST 原值是對應的負值），沒有 `[WARN]`、`[ERROR]`。
   - SafetyWrapper 沒有介入；P1 最大拉桿 −4.33／−4.28／−5.79／−4.28 G（原值）；沒有過 G；最低高度 3,435／4,329／4,037／4,330 m。

### 9.4 對 arena 與後續的影響

- **arena 的計分目前不用改**：T_kill 的起算點（不量化）、S_kill 公式、W_base、攻擊錐的角度門檻與距離上限、HP 累計制、kill 那一 tick 的處理，都和新 HOST 一致。已知的差異與保留：
  - 逐步累加造成的差：4.2e-10～5.9e-9 分；
  - 距離上限換到 HOST 自己的距離時只能框到約 913.0–915.2 m，靠的是三項假設（第 6 點，推論）；
  - 攻擊錐的距離下限沒有驗到，數據只到 160.2 m（第 6 點）。
- **讀新 HOST CSV 的程式要用新語意**：
  - `Score_Kills`＝S_kill，只在 kill 列有值；
  - T_att＝對手 `score_shot_damage_received`／60；
  - 總分＝FinalAdvantage＋Score_Kills（推論，第 2 點）。
  - 舊 HOST CSV 的讀法（`tests/test_host_parity.py`）不變。
- **建議（都還沒做）**：
  - HOST parity 收尾時，可以拿這四場的 CSV 補一個新 HOST 的 kill 對拍測試，鎖住第 1–7 點。
  - 若要逐位元相同，arena 的 `t_kill` 改用 tick 數÷60。
- **回合數已用完**：總上限 4 回合已飛滿，本輪量測結束。
- **仍未測**：相撞、同時 kill、P2 kill P1（使用者定案不硬測，§8.0）；攻擊錐的距離下限。
