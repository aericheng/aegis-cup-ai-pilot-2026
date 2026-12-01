# 官方套件 2026-10-08 新舊差異分析

> 2026-10-08 整理。資料來源是三份分析（公告與文件、Python 程式、HOST 程式）與獨立驗證員的判定。本文只收驗證員判 confirmed 的結論，或已核對原始檔的事實。推論一律標「推論：」；靜態分析查不到的標「未驗證」或「待實測」。
> 全程唯讀：沒有執行任何 .exe／.bat，沒有跑模擬或 pytest，沒有改動既有檔案。
> 路徑縮寫：`新包/` ＝ 新版解壓後的 `AirCombat_Train_Test/`，`舊包/` ＝ 舊版解壓後的 `AirCombat_Train_Test/`（解壓在 scratchpad，不在 repo）。repo 內的 `AirCombat_Train_Test/` 仍是舊版（見 4.5）。

## 1. 來源

| 項目 | 內容 |
|---|---|
| 官網公告 | 「AI 空戰飛行競賽評分公式與權重更新公告」，日期 2026.10.08，https://www.defense-ai.tw/news/E54FE04D-DF4F-4F53-B8DC-EE5019138D6E（`official/package-2026-10-08/SOURCE.json`；`news-page.html:122-124`） |
| 套件下載網址 | https://www.defense-ai.tw/competition-materials/39/download（下載於 2026-10-08 18:21，`SOURCE.json`） |
| 檔名 | `ai-pilot-materials-2026-10-08.zip`（伺服器給的檔名是「2026 AI 飛行員  相關資料.zip」） |
| 位元組數 | 27,617,313 |
| sha256 | `458223858092ba4226ecf9d23639fe4e7fb705713b555c61929cf6f5ba3a6ede`（本次以 `sha256sum` 重算相符） |
| 存放位置 | `official/package-2026-10-08/`（zip 原封不動；另有 `announcement-1008/news-page.html` 與 `fig1.png`～`fig8.png`，`SOURCE.json` 記每檔 URL 與 sha256） |
| 另一個下載點 | https://www.defense-ai.tw/contest-materials/aiPilot/download（主辦 10/08 在 LINE 群貼的「最新版檔案下載區」）。它外包一層 wrapper zip，內層唯一一個檔與上列 zip 位元組相同（內層 sha256 相同）。wrapper 每次下載都重新打包，外層 sha256 每次不同（第一次 `0777a58a…5bc6a`，18:39 重抓 `e2e2aeda…0ff`），所以比對時要比內層。 |
| 舊套件 | `official/ai-pilot-materials.zip`（27,635,688 B，sha256 `3def5582d5aa6e3e0d879e2677c02efb419589d6220ff0d7bb75a4387caa863c`）與 repo 內 `AirCombat_Train_Test/` 原樣保留，沒有被覆蓋 |

日期並列（依專案記憶，不統一成任何一個）：官網頁與公告 PDF 版別都是 2026/10/08；`docs/arena-spec.md` 記的是 LINE 10/03 預告、官網 10/05 更新、權重圖 10/02 發布。官網頁尾「網站更新日期 2026-09-07」與公告日期不符，推論：頁尾沒維護，不是內容日期（`news-page.html` 末段）。

## 2. 檔案層級差異總表

解壓後逐檔 sha256 比對（巢狀的「AI空戰競賽系統安裝及測試指引.zip」也解開比對）：

| 類別 | 檔案 | 摘要 |
|---|---|---|
| 改 | `JSB_host_GUI_publish.exe`（主辦 HOST） | 外層 19,041,280 → 19,065,344 B；詳見第 5 節 |
| 改 | `D.比賽用主辦方連線程式_…/Setting.txt` | 750 → 874 B，多 4 行（空行、註解、`HOST2IG_TARGET_IP`、`HOST2IG_TARGET_PORT`） |
| 改 | `JSBSimRecording.txt.acmi` | 訓練環境 render 產物，不是 HOST 錄影（5.4） |
| 改 | `envs/jsbsimEnv/jsbsimEnv.py` | reward、kill 終止條件（4.4） |
| 改 | `envs/jsbsimEnv/jsbsimFdm.py` | 鎖油、收起落架（4.1） |
| 改 | 上兩檔的 `.pyc` | 編譯產物 |
| 改 | `player1_Loadmodel.py` | 只改 `MODEL_PATH` 一行（`新包/player1_Loadmodel.py:51`） |
| 改 | `test.py` | 模型路徑、改印 `info` |
| 改 | `train.py` | `num_envs` 8→128、`gamma` 0.99→0.996、`learning_starts` 1,000,000→50,000 |
| 增 | `公告文件_1008.pdf`、`4.訓練階段軟體訓練程式_1008.pdf` | 取代 0918 公告與舊訓練 PDF |
| 增 | `fine_tuning.py`、`一鍵啟動fine_tuning.bat` | 微調程式（4.4） |
| 增 | `model/jsbsim_sac_140800000_steps.zip` | 新官方模型 |
| 刪 | `公告文件_0918.pdf`、舊訓練 PDF | 被上列新檔取代 |
| 刪 | `.vscode/settings.json`、`player2_runtime.log` | 雜項 |
| 刪 | `model/jsbsim_sac_314400000_steps.zip` | 舊官方模型 |
| 不變 | 其他 37 個檔 | 位元組相同，含 `aircraft/f16/`、`A/B/C` 批次檔、`3.比賽用主辦方連線程式.pdf` 等說明檔 |

## 3. 公告內容變更

### 3.1 官網公告頁（`news-page.html`）

| 公告章節 | 內容 | 出處 |
|---|---|---|
| 一、權重分更新 | 圖片：`S_kill = W_base × (1 + (300 − T_kill)/300)`；W_base 30000、W_time 10000、W_G 100、W_pos 1；S_advantage 公式 `W_time·T_att − W_G·T_G + W_pos·ΣP_t` 未改。措辭是「競賽預計使用值」，不是「定案」 | `fig1.png`；`news-page.html:130-132` |
| 二、F16 初始狀態 | step 每步設 `propulsion/tank[0..3]/contents-lbs` ＝ 3486/3486/2991/2991；reset 設 `gear/gear-cmd-norm`、`gear/gear-pos-norm`、`gear/unit[0..2]/pos-norm` ＝ 0 | `fig2.png`、`fig3.png`；`news-page.html:134-147` |
| 三、HOST 更新 | (1) 兩機同高度、同速度，距離 3000/6000/9000 ft 隨機；(2) 新公式與權重；(3) 新 F16 初始狀態；(4) 參賽者收到的 `accelerations/n-pilot-z-norm` 與 JSBSim 原值一致（向下為正） | `news-page.html:150-153` |
| 四、訓練程式 | 初始狀態同二；reward 三段程式、gamma 0.996、新增 fine_tuning | `fig4.png`～`fig8.png`；`news-page.html:157-169` |

fig 內容（逐張核對）：
- `fig4.png`：Danger Zone Penalty。`enemy_3d_angle < 90.0` 時 `reward -= (90.0 - enemy_3d_angle) * 0.05`。這一段容易漏看，公告文字只用一句話說明是為了避免飛到對手機前方（`news-page.html:157-159`）。
- `fig5.png`：`in_range = 500 <= distance/0.3048 <= 3000`、`on_target = own_3d_angle <= 1.0`；兩者成立時累計攻擊幀並 `reward += 5.0 + (2.5 - own_3d_angle)*2`，否則 on_target 給 `+0.5`。
- `fig6.png`：`accumulated_attack_frames >= target_attack_frames` 時 `terminated = True`、`reward += 100`。圖與網頁都沒給門檻值，實際檔案是 180（`新包/envs/jsbsimEnv/jsbsimEnv.py:45`，舊版 300）。
- `fig7.png`：SAC 參數含 `gamma=0.996`、`learning_starts=50000`（網頁文字只提 gamma）。
- `fig8.png`：檔案總管截圖，顯示 `fine_tuning.py` 與 `一鍵啟動fine_tuning.bat`。
- 網頁沒提、套件裡有的變更：`train.py` 的 `num_envs`、`learning_starts`，`Setting.txt` 的 IG 兩行，`jsbsimEnv.py` 的 `target_attack_frames` 300→180 與 `info` 多 `"ata"`。
- 網頁提到的「4.訓練階段軟體訓練程式.docx」在套件裡實際是 `4.訓練階段軟體訓練程式_1008.pdf`。

### 3.2 公告 PDF（0918 → 1008）逐頁變更

實質變更只有以下幾項（`pdf-announcement-0918-vs-announcement-1008.diff`；新文在抽字檔 `announcement-1008.txt:205-221`，PDF p.9、頁腳第 8 頁）：

| PDF 頁（頁腳） | 0918 | 1008 |
|---|---|---|
| p.1～14 頁眉 | 版別 2026/09/18 | 版別 2026/10/08 |
| p.9（第 8 頁）S_kill | `W_base + (300 − T_kill)` | `W_base × (1 + (300 − T_kill)/300)` |
| 同頁 W_base | 由主辦方定義，參考值 1000 | 競賽預計使用值：30000 |
| 同頁 W_time／W_G／W_pos | 參考值 2000／1000／10 | 競賽預計使用值：10000／100／1 |
| 同頁 T_kill 定義 | 「越快達成在 300 秒內…」 | 去掉「300 秒內」，改「達成 kill 所花費的時間(秒)」；仍未定義時間原點 |
| p.10、11、13 | 「檢入」 | 「檢錄」（用詞）；p.13 另補漏字「不具備飛行控制能力」 |

其餘全部沒變：PDF 共 14 頁，內嵌圖片共 7 張（p.1、3、4、7×2、8、10），新舊逐位元組相同——表 3 勝負條件（p.8）、表 4 距離因子 `<150m 0.1／150~500m 1.2／500~1500m 1.0／1500~3000m 0.5／>3000m 0.1`（p.10）、圖 3 初始狀態 3000/6000/9000 呎＋10,000~20,000 呎＋340 節與圖 4 攻擊範圍（p.7）；PDF 寫的有效攻擊範圍「鼻軸線 2 度」是全錐角，等於訓練環境 `own_3d_angle <= 1.0` 與 arena `cone_half_angle_deg=1.0` 的半角 ±1°；P_t 角度正規化分母文字仍是 90（PDF p.10）；T_G 超過 9G；墜毀 <50 m、相撞 <15 m（PDF p.8）；60 Hz；每回合 5 分鐘；表 1 第 15 項 `accelerations/n-pilot-z-norm` 只寫「本機飛行員 Z 軸 G 值，單位 G」，PDF 內沒有任何正負號說明（PDF p.5，頁腳第 4 頁）。比對只涵蓋文字與圖片，不含向量內容。

訓練 PDF（2026/09/03 → 2026/10/08）：只新增「三、微調模型」（p.7 末與新增的 p.8，內容是 `fine_tuning.py` 用法與 `learning_rate` 0.0001 的 `SAC.load` 範例）。reward 說明與程式圖（p.4～6）與舊版相同，所以 PDF 內沒有 Danger Zone、攻擊區間 500~3000 ft、+100、gamma 0.996；這些只在官網頁與 `.py`。

### 3.3 與 arena 設定對照

| 項目 | 新公告 | arena 現況（檔案:行號） | 判定 |
|---|---|---|---|
| W_base、S_kill 公式 | 30000；乘法式 | `w_base=30000`（`arena/config.py:150`）；`referee.py:113-115` | 一致 |
| W_time／W_G／W_pos | 10000／100／1 | preset `official_1003`（`config.py:36`） | 一致 |
| ΣP_t 加總 | PDF 無明文；主辦答覆為逐格直加（Q7、Q23） | `p_tick_mode="raw_sum"`（`config.py:170`） | 一致 |
| 角度正規化分母 | PDF 文字 90 | `angle_norm_denom_deg=90.0`（`config.py:149`） | 文字一致；新 HOST 實算待實測 |
| 距離因子表、攻擊範圍、kill 3 秒、9G、墜毀／相撞門檻、60 Hz | 未變 | `arena/geometry.py:103-113`；`config.py:117-134,184` | 一致 |
| 初始距離／同高度 | 3000/6000/9000 ft 隨機；同高度 | `init_dist_choices_ft`、`init_same_altitude=True`（`config.py:45-53`） | 一致 |
| 燃油／起落架 | 3486/3486/2991/2991；五屬性設 0 | `fuel_mode="host_full"`、`gear_mode="host_up"`（`config.py:76,84`）；`sim.py:76,80-86` | 一致 |
| T_kill 時間原點 | 未定義 | `t_kill=self.t`（`referee.py:239`），回合開始為 0 | 待實測（差 d 秒，S_kill 差 100·d 分） |
| 初始速度 | 同速度；PDF 340 節；未說校正或真空速 | `init_speed_mode="host_cas"`（`config.py:66`） | 待實測 |
| 初始航向 | 公告未提 | `init_geometry="beam_passing"`（`config.py:96`） | 待實測（Q30 補註：10-08 實測測試版 P2 固定在 P1 左側，`docs/host-parity-runtime-2026-10-08.md:137`；正式比賽左右隨機。本列的 `config.py:96` 現在是 `arena/config.py:97`。） |
| obs[14] 符號 | 改為與 JSBSim 原值一致（向下為正） | `arena/sim.py:484` 無條件取負，沒有 config 開關 | **不一致**（見 6.1） |

## 4. 官方 Python 程式變更

### 4.1 `envs/jsbsimEnv/jsbsimFdm.py`：鎖油與收起落架

官方實作（`新包/envs/jsbsimEnv/jsbsimFdm.py`）：
- 鎖油在 `step()`（`:252-262`）：`self.nof` 加一之後、`self.fdm.run()`（`:259`）之前，把 `propulsion/tank[0..3]/contents-lbs` 設成 3486/3486/2991/2991（`:254-257`）。`JsbsimEnv.step()` 對兩機各呼叫一次（`jsbsimEnv.py:460-462`），所以每個 60 Hz tick 兩機都鎖滿。`__init__` 建構時的第一次 `run()`（`:99`）仍是 JSBSim 預設油量。`propulsion/refuel = 1`（`:95-96`，在 `if flight_mode == 0` 條件內；`__init__` 預設 `flight_mode=0`，`:23`）保留，變成多餘。
- 收起落架有兩份：`__init__` 內 `run_ic()`（`:82`）與 `starter_cmd`（`:86`）之後、第一次 `run()`（`:99`）之前的 `:88-92`；以及 `reset()` 開頭 `:271-275`。五行都是 `gear/gear-cmd-norm`、`gear/gear-pos-norm`、`gear/unit[0..2]/pos-norm` ＝ 0。網頁 `fig3.png` 只示範 `reset()` 那份。
- 哪一份有效（逐行追過）：`JsbsimEnv.__init__` 建 `fdm1`、`fdm2`（`jsbsimEnv.py:25-36`）；`reset()` 對舊的 `fdm2` 呼叫 `Fdm.reset()`（`:202`），隨後 `:237`、`:252` 重建兩個新 `Fdm`，後續 `step()` 操作的是新物件；`fdm1.reset()` 從未被呼叫。所以 `__init__` 那份對兩架飛機都有效，`reset()` 那份對 `JsbsimEnv` 是死碼。
- 對 TASK-STATE 的影響：第 9 點（`TASK-STATE.md:127`）記的坑「放在 `reset()` 不生效，要放在 `__init__` 的 `run_ic()` 之後」，在新版官方檔已由 `__init__` 那份補上。這是逐行追程式碼的結果，沒有實跑 JSBSim。第 10 點（`TASK-STATE.md:128`）仍成立：`jsbsimFdm.py:52` 仍是 `jsbsim.FGFDMExec(None)`，新舊 `aircraft/f16/` 位元組相同。
- 未驗證：「在第一次 `run()` 之前寫入落架屬性，是否同樣維持 0」沒實測。推論：應同樣維持。

### 4.2 與 arena 本機相容實作比較

| 項目 | 官方新版 | arena | 判定 |
|---|---|---|---|
| 油箱屬性與數值 | 四個 `contents-lbs`，整數 3486/3486/2991/2991 | `TANK_CONTENTS_PROPS`、`FULL_TANK_LBS`（`sim.py:76-77`） | 等價 |
| 鎖油時機 | 每次 `Fdm.step()`、`run()` 前 | `DualSim.step()` 內先對兩機 `fill_tanks` 再 `step`（`sim.py:463-471`） | 等價；兩機是獨立 JSBSim 實例，寫入順序不影響結果（推論） |
| 落架屬性與數值 | 五個，值 0 | `GEAR_UP_WRITES`（`sim.py:80-86`）同五個、同順序 | 等價 |
| 落架時機 | `__init__` 內第一次 `run()` 之前 | `DualSim.reset()` 在 `Fdm` 建構完成（含第一次 `run()`）之後（`sim.py:450-452`） | 屬性、數值、每回合重做都等價；寫入時間差一個 tick（1/60 s）。推論：影響極小，未量測 |
| 開關 | 無 | `fuel_mode`、`gear_mode` 可設 `legacy_fdm` 還原舊行為 | arena 多出的功能 |

重複與否：arena 載入的是 repo 內 `AirCombat_Train_Test/` 的舊版官方檔（`arena/paths.py:13`；`jsbsimFdm.py` sha256 前綴 `6d193634` 與舊包相同，新包是 `c20acfbf`），舊檔沒有鎖油與落架，所以目前沒有重複。推論：若把 `AIRCOMBAT_DIR` 換成新版官方檔，新檔自己會鎖油與收落架，arena 的 `fill_tanks`／`retract_gear` 變成重複寫入（無害），但 `legacy_fdm` 模式就不能還原舊行為。

### 4.3 初始化、觀測值語意、時序

- 初始化：新版 Python 端沒有改任何初始幾何。`JsbsimEnv.reset()`（`jsbsimEnv.py:184-270`）整段與舊版相同：距離 0～12,000 ft、航向、高度（1000～22000 ft）、速度（340～400 kt）兩機各自獨立隨機（`:205-218`）。新 HOST 的「同高度、同速度、3000/6000/9000 ft」只存在於公告文字（`news-page.html:150`；PDF p.7）；航向沒有任何文字。arena 沒有官方環境那種全隨機初始化選項。
- 觀測值語意：官方訓練環境的 20 維 state 不含 `n-pilot-z-norm`（`jsbsimEnv.py:331-351`）；官方範例 `player1_Loadmodel.py` 的 `get_state()`（`:118-263`）也沒用 obs[14]，只在 `:74` 列 key、`:425` 印出。所以 HOST 改送 JSBSim 原值不影響官方範例，影響的是把 obs[14] 當回授的玩家程式，也就是我方。
- 時序：`dt=1/60`（`jsbsimFdm.py:63-64`）、`interact_step=1`、`sim_freq=60`（`jsbsimEnv.py:64-65`）、不 sleep（`playSpeed=0`，`jsbsimFdm.py:261-262`）、player 收一包送一包（`player1_Loadmodel.py:404-452`），全部沒變。`Setting.txt` 的 `RUN_FPS: 60` 沒變。

### 4.4 reward、gamma、fine_tuning、新模型

- `jsbsimEnv.py` 變更（`新包`行號）：`:45` `target_attack_frames` 300→180；`:393-398` 新增 Danger Zone（`enemy_3d_angle < 90` 時每 tick 最多扣 4.5）；`:414-421` 攻擊區間（500～3000 ft 且錐內 1°）累計幀並給 `5.0+(2.5-own_3d_angle)*2`，範圍外錐內給 0.5；`:481-483` 累積達 180 幀 `terminated=True`、`reward += 100`；`:485` `info` 多 `"ata"`。累積制，不要求連續，與 arena 的 `kill_requires_continuous=False` 同向。舊版 `accumulated_attack_frames` 從未被遞增，舊環境沒有 kill 終止（Grep 舊檔只有 `:44`、`:191`、`:469`）。
- 修正：`180`（幀）與 `num_envs 128` 來自程式碼差異與訓練 PDF，不在公告圖 4～7 裡；圖只佐證 Danger Zone、攻擊區間、+100、gamma 0.996、learning_starts 50000。
- `train.py`：`:33` `num_envs` 8→128、`:56` `gamma` 0.99→0.996、`:57` `learning_starts` 1,000,000→50,000。
- `fine_tuning.py`（52 行）：`:32` `num_envs=64`；`:46` `SAC.load("model/jsbsim_sac_140800000_steps.zip", ..., custom_objects={"learning_rate": 0.0001, "tensorboard_log": log_path})`，只覆寫學習率與 tensorboard 路徑，不覆寫 gamma；`:47` `learn(1000000000)`；檢查點存 `./model2/`（`:25`）。
- 新模型 `jsbsim_sac_140800000_steps.zip`：在 repo `.venv`（SB3 2.4.0）`SAC.load` 成功，obs 20 維、action 4 維，存檔 gamma 0.996、learning_rate 0.0001、learning_starts 50000、n_envs 128、`_total_timesteps` 1e9、num_timesteps 140,800,000；存檔環境是 SB3 2.0.0／gymnasium 0.28.1。推論：由新版 `train.py`／`fine_tuning.py` 產出，主辦沒有明說。
- 舊模型 314400000 已從新包移除，但 `arena/paths.py:14` 的 `OFFICIAL_MODEL_PATH` 仍指向它（repo 內舊包還有此檔）。

### 4.5 arena 載入的是舊版官方檔

`arena/paths.py:13` 的 `AIRCOMBAT_DIR` 指向 repo 內 `AirCombat_Train_Test/`，其 `jsbsimFdm.py`、`jsbsimEnv.py`、`player1_Loadmodel.py`、`train.py`、`test.py` 的 sha256 前綴都與舊包相同。

## 5. HOST 程式靜態分析

### 5.1 exe 種類與套件內容

- 新舊 `JSB_host_GUI_publish.exe` 都是 Nuitka onefile（Python 3.12、tkinter、numpy、JSBSim 1.3.1），不是 .NET、不是 PyInstaller。外層是 MinGW 啟動器，內含單一 zstd payload。
- 外層：舊 19,041,280 B（sha256 `635b0ca9…c19013`），新 19,065,344 B（`751a938b…2abae5`）；PE 時間戳新版 2026-10-08 00:32:41 UTC。
- payload 新舊各 1377 個檔，CRC32 全通過。只有內層 `JSB_host_GUI_publish.exe` 不同（21,222,400 → 21,328,384 B），`_jsbsim.pyd`、`f16.xml`、`python312.dll`、numpy 全相同。所以 HOST 的物理模型與 JSBSim 版本沒變，變的是 HOST 自己的邏輯。
- payload 內的 `f16.xml`（sha256 `78edd905…`）等於 repo `.venv` 內 jsbsim 1.3.1 的 `f16.xml`，不等於安裝包 `aircraft/f16/f16.xml`（`b620d39e…`）。推論：HOST 載入 pip 版 f16，前提是 `FGFDMExec` 第一個引數沒傳自訂路徑（字串層看不到引數）。

### 5.2 靜態證據支持公告的部分

HOST 內層 exe 的 Nuitka 常數區（只能看到有哪些常數與順序，看不到算式）：
- 初始距離：舊序列 `randint(3000, 9000)` → 新序列 `choice(3000, 6000, 9000)`，仍乘 0.3048；高度仍是 `randint(10000, 20000)`；速度仍是 `340.0`；起點經緯度常數相同。
- 起落架五屬性與油箱四屬性（整數 3486、2991）出現在初始化序列，舊版整份 exe 搜不到。「在 `run_ic` 之後」只是由常數表順序推得，不是執行流程的直接證據。
- 新增常數 `30000`、`300` 與 `Blue_kill_score`／`Red_kill_score`，舊版找不到。推論：舊 HOST 沒實作 S_kill，新 HOST 是第一次。
- 常數 `10000`、`100`、距離因子 `0.1/1.2/1500/0.5/9` 新舊相同；舊版 `calc_angle_distance` 常數表有 `3000`，新版該表沒有，用途未知。

### 5.3 公告沒寫、新 HOST 多做的事

| 項目 | 事實 | 未知 |
|---|---|---|
| `send2IG` 模組 | docstring：待機與運行階段以 UDP 送 P1、P2 位置姿態，`<12d`（96 bytes），不轉單位，目標從 `Setting.txt` 讀；exe 內寫死預設 `192.168.1.5:8800`，缺鍵仍送往預設 | 是否每幀、是否同執行緒、目標不可達時對 60 Hz 迴圈與 EventLog 的影響；字串層沒找到關閉開關 |
| `Setting.txt` 多 4 行 | 空行、註解、`HOST2IG_TARGET_IP: 192.168.1.5`、`HOST2IG_TARGET_PORT: 8800`；只管 `send2IG`，與計分、初始距離無關 | 本機測試是否可改 `127.0.0.1`（待實測） |
| `reset_scoring_state` | docstring 「Start a match with no score or hit history from the standby period.」；位於 START 序列，清 blood、kill_score、T_G_accu、P_total、P_count、TP_count | 推論：對應舊 HOST 第一列 `FinalAdvantage=439.97`（待機累加），新版預期接近 0，待實測 |
| 事件與結果欄 | 碰撞、墜毀、同時被 kill 等事件欄，`FinalResultCode`，`Score_TrackingAngle`；新常數 `15` 與 `164.04…`（＝50 m 的呎數）；3D 顯示封包 50→55 個 double | `FinalResultCode` 對照表（安裝包沒有「評分規則.txt」）；`15`、`164.04` 的用途 |
| Record CSV | 舊版實際表頭 53 欄 | 推論：至少 65 欄（每機多 6 個 `score_*` 診斷欄，由鍵清單推算）；實際欄序未知。`tests/test_host_parity.py:45` 以欄名讀取，多欄不會壞 |
| `g_acc`／`g_load`／`raw_n_pilot_z_norm` | 新增 `g_load`、`raw_n_pilot_z_norm` 兩個名字；`g_acc` 仍是玩家 obs 與 Record CSV 的鍵 | 哪個名字接哪個符號未知 |
| 沒變的 | 內建對手 `player2_pid`、玩家 CMD 解析 `<fffff10s`、state 握手字串、obs 組裝 | Q26「state≠2 不採用」沒找到專屬字串 |

### 5.4 `JSBSimRecording.txt.acmi`

兩檔（新舊包各一）是訓練環境 `jsbsimEnv.py:494-522` 的 render 輸出（表頭、`A0001/B0001,T=lon|lat|alt|roll|pitch|yaw` 格式一致；真 HOST 的 ACMI 是 FileVersion=2.2、`Player 1` 格式），不是 HOST 錄影。初始條件與公告規格不符（舊檔高度差 2000 m、斜距 6,701 ft；新檔高度差 3341 m、斜距 14,730 ft），起點在 23.2°N，HOST 在 25.3283°N。結尾斜距都在 500～3000 ft，推論：攻擊達標結束，但沒有 terminated 紀錄可核對。結論：不能用來驗證新 HOST。

### 5.5 靜態分析查不到、必須實際執行新 HOST 才知道

Nuitka 只留常數，不留算式。以下全部要用新 HOST 的 Record CSV 與 raw obs 對拍：
1. obs[14] 符號（平飛是 −1 還是 +1），以及 CSV `g_acc` 是否仍與 obs[14] 逐位相同。
2. P_t 正規化分母（90 或 180）與距離因子邊界（舊 HOST 實測為 180；Q20 主辦答最終 90，新 exe 編譯於 10/08）。
3. S_kill 的 T_kill 時間原點、W_base 是否真用 30000、kill 後回合是否結束。
4. START 後第一列 `Score_*` 是否歸零。
5. 開局幾何：同高度？斜距或水平距？三個距離是否都出現？航向差與方位。
6. 初始速度是校正空速或真空速。
7. 碰撞門檻（`15`、`164.04 ft`）與墜毀高度門檻是否仍是 50 m。
8. 起落架與油量實際行為；油箱是否每幀鎖滿（HOST 端；官方 Python 端已確定每步鎖）。
9. `send2IG` 對 60 Hz 迴圈抖動（`ENABLE_REALTIME_ANALYSIS: 1` 的 `drift_ms`）；沒有 192.168.1.x 網段時的失敗行為。
10. Q26／Q28 的 state≠2 拒收與重連。

## 6. 對我方的影響

### 6.1 G 欄（obs[14]）符號

**確定**（有檔案行號）：
- 公告三(4) 寫明改送 JSBSim 原值（向下為正）；公告 PDF 無符號說明（`news-page.html:153`；PDF p.5）。
- `arena/sim.py:484`：`own_vals[14] = -own_vals[14]` 無條件取負（註解 `:477-483`），`config.py` 沒有開關。取負的依據是舊 HOST 實測：HOST 的 `g_acc` 欄就是送給 client 的 obs[14]、沒有轉換（`docs/host-scoring-reverse.md:73`）；平飛約 +1（`docs/arena-spec.md:32`，R12）；拉桿為正（`docs/host-scoring-reverse.md` 約 `:79-90` 的 9G 事件表：elevator −1.0 時 `g_acc` 為 +9.05～+9.33）。
- `player/player_bfm.py` 沒有任何符號處理：`:516` 解封包後原樣交給 `agent.act(obs)`（`:570`）。
- 我方 agent 都假設 obs[14] 為拉桿為正：`arena/agents/safety.py:90,111-113,125-129`、`bfm_v0.py:387,489`、`bfm_v1.py:869,889,901,1022`、`targets.py:158`。
- `referee.py` 只比 `abs(g)`（`:196-201`），不受符號影響。官方範例玩家與訓練環境不用 obs[14]。

**推論**（前提是新 HOST 的 obs[14] 真的變成 JSBSim 原值，平飛約 −1、拉桿更負；後果是依程式碼推導）：
- `SafetyWrapper` G 上限方向反轉：`would_increase = pull_cmd * nz > 0` 在拉桿時為 False、推桿時為 True，變成擋掉減 G 的推桿、放行過載；超過 9G 每秒扣 W_G（預計使用值 100）。與 09-19 反推發現的舊問題同型，這次是反向保護。
- ground recovery 的 `elevator = clip(0.6*(nz-8), -1, 0)` 恆為 −1，拉桿永遠不放。
- `bfm_v1`／`bfm_v0`／`targets` 的主 G 迴圈 `clip(kp*(nz-target_nz), -1, 1)` 從負回授變成正回授，飽和滿拉。
- RL 特徵（`arena/rl/features.py:168,206,265`）符號反，但 `rl_v1`～`rl_v3` 已封存，影響低。
- 推論：即使 HOST 改了，開局零輸入 1 秒後 raw 值可能只有 −0.37（`arena/agents/directions.py:17`），所以不能用「|obs[14]|≈1」自動偵測符號。

**待新版 HOST 實測**：實際符號；`g_acc` 與 `raw_n_pilot_z_norm` 哪個進玩家 obs；Record CSV `g_acc` 是否仍同號。待決定事項：符號處理放在哪一層（`arena/sim.py:484` 加開關、`player_bfm.py` 解封包處正規化、或自動偵測）。本文不提設計。

### 6.2 初始距離與幾何

- **確定**：公告文字與 HOST 常數都支持距離三選一（3000/6000/9000 ft）；arena 預設 `init_dist_choices_ft=(3000,6000,9000)`、同高度、`host_cas` 340，文字上吻合。官方訓練環境（距離 0～12,000 ft、航向／高度／速度全隨機）不是比賽幾何，arena 也沒有對應選項。
- **推論**：換算成公尺為 914／1829／2743 m，其中 3000 ft 的情況開局就落在攻擊範圍上限（3000 ft）的邊界（邊界歸屬未驗證）；兩機共用同一個 `alt` 變數，所以同高度（舊版就如此，Q4 主辦已答同高度）。
- **待實測**：距離是斜距或水平距；航向是否仍平行反向（beam passing）；高度是否仍抽 10,000～20,000 ft；速度的校正空速／真空速。
- 待決定事項：是否要讓 arena 增加官方訓練環境式的全隨機初始化（僅在要用官方 `fine_tuning.py` 或官方環境時才需要）。

### 6.3 計分 preset 是否要改

- **確定**：公告四個權重與 S_kill 公式，arena 的 `official_1003`（10000/100/1）與 `w_base=30000` 已一致（3.3），靜態比對看不出需要改 preset。
- **確定**：官方措辭是「競賽預計使用值」，不是定案；日期來源有衝突（第 1 節）。待決定事項：是否保留舊 preset 作為備案。
- **待實測**：P_t 分母 90 或 180、T_kill 時間原點（差 d 秒影響 100·d 分）、W_base 實際值。

### 6.4 其他

- **確定**：鎖油與收落架 arena 已等價（4.2）。官方 Python 端時序未變（4.3）。
- **確定**：`arena/paths.py:14` 仍指向已被官方移除的 314400000 舊模型；新模型 140800000 可在我方 venv 載入。待決定：是否把新模型加入對手池。
- **推論**：新 HOST 往 `192.168.1.5:8800` 送 UDP，本機測試可能影響 60 Hz 抖動或產生錯誤 log；舊 `Setting.txt` 覆蓋新 exe 不會停止傳送（缺鍵走預設）。
- **推論**：新 HOST 的 exe sha256 與解壓位置改變，Windows 防火牆可能再問一次（`docs/e2e-official-host.md:11` 有舊版的類似紀錄）。

## 7. HOST 對照 11 步進度

| 步驟 | 狀態 | 說明 |
|---|---|---|
| (1) 分開下載 | 已完成 | 新包存 `official/package-2026-10-08/`，sha256 已核對（第 1 節） |
| (2) 舊套件原樣保留 | 已完成 | `official/ai-pilot-materials.zip` 與 repo 內 `AirCombat_Train_Test/` 未動 |
| (3) 檢視新舊差異 | 靜態分析已完成 | 第 2～5 節；HOST 內部算式屬靜態極限 |
| (4) 官方鎖油與起落架實作 | 靜態分析已完成 | 4.1；Python 端逐行追過，未實跑 JSBSim；HOST 端是否每幀鎖油需實際執行新 HOST |
| (5) 本機相容實作是否重複 | 部分完成 | arena 載入舊官方檔故目前不重複（4.2）；一個 tick 的落架時機差未量測 |
| (6) 初始化 | 部分完成 | Python 端完成（4.3）；HOST 的同高度、距離、航向、速度種類需實際執行新 HOST |
| (7) 觀測值語意 | 部分完成 | Python 端與 arena 影響鏈完成（4.3、6.1）；obs[14] 實際符號需實際執行新 HOST |
| (8) 時序 | 部分完成 | Python 端完成（4.3）；HOST 實際送包頻率、`send2IG` 對 60 Hz 抖動需實際執行新 HOST |
| (9) HOST 計分與幾何 | 需實際執行新 HOST | 見下表 |
| (10) parity 測試 | 需實際執行新 HOST | 要以新 HOST 的 Record CSV 與 raw obs 對拍；`tests/test_host_parity.py` 按欄名讀，欄數增加不會壞 |
| (11) 決定留哪些本機相容碼 | 待決定 | 依 (4)～(10) 結果；在新 HOST 實測前，靜態結論是不刪任何相容碼 |

需實際執行新 HOST 的步驟（(4) 的 HOST 端、(6)～(10)）：第一次執行時 Windows 防火牆可能要使用者親自按允許。

步驟 (9) 子項：

| 子項 | 靜態分析狀態 |
|---|---|
| ΣP_t 純逐格加總（不乘 1/60） | 主辦答覆是逐格直加（Q7、Q23）；`reset_scoring_state` 清 `P_total`、`P_count`；加總方式本身看不出來，需實跑 |
| S_kill 與 T_kill 時間原點 | 常數 30000、300 存在，原點未知，需實跑 |
| 回合開始後 state≠2 的 CMD 是否被丟 | Q26 主辦說不接受；exe 內沒找到專屬字串，需實跑（送 state=1 的 CMD 看有無反應） |
| 回合中重啟後 state=1 空窗 | 靜態只知握手字串（Player1 回傳 `player_state=1`、「已在連線模式 player_state=2，視為 READY」）新舊相同；空窗長度需實跑 |
| 重連後 HOST 採用指令的延遲 | 靜態查不到，需實跑（Q28） |
| 幾何 | 距離三選一有常數證據；其餘需實跑（5.5） |

（2026-10-10 註：上表 state 相關的三列都有答案了。10-08 實跑（`docs/host-parity-runtime-2026-10-08.md` §4）：這個 build 在回合開始後也採用 state 0／1 的 CMD，重連的第一包在下一個 tick 就生效。主辦 10-10 答：這一版是測試版，尚未加入限制，正式比賽版只接受 `player_state = 2` 的 CMD（`docs/arena-spec.md` Q29）。）

## 8. 未解問題

1. 新 HOST obs[14] 的實際符號與開局初值（決定 `sim.py:484` 的取負與 `player_bfm.py` 是否要處理）。
2. P_t 角度正規化分母在新 HOST 是 90 還是 180。
3. T_kill 的時間原點；W_base 是否真用 30000；kill 之後回合是否立即結束。
4. `FinalResultCode` 對照表（配對 (1,31)、(2,32)、(1,11)、(2,12) 與整數 5、4 的意義）；常數 `15` 與 `164.04…` 的用途；新版 `calc_angle_distance` 少了 `3000` 的原因。
5. 兩機初始是否真的同高度、距離是斜距或水平距、航向、速度種類。
6. HOST 端油箱是否每幀鎖滿；落架在第一次 `run()` 之前寫入是否維持 0。
7. `send2IG` 的呼叫頻率、目標不可達時的行為，是否有關閉方法。
8. Record CSV 實際欄序（推論至少 65 欄）與 system 欄內容。
9. 日期衝突（第 1 節）並列，待核對。
10. 待使用者決定：符號處理的放置層級；是否把新官方模型加入對手池並更新 `OFFICIAL_MODEL_PATH`；是否把 `AIRCOMBAT_DIR` 換成新版官方檔（換了就不能用 `legacy_fdm` 還原）；是否補官方式全隨機初始化。

## 附：驗證員更正紀錄

- 分析員 B 引用 TASK-STATE 第 126、127 行，實際是第 127、128 行（第 9、10 點）；內容描述正確。
- 分析員 B 說 reward 改動「與公告圖 4～7 一致」過度概括：180 幀與 `num_envs 128` 不在圖裡（4.4 已更正）。
- 分析員 C 的「距離因子常數新舊相同」不含 `3000`（5.2 已更正）。「每幀送 IG」「缺鍵仍送往預設值」是由 docstring 與常數序列推得，沒有看到呼叫迴圈（5.3 已標注）。
- 分析員 A 所列 arena 行號有數行偏移，內容相符；本文引用的行號以驗證員核對版本為準。
