# selfplay 設計說明

賽後從零自訓的 PPO self-play 空戰模型（JSBSim 1.3.1 F-16 1v1）。目標是乾淨、自己寫、物理與規則跟比賽 Host 一致，不追求強度。
本套件是 clean-room：觀測、動作、獎勵、網路、腳本對手都是自己設計的，不讀也不 import 任何第三方或韓國模型相關程式（`tests/test_opponents.py::test_selfplay_never_loads_third_party_agent_modules` 會實際檢查 `sys.modules`）。

## 0. 模組一覽

| 檔案 | 內容 |
|---|---|
| `config.py` | `RewardConfig`／`OpponentMix`／`EnvConfig` 三個 dataclass，所有權重與開關都在這裡 |
| `features.py` | 觀測（44 維）＋共用幾何；`IcdTracker`（部署端自己累計錐內時間） |
| `actions.py` | MultiDiscrete 4×21 → 語意量 → 舵量（經 `arena/agents/directions.py`） |
| `env.py` | `SelfPlayEnv`（gymnasium）；`make_init_infos` |
| `opponents.py` | `straight`、A150、`dive_low`（自寫） |
| `policy.py` | `NumpyPolicy`（SB3 actor 的 numpy 副本，存成 `.npz`）、`PolicyAgent`（部署路徑） |
| `rounds.py` | `play_round`：評估用的一局（與 `arena.match.run_round` 同一個迴圈） |
| `train.py`／`evaluate.py` | 訓練、評估 CLI |

## 1. 物理與規則

- 物理：`arena.sim.DualSim`，未改動。預設 `opening_preset="host_1008"`（10/08 HOST 的開局：HostPlant 建機、整數高度／航向、官方 P2 擺位、CAS 340 kt）。可用 `--opening arena` 切回 arena 開局。
- 規則：每個 60 Hz tick 都跑 `arena.referee.Referee.step`，所以 episode 在比賽會結束的那一個 tick 結束（擊殺：機頭 ±1° 錐、152.4–914.4 m、累積 3 s；墜毀 <50 m；相撞 <15 m 由優勢分高者勝；300 s 到比分數；超 9 G 只扣分）。
- 初始條件：座位（a／b）每局隨機，初始距離由 `ArenaConfig` 的 3000／6000／9000 ft 隨機，高度 10k–20k ft。
- `host_1008` 的 `InitInfo` 由 `env.make_init_infos` 自己從第一筆 ICD obs 組（lat、lon、alt、psi、TAS kt），**不呼叫** `arena.sim.init_infos`：它的 host_1008 分支會 import `player/player_bfm.py`，再連帶 import `arena/agent_spec.py`，後者在 import 時就載入韓國模型相關模組。同理，A150 不經 `agent_spec` 建構（見 §5）。

## 2. 動作（`actions.py`）

- 決策 10 Hz，每個動作維持 6 個 60 Hz tick（`ACTION_REPEAT=6`）。
- `MultiDiscrete([21,21,21,21])`：滾轉、俯仰、方向舵、油門。
- 先換成語意量：滾轉 >0＝向右滾、俯仰 >0＝拉桿（機頭上仰）、方向舵 >0＝機頭向右、油門 ∈[0,1]。前三軸 `u = sign(x)·|x|^1.5`（x 為 −1…1 的 21 階；中央附近解析度較細，第一階 ≈0.03，用來追 ±1° 的錐）；油門線性。
- 再換成舵量，正負號只用量測過的常數：`aileron = AILERON_ROLL_SIGN·roll`、`elevator = ELEVATOR_PULL_SIGN·pitch`、`rudder = RUDDER_YAW_SIGN·yaw`。測試用實機（DualSim）驗證：拉桿 → theta 上升、obs G 上升；右滾 → p>0；右舵 → 航向增加；油門 20 階 vs 0 階 → 速度差 >20 fps。

## 3. 觀測（`features.py`，44 維 float32）

原則：觀測只用比賽 player 真的收得到的資料——26 維 ICD obs（自機完整狀態；敵機只有 lat/lon/alt 與 NED 速度）——加上 player 自己能記帳的四個量（自機錐內時間、敵方威脅時間代理值、經過時間、上一個動作）。所以同一份 `observe()` 直接用在 HOST 部署（`PolicyAgent`），`tests/test_policy.py` 驗證部署路徑與 env 在同一局的 300 個決策完全一致。

| 群組 | 維度 | 內容與正規化 |
|---|---|---|
| 自機姿態／能量 | 14 | sin/cos roll、pitch/90、alt/5000−1、離地高度 `clip((alt−50)/500,0,2)−1`、爬升率/100、離地時間 `(h/下降率)/30`（爬升時=1）、TAS/200−1、p/3、q/1.5、r/1、G/9、alpha/20、beta/10 |
| 上一個動作 | 4 | 語意量（油門換成 [−1,1]） |
| 相對幾何（自機機體座標） | 23 | LOS 單位向量（3）、log10(d/100)/2、d/3000、是否在 152.4–914.4 m（0/1）、相對速度/200（3）、敵機速度/300（3）、接近率/200、ATA/180、`clip(ATA/10,0,1)`（錐附近細解析）、AA/180、威脅細解析、高度差/1000、敵機離地高度、敵機爬升率、慣性系 LOS 角速度/0.3（3） |
| 分數／時間 | 3 | 自機錐內時間/3、敵方威脅時間代理/3、剩餘時間/300 |

- 全部 clip 在 [−5,5]（實際多半 ±3 內）。不放絕對航向與經緯度：物理對航向不變，放了只會讓策略記住無意義的東西。
- 座位對稱：相對位置以「自機」為原點做 flat-earth（與 `arena/geometry.py` 同公式）。測試把兩機初始狀態與座位對調，學習者在 b 座看到的觀測與在 a 座逐步相同（atol 1e-4），獎勵也相同（atol 1e-3）。
- AA 與威脅角：player 收不到敵機姿態，只能用敵機**速度向量**代替機頭。
- **已知限制（重要）**：任務要求放「雙方已累積的錐內時間」。自機的可以精確重現（`IcdTracker` 用自機姿態＋位置，與裁判同法）；**敵方的真實錐內時間 player 無從得知**（要敵機姿態）。所以觀測裡的敵方欄位是代理值：敵機速度向量對準我、5° 內、在射程帶的累計時間（`EnvConfig.proxy_cone_deg`）。訓練與部署用同一個代理值，沒有 train/deploy 落差；代價是它不是規則上的那個數字。獎勵（只在訓練用）則用裁判的真值。

## 4. 獎勵（`config.RewardConfig`，學習者視角，每個決策步）

| 項目 | 公式 | 預設權重 | 性質 |
|---|---|---|---|
| 錐內時間 | `w_cone·(ΔT_att_自 − ΔT_att_敵)/3` | 2.0 | 零和 |
| 勝負（擊殺、敵墜毀） | ±`w_win` | 10 | 零和 |
| 時間到 | `w_timeout·(0.5·sign(ΔS)+0.5·tanh(ΔS/20000))`，ΔS＝雙方比賽總分差 | 5 | 零和 |
| 超 9 G | `−w_g_over·Δ(超 9 G 秒數)` | 0.5 | 只罰自己 |
| 自己墜毀 | 額外 `−w_crash`（在 −w_win 之外） | 10 | 只罰自己 |
| 相撞 | 只給 `−w_collision`，不加 ±w_win（不論裁判判誰勝；裁判結果仍照記在評估統計） | 15 | 只罰自己，永遠為負，且比被擊落（−10）更差，避免快輸時去撞 |
| 角度 potential | `Φ = w_angle·(ATA_敵 − ATA_自)/180` | 0.5 | 零和 shaping |
| 瞄準 potential | `Φ = w_aim·rs(d)·(e^{−ATA_自/5°} − e^{−ATA_敵/5°})` | 0.5 | 零和 shaping |
| 距離 potential | `Φ = w_range·rs(d)·((1−ATA_自/180)² − (1−ATA_敵/180)²)`，`rs(d)=exp(−((d−530)/900)²)` | 0.3 | 零和 shaping |
| **低空危險 potential** | `Φ = −w_low·danger`，`danger = low·(0.25+0.75·desc) + tti`；low＝離地高度低於 600 m 的比例、desc＝下降率/60 m/s、tti＝離地時間低於 10 s 的比例（各 clip 到 [0,1]） | 2.0 | 只罰自己 |

- 相撞不給勝負項：若照裁判判勝給 +10−5=+5，分數領先時去撞機會比打到時間到（最多 +5、通常更少）還划算，等於鼓勵撞機。`w_collision` 取 15（> `w_win`）：若小於 10，快被擊落時去撞反而少扣分（驗收發現，2026-11-08 由 5 改 15）。
- shaping 一律 `γ·Φ(s') − Φ(s)`，終局 Φ=0，γ 與 PPO 相同（0.995），理論上不改變最優策略，只加速學習。
- 低空項是針對決賽輸法（被引到低空撞地）：高度低且下降快時持續扣分，下降到 600 m 以下就開始有梯度，比只在墜毀時給一次重罰早很多。測試驗證：從 610 m 起，3 秒俯衝（俯仰第 4 階）累積的回報明顯低於平飛（實測 −1.57 vs +0.008；測試門檻差 0.5）。
- 角度用機頭姿態（裁判真值），只在獎勵用；觀測不用。

## 5. 對手池（`opponents.py`、`env._sample_opponent`）

每局依 `OpponentMix` 抽一個（預設 selfplay 0.5、A150 0.25、dive_low 0.2、straight 0.05，CLI `--opp-mix` 可改）：

- **selfplay**：`out/<run>/pool/snap_*.npz` 的歷史快照（訓練每 `--snapshot-every` 步存一份；開訓時先存隨機初始策略，池子不會空）。`latest_frac=0.5` 機率抽最新，否則均勻抽歷史。快照對手用和學習者相同的觀測碼、10 Hz、預設隨機取樣動作（多樣性）。worker 每 5 局重掃目錄，LRU 快取 16 個。
- **A150**：`bfm_v1` 的 A150 參數組。spec 字串從 `arena/agent_spec.py`（`_V1_BASE_0929B`）與 `tools/preflight.py`（`FALLBACK_A150_SPEC`）當資料抄過來，自己套 override；測試用 `ast` 讀兩個原檔（不 import、不執行）確認字串仍相同。
- **dive_low**（自寫）：開局把目標高度抽在 150–400 m，用「升力向量對準期望方向＋拉 G」的導引俯衝下去，在低空追擊（2.5 km 內垂直方向往敵機混合）；自帶地面保護（高度或 6 s 預測高度 <170 m → 改平拉起）。實測三個 seed 都在 22–33 s 內降到 400 m 以下；地面保護調整前它對 smoke 策略 28 局自己摔 4 次，調整後 0 次（scratchpad 診斷）。
- **straight**：`arena/agents/straight.py`。

## 6. 網路與 PPO 超參數（`train.py` 預設）

- SB3 PPO，`MlpPolicy`，pi／vf 分開兩層 256（Tanh）。觀測已手動正規化，不用 VecNormalize（快照與部署才能只帶 actor 權重）。
- `n_envs=16`、`n_steps=1024`、`batch=4096`、`n_epochs=5`、`lr=3e-4`、`gamma=0.995`（決策 10 Hz → 有效視界約 20 s）、`gae_lambda=0.95`、`clip=0.2`、`ent_coef=0.005`（MultiDiscrete 4×21 初始熵約 12）、`vf_coef=0.5`、`max_grad_norm=0.5`。
- `device=cpu`：實測 16 env 時 CPU 3,300 steps/s，CUDA 2,653 steps/s（rollout 每步都要搬 GPU，MLP 太小吃不到 GPU 好處）。

## 7. 吞吐實測（AMD Ryzen 7 9700X，8C/16T）

| 量測 | env-steps/s（扣啟動） | 來源 |
|---|---|---|
| 單一 env，對 straight／A150 | 1,350／789 | scratchpad `vecbench.py` |
| SubprocVecEnv 純 rollout，混合腳本對手，12／16／24／32 env | 4,707／5,206／5,113／5,225 | 同上（16 env 以上 CPU 飽和） |
| 訓練 smoke s00（16 env，50.8 萬步） | **3,444** | `out/smoke/throughput_s00.json` |
| 訓練 smoke s01 續訓（16 env，11.5 萬步） | **3,587** | `out/smoke/throughput_s01.json` |
| 訓練 probe CPU／CUDA（16 env，16.4 萬步） | 3,300／2,653 | `out/probe-*/throughput_s00.json` |

- **1 億步 ≈ 1e8 / 3,444 ≈ 29,000 s ≈ 8.1 小時**（以 3,587 算 7.7 小時）。A150 比例越高越慢（A150 每 tick 約 70 µs）。
- 純 rollout 上限約 5,200 steps/s，所以 PPO 更新加上主程序推論約占三成五。
- 每步時間主要花在：`Referee.step` 每 tick 約 38 µs（×6，numpy 小向量運算）、JSBSim 兩機約 23 µs/tick、A150 約 70 µs/tick。**可選的加速**：寫一個純 `math` 版、與 `arena.referee` 逐 tick 比對結果完全一致的裁判，估計可再快 25–30%；這一輪為了「規則就是 arena 那份」沒做。

## 8. 建議的正式實驗參數

```
.venv/Scripts/python.exe selfplay/train.py --run sp-v1 --total-steps 100000000 \
  --n-envs 16 --n-steps 2048 --batch-size 8192 --n-epochs 5 --lr 3e-4 \
  --gamma 0.995 --gae-lambda 0.95 --clip-range 0.2 --ent-coef 0.005 --net 256,256 \
  --snapshot-every 1000000 --save-every 2000000 \
  --opp-mix selfplay=0.5,a150=0.25,dive_low=0.2,straight=0.05,latest_frac=0.5 --device cpu
```

- 理由：16 env 已飽和 CPU；`n_steps=2048` 讓每次更新 32,768 筆樣本（每局最長 3,000 步，一次 rollout 約涵蓋 11 局完整長度），`batch=8192` → 每 epoch 4 個 minibatch，更新成本占比較小；快照每 100 萬步 → 1 億步約 100 個歷史對手。
- 預估 8 小時上下。建議每 1,000 萬步跑一次 `evaluate.py --games-per-seat 10`，看三個腳本對手的勝率、自己墜毀數、最低高度；若對 dive_low 自己墜毀數不降，先調高 `w_low` 或 `low_alt_threshold_m`。

## 9. smoke 結果（只是管線驗證，模型很弱）

- 訓練 62.3 萬步（50.8 萬＋續訓 11.5 萬）。後段（≥40 萬步）的訓練 episode：自己墜毀明顯減少（前 25 萬步 136/318 局 → 後段 3/105 局），對 straight 10/10 時間到勝。
- 評估（`out/smoke/eval_smoke_latest.md`，決定性策略、每對手 8 局）：straight 5 勝 3 負（3 負都是自己墜毀）、A150 0 勝 8 負（5 次被擊殺）、dive_low 0 勝 8 負（6 次自己墜毀）。決定性策略的墜毀比訓練中的隨機策略多，正是低空危險項要在正式訓練裡解決的事。
- 註：smoke 訓練時的 dive_low 還是調整地面保護前的版本；評估用的是現在的版本。

## 10. sp-v1 結果與 sp-v2 修改（2026-11-08）

**sp-v1**（§8 參數，13:17 啟動，20:37 在 9,047 萬步手動停止，最後存檔 `out/sp-v1/checkpoints/ppo_000090000000.zip`）：
- 訓練 episode（約 3.2 萬局）：自己墜毀 18%→0%、被 A150 擊殺 72%→約 1%，但**全程我方擊殺 0 次**，單局錐內時間最多 0.42 s（擊殺要 3 s）。
- 評估 88M（`out/eval_sp1_88M/`，決定性，每對手 20 局）：straight 16 勝 4 負（4 負都是自己墜毀、0 擊殺）；A150、dive_low 各 0 勝 20 負，全部時間到、分數輸。
- 診斷：策略 entropy 全程 11.2–11.5（4×ln21 = 12.18 是完全均勻），9,000 萬步後動作仍接近亂數；攻擊訊號只有 1° 錐，幾乎碰不到，shaping 是 potential 型，對最優策略沒有偏向。學到的是「活下來＋躲」。

**sp-v2 修改**（新欄位預設 0＝sp-v1 行為；測試 `tests/test_reward_v2.py`）：
- `w_pursuit`（每秒）：`(aim_c(己) − aim_c(敵))`，`aim_c = exp(−ATA/scale) × 距離因子`。**不是** potential，刻意偏向「機頭對準敵機」。scale 從 30° 線性收到 5°（`pursuit_anneal_steps`，train.py 每次 rollout 用 `set_progress` 推全域步數）。距離因子在 530 m 內為 1、外面 `exp(−((d−530)/3000)²)`（開局 2–3 km，原本的 `range_soft` 在那裡幾乎是 0）。
- `w_pos_dense`（每 p·s）：Referee R17 位置優勢積分的差，等於把時間到的判分改成逐步給。
- 隨機策略校準（`scratchpad/calib.py`）：每局 pursuit 積分約 0 到 −17、位置優勢積分約 −45 到 +2 → 取 `w_pursuit=0.02`、`w_pos_dense=0.1`，每局量級數個單位，低於 `w_win`=10。
- `ent_coef` 0.005→0.001；對手比例改為 selfplay 0.4、a150 0.25、dive_low 0.15、straight 0.2（多給容易打的對手）。

## 11. sp-v2 結果（2026-11-09，verifier 已重驗）

訓練：`--run sp-v2`（§10 參數），11/08 20:51 → 11/09 04:47，100,007,936 步，3,539 步/s。entropy 11.9→1.76；60M 起才出現擊殺，90M 後訓練 episode 對 straight／A150／dive_low 擊殺率約 100%／83%／82%。self-play 局的相撞後段約 9%、自墜約 18%（尚未處理）。

評估（決定性、部署路徑 `PolicyAgent`、host_1008、300 s、seed 0、兩座位各 10 局）：

| 對手 | sp-v1 88M | sp-v2 90M | **sp-v2 100M** |
|---|---|---|---|
| straight | 16 勝 4 負，0 擊殺（4 負自墜） | 20 勝，20 擊殺 | **20 勝，20 擊殺** |
| A150 | 0 勝 20 負（時間到） | 20 勝，15 擊殺 | **20 勝，20 擊殺** |
| dive_low | 0 勝 20 負（時間到） | 18 勝，16 擊殺，2 自墜 | **20 勝，20 擊殺** |
| 韓國 `korea_gylee20k_rg`（只當評估對手） | — | — | **7 勝 13 負** |

- 韓國對打細節（`out/eval_korea/`；腳本在 scratchpad `korea_eval/run_korea_eval.py`，`selfplay/` 不含任何韓國程式）：我方擊殺 1、被擊殺 9、我方墜地 2、韓方墜地 1、相撞 1（判韓方勝）、時間到 6。7 勝中 5 場是時間到分數勝、1 場韓方墜地、1 場擊殺。平均錐內時間 我 0.29 s／韓 1.86 s。對照：韓國 vs A150 4-0 全擊殺。
- 限制：arena 是我方仿 Host 的平行實作，不是比賽 Host exe；sp-v2 在這個環境訓練、韓國模型經觀測轉接（與決賽部署相同）；約 3 局疑似雙方平飛僵持、時間到 sp-v2 分數勝；雙方決定性，只有 10 種開局 × 2 座位。
- 結論：自訓模型能穩定擊殺我方賽前的腳本對手（含備援候選 A150），但對決賽用的韓國冠軍模型仍明顯較弱（擊殺 1 vs 9）。

## 12. sp-v3：韓國模型陪練（2026-11-09 使用者裁決）

使用者要「最強的模型」，並選擇讓韓國公開模型當陪練對手。**從 sp-v3 起，selfplay 不再是 clean-room**；對外必須寫「自訓，以韓國公開模型 `korea_gylee20k_rg` 當陪練對手之一」。sp-v1、sp-v2 從未載入韓國程式。

- `sparring.py`：唯一碰第三方的模組，只在抽到 `korea` 對手時才 lazy import `arena.agent_spec.build_light_agent("korea_gylee20k_rg")`（npz＋numpy 推論，無 .pt、無 torch.load）。`korea=0` 的 run 仍不載入任何 korea 模組（`tests/test_opponents.py` 的 sys.modules 檢查）。
- `run_segments.py`：用到 korea 的訓練一律在 `tools/safe_run.py` 的 Job Object 裡跑；safe_run 逾時上限 3,600 s，所以切成每段 `--segment-steps`（預設 500 萬步，約 35 分鐘）的 resume 鏈，任何一段非 0 結束就停（重跑同一指令即續）。
- 新設定（預設皆為 sp-v2 行為）：`OpponentMix.korea`、`OpponentMix.pfsp_power`（歷史快照以 (1−p)^k 加權，p＝這個 worker 對該快照的勝率，先驗 1/2）、`RewardConfig.w_prox`（每秒 −w_prox·max(0, 1−d/150 m)，只罰自己）。train.py 新增 `--init-from`（新 run 複製 policy＋value 權重）、`--pursuit-progress-offset`、`--w-prox`。
- sp-v3 參數：從 sp-v2 100M 熱啟動；對手池預載 sp-v2 60M–100M 每 2M 一個快照（檔名 `a_v2_snap_*`，排序在新快照之前，「最新」永遠是 sp-v3 自己）；`selfplay=0.45, korea=0.35, a150=0.05, dive_low=0.1, straight=0.05, latest_frac=0.3, pfsp_power=2`；lr 2e-4、ent 0.001、w_prox 0.5、pursuit scale 固定 5°（offset 1e9）。
- 評估：韓國模型同時是訓練對手，所以「對韓國勝率」不再是獨立的泛化指標，只代表對這個特定對手的強度；另看對 sp-v2 100M（也在對手池裡，只能看「有沒有退步」）與腳本對手的成績。

## 13. sp-v3 結果（2026-11-09，verifier 已重驗：7/7 通過，韓國 6 局 safe_run 重跑 0 不符）

訓練：08:11 啟動，20:04 結束，100,007,936 步，20 段（每段 500 萬步、約 35 分鐘、`[safe_run] verdict=ok`、job 峰值 24.2 GB）。final `out/sp-v3/checkpoints/ppo_000100007936.zip`。第一次啟動（08:01）因 safe_run job 上限 24 GB 不夠在 08:07 OOM、0 checkpoint，殘骸在 `out/sp-v3-dead-oom/`。

訓練 episode 對韓國陪練的走勢（`out/sp-v3/episodes.csv`，含探索噪音）：勝率 0–5M 39% → 20M 起約 76–86%（95–100M 83%）；被擊落 40% → 20M 起 3–10%（95–100M 5%）；擊落 7% → 20–25M 跌到 1–2%（只守不攻），之後在 4–19% 之間起伏、55M 起多在 7–19%（95–100M 12%）；我方錐內時間 0.07 s（20M）→ 0.5–0.7 s（70M 起）、韓方 0.3–0.4 s；相撞 4% → 0.5–2.6%；自墜 1–3%。self-play 對歷史快照勝率一路 50–67%（PFSP 持續挑打得贏的對手），擊殺幾乎為 0。

正式評估（決定性、host_1008 開局、300 s、seed 0、每對手 10 種子 × 2 座位＝20 局）：

| 對手 | W-L | 擊落 | 被擊落 | 我方墜地 | 敵方墜地 | 相撞 | 超時 | 檔案 |
|---|---|---|---|---|---|---|---|---|
| straight | 20-0 | 20 | 0 | 0 | 0 | 0 | 0 | `out/eval_sp3/eval_ppo_000100007936.md` |
| A150 | 20-0 | 19 | 0 | 0 | 0 | 0 | 1 | 同上 |
| dive_low | **18-2** | 17 | 0 | **2** | 0 | 0 | 1 | 同上 |
| `korea_gylee20k_rg` | **18-2** | 5 | 0 | 0 | 1 | 2（皆判我方輸） | 12 | `out/eval_korea/sp3_100M_vs_korea_gylee20k_rg.md` |
| sp-v2 final（`ppo_000100007936`） | 13-7 | 0 | 0 | 4 | 6 | 2（皆判 sp-v2 輸） | 8 | `out/eval_sp3/sp3_100M_vs_sp2_100M.md` |

註：§11 與「sp-v2 對韓國 7-13」用的是 sp-v2 的 `ppo_000100000000.zip`（sha256 2bfbd77f…），上表對打用的是 sp-v2 最後一個存檔 `ppo_000100007936.zip`（16fd9be0…），差 7,936 步、權重不同，兩者都稱「sp-v2 100M」但不是同一份。

對韓國：sp-v2 是 7-13（擊落 1、被擊落 9、錐內 0.29 vs 1.86 s），sp-v3 是 18-2（擊落 5、被擊落 0、錐內 0.80 vs 0.29 s）。兩敗都是 72 s 左右的相撞（seat a，判我方輸）。12 局超時勝裡 10 局雙方錐內都是 0，是靠位置分贏。座位 b 10-0，座位 a 8-2。

**注意事項**
1. 韓國模型是 sp-v3 的訓練對手（35%），18-2 是「對這個特定對手」的強度，不是獨立泛化指標；真正的泛化證據只有腳本對手（但 sp-v2 已經 60/60）。
2. **dive_low 退步**：sp-v2 `ppo_000100000000` 是 20/20、0 墜地（§11），sp-v3 輸 2 局都是追低空敵機自己撞地（最低 49 m，錐內已累積 2.1 / 2.7 s）。這正是決賽 R16 輸掉的型態，sp-v3 沒有修好反而變差一點；原因推測是 w_prox 之外沒有低空懲罰加碼，而韓國陪練常把纏鬥帶到 100–300 m。
3. 對 sp-v2 的 20 局裡 10 局以墜地結束（雙方各一半左右），兩個模型互打時都會被拖到極低空；13-7 只能說「沒退步、略勝」，樣本小。
4. 兩個相撞敗局：w_prox 把訓練中的相撞壓到 1–2%，評估仍出現 2/20；相撞判責規則見 referee。
5. 其餘同 §11：arena 非真 Host exe、韓國觀測走轉接層、樣本 20 局。

**對外說法**：sp-v3 是賽後自訓模型，訓練時以韓國公開模型 `korea_gylee20k_rg` 當陪練對手之一（非 clean-room）；決賽使用的是韓國公開模型＋我方整合，不是 sp-v3。

## 14. sp-v4：低空自墜修正（2026-11-09 22:26 啟動）

sp-v3 唯一退步是追低空敵機自己撞地（dive_low 2/20，與決賽 R16 相同型態）。既有的 `w_low` 是 potential shaping（理論上不改變最優策略，只加速學習），所以 sp-v4 加一個**非 potential** 的稠密低空懲罰，刻意改變最優解：

- `RewardConfig.w_alt`（每秒）、`alt_threshold_m`（300 m）：`reward -= w_alt · Δt · low_altitude_danger(own alt, 下沉率; 300 m, 60 m/s, 10 s)`，danger ∈ [0, 2]，平飛在 300 m 以上為 0，低且下沉越快越大、快撞地（time-to-floor < 10 s）再加一段。只罰自己、terminal 步不扣（與 w_prox、w_pursuit 同規則）。w_alt = 1.0 時最壞 −2/s，與 w_cone 的錐內 +2/s 同量級：在 150 m 平飛約 −0.1/s，不會禁止低空打，只禁止低空俯衝。
- 對手比例：dive_low 0.10 → 0.25（誘低對手），selfplay 0.35、korea 0.30、a150 0.05、straight 0.05；PFSP、latest_frac 同 sp-v3。
- 從 sp-v3 final 熱啟動，3,000 萬步 6 段；對手池預載 sp-v2 與 sp-v3 的 60M–100M 快照（`a_v2_snap_*`、`a_v3_snap_*`，都排在 `snap_*` 之前）。
- 程式：`config.py`、`env.py::_alt_danger`、`train.py --w-alt/--alt-threshold-m`、`tests/test_v4.py`（精確值、只罰自己、高空平飛為 0）。預設 0 ＝ sp-v3 行為。
- 評估同 §13 三組，另加對 sp-v3 final 20 局。成功標準：dive_low 20/20 且 0 自墜、對韓國不低於 sp-v3 太多（韓國仍是訓練對手）、對 sp-v3 不輸。

### 14.1 sp-v4 結果（2026-11-10；02:04 結束，30,015,488 步，6 段全 exit=0、peak_job 24.1 GB）

全部 host_1008、300 s、seed 0、10 局/座位。final = `checkpoints/ppo_000030015488.zip`；另評中途快照 10M（`ppo_000010000000.zip`）與 20M。

| 對手 | sp-v3 final（§13） | sp-v4 final 30M | sp-v4 10M |
|---|---|---|---|
| straight | 20-0（20 擊落） | 20-0（20 擊落） | 20-0（20 擊落） |
| a150 | 20-0（19 擊落） | 20-0（17 擊落、3 超時） | 20-0（18 擊落） |
| dive_low | 18-2（17 擊落、**自墜 2**） | **20-0（20 擊落、自墜 0、最低 705 m）** | **20-0（17 擊落、自墜 0、最低 431 m）** |
| 韓國 `korea_gylee20k_rg` | 18-2（擊落 5、被擊落 0、錐內 0.80 vs 0.29 s） | **13-7（擊落 0、被擊落 3、超時 17、錐內 0.02 vs 0.73 s）** | 16-4（擊落 3、被擊落 1、敵墜 1、錐內 0.51 vs 0.43 s）；20M 快照 15-5（擊落 1、被擊落 2） |
| sp-v3 final | — | **0-20（20 局全超時位置分輸；我方最低 291–330 m、sp-v3 75–140 m）** | 18-2（20 局全超時，錐內 0.57 vs 0.00 s） |
| deck_bait（保留） | 6-14（自墜 13） | 9-11（擊落 2、**自墜 10**、敵墜 3） | 14-6（**自墜 6**、敵墜 4、超時 10） |
| boom_zoom（保留） | 20-0（1 擊落） | 20-0（4 擊落、1 相撞判贏） | 20-0（2 擊落） |
| evader（保留） | 20-0（0 擊落） | 20-0（1 擊落） | 20-0（2 擊落） |
| turn_fighter（保留） | 19-1（17 擊落、自墜 1） | 20-0（18 擊落、自墜 0） | 20-0（16 擊落、自墜 0） |

Elo（`out/elo_v234/`，9 份快照互打、每對 5 seed × 2 座位 = 360 局）：sp-v2 80M 1630（自墜 19）、sp-v3 final 1612（自墜 6）、sp-v3 60M 1603（9）、**sp-v4 10M 1585（自墜 0）**、sp-v2 final 1467（22）、sp-v4 20M 1441（0）、sp-v2 60M 1432（22）、sp-v3 80M 1379（19）、**sp-v4 final 1351（1）**。

檔案：`out/eval_sp4/`（腳本、10M 全對手、對 sp-v3 兩份）、`out/eval_korea/sp4_*_vs_korea_gylee20k_rg.*`（30M／20M／10M）、`out/eval_holdout/eval_sp4_30M_holdout.*`。

結論：
1. **目標達成一半**：dive_low 與 turn_fighter 自墜歸零且全勝；但 deck_bait（90–160 m 連續低飛）final 仍自墜 10/20，10M 快照 6/20——w_alt 讓它少去低空，去了還是會撞。
2. **w_alt = 1.0 太重，越訓越被動**：對韓國 10M 16-4 → 20M 15-5 → 30M 13-7，擊落 3 → 1 → 0；對 sp-v3 final 0-20。final 在對韓國的多數局指令標準差只剩 [0.37, 0.04, 0.13, 0.0]（幾乎平飛），最低高度 350–380 m，貼在 300 m 門檻上方不下去；韓國模型與 sp-v3 都在 75–300 m 纏鬥（對 sp-v3 那 20 局其最低 75–140 m），門檻 300 m 等於禁止交戰。§14 原估「150 m 平飛約 −0.1/s」低估了量級：只要跟著低對手待在門檻以下，danger 就持續非零，粗估 0.3 × 300 s ≈ 90，遠超 w_win 10（w_alt 的逐局貢獻未另外記錄，這是由公式推算，不是量測）。
3. **Elo 不是單調的**：sp-v3 80M 低於 60M 與 final，sp-v2 80M 高於 final；每代的訓練曲線都有起伏，選模型要靠評估不能靠「最後一個」。
4. **目前最佳「不墜地」候選是 sp-v4 10M**（Elo 第 4 但 80 局 0 自墜；對韓國 16-4、對 sp-v3 18-2、dive_low 20-0）；最強但會墜的是 sp-v3 final。
5. **（11/10 作廢，改走 §16）** 原建議：下一代以 sp-v4 10M 熱啟動，w_alt 降到 0.2–0.3、`alt_threshold_m` 降到 150（只禁 150 m 以下與快撞地的俯衝，不禁低空交戰），並一併加 §15.3／§15.4（w_kill、w_idle、opening_mix）；§15.5 的 exploiter 目標改為 sp-v4 10M 或 sp-v3 final，而非 sp-v4 final。

## 15. 階段 2：超越「對韓國 18-2」（2026-11-09 使用者「都做」）

使用者問：對韓國模型已近全勝，還有什麼可改進？只靠 self-play 能變強嗎？回答與依據：

- 18-2 的內容是 5 擊落＋12 超時（其中 10 局雙方錐內皆 0，靠位置分）；韓國模型佔訓練對手 35%，不是獨立指標。
- self-play 單獨可以變強（sp-v2 就是純 self-play＋腳本練出 60/60 與對韓國 7-13 的），但已出現典型的**防守僵持**：sp-v3 對自己的快照勝率 50–67%、擊殺 ≈0、雙方錐內 ≈0.05 s；對 sp-v2 20 局 0 擊殺、10 局墜地。self-play 也可能**循環**而非進步，要用全快照互打的 Elo 檢查遞移性。
- 不需要更強的外部對手，但需要「不一樣」的對手與一把獨立的尺。兩者都自己造。

### 15.1 保留測試對手（`holdout.py`，永不訓練）
deck_bait（90–160 m 低空＋±50° 擺動，決賽對手型）、boom_zoom（高 1.2 km、2.5 km 內俯衝穿越、後拉起）、evader（全油門逃逸＋±45° 擺動，測「能不能收頭」）、turn_fighter（純追蹤最大 G、1.5–3 km 高度）。共用 DiveLowAgent 的向量導引律。`OpponentMix`／`build_scripted` 不認識這些名字，env 無法建出；只有 `evaluate.py` 會建。實飛對 A150 300 s 兩座位皆不自墜。

### 15.2 Elo（`elo.py`）
快照兩兩對打（每對 N 個 seed × 兩座位，PolicyAgent 決定性），Bradley-Terry MM 估計 → Elo（平均 1500）；`games.jsonl` 增量，可加快照重跑。用途：確認 v2→v3→v4→v5 是遞移進步，不是循環。

### 15.3 僵持獎勵（`w_kill`、`w_idle`）
`w_kill`：學習者以擊殺獲勝時終端再加（敵方墜地／超時不加）。`w_idle`：雙方 ATA 皆 > `idle_ata_deg`（30°）時每秒扣（非 potential、只扣學習者、terminal 不扣）；學習者在追（自己 ATA 小）時為 0，所以只罰「互相迴避」。

### 15.4 開局多樣化（`EnvConfig.opening_mix`）
每局依比例抽 host_1008／beam_passing／head_on／offensive／defensive；後兩者是 arena 既有的 RL 幾何（1–2.5 km、後半球 ±30°，相對座位 a；學習者座位隨機所以攻守各半）。env 換開局時同時換 ArenaConfig／DualSim／Referee（DualSim 是輕包裝，FDM 在 reset 才建，無額外記憶體）。**評估一律仍用 host_1008。** outcome／episodes.csv 多 `opening` 欄。

### 15.5 計畫（CPU 一次只跑一個訓練；**第 2、3 步 11/10 作廢，改走 §16**）
1. sp-v4 結束 → 三組評估＋保留對手（sp-v2/v3/v4 各 4×20 局建立基準）＋Elo（v2/v3/v4 60M–100M 快照）。
2. Exploiter：凍結 sp-v4 final 當唯一對手（pool 只放它、`--snapshot-every` > total 不加自己的快照、`latest_frac=1`），從 sp-v2 100M 熱啟動（不同血統），2,000–3,000 萬步。exploiter 勝率 > 50% 即找到洞。
3. sp-v5 league：對手池 = v2/v3/v4 快照＋exploiter 快照（PFSP）＋korea＋腳本；`opening_mix host_1008=0.5,offensive=0.2,defensive=0.2,head_on=0.1`；`w_kill 5`、`w_idle 0.3`、w_alt 同 sp-v4；5,000 萬–1 億步。
4. 真 Host 驗證：`arena/agent_spec.py` 加 `selfplay:model=<npz>` builder（純 numpy），用 `runs/korea-exe-p2-2026-11-02/run_exe_korea_p2.py` 的 driver 跑官方 `JSB_host_GUI_publish.exe`，先 P1 對內建 P2、再雙 player。

**15.1 基準結果（11/09 23:10，host_1008、20 局/對手，`out/eval_holdout/`）**

| 對手 | sp-v2 100M | sp-v3 final |
|---|---|---|
| deck_bait | 18-2（0 擊落、**我方墜地 2**、敵墜 4、超時 14） | **6-14（我方墜地 13**、敵墜 4、超時 3） |
| boom_zoom | 20-0（3 擊落、17 超時） | 20-0（1 擊落、19 超時、最低 198 m） |
| evader | 20-0（0 擊落、20 超時、平均錐內 0.29 s） | 20-0（0 擊落、20 超時、平均錐內 0.30 s） |
| turn_fighter | 20-0（16 擊落） | 19-1（17 擊落、**我方墜地 1**） |

兩個結論。(1) **sp-v3 對低空誘餌嚴重退步**：13/20 自己撞地，多數撞地時錐內時間為 0（連優勢都沒拿到就跟下去）。標準評估（腳本三對手＋韓國）只看到 dive_low 2/20，保留對手把真正的規模量出來了；這正是決賽 R16 的輸法。韓國陪練把纏鬥帶到低空是主因，sp-v4 的 w_alt 就是針對這個。(2) **兩代都「收不了頭」**：對 evader 全部超時、0 擊落、平均錐內 0.3 s，只靠位置分贏；sp-v5 的 w_kill／w_idle 針對這個。

## 16. 方向檢討與 sp-v5（2026-11-10，使用者「做」）

§14.1 結論 5 與 §15.5 的第 2、3 步**作廢**：不再沿 sp-v2→v3→v4 熱啟動鏈補獎勵。改走三步：(1) 先做固定量尺，不訓練；(2) 新血統 sp-v5 從頭訓練，一次改三個設定；(3) sp-v5＋保護與現任最佳候選用同一把尺比，沒贏就不換。

依據：低空習慣在沒有韓國模型的 sp-v2 自我對弈就出現（勝場 28–52% 靠敵機墜地、擊落 ≤ 4%，`out/analysis_lowalt/`）；sp-v3 對陪練過的 20k 明顯強於沒看過的 46k（overfit 跡象）；sp-v4 的 w_alt 補丁修掉一種墜法、換來被動。20 局評估的誤差太大，選模型一律改用下面的 gate。

### 16.1 地面保護（`guard.py`）

規則式、不經學習。`alt < floor` 或 `alt − v_down × look_ahead < floor` 時接管：機翼改平、目標 8 G（|roll| > 90° 時先 1 G）、油門全開。預設 floor 100 m、look-ahead 5 s。部署用 `GuardedAgent(PolicyAgent)`；拉起律與 `holdout._steer` 的地面保護逐位元一致（`tests/test_gate.py`）。

已知極限（verifier 確認是設計限制，不是 bug）：只用當下下降率線性外推，近垂直俯衝（俯仰 < −75°、下降率 > 300 m/s）或低空倒飛急拉（下降率 2 秒內暴增）時 5 s 太晚；改平約需 1.5 s；G 迴路只有 P 項（穩態約 6.2 G）。反事實：look-ahead 8 s 或 floor 200 m 可救回 deck_bait 的兩次墜地。**使用者 11/10 決定維持 100 m／5 s**，等 sp-v5 的 gate 結果仍有自墜問題再調。

### 16.2 固定量尺（`gate.py`）

12 個對手 ×（50 seed × 2 座位）= 每個候選 1,200 局，host_1008、300 s，Wilson 95% 區間。對手：基本三種（straight、a150、dive_low）、保留四種（deck_bait、boom_zoom、evader、turn_fighter）、韓國兩個（`korea_gylee20k_rg`、`korea_gylee46k_rg`，後者從未進過訓練）、參照三個（sp2_final、sp3_final、現任最佳 sp4_10M＋保護）。

門檻寫死在 `GateSpec`，共 16 條：

| 條件 | 門檻 |
|---|---|
| 自墜 | ≤ 全部對局的 0.5% |
| 相撞 | ≤ 全部對局的 2% |
| 基本三種 | 各自勝率 ≥ 95% |
| 保留四種 | 各自勝率 ≥ 80% |
| 韓國兩個 | 各自勝率 ≥ 60%，且擊落 ≥ 被擊落 |
| 參照三個 | 各自勝 ≥ 負 |

12 workers 約 10 分鐘一個候選，job 記憶體峰值約 6.9 GB。保留對手與 46k 永不進訓練；韓國權重只供內部評估，不可散布。

### 16.3 既有候選的基準（11/10 12:08 跑完，兩位 verifier 重算 7,200 局 0 不符）

全部 FAIL。韓國欄為「勝-負（擊落／被擊落）」。

| 候選 | 未過條數 | 自墜／1200 | 相撞 | 對 20k | 對 46k | deck_bait |
|---|---|---|---|---|---|---|
| sp2_final | 8/16 | 110 | 45 | 27-73（6／60） | 32-68（4／39） | 87-13 |
| sp2_final＋保護 | 8/16 | 57 | 57 | 24-76（6／64） | 32-68（4／43） | 100-0 |
| sp3_final | 5/16 | 77 | 41 | 82-18（19／2） | 61-39（10／8） | 49-51 |
| sp3_final＋保護 | 7/16 | 33 | 39 | 57-43（19／18） | 55-45（10／11） | 83-17 |
| sp4_10M | 2/16 | 21 | 8 | 73-27（20／13） | 61-39（10／21） | 81-19 |
| **sp4_10M＋保護** | **1/16** | **3** | **8** | 73-27（20／14） | 61-39（10／21） | 98-2 |

結論：

1. 現任最佳候選是 **sp-v4 10M＋保護**，只卡一條：對 46k 擊落 10、被擊落 21。
2. sp-v3 對陪練過的 20k 82-18，對沒看過的 46k 61-39。對訓練對手的勝率不是獨立指標。
3. 保護外掛到慣於低空纏鬥的模型上會傷戰力（sp-v3 對 20k 82-18 → 57-43），而且擋不乾淨（加保護後的自墜全部發生在保護已啟動時）。保護要放進訓練，讓策略在有保護的前提下學。
4. §13、§14.1 的 20 局數字（例如「80 局 0 自墜」）被這張 100 局表取代。

原始檔：`out/gate/gate_<label>.{json,md}`、`out/gate/SUMMARY.md`、`out/gate/run_gate_baselines.sh`。

### 16.4 sp-v5 設定（11/10 12:15:33 啟動，使用者「跑」）

sp-v2 配方原樣，只改三項，從頭 1 億步：

| 改動 | 設定 | 理由 |
|---|---|---|
| 韓國模型退出訓練 | `korea=0`（預設） | 回到 clean-room，20k 也變成獨立指標 |
| 敵機墜地的勝利不給獎勵 | `--enemy-crash-win-scale 0` | 拿掉「把對手帶到地面」的誘因；擊落勝與自墜懲罰不變 |
| 訓練迴圈內套地面保護 | `--guard`（100 m／5 s） | 訓練與部署同一套飛控；學習者與快照對手都套，腳本對手用自己的 |

不加 w_prox、PFSP、w_kill、w_idle、w_alt、opening_mix，歸因只留這三項。env 的 60 Hz 迴圈內每 tick 檢查保護，`prev_u` 仍記策略自己的指令（與 `GuardedAgent(PolicyAgent)` 5 局逐位元一致）。新欄位 `guard_s_learner`／`guard_s_enemy` 進 episodes.csv。`tests/test_sp5.py` 10 tests，全套 74 passed。

指令：`python selfplay/run_segments.py --run sp-v5 --total-steps 100000000 --segment-steps 5000000 --job-mem-gb 40 -- --n-envs 16 --n-steps 2048 --batch-size 8192 --n-epochs 5 --lr 3e-4 --gamma 0.995 --ent-coef 0.001 --net 256,256 --snapshot-every 1000000 --save-every 2000000 --opp-mix selfplay=0.4,a150=0.25,dive_low=0.15,straight=0.2,latest_frac=0.5 --w-pursuit 0.02 --w-pos-dense 0.1 --pursuit-anneal-steps 30000000 --enemy-crash-win-scale 0 --guard --device cpu`

啟動後實測 2,480 步／秒（預估約 11–12 小時）。2,000 萬與 5,000 萬步各用 `gate.py --guard` 檢查一次快照，走勢明顯不對就停。

預期風險：sp-v2 配方對韓國模型只有約三成勝率，sp-v5 很可能在韓國兩條輸給 sp-v4 10M＋保護；依計畫那樣就不換。對外說法不變：決賽用韓國公開模型，自訓模型是賽後作品；sp-v3／sp-v4 需註明韓國模型曾當陪練，sp-v5 沒有。

### 16.5 sp-v5 結果

**使用者 11/10 17:42 決定停訓，停在約 5,374 萬步（seg10 中途）。sp-v5 沒有贏現任最佳，不換。**

gate 結果（各 1,200 局，`out/gate_sp5/`；「勝-負」，括號內為擊落／被擊落）：

| 對手 | sp5 20M＋保護 | sp5 50M＋保護 | sp2 50M＋保護（同步數對照） |
|---|---|---|---|
| straight | 100-0 | 100-0 | 100-0 |
| a150 | 87-13 | 100-0 | 98-2 |
| dive_low | 97-3 | 100-0 | 100-0 |
| deck_bait | 96-4 | 100-0 | 96-4 |
| boom_zoom | 95-5 | 98-2 | 100-0 |
| evader | 100-0 | 100-0 | 100-0 |
| turn_fighter | 100-0 | 100-0 | 99-1 |
| korea_gylee20k_rg | 2-98（0／70） | 6-94（0／52） | 18-82（0／58） |
| korea_gylee46k_rg | 12-88（0／42） | 23-77（0／42） | 49-51（0／14） |
| sp2_final | 36-64 | 49-51 | 44-56 |
| sp3_final | 16-84 | 7-93 | 21-79 |
| sp4_10M＋保護 | 7-93 | 9-91（0／20） | 38-62 |
| 自墜／相撞 | 138／72 | 120／37 | 57／23 |
| 未過條數 | 10/16 | 9/16 | （未記） |

觀察：

1. 對腳本與保留對手七種，sp-v5 50M 全過、零自墜，而且大多是擊落勝（straight 96、a150 95、dive_low 96、deck_bait 95、turn_fighter 84；sp-v2 同步數對這些對手擊落 0）。「敵墜不給獎勵」確實把勝法從等對手墜地改成開火擊落。
2. 對五個學習型對手全輸、擊落 0。對現任最佳 9-91。和 sp-v2 同步數比，對 20k、46k、sp3、sp4 都落後。
3. 自墜沒有壓下來：gate 自墜 138 → 120（10%），全部發生在保護已啟動之後，且只出現在對 sp3／sp2／20k／sp4。訓練內對快照的學習者墜地率每 500 萬步為 15.6、15.1、9.3、15.4、21.9、7.7、12.6%，震盪無下降趨勢。11/10 14:20 訂的兩個判準（自我對弈墜地 < 10%、gate 自墜 < 5%）都沒過。
4. 訓練對手的 60% 是腳本對手，到 4,500–5,000 萬步已飽和（a150 擊落 94%、dive_low 97%），後半段的訓練訊號幾乎只剩 40% 的自我對弈。

解讀（推論，未做對照實驗）：三項改動讓模型更會打固定套路的靶，沒有讓它更會打會纏鬥的對手。100 m／5 s 的保護在真實低空纏鬥下擋不住，調寬保護只處理墜地，處理不了對學習型對手 0 擊落。

現任最佳候選不變：**sp-v4 10M 快照＋保護**（§16.3）。

留存：`out/sp-v5/checkpoints/latest.zip`（5,200 萬步）、pool 快照到 `snap_000053000000.npz`。同一條 run_segments 指令重跑可從 5,200 萬步續。下一步未定。

## 17. 下一代設計（sp-v6）

2026-11-10 使用者要求研讀 RL 課程與論文後重新設計架構與環境。設計書另開一檔：`selfplay/DESIGN-sp6.md`（草案，等使用者裁決）。研究報告在 `selfplay/out/research/`。本檔 §0–§16 保留為 sp-v1 到 sp-v5 的紀錄，不再往下加。
