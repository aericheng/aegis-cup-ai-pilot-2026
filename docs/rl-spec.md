# RL 追擊律規格（v0.3，2026-09-30）

> 規格內容（接手範圍、動作、獎勵、對手、開局、演算法）**全部由使用者決定**（TASK-STATE §2k、§2k2）。
> Claude 只負責照本規格實作基礎設施，不更動任何設計值；規格沒寫清楚的地方列在 §9，由實作者採「預設」並標註，使用者可覆寫。
>
> **v0.2（2026-09-30，RL-V1 決策）**：使用者對 v0.1 遺留的 7 個開放問題拍板，整併進本檔對應章節（§1/§2/§3/§4/§8 各有標註）：
> 1. `rl_throttle` 維持 False（RL-V1 不接管油門，見 §2）。
> 2. 新增動能軟底線懲罰，且非 RL 步也套用（見 §4，使用者已確認，非實作者預設）。
> 3. `rl_tracking` 時不套 `lag_range_m` 近距軟化——維持 v0.1 原狀（未變）。
> 4. `rl_tracking` 時移除 `roll_track_gate`（見 §1）。
> 5. 觀測改為原始 26 維（正規化）＋既有 14 維萃取特徵＝40 維（見 §3，正規化方式見 §9-7）。
> 6. `merge_lag_v1` 的 120-tick extend 窗算非 RL 步（見 §4）。
> 7. SAC 更新頻率改回 `train_freq=1`、`gradient_steps=1`（即 SB3 原本預設行為；8 env 時 update-to-data ratio = 1/8），見 §8。
>
> **v0.3（2026-09-30，RL-V2 決策）**：RL-V1（`4f56380`，`runs/rl/rl-v1-1m-2026-09-30/final_model.zip`，1M 步＋評估：0 擊殺，REJECT）之後，使用者拍板 RL-V2（`--preset rl_v2`）。**RL-V1 必須仍可重現**：`--preset rl_v1` 行為不變，`rl-v1-1m-2026-09-30/final_model.zip`（40 維 obs）仍可被 `build_light_agent` 載入並正確部署——所有新東西一律做成版本化設定（`RewardConfig.shaping_mode`、`feature_version`、`ArenaConfig.offensive_distance_range_m`、`geometry_mix`），詳見新的「RL-V2」章節。7 項要點：
> 1. 塑形獎勵改寫（取代 v1 的角度塑形＋距離懲罰兩項；其他項不變），見「RL-V2」§V2-1。
> 2. SAC `ent_coef` 固定 0.05（rl_v1 維持 `"auto"`），見「RL-V2」§V2-2。
> 3. 開局混合比例改 20/50/30，offensive 距離改 500-1500 m（rl_v1 維持 40/30/30、1000-2500 m），見「RL-V2」§V2-3。
> 4. 觀測角度改 sin/cos（feature_version=2，43 維；rl_v1 維持 feature_version=1，40 維），見「RL-V2」§V2-4。
> 5. 部署版本化：checkpoint 依 `observation_space` 維度自動選 feature_version，見「RL-V2」§V2-5。
> 6. gamma 0.99（同 rl_v1，`--gamma` 參數保留），見「RL-V2」§V2-2。
> 7. rl_v2 單步最壞持續扣分 −0.09（遠距塑形 −0.05 ＋ 能量 −0.04，見「RL-V2」§V2-1/§V2-6）。

## 1. 接手範圍

- RL 取代 `_BfmV1Core` 的 coarse／fine 追擊律，包括前置點計算、`target_g` 分段、滾轉誤差來源與 `_throttle_for_range`。
- 保留以下部分，行為與 V1_BASE_0929b 相同：
  - **底層舵面律**：副翼 `AILERON_ROLL_SIGN*roll_kp*roll_error − roll_kd*p`；升降舵 `clip(elev_g_kp*(nz − target_g))`，再經過 g_loop_v3。
    - roll_kp／roll_kd 的 fine／coarse 內插以誰為準，見 §9-1。
    - **`roll_track_gate`（v0.2 決策 4，2026-09-30）**：coarse 模式下原本會用 `cos(roll_error_deg)` 折減 `target_g` 再送進升降舵 P 控制。`rl_tracking=True` 時這個折減**不再套用**在 RL 給的 `target_g` 上（RL 的輸出直接送進 elevator P control，不被底層再折減一次）；`rl_tracking=False` 時原樣保留、與 V1_BASE_0929b 位元相同。
  - **核心高度保護**：`alt_no_dive_m=1800`、`alt_hard_climb_m=1500`，套在 RL 輸出之後。
  - **merge_break**：`_hook_merge_break`，含 merge_lag。
  - **SafetyWrapper**：地面迴避、G 上限、最低速度、clip。
- 其餘參數沿用 V1_BASE_0929b 的 preset。

## 2. 動作

- 輸出 3 維，經 tanh 落在 [-1, 1]，線性映射如下：

  | 維度 | 映射範圍 |
  |---|---|
  | `target_g` | [0.0, 7.0] G |
  | `roll_error_deg` | [-60.0, 60.0]° |
  | `throttle` | [0.0, 1.0] |

- **油門開關**：`rl_throttle: bool`。
  - 關閉時油門回到 `_throttle_for_range`。
  - 開或關等能量量測結果（`docs/diagnosis-0929b-energy.md`）出來後，由使用者決定。
  - **v0.2 決策 1（2026-09-30）**：RL-V1 維持 `rl_throttle=False`（不接管油門）；本欄位開關本身不變，只是 RL-V1 這一版訓練不啟用。
- **決策頻率**：每 4 tick（15 Hz）決策一次，action 保持 4 tick。

## 3. 觀測

- 原始 26 維 obs。
- 萃取特徵：
  - TA（真實）
  - AA（用敵機速度向量估算，因為敵機姿態觀測不到）
  - LOS 在本機機體座標的單位向量 (x, y, z)
  - range_m、closure_mps
  - 本機空速、本機高度
  - 敵我高度差、敵我速度差
  - 本機 nz、roll、q
- 特徵要正規化，各特徵的尺度寫在程式碼常數裡。
- **v0.2 決策 5（2026-09-30）**：最終觀測 = 原始 26 維 ICD obs（正規化）＋上述 14 維萃取特徵 = **40 維**，原始 26 維在前、萃取特徵在後（`arena/rl/features.py` `extract_features`）。原始 26 維也要正規化；lat/lon 這類絕對座標的處理方式（本機用「相對場地原點」、敵機用「相對本機」）與每一維的尺度常數見 §9-7。`arena/rl/env.py`（訓練）與 `arena/rl/deploy.py`（部署）共用同一個 `extract_features` 函式，不重複實作。

## 4. 獎勵（每個決策步）

- **終端獎勵**（在結束的那一步給）：
  - 擊殺 +10.0：本機對對手的 T_att 累計滿 3 s。
  - −10.0：被擊殺（對手累計滿 3 s）、本機墜毀（< 50 m）、相撞。
  - 對手墜毀：見 §9-5。
  - 60 s 超時：0。
- **攻擊區獎勵**：TA ≤ 1° 且 152.4 ≤ range ≤ 914.4 m（與 `arena/referee.py` 相同的判定），+1.0。
- **角度塑形**：+0.1·(1 − TA/180)。
- **距離懲罰**：range > 914.4 時，−0.02·(range − 914.4)/1000。
- **非 RL 控制步**：這一步中只要有任一 tick 由 merge_break 或 SafetyWrapper 接管／修改輸出（mode 含 `merge_break` 或 `safety:`），就不給攻擊區、角度、距離這三項，改給 −0.1。
  - **v0.2 決策 6（2026-09-30）**：`merge_lag_v1` 的 120-tick extend 窗（mode 含 `merge_lag_v1:extend`）也算非 RL 控制步，與 `merge_break`／`safety:` 同一規則。
- **動能懲罰（v0.2 決策 2，2026-09-30，使用者已確認）**：比能量 `E = own_alt_m + (own_vt_mps)^2/(2*9.81)`（公尺，"能量高度"：高度加上單位質量動能換算的等效高度）。`E < 1500` 時，`reward += −0.05·(1500 − E)/1000`。取值時點與角度／距離項相同（決策步最後一個 tick，見 §9-2）。**這一項是獨立項，不屬於被非 RL 控制步 −0.1 取代的那三項，因此非 RL 控制步也照樣套用**（使用者已確認，非實作者預設）。
- 所有係數都集中在一個 `RewardConfig` dataclass，預設值等於本節的數值（動能懲罰欄位：`energy_penalty_enabled=True`、`energy_penalty_coef=-0.05`、`energy_floor_m=1500.0`）。

## 5. 回合

- 訓練時每回合 60 s，即 3,600 tick、900 個決策步。
- 裁判、計分沿用 `arena/referee.py`，preset 用 host_exe_0919；10/03 官方權重公布後照換。

## 6. 對手

| 對手 | 比例 |
|---|---|
| safe_official_sac | 50% |
| bfm_v0 | 30% |
| self-play | 20% |

- **self-play 對手池**：
  - 起始只有 V1_BASE_0929b。
  - 每訓練 100,000 步存一個 checkpoint 加入池中。
  - 池子是容量 5 的 FIFO，加上 0929b，共 6 個選項，均勻抽樣。

## 7. 開局

- **Neutral 40%**：對頭（head_on），或官方 beam_passing 側向 3k／6k／9k ft，兩者各半。
- **Offensive 30%**（本機在敵機後半球）：
  - 距離 1,000–2,500 m。
  - 敵機在本機機頭 ±30° 內，且 AA ∈ [0°, 30°]。
  - 航向差 ±20°，高度差 ±300 m。
  - 雙方速度 200–250 m/s。
  - 以拒絕抽樣確保所有條件同時成立。
- **Defensive 30%**（敵機在本機後半球）：
  - 距離 1,000–2,500 m。
  - 本機在敵機機頭 ±30° 內（從本機看 AA ∈ [150°, 180°]）。
  - 航向差 ±20°，高度差 ±300 m。
  - 本機速度 200–250 m/s；敵機速度 ≥ 本機，差值見 §9-4。
- 基準高度沿用現有的 10,000–20,000 ft 隨機。

## 8. 演算法與產物

- SB3 SAC，env 以 SubprocVecEnv 平行。
- checkpoint、TensorBoard log、訓練設定快照存到 `runs/rl/<run-name>/`。
  - **2026-10-06（部署用權重的位置，使用者決定）**：`rl_v1`／`rl_v2`／`rl_v3` 三個具名 spec 載入的權重另有一份進 git 的副本，放在 `models/deploy/`（與 `runs/rl/` 裡的原檔逐位元組相同；來源對照在 `models/deploy/README.md`，sha256 在同資料夾的 `SHA256SUMS`）。`runs/rl/` 仍然是訓練輸出的位置，被 `.gitignore` 排除；本文件其他地方提到的 `runs/rl/...` 路徑指的都是訓練輸出的原檔。
- **v0.2 決策 7（2026-09-30，同日更正一次）**：`learning_rate=3e-4`、`batch_size=256`、網路架構 `[256, 256]` 維持不變；`train_freq=1`（每個 vec-env step）、`gradient_steps=1`（即 SB3 原本的建構子預設值——8 個 env 時 update-to-data ratio = 1/8，*不是* 1）。`tools/train_rl.py` 用 `--gradient-steps`（預設 1）做成參數，並可用 `--preset rl_v1` 套用同一組具名、可重現的超參數組合；設定快照（`runs/rl/<run>/config.json`）會記錄 `preset`／`train_freq`／`gradient_steps`／`learning_rate`／`batch_size`／`net_arch`。
- 部署：新增 config 開關（預設關閉），載入 checkpoint 後，由 RL 取代 coarse／fine。
  - 開關關閉時，輸出必須與 V1_BASE_0929b 位元相同。
  - 評估走既有的 eval_gate_pool、paired bootstrap 與 gate。

## 9. 規格未寫明、實作者採用的預設（使用者可覆寫）

1. **roll_kp／roll_kd**：沿用 fine／coarse 依 TA 的內插（blend 由 TA 決定，與 v1 相同）。
2. **攻擊區 +1.0**：以決策步內 4 個 tick 中在攻擊區的比例 ×1.0 計算，最大 1.0。角度、距離項取決策步最後一個 tick 的值。
3. **AA 定義**：與 `arena/geometry.py` 的 aspect_angle 相同，只是用速度向量。0° 表示本機在敵機正後方。
4. **Defensive 的敵機速度**：本機速度 +0～+30 m/s。
5. **對手墜毀**：給 0，不算擊殺。
6. **merge_break 期間**：RL 仍然每 4 tick 產生 action，但輸出不會被使用。
7. **原始 26 維正規化方式（v0.2，2026-09-30，配合決策 5）**：尺度常數與逐維處理方式定義在 `arena/rl/features.py`（`_normalize_raw_obs`）。摘要（詳細表格見 RL-V1 完工回報，`obs` index 依 `arena/sim.py` `OBS_ICD_KEY_NAMES` 順序）：
   - `own_lat_deg`／`own_lon_deg`（idx 0-1）：換算成相對**場地固定原點**（`arena/sim.py` `_ORIGIN_LAT_DEG`/`_ORIGIN_LON_DEG`，與官方 host 實際比賽座標相同）的水平 NED 偏移（公尺）/ `POSITION_SCALE_M`（20000）。本機對本機「相對本機」無意義，故取「相對原點」；因原點即官方場地真實座標，此法可延伸到真機部署，不只是訓練期產物。
   - `own_alt_ft`／`enemy_alt_ft`（idx 2, 22）：換算公尺 / `ALT_SCALE_M`（6000）。絕對高度本身有物理意義（海平面、墜毀門檻），不做相對化。
   - `own_roll/pitch/yaw_deg`（idx 3-5）：分別 / `ROLL_SCALE_DEG`（180）、`PITCH_SCALE_DEG`（90）、`YAW_SCALE_DEG`（180，0-360 度線性縮放，0/360 邊界不連續，已知限制不修正）。
   - `own_vn/ve/vd_fps`、`own_vc_fps`、`own_vt_fps`、`own_u/v/w_fps`、`enemy_vn/ve/vd_fps`（idx 6-8, 12-13, 15-17, 23-25）：換算 m/s / `SPEED_SCALE_MPS`（250）。
   - `own_p/q/r_radps`（idx 9-11）：/ `RATE_SCALE_RADPS`（1.0）。
   - `own_g_acc`（idx 14）：/ `NZ_SCALE`（9.0）。
   - `own_alpha/beta_deg`（idx 18-19）：/ `ALPHA_BETA_SCALE_DEG`（30）。
   - `enemy_lat_deg`／`enemy_lon_deg`（idx 20-21）：換算成相對**本機**的水平 NED 偏移（公尺，與既有 14 維萃取特徵的 LOS 向量同一份計算）/ `POSITION_SCALE_M`。與萃取特徵的 range/LOS 重複，屬刻意保留（原始值＋工程特徵並存）。

## RL-V2（v0.3，2026-09-30，使用者拍板，多次補充後定案）

RL-V1（commit `4f56380`）已跑完 1M 步＋評估：0 擊殺、REJECT。以下是使用者對 RL-V2 的拍板，`--preset rl_v2`（`tools/train_rl.py`）套用；**RL-V1 必須仍可重現**——`--preset rl_v1`（或不給 `--preset`）行為與 v0.2 完全一致、位元相同，`runs/rl/rl-v1-1m-2026-09-30/final_model.zip`（40 維 obs）仍可透過 `build_light_agent` 載入並正確部署。所有新設計值都做成版本化設定（`RewardConfig` 欄位、`feature_version`、`ArenaConfig.offensive_distance_range_m`/`defensive_distance_range_m`、`geometry_mix`），不是硬改預設行為。

### V2-1. 塑形獎勵改寫（取代 v1 的角度塑形＋距離懲罰兩項）

`RewardConfig.shaping_mode`："v1"（預設，即 §4 原本的 `angle_shape_coef`＋`distance_penalty_coef` 兩項，位元不變）或 "v2"（下列三段式公式，`arena/rl/env.py` `_shaping_v2_reward`）。**其他項不變**：擊殺 +10、陣亡 −10、攻擊區 +1（比例）、能量軟底線（見 V2-6）、非 RL 步用 −0.1（v1）／−0.02（v2，見 V2-2）取代整個 shaping。取值時點沿用 §9-2（決策步最後一 tick，`self._sim.step()` 之後）。

最終公式（使用者多次補充後定案，取代所有先前的暫填值）：

- **range_m > 1500.0（遠距）**：`shaping = max(shaping_v2_far_cap, shaping_v2_far_coef × range_m / 1500.0)` = `max(-0.05, -0.02 × range_m/1500.0)`。線性隨距離變差，但封頂在 −0.05（`range_m ≥ 3750` 時已達封頂）。
- **range_m < 150.0（近距）**：`shaping = near_penalty = -0.02`，固定值。
- **150 ≤ range_m ≤ 1500（中段，含兩端）**：`shaping = shaping_v2_weight × dist_weight × angle_weight`，其中 `dist_weight = clip((1500 − range_m)/1350, 0, 1)`、`angle_weight = max(0, 1 − TA_deg/90)`、`weight = 0.5`。range_m 恰為 1500 時 `dist_weight=0`（歸這段，不是遠距段），shaping=0。

RewardConfig 新欄位（v1 預設值 = 不影響 v1 路徑，因 v1 走 shaping_mode="v1" 完全不讀這些欄位）：`shaping_v2_far_range_m=1500.0`、`shaping_v2_dist_norm_m=1350.0`、`shaping_v2_angle_norm_deg=90.0`、`shaping_v2_weight=0.5`、`shaping_v2_far_coef=-0.02`、`shaping_v2_far_cap=-0.05`、`near_floor_m=150.0`、`near_penalty=-0.02`。

### V2-2. SAC 超參數：ent_coef 固定、gamma、其餘不變

- `ent_coef`：rl_v2 固定 **0.05**（不再 "auto"）；rl_v1 維持 `"auto"`（SB3 預設，未受影響）。`tools/train_rl.py` 新增 `--ent-coef`（接受 `"auto"` 或浮點數字串），優先序：CLI flag > `--preset` > 工具預設 `"auto"`。
- `gamma`：rl_v2 為 **0.99**（與 SB3 預設、rl_v1 相同——使用者第一版暫填 0.999 標 PENDING，同日已改回 0.99 定案）。`tools/train_rl.py` 新增 `--gamma`（優先序同上，預設 0.99）。
- `learning_rate=3e-4`、`batch_size=256`、`net_arch=[256,256]`、`train_freq=1`、`gradient_steps=1`：與 rl_v1 完全相同（決策 3「其他超參數同 rl_v1」）。
- 非 RL 步懲罰：rl_v2 為 **−0.02**（`RewardConfig.non_rl_step_penalty`），rl_v1 維持 −0.1；透過 preset 的 `reward_overrides` 區分，不是改欄位預設值。

### V2-3. 開局混合比例與 offensive 距離

- 混合比例：`arena.sim.sample_training_init_geometry(rng, mix=...)` 新增可選 `mix` 參數（4 元組 `(head_on_frac, beam_passing_frac, offensive_frac, defensive_frac)`），不給時預設 `_GEOMETRY_MIX_V1 = (0.20, 0.20, 0.30, 0.30)`（v1，位元不變）。RL-V2 用 `_GEOMETRY_MIX_V2 = (0.10, 0.10, 0.50, 0.30)`：Neutral 20%（head_on／beam_passing 各半＝10%/10%，內部比例不變）、Offensive 50%、Defensive 30%。
- Offensive 距離：`ArenaConfig` 新增 `offensive_distance_range_m`（預設 `(1000.0, 2500.0)`，v1 值）與 `defensive_distance_range_m`（預設同樣 `(1000.0, 2500.0)`，**不受 RL-V2 影響**）兩個獨立欄位；`arena.sim._sample_offensive_or_defensive` 依 `own_is_attacker` 讀取對應欄位。RL-V2 只把 `offensive_distance_range_m` 覆寫成 `(500.0, 1500.0)`，defensive 維持 1000-2500 m 不變（使用者原文：「其他 offensive 約束不變；defensive 不變」）。
- 兩者都是 `ArenaRLEnv` 建構子的參數（`geometry_mix`、`offensive_distance_range_m`，皆預設 `None` -> 使用上述 v1 預設），由 `tools/train_rl.py` 的 `--preset rl_v2` 帶入，沒有獨立的 CLI flag（範圍內只要求「做成參數」，未要求獨立 CLI 開關）。

### V2-4. 觀測角度改 sin/cos（`feature_version=2`）

`arena.rl.features.extract_features(obs, feature_version=1|2)`：

- `feature_version=1`（預設，40 維，位元不變）：與 v0.2 完全相同。
- `feature_version=2`（43 維）：逐一檢查所有角度型特徵是否會在 ±180°／0-360° 繞回，會繞回的改成 `(sin, cos)` 一對，不會繞回的維持線性縮放：
  - **本機 yaw**（raw idx 5，0-360°）：v1 線性 /180；v2 -> `(sin(yaw), cos(yaw))`，2 維取代 1 維。
  - **本機 roll**（raw idx 3，±180°，倒飛處不連續）：v1 線性 /180；v2 -> `(sin(roll), cos(roll))`，2 維取代 1 維。
  - **14 維萃取特徵中的本機 roll**（原 idx 12，與 raw 的 own_roll 同一物理量再出現一次）：同樣會繞回，v2 -> `(sin, cos)`，2 維取代 1 維。
  - **TA、AA**（0-180°，`geometry.track_angle_deg`/`aspect_angle_deg` 定義即非負且 ≤180）：不會繞回，兩版本都不動（使用者已確認）。
  - **本機 pitch**（±90°，Euler 角定義即不繞回）：不會繞回，兩版本都不動。
  - **own_alpha/beta_deg**：不在「14 維萃取特徵」審查範圍內（該檢查明確限定在 14 維萃取特徵＋yaw/roll），維持線性縮放，未動。
  - **own pitch rate q（rad/s）**：是角速率不是角度位置，不具繞回概念，未動。
- 維度差異：raw 26 維 -> 28 維（yaw、roll 各 +1 維）；萃取 14 維 -> 15 維（own roll +1 維）；合計 **40 維 -> 43 維**。
- `arena/rl/env.py`：`ArenaRLEnv(feature_version=1|2)` 建構子參數（預設 1），決定 `observation_space` 形狀與呼叫 `extract_features` 時傳入的版本。

### V2-5. 部署版本化：checkpoint 依 observation_space 維度自動選 feature_version

`arena/rl/deploy.py` `RLTrackingBfmV1Agent`：`SAC.load()` 後讀取 `self._model.observation_space.shape[0]`，40 -> `feature_version=1`，43 -> `feature_version=2`，維度不屬於任何已知版本則丟出明確 `ValueError`。選擇「讀 checkpoint 自帶的 observation_space」而非另存一個 sidecar config 檔的理由：(a) checkpoint 本身已經自描述，不需要額外檔案、不會有檔案搬移/改名後設定漂移的風險；(b) `SAC.load()` 本來就會載入 observation_space，這個判斷幾乎零成本；(c) 已訓練好的 `runs/rl/rl-v1-1m-2026-09-30/final_model.zip` 不需要任何改動就能繼續用。前提是兩個版本的維度不同（40 vs 43，目前成立）；未來若新版本維度剛好撞到既有版本，這個機制需要改成讀取 checkpoint 旁的版本標記。`arena/rl/env.py`（訓練）與 `arena/rl/deploy.py`（部署）仍然共用同一個 `extract_features` 函式，只是各自決定要傳入哪個 `feature_version`。

### V2-6. 單步最壞持續扣分（非終端、非 override 的一般決策步）

rl_v2：遠距塑形封頂 −0.05 ＋ 能量軟底線封頂 −0.04 = **−0.09**（攻擊區項恆 ≥0，不會讓總和更負；能量懲罰公式見下）。

**能量懲罰上限**（三次補充後定案，取代 v0.2 §4/§9-2 的無上限公式）：`RewardConfig.energy_penalty_cap` 新欄位，套用方式 `reward += max(energy_penalty_cap, energy_penalty_coef × max(0, energy_floor_m − E) / 1000.0)`（斜率/係數不變，只封頂懲罰值本身）。rl_v1 預設 `energy_penalty_cap = -math.inf`（`max()` 永遠不生效，對任何 E 都與原始無上限公式位元相同，不只是 E 在 1000 m 以內時）；rl_v2 為 **−0.04**。例：E=1500→0、E=1000→−0.025、E=700→−0.04（恰好封頂）、E=500→−0.04、E=−200→−0.04。

### V2-7. 版本化機制小結

| 新設計值 | 版本化欄位 | v1 值（不變） | v2 值 |
|---|---|---|---|
| 塑形公式 | `RewardConfig.shaping_mode` | `"v1"` | `"v2"` |
| 非 RL 步懲罰 | `RewardConfig.non_rl_step_penalty` | −0.1 | −0.02 |
| 能量懲罰上限 | `RewardConfig.energy_penalty_cap` | `-math.inf` | −0.04 |
| ent_coef | `tools/train_rl.py` `--ent-coef` / preset | `"auto"` | 0.05 |
| gamma | `tools/train_rl.py` `--gamma` / preset | 0.99 | 0.99（相同） |
| 觀測特徵版本 | `feature_version`（`extract_features`／`ArenaRLEnv`／`deploy.py` 自動偵測） | 1（40 維） | 2（43 維） |
| 開局混合比例 | `ArenaRLEnv(geometry_mix=...)` / `sample_training_init_geometry(mix=...)` | `(0.20,0.20,0.30,0.30)` | `(0.10,0.10,0.50,0.30)` |
| offensive 距離 | `ArenaConfig.offensive_distance_range_m` | `(1000.0,2500.0)` | `(500.0,1500.0)` |
| defensive 距離 | `ArenaConfig.defensive_distance_range_m` | `(1000.0,2500.0)` | 不變（`(1000.0,2500.0)`） |
