# V1_BASE_0929b 追蹤/鎖定診斷（2026-09-30）

純診斷、唯讀分析，**不含任何控制律修改建議**。所有數字皆可從
`runs/diagnosis-0929b-tracking-2026-09-30/` 下的表格重新核對，圖表在同一
目錄。分析腳本：`tools/diagnose_tracking_0929b.py`（重跑指令見文末）。

## 0. 資料與方法

- 候選 spec：`V1_BASE_0929b`（`arena/agent_spec.py` NAMED_SPECS，展開為
  `bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,
  alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150,
  g_loop_v3=True`）。所有輸入目錄的 `candidate/` cell 皆已由主對話核對為此
  spec（`summary.json` 的 `meta.candidate_spec` 逐一比對一致）。
- 輸入資料（共 72 個 cell、原始 720 局，皆為 side A＝候選）：

  | 對手 | run 目錄 | 局數（去重後） |
  |---|---|---|
  | safe_official_sac（預設 beam_passing 幾何） | `runs/eg-gl3-s{0..5}-2026-09-29` | 180 |
  | safe_official_sac（abeam_neutral／diverging／tail_to_tail 幾何） | `runs/eg-rob-{geom}-s{0,1}-2026-09-29` | 60×3=180 |
  | official_sac、bfm_v0 | `runs/eg-rob-opp-s{0,1,2}-2026-09-29` | 90+90=180 |
  | straight、self | `runs/eg-gl3-others-s{0,1}-2026-09-29` | 60×2=120 |

  **去重**：`runs/eg-gl3-others-s{0,1}-2026-09-29/candidate/bfm_v0_*`（6 個 cell、60 局）與
  `runs/eg-rob-opp-s{0,1}-2026-09-29/candidate/bfm_v0_*` 的 round_*.csv 逐位元組相同（sha256
  核對，同 seed 同對手被跑了兩次）。腳本以「同一對手（`ck.opponent`）內 sha256 相同只留先出現者」
  規則去重——cell 依 `ALL_RUN_DIRS` 順序（SAFE_SAC→ROB_OPP→OTHERS→GEOM）遍歷，故保留
  `eg-rob-opp-s{0,1,2}` 的 bfm_v0（90 局，含未重複的 s2），排除 `eg-gl3-others-s{0,1}` 的
  bfm_v0（60 局）。被排除的 60 局清單見
  `runs/diagnosis-0929b-tracking-2026-09-30/dedup_excluded_rounds.csv`。**bfm_v0 去重後實際只有
  3 個 seed（`eg-rob-opp-s0/s1/s2`）×3 距離×10 局＝90 局**，不是先前誤算的「兩批合計 5 個
  seed×150 局」（兩批中的 s0/s1 其實是同一批資料的重跑，不是獨立 seed）。
  去重後總局數：180+180+180+120=**660**（`manifest.json` 的 `n_rounds=660`／
  `n_rounds_excluded_as_duplicate=60`）；`n_cells=72` 這個 cell 計數是依目錄結構枚舉、去重前
  就固定的，其中 6 個 bfm_v0 cell（`eg-gl3-others-s{0,1}` 各 3 個距離）因全部 10 局都被去重排除，
  貢獻 0 局。
  self 對戰時 A、B 都是 0929b，本報告只算 A 側。
- 錐（攻擊區）定義：`ta_a_deg ≤ 1.0°` 且 `152.4 ≤ distance_m ≤ 914.4 m`
  （`arena/config.py` `cone_half_angle_deg=1.0`、`attack_min/max_range_ft=500/3000`）。
  `t_att_a_s` 累計不歸零（`kill_requires_continuous=False`），滿 3 s
  （`kill_seconds`）即擊殺。
- **obs 與 metric 欄位差 1 tick**：CSV 同一列的 `a_*` obs 是本 tick *施加動作前*
  的狀態，`ta_a_deg`/`distance_m` 等 metric 是*施加動作、模擬步進後*的狀態。用
  obs 重算的角度與同列 metric 因此有系統性小誤差（見 §2 的既有量化：中位數
  0.072°、p99 0.35°）；本報告沿用既有工具的作法（同列比對），不做逐 tick 對齊
  修正。
- 幾何重算：`tools/diagnose_tracking_0929b.py` 用 numpy 向量化重寫了
  `arena.agents.bfm_v1.compute_geometry` 的公式（因為 0929b 不開
  `coarse_lead_v1`，兩者在數學上完全等價），並在真正跑全量之前用同一顆 cell
  的 200 列逐列呼叫原本的 scalar `compute_geometry` 交叉驗證：
  `max|off_boresight_actual_deg 差|=2.8e-14 deg`、`max|off_boresight_deg 差|=2.8e-14 deg`
  （浮點誤差量級，視為完全一致）。

## 1. 沒擊殺回合卡在哪個階段

### 1.1 分類規則（互斥、涵蓋 100% 非擊殺回合）

判斷「非擊殺」不看 round 的 `winner` 欄位（timeout 時可能因分數優勢判 A
贏，但 A 從未達成擊殺條件），而是直接用該局最後一筆 `t_att_a_s ≥ 3.0−1e-9`
（referee 判定擊殺的同一條件）。去重後 660 局中 172 局 `kill_by_a`，488 局非擊殺；
JSON 的 `winner`/`reason` 與此判定僅可能在「雙方同時滿 3 s、tiebreak 判給
B」的邊界情況下不一致——實跑檢查 **0 筆**這類不一致（`manifest.json`
`data_anomalies: []`）。

對每個非擊殺回合，用整局的 `ta_a_deg`（referee 欄位，非重算值）判斷：

- **(a) `a_never_fine`**：整局 `ta_a_deg` 從未 < 5°（追不上／轉不過去，
  5° 是本分類自訂的門檻，比控制器自己的 `fine_track_deg=3.0°` 略寬，
  不是同一個量）。
- **(b) `b_fine_not_closed`**：曾經 < 5°，但整局 `ta_a_deg` 從未 ≤ 1°
  （收不進最後一段角度）。
- **(c) `c_closed_cant_hold`**：`ta_a_deg` 曾經 ≤ 1°（不論距離），但累計
  `t_att_a_s` 未滿 3 s（角度曾經對準，但沒能轉換成擊殺）。

三類互斥、加總＝非擊殺回合數（13+66+409=488，核對 `manifest.json`
`non_kill_class_counts`）。

**(d) 距離因素**不是第 4 個互斥分類，而是疊加在 (c) 之上的連續指標——
「`ta_a_deg ≤ 1°` 的 tick 中，距離落在 152.4–914.4 m 之外的比例」，見 §1.3。

### 1.2 總覽（按對手）

| 對手 | 局數 | kill_by_a | (a) 追不上 | (b) 收不進 | (c) 保持不住 | 非擊殺原因 |
|---|---:|---:|---:|---:|---:|---|
| bfm_v0 | 90 | 0（0%） | 7 | 42 | 41 | 全部 timeout |
| official_sac | 90 | 10（11.1%） | 0 | 6 | 74 | **60 局 crash、20 局 timeout** |
| safe_official_sac | 360 | 102（28.3%） | 0 | 0 | 258 | 全部 timeout |
| self（A、B 皆 0929b） | 60 | 0（0%） | 6 | 18 | 36 | 59 timeout、1 collision |
| straight | 60 | 60（100%） | 0 | 0 | 0 | — |

（`q1_summary_by_opponent.csv`；圖 `q1_class_by_opponent.png`）

**資料異常需注意**：對 official_sac 的 90 局中有 **60 局（66.7%）是
`reason=crash`、`winner=a`**——referee 的 `crash_a`/`crash_b` 邏輯下
`winner=a` 且非雙方同時墜毀，代表是 **official_sac 自己墜毀**（0929b
側沒有觸發地板規則），round 因此在中位數 108 s、平均 121 s（遠早於
300 s 上限）提前結束。這 60 局裡 6 局是 (b)、54 局是 (c)——換句話說，
official_sac 這一列的 (b)/(c) 計數裡有很大比例根本沒跑滿全程，「保持不住」
的解讀要打折扣：不是 A 沒能力，是回合被對手自己提前結束。20 局
`timeout`（跑滿 300 s）全部落在 (c)，其中最佳一局（見 §1.5）累積到
2.78 s，離 3 s 只差一點。

safe_official_sac 與 official_sac 對照組完全沒有 (a)/(b)：每一局非擊殺局
A 至少都讓 `ta_a_deg` 觸及過 ≤1°，差別只在「保持不住」。(a)/(b) 只出現在
bfm_v0 與 self（互鬥）——兩者恰好也是 0 擊殺的兩個對手。

### 1.3 距離因素：(c) 類回合裡，角度對了但距離錯的比例

跨全部對手、距離、幾何，(c) 類回合中 `ta_a_deg ≤ 1°` 的 tick 佔全部 tick
的 5.58%；而這些「角度已經對準」的 tick 裡，**96.19%**（365,039/379,503）
距離落在 152.4–914.4 m 之外（`pct_ta_le1_dist_out_given_ta_le1`，
`q1_rounds.csv` 逐局欄位、`q1_summary_by_group.csv` 逐組彙總）。按對手拆：

| 對手 | (c) 類 `ta≤1°` tick 中距離不合格的比例 |
|---|---:|
| bfm_v0 | 97.83% |
| official_sac | 96.97% |
| safe_official_sac | 95.96% |
| self | 100.00%（36 局全部） |

這個比例在所有對手／距離／幾何分組（`q1_summary_by_group.csv` 只列非擊殺
分類，共 31 列，其中 21 列是 (c) 類，涵蓋每個有非擊殺回合的分組；straight
三組全部擊殺，不在檔內）都落在
90.9%–100% 之間，沒有例外。也就是說在 (c) 類回合裡，「角度已經
對準但距離不合格」比「角度還沒對準」出現得多得多——`ta≤1°` 的 tick 裡，
真正距離也合格、可以計進 `t_att` 的只是極少數。

進一步限定在這些「(c) 類、`ta≤1°` 但距離不合格」的 365,039 個 tick：
**全部都是距離 >914.4 m**（`n_below_152_4m=0`、`n_above_914_4m=365,039`，
即從未曾經太近，只有太遠這一種不合格方式；`class_c_dist_out_stats`，見
`manifest.json`）。這些 tick 的距離 p10／中位數／p90 為
**1270.4 / 2559.7 / 4821.3 m**；其中 `aa_a_deg<60°`（0929b 在對方後半球、
屬於尾追位置）佔 **95.34%**，「雙方對頭」（`aa_a_deg>150°` 且
`ta_b_deg<30°`）僅佔 **2.51%**——也就是說這些「角度已經對準但距離不合格」
的時刻，絕大多數是 0929b 已經咬在對手尾後方、只是距離太遠（追得到方向
但拉不近），真正的迎頭對衝情境很少。

舉例（`runs/eg-gl3-s0-2026-09-29/candidate/safe_official_sac_3000ft/round_3.csv`，
未受 bfm_v0 去重影響）：最小 `ta_a_deg=0.00°`（t=29.7s），第一次
`ta_a_deg<5°` 在 t=25.77s、第一次 `≤1°` 在 t=28.17s，整局累積
`t_att_a_s` 只到 1.367 s——整局 1244 個 `ta_a_deg≤1°` 的 tick 中，僅 82 個
（6.59%）距離同時合格，其餘 1162 個（**93.41%**）距離不合格（原文誤寫為
「100% 距離不合格」，已依腳本輸出重算修正）。

### 1.4 各類的 mode_a 時間占比（tick 加權，跨對手彙總）

`mode_a` 由 `_BfmV1Core.act()` 逐 tick 設定；`safety:*` 會整段覆蓋（見
`arena/mode_label.py`），因此無法從這欄看出 SafetyWrapper 何時只是「壓低
G 但沒改變方向」這種未整段覆蓋的介入。

| 分類 | 局數 | 總 tick 數 | fine | coarse | merge_break | safety:ground | safety:g_limit | safety:speed_floor | alt_no_dive | alt_hard_climb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) 追不上 | 13 | 234,000 | 0.00% | 94.42% | 0.03% | 0.62% | 0.11% | **4.83%** | 13.60% | 5.87% |
| (b) 收不進 | 66 | 1,100,865 | 1.14% | 89.57% | 0.67% | 1.39% | 0.19% | 7.04% | 13.29% | 6.32% |
| (c) 保持不住 | 409 | 6,799,143 | 17.60% | 75.91% | 0.69% | 2.96% | 0.16% | 2.69% | 18.79% | 7.75% |

`n_tag_lag_range`（近距離 300 m 站位軟化，見 `lag_range_m=150`）在三類都
< 0.1%，因為攻擊區距離下限 152.4 m 已經高於 150 m 觸發點，幾乎不會同時
發生。`safety:speed_floor`（低於 180 kt）比例以 (b) 類最高（7.04%），
(a) 類 4.83% 次之，(c) 類 2.69% 最低——只是描述性觀察，未深究原因
（速度地板屬於既有 `diagnose_safety_0929b.py` 的範疇）。

（來源：`q1_rounds.csv` 逐局 `n_*` 欄位手動彙總，可用
`python -c "import pandas as pd; ..."` 依上文查詢重現，或直接用
`q1_summary_by_group.csv` 依 opponent/geometry/distance 拆開看。）

### 1.5 bfm_v0 對手深入（0 擊殺，90 局全部 timeout）

`bfm_v0_deep_dive.json`（去重後 90 局，見 §0）：

- mode_a（A／候選側）：**coarse 88.19%、fine 僅 1.24%**、merge_break
  0.65%、safety:ground 2.65%、safety:g_limit 0.16%、
  **safety:speed_floor 7.11%**、alt_no_dive 17.42%、alt_hard_climb 8.43%。
- mode_b（bfm_v0 對手側）：`arena/agents/bfm_v0.py` 沒有 `self.mode`
  屬性，所以 `_tick_mode` 只有在 SafetyWrapper 觸發時才寫入
  `safety:*`（ground 8.52%、g_limit 0.06%、speed_floor 2.34%），其餘
  約 89.1% 的 tick `mode_b` 是空字串——**無法從 mode_b 看出 bfm_v0 自己在
  fine／coarse 追蹤哪個階段**，這是 bfm_v0 本身沒有暴露該資訊，不是本分析
  的缺陷。
- 角度／距離分布（90 局、162 萬 tick 池化）：

  | 欄位 | p10 | 中位數 | p90 | 平均 |
  |---|---:|---:|---:|---:|
  | `ta_a_deg`（A 對 B） | 10.29° | 50.60° | 119.37° | 56.88° |
  | `ta_b_deg`（B 對 A） | 42.26° | 103.51° | 141.22° | 98.81° |
  | `aa_a_deg`（A 是否咬 B 尾） | 38.78° | 76.49° | 137.74° | 81.19° |
  | `aa_b_deg`（B 是否咬 A 尾） | 60.63° | 129.40° | 169.71° | 123.12° |
  | `distance_m` | 931 | 1844 | 3491 | 2059 |

- 誰咬誰（`ta_b_deg`／`aa_a_deg`，見 §0 對這兩欄的定義）：
  A 的機頭對準 B（`ta_a<30°`）佔 36.68% tick；B 的機頭對準 A
  （`ta_b<30°`）只佔 6.74%。A 咬到 B 尾後方（`aa_a<30°`）4.15%；B 咬到
  A 尾後方（`aa_b<30°`）2.42%。綜合「機頭對準且大致在對方後方」
  （`ta<30° 且 aa<60°`）：A 對 B 15.51%、B 對 A 0.71%——A 在方位角上
  明顯比 B 更常取得優勢位置，但這個優勢幾乎沒有轉換成 fine 追蹤
  （fine 僅 1.24%），更沒有轉換成擊殺。

- 分類（90 局）：(a) 7 局（全部落在 6000 ft 距離格，3000/9000 ft 沒有）、
  (b) 42 局、(c) 41 局；(c) 類距離不合格比例 97.83%（同 §1.3）。

### 1.6 代表性回合

| 分類 | 對手 | round 路徑 | 關鍵時間點 | annotated .acmi |
|---|---|---|---|---|
| (a) 追不上 | bfm_v0 | `runs/eg-rob-opp-s0-2026-09-29/candidate/bfm_v0_6000ft/round_0.csv` | 全局最小 `ta_a_deg=8.07°`（t=114.0s），從未<5° | `.../round_0.annotated.acmi`（0 bookmark，從未進錐） |
| (a) 追不上 | bfm_v0 | `runs/eg-rob-opp-s1-2026-09-29/candidate/bfm_v0_6000ft/round_1.csv` | 最小 `ta_a_deg=5.71°`（t=254.1s），僅差一點點未達 5° 門檻 | `.../round_1.annotated.acmi`（0 bookmark） |
| (a) 追不上 | self | `runs/eg-gl3-others-s0-2026-09-29/candidate/self_3000ft/round_0.csv` | 最小 `ta_a_deg=19.13°`（t=84.2s） | `.../round_0.annotated.acmi`（0 bookmark） |
| (b) 收不進 | bfm_v0 | `runs/eg-rob-opp-s0-2026-09-29/candidate/bfm_v0_3000ft/round_0.csv` | 首次<5° t=58.9s，最小 `ta_a_deg=2.97°`（t=61.3s），從未≤1° | `.../round_0.annotated.acmi`（0 bookmark） |
| (b) 收不進 | bfm_v0 | `runs/eg-rob-opp-s0-2026-09-29/candidate/bfm_v0_3000ft/round_1.csv` | 首次<5° t=71.2s，最小 `ta_a_deg=3.85°`（t=168.0s） | `.../round_1.annotated.acmi`（0 bookmark） |
| (b) 收不進（**crash 提前結束**） | official_sac | `runs/eg-rob-opp-s0-2026-09-29/candidate/official_sac_9000ft/round_2.csv` | 首次<5° t=20.9s，最小 `ta_a_deg=1.08°`（t=24.8s，僅差一點未達 1°），t=44.2s 官方機自撞墜毀、round 結束 | `.../round_2.annotated.acmi`（0 bookmark，僅 2653 frame） |
| (c) 保持不住 | bfm_v0 | `runs/eg-rob-opp-s0-2026-09-29/candidate/bfm_v0_3000ft/round_3.csv` | 首次≤1° t=74.5s，最小 `ta_a_deg=0.20°`，全局 `t_att_a_s` 終值 0.0 s（進錐角度但距離始終不合格） | `.../round_3.annotated.acmi`（0 bookmark——從未同時滿足距離） |
| (c) 保持不住 | safe_official_sac | `runs/eg-gl3-s0-2026-09-29/candidate/safe_official_sac_3000ft/round_3.csv` | 首次≤1° t=28.17s，`t_att_a_s` 終值 1.367 s | `.../round_3.annotated.acmi`（**5 bookmark**：cone in/out + T_att 里程碑） |
| (c) 保持不住（**最接近擊殺**） | official_sac | `runs/eg-rob-opp-s0-2026-09-29/candidate/official_sac_3000ft/round_7.csv` | 首次≤1° t=28.97s，`t_att_a_s` 終值 **2.783 s**（跑滿 300s timeout） | `.../round_7.annotated.acmi`（**6 bookmark**） |

（annotated acmi 由 `tools/annotate_acmi.py --acmi <round_N.acmi>` 產生，
與原始 csv/json 同目錄，副檔名 `.annotated.acmi`。(a)/(b) 類回合的
bookmark 數多為 0，因為 `t_att_a_s` 全程沒有成長，`ConeEventTracker` 沒有
「進錐」事件可標；這本身就是 (a)/(b) 與 (c) 最直接的視覺差異。）

## 2. g_loop_v3 之後的出錐原因分布

### 2.1 方法與「工具是否需要調整」的檢查

`tools/analyze_cone_exit.py` 第 147 行寫死 `cfg = BfmV1Config()`（預設值，
不是 0929b）。逐一檢查該工具的 `tick_features()`/`fine_target_g()`/
`compute_geometry()` 呼叫點實際讀取的 cfg 欄位，只有
`lead_time_s`、`fine_track_deg`、`g_target_fine_min`、`g_target_fine_max`、
`g_target_max`、`elev_full_deg`、`coarse_lead_v1` 這 7 個——而 `V1_BASE_0929b`
的 override 集合（`merge_break_v1`／`merge_lag_v1`／`elev_g_kp`／
`alt_no_dive_m`／`alt_hard_climb_m`／`merge_break_warning_s`／
`merge_break_safety_radius_m`／`g_loop_v3`）完全不碰這 7 個欄位。實跑檢查
（`manifest.json` `cone_exit_tool_assumption_check`）確認兩者在這 7 個欄位
上**逐一相同**（`differs_between_default_and_0929b: {}`）。

**結論：該工具寫死的預設假設，對 0929b 這個特定 override 組合而言仍然成立**
——用預設 cfg 或用正確建構的 0929b cfg 跑這個工具，數值輸出完全一致。
不過這只是巧合（0929b 剛好沒碰那 7 個欄位），不是普遍保證；本分析仍然
自己用 `arena.agent_spec.parse_agent_spec("V1_BASE_0929b")` +
`apply_overrides` 建構了正確的 0929b cfg 並傳給 import 進來的
`tick_features`/`classify`（不修改 `tools/analyze_cone_exit.py` 本身），
未來任何會動到這 7 個欄位的新 preset，都必須重做這個檢查。

範圍：與 `docs/cone-exit-analysis.md` 對齊，只取 safe_official_sac／
beam_passing（`runs/eg-gl3-s0..s5-2026-09-29`，180 局，未受 bfm_v0 去重影響）。
分類規則、門檻值（`AIL_DEAD=0.1`、`OSC_AIL_FLIPS=2`、`ELEV_SAT=0.95`、
`G_SHORT=0.3`、`ROLL_ALIGNED_DEG=20.0`）完全沿用原工具，未改動。

180 局裡共有 128 局在窗口邊界內至少出現過 1 次出錐事件（與原工具同樣的
邊界排除規則）——**128 局是擊殺局＋非擊殺局合計**：其中 81 局是非擊殺局
（貢獻下表的 183 次出錐），另外 47 局是擊殺局（貢獻 §2.2 表格下方另列
的 119 次出錐，見 `q2_summary_0929b.json` 的 `kill_rounds`／
`non_kill_rounds` 兩個欄位；81+47=128、183+119=302 次出錐總計）。

### 2.2 新舊分布並排（非擊殺局：81 局、183 次出錐）

| 主分類 | 舊（pre-g_loop_v3，2026-09-26，60 局，104 次出錐） | 新（0929b，非擊殺局 81 局、183 次出錐） | 變化 |
|---|---:|---:|---:|
| crossed_through_center（穿心） | 45（43.3%） | 45（24.6%） | **−18.7pp** |
| lateral_drift_no_osc（側向漂移） | 30（28.8%） | 68（37.2%） | +8.4pp，仍為新分布最大宗 |
| target_below_nose（目標在下方未穿心） | 11（10.6%） | 20（10.9%） | 持平 |
| aileron_chatter（副翼震盪） | 8（7.7%） | 14（7.7%） | 持平 |
| vertical_above_other（在上方其他） | 6（5.8%） | 19（10.4%） | +4.6pp |
| safety_override | 3（2.9%） | 6（3.3%） | 持平 |
| g_starvation（G 不足） | 1（1.0%） | 11（6.0%） | +5.0pp，相對倍數最大（×6） |

（圖 `q2_cone_exit_old_vs_new.png`；資料 `q2_cone_exits_0929b.csv`、
`q2_summary_0929b.json`。擊殺局的出錐分布另見 `q2_summary_0929b.json`
`kill_rounds` 欄位：119 次出錐，`lateral_drift_no_osc` 31.1%、
`crossed_through_center` 23.5%、`vertical_above_other` 20.2%、其餘同量級。）

穿心（crossed_through_center）在非擊殺局的占比從舊分布最大宗（43.3%）
降到新分布第二（24.6%），側向漂移（lateral_drift_no_osc）從第二大
（28.8%）變成最大宗（37.2%）；g_starvation 的次數與占比都明顯上升
（1→11 次、1.0%→6.0%）。以上為純數值變化描述。

## 3. 前置瞄準點與真實位置的角度差

### 3.1 方法

`off_boresight_deg`＝對前置瞄準點（`compute_geometry` 的 `aim_ned`）的
全 3D 偏軸角；`off_boresight_actual_deg`＝對真實目標位置的偏軸角。兩者
皆用 `tools/diagnose_tracking_0929b.py` 的向量化版本對**去重後全部 660 局、
每個 tick**重算（§0 已驗證與 scalar 版本一致到浮點誤差量級）。分箱：
`mode_a` 去除 `safety:*`／`merge_break` 後的 base token（fine／coarse）×
referee `ta_a_deg` 區間（<1°、1–3°、3–5°、5–15°，5° 以上不分箱）。
「出錐前 0.5s」欄位重用 §2 對 safe_official_sac／beam_passing 偵測到的
出錐 tick，取其前 30 tick（0.5 s，與 `analyze_cone_exit.py` 的 `PRE` 相同）。

### 3.2 結果

| mode | TA 區間 | tick 數 | \|diff\| 中位數 | \|diff\| p90 | \|diff\| 平均 | diff 中位數（有號） | diff p10（有號） | diff p90（有號） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fine | <1° | 632,764 | 0.044° | 0.286° | 0.100° | +0.002° | −0.067° | +0.262° |
| fine | 1–3° | 1,043,083 | 0.441° | 1.292° | 0.581° | +0.346° | −0.266° | +1.234° |
| coarse | 1–3°* | 7,048 | 0.821° | 1.880° | 0.926° | +0.332° | −1.276° | +1.630° |
| fine | 3–5°* | 6,656 | 1.176° | 2.345° | 1.272° | +1.082° | −0.559° | +2.336° |
| coarse | 3–5° | 711,062 | 1.117° | 2.240° | 1.184° | +0.957° | −0.655° | +2.136° |
| coarse | 5–15° | 1,990,346 | 1.569° | 2.920° | 1.609° | +1.356° | −0.911° | +2.814° |
| — | 出錐前 0.5s（9060 tick，302 次出錐中前 30 tick） | 9,060 | 0.321° | 0.939° | 0.475° | +0.126° | −0.688° | +0.651° |

（此表跨去重後 660 局重算，除出錐前 0.5s 這列取自 safe_official_sac／
beam_passing——未受 bfm_v0 去重影響、數字與去重前完全一致——其餘各列
tick 數因 bfm_v0 的 60 局重複回合被排除而略降，數值變化都在小數點後
第 2–3 位量級。）

\* `coarse|1–3°` 與 `fine|3–5°` 這兩列的 tick 數（7,048 / 6,656）明顯比
相鄰的 `fine|1–3°`（104 萬）與 `coarse|3–5°`（71 萬）小兩個數量級——這是
§0 說明的「obs 與 metric 差 1 tick」邊界產物：`mode_a` 的 fine/coarse 判斷
用的是控制器*當下*重算的 `off_boresight_actual_deg`（本 tick 的 obs），
分箱用的是*下一列*的 referee `ta_a_deg`，在 3° 邊界附近偶爾跨界，屬於
預期中的小樣本雜訊，不是資料錯誤。

有號 diff＝`off_boresight_deg − off_boresight_actual_deg`，正值代表前置
瞄準點比真實目標位置需要更大的偏軸角（前置點偏向真實目標的外側）。
中位數在所有 TA 區間都是正值，且隨 TA 增大而增大（fine|<1° 的 +0.002° 到
coarse|5–15° 的 +1.356°）——這與 `lead_scale=min(1, TA/3)` 隨 TA 增大而增大
（見 `arena/agents/bfm_v1.py` `compute_geometry`）是同一個已知機制的直接
數值結果，此處只做量化，不評論是否需要調整。

出錐前 0.5 s 的差值（中位數 0.321°、p90 0.939°）落在 `fine|1–3°`
（中位數 0.441°、p90 1.292°）與 `fine|<1°`（中位數 0.044°）之間——與出錐
定義本身在 TA≈1° 附近發生一致。

（圖 `q3_aim_point_angle_diff.png`；資料 `q3_aim_point_angle_diff.csv`。）

## 4. 驗收條件自查

1. 所有非擊殺回合皆分類，13+66+409=488＝非擊殺回合數；分類規則見 §1.1。**通過**。
2. 出錐分布新舊並排表見 §2.2；工具假設檢查見 §2.1（結論：0929b 這組
   override 不影響該工具讀取的欄位，數值上不需調整，但方法上已改用正確
   建構的 0929b cfg）。**通過**。
3. 瞄準點角度差按 mode（fine/coarse）與 TA 區間（<1/1-3/3-5/5-15°）分表，
   含中位數與 p90（另加平均與有號 p10/p90）見 §3.2。**通過**。
4. 全文（含腳本註解）未包含任何控制律修改建議或參數建議。**通過**（自查：
   全文搜尋「建議」「應該」「可以改」「考慮調整」等字樣，「應該」「可以改」
   「考慮調整」0 命中；「建議」只出現在本文件開頭與本條自查句本身，用來
   聲明「不含任何控制律修改建議」，是對文件性質的描述，不是本報告自己
   提出的建議）。
5. 腳本可重跑，指令見下。**通過**。

## 5. 重跑

```bash
# 完整重算（原始 720 局，去重後 660 局進入分析，數分鐘）：
.venv/Scripts/python.exe tools/diagnose_tracking_0929b.py \
    --out-dir runs/diagnosis-0929b-tracking-2026-09-30

# 只重畫圖（沿用已算好的 CSV，數秒）：
.venv/Scripts/python.exe tools/diagnose_tracking_0929b.py \
    --out-dir runs/diagnosis-0929b-tracking-2026-09-30 --plots-only

# 重製代表性回合的 annotated ACMI（範例）：
.venv/Scripts/python.exe tools/annotate_acmi.py \
    --acmi runs/eg-gl3-s0-2026-09-29/candidate/safe_official_sac_3000ft/round_3.acmi
```

## 6. 檔案清單

- 腳本：`tools/diagnose_tracking_0929b.py`
- 輸出目錄：`runs/diagnosis-0929b-tracking-2026-09-30/`
  - `dedup_excluded_rounds.csv`（因與其他 batch 重跑同 seed 同對手而被排除的
    60 局 bfm_v0 清單，見 §0）
  - `q1_rounds.csv`（去重後逐局分類＋mode 時間占比原始計數）
  - `q1_summary_by_group.csv`（按 opponent×geometry×distance×class 彙總）
  - `q1_summary_by_opponent.csv`（按 opponent×class 彙總）
  - `bfm_v0_rounds.csv`／`bfm_v0_deep_dive.json`（bfm_v0 深入分析，90 局）
  - `q2_cone_exits_0929b.csv`／`q2_summary_0929b.json`（出錐重分類，未受
    bfm_v0 去重影響）
  - `q3_aim_point_angle_diff.csv`（瞄準點角度差分箱統計）
  - `manifest.json`（cfg 假設檢查、向量化驗證、資料異常清單、彙總計數、
    去重統計 `n_rounds_excluded_as_duplicate`、§1.3 的
    `class_c_dist_out_stats`）
  - `q1_class_by_opponent.png`／`q2_cone_exit_old_vs_new.png`／`q3_aim_point_angle_diff.png`
- 代表性回合 annotated ACMI：見 §1.6 表格最後一欄，與各自的
  `round_N.csv`/`round_N.json` 同目錄。
