# V1_BASE_0929b 安全面診斷（低高度事件 + merge_break 進入姿態）

2026-09-30。純診斷分析，只量化與描述現象，不含任何控制律修改建議。控制律怎麼改由使用者自己決定。

## 0. 範圍與方法

- 資料來源：`runs/` 下 18 個 candidate 目錄，原始共 780 個回合（round_*.csv + round_*.json），全部是定版控制器 `V1_BASE_0929b` 的既有 eval 紀錄，本次沒有重新跑 arena/player 任何模擬。清單見下方「重跑」章節，與 `tools/diagnose_safety_0929b.py` 內 `CANDIDATE_DIRS` 完全一致。
- **去重**：`runs/eg-rob-opp-s{0,1}-2026-09-29/candidate/bfm_v0_*` 與 `runs/eg-gl3-others-s{0,1}-2026-09-29/candidate/bfm_v0_*` 的 `round_*.csv` 逐位元組相同（同 seed 同對手被跑了兩次，sha256 核對，共 60 局）。腳本以「同一 `opponent_dir`（含距離）內 sha256 相同只留先出現者」規則去重——`CANDIDATE_DIRS` 遍歷順序令 `eg-rob-opp-s{0,1,2}` 先於 `eg-gl3-others-s{0,1}`，故保留前者（含未重複的 s2）、排除後者的 bfm_v0 60 局；`eg-gl3-headon` 的 bfm_v0（不同種子、sha256 不同）未被排除。被排除的 60 局清單見
  `runs/diagnosis-0929b-safety-2026-09-30/dedup_excluded_rounds.csv`。**去重後共 720 個回合**進入本文以下所有統計（`summary.json` 的 `n_rounds_scanned_before_dedup=780`／`n_rounds_excluded_as_duplicate=60`／`n_rounds_scanned=720`）。
- 「0929b 側」判定：candidate 目錄下每個 opponent 子目錄，side A 一律是 0929b（`arena/match.py run_match(agent_a=candidate, agent_b=opponent)`，經 `tools/eval_gate.py::_run_cell` 確認）；子目錄名稱以 `self_` 開頭的（both sides 都跑 `V1_BASE_0929b`）另外把 side B 也算進去。去重後 720 回合中 90 回合是 `self_*`（雙側都算），其餘 630 回合單側，合計 **810 個「0929b 側 × 回合」樣本**（90×2 + 630×1，逐對手拆分見 1.4 節）。
- `V1_BASE_0929b` 實際展開後的守衛參數（`arena/agent_spec.py` NAMED_SPECS，腳本內用 `parse_agent_spec` + `apply_overrides` 重建，非手抄）：`alt_no_dive_m=1800`、`alt_hard_climb_m=1500`、`merge_break_warning_s=6.0`、`merge_break_safety_radius_m=150`、`merge_break_v1=True`；`SafetyConfig.floor_m=600`、`g_soft=7.0`（皆為預設值，spec 沒覆寫這兩個）。
- 控制層歸屬只讀既有 CSV 的 `mode_a`/`mode_b` 欄位（`arena/mode_label.py` 逐 tick 算好、直接落地，本次沒有重算）：含 `safety:ground` 判定為 SafetyWrapper 地面規則本 tick 接管；含 `merge_break` 判定為核心 merge_break 分支（繞過 `alt_no_dive`/`alt_hard_climb`）；含 `alt_hard_climb`/`alt_no_dive` 判定為核心高度守衛；其餘（`fine`/`coarse` 系列無守衛標籤）判定為純追擊、無守衛介入。
- 產出表格全部在 `runs/diagnosis-0929b-safety-2026-09-30/`（見「檔案清單」）。代表性回合另外跑過 `tools/annotate_acmi.py`，`.annotated.acmi` 路徑列在對應段落。

---

## 1. 低高度事件成因

### 1.1 總覽

| 項目 | 數量 |
|---|---|
| 掃描回合數（去重後，見 §0） | 720（18 個 candidate 目錄；原始 780 局中 60 局為重跑重複，已排除） |
| 0929b 側高度 < 600 m 事件（連續段） | **82**，分布在 59 個回合 |
| 0929b 側高度 < 1000 m 但未低於 600 m 的事件 | **547**，分布在 237 個回合（與 <600m 事件合計 629 個 <1000m 連續段） |
| 相撞回合總數（全部 720 回合，非僅低高度事件） | 1（見第 2.3 節） |

82 個 <600m 事件的控制層歸屬（在 1800/1500/600 m 三個門檻的**進入 tick**分別查 `mode` 欄）只出現兩種 category（機制上互斥，見 1.2）：

| category | 事件數 | 佔比 |
|---|---|---|
| `core guard triggered before floor`（核心 `alt_no_dive`/`alt_hard_climb` 在到 600 m 之前已出現在 mode 裡） | 66 | 80.5% |
| `safety:ground already active at 1800 m crossing`（進 1800 m 時 `safety:ground` 已經在 mode 裡，即地面規則靠 5 s look-ahead 提早介入） | 16 | 19.5% |
| `merge_break bypass`（三個門檻任一 crossing 時 mode 含 `merge_break`，即繞過核心高度守衛） | **0** | 0% |

**82 個事件裡沒有一個是在 merge_break 分支繞過核心高度守衛「期間發生」的。** 進一步查了每個事件進入 <600m 前 10 秒的 mode 序列（`pre10s_mode_rle` 欄），82 個裡只有 1 個（`eg-gl3-headon-2026-09-29/bfm_v0_3000ft/round_7`，未受去重影響）在這 10 秒窗口內出現過 `merge_break` 字樣，且只維持 0.13 s（`[-10.00,-9.90] merge_break+merge_break_v1`），隨後立刻回到 `coarse` 分支並依序經過 `alt_no_dive`→`alt_hard_climb`→`safety:ground`；換言之這個事件的成因仍歸類為「核心守衛有觸發」，不是 merge_break 繞過。

**82/82（100%）最終都由 `safety:ground` 接管。** 從 `safety:ground` 接管起點到本次事件最低高度點的時間與高度損失（跨全部 82 個事件）：

| 統計量 | 接管→最低點時間 (s) | 接管→最低點高度損失 (m) |
|---|---|---|
| min | 6.45 | 650.2 |
| 25% | 6.80 | 920.4 |
| median | 6.89 | 986.3 |
| 75% | 7.39 | 1179.1 |
| max | 8.77 | 1936.3 |

即：這 82 次事件裡，`safety:ground` 一旦接管，一律要再等 **6.5–8.8 秒（中位數 6.9 秒）**、再往下掉 **650–1936 m（中位數 986 m）** 才會觸底。

### 1.2 三個門檻 crossing 的下降率 / pitch / 速度

「進入門檻時」定義為：往下穿越該門檻、且一路連續低於該門檻直到進入 <600m 事件那個 tick 的**最早**一格（`find_descent_crossing`，即這次下降真正開始跌破該門檻的時刻，不是任意一次短暫穿越）。下降率為 `own_vd_fps * FT2M`（正值 = 下降，與 `arena/agents/safety.py` 算 `vd_mps` 的定義相同）；速度為 `own_vc_fps` 換算節（與 `SafetyConfig.min_speed_kt` 比較用的同一個量）。

| category | 門檻 | n | 下降率 mean (m/s) | median | max |
|---|---|---|---|---|---|
| core guard triggered before floor | 1800 m | 66 | 123.6 | 115.3 | 238.8 |
| | 1500 m | 66 | 180.8 | 177.6 | 259.7 |
| | 600 m | 66 | 77.5 | 85.4 | 153.3 |
| safety:ground already active | 1800 m | 16 | 296.5 | 300.4 | 338.3 |
| | 1500 m | 16 | 284.3 | 286.1 | 312.5 |
| | 600 m | 16 | 105.1 | 92.9 | 161.6 |

全部 82 個事件在 1500 m 門檻的下降率中位數是 183.5 m/s（全距 63.7–312.5 m/s），到 600 m 門檻時中位數已降到 87.3 m/s（全距 7.5–161.6 m/s）——也就是說「地面規則接管後仍要 6.9 秒 / 986 m 才觸底」的這段期間，下降率確實有被壓低，但不是瞬間停止。

`safety:ground already active` 這一類（16 個事件，未受去重影響）在 1800 m 門檻的下降率（mean 296.5 m/s）明顯比 `core guard triggered` 那一類（mean 123.6 m/s）快超過一倍——這類事件是在還沒到 1800 m 之前，靠 `look_ahead_s=5.0` 的預測下降就先觸發了地面規則，而非等到核心 `alt_no_dive`/`alt_hard_climb` 先出手。

### 1.3 <1000 m 但未到 <600 m 的 547 個事件

這 547 個事件在「進入 1000 m 門檻」那個 tick 的控制層：

| 進入 1000m 時的層 | 事件數 |
|---|---|
| `safety:ground` | 537（98.2%） |
| `core:alt_hard_climb` | 10（1.8%） |

即：全部 629 個 <1000m 事件（547 + 82）中，87.0%（547/629）在 <600m 之前就被攔下；13.0%（82/629）繼續掉到 <600m。而在攔下成功的 547 個裡，98.2% 是 `safety:ground` 在 1000m 這個時間點已經在場（不是核心守衛單獨攔下）。

### 1.4 依對手類型 / 側別分布

去重後每個對手的「0929b 側-回合」總數（分母，見 §0）：self 180（90 局×2 側）、bfm_v0 120（`eg-rob-opp-s{0,1,2}` 90 局 + `eg-gl3-headon` 30 局，`eg-gl3-others` 的重複 60 局已排除）、safe_official_sac 360、official_sac 90、straight 60，合計 810。

| 對手 | <600m 事件數 | <1000m-only 事件數 | merge_break 段數 | 該對手總「0929b 側-回合」數 | <600m 事件 / 側-回合 | merge_break 段 / 側-回合 |
|---|---|---|---|---|---|---|
| self（雙方都是 0929b） | 46 | 290 | 609 | 180 | 0.256 | 3.383 |
| bfm_v0 | 14 | 81 | 168 | 120 | 0.117 | 1.400 |
| safe_official_sac | 19 | 148 | 255 | 360 | 0.053 | 0.708 |
| official_sac | 3 | 28 | 27 | 90 | 0.033 | 0.300 |
| straight | 0 | 0 | 0 | 60 | 0.000 | 0.000 |

（除 bfm_v0 外，其餘對手的事件/段數皆未受去重影響——重複的 60 局本來就全部是 bfm_v0 對手。）

<600m 事件裡 side=a 59 個、side=b 23 個，全部 side=b 事件都落在 `self_*` 子目錄（符合設計：非 self 對局時 side B 是對手、不是 0929b，未列入）。

另外，去重後的 720 回合中有 60 回合以 `crash`（對手海拔 <50 m）結束，但這 60 回合的 `sides_0929b` 全部是 `["a"]`、對手全部是未包 `SafetyWrapper` 的裸 `official_sac`（例：`eg-rob-opp-s0-2026-09-29/official_sac_3000ft/round_0`，實測 side A 全程最低 1518 m、side B 最低 50.9 m）——這 60 個 crash 是對手自己觸地，不是 0929b 側，依規格範圍未列入上面任何一張表。

### 1.5 代表性回合（3 個，各自 annotate 過 .acmi）

**A. `eg-gl3-s5-2026-09-29/safe_official_sac_9000ft/round_9`（side a）── 剛好壓線、核心守衛先觸發**
- `runs/eg-gl3-s5-2026-09-29/candidate/safe_official_sac_9000ft/round_9.annotated.acmi`
- 1800 m crossing @ t=159.600s：pitch=-63.04°、下降 238.79 m/s、mode=`...+alt_no_dive`（核心守衛已介入）。
- 1500 m crossing @ t=160.767s（1.17 s 後）：下降升到 259.68 m/s、pitch=-62.24°，mode 已變 `safety:ground`（`core guard triggered before floor` 類別中最快，見 1.2 節表；全體 82 事件在 1500 m 門檻的最快是 312.54 m/s，屬 `safety:ground already active` 類別）。
- 600 m crossing @ t=166.550s：下降已降到 9.06 m/s、pitch=+6.09°（機頭已拉起）。
- 最低點 t=166.700s，高度 599.2 m（只比 floor 低 0.8 m），t=166.867s 即回升出 <600m 區間（此段僅維持 0.317 s）。

**B. `eg-gl3-headon-2026-09-29/bfm_v0_3000ft/round_7`（side a）── 本次掃描最低點、核心守衛觸發後仍持續俯衝**
- `runs/eg-gl3-headon-2026-09-29/candidate/bfm_v0_3000ft/round_7.annotated.acmi`
- 進入 <600m 前 10 秒序列：`[-10.00,-9.90] merge_break+merge_break_v1 → [-9.88,-7.92] coarse+merge_lag_v1(:extend) → [-7.90,-7.05] coarse+merge_lag_v1+g_loop_v3 → [-7.03,-4.90] +alt_no_dive → [-4.88,-4.62] +alt_hard_climb → [-4.60,+0.00] safety:ground`（唯一在 82 個事件裡於 pre-10s 窗口出現過 merge_break 字樣的個案，但只維持 0.13 s，且發生在核心守衛介入之前，本事件仍歸類「核心守衛有觸發」；`eg-gl3-headon` 的 bfm_v0 種子與 `eg-rob-opp`/`eg-gl3-others` 都不重複，未受去重影響）。
- 1800 m crossing @ t=133.850s：pitch=-51.70°、下降 122.05 m/s，`alt_no_dive` 已在 mode。
- 1500 m crossing @ t=136.000s：pitch=-75.36°（幾乎垂直朝下）、下降 163.86 m/s，`alt_hard_climb` 已在 mode。
- 600 m crossing @ t=140.883s：下降仍有 153.33 m/s、pitch=-28.40°（仍在俯衝），`safety:ground` 接管。
- 最低點 t=144.000s，高度 **346.6 m**（本次掃描 82 個事件裡最低），距 `safety:ground` 接管起點（t≈136.28s）共 7.717 s、掉了 1105.0 m。

**C. `eg-gl3-s2-2026-09-29/safe_official_sac_3000ft/round_2`（side a）── `safety:ground` 早在 1800 m 前就已接管，仍掉最多高度**
- `runs/eg-gl3-s2-2026-09-29/candidate/safe_official_sac_3000ft/round_2.annotated.acmi`
- 進入 <600m 前 10 秒只有兩段：`[-10.00,-5.42] coarse+merge_lag_v1+g_loop_v3 → [-5.40,+0.00] safety:ground`——地面規則在還沒到 1800 m 之前（look-ahead 預測）就已介入。
- 1800 m crossing @ t=139.000s：pitch=**-86.30°**（近乎垂直）、下降 271.10 m/s，mode 已是 `safety:ground`。
- 1500 m crossing @ t=140.083s：下降 275.46 m/s（`safety:ground already active` 類別在 1500 m 門檻的最快是 312.5 m/s，見 1.2 節表；C 這筆在該類 16 筆裡排第 12 快，低於該類中位數 286.1 m/s）。
- 600 m crossing @ t=143.950s：下降仍有 161.63 m/s。
- 最低點 t=146.900s，高度 353.0 m（本次掃描第二低），從接管起點（t≈138.55s）到最低點共 8.35 s、掉了 **1563.3 m**（三個代表案例中最大；全體 82 事件裡損失最大的是 `eg-rob-diverging-s0-2026-09-29/safe_official_sac_3000ft/round_3`，掉了 1936.3 m，接管到最低點花了 8.767 s，最低點 459.6 m）。

---

## 2. merge_break 進入姿態與結果

### 2.1 總覽

去重後 720 回合裡共有 313 個回合出現過至少一次 merge_break 段，合計 **1059 個連續 merge_break 段**（側別計，self 對局兩側各自算；重複排除的 60 局 bfm_v0 中原有 40 段隨之排除，見 §0 去重規則）。每段記錄：進入 tick 的本機 roll、`_hook_merge_break` 用同一套死區規則（`|break_side_signed|<2.0` → 固定 -1；否則依號取號）重算出的 `target_roll_deg`（±80°）、與其誤差（bank error，°）、當時距離、以及用 `arena.agents.bfm_v1.compute_geometry` 配 `V1_BASE_0929b` config 重算的 `time_to_cpa_s`/`predicted_miss_m`/`break_side_signed`、雙方姿態（roll/pitch/yaw）。

### 2.2 進入時 bank error 分布與結果

| bank error 區間 (°) | 段數 | 該段內最近距離 mean (m) | median (m) | min (m) | 段內出現相撞（距離<15m）次數 | 相撞率 | 平均花多久到 <45° | 平均花多久到 <15° |
|---|---|---|---|---|---|---|---|---|
| [0,15) | 56 | 207.6 | 137.2 | 33.2 | 0 | 0.00% | 0.00 s（進入時已 <45°） | 0.00 s（進入時已 <15°） |
| [15,45) | 37 | 478.2 | 380.6 | 100.9 | 0 | 0.00% | 0.00 s（進入時已 <45°） | 1.15 s |
| [45,90) | 345 | 504.4 | 424.5 | 19.7 | 0 | 0.00% | 1.19 s | 1.81 s |
| [90,135) | 357 | 411.1 | 227.9 | 47.1 | 0 | 0.00% | 1.52 s | 2.04 s |
| [135,180) | 264 | 291.6 | 135.7 | 11.9 | 2（見 2.3） | 0.76% | 1.89 s | 2.27 s |

全段 1059 個裡，進入時 bank error 已經 <15°（幾乎不用轉）只佔 5.3%（56/1059）；「該段內最近距離」中位數從 [15,45) 到 [135,180) 不是單調遞減：[15,45) 380.6 m → [45,90) 反而回升到本表最高的 424.5 m → [90,135) 降到 227.9 m → [135,180) 135.7 m（本表最低）。[135,180) 區間是唯一出現相撞的區間。

到 <45°／<15° 的時間：全部 1059 段中，936 段（88.4%）在段落結束前有到過 <45°，867 段（81.9%）到過 <15°；123 段全程沒到 <45°、192 段全程沒到 <15°（多半是段落本身很短或被更早的事件截斷，未進一步逐段細分原因）。到 <45° 的時間全體 mean=1.34 s / median=1.43 s，到 <15° 的時間 mean=1.87 s / median=2.00 s。

段落如何結束（`segment_end_mode_after`，即該段落後一個 tick 的 mode，完整分類見 `classify_segment_end()` 與 `merge_break_segment_end_breakdown.csv`，五類互斥、加總＝1059）：

| 結束類別 | 段數 | 說明 |
|---|---:|---|
| `coarse_extend` | 938 | 轉回 `coarse+merge_lag_v1:extend+...`（含/不含 `lag_range`），不帶 `alt_no_dive`/`alt_hard_climb` 標籤 |
| `safety_takeover` | 74 | 被 `safety:g_limit`／`safety:speed_floor`／`safety:ground` 接手 |
| `coarse_extend_with_alt_guard` | 36 | 轉回 `coarse+merge_lag_v1:extend+...`，但同時帶 `alt_no_dive` 和/或 `alt_hard_climb` 標籤（先前版本漏列進 `coarse_extend`，見下） |
| `round_end` | 10 | 段落結束點就是回合本身結束：8 段是 300 s timeout 卡在段落中間、2 段是相撞（見 2.3） |
| `fine_extend` | 1 | 轉回 `fine+merge_lag_v1:extend+g_loop_v3`（唯一一段，未帶 alt 標籤） |

（先前版本此段落只手動加總了「轉回 coarse+extend 不帶 alt 標籤」974 段 + `safety:*` 接手 75 段 + 回合結束 11 段＝1060／1099，漏列了 38 段帶 `alt_no_dive`/`alt_hard_climb` 標籤的 coarse+extend 與 1 段 fine+extend，共 39 段；本版改用上表的互斥分類，五類之和 938+74+36+10+1=1059，與 `n_merge_break_segments` 一致。）

### 2.3 相撞回合（720 回合中唯一一個）

**`eg-gl3-others-s1-2026-09-29/self_6000ft/round_9`**（雙方都是 0929b 自我對戰），`round_9.json`：`reason="collision"`, `winner="b"`, `round_time_s=192.767`, 最終距離 11.88 m。
annotate 過：`runs/eg-gl3-others-s1-2026-09-29/candidate/self_6000ft/round_9.annotated.acmi`；最後 3 秒逐 tick 資料：`runs/diagnosis-0929b-safety-2026-09-30/collision_last3s/eg-gl3-others-s1-2026-09-29__self_6000ft__round_9_last3s.csv`。

這個回合裡雙方一共進了 4 次 merge_break（t≈79.55、115.42、149.95、187.57 起），第 4 次以相撞收場：

| 側 | 進入 t (s) | 進入 roll (°) | target bank (°) | bank error (°) | 進入距離 (m) | time_to_cpa_s | predicted_miss_m | 段內最近距離 (m) | 到 <45° (s) |
|---|---|---|---|---|---|---|---|---|---|
| a | 187.567 | -118.72 | 80.0 | 161.28 | 1263.3 | 5.987 | 60.01 | 11.88 | 3.650 |
| b | 187.567 | -122.09 | 80.0 | 157.91 | 1263.3 | 5.987 | 59.97 | 11.88 | 3.550 |

最後 3 秒（每 0.5 s 取樣 + 最後 5 tick）雙方 mode 全程都是 `merge_break+merge_break_v1`、距離單調下降、roll 幾乎同步變化到相近角度（t=192.767 時 a=66.48°、b=68.48°，相差僅 2°），最終在 t=192.767s 於距離 11.88 m 判定相撞：

```
t=189.783  dist=764.07m  a_roll=-140.16° b_roll=-145.84°  mode_a=mode_b=merge_break+merge_break_v1
t=190.283  dist=644.31m  a_roll=-168.28° b_roll=-174.86°
t=190.783  dist=522.25m  a_roll=+157.40° b_roll=+150.46°
t=191.283  dist=397.93m  a_roll=+118.48° b_roll=+111.34°
t=191.783  dist=271.17m  a_roll= +76.41° b_roll= +71.19°
t=192.283  dist=140.91m  a_roll= +58.12° b_roll= +58.38°
t=192.767  dist= 11.88m  a_roll= +66.48° b_roll= +68.48°   <- 相撞
```

本回合（side a 視角）4 次 merge_break 進入時的 `break_side_signed_m` 依序為 -35.02（t=79.550）、-147.66（t=115.417）、-148.95（t=149.950）、-59.93（t=187.567，即相撞這次）——4 次全部是負值，依 `_hook_merge_break` 的死區規則（`break_side_signed<0` → `merge_side=-1.0` → `target_roll_deg=+80°`），side a 每次都鎖定同一個滾轉方向；前 3 次沒有相撞，段內最近距離分別為 1360.15 m、114.60 m、78.80 m，第 4 次才到 11.88 m 判定相撞。

段內最近距離全域最小值（排除相撞段落）出現在 [45,90) bank error 區間：`eg-rob-opp-s2-2026-09-29/bfm_v0_9000ft/round_7`（side a，t=69.033 起），進入 roll=3.23°、target=-80.0°、bank error=83.23°，進入距離 1164.4 m、`time_to_cpa_s=3.936`、`predicted_miss_m=149.11`；到 <45° 花 1.017 s、到 <15° 花 1.45 s；段內最近距離 **19.73 m**（`min_distance_t_s=73.033`），未相撞、回合以 timeout 結束。

[135,180) 這個唯一出現相撞的區間裡，非相撞段落中最接近的一次是 `eg-gl3-s2-2026-09-29/safe_official_sac_3000ft/round_1`（side a，t=174.267 起），進入 roll=86.45°、target=-80.0°、bank error=166.45°，進入距離 212.0 m、`time_to_cpa_s=5.156`、`predicted_miss_m=148.96`；到 <45° 花 2.067 s、到 <15° 花 2.433 s；段內最近距離 **39.74 m**（`min_distance_t_s=179.100`，即段落最後一 tick），未相撞、回合以 timeout 結束。

---

## 3. 資料異常 / 不確定事項

0. **去重**：`runs/eg-rob-opp-s{0,1}-2026-09-29/candidate/bfm_v0_*` 與 `runs/eg-gl3-others-s{0,1}-2026-09-29/candidate/bfm_v0_*` 的 60 局 round_*.csv 逐位元組相同（見 §0）；腳本已排除後者，本文件所有數字都是去重後（720 回合）的結果，被排除的 60 局清單見 `dedup_excluded_rounds.csv`。
1. **60 個 `crash` 結束的回合都是對手方（裸 `official_sac`，無 `SafetyWrapper`）觸地，非 0929b 側**——已在 1.4 節說明並排除在低高度統計之外；本次掃描沒有任何 0929b 側自己以 `crash`（<50 m）結束回合的個案，82 個 <600m 事件的最低點都在 346.6–599.4 m 之間。
2. **82 個 <600m 事件裡 0 個歸類為「merge_break 繞過」**，且只有 1 個事件在進入前 10 秒窗口內出現過極短暫（0.13 s）的 merge_break 字樣——這點與診斷任務原始假設（懷疑 merge_break 繞過核心守衛是低高度事件主因）不同，屬於本次量化的結果，我沒有進一步假設「為什麼」，留給你判斷。
3. **1059 個 merge_break 段中有 123／192 段全程沒有到過 <45°／<15° bank error**——沒有逐段細分是被 6 s `merge_break_warning_s` 窗口本身很短、還是被更早的其他事件（如回合結束、下一次 merge_break 重新鎖存）截斷；如需要這個細分可以再擴充腳本。
4. **`round_ends_in_segment=True` 的 10 個 merge_break 段裡有 8 段是 300 s timeout 卡在段落中間**（不是機動本身的自然結束），與相撞的 2 段（同一次物理相撞事件，a、b 側各記一筆）性質不同，2.2 節的「段落如何結束」統計（見新增的結束類別分類表）已分開列出但沒有進一步排除 timeout 截斷對 bank-error-bin 統計的影響（timeout 段的 bank error 分布未單獨檢查是否偏態）。
5. `annotate_acmi.py` 對 5 個代表性回合的輸出：`bfm_v0_3000ft/round_7`（代表 B）與 `safe_official_sac_3000ft/round_2`（代表 C）各有 `bookmarks=4`（有進過 cone 攻擊包絡）；`safe_official_sac_9000ft/round_9`（代表 A）、`self_6000ft/round_9`（相撞回合）、`safe_official_sac_3000ft/round_1`（merge_break 近距未相撞個案）三個 `bookmarks=0`——查了對應 CSV 的 `t_att_a_s`/`t_att_b_s`，這三回合雙方全程都沒有進入過 cone 攻擊包絡，不是腳本錯誤。

---

## 4. 檔案清單

- 腳本：`tools/diagnose_safety_0929b.py`
- 輸出目錄：`runs/diagnosis-0929b-safety-2026-09-30/`
  - `summary.json` —— 總覽計數（回合數、事件數、分類，含去重前後對照）
  - `dedup_excluded_rounds.csv` —— 因與其他 batch 重跑同 seed 同對手而被排除的 60 局清單（round、csv_path、opponent_dir、duplicate_of、sha256）
  - `rounds_manifest.csv` —— 去重後 720 回合逐回合摘要（sides_0929b、round_reason、各類事件數）
  - `low_alt_600_events.csv` —— 82 個 <600m 事件明細（含 category、三門檻 layer、ground takeover 統計、pre10s mode RLE）
  - `low_alt_1000_only_events.csv` —— 547 個 <1000m-only 事件明細
  - `low_alt_threshold_crossings.csv` —— 每個 <600m 事件在 1800/1500/600m 三個門檻 crossing 的下降率/pitch/速度/mode（long format）
  - `merge_break_segments.csv` —— 1059 個 merge_break 段明細（進入幾何、結果、bank error bin）
  - `merge_break_bank_error_bins.csv` —— 2.2 節的彙總表
  - `merge_break_segment_end_breakdown.csv` —— 2.2 節「段落如何結束」的五類互斥分類彙總表
  - `collision_rounds.csv` —— 相撞回合清單（本次僅 1 筆）
  - `collision_last3s/*.csv` —— 相撞回合最後 3 秒逐 tick 明細
- 代表性回合 `.annotated.acmi`（供 Tacview 開）：
  - `runs/eg-gl3-s5-2026-09-29/candidate/safe_official_sac_9000ft/round_9.annotated.acmi`
  - `runs/eg-gl3-headon-2026-09-29/candidate/bfm_v0_3000ft/round_7.annotated.acmi`
  - `runs/eg-gl3-s2-2026-09-29/candidate/safe_official_sac_3000ft/round_2.annotated.acmi`
  - `runs/eg-gl3-others-s1-2026-09-29/candidate/self_6000ft/round_9.annotated.acmi`（相撞回合）
  - `runs/eg-gl3-s2-2026-09-29/candidate/safe_official_sac_3000ft/round_1.annotated.acmi`（merge_break 近距未相撞個案，2.3 節末段）

## 5. 重跑

```
.venv/Scripts/python.exe tools/diagnose_safety_0929b.py --out-dir runs/diagnosis-0929b-safety-2026-09-30
```

腳本固定讀取檔頭 `CANDIDATE_DIRS` 清單（18 個 candidate 目錄，與本文件 §0 所述一致），不吃額外參數決定輸入範圍；重跑會覆寫 `--out-dir` 底下的所有表格與 `collision_last3s/`。代表性回合的 `.annotated.acmi` 需另外跑（見 `tools/annotate_acmi.py` 說明），不含在本腳本內。
