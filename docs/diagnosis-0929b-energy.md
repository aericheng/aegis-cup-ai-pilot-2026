# V1_BASE_0929b 遠距「角度對了但拉不近」的能量／油門診斷（2026-09-30）

純量測分析，**不含任何控制律修改建議**。所有數字皆可從
`runs/diagnosis-0929b-energy-2026-09-30/` 下的表格重新核對。分析腳本：
`tools/diagnose_energy_0929b.py`（重跑指令見文末）。未修改 `arena/`、
`player/`、`tests/`、任何既有 `tools/` 檔案。

## 0. 資料範圍與方法

- 承接 `docs/diagnosis-0929b-tracking.md`（`tools/diagnose_tracking_0929b.py`）
  的同一組資料、同一個 (c) 類定義：非擊殺回合（`t_att_a_s` 全程未達
  3.0 s）中，`ta_a_deg` 曾經 ≤1°、但整局 `t_att_a_s` 未滿 3 s，即
  `c_closed_cant_hold`（`classify_round`，直接 import 該工具的函式，非重寫）。
- **只取對手 `safe_official_sac`（360 局，含 4 種幾何）與 `official_sac`
  （90 局，`eg-rob-opp-s{0,1,2}`）**，不含 bfm_v0／self／straight。sha256
  去重（同對手內逐位元組相同即排除，規則與 `diagnose_tracking_0929b.py`
  相同）：這兩個對手之間**去重 0 局**（重複只出現在 bfm_v0，見既有報告
  §0）。
- 去重後：`safe_official_sac` 360 局、`official_sac` 90 局，共 450 局；其中
  (c) 類非擊殺回合 **332 局**（`safe_official_sac` 258 局、`official_sac`
  74 局，與既有報告表 1.2 一致）。
- Tick 篩選條件：同一 (c) 類回合裡，`ta_a_deg ≤ 1.0°` 且 `distance_m >
  914.4 m` 的 tick，兩者皆用 referee 的 metric 欄位（非重算值）。332 局
  全部至少命中 1 個這樣的 tick，共 **356,113 個 tick**
  （`manifest.json` `n_selected_ticks_total`；佔既有報告 §1.3 全對手合計
  365,039 個同類 tick 的 97.6%，缺口是 bfm_v0／self 貢獻的部分，量級吻合）。
- **obs 與 metric 欄位差 1 tick 的對齊方式**（回答任務提出的問題）：CSV
  同一列（tick=i）的 `a_*` obs／action（含 `a_throttle`）／`mode_a` 是
  *施加動作前*的狀態算出來的，而同一列的 `distance_m`／`ta_a_deg` 是
  *施加動作、模擬步進後*的狀態。因此第 (i+1) 列的 obs/action/mode 才是
  「對第 i 列 metric 描述的那個物理瞬間」做出的實際回應（第 i+1 列開頭讀到
  的 obs，就是第 i 列 `sim.step()` 結束後留下的同一個狀態，中間沒有再步進）。
  本報告：
  - 用第 i 列的 `ta_a_deg`／`distance_m`（referee 量測）**篩選** tick、
    幫 Q1/Q2/Q3 做距離分箱；
  - 用第 (i+1) 列的 obs／`a_throttle`／`mode_a`（**同一個物理瞬間**的實際
    輸入與輸出）回答「當時油門下了多少、當時速度/高度多少、當時 mode 是
    什麼」；
  - Q5（區段最長連續段）純用第 i 列的 metric 欄位定義連續（不需位移）；
  - Q6（油門公式一致性）改用**同一列**（i+1）自己的 obs 重算
    `range_m`/`closure_mps`，跟同一列自己的 `a_throttle` 比對——這樣完全
    不受 1-tick 位移影響，因為問的是「controller 自己的輸入跟自己的輸出
    是否吻合公式」，不是跟 referee 的 metric 對齊。
  - 篩到的 tick 若剛好是該局最後一列（無第 i+1 列可用），直接捨棄並計數：
    共捨棄 **19 個**（`n_dropped_no_next_row`，佔 356,113+19 的
    0.005%，可忽略）。
- 幾何重算（`range_m`/`closure_mps`）：用與 `diagnose_tracking_0929b.py`
  相同手法（NED 向量化重寫），跑全量前先對同一顆 cell 200 列做 scalar
  `compute_geometry` 交叉驗證：`max|range_m 差|=4.5e-13 m`、
  `max|closure_mps 差|=2.8e-14 m/s`（浮點誤差量級）。
- **無風場檢查**：A 自己的 `a_own_vt_fps`（真空速）vs 自己的地速量值
  （`sqrt(vn²+ve²+vd²)`），同一局 18,000 個 tick，`max diff=2.8e-7 m/s`
  （近乎零）——確認模擬未建風場，因此用 B 的地速量值（B 的 ICD 沒有空速
  欄位）當作 B 空速的近似值是有效的，Q3 的 B 側能量因此帶「proxy」標註。
- `DT_S`：用 `ArenaConfig().dt`（1/60 s）並與 round_0.csv 的 `t` 欄實測差
  （0.016667 vs 0.016666）交叉核對一致。
- g = 9.80665 m/s²（比能量 `E_s = h + v²/(2g)`，v 用真空速/地速如上）。

## 1. A 的油門指令分布（Q1）

整體（356,113 tick）：中位數 **1.0**、p10=**0.662**、p90=**1.0**，
`a_throttle=1.0` 的比例 **59.3%**，`a_throttle<0.5` 的比例僅 **4.6%**。

按距離區間拆（`q1_throttle_by_distbin.csv`）：

| 距離區間 | n | 中位數 | p10 | p90 | =1.0 比例 | <0.5 比例 |
|---|---:|---:|---:|---:|---:|---:|
| 0.9–1.5 km | 67,547 | 1.000 | 0.798 | 1.0 | 65.3% | 1.2% |
| 1.5–3 km | 162,757 | 1.000 | 0.684 | 1.0 | 64.2% | 3.3% |
| 3–5 km | 92,610 | **0.964** | 0.596 | 1.0 | **45.4%**（最低） | 6.8%（第二高） |
| >5 km | 33,199 | 1.000 | 0.399 | 1.0 | 61.8% | 12.4%（最高，但仍是少數） |

按對手（`q1_throttle_by_opponent.csv`）：`safe_official_sac` 中位數 1.0、
=1.0 佔 60.4%；`official_sac` 中位數 1.0、=1.0 佔 52.7%——兩者形狀接近，
未特別分開討論。

**油門在任何距離區間中位數都 ≥0.96，全部 tick 中只有 4.6% 低於
0.5**——最節流的區間是 3–5 km（中位數 0.964），不是最遠的 >5 km（中位數
仍是 1.0）。這個形狀與 Q6 重算的 `_throttle_for_range` 公式完全吻合（見
§6）：`max_closure_mps=80` 是一個相對於 300 m 站位目標很激進的上限，公式
本身在「目前 closure 已經有 30–50 m/s」時就會把油門降到 1.0 以下（P 控制
器設計如此，非另一層節流），但很少壓到 0.5 以下。

## 2. 雙方速度與接近率（Q2）

欄位確認：A 有空速欄位 `a_own_vc_fps`（校正空速）、`a_own_vt_fps`（真空
速，fps，`*0.3048` 轉 m/s）；B（enemy）的 ICD 只有地速分量
`a_enemy_vn/ve/vd_fps`，沒有空速欄位，本報告用
`sqrt(vn²+ve²+vd²)` 當地速量值（§0 已確認無風場，可視為 B 空速的有效近
似）。「接近率」用任務指定的定義——距離的時間微分
`-(distance_m[i+1]-distance_m[i])/dt`，正值＝拉近，不經過
`compute_geometry` 重算。

整體：closure 中位數 **+20.8 m/s**（拉近）、pct 為負（拉開）僅
**19.1%**——**八成一的這類 tick 距離其實正在縮短**，不是原地不動或持續
被拉開。A−B 地速差中位數 **+6.3 m/s**（A 較快，但 p10=-25.7 m/s，也有相
當比例 A 比 B 慢）。

按距離區間（`q2_speed_closure_by_distbin.csv`）：

| 距離區間 | A 地速中位數 | B 地速中位數 | A−B 速度差中位數 | closure 中位數 | closure p10/p90 | closure<0 比例 |
|---|---:|---:|---:|---:|---:|---:|
| 0.9–1.5 km | 276.3 | 261.4 | **+15.2** | +19.5 | -0.8 / +47.9 | 10.9% |
| 1.5–3 km | 277.1 | 275.9 | +4.0 | +17.0 | -15.2 / +62.4 | 21.8% |
| 3–5 km | 270.8 | 263.6 | +4.3 | **+33.6**（最高） | -10.1 / +70.4 | 17.5% |
| >5 km | 266.1 | 265.2 | **+1.8**（最低） | +16.9 | -30.8 / +90.2 | **27.2%**（最高） |

**A 對 B 的速度優勢在遠距大幅縮小**（0.9–1.5 km 時 +15.2 m/s，>5 km 只剩
+1.8 m/s），同時 >5 km 這一段是唯一 closure<0（拉開）比例逼近三成
（27.2%）的區間——雖然仍有 72.8% 在拉近，速度優勢消失／逼近 0 這件事
本身是遠距「拉不近」與速度優勢消失同時發生的直接量測結果。

## 3. 雙方高度與比能量（Q3）

`E_s = h + v²/(2g)`，A 用真空速、B 用地速近似（§0 已驗證近乎等價）。

整體：高度差（A−B）中位數 **-195 m**（A 略低）、比能量差中位數
**+101.6 m**（A 略高）；`E_s 差<0`（A 能量較低）的比例 **44.9%**——略低
於一半。

按距離區間（`q3_altitude_energy_by_distbin.csv`）：

| 距離區間 | A 高度中位數 | B 高度中位數 | 高度差中位數 | 比能量差中位數 | A 高度較低比例 | A 能量較低比例 |
|---|---:|---:|---:|---:|---:|---:|
| 0.9–1.5 km | 3900 m | 4360 m | -351.6 m | +18.5 m | 90.8% | 48.7% |
| 1.5–3 km | 3500 m | 3831 m | -252.5 m | -87.8 m | 65.1% | 53.3% |
| 3–5 km | 3912 m | 3856 m | +129.8 m | +551.2 m | 44.7% | 35.1% |
| >5 km | 4916 m | 2753 m | **+1802.5 m** | **+1481.4 m** | 20.9% | **23.4%**（最低） |

**遠距（>5 km）時 A 反而多數時候海拔更高、比能量更高**（A 能量較低的
比例只剩 23.4%，是四個區間裡最低），近距（0.9–1.5 km）A 反而比較常處在
高度較低、能量打平的狀態。這與「轉向耗掉動能，導致遠距時能量不足」的字
面預期方向相反——遠距時 A 的能量狀態普遍不差。

## 4. 這些 tick 的 mode_a 占比（Q4）

`q4_mode_shares.json`。最常見的完整字串（356,113 中）：

| mode_a | 次數 | 佔比 |
|---|---:|---:|
| `fine+merge_lag_v1+g_loop_v3` | 335,289 | 94.15% |
| `fine+merge_lag_v1+g_loop_v3+alt_no_dive` | 16,752 | 4.70% |
| `fine+merge_lag_v1+g_loop_v3+alt_no_dive+alt_hard_climb` | 2,738 | 0.77% |
| `safety:speed_floor` | 789 | 0.22% |
| `safety:ground` | 381 | 0.11% |
| `merge_break+merge_break_v1` | 149 | 0.04% |
| `safety:g_limit` | 15 | 0.004% |

子字串彙總：`fine`（base）**99.63%**、`coarse`（base）**0%**、
`merge_break`（base）0.04%、`safety:ground` 0.11%、`safety:g_limit`
0.004%、`safety:speed_floor` 0.22%；`merge_lag_v1` 標籤 99.63%（幾乎跟
`fine` 同步出現，因為 0929b 的 `merge_lag_v1=True` 對非 merge-break 分支
恆呼叫）；`lag_range`／`extend` 標籤皆 **0%**（`g.range_m<150 m` 或
merge-lag 的 extend 窗口，在這批「距離 >914 m」的 tick 裡從未出現，符合
距離量級）；`alt_no_dive` 5.5%、`alt_hard_climb` 0.8%。

**這些「角度對了但距離不合格」的 tick 裡，99.6% 是 fine 模式（機頭已經
精準指向目標、非粗追）**，coarse 模式完全沒出現——換句話說，在這個 tick
集合裡，A 當下並非正在做大幅度轉向動作，而是已經穩定跟蹤、只是距離還沒
收進來。

## 5. 每回合最長連續「角度對但距離不合格」區段（Q5）

`q5_longest_segments_per_round.csv`（332 局各一段）、`q5_summary.json`。

- 區段長度：中位數 **443 tick（7.37 s）**、p90 **959 tick（16.0 s）**、
  最長 **6,293 tick（104.9 s）**。
- 距離趨勢：**282/332 局（84.9%）**區段內距離是**縮短**（拉近）、
  50/332（15.1%）是拉長，0 局持平。
- 區段內平均 closure（距離微分定義）：中位數 **+29.1 m/s**（拉近），
  p10/p90 = **-9.8 / +64.4 m/s**。

**最長連續段的主流樣態是「距離在慢慢縮短」，不是「完全拉不近／持續拉
開」**——85% 的局其最長段落距離淨縮短，區段平均 closure 中位數是正值
且量級不小（29 m/s ≈ 104 km/h）。但相對於這些 tick 的起始距離（多在
1.5–5 km 量級，見 Q1/Q2 分箱表），以 29 m/s 的淨速率要縮短到 914 m 以內
仍需要數十秒到上百秒——這與「最長段落可達 105 秒」的分布一致：不是完全
追不上，而是收斂速度慢（段落為何在收進 914 m 前結束，本次未量測）。

## 6. 油門公式一致性檢查（Q6）

用 `V1_BASE_0929b` 展開後的 `BfmV1Config`（`expand_named_spec` +
`apply_overrides`，非手抄）：

| 欄位 | 值 |
|---|---:|
| `standoff_m` | 300.0 |
| `station_tau_s` | 10.0 |
| `max_closure_mps` | 80.0 |
| `station_base_throttle` | 0.5 |
| `station_kp` | 0.01 |
| `safe_decel_mps2` | 3.5 |
| `lag_range_m`（參考） | 150.0 |
| `far_throttle_v1` | **False**（0929b 的 spec 字串沒覆寫，維持預設關閉） |
| `merge_break_v1` | True |
| `SafetyConfig.min_speed_kt` | 180.0（同樣沒被 0929b 覆寫，預設值） |

分類規則（每個 tick 依當時 `mode_a`／`obs` 重算的 `vc_kt` 判斷）：
`mode_a=="safety:ground"` → ground override（SafetyWrapper 規則 1 有
`return`、無條件把油門設 1.0，優先權最高）；否則若 `vc_kt < 180` →
speed-floor override（SafetyWrapper 規則 3，`action[3]=1.0`，**獨立於
mode_a 標籤本身**直接檢查——因為 g_limit 與 speed_floor 的 stats 計數器
不互斥，若同一 tick 兩者都觸發，`mode_a` 標籤只會顯示優先權較高的
`safety:g_limit`，但 speed_floor 的油門覆寫仍會執行，所以不能只信標籤
字串）；否則若 `mode_a` 以 `merge_break` 開頭 → merge_break 分支
（`_hook_merge_break` 的 `throttle=1.0` 是寫死值，無條件式）；其餘（
99.63% 的 tick）→ 走 `_throttle_for_range(range_m, closure_mps, cfg)` 公
式（因為 `far_throttle_v1=False`，`_hook_far_throttle` 是純 pass-through，
見 `arena/agents/bfm_v1.py:328-355`），期望值即公式輸出。

一致率（`a_throttle` vs 期望值，取容忍值 1e-3——CSV 以 10 位有效數字存
obs/action，`station_kp=0.01` 這個小增益會把約 1e-8 度量級的經緯度文字
往返誤差放大到約 1e-5 量級的油門差，1e-6 容忍值下量出 6.8% 的「不一致」
清一色只差在小數點第 5–6 位，見 `q6_disagreement_examples.csv` 前 20 筆；
換成 1e-4／1e-3 容忍值後全部消失）：

| 類別 | n | 佔比 | 一致率（tol=1e-3） | 一致率（tol=1e-6，供參考） |
|---|---:|---:|---:|---:|
| formula（`_throttle_for_range`） | 354,794 | 99.63% | **100.0%** | 93.16% |
| speed_floor_override（強制 1.0） | 789 | 0.22% | **100.0%** | 100.0% |
| ground_override（強制 1.0） | 381 | 0.11% | **100.0%** | 100.0% |
| merge_break（強制 1.0） | 149 | 0.04% | **100.0%** | 100.0% |
| **整體** | 356,113 | 100% | **100.0%** | 93.19% |

**實際 `a_throttle` 就是 `_throttle_for_range` 這個公式的輸出（或明確的
1.0 覆寫），沒有被其他層再打折扣**——一致率在合理容忍值下是 100%，
1e-6 下的 6.8% 差異純粹是 CSV 文字精度的往返誤差（見上），不是控制邏輯
不一致。

## 7. 對兩個假設的數字支持程度（純量測，不下修改建議）

> 本節於 2026-09-30 獨立驗收後改寫：原版只以整體油門中位數與整體 closure 作證據，
> 未看「油門已全開時」的 closure，結論過強。下方「油門=1.0 條件下」的數字由獨立驗收
> 以自寫程式重算（未納入 `tools/diagnose_energy_0929b.py`）。

**假設 A「轉向時耗掉動能，對準後即使油門全開也追不上」**：

- 「油門全開也追不上」**部分成立**：只看 `a_throttle=1.0` 的 tick，closure 中位數
  只有 **+9.1 m/s**、**32.2%** 在拉開；>5 km 區間中位數 **+6.6 m/s**、**44.1%** 在
  拉開。注意選擇效應：依 §6 公式，遠距（>1100 m）油門=1.0 幾乎等價於當下
  closure ≤ 30 m/s，所以這組數字描述的是「油門全開且接近慢」的那部分時間，
  不能直接推到全部 tick。
- A 對 B 的**速度優勢**在遠距大幅縮小（0.9–1.5 km +15.2 m/s，>5 km +1.8 m/s，§2）。
- 「能量被耗盡」**不支持**：>5 km 時 A 的比能量中位數比 B 高 +1481 m，僅 23.4% 的
  tick A 能量較低（§3）。
- 「轉向」這一環**本次無法判斷**：本節資料限定 TA≤1°，fine 占 99.6% 幾乎是篩選的
  必然結果；假設 A 講的是對準之前的轉向，本次沒有逐回合比對轉向前後的速度。

**假設 B「油門律 `_throttle_for_range` 在遠距沒給滿」**：

- **部分成立**：
  - 中位數只在 3–5 km 低於 1.0（0.964）。
  - 低油門尾端在 >5 km 最重：p10 0.399、<0.5 占 12.4%（3–5 km 為 0.596／6.8%）。
  - 各區間 =1.0 比例依序 65.3／64.2／45.4／61.8%。
  - 這些都是公式本身（對當下 closure 的 P 響應，desired closure 上限 80 m/s）算出，
    §6 確認沒有其他層再打折扣。
- **「另有一層節流」不支持**：§6 一致率 100%，`far_throttle_v1=False`。

## 重跑

```
.venv/Scripts/python.exe tools/diagnose_energy_0929b.py \
    --out-dir runs/diagnosis-0929b-energy-2026-09-30
```

輸出：`manifest.json`（含所有檢查與彙總數字）、`q1_throttle_by_distbin.csv`、
`q1_throttle_by_opponent.csv`、`q2_speed_closure_by_distbin.csv`、
`q3_altitude_energy_by_distbin.csv`、`q4_mode_shares.json`、
`q5_longest_segments_per_round.csv` + `q5_summary.json`、
`q6_throttle_formula_agreement.csv` + `q6_summary.json` +
`q6_disagreement_examples.csv`、`rounds_used.csv`（332 局清單）、
`dedup_excluded_rounds.csv`（本次為空，這兩個對手之間無重跑重複）。
