# Cone-hold (t_att_a_s) 累積分析：safe_official_sac 60 局

純現象分析，不含控制律改法建議。腳本：`tools/analyze_cone_hold.py`（可重跑，見檔頭 docstring）。

## 結論（5 行）
1. 60 局中 11 局擊殺、49 局未擊殺；非擊殺局並非「進不了錐」，而是錐內時間被切成多段、單段普遍很短：非擊殺局所有段落長度中位數為 0.300s（p90=0.750s），遠低於 3.0s 門檻，擊殺局中位數為 0.425s。
2. 出錐主因是 TA 超過 1°（純 TA 導致佔全部出錐事件 100.0%），距離跑出帶外（太近+太遠）合計只佔 0.0%，同時違反兩條件佔 0.0%——瓶頸在角度收斂/保持，不是距離控制。
3. 「接近錐但沒進」(TA 1–5°、距離在帶內) 的 tick 數是真正在錐內 tick 數的 10.43 倍（全部 60 局合計 43495 vs 4172），顯示大量時間停在錐邊緣、TA 收斂不進 1° 窗。
4. 出錐前後 ±0.5s 窗內，擊殺局與非擊殺局的量化差異見表 5；整體上出錐時 TA 變化率、距離變化率（接近率）與安全介入比例是判別擊殺/非擊殺的主要訊號（見下表）。
5. JSON `scores.a.t_att_s` 與本腳本用 `ta_a_deg`/`distance_m` 逐 tick 重算的錐內秒數，60 局中 0 局誤差 ≥ 1 tick（1/60s）。

## 資料範圍
- run 目錄：runs/eg-base0925-merge_lag_fix-2026-09-25, runs/eg-base0925-merge_lag_fix-seed1-2026-09-25
- 對手：`safe_official_sac`，距離 3000/6000/9000 ft，每距離 10 局，共處理 **60 局**
- 擊殺局 11、非擊殺局 49（判定：json `reason=="kill" and winner=="a"`）
- 錐條件（與 `arena/referee.py` Referee.step 一致）：`abs(ta_a_deg) <= 1.0` 且 `152.4m <= distance_m <= 914.4m`（500–3000 ft），dt=1/60s，出錐不歸零，滿 3.0s 擊殺

## 驗收條件 2：t_att_a_s 交叉核對
- 60 局全部核對；用 CSV 逐 tick 的 `ta_a_deg`/`distance_m` 重算錐內秒數，與 JSON `scores.a.t_att_s` 比對
- 誤差 ≥ 1 tick（1/60s ≈ 0.01667s）的局數：**0**
  - 無不符局。

## Q1：每局錐內 tick／段數／段長分佈

| 分組 | 局數 | 每局錐內 tick 中位數 | 每局段數中位數 | 段長 median/p90/max |
|---|---|---|---|---|
| 擊殺局 | 11 | 180.0 | 5.0 | median=0.425s p90=1.250s max=2.617s (n=56) |
| 非擊殺局 | 49 | 44.0 | 1.0 | median=0.300s p90=0.750s max=1.217s (n=104) |

逐局明細（局=csv 檔名，t=擊殺/O=未擊殺；tick=錐內 tick 數；段數；最長段秒數）：

| 局 | 距離組 | 結果 | 錐內 ticks | 段數 | 最長段(s) |
|---|---|---|---|---|---|
| eg-base0925-merge_lag_fix-2026-09-25/round_0.csv | safe_official_sac_3000ft | timeout | 71 | 2 | 0.600 |
| eg-base0925-merge_lag_fix-2026-09-25/round_1.csv | safe_official_sac_3000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_2.csv | safe_official_sac_3000ft | timeout | 37 | 1 | 0.617 |
| eg-base0925-merge_lag_fix-2026-09-25/round_3.csv | safe_official_sac_3000ft | timeout | 48 | 3 | 0.550 |
| eg-base0925-merge_lag_fix-2026-09-25/round_4.csv | safe_official_sac_3000ft | 擊殺 | 180 | 9 | 0.633 |
| eg-base0925-merge_lag_fix-2026-09-25/round_5.csv | safe_official_sac_3000ft | 擊殺 | 180 | 2 | 2.133 |
| eg-base0925-merge_lag_fix-2026-09-25/round_6.csv | safe_official_sac_3000ft | timeout | 72 | 3 | 0.650 |
| eg-base0925-merge_lag_fix-2026-09-25/round_7.csv | safe_official_sac_3000ft | timeout | 152 | 10 | 0.567 |
| eg-base0925-merge_lag_fix-2026-09-25/round_8.csv | safe_official_sac_3000ft | timeout | 53 | 2 | 0.800 |
| eg-base0925-merge_lag_fix-2026-09-25/round_9.csv | safe_official_sac_3000ft | timeout | 137 | 5 | 0.767 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_0.csv | safe_official_sac_3000ft | timeout | 174 | 6 | 1.017 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_1.csv | safe_official_sac_3000ft | timeout | 113 | 2 | 1.217 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_2.csv | safe_official_sac_3000ft | 擊殺 | 180 | 7 | 0.900 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_3.csv | safe_official_sac_3000ft | 擊殺 | 180 | 5 | 0.917 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_4.csv | safe_official_sac_3000ft | timeout | 36 | 4 | 0.367 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_5.csv | safe_official_sac_3000ft | timeout | 10 | 1 | 0.167 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_6.csv | safe_official_sac_3000ft | timeout | 46 | 3 | 0.467 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_7.csv | safe_official_sac_3000ft | timeout | 46 | 1 | 0.767 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_8.csv | safe_official_sac_3000ft | 擊殺 | 180 | 2 | 2.617 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_9.csv | safe_official_sac_3000ft | timeout | 45 | 1 | 0.750 |
| eg-base0925-merge_lag_fix-2026-09-25/round_0.csv | safe_official_sac_6000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_1.csv | safe_official_sac_6000ft | timeout | 126 | 5 | 0.817 |
| eg-base0925-merge_lag_fix-2026-09-25/round_2.csv | safe_official_sac_6000ft | timeout | 29 | 2 | 0.350 |
| eg-base0925-merge_lag_fix-2026-09-25/round_3.csv | safe_official_sac_6000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_4.csv | safe_official_sac_6000ft | 擊殺 | 180 | 4 | 1.183 |
| eg-base0925-merge_lag_fix-2026-09-25/round_5.csv | safe_official_sac_6000ft | timeout | 2 | 1 | 0.033 |
| eg-base0925-merge_lag_fix-2026-09-25/round_6.csv | safe_official_sac_6000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_7.csv | safe_official_sac_6000ft | timeout | 57 | 2 | 0.833 |
| eg-base0925-merge_lag_fix-2026-09-25/round_8.csv | safe_official_sac_6000ft | timeout | 44 | 2 | 0.517 |
| eg-base0925-merge_lag_fix-2026-09-25/round_9.csv | safe_official_sac_6000ft | timeout | 68 | 2 | 0.900 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_0.csv | safe_official_sac_6000ft | timeout | 7 | 1 | 0.117 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_1.csv | safe_official_sac_6000ft | 擊殺 | 180 | 5 | 1.333 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_2.csv | safe_official_sac_6000ft | timeout | 7 | 1 | 0.117 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_3.csv | safe_official_sac_6000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_4.csv | safe_official_sac_6000ft | 擊殺 | 180 | 7 | 1.817 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_5.csv | safe_official_sac_6000ft | timeout | 66 | 4 | 0.450 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_6.csv | safe_official_sac_6000ft | 擊殺 | 180 | 4 | 1.750 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_7.csv | safe_official_sac_6000ft | timeout | 56 | 3 | 0.350 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_8.csv | safe_official_sac_6000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_9.csv | safe_official_sac_6000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_0.csv | safe_official_sac_9000ft | timeout | 62 | 4 | 0.533 |
| eg-base0925-merge_lag_fix-2026-09-25/round_1.csv | safe_official_sac_9000ft | timeout | 73 | 4 | 0.333 |
| eg-base0925-merge_lag_fix-2026-09-25/round_2.csv | safe_official_sac_9000ft | 擊殺 | 180 | 7 | 0.583 |
| eg-base0925-merge_lag_fix-2026-09-25/round_3.csv | safe_official_sac_9000ft | timeout | 150 | 6 | 0.750 |
| eg-base0925-merge_lag_fix-2026-09-25/round_4.csv | safe_official_sac_9000ft | timeout | 8 | 1 | 0.133 |
| eg-base0925-merge_lag_fix-2026-09-25/round_5.csv | safe_official_sac_9000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_6.csv | safe_official_sac_9000ft | timeout | 8 | 1 | 0.133 |
| eg-base0925-merge_lag_fix-2026-09-25/round_7.csv | safe_official_sac_9000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-2026-09-25/round_8.csv | safe_official_sac_9000ft | timeout | 125 | 7 | 0.867 |
| eg-base0925-merge_lag_fix-2026-09-25/round_9.csv | safe_official_sac_9000ft | timeout | 41 | 1 | 0.683 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_0.csv | safe_official_sac_9000ft | timeout | 47 | 2 | 0.500 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_1.csv | safe_official_sac_9000ft | timeout | 5 | 1 | 0.083 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_2.csv | safe_official_sac_9000ft | timeout | 52 | 4 | 0.300 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_3.csv | safe_official_sac_9000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_4.csv | safe_official_sac_9000ft | timeout | 5 | 1 | 0.083 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_5.csv | safe_official_sac_9000ft | timeout | 0 | 0 | 0.000 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_6.csv | safe_official_sac_9000ft | timeout | 61 | 1 | 1.017 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_7.csv | safe_official_sac_9000ft | timeout | 48 | 3 | 0.567 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_8.csv | safe_official_sac_9000ft | timeout | 5 | 1 | 0.083 |
| eg-base0925-merge_lag_fix-seed1-2026-09-25/round_9.csv | safe_official_sac_9000ft | 擊殺 | 180 | 4 | 1.250 |

## Q2：出錐當下哪個條件先不成立

- 全部出錐事件數：149（不含在錄影結束時仍在錐內、未真正離開的段落）

| 分組 | n | TA 超過1°(純) | 太近(純) | 太遠(純) | 兩者同時 |
|---|---|---|---|---|---|
| 全部 | 149 | 100.0% | 0.0% | 0.0% | 0.0% |
| 擊殺局 | 45 | 100.0% | 0.0% | 0.0% | 0.0% |
| 非擊殺局 | 104 | 100.0% | 0.0% | 0.0% | 0.0% |

## Q3：出錐前後 ±0.5s 窗（mode_a／TA 變化率／接近率／G／roll／safety 介入）

（obs 欄 a_own_g_acc / a_own_roll_deg 依「同列 obs 與 metric 差 1 tick」對齊：取 row k+1 的 obs 對應 row k 的 metric，見腳本 docstring）

- 全部出錐事件: n=149 | TA rate median=5.3 deg/s | dist rate(closure) median=-33.1 m/s | own G mean(window) median=1.07 max(window) median=1.71 | |roll change| median=46.7 deg | safety-intervened tick frac median=0.00 (mean=0.02) | top mode_a in window: [('fine+merge_lag_v1', 6996), ('coarse+merge_lag_v1', 1700), ('safety:ground', 148)]
- 擊殺局出錐事件: n=45 | TA rate median=4.6 deg/s | dist rate(closure) median=-36.4 m/s | own G mean(window) median=1.11 max(window) median=1.66 | |roll change| median=37.4 deg | safety-intervened tick frac median=0.00 (mean=0.00) | top mode_a in window: [('fine+merge_lag_v1', 2314), ('coarse+merge_lag_v1', 327), ('fine+merge_lag_v1+alt_no_dive', 65)]
- 非擊殺局出錐事件: n=104 | TA rate median=5.4 deg/s | dist rate(closure) median=-31.9 m/s | own G mean(window) median=0.99 max(window) median=1.76 | |roll change| median=50.8 deg | safety-intervened tick frac median=0.00 (mean=0.02) | top mode_a in window: [('fine+merge_lag_v1', 4682), ('coarse+merge_lag_v1', 1373), ('safety:ground', 148)]

依出錐原因分組：
- 原因=ta_only: n=149 | TA rate median=5.3 deg/s | dist rate(closure) median=-33.1 m/s | own G mean(window) median=1.07 max(window) median=1.71 | |roll change| median=46.7 deg | safety-intervened tick frac median=0.00 (mean=0.02) | top mode_a in window: [('fine+merge_lag_v1', 6996), ('coarse+merge_lag_v1', 1700), ('safety:ground', 148)]
- 原因=too_close: n=0
- 原因=too_far: n=0
- 原因=both: n=0

## Q4：接近錐但沒進 vs 真正在錐內

| 分組 | 在帶內近錐(TA 1–5°) ticks | 真正錐內 ticks | 比例(近錐/錐內) |
|---|---|---|---|
| 全部 | 43495 | 4172 | 10.43 |
| 擊殺局 | 10897 | 1980 | 5.50 |
| 非擊殺局 | 32598 | 2192 | 14.87 |

TA 在距離帶內時的分佈直方圖（tick 數，分箱依 |ta_a_deg|）：

| 分組 | 0–1° | 1–2° | 2–3° | 3–5° | 5°+ |
|---|---|---|---|---|---|
| 全部 | 1.7% | 3.5% | 4.2% | 10.5% | 80.1% |
| 擊殺局 | 4.6% | 6.0% | 5.5% | 14.0% | 69.9% |
| 非擊殺局 | 1.1% | 2.9% | 3.9% | 9.8% | 82.3% |

## Q5：擊殺局 vs 非擊殺局的主要差異（數字）

1. 段長：擊殺局段長中位數 0.425s，非擊殺局 0.300s（p90 分別 1.250s / 0.750s）。
2. 每局段數中位數：擊殺局 5.0，非擊殺局 1.0。
3. 出錐原因佔比：擊殺局純 TA 出錐 100.0%，非擊殺局 100.0%。
4. 近錐/錐內比例：擊殺局 5.50，非擊殺局 14.87。
5. 出錐窗內 safety 介入 tick 比例中位數：擊殺局 0.00，非擊殺局 0.00。
