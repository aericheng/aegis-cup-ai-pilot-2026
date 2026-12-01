# kinematic_predictor 離線評估（2026-10-04）

> 受測：`tools/predictors/kinematic_predictor.py`（使用者提供，原樣存檔）。框架：`tools/eval_predictor.py`（`docs/eval-predictor.md`）。本文件只報數字，不含預測方法建議。

## 1. 設定

- 資料：`runs/mx-0929b-<opp>-s0-2026-10-04/candidate`，18 個對手 × 3 種距離 × 10 局，共 540 個 round CSV（我方＝V1_BASE_0929b）。
- 每個對手各跑一次，`--run <opp> <path>`。原本提議的 glob 寫法跑不起來，因為 `--run` 是 `nargs=2`（`tools/eval_predictor.py:502`）。
- `--horizons 0.5,1,2,3 --seed 0`，`--drop-rate 0 --delay-ticks 0`，所以**這組結果沒有包含掉包與延遲**。
- 三組受測者：
  - `hold`：`tools/predictors/hold_last.py`
  - `kin`：受測的 kinematic_predictor（`alpha=0.2`）
  - `cv`：消融組。kinematic_predictor 只把 `alpha` 改成 0，`accel_ned` 會一直是 0，等於等速外推。副本在 session scratchpad 的 `kinematic_alpha0.py`，只有這一行不同。
- 報告輸出的改善 % 只對 `total` 計算，perp 的改善 % 是用各受測者跑出來的 `cand_median_perp_m` 自己算的：`100×(ref−cand)/ref`。
- 輸出目錄：`runs/analysis-predictor-{kin,hold}-2026-10-04/<opp>/`（`--side both`）、`runs/analysis-predictor-{kin,hold,cv}-sideA-2026-10-04/<opp>/`（`--side a`）。
- 只看 side a 的原因：a 側預測的「敵機」就是 18 個對手。`--side both` 會把預測 0929b 本身的樣本也併進來，而 by_group 輸出沒有 side 欄位，無法事後拆開。

## 2. 結果：side a，perp 中位數（公尺）

| horizon | 18 個對手的中位數：kin 相對 hold | cv 相對 hold | **kin 相對 cv** | kin 相對 cv（P90） | kin 比 cv 差的對手數 |
|---|---|---|---|---|---|
| 1 s | 99.7% | 95.2% | **90.8%** | 88.1% | 0 |
| 2 s | 99.1% | 90.5% | **86.8%** | 79.1% | 0 |

各對手在 horizon 2 s 的數字（hold / cv / kin，perp 中位數，單位 m）：

| 對手 | hold | cv | kin | kin 相對 cv |
|---|---|---|---|---|
| bfm_v0 | 357.54 | 30.93 | 6.16 | 80.1% |
| climb_spiral | 112.52 | 8.99 | 0.04 | 99.5% |
| dive_spiral | 125.48 | 8.95 | 0.05 | 99.5% |
| host_p2 | 62.23 | 26.59 | 0.18 | 99.3% |
| official_sac | 261.71 | 33.39 | 10.40 | 68.9% |
| rl_v1 | 254.15 | 22.61 | 3.83 | 83.1% |
| rl_v2 | 124.99 | 7.34 | 0.40 | 94.5% |
| rl_v3 | 122.74 | 19.80 | 1.11 | 94.4% |
| self | 281.23 | 28.54 | 9.72 | 66.0% |
| speed_cycle | 27.13 | 0.46 | 0.11 | 75.1% |
| turn_l2g | 115.04 | 25.23 | 0.93 | 96.3% |
| turn_l4g | 272.83 | 21.78 | 2.74 | 87.4% |
| turn_r2g | 152.84 | 22.16 | 0.74 | 96.7% |
| turn_r4g | 300.13 | 12.31 | 1.70 | 86.2% |
| turn_r6g | 245.02 | 15.37 | 1.52 | 90.1% |
| vertical_s | 63.71 | 7.39 | 2.23 | 69.8% |
| weave_p16 | 35.83 | 7.64 | 2.37 | 69.0% |
| weave_p8 | 32.35 | 7.55 | 4.44 | 41.2% |

距離分帶（by_group 中每個 (對手, 開局距離, 交會前後, 距離帶) 是一格；計算 kin 的 perp 中位數小於 cv 的格數）：

| horizon | <150 m | 150–500 m | 500–1500 m | 1500–3000 m | ≥3000 m |
|---|---|---|---|---|---|
| 1 s | 14/14 | 65/65 | 85/85 | 92/92 | 91/91 |
| 2 s | 14/14 | 63/63 | 83/85 | 92/92 | 91/91 |

2 s 時 kin 比 cv 差的 2 格：official_sac_3000ft 的 no_merge_detected／500–1500 m（n=510，cv 9.53、kin 11.70），以及 self_9000ft 的 before_first_merge／500–1500 m（n=1738，cv 13.20、kin 16.04）。

兩側合併（`--side both`）的 kin 相對 hold perp 改善：1 s 為 99.6%，2 s 為 98.7%（18 個對手的中位數）。

## 3. 這組數據量不到的東西

- 掉包與延遲：本組 drop 與 delay 都是 0，`update()` 的 dt 固定是 1/60 s。
- 樣本分布：只有 0929b 實際遇到的情境，是錄好的 CSV，預測結果不會回頭影響飛行。
- 預測誤差小，不代表能換成擊殺或進錐。這要等控制律接上之後用 eval_gate 量。

## 4. 壓力測試：drop 5%＋delay 2 tick（side a）

- 指令同 §1，另加 `--drop-rate 0.05 --delay-ticks 2 --seed 0`。輸出在 `runs/analysis-predictor-{kin,cv,hold}-sideA-d05k2-2026-10-04/<opp>/`，54 組全部 exit 0。
- drop 和 delay 混在同一組跑，**無法拆開各自的影響**。
- 「惡化倍數」＝壓力測試的 perp 中位數 ÷ 無擾動（§2）的 perp 中位數。

| horizon | kin 相對 hold | kin 相對 cv | kin 相對 cv（P90） | kin 比 cv 差／比 hold 差的對手數 | 惡化倍數中位數 kin／cv／hold |
|---|---|---|---|---|---|
| 1 s | 96.8% | 54.3% | 56.8% | 0／0 | 10.16／1.30／1.03 |
| 2 s | 98.2% | 80.6% | 82.1% | 0／0 | 1.97／1.08／1.02 |

- 1 s 時，kin 的 perp 中位數從無擾動的 0.02–1.66 m 升到 0.46–5.29 m（各對手的範圍）。相對 cv 的優勢從 90.8% 降到 54.3%；最低的是 speed_cycle，只剩 8.5%（0.46 vs 0.50 m）。
- total 中位數：kin 在壓力測試下為 3.75–12.09 m（2 s），無擾動時為 0.16–12.49 m。
- **未解釋的異常**：2 s 時有 6 個對手在壓力測試下的 kin perp 中位數反而比無擾動時小（惡化倍數 < 1）：bfm_v0 6.16→3.32、official_sac 10.40→9.33、rl_v1 3.83→2.77、self 9.72→6.01、vertical_s 2.23→2.07、weave_p16 2.37→2.19。cv 與 hold 在 2 s 沒有任何對手出現這種情形（倍數都 >1；最小值都在 rl_v1，cv 為 1.019、hold 為 1.017）。原因未查；要拆成只 drop、只 delay 兩組才判斷得了。

## 5. 拆分：只 drop 5%／只 delay 2 tick（side a，kin 與 cv）

- 輸出在 `runs/analysis-predictor-{kin,cv}-sideA-{d05,k2}-2026-10-04/<opp>/`，72 組全部 exit 0；report.md 記錄的參數已抽查。
- 「惡化倍數」為 18 個對手的中位數，計算方式同 §4。

| horizon | kin：只 drop／只 delay／兩者 | cv：只 drop／只 delay／兩者 | kin 相對 cv：只 drop／只 delay | kin 比 cv 差的對手數 |
|---|---|---|---|---|
| 1 s | ×1.05／×9.89／×10.16 | ×1.00／×1.29／×1.30 | 90.3%／54.6% | 0／0 |
| 2 s | ×1.01／×1.93／×1.97 | ×1.00／×1.08／×1.08 | 86.8%／80.7% | 0／0 |

- **惡化幾乎全部來自 delay**：drop 5% 對 kin 只有 ×1.01–1.05 的影響。
- **用增量看**：delay 讓 perp 中位數增加的公尺數（18 個對手的中位數，括號內為範圍）：
  - 1 s：kin +1.97 m（0.19–4.40），cv +1.46 m（0.26–3.03）。18 個對手中有 15 個是 kin 的增量比 cv 大。
  - 2 s：kin +0.67 m（−3.74–2.19），cv +1.34 m（0.19–3.61）。
  - 1 s 的 ×9.89 主要是因為 kin 的無擾動基數很小（多在 1 m 以下），兩者增加的公尺數其實在同一量級。
- §4 的異常（2 s 時 kin 有 6 個對手的誤差變小）**來自 delay**：只 delay 這組中，同樣這 6 個對手的倍數小於 1，例如 bfm_v0 6.16→3.22、self 9.72→5.98。只 drop 這組有 5 個對手小於 1，但幅度都在 2% 以內（例如 bfm_v0 6.16→6.05）。原因未查。
