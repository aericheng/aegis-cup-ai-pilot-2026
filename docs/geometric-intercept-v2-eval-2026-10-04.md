# geometric_intercept V2（dynamic_horizon）全矩陣評估（2026-10-04）

> candidate＝`V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True`（使用者設計，Claude 只接線），baseline＝`V1_BASE_0929b`。V1＝`V1_BASE_0929b:geometric_intercept=True`（`docs/geometric-intercept-eval-2026-10-04.md`）。本文件只報數字，不含控制律建議。

## 1. 設定

- V2 改動：`horizon_s = clip(g.range_m / 2000, 0.3, 1.5)` 取代固定 `pred_horizon_s=1.0`（`arena/agents/bfm_v1.py` `_hook_geometric_intercept`）。hook 只在 `g.range_m > intercept_min_dist_m=1000` 時呼叫，因此實際視距範圍為 0.5–1.5 s：1000–2000 m 比 V1 短、2000 m 時等於 V1、> 2000 m 比 V1 長（≥ 3000 m 固定 1.5 s）。下限 0.3 s 不會被觸及。
- 指令：`runs/run-gi2-1004.sh`（每對手一條 `tools/eval_gate.py ... --distances 3000,6000,9000 --rounds 10 --seed 0 --out runs/eval-gi2-1004-<opp>`，`xargs -P 6`）。18 對手 × 3 距離 × 10 局 = 540 組配對。
- 統計：`tools/analyze_gi2_matrix.py`（讀 `runs/eval-gi2-1004-*` 與 `runs/eval-gi-1004-*` 的 round JSON；擊殺＝reason=="kill" 且 winner=="a"；bootstrap seed 0、10000 次、CI 為配對差總和）。
- 決定性：eval-gi2 與 eval-gi 兩次執行的 baseline round JSON 540/540 完全相同；腳本重算 V1 對 0929b 得 218／198、+20 [+10,+31]、錐內 +67.8 s，與 V1 報告一致。因此 V2 對 V1 可直接用同 seed 配對比較。
- 接線驗收：fresh verifier 實跑——dynamic_horizon 關閉時與 HEAD `47793ed` 逐 tick CSV sha256 相同（`08787a20…`），開啟時不同（`e41fe896…`）；全專案 pytest 438 passed。

## 2. 各對手（30 局合計；t_att 為每局平均秒數；min_alt 單位 ft）

| 對手 | V2 kill | 0929b kill | V1 kill | V2 cone_any | 0929b cone_any | V2 t_att | V1 t_att | 0929b t_att | V2 min_alt | V2 max\|G\| | gate | 判定（對 0929b） | margin 差 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfm_v0 | 0 | 0 | 0 | 6 | 2 | 0.03 | 0.03 | 0.03 | 1741.1 | 8.40 | PASS | REJECT | [+18153.3, +23184.6] |
| climb_spiral | 30 | 27 | 30 | 30 | 27 | 3.00 | 3.00 | 2.70 | 9427.8 | 5.98 | PASS | ADOPT | [+2301.4, +16975.9] |
| dive_spiral | 30 | 30 | 30 | 30 | 30 | 3.00 | 3.00 | 3.00 | 8954.1 | 5.94 | PASS | REJECT | [+856.1, +900.9] |
| host_p2 | 26 | 22 | 25 | 30 | 30 | 2.91 | 2.92 | 2.80 | 9243.5 | 5.93 | PASS | ADOPT | [+1420.4, +10171.5] |
| official_sac | 2 | 2 | 3 | 7 | 10 | 0.45 | 0.59 | 0.57 | 1749.7 | 8.41 | PASS | REJECT | [−15228.6, +7149.6] |
| rl_v1 | 0 | 1 | 0 | 1 | 3 | 0.06 | 0.00 | 0.12 | 2608.7 | 7.70 | PASS | REJECT | [−10860.7, +2100.1] |
| rl_v2 | 12 | 3 | 5 | 25 | 8 | 1.82 | 1.11 | 0.37 | 2807.9 | 8.62 | PASS | ADOPT | [+15358.2, +37118.1] |
| rl_v3 | 3 | 1 | 4 | 17 | 12 | 0.97 | 0.98 | 0.39 | 2101.8 | 8.29 | PASS | ADOPT | [+736.4, +18761.9] |
| self | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 1758.5 | 8.44 | PASS | REJECT | [−1673.8, +471.6] |
| speed_cycle | 30 | 30 | 30 | 30 | 30 | 3.00 | 3.00 | 3.00 | 9374.9 | 5.99 | PASS | REJECT | [+1910.3, +2357.1] |
| turn_l2g | 1 | 0 | 0 | 16 | 20 | 0.65 | 0.52 | 0.81 | 9647.5 | 5.84 | PASS | ADOPT | [−3420.9, +3573.0] |
| turn_l4g | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 9870.6 | 5.74 | PASS | REJECT | [−158.3, +2188.9] |
| turn_r2g | 2 | 0 | 1 | 3 | 2 | 0.24 | 0.19 | 0.03 | 9490.9 | 5.99 | PASS | ADOPT | [+2666.7, +13637.7] |
| turn_r4g | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 9785.2 | 5.85 | PASS | REJECT | [+1350.8, +6495.4] |
| turn_r6g | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 2938.2 | 8.57 | PASS | REJECT | [+1921.6, +9072.5] |
| vertical_s | 30 | 27 | 30 | 30 | 28 | 3.00 | 3.00 | 2.76 | 9617.2 | 5.80 | PASS | ADOPT | [+2006.2, +15217.6] |
| weave_p16 | 30 | 27 | 30 | 30 | 28 | 3.00 | 3.00 | 2.71 | 9390.7 | 5.99 | PASS | ADOPT | [+2652.1, +17244.6] |
| weave_p8 | 30 | 28 | 30 | 30 | 28 | 3.00 | 3.00 | 2.80 | 9403.3 | 5.98 | PASS | ADOPT | [+2506.9, +13443.5] |

- 閘門：18/18 PASS（V2 墜毀 0、相撞 0、max\|G\| 最大 8.62）。判定 ADOPT 9、REJECT 9（規則 `kill_or_aux`，對 0929b）。
- margin 差 CI 全段為負的對手：無（V1 時 turn_l2g 為 [−4910.6, −277.9]，V2 為 [−3420.9, +3573.0]）。

## 3. 合併 540 組配對

| 比較 | 擊殺 A | 擊殺 B | 差 | 95% CI | 錐內時間差 (s) | 95% CI | 只有 A 殺 | 只有 B 殺 |
|---|---|---|---|---|---|---|---|---|
| V2 對 0929b | 226 | 198 | +28 | [+16, +40] | +91.1 | [+54.5, +129.3] | 33 | 5 |
| V2 對 V1 | 226 | 218 | +8 | [−1, +17] | +23.3 | [−1.5, +47.8] | 15 | 7 |
| V1 對 0929b（重算） | 218 | 198 | +20 | [+10, +31] | +67.8 | [+35.3, +101.4] | 25 | 5 |

- 最低高度：V2 全矩陣最低 1741.1 ft（約 531 m，bfm_v0）；V1 為 1566.7 ft（official_sac）；0929b 為 920.8 ft（rl_v3）。比賽墜毀線為 50 m（`docs/arena-spec.md` R9）；600 m 是本隊 SafetyWrapper 地板與自訂里程碑，不是比賽規則。

## 4. 數據直接顯示的事

- V2 對 V1 的擊殺差 +8，95% CI [−1, +17] 包含 0；錐內時間差 CI 也包含 0。在這組數據下，V2 相對 V1 的改善未達顯著。
- V2 對 V1 的擊殺增加主要來自 rl_v2（12 對 5，+7）；其餘對手差在 ±1 內（host_p2 +1、turn_l2g +1、turn_r2g +1、official_sac −1、rl_v3 −1）。
- turn_r6g：V2 仍 0 殺、0 進錐（cone_any 0）。設計前提「r6g 0 進錐是因 1.0 s 超前量太大」未被這組數據支持或否定——擊殺與進錐都沒變，且本次沒有量瞄準點偏差。
- self：仍 0 進錐。rl_v1：V2 0 殺（0929b 1 殺），cone_any 1 對 3。
- official_sac：cone_any 7（V1 12、0929b 10）。

## 5. 這組數據量不到的東西

- 只有 seed 0 一組，每個（對手, 距離）10 局；rl_v2 的 +7 集中在單一對手，未換 seed 重跑。
- 視距改變對瞄準誤差的影響沒有直接量測（沒有記錄 hook 內的 horizon_s 與預測點）。
- 跑的是本機 arena（分母 90），不是 10/05 新 host。
- 原始輸出 `runs/eval-gi2-1004-<opp>/`、log `runs/eval-gi2-1004-logs/`。
