# fine_pi_control（V2＋PI）全矩陣評估（2026-10-04）

> candidate＝`V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True,fine_pi_control=True`（PI 律為使用者設計，Claude 只接線），baseline＝`V1_BASE_0929b`。另與 V2（`docs/geometric-intercept-v2-eval-2026-10-04.md` 的 candidate）做同 seed 逐局配對。本文件只報數字，不含控制律建議。

## 1. 設定

- PI 律：TA（off_boresight_actual）< 3° 時 `elevator = 0.3·e + 0.5·∫e + 0.8·q`，e = nz − (1.3 + TA/3·1.2)，積分 ±1.0 夾限、TA ≥ 3° 歸零；不套用 g_loop_v3 的 TA<1.5° 衰減。使用者 10-04 裁決：阻尼 +0.8q（同 g_loop_v3，草稿 −0.8q 視為筆誤）、放在高度守衛之前。
- 已知行為（移植時記錄，未改設計）：merge_break 期間 hook 不被呼叫，積分保留到下一個 TA ≥ 3° 的 tick 才歸零；merge_lag 延伸期（target_g=1.5）內若 TA < 3°，PI 以自己的目標 G 取代。
- 指令：`runs/run-pi-1004.sh`（18 對手 × 3000/6000/9000 ft × 10 局、seed 0、`xargs -P 6`）→ `runs/eval-pi-1004-<opp>/`。
- 統計：`tools/compare_matrices.py --a eval-pi-1004:candidate --b eval-gi2-1004:candidate --c eval-pi-1004:baseline`；fine 段量測 `tools/diagnose_bottlenecks.py` → `runs/analysis-bottlenecks-pi-2026-10-04/summary.md`。
- 接線驗收：fresh verifier——關閉時與 HEAD `ae3e7f3` 逐 tick sha256 相同、開啟後不同且 mode_a 出現 `+fine_pi`；三種突變（阻尼翻號、積分不歸零、搬到高度守衛之後）皆被 `tests/test_fine_pi.py` 抓到（第三種為驗收後補的 `test_altitude_guard_clamps_a_pushing_pi_output`）；全專案 pytest 444 passed（補測試前）。

## 2. 合併 540 組配對（bootstrap seed 0、10000 次，CI 為差的總和）

| 比較 | 擊殺 A | 擊殺 B | 差 | 95% CI | 錐內時間差 (s) | 95% CI | 只有 A 殺 | 只有 B 殺 |
|---|---|---|---|---|---|---|---|---|
| V2+PI 對 V2 | 226 | 226 | +0 | [−11, +11] | +57.4 | [+23.0, +93.2] | 16 | 16 |
| V2+PI 對 0929b | 226 | 198 | +28 | [+17, +40] | +148.5 | [+112.0, +186.5] | 33 | 5 |
| V2 對 0929b | 226 | 198 | +28 | [+16, +40] | +91.1 | [+54.5, +129.3] | 33 | 5 |

## 3. 各對手（30 局；「有進錐局」＝t_att > 0 的局數）

| 對手 | V2+PI kill | V2 kill | 0929b kill | V2+PI 有進錐局 | V2 有進錐局 | 0929b 有進錐局 | V2+PI t_att 平均 | V2 t_att 平均 | 0929b t_att 平均 |
|---|---|---|---|---|---|---|---|---|---|
| bfm_v0 | 0 | 0 | 0 | 8 | 6 | 2 | 0.04 | 0.03 | 0.03 |
| climb_spiral | 30 | 30 | 27 | 30 | 30 | 27 | 3.00 | 3.00 | 2.70 |
| dive_spiral | 30 | 30 | 30 | 30 | 30 | 30 | 3.00 | 3.00 | 3.00 |
| host_p2 | 30 | 26 | 22 | 30 | 30 | 30 | 3.00 | 2.91 | 2.80 |
| official_sac | 1 | 2 | 2 | 7 | 7 | 10 | 0.35 | 0.45 | 0.57 |
| rl_v1 | 0 | 0 | 1 | 1 | 1 | 3 | 0.03 | 0.06 | 0.12 |
| rl_v2 | 3 | 12 | 3 | 22 | 25 | 8 | 1.02 | 1.82 | 0.37 |
| rl_v3 | 7 | 3 | 1 | 20 | 17 | 12 | 1.27 | 0.97 | 0.39 |
| self | 0 | 0 | 0 | 1 | 0 | 0 | 0.02 | 0.00 | 0.00 |
| speed_cycle | 30 | 30 | 30 | 30 | 30 | 30 | 3.00 | 3.00 | 3.00 |
| turn_l2g | 3 | 1 | 0 | 30 | 16 | 20 | 1.68 | 0.65 | 0.81 |
| turn_l4g | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| turn_r2g | 2 | 2 | 0 | 19 | 3 | 2 | 1.01 | 0.24 | 0.03 |
| turn_r4g | 0 | 0 | 0 | 9 | 0 | 0 | 0.30 | 0.00 | 0.00 |
| turn_r6g | 0 | 0 | 0 | 7 | 0 | 0 | 0.31 | 0.00 | 0.00 |
| vertical_s | 30 | 30 | 27 | 30 | 30 | 28 | 3.00 | 3.00 | 2.76 |
| weave_p16 | 30 | 30 | 27 | 30 | 30 | 28 | 3.00 | 3.00 | 2.71 |
| weave_p8 | 30 | 30 | 28 | 30 | 30 | 28 | 3.00 | 3.00 | 2.80 |

- 擊殺中位時間（有擊殺的局）：host_p2 V2+PI 90.4 s vs V2 241.2 s；climb_spiral 153.5 vs 120.5；weave_p8 158.1 vs 115.9；vertical_s 142.2 vs 134.3；speed_cycle 126.1 vs 107.8。

## 4. 閘門

- 18 個對手中 **17 PASS、1 FAIL**：rl_v2 3000 ft round 7 **相撞**（t=299.6 s，最近距離 14.96 m；V2 同一局為時間到）。該局 t≈265–296 s 我方 mode 為 `safety:speed_floor`，以約 9 m/s 從 337 m 緩慢接近，t≈296 s 起雙方 merge_break 仍未避開；最後 60 s 內 `+fine_pi` 出現 0 次（PI 沒有在相撞前直接作用，但它改變了之前的軌跡）。
- 墜毀 0、max|G| 8.71、最低高度 1749.7 ft（official_sac）。ADOPT 10／REJECT 8（對 0929b，`kill_or_aux`）。

## 5. fine 段量測（乾淨 fine tick、152–914 m，`tools/diagnose_bottlenecks.py`）

| | 取樣 tick | TA 中位 | TA ≤ 1° 比例 | nz − 目標G 中位 |
|---|---|---|---|---|
| V2 | 59713 | 2.61° | 12% | −0.68 |
| V2+PI | 30959 | 1.75° | 23% | −0.31 |

- 盤旋靶機的 TA ≤ 1° 比例：turn_r2g 4%→31%、turn_r4g 0%→23%、turn_r6g 0%→28%、turn_l2g 2%→20%；host_p2 2%→19%。
- 原本 V2 就殺得到的靶機變差：climb_spiral 96%→24%、dive_spiral 87%→35%、weave_p8 57%→22%、speed_cycle 59%→29%（TA 中位由 0.6–0.8° 升到 1.5–1.7°）；這些對手擊殺數不變但擊殺時間延後 8–42 s。
- 兩組的取樣母體不同（V2+PI 打 host_p2 提早結束，host_p2 樣本從 42276 降到 4760），全體中位數不宜直接比較，以各對手列為準。nz−目標G 仍有 −0.31，未歸零。

## 6. 數據直接顯示的事

- 擊殺總數與 V2 相同（226 對 226，CI [−11, +11]）；錐內時間比 V2 多 57.4 s（CI 不含 0）。
- 擊殺分布改變：host_p2 +4、rl_v3 +4、turn_l2g +2；rl_v2 −9（12→3）、official_sac −1。
- turn_r4g、turn_r6g 首次出現進錐（9 局、7 局），仍 0 殺。
- 閘門有 1 次相撞（rl_v2），依 eval_gate 閘門規則此對手 FAIL。

## 7. 量不到的

- 只有 seed 0；rl_v2 −9 與相撞都只出現在這一組 seed。
- 「目標 G 公式不變、只改 G 迴路」下 TA 為何仍停在約 1.75° 而非理論 0.95°：積分在 TA 跨過 3° 時歸零、與 nz−目標G 仍 −0.31 的關係未拆解。
- 本機 arena（分母 90），不是 10/05 新 host。
