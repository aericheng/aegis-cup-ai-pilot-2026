# geometric_intercept 全矩陣評估（2026-10-04）

> candidate＝`V1_BASE_0929b:geometric_intercept=True`（使用者設計，commit `eefc9b4`），baseline＝`V1_BASE_0929b`。本文件只報數字，不含控制律建議。

## 1. 設定

- 每個對手各跑一次 `tools/eval_gate.py --candidate ... --baseline ... --opponents <opp> --distances 3000,6000,9000 --rounds 10 --seed 0 --out runs/eval-gi-1004-<opp>`，6 個 process 平行。結束時間 17:47，耗時約 31 分鐘。
- 18 個對手 × 3 種距離 × 10 局 = 540 組配對局。arena 是目前版本：開局 CAS 340、角度正規化分母 90。
- 第一次啟動在 17:13 全部失敗，原因是 `AirCombat_Train_Test/` 被清空（事故紀錄在 私人的教訓紀錄 2026-10-04）。從 `official/` 還原、42 個檔案 sha256 全部相同之後，才重新跑。

## 2. 各對手結果（30 局合計；min_alt 單位 ft）

| 對手 | cand kill | base kill | cand cone_any | base cone_any | cand t_att (s) | base t_att (s) | cand min_alt | base min_alt | cand max\|G\| | gate | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bfm_v0 | 0 | 0 | 3 | 2 | 0.75 | 0.90 | 1770.8 | 1195.2 | 8.36 | PASS | REJECT |
| climb_spiral | 30 | 27 | 30 | 27 | 90.00 | 81.00 | 9430.8 | 8778.3 | 5.97 | PASS | ADOPT |
| dive_spiral | 30 | 30 | 30 | 30 | 90.00 | 90.00 | 8940.2 | 8828.9 | 5.94 | PASS | REJECT |
| host_p2 | 25 | 22 | 30 | 30 | 87.57 | 84.02 | 9241.2 | 9108.3 | 5.93 | PASS | ADOPT |
| official_sac | 3 | 2 | 12 | 10 | 17.65 | 16.98 | 1566.7 | 1599.1 | 8.56 | PASS | ADOPT |
| rl_v1 | 0 | 1 | 0 | 3 | 0.00 | 3.60 | 2412.5 | 2383.3 | 7.70 | PASS | REJECT |
| rl_v2 | 5 | 3 | 25 | 8 | 33.40 | 11.17 | 2295.7 | 1573.3 | 8.26 | PASS | ADOPT |
| rl_v3 | 4 | 1 | 22 | 12 | 29.27 | 11.67 | 2239.4 | 920.8 | 8.37 | PASS | ADOPT |
| self | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 1748.2 | 1578.9 | 8.37 | PASS | REJECT |
| speed_cycle | 30 | 30 | 30 | 30 | 90.00 | 90.00 | 9379.8 | 8793.9 | 5.98 | PASS | REJECT |
| turn_l2g | 0 | 0 | 19 | 20 | 15.75 | 24.20 | 9637.1 | 9400.9 | 5.85 | PASS | REJECT |
| turn_l4g | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 9849.5 | 9817.7 | 5.75 | PASS | REJECT |
| turn_r2g | 1 | 0 | 2 | 2 | 5.82 | 0.75 | 9491.0 | 8643.9 | 5.98 | PASS | ADOPT |
| turn_r4g | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 9757.7 | 8812.1 | 5.86 | PASS | REJECT |
| turn_r6g | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 2969.1 | 961.5 | 8.47 | PASS | REJECT |
| vertical_s | 30 | 27 | 30 | 28 | 90.00 | 82.80 | 9615.1 | 9366.7 | 5.82 | PASS | ADOPT |
| weave_p16 | 30 | 27 | 30 | 28 | 90.00 | 81.32 | 9395.7 | 8767.1 | 5.98 | PASS | ADOPT |
| weave_p8 | 30 | 28 | 30 | 28 | 90.00 | 84.00 | 9407.9 | 8797.6 | 5.97 | PASS | ADOPT |

- 閘門：18 個對手全部 PASS（candidate 墜毀 0、相撞 0、max\|G\| 最大 8.56）。
- 單一對手判定：ADOPT 9 個、REJECT 9 個。判定規則為 `kill_or_aux`；每個對手的擊殺差 95% CI 都包含 0 或下界正好是 0（`summary.txt` 的 TOTAL 列）。
- margin（時間到的分差，分母 90）的配對差 95% CI 低於 0 的只有 turn_l2g：[−4910.6, −277.9]。rl_v1 為 [−11462.9, +1283.0]。

## 3. 合併 540 組配對（`runs/eval-gi-1004-*/{candidate,baseline}/*/round_*.json`，seed 0 bootstrap 10000 次）

| 指標 | candidate | baseline | 差（cand−base） | 95% CI |
|---|---|---|---|---|
| 擊殺局數 | 218 | 198 | +20 | [+10, +31] |
| 錐內累積時間總和 | — | — | +67.8 s | [+35.3, +101.4] |
| 只有一方擊殺的配對 | 25 | 5 | — | — |
| side a 勝局 | 517 | 505 | +12 | — |

- baseline 的 198 殺和 `docs/merge-preserve-v2-eval-2026-10-04.md` 的 198 一致。
- 最低高度：candidate 全矩陣最低 1566.7 ft（official_sac），baseline 最低 920.8 ft（rl_v3）。

## 4. 這組數據量不到的東西

- 只有 seed 0 一組，每個 (對手, 距離) 10 局。
- 對手池是 arena 內建的 18 個；真實對手的行為不在裡面。
- 跑的是本機 arena，不是 10/05 新 host。
