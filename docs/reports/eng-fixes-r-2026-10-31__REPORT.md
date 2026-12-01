# ENG-FIX-R 評估結果：臂 R（2026-10-31）

> PREREG：`runs/eng-fixes-r-2026-10-31/PREREG.md`。鏈 `run_chain.sh` 於 09:38:03 啟動、10:38:48 結束（rc 0），4 workers、BelowNormal，在 S/D 鏈結束後才啟動。閘門數字來自 `eng_gates.py` 輸出 `data/R/gates.json`；fresh verifier 獨立重算見 §3。
> 採用與否由使用者拍板；main 的 A150、鎖、launcher、preflight 一律未動。

## 1. 結論

| 臂 | spec | G1（E3 collision+crash_own ≤ A150+1） | G2-E1（15 面板 macro 下界 > −2 pp） | G5（HOST 對 M60L8 ≥ A150 −2 pp） | Tier 4 入場（點估計 ≥ +2 pp） | 裁決 |
|---|---|---|---|---|---|---|
| **R** | `A150+fine_roll_error_scale=True` | 1 / 1 → 過 | +0.09 pp，CI [−0.51, +0.69] → 過 | 348 / 347（+0.28 pp）→ 過 | +0.09 pp → 否 | **NOT_ADOPTED**（不劣於，但沒有換的理由） |

## 2. 判讀

- 旗標把送進滾轉 PD 的鐘面角誤差乘 `min(1, off_boresight/fine_track_deg)`，只在偏軸 <1.5° 的 fine 區作用。基準測試 6/6 局都改變，表示 fine 區每局都會出現；但對局結果幾乎不變：15 面板中 12 個配對差為 0，`thr16_V1B` +1.39 pp、`dir_M61a` +2.08 pp、`M60_L5` −2.08 pp（各差 1–2 局）。
- HOST 對 M60L8：348 勝 vs 347；kill 35 vs 27（多 8 局 kill，少 7 局 timeout 勝），timeout 輸 12 vs 13。
- E3 1200 局：timeout 792、kill 372、crash 35、collision 1（A150：780／395／24／1）。kill 少 23 局、crash 多 11 局。
- 行為指標（PREREG 要求另看）：E1 配對 1296 局的 `t_att` 平均 1.800 vs 1.787 s（+0.013 s，幾乎沒變）；`md_entries` 0.552 vs 0.432（進入最小距離區的次數略增）。錐內秒數沒有如預期延長，fine 區副翼抖動減少沒有轉成錐內停留。
- 安全尾端（report-only）：
  - E3：min_alt p1 **412 vs 479 m、p0.1 271 vs 311 m**（低空尾端變低）；max_g>9 1 vs 2；min_dist<50 22 vs 26。
  - E1：min_alt p1 887 vs 840 m、p0.1 728 vs 707 m（略好）；max_g>9 1 vs 1；min_dist<50 **12 vs 5**。
- 綜合：R 在勝率上中性、在 E3 低空尾端與 E1 近距離局數上略差（未達閘門，但方向不好）。依 PREREG，點估計 < +2 pp 即 NOT_ADOPTED。**建議不採用**。

## 3. 獨立重驗（fresh verifier，不 import `runs/*.py`）

fresh verifier（opus，fresh context）自寫程式從原始 jsonl 重算，`runs/*.py` 未 import／執行；自己的 bootstrap seed 20261031、B=10000。結論：**8/8 通過**，全部數字與 gates.json 一致。

- G1：V=1、A150=1（兩種算法一致）。
- G2-E1：點估計 0.000926 相同；CI [−0.005093, +0.006944] 與 gates.json 完全相同（配對差離散值少，換 seed 對百分位幾乎無影響）。
- G5：V 348、A150 347。
- per-panel 配對差 15/15 相等（非零僅 thr16_V1B +0.0139、M60_L5 −0.0208、dir_M61a +0.0208）。
- 配對完整：E3 1200、E1 1296（6 面板各 144、9 面板各 48；基線先篩出 A150 的 1632 筆）、HOST 360；error 0 筆、重複 key 0；tid (oi, plan) 交叉核對不一致 0 筆。
- 旗標／雜湊：`arm_spec` 單一種、結尾 `fine_roll_error_scale=True`；`arm_spec_sha16=50990be5746b14ed`；`arm_impl`／`impl_cand` 皆 `arena.agents.bfm_v1__va0e6698f`；A150 基線三檔原始文字不含該旗標字串。
- report-only 逐值相同：E3 min_alt p1 411.96／p0.1 271.32 vs A150 478.83／310.75；E1 886.97／728.20 vs 840.43／706.56；max_g>9 E3 1 vs 2、E1 1 vs 1；min_dist<50 E3 22 vs 26、E1 12 vs 5；HOST kill 35 vs 27；E1 t_att 1.8002 vs 1.7875；md_entries 0.5517 vs 0.4321。
- 裁決 NOT_ADOPTED 與 PREREG §4 一致。
- 腳本與輸出已複製到 `data/verifier_recompute_R.py`、`data/verifier_recompute_R.txt`（可用 `.venv/Scripts/python.exe -I` 重跑；verifier 自述第一次 heredoc 寫檔尾被截斷、補回後重跑，數字來自完整那次）。

## 4. 不變量

- 分支 `eng-fixes-2026-10-31` 的 `fine_roll_error_scale` 預設 False；`tools/trajectory_hash.py` 旗標全關 6/6 雜湊相同（verifier 6/6）；`sp_correctness.py` (a) 模式 `a_pass`、負對照、(b) 皆 true（`data/correctness_R.json`）。
- overlay `variant/bfm_v1.py` sha256 `f596db6b…`（含 R 旗標），`safety.py` 與 S/D 的相同；鎖 `variant_lock.sha256.txt` 8 檔每階段驗過。

## 5. 後續

- R 不採用；合併臂（S+R）失去理由，不登錄。
- 三臂結束後的狀態：S ADOPT_CANDIDATE_S（交使用者）、D REJECT、R NOT_ADOPTED。
