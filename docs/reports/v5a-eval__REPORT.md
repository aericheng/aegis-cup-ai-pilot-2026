# V5-A 驗證報告（2026-10-26）

**判定：REJECT**。不過的是 G3：first-merge cohort 的 kill 提升遠不到 +3 pp。其餘閘門都過，G0 integrity 也通過。決賽候選維持 A150；依 PREREG，不調參數、不改 recovery 時間，也不改成只套用在某些子集。

- 變體：`V5A = A150 + merge_lag_v5a=True`。程式在分支 `v5a-recovery` b38c2d7；overlay `runs/v5a-eval/variant/bfm_v1.py`，sha256 255b0212…
- 流程：照 `PREREG.md` §6 的 `run_chain.sh`，04:29 啟動、06:21 結束（`chain.log`）。啟動過程有執行面偏離，詳見本報告最後一節。
- 閘門：`v5a_gates.py` 機械計算，輸出 `data/v5a_gates.{json,txt}`。
- 鎖：
  - harness 鎖（80 檔）在每個 sp_run 前後都驗證通過（sp-lock-1、sp-lock-2）。
  - variant 鎖（22 檔）在 chain 開始時與跑完後都驗證通過。
  - 鎖檔 sha256 cdb42848… 自啟動以來沒有改變。
- fresh verifier 不 import 任何 runs/*.py，自己寫程式從原始 jsonl 重算：
  - G0–G5 的點估計全部一致，G3 的 CI 也逐位相同。
  - 判定 REJECT 成立，唯一沒過的是 G3。
  - G0 的 8544 個配對包含 pool 的 2 個 ref 對手（各 288 局）。

## 閘門

| # | 閘門 | V5A − A150 | 條件 | 判定 |
|---|---|---|---|---|
| G0 | integrity | 8544 個配對計畫：cohort 歸屬 0 不一致，非 cohort 局 0 差異；manifest 與基線一致。中途檢查（E1＋E3，2496 計畫）也 OK | 任一違反就 INVALID_STOP | ✅ |
| G1 | safety | E3：V 1、A150 1；HOST：V 0、A150 0 | 兩邊都要 V ≤ A150 + 1 | ✅ |
| G2 | 有效勝 macro（31 面板） | +0.03 pp [−0.62, +0.68] | 下界 > −2 pp | ✅ |
| G3 | first-merge cohort kill macro（20 面板） | **+0.59 pp [−0.56, +1.73]**；full-population kill +0.27 pp | 點估計 ≥ +3 pp，且下界 > 0，且 full-population ≥ 0 | ❌ |
| G4 | thr30_gi2 有效勝 | +3.73 pp [+1.48, +5.90] | 下界 > −5 pp | ✅ |
| G5 | HOST 對 M60L8（360 局） | 345 對 347，−0.56 pp（CI 僅報告：[−2.50, +1.39]） | 點估計 ≥ −2 pp | ✅ |

## 只報告項

- **逐面板 cohort kill 差**，20 個 eligible 面板，單位 pp：
  - 正向的面板：thr30_sac1008 +12.1（n = 33）、A +1.7、thr30_gi2 +1.0、A150clone +0.9、B150 +0.7、J2 +0.6、thr30_J2 +0.5、thr16_A +0.5。
  - 負向的面板：thr16_B150 −2.2、thr16_gi2 −1.7、M61a −1.3、thr16_J2 −0.9。
  - 其他 8 個面板是 0。
- **cohort 的有效勝差**：J2 −11.1 pp、A150clone −12.4 pp；thr30_gi2 +7.2 pp、A +6.8 pp。
- **cohort 的 cone time 差**：20 個 eligible 面板中，只有 thr30_sac1008 超出 ±0.1 s（+0.32 s），其餘都在 ±0.1 s 以內。n < 20 的面板裡，dir_M61a（n = 11）是 −0.105 s。
- **已看過計畫的排除分析**：移除 1257 個計畫後，win +0.71 pp [−0.13, +1.55]、kill +0.44 pp [−0.05, +0.96]、cohort kill +1.05 pp [−0.08, +2.15]。方向與全樣本相同，也同樣遠不到 +3 pp。
- **merge_break 配對**（3285 對）：kill A150 137、V 147；有效勝 A150 1926、V 1949。
- **安全面**：
  - <50 m 近距通過：A150 76、V 70。
  - merge_break 再觸發：A150 5563、V 4751。
  - 最低高度 p0.1：A150 385 m、V 363 m；min：A150 227 m、V 282 m。
- **HOST 池**（16 對手 × 120 局，只報告）：勝場 A150 1162、V 1176；kill A150 62、V 59。HOST 對 M60L8 的 kill：A150 27、V 25。
- **來源拆分**：
  - 有效勝：pool −0.37 pp [−1.50, +0.76]；g2 +0.46 pp。
  - kill：pool +0.05 pp；g2 +0.51 pp。
- literal 勝 macro +0.02 pp，方向與有效勝一致。

## 解讀

- V5-A 幾乎是中性的改動。勝率、HOST、安全都沒有退化，thr30_gi2 甚至明顯變好（+3.7 pp）。但它沒有把 merge 後的局轉成 kill：cohort kill 只多 +0.6 pp，95% 上界也只到 +1.7 pp。
- 這與事前評估相符。recovery 窗內本來就沒有射擊機會：TA 中位數從 83° 變到 161°，窗內 TA < 5° 的比例只有 3%。提早約 1 s 取得機頭控制權，在中位數約 24 s 的重新咬回過程中影響很小。
- 機制上，merge_break 再觸發少了 15%（5563 → 4751），近距通過也略少，表示 V5-A 確實改變了 merge 後的幾何，只是沒有轉換成 kill。
- 依 PREREG：先 REJECT；即使某些面板（如 thr30_sac1008）是正向的，也不改成只對特定對手使用。之後若要做診斷，應另開計畫。

## 執行面偏離（不影響結果）

- **啟動 #0（03:56）**：E3 跑完 1200/1200、0 error。之後我停掉了外層的 tool shell，console 跟著消失，host-g2 子行程以 rc 0xC0000142 啟動失敗，沒有寫出任何資料。
- **啟動 #1**：`usr/bin/bash.exe` 沒有 MSYS 環境，`cd` 失敗，什麼都沒跑。
- **啟動 #2（04:29）**：改用 `Git\bin\bash.exe`，由 PowerShell Start-Process 啟動（launches.log 只記了 bash 路徑），有自己的 console，設 BelowNormal。E3 續跑時直接跳過，其餘 stage 在這次完成。
- pool stage 的 pass1 用完時間預算（rc 10），pass2 自動續跑：4436 + 1612 = 6048 局，0 error。
- 各 jsonl 的 error 列都是 0：E3 1200、HOST-g2 360、E1 1296、pool 6048。
- 啟動紀錄在 `launches.log`。
