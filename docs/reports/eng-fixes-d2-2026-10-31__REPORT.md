# ENG-FIX-D2 評估結果：臂 D2（2026-10-31）

> PREREG：`runs/eng-fixes-d2-2026-10-31/PREREG.md`。鏈 `run_chain.sh` 於 12:25:52 啟動、13:23:54 結束（rc 0），4 workers、BelowNormal，與使用者的訓練同時跑。閘門數字來自 `eng_gates.py`（kind D2）輸出 `data/D2/gates.json`；fresh verifier 獨立重算見 §3。
> 採用與否由使用者拍板；main 的 A150、鎖、launcher、preflight 一律未動。

## 1. 結論

| 臂 | spec | G1（E3 collision+crash_own ≤ A150+1） | G2-E1（15 面板 macro 下界 > −2 pp） | G5（HOST 對 M60L8 ≥ A150 −2 pp） | Tier 4 入場（點估計 ≥ +2 pp） | 裁決 |
|---|---|---|---|---|---|---|
| **D2** | `A150+decel_guard_proportional=True,decel_guard_prop_min_range_m=1500` | 2 / 1 → 過 | +1.57 pp，CI [+0.23, +2.92] → 過 | 333 / 347（−3.89 pp）→ **不過** | +1.57 pp → 否 | **REJECT**（Tier 4 自動跳過） |

對照臂 D（`A150+decel_guard_proportional=True`，無距離門檻；`runs/eng-fixes-2026-10-31/REPORT.md`）：G1 3/1 不過、G2-E1 +1.67 pp、HOST 336/347（−3.06 pp）不過。

## 2. 判讀

- **1500 m 門檻達成了它被設計的目的（G1）**：E3 碰撞 2 vs A150 1（D 是 3），`crash_own` 兩臂皆 0，G1 通過；E3 `min_alt` p1 496 vs 479 m、p0.1 373 vs 311 m、min 306 vs 227 m 全部比 A150 高，`max_g>9` 0 vs 2。E1 safety tail 與 A150 相同量級（p1 902 vs 840、p0.1 667 vs 707、min 416 vs 583 m；`min_dist<50` 5 vs 5）。
- **攻勢訊號保留一部分**：E3 kill 472 vs 395（D 488）、timeout 695 vs 780、crash 31 vs 24；E1 kill 746 vs 733；HOST kill 41 vs 27（D 55）。E1 配對 1296 局 `t_att` 平均 1.838 vs 1.787 s（+0.05 s）、`md_entries` 0.530 vs 0.432、`min_dist_m` 平均 327 vs 347 m：接近得更緊、錐內多一點，但沒有換成勝場。
- **G5 HOST 仍然不過，而且比 D 更差**：333 vs 347（D 336）。逐局：A150 勝→D2 敗 24 局、敗→勝 10 局（D 是 22／11）；24 局輸局全是 timeout，9000 ft 13 局、6000 ft 8 局、3000 ft 3 局。D 與 D2 的 HOST 結果在 360 局中 337 局相同、翻盤輸局有 12 局重疊（D 獨有 10、D2 獨有 12）——門檻把「哪些局翻」洗牌了，總數沒降。
  - 24 局輸局裡有 9 局是同一型態：我方 ΣP 約 3100–3350、對手 ΣP 11,300–13,500（`s_margin` −0.8 ～ −2.2），其中 5 局 A150 原本是 **kill 勝**（idx 19、55、122、165、169，皆 L/9000）。這是整場被對手壓在後半球累計位置分的輸法，與 `runs/endgame-diag-2026-10-31/ENDGAME.md` 描述的中段失分一致；D 診斷（`runs/d-diag-2026-10-31/DIAG.md` 附錄 V）已指出 HOST 翻盤不是 1500 m 內的近距離事件，門檻本來就沒有機制去擋，實測印證。
  - 其餘 15 局差距很小（`s_margin` −0.01 ～ −0.41，多在 ±0.2 內），屬於翻盤邊緣的噪音局，D2 與 A150 互有來往（D2 也贏回 10 局）。
- E1 15 面板：`thr30_V1B` +19.4 pp（144 局，+28 局）、`V1_BASE_0929b` −6.25 pp（48 局，−3 局）、`M60_L5`／`dir_M61a` 各 +4.2 pp、`thr16_V1B`／`thr30_sac1008` 各 +2.1 pp、`turn_r6g` −2.1 pp、其餘 8 面板 0。增益集中在單一面板 `thr30_V1B`（與 D 相同型態），對 HOST 的 M60L8 反而是負的。
- 綜合：**D2 修掉了 D 的碰撞問題，但 HOST −3.89 pp 是實測損失**，依 PREREG §4 任一閘門不過即 REJECT，不事後調門檻。**建議不採用**；D 系列（比例律減速守衛）到此關閉，D2b（1000 m）不跑——HOST 翻盤不是距離門檻能處理的型態，再降門檻只會更接近 D。

## 3. 獨立重驗（fresh verifier，不 import `runs/*.py`）

fresh verifier（opus，fresh context）只用 python + numpy 從原始 jsonl 重算，`runs/*.py`、`arena/*.py` 未 import／執行（有效勝依 `adv_core.py:133-156` 重寫，`CRASH_ALT_M=50.0` 在 `:43`）；自己的 bootstrap seed 31102026、B=10000。結論：**7/7 通過**，45 項 report-only 指標與三個閘門全部與 gates.json 一致，無任何不一致數值。

- 資料完整性：三檔 error 0、重複鍵 0；共同 plan E3 1200、E1 1296（基線 A150 篩出 1632 筆，多出的對手不在 15 面板內）、HOST 360（`idx` 0..359 唯一，opening/side/dist/seed/group 兩邊全同）；E3/E1 `tid` plan 欄與 cell/idx 交叉核對 0 不符。
- 臂身分：`arm` 全為 D2、`arm_id=85e21565a06a1892`、`arm_spec` 單一種且含兩個旗標字串、`arm_spec_sha16=bb0e2f616b2627f7` 三檔一致、實作 `bfm_v1__v047e6a41` 單一值；A150 基線三檔原始文字不含 `decel_guard` 字串。注意 HOST 檔沒有 `arm_spec` 欄位，HOST 的旗標只能靠 sha16／arm_id 間接核對。
- G1：V=2、A150=1（三種算法一致；三件全是 E3 對 `official_sac_1008` 的 collision）。
- G2-E1：點估計 0.01574074 差 0.0；15 面板逐值最大誤差 0.0；CI [+0.2315, +2.9167] pp 與 gates.json 完全相同。
- G5：333 vs 347；HOST `cand_win` 只有 1／−1（D2 輸 27、A150 輸 13）；翻盤 A150 勝→D2 敗 24（D2 全 timeout 輸；A150 原本 timeout 19、kill 5）、敗→勝 10（全 timeout），淨 −14；輸局開局分布 L/a/9000 5、L/b/9000 5、R/b/6000 5。
- report-only：E3 min_alt 478.83／310.75／227.35 vs 495.98／373.31／305.62；E1 840.43／706.56／582.73 vs 902.11／666.86／415.91；max_g>9 E3 2 vs 0、E1 1 vs 1；min_dist<50 E3 26 vs 30、E1 5 vs 5；kill E3 395 vs 472、E1 733 vs 746、HOST 27 vs 41；collision E3 1 vs 2；crash_own 0 vs 0。
- 裁決 REJECT（G5 不過）、Tier 4 flag False，與 gates.json 一致。
- 輸出 `data/verifier_recompute_D2.txt`（56 行）。verifier 依其自身規則未落腳本檔，計算分三段直接以 python 執行，txt 內只有輸出、無原始碼（與 R 臂不同）。

## 4. 不變量

- 分支 `eng-fixes-2026-10-31`（獨立 worktree）的 `decel_guard_prop_min_range_m` 預設 0.0；pytest 61 passed；`tools/trajectory_hash.py` 旗標全關 6/6 雜湊與改碼前相同、只開 `decel_guard_proportional` 與 D 雜湊相同、D2 spec 對 D 6/6 DIFF；`sp_correctness.py` (a) `a_pass` true、負對照 true、(b) 遠場模式預期 false（`data/correctness_D2.json`，rc 6）。
- overlay `variant/bfm_v1.py` sha256 `080b3acd…`，`safety.py` 與 R 的相同；鎖 `variant_lock.sha256.txt` 8 檔每階段驗過；臂 `arm_spec_sha16=bb0e2f616b2627f7`、`arm_impl=arena.agents.bfm_v1__v047e6a41`。
- 實作面 fresh verifier 9/9 通過（`verifier_impl/`）：1200 m 門檻 1500 → 油門 0.000 同全收、門檻 0 → 0.497 同比例；2000 m 門檻 1500 → 0.665 比例。

## 5. 後續

- D2 不採用；D 系列關閉（D REJECT、D2 REJECT），D2b 不登錄。
- ENG-FIX 四臂總結：S ADOPT_CANDIDATE_S（**使用者裁決不採用**）、D REJECT、R NOT_ADOPTED、D2 REJECT。候選仍 A150。
- 剩下的方向：放寬邊界 CMA 重調（`runs/cma-retune-2026-10-31/`，等使用者確認 bounds.json 與啟動時機）。
