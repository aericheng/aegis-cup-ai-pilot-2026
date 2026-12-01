# ENG-FIX 評估結果：臂 S、臂 D（2026-10-31）

> PREREG：`runs/eng-fixes-2026-10-31/PREREG.md`。鏈 `run_chain.sh` 於 07:39:15 啟動、09:37:32 結束（rc 0），4 workers、BelowNormal。閘門數字來自 `eng_gates.py` 輸出 `data/{S,D}/gates.json`；fresh verifier 的獨立重算見 §4。
> 本檔只記錄結果與建議，**採用與否由使用者拍板**；main 的 A150、鎖、launcher、preflight 一律未動。

## 1. 結論一覽

| 臂 | spec | G1（E3 collision+crash_own，V ≤ A150+1） | G2-E1（15 面板 macro，下界 > −2 pp） | G5（HOST 對 M60L8 360 局，≥ A150 −2 pp） | 裁決 |
|---|---|---|---|---|---|
| **S** | `A150+guards_after_gi=True,speed_floor_respect_climb=True` | V 1 / A150 1 → 過 | −0.23 pp，CI [−0.83, +0.37] → 過 | 342 / 347（−1.39 pp）→ 過 | **ADOPT_CANDIDATE_S** |
| **D** | `A150+decel_guard_proportional=True` | V 3 / A150 1 → **不過** | +1.67 pp，CI [+0.28, +3.10] → 過 | 336 / 347（−3.06 pp）→ **不過** | **REJECT** |

D 的 Tier 4 入場券（G2-E1 點估計 ≥ +2 pp）也沒到（+1.67 pp），Tier 4 依腳本自動跳過。

## 2. 臂 S：安全層優先權修正（不劣於，無勝率訊號）

- 行為改變極小：E1 的 15 個面板中 13 個配對差為 0，`thr16_V1B` +0.69 pp、`thr30_V1B` −2.08 pp、`M60_L5` −2.08 pp（15 面板中 6 個各 144 局、9 個各 48 局；48 局面板一局 ≈ 2.08 pp，等於各差 1 局）。
- HOST：342 勝 vs 347（少 5 局，全部是 timeout 輸掉；kill 28 vs 27）。CI（report-only）[−2.78, −0.28] pp 不含 0，但 PREREG 的 G5 是點估計門檻 −2 pp，通過。
- 安全尾端（report-only）：
  - E3 1200 局：min_alt p1 481 vs 479 m、p0.1 311 vs 311 m、min 227 vs 227 m；max_g>9 2 vs 2；min_dist<50 27 vs 26。幾乎相同。
  - E1 1296 局：min_alt p1 888 vs 840 m（改善）、**p0.1 604 vs 707 m、min 532 vs 583 m（尾端變低）**；max_g>9 1 vs 1；min_dist<50 5 vs 5。
- 判讀：S 修的是「GI 混合蓋過 1500/1800 m 高度守衛」與「速度地板夾住升降舵使 hard_climb 失效」這兩個優先權反轉。E3（含低空開局）沒有變差；E1 最低的 1–2 局比 A150 低約 50–100 m，但仍在 500 m 以上，遠高於 50 m 墜地線。採用的價值在未見過的對手與邊界狀況，不在勝率；HOST −5 局是代價。
- **我的建議**：S 符合 PREREG 的採用條件，可以交使用者決定。若採用，須走 `runs/a150-switch-2026-10-25/CHANGES.md` 的換候選清單（preflight 常數、launcher、SOP 內 spec 副本），並保留 11/06 筆電重驗日。若不想在決賽前動任何東西，不採用也合理：它不是勝率改進。

## 3. 臂 D：減速律改為比例式（有攻勢訊號，但安全與 HOST 兩閘不過）

- 原碼的減速守衛 `clip(1 − a_req/a_safe)` 一觸發就是 0（油門全收）；D 改成 `clip(1 − (a_req − a_safe)/a_safe)` 的比例式。結果 D 保留更多速度、收斂更快：
  - E3（同一組 1200 計畫）：kill 488 vs A150 395（S 為 392）；timeout 局 676 vs 780；crash 33 vs 24；E1 面板 `thr30_V1B` +20.8 pp、`thr16_V1B` +6.25 pp、`dir_M61a` +6.25 pp，但 `V1_BASE_0929b` −4.17 pp、`M60_L5` −4.17 pp、`turn_r6g` −2.08 pp。
  - HOST 對 M60L8：kill 55 vs 27（翻倍），但 timeout 輸掉 24 vs 13，總勝場 336 vs 347。
- G1 不過的三局全部是對 `official_sac_1008` 的 collision，min_dist 14.0–14.5 m（A150 同組 1 局）。min_dist<50 的局數 E3 36 vs 26、E1 15 vs 5，也同向。
- 判讀：比例式減速律讓接近段更兇，kill 變多，但（1）對 SAC 官方對手多撞 2 局、近距離局數增加；（2）對 M60L8 這種會纏鬥的對手，timeout 局反而更常輸（角度被對方佔走）。依 PREREG，任一閘門 False 即 REJECT，不做事後調整。
- 沒有接著做的事（記錄理由）：可想的 D2 是「比例式 + 更保守的增益或近距離保留原全收」，但 G5 的損失來自 timeout 局不是 collision，改碰撞側修不到 G5；屬參數調整，需要另立 PREREG，本次不跑。

## 4. 獨立重驗（fresh verifier，不 import `runs/*.py`）

fresh verifier（opus，fresh context）自寫程式從原始 jsonl 重算，`runs/*.py` 一個未 import／執行（只 Read `adv_core.py:133-156` 的 classify、`sp_analyze.py:48-54` 的 boot_macro 核對定義）；自己的 bootstrap seed 20261031、B=10000。結論：**6/6 通過**。

- G1：S V=1／A150=1，D V=3／A150=1，與 gates.json 相同。
- G2-E1：S 點估計 −0.002314814814814815 逐位元相同，CI [−0.008333, +0.003704] 相同；D 點估計 1/60（浮點加總順序差 3.5e-18），下界 +0.002315 vs gates.json +0.002778（差 0.046 pp，在 ±0.3 pp 容許內），上界相同。
- G5：S 342／347、D 336／347，相同。
- per-panel 配對差 15/15 與 gates.json 相等（兩臂）。
- 配對完整：E3 1200 對、E1 1296 對（6 面板各 144 局、9 面板各 48 局）、HOST 360 對；臂與基線 error 記錄 0 筆、無重複 key；(opp, opening, side, dist_ft, round_seed) 與 tid (oi, plan) 兩種配對交叉核對不一致 0 筆。基線 e3/e1.jsonl 同時含 A150 與 B150，已只取 A150。
- 旗標／雜湊：S `arm_spec` 單一種、`arm_spec_sha16=dd83a8e09583f809`；D 單一種、`5233966f94edc39b`；兩臂 `arm_impl` 皆 `arena.agents.bfm_v1__v8de97fad`；`cand_act_sha` 2496 筆無缺；A150 基線記錄旗標字串出現 0 次。
- report-only 指標（min_alt p1/p0.1、max_g>9、min_dist<50、HOST kill）逐值相同。
- 裁決：S ADOPT_CANDIDATE_S、D REJECT（G1_safety、G5_host），與 PREREG §4 一致。
- 數字輸出：`data/verifier_recompute_SD.json`（自 session scratchpad 複製；verifier 以 stdin 執行腳本、未落腳本檔，重現邏輯見上述配對 key 與定義）。

## 5. 不變量

- main 的 `arena/agents/bfm_v1.py`、`safety.py`、`agent_spec.py` 未動；strong-pool 鎖 `make_lock.py --verify` 80/80（實作者回報）。
- 旗標全關時 A150 逐位元相同：`tools/trajectory_hash.py` 6/6 雜湊相同（分支 `eng-fixes-2026-10-31`，verifier 6/6）；`sp_correctness.py` (a) 模式 S、D 的 `a_pass` 與負對照皆 true（`data/correctness_{S,D}.json`）。
- 臂記錄的 `arm_impl` 為 overlay 模組雜湊，`arm_spec_sha16` 與 A150 的 `e6d1ac99a187f56e` 不同（旗標字串不同），屬預期。

## 6. 後續

- 臂 R（`A150+fine_roll_error_scale=True`）的鏈於 09:38:03 啟動（`runs/eng-fixes-r-2026-10-31/`），結果另寫該目錄的 REPORT.md。
- 使用者決定：S 採用／不採用；D 已 REJECT 不再提。
