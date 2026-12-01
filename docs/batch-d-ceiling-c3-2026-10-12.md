# D3 C3：ceiling 的 runner（`--experiment ceiling`）

## 0. 這份文件是什麼

- C3 是 ceiling 的第一步：在任何 ceiling 格點的 run 之前，把 runner 寫進工具並驗過。順序照 `TASK-STATE.md:456`「先做 C3（runner 實作），再前置比對，最後 C4（事前登記）」，和 C0 → 前置比對 → C1 相同。
- 依據：
  - C0 寫死的 γ 外迴路與 S1–S4（`docs/batch-d-d3-c0-2026-10-11.md` §5、§5.1）。C3 照原樣使用，一個都沒改；
  - 「10-12 15:20 ceiling 開工」的決定（`TASK-STATE.md:456-462`）：runner 寫進 `tools/batch_d_highq.py`；既有測試改三處；必須帶 `--settle qsched`；不收 `--doublets`；一格一段；整段存 60 Hz CSV；飛行中逐 tick 判停，飛完用 C0 的掃描重算；前置比對 14 個 run，另加一個靜態證明；
  - C3 派工定的細節：守門欄位、優先序、輸出欄位、smoke、證據腳本。本文件逐項寫出，C3 實作時自己補的細節集中在 §4。
- C3 經過一輪五個角度的審查，必修 0 條；建議項中便宜、又明顯讓程式或文件更正確的都已照改（描述用量加了兩個欄位、settings 加 `crash_alt_m`、證據腳本補強、測試補齊、本文件修正），其餘不改的理由由主對話記錄。
- C0 的工具是 commit `0f6a733`，`tools/batch_d_highq.py` 的 sha256 是 `9e43235f…`（`TASK-STATE.md:391`），D3a、D3b 都用它；HEAD `dcbaec1` 的工具仍是這個雜湊（`git show HEAD:tools/batch_d_highq.py | sha256sum`）。
- C3 的檔案：
  - 工具：`tools/batch_d_highq.py`（sha256 `6294209c…`）。改到的既有頂層定義只有四個：模組 docstring、`IMPLEMENTED`、`build_arg_parser`（只改 help 文字）、`main`（ceiling 分支），其餘都是新增。證明見 §5.3；
  - 測試：`tests/test_batch_d_ceiling.py`（新檔，127 個測試，其中 9 個步進 plant）；既有測試改三處（§5.2）；
  - 證據腳本，放在 `runs/batch-d-ceiling-2026-10-12-windows/`：`c0_identity.py`（§5.3）、`compare_rerun.py` 與 `ceiling_precheck_run.sh`（§6）；
  - 本文件。
- C3 沒有在任何 D3 格點或 ceiling 格點（1,450／3,249／6,000／8,000 m × 500–800 kt）用 qsched 或 ceiling 模式跑模擬。跑過的只有 350 kt 的 smoke（`--smoke`）和既有測試本來就會跑的東西，另有一次不步進 plant 的合成量測（§7）。ceiling 的正式量測要先事前登記（C4）。
- C3 沒有 commit，也沒有 push；commit、前置比對與 C4 由主對話做。

## 1. runner 做什麼（`ceiling`，`tools/batch_d_highq.py:1116-1183`）

每個（高度, CAS, 油門）一段，各從一個新的 plant 起飛（`_build`，和其他實驗相同）。段名是 `d_ceil_<高度>m_<CAS>kt_th<油門，兩位小數>`（`:1128`）。一個迴圈從第 0 tick 飛到停止條件成立，每個 tick k 依序做：

1. `row = fl.state()`：最後一列 plant 狀態，第 0 tick 是 ic（同 `_settle_qsched`，`:744`）；
2. `state = qsched_step(state, row, QSCHED_CEILING)`；
3. 記下控制器這一 tick 的紀錄。鍵和 `_settle_qsched` 的完全相同：`ctl_tick`、`ctl_in_nz_g`、`ctl_in_qbar_pa`、`ctl_in_gamma_deg`、`ctl_nz_ma_g`、`ctl_ki`、`ctl_nz_ref_g`、`ctl_u`、`ctl_elevator_cmd`；
4. 決定送出的 elevator（`:1142-1143`）：k < 210 時就是 `state["elev"]` 本身；k ≥ 210 時是 `state["elev"] + ELEVATOR_PULL_SIGN·ceiling_doublet(k − 210)`。k < 210 不寫成「加 0.0」，因為 −0.0 + 0.0 是 +0.0，CSV 的 `elevator_cmd` 會和起始段 CSV 差一個位元組；
5. `row = fl.raw(bb._wings_level_aileron(row), elevator, 0.0, throttle)`：機翼水平迴路、方向舵 0、run 的油門。第 0 tick 的擾動照舊由 `Flight.raw` 加（`:686-690`）；
6. `CeilingMonitor.push(row, state["nz_ref"], state["u"])` 判定要不要停（§2）。

- **和起始段的關係**：`QSCHED_CEILING` 和 `QSCHED_D3` 只差 k_gamma（`:241`）。γ 項從第 210 tick 才作用，doublet 也從第 210 tick 才加，所以第 0–209 tick 和 `_settle_qsched`（`:733-754`）逐位元相同：輸入、計算順序、送出的指令都一樣。
  - 兩者只差在會不會提早停：起始段只會停在 `_abort`；ceiling 在前 210 tick 另外會停在 |u| 碰到 0.2（S4）和非有限值（守門），停了就只有前面那幾列。
  - 證據：smoke 的 60 Hz CSV 前 211 行（表頭加 210 列），和同格 `settle` 實驗的起始段 CSV 逐位元組相同。主 run 和 `--perturb-elevator 1e-6` 都驗了（§5.1）。
- **飛完之後**（`:1148-1181`）：
  1. 整段寫進 `csv60/<段名>.csv`（`write_settle_csv`，欄位同起始段 CSV）；
  2. 核對列數：plant 列、控制器紀錄、monitor 看過的列和 tick 數，四者必須相同，不同就 raise `CeilingScanMismatch`；
  3. 用 C0 的掃描函式重讀整段（`ceiling_rescan`），和逐列判定的結果比（`ceiling_mismatches`），不一致也 raise `CeilingScanMismatch`。這算工具錯誤：run 失敗，manifest 的 status 是 failed。CSV 在比對之前就寫好了，可以拿來查；
  4. 算 Ps bin、描述用量和路徑指標，回傳這一段的結果（§3.2）。
- **一格只有一段，也沒有 doublet 參數**：S1 用的 doublet 是 C0 寫死的 1e-4（`ceiling_doublet`，`:385-394`），和 `--doublets` 無關。

## 2. 停止條件：逐列判定，飛完用 C0 的掃描重算

### 2.1 逐列判定（`CeilingMonitor`，`:542-628`）

符號：rows[i] 是第 i tick 之後的 plant 列，nz[i]＝rows[i]["nz_g"]；nz_ref[i] 是第 i tick 的 `qsched_step` 用的 nz_ref（log[i]["ctl_nz_ref_g"]）；u 是那一 tick 之後的積分。這個對齊和 C0 函式的假設一致：`s1_oscillation`、`ps_start_index`、`s2_thrust_limit` 都只吃一串 60 Hz 列的 index，`s4_abort` 吃一列和「那一 tick 之後的 u」（`:490-494`）。每一列都跑下表全部的判定，停下的那一列也是：

| 條件 | 每一列做什麼 | 對應的 C0 掃描 |
|---|---|---|
| 非有限值（runner 自加的守門） | 該列的 `nz_g`、`h_m`、`cas_kt`、`gamma_deg`、`qbar_pa`、`tas_mps` 或 u 不是有限數就停（`ceiling_nonfinite`，`:518-525`） | — |
| S4 中止 | `s4_abort(rows[i], u, 這格的高度)` 有回傳就停（`:490-507`，C0） | `s4_abort` |
| S1 振盪 | 第 i 列補滿一窗時讀 `s1_window_p2p(nz, w0)`；條件是 w0＝i − 59 ≥ 210 且 w0 − 210 是 60 的倍數。連續 3 窗 ≥ 0.05 g 就停，起點是第一窗的 w0 | `s1_oscillation(nz, 210)` |
| Ps 起點 | 還沒找到時，從 i ≥ 210 起每列看 i − 35..i 的 max\|nz − nz_ref\|，≤ 0.15 g 時 i 就是起點 p | `ps_start_index(nz, nz_ref, 210)` |
| S2 推力上限 | 有起點 p 之後，在 i＝p＋599＋60j 讀 `a_eq(rows[i−599..i])`。第一次 < 0.05 m/s² 記為 note，第一次 < 0.01 m/s² 就停 | `s2_thrust_limit(rows, p)` |
| S3 時限 | i＝max_ticks − 1（正式 run 36,000 列，即 600 s；smoke 3,600 列） | — |

- 同一列有幾個條件同時成立時，`reason` 取「非有限值 > S4 > S1 > S2 > S3」裡的第一個（`CEILING_STOP_ORDER`，`:246`），`triggered` 依這個順序列出全部（條件與說明）。順序照 `TASK-STATE.md:461` 的 S4 > S1 > S2 > S3，前面加上守門。
- 停下之後再 `push` 會 raise（`:586-587`），所以停止列一定是最後一列。
- 成本：每列 O(1)，只有三處例外：找到 Ps 起點之前每列看 36 列的窗、每秒一次的 S1 窗（60×60 項）、每秒一次的 S2（600 列）。如果每列都呼叫 C0 的整段掃描，成本是 O(n²)（估計見 §7）。

### 2.2 飛完重掃（`ceiling_rescan`、`ceiling_mismatches`，`:636-680`）

`ceiling_rescan` 用 C0 的函式原樣重讀整段：`s1_oscillation(nz, 210)`、`ps_start_index(nz, nz_ref, 210)`，有起點時再跑 `s2_thrust_limit(rows, p)`；另外逐列找第一個非有限值的列和第一個 `s4_abort` 成立的列。

`ceiling_mismatches` 比下列項目，全部要逐位元相同。比法是 `_same`（`:528-539`）：NaN 等於 NaN，−0.0 不等於 0.0，list 和 tuple 視為不同。

- 停止列是最後一列；
- S1：每一窗的峰對峰值、起點、停止列；
- Ps 起點；
- S2：每次評估的（列, a_eq）、note 列、停止列；
- 第一個非有限列、第一個 S4 列（有的話），都必須是最後一列；
- 停止列上成立的條件必須等於 `triggered`，`reason` 必須是其中第一個。這份清單由掃描結果推出來：非有限、S4 看上一項；S1、S2 看它們的停止列；S3 看最後一列是不是 max_ticks − 1。

## 3. CLI 與輸出

### 3.1 CLI（`main`，`:1246-1400`）

- `--experiment ceiling` 必須帶 `--settle qsched`。沒帶（預設 fixed）或帶 fixed，就 `ap.error`，結束碼 2（`:1258-1260`）。帶 `--doublets` 也一樣拒絕（`:1261-1262`）。這些檢查都在建立輸出資料夾（`prepare_out_dir`，`:1289`）之前，被拒的 run 不會留下資料夾。
- Windows 以外只准 `--smoke`，照舊（`:1252-1254`）。
- 格數是高度 × CAS × 油門，一格一段；上限 120 照舊（`:1277-1279`）。測試釘住 121 格被拒、120 格通過（§5.1）。
- **預設格點**：`--altitudes-m`、`--cas-kt` 沒給時，用工具原本的 `FORMAL_ALTITUDES_M` × `FORMAL_CAS_KT`（`:154-155`），也就是 3 個高度 × 9 個 CAS（500–970 kt），共 27 格。這不是 ceiling 的格點：沒有 1,450 m，又多了 850–970 kt。C4 的事前登記要明確給 `--altitudes-m` 與 `--cas-kt`。
- 時限：正式 run 是 `CEILING_MAX_S` 600 s；`--smoke` 是 `SMOKE_CEILING_S` 60 s（`:1270`）。
- 每格印一行：停止原因、成立的條件、停止列的 index、t、CAS、q̄、Mach、S1 起點的 CAS、Ps 起點的 index（`:1365-1377`）。
- 其他實驗：只在既有條件裡加上 `ceiling_exp`，包括 doublets 的拒絕與預設、格數、settings、summary 的選擇。既有實驗走的路徑、settings 的鍵、值與順序、印出的行、summary 都應不變。兩條證據分工如下：
  - **靜態**（C3 期間已做）：`c0_identity.py` 的檢查 5b 把工作樹的 `main` 在 `ceiling_exp` 為 False 下做部分求值，結果和 C0 的 `main` AST 相同（§5.3）。所以非 ceiling 的實驗逐敘述執行 C0 的 `main`：settings 的建構與鍵的順序、每一行 `print`、summary 的選擇都相同；
  - **動態**（§6，C3 commit 之後）：重跑 14 個紀錄，比 results.json 的位元組與每個欄位、每個 CSV 的 sha256、summary.txt 每一行、manifest 的 settings（鍵、值與鍵的順序）與其他欄位。印出的行沒有和參考比：每次重跑的 stdout 照舊寫進 `precheck-run-log.txt`，但參考的 log 格式各不相同；這一項由上面的靜態證明負責。

### 3.2 results.json（每段一筆，`:1161-1181`）

| 鍵 | 內容 |
|---|---|
| `segment`、`alt_m`、`cas_kt`、`measured_cas0_kt`、`throttle` | 段名、格點、ic 量到的 CAS、油門 |
| `max_s`、`max_ticks` | 這個 run 的時限（S3）與對應的列數 |
| `ticks`、`flown_s` | 飛了幾列；`fl.t`，浮點累加的值（smoke 是 6.499999999999982） |
| `stop` | `reason`；`triggered`（每個成立的條件與說明）；停止列的 `index`、`t_s`、`cas_kt`、`qbar_kpa`、`mach`、`h_m`、`tas_mps` |
| `s1` | `stop`（是不是停在 S1）、`onset`（起點列的 index、t、CAS、q̄、Mach，沒有時 None）、`stop_index`、`p2p`（讀過的每一窗） |
| `ps_start` | Ps 起點的 index、t、CAS；沒有起點時 None |
| `s2` | `note`、`stop`（各為 index、t、CAS，或 None）；`a_eq`（每次評估的 [列, a_eq]） |
| `ps_bins`、`ps_bins_rows` | `ps_bins` 的結果，和它讀的列範圍 [p, end − 1]（§4 第 6 點）；沒有 Ps 起點時都是 None |
| `nz_ref_dev` | S1 的描述用量（§4 第 7 點）：`window_rows`、`at_ps_start_g`，以及 0.05 g、0.15 g 各一筆 `over`（`g`、`at_ps_start_over`、`first`、`first_upcross`）；沒有 Ps 起點時 None |
| `settle`、`settle_path`、`settle_gate_pass` | 前 210 列的 `settle_metrics`、`settle_path_metrics`、`qsched_gate_pass`（停在前 210 列時帶入停止原因）。只供參考 |
| `path` | `ceiling_path_metrics`（`:1081-1102`）：`u_abs_max`、`u_clamp_ticks`、`slew_limited_ticks`；t > 10 s 各列的 `h_dev_abs_max_after_m`、`gamma_abs_max_after_deg`（沒有這種列時 None）；`nz_ref_dev_abs_max_from_ps_g`；`cas_end_kt`、`h_end_m`、`dh_m`；`qbar_max_kpa`、`cas_max_kt` |
| `csv60` | 這段 60 Hz CSV 的相對路徑 |

### 3.3 CSV

- `csv60/<段名>.csv`：整段每個 tick 一列，欄位同起始段 CSV（23 欄 plant 列加 9 欄控制器紀錄）。前 211 行可以和 D3a 同格、同種 run 的起始段 CSV 逐位元組比（`TASK-STATE.md:460`）。行尾是 CRLF（`csv.writer` 的預設）。manifest 的 `outputs` 列出這個檔和它的 sha256。
- `csv/<段名>.csv`：每 6 個 tick 一列，照舊由 `bb.HFlight` 寫。它等於 60 Hz CSV 每 6 行取一行（測試驗過）。
- 兩種 CSV 都被 `.gitignore:20`（`runs/**/*.csv`）排除，和 D1–D3 相同。

### 3.4 settings

- 內容依序是：共同的 14 鍵（`experiment`、`smoke`、`label`、`platform`、`altitudes_m`、`cas_kt`、`throttles`、`settle_tail_s`、`overg_g`、`nz_abort_g`、`cas_hard_cap_kt`、`perturb_elevator`、兩個模組雜湊；ceiling 的分支只加 `settle_tail_s`，`:1309-1310`）；`qsched_settings()` 原樣（`:1503-1526`；描述第 0–209 tick，也就是 D3a 的起始段）；`ceiling_settings(max_s)` 的 33 個鍵（`:1588-1629`）：
  - 迴路與時限：`ceiling_loop`（迴路的說明）、`qsched_ceiling`（`QSCHED_CEILING` 的每個欄位）、`max_s`、`max_ticks`、`smoke_ceiling_s`；
  - C0 的每個 `CEILING_*` 常數，另加 doublet 每邊的時間（`ceiling_doublet_side_s`，即 `DOUBLET_S`）與 a_eq 的單位（`ceiling_dvdt_unit`），共 18 鍵：`ceiling_k_gamma`（`qsched_settings` 也有這個鍵，值相同）、`ceiling_engage_tick`、`ceiling_s1_window_ticks`、`ceiling_s1_p2p_g`、`ceiling_s1_windows`、`ceiling_doublet`、`ceiling_doublet_period_s`、`ceiling_doublet_side_s`、`ceiling_aeq_window_s`、`ceiling_dvdt`、`ceiling_dvdt_note`、`ceiling_dvdt_unit`、`ceiling_ps_bin_kt`、`ceiling_ps_start_g`、`ceiling_max_s`、`ceiling_abort_after_s`、`ceiling_dh_abort_m`、`ceiling_gamma_abort_deg`；
  - `crash_alt_m`（50 m）：S4 經 `_abort` 用到的高度下限。`_abort` 的另外兩個門檻 `nz_abort_g`、`cas_hard_cap_kt` 本來就在每個 run 的 settings 裡，這樣 S4 的每個門檻都記在 settings；
  - C3 加的：`ceiling_stop_order`、`ceiling_guard_fields`（六個欄位再加 "u"）、`ceiling_descriptive_g`、`ceiling_doublet_where`、`ceiling_nonfinite_guard`、`ceiling_stops`、`ceiling_descriptive`、`ceiling_ps_bins_rows`、`ceiling_csv60`。
- smoke 的 settings 共 72 鍵：共同的 14 鍵、`qsched_settings` 的 26 鍵、ceiling 的 33 鍵，其中 `ceiling_k_gamma` 重複一次。
- 其他實驗的 settings 一個鍵都沒加：settle smoke 的 settings 鍵和 D3a `settle-main` 紀錄的完全相同（測試）；fixed 與 qsched 的既有 run 由 §6 的前置比對逐鍵、連鍵的順序比。

### 3.5 summary.txt（`ceiling_summary_lines`，`:1632-1658`）

- 第 0 行是標題、日期、label；第 1 行是 qsched 起始段的說明（`qsched_settle_text`，和 D3a 相同）；第 2 行是 ceiling 的說明（`ceiling_text`，`:1569-1585`：γ 項、doublet、停止條件與優先序）；第 3 行是 a_eq note 的定義與 nz 的符號慣例；第 4 行空白；第 5 行是表頭；之後每格一行；最後是 `physics_summary_lines`。
- 每格那一行的欄位：高度、CAS、油門、時限、列數、停止原因、全部成立的條件、停止列的 CAS／t／q̄／Mach、S1 起點（CAS、t、q̄、Mach）、a_eq note、S2 停止、Ps 起點、起始段尾段的 \|nz − 1\|、max\|u\|、10 s 之後的 max\|h − h0\|／max\|γ\|、停止的說明。

### 3.6 smoke

- 用工具原本的 smoke 格：4,500 m、350 kt、油門 0.3；時限是 `SMOKE_CEILING_S`（理由見 §4 第 10 點）。
- 守門（`_smoke_guard_ceiling`，`:1237-1243`）：整段 q̄ 的最大值 ≤ 30 kPa，CAS 的最大值 ≤ 420 kt（和其他 smoke 一樣是 400 加 20 kt）；最大值是 NaN 也算不通過（單元測試釘住兩個邊界與 NaN）。其他 smoke 的守門只看終點；ceiling 一段飛得久，所以看整段。

## 4. C3 自己定下的細節（同 C0 §5.1）

介面與流程由派工和 `TASK-STATE.md:456-462` 決定。下面是 C3 實作時補的細節，一樣寫死，請使用者過目：

1. **非有限值守門**：
   - 欄位是 S1–S4 讀的量：`nz_g`、`h_m`、`cas_kt`、`gamma_deg`、`qbar_pa`、`tas_mps`，加上 u（`CEILING_GUARD_FIELDS`，`:247`）。bool 不算數字（`_is_finite`，`:514-515`）。
   - 需要它的原因：C0 的判定碰到 NaN 會漏。`abs(NaN) > 15` 是 False，所以 `s4_abort` 會放 NaN 過去；`max()` 也會跳過不在第一個的 NaN。
   - 它不是 C0 的停止條件。這種停止怎麼算，由 C4 的事前登記決定；settings 的 `ceiling_nonfinite_guard` 也這樣寫。
2. **優先序**是「非有限值 > S4 > S1 > S2 > S3」。守門放最前面，因為在非有限的列上，其他判定的結果沒有意義；其餘照 `TASK-STATE.md:461`。
3. **每一列都跑全部判定**，停下的那一列也是。這樣逐列判定的紀錄就等於 C0 掃描在同一段列上的結果，飛完可以逐位元比。
4. **重掃多比兩項**：除了 C0 的三個掃描，另外逐列找第一個非有限列和第一個 S4 列（`ceiling_rescan`，`:646-647`），用來核對停止列上成立的條件清單。
5. **錯誤處理**：重掃不一致或列數不符，就 raise `CeilingScanMismatch`（`:631-633`），run 失敗。CSV 在檢查之前就寫好，留作查證。
6. **Ps bin 讀哪些列**（`ceiling_ps_bins_end`，`:1105-1113`）：
   - 範圍是從 Ps 起點，到第一個「CAS 不是 [0, 1,000 kt] 內有限數」的列之前；`ps_bins_rows` 記下實際讀的範圍。
   - 原因：C0 的 `ps_bins` 用 CAS 的範圍定 bin 邊界（`:471-473`）。CAS 是 inf 時迴圈不會結束；第一列是 NaN 時 `math.floor` 會 raise。超過 1,000 kt 的有限值（S4 的 CAS 上限）也排除，因為 CAS 越大，bin 迴圈的次數也越多。
   - 守門遇到第一個非有限的 CAS 就停，S4 遇到第一個超過 1,000 kt 的就停，所以這種列只會是停止列；唯一的例外是有限的負 CAS，兩者都不會停在那裡，但校正空速不會是負的。沒有這種列時，讀的就是 Ps 起點之後的全部列，等於 `ps_bins(rows, p)`。
7. **S1 的描述用量**（`ceiling_nz_ref_dev`，`:1042-1078`；提案 §5，`docs/batch-d-d3-proposal-2026-10-11.md:161`）：
   - 定義：w(k)＝max\|nz − nz_ref\|，窗是 k − 35..k（和 Ps 起點的窗相同）；窗裡有 NaN 時 w(k) 是 NaN（`_nanmax`），只有停止列可能有。從 Ps 起點 p 起，對每個 g ∈ {0.05, 0.15}（`CEILING_DESCRIPTIVE_G`）記：
     - `first`：第一個 w(k) > g 的 k（k ≥ p，嚴格大於，是把起點定義的 ≤ 反過來）；
     - `first_upcross`：第一個 k > p 使 w(k − 1) ≤ g < w(k)，也就是從 ≤ g 第一次升過 g；
     - `at_ps_start_over`：w(p) > g；
     - `first` 與 `first_upcross` 都記那一列的 index、t、CAS、q̄、Mach，沒有時 None。另記 `at_ps_start_g`＝w(p)，依起點的定義 ≤ 0.15 g（起點是停止列、且那一列的 nz 是 NaN 時是 NaN：`ps_start_index` 的 `max()` 會跳過窗最後一列的 NaN）。
   - 從 Ps 起點起算，是因為從接上 γ 迴路到起點之前，每個窗依定義都 > 0.15 g。
   - **退化的情形**：w(p) 落在 (0.05, 0.15] 時，0.05 g 的 `first` 就是 Ps 起點本身，讀不出起振的資訊；這時 `at_ps_start_over` 是 True，`first_upcross` 才是「先降到 0.05 g 以下、再升過」的第一列。smoke 就是這樣：`at_ps_start_g` 0.149，0.05 g 的 `first` 是第 277 列（就是 Ps 起點），`first_upcross` 沒有出現（§5.4）。正式格也可能遇到：第 210 tick 接上 γ 項時 nz_ref 會跳 0.15·\|γ_end\|，D3a 500 kt 的 γ_end 約 −0.16°～−0.18°，約 0.025–0.027 g，再疊上起始段殘差 0.0049–0.0330 g，w(p) 可能超過 0.05 g。哪一個欄位當讀數，由 C4 的事前登記決定（§8）；csv60 有 `nz_g` 與 `ctl_nz_ref_g`，任何定義都能重算。
   - 它不是停止條件。
8. **路徑指標的最大值**遇到 NaN 就是 NaN（`_nanmax`，`:1036-1039`），理由同第 1 點。`u_clamp_ticks`、`slew_limited_ticks` 的算法和 `_qsched_settle_record` 相同。
9. **起始段的三個欄位**（`settle`、`settle_path`、`settle_gate_pass`）從前 210 列算，和 `settle` 實驗的同名欄位逐位元相同（測試用 repr 比，−0.0 與 0.0 分得開），C4 可以直接讀 ceiling 段的起始段。`settle_gate_pass` 只供參考，同 C0 §3；停在第 209 列（起始段的最後一列）時，210 列都飛了，但起始段算是停了，所以是 False，和 `_settle_qsched` 在第 209 tick `_abort` 時相同（測試）。
10. **smoke 的時限 60 s**（`SMOKE_CEILING_S`，`:245`），理由：
    - 派工要求至少 30 s；
    - 60 s 是 `CEILING_MAX_S` 的 10%；
    - 有 Ps 起點時（最早第 210 列），S2 第一次評估在第 809 列（13.5 s），60 s 內約有 47 次評估，也跨過 S4 的 10 s 門檻；
    - 照 §7 的比例，3,600 tick 的飛行約 0.2–0.4 s，飛完的處理約 0.2 s，smoke 仍是秒級。
    - 實際的 smoke 在 6.50 s 就停在 S1（§5.4），沒有用到上面這些。S2、S3 與 10 s 之後的 S4，由 §5.1 的合成與替身測試涵蓋。
11. **送出的指令**在 k < 210 時不加 0.0（§1 第 4 步），保住 −0.0，起始段的 CSV 才能逐位元組相同。

## 5. 測試與證據

### 5.1 `tests/test_batch_d_ceiling.py`（新檔，127 個測試）

- **收集時的守門**（`pytest_generate_tests`，`:54-59`）：用到 smoke fixture（會飛 plant）的測試，名稱必須以 `test_smoke_` 開頭，否則整個檔在收集時就失敗，什麼都不飛。所以 `-k "not smoke"` 一定排除所有步進 plant 的測試。不步進 plant 的有 118 個，步進的 9 個。
- **CLI 的拒絕**（`:74-120`，8 個）：
  - Windows 以外的正式 run（linux、darwin）；`--settle fixed`；沒帶 `--settle`；在 Windows 上帶 fixed；`--doublets 0.05`；`--doublets 0`（`:74-92`，7 個）。plant 的建構函式換成一呼叫就讓測試失敗的替身，所以什麼都沒飛。每一個都是結束碼 2，也都沒有輸出資料夾；
  - 一格一段（`:99-120`）：11 × 11＝121 格被拒（結束碼 2、沒有資料夾）；10 × 12＝120 格通過格數檢查，走到建 plant 設定那一步就被測試攔下。格點都在 1,000–2,000 m（每 100 m）、200–310 kt 之內，遠離所有 D3 與 ceiling 格點。
- **常數與純函式**（`:123-155`）：`IMPLEMENTED` 等於 `EXPERIMENTS`；`SMOKE_CEILING_S` 是 60（≥ 30）；優先序、守門欄位、描述用量的門檻；`QSCHED_CEILING` 仍是 `QSCHED_D3` 只換 k_gamma 0.15；`ceiling_settings` 的 25 個鍵（數值、清單與單位，含 `crash_alt_m` 50.0），和照 C0 文件另外寫出的值逐一用 repr 比（不是和工具的常數比），`qsched_ceiling` 和 `QSCHED_D3` 換 k_gamma 0.15 的結果比，鍵正好是那 33 個（其餘 7 個是說明文字）；smoke 守門在 30 kPa／420 kt 通過，30.001 kPa、420.1 kt、NaN 都不通過。
- **`CeilingMonitor` 用合成訊號測**（`:161-474`）。每一個案例都和 C0 的掃描在同一段列上逐位元比（`_check`，`:216-240`）；停止列和條件清單，也和測試自己用 C0 掃描推出的結果比（`_first_trips`，`:188-198`）：
  - 窗的邊界（`:243-254`）：S1 停在第 389 列；只有 389 列時不停；從第 233 列開始的振盪，窗照樣對齊第 210 列；
  - 要連續的窗（`:257-263`）：各窗依序高、高、低、高、高、高時，起點 390、停在 569；高、高、低、高、低、高、高時不停，停在第 649 列的 S3；
  - 同一列多個條件（`:266-289`）：第 809 列同時成立非有限、S4、S1、S2、S3，再依序拿掉前一兩個重驗；另驗 max_ticks 5,000 時 S3 不在那一列；
  - 沒有 Ps 起點（nz 1.2，`:292-296`）；
  - S2（`:299-311`）：第一次評估就停在第 809 列；加一個鼓包時起點變 265、S2 停在 864；加速度 0.02 m/s² 時 note 在 809，一直到 S3 才停；
  - 非有限值（`:314-326`，21 個）：六個欄位和 u，各試 NaN、inf、−inf，放在第 700 列；說明字串整串比；
  - 非有限值落在判定讀的列上（`:329-346`）：S1 窗的最後一列（第 749 列）nz 是 NaN 時，守門與 S1 同列成立（`s1_window_p2p` 的 max／min 跳過窗尾的 NaN，monitor 與 C0 掃描相同）；S2 評估列（第 809 列）TAS 是 NaN 時，那次 a_eq 是 NaN、不算 < 0.01，只停在守門，兩邊都記下 NaN 的 a_eq；
  - 晚出現的 Ps 起點之後每一次 S2 評估（`:349-357`）：起點 265、note 在 864，之後每 60 列一次直到 S3；
  - Ps 起點的等號（`:360-366`）：nz 0.15、nz_ref 0，差值正好等於門檻，起點是 210；大一個浮點數就沒有起點；
  - 24 個隨機種子（`:369-433`），停止原因涵蓋非有限、S4、S1、S2、S3 和不停；
  - 竄改過的紀錄（`:436-466`）：Ps 起點、S1 的 p2p（差一個 ulp）、S1 起點、S2 的 a_eq、note、S2 停止列、條件清單、reason、停止列、第一個 S4 列，每一種 `ceiling_mismatches` 都要報出來；停下之後再 push 要 raise；
  - `_same` 與 `ceiling_nonfinite` 的基本性質（`:469-474`）：−0.0 對 0.0、NaN、list 對 tuple、int 對 float；None 算非有限值。
- **描述用量**（`:480-546`）：
  - 手算（`:499-527`）：0.1 g 的偏差在第 300 列、0.2 g 在第 400 列時，0.05 g 與 0.15 g 的 `first` 與 `first_upcross` 分別是 300、400；起點本身的窗已經偏 0.1 g 時，0.05 g 的 `first` 是起點 210、`at_ps_start_over` 是 True、`first_upcross` 是 300；起點落在 nz 是 NaN 的列時（`ps_start_index` 真的會回傳這一列），`at_ps_start_g` 是 NaN；
  - 12 個隨機種子，和測試另外寫的暴力版（每個 k 都重算 w(k)，`:480-496`）用 repr 逐位元比（`:530-546`）。
- **替身飛行**（`:552-732`，不步進 plant）：把 `_build` 換成替身 Flight，`ceiling()` 照常跑：
  - 送出的指令（`:592-618`）：第 210 tick 之前是迴路自己的指令，−0.0 也保住；之後加上 doublet（−0.0001、0.0001、−0.0）。S3 停在第 1,199 列；16 個 S1 窗；S2 從第 809 列起每 60 列一次；gate 為 True；描述用量的兩筆都沒有超過；
  - 迴路吃的是上一列（`:621-637`）：送出的指令就是 `qsched_step` 配 `QSCHED_CEILING` 依序吃上一列的結果；
  - 停在起始段（`:640-649`）：第 99 列高度 40 m，停在 S4；各欄位走沒有 Ps 起點的 None 路徑；
  - 第 400 列 CAS 是 inf（`:652-659`）：停在非有限與 S4，`ps_bins_rows` 是 [210, 399]；
  - 重掃被竄改（`:662-669`）：raise `CeilingScanMismatch`，訊息是「Ps start: monitor 210, scan 211」，而且 CSV 已經寫好；
  - gate 在起始段的邊界（`:672-680`，2 個）：停在第 209 列時 False，停在第 210 列時由完整的 210 列決定（True）；
  - S1 與 S2 的點（`:683-710`）：S1 起點是第 210 列的 index、t、CAS、q̄、Mach，停止列的 7 個欄位；S2 的 note（0.02 m/s²，第 809 列）與 stop（等速，第 809 列）各是 index、t、CAS；Ps 起點的三個欄位；
  - 10 s 之後的路徑量（`:713-732`）：10 s 之前高度偏 100 m、γ 0.9°，之後偏 20 m、0.3°，`h_dev_abs_max_after_m` 與 `gamma_abs_max_after_deg` 正好是 20.0 與 0.3；`nz_ref_dev_abs_max_from_ps_g` 等於測試從紀錄另算的值（約 0.02 g）；`dh_m`、`h_end_m`、u 的三項、q̄ 與 CAS 的最大值。
- **`compare_rerun.py`**（`:738-888`，33 個）：用合成的 run 資料夾驗，照 C0 對 `compare_pull.py` 的先例（`tests/test_batch_d_qsched.py:698-812`）。
  - 相同時是 `problems: none`：manifest 的工具雜湊、out、時間、head、argv 的 --out 值、summary 第 0 行的日期不同也一樣；兩邊同一欄都是 NaN 算相同；參考多一對 `--settle fixed`、新 run 沒有 `--settle` 時照 `ARGV_EXCEPTION` 算相同；
  - 下列 31 種差異，每一種都要報出來：欄位差一個 ulp；−0.0 對 0.0；NaN 對數字；鍵的順序；多一個鍵；缺段、多段、重複段、段的順序；results.json 的位元組（值相同）；csv 內容；csv60 少一個檔；csv60 只在一邊；資料夾裡多一個檔；summary 某一行、CRLF 對 LF、行數、第 0 行日期以外的差異；settings 的值、−0.0、多一個鍵、鍵的順序、模組雜湊；manifest 的欄位、巢狀欄位、cwd、欄位變成 null；status 不是 complete；`git.dirty_repo` 不是 False；`outputs` 和磁碟上的檔不符；argv 不同；
  - 缺 summary.txt 時結束碼 2。
- **`c0_identity.py`**（`:894-1047`，28 個）：用合成的原始碼驗（只 parse，不執行）。載入腳本時暫時關掉 bytecode 寫入（`sys.dont_write_bytecode`），證據資料夾不會留下 `__pycache__`。照 C3 的方式改（新 docstring、`IMPLEMENTED`、help 文字、`main` 的 ceiling 分支、只加新名字）時沒有問題；下列 27 種改法，每一種都要報出來：改 C0 的 def、class；C0 那一行加註解；刪掉 C0 的敘述；C0 敘述換順序；重新 def、重新賦值 C0 的名字（含 #n 鍵）；import 綁 C0 的名字；對 C0 物件的屬性賦值；增量賦值；表達式敘述；C3 自己重複綁一個名字；載入時呼叫（值、預設值、decorator、class body）；class body 裡的其他敘述；新 def 裡的 `global`；新 def 或 method 對模組層物件的屬性或項目賦值；`build_arg_parser` 改了 help 以外的地方；`main` 的 global 名單（含寫在 ceiling 分支裡的）；`main` 其他分支的 print 與 settings；`ceiling_exp` 出現在部分求值去不掉的地方。
- **350 kt smoke**（`:1053-1255`，共 9 個，名稱都是 `test_smoke_*`）。fixture 跑 ceiling、settle 各一次，再各加 `--perturb-elevator 1e-6` 跑一次，都是 `--settle qsched --smoke`：
  - 紀錄（`:1111-1152`）：settings 的鍵正好是共同鍵、`qsched_settings` 的鍵與 ceiling 的 33 鍵，`qsched_settings` 與 `ceiling_settings(60)` 的值原樣；results 與 `path` 的鍵、`nz_ref_dev` 與 S1 起點的鍵；`csv60` 的雜湊等於 manifest `outputs` 記的；summary 的第 0–2 行與第 6 行；10 Hz CSV 等於 60 Hz CSV 每 6 行取一行；
  - 起始段（`:1155-1163`）：`settle`、`settle_path` 用 repr 逐位元比，gate 和 settle smoke 的相同；settle smoke 的 settings 鍵等於 D3a `settle-main` 紀錄的；
  - 60 Hz CSV 的前 211 行逐位元組等於 settle smoke 的（主 run 與 1e-6，`:1166-1170`）；擾動只動第 0 tick（`:1173-1176`）；
  - 控制律重放（`:1179-1229`）：測試裡照定義另寫一份控制律，含 C0 §5.1 第 9 點的浮點順序、γ 項、doublet、第 0 tick 的擾動。它只吃 60 Hz CSV，重算每個 tick 的 n̄z、ki、nz_ref、u、迴路指令和送出的 elevator，用 repr 逐位元比（主 run 與 1e-6）；
  - 紀錄和 C0 掃描在 CSV 上算出的結果相同，描述用量也和暴力版相同（`:1232-1255`，主 run 與 1e-6）。

### 5.2 既有測試的三處修改

| 位置 | 原本 | 改成 | 理由 |
|---|---|---|---|
| `tests/test_batch_d_highq.py:56-61` | `test_later_experiments_scaffolded`：ceiling 回「scaffolded for later」 | `test_no_experiment_left_scaffolded`：`IMPLEMENTED == EXPERIMENTS`；ceiling 不帶 `--settle`（預設 fixed）會被拒，結束碼 2，沒有資料夾 | ceiling 有了 runner。`TASK-STATE.md:384` 同意照 `c1f48ae` 的先例改這裡 |
| `tests/test_batch_d_qsched.py:372-374` | ceiling 帶 `--settle qsched` 仍回 scaffold | ceiling 帶 `--settle fixed` 被拒，結束碼 2，沒有資料夾 | 這也是「ceiling 仍是 scaffold」的斷言（`TASK-STATE.md:459`）。改成帶 qsched 會真的飛 smoke，所以改測 fixed 被拒 |
| `tests/test_batch_d_qsched.py:554` | `"ceiling" not in bd.IMPLEMENTED` | `"ceiling" in bd.IMPLEMENTED` | 同上。這個測試的其他斷言（C0 的常數）一個都沒改 |

- 兩個檔的其他內容一字未改（§5.4 的 `git diff --stat`）。`tests/test_batch_d_highq.py:3` 的模組 docstring 仍寫著「the experiment scaffolded for later」，這是舊的敘述，但不在允許修改的行內，所以留著，等之後有允許修改的機會再改。

### 5.3 C0 不變的證明（`runs/batch-d-ceiling-2026-10-12-windows/c0_identity.py`）

- 方法：只讀原始碼，不 import 也不執行工具。
  - 讀 C0 的工具（`git show 0f6a733:tools/batch_d_highq.py`），先核對它的 sha256 是 `9e43235f…`；
  - 用 ast 解析 C0 版與工作樹版。每個頂層敘述依它綁定的名字當鍵（`def:`、`class:`、`assign:`、`import:`、`if:`、`docstring` 等，重複的鍵加 #2），兩版依鍵配對；
  - 檢查 1：每個鍵比兩個 sha256，原始碼片段（含 decorator）與整段的實體行（行尾的註解也算）。只准改 `docstring`、`assign:IMPLEMENTED`、`def:build_arg_parser`、`def:main`，其他鍵改了或不見了就是問題；
  - 檢查 2：C0 的敘述照 C0 的順序出現；
  - 檢查 3：新增的敘述不能在模組載入時碰到 C0 的任何東西。(a) 只能是 def、class，或目標全是單純名字的賦值；(b) 不能綁 C0 綁過的名字、不能是 C0 鍵加 #n、新增的敘述之間也不能重複綁同一個名字；(c) 載入時會求值的部分（賦值的值與型別註記、def 的 decorator、預設值與型別註記、class 的 decorator、base、keyword 與 body）不能有呼叫、`:=`、await、yield，class body 只能有 docstring、def 和對單純名字的賦值；(d) 新增的 def（含 method 和巢狀 def）不能宣告 `global`／`nonlocal`，也不能對不是自己綁定的名字（模組層的物件）的屬性或項目賦值；
  - 檢查 4：`build_arg_parser` 把每個 `help=` 的值換成同一個佔位符之後比 AST，必須和 C0 相同，也就是只改了 help 文字；
  - 檢查 5：`main` (a) 任何地方宣告的 `global` 名單和 C0 的 `main` 相同；(b) 在 `ceiling_exp` 為 False 下做部分求值：拿掉對 `ceiling_exp`、`max_s` 的賦值，`if ceiling_exp …:`（測試是 `ceiling_exp` 或以它開頭的 `and`）換成它的 else 分支（elif 鏈也是），拿掉 `or ceiling_exp` 與 `and not ceiling_exp` 這兩種運算元。結果必須不再提到這兩個名字，而且 AST 和 C0 的 `main` 相同；
  - 沒有涵蓋的：新增函式被呼叫時做什麼（呼叫 C0 的函式或任何物件的方法，例如 list 的 append，不判斷），以及 `main` 的 ceiling 分支本身做什麼。這兩項靠審查，以及前置比對對既有實驗的重跑。
- 結果（工作樹工具的 sha256 `6294209cba9f1c376d25582c3e4e05dac702d00eaa0cd439585cacddcb1d34c5`，結束碼 0）：
  - C0 有 116 個頂層敘述，工作樹 139 個；相同 112、改了 4、新增 23、移除 0；
  - 改了的 4 個：`docstring`、`assign:IMPLEMENTED`、`def:build_arg_parser`、`def:main`；
  - 新增的 23 個：`SMOKE_CEILING_S`、`CEILING_STOP_ORDER`、`CEILING_GUARD_FIELDS`、`CEILING_DESCRIPTIVE_G`、`_is_finite`、`ceiling_nonfinite`、`_same`、`CeilingMonitor`、`CeilingScanMismatch`、`ceiling_rescan`、`ceiling_mismatches`、`_ceiling_point`、`_nanmax`、`ceiling_nz_ref_dev`、`ceiling_path_metrics`、`ceiling_ps_bins_end`、`ceiling`、`_smoke_guard_ceiling`、`CEILING_DOUBLET_WHERE`、`CEILING_NONFINITE_GUARD`、`ceiling_text`、`ceiling_settings`、`ceiling_summary_lines`；
  - 檢查 2：True；檢查 3：23 個新增敘述綁 23 個新名字，和 C0 綁的 128 個名字沒有重疊，ok；檢查 4：遮掉 help 之後和 C0 相同；檢查 5：global 名單兩邊都是 `PERTURB_ELEVATOR`、`SETTLE_MODE`，部分求值後和 C0 相同；`problems: none`。
  - C0 的每個常數與函式都是「相同」，例如 `qsched_step`、`_settle_qsched`、`write_settle_csv`、`ceiling_doublet`、`s1_window_p2p`、`s1_oscillation`、`a_eq`、`s2_thrust_limit`、`ps_start_index`、`ps_bins`、`s4_abort`、`not_yet`。
- 補充：`not_yet` 沒改。`IMPLEMENTED` 等於 `EXPERIMENTS` 之後，它不會再被呼叫到，因為 argparse 的 choices 已經限定了實驗名。
- 這個腳本的每條規則都有合成原始碼的測試（§5.1）。前置比對開始前會再跑一次，輸出存進 `precheck-c0_identity.txt`（§6.3）。

### 5.4 這次跑過的驗證（2026-10-12，Windows 桌機，`.venv`）

| 項目 | 怎麼跑 | 結果 |
|---|---|---|
| 新測試檔中不步進 plant 的部分 | `pytest tests/test_batch_d_ceiling.py -k "not smoke"`，也經 `safe_run` | 118 passed、9 deselected；wall 3.9 s，peak 0.53 GB，verdict ok |
| 新測試檔整檔 | 經 `safe_run --mem-gb 4 --timeout 1800` | 127 passed；wall 4.5 s，peak 0.53 GB，verdict ok；跑完證據資料夾仍只有三支腳本 |
| `tests/test_batch_d_qsched.py` | 同上 | 70 passed；wall 3.5 s，peak 0.53 GB |
| `tests/test_batch_d_highq.py` | 同上 | 32 passed；wall 1.1 s，peak 0.52 GB |
| `tests/test_measurement_tools.py` | 同上 | 112 passed；wall 5.7 s，peak 0.57 GB |
| `tests/test_host_physics_replay.py` | 同上 | 21 passed；wall 1.4 s，peak 0.58 GB |
| `c0_identity.py` | `-I -B` | 結束碼 0（§5.3） |
| CLI smoke | `--experiment ceiling --settle qsched --smoke`，經 `safe_run`，輸出在 session scratchpad（不在 repo） | 見下 |
| `ceiling_precheck_run.sh` | 只跑 `bash -n`，不執行 | 結束碼 0 |
| `compare_rerun.py` | D3a `settle-main` 比自己；再比 `settle-perturb-elev-1e-12` | 前者 `problems: none`，結束碼 0；後者 `problems: 300`（results.json 258、csv/ 20、csv60/ 20、other files 0、summary.txt 0、run_manifest.json 2：settings 的 `perturb_elevator` 與 argv），結束碼 1。每一類差異都報得出來，由 §5.1 的合成測試證明，不靠這一組 |
| `git diff --numstat` 與 `git status --porcelain` | 工作樹對 HEAD `dcbaec1` | C3 改的 tracked 檔：`tools/batch_d_highq.py`（+514／−19）、`tests/test_batch_d_highq.py`（+5／−5）、`tests/test_batch_d_qsched.py`（+4／−4）；untracked：本文件、`tests/test_batch_d_ceiling.py`、`runs/batch-d-ceiling-2026-10-12-windows/`。另有 `TASK-STATE.md` 從 `:456` 起的 41 行新增，是主對話寫的，不是 C3 改的 |
| 凍結檔與不准改的工具 | `git diff --stat 0f6a733 HEAD -- <§6.3 的清單>`、`git diff --stat HEAD -- <同>`、`git status --porcelain -- <同>` | 三者都沒有輸出 |
| 紀錄資料夾 | `git status --porcelain --` D1、D1 1e-12、D4、D2、D3a、D3b 的資料夾與 `runs/d3-design-2026-10-11/` | 沒有輸出；`docs/` 只多了本文件 |
| `compare_pull.py` 讀 D3b | D3b `envelope-main`、`overg-main` 各比自己 | 都是 `problems: none`，結束碼 0 |
| 合成量測（§7） | scratchpad 的 `bench_ceiling.py`，36,000 列合成資料、不步進 plant，經 `safe_run` | 停在 S3、重掃比對沒有不一致；wall 4.4 s，peak 0.75 GB，verdict ok |

CLI smoke（4,500 m／350 kt／油門 0.3）的結果：

- 印出：`[4500 m 350 kt th 0.3] ceiling: S1 (S1) on row 389, t 6.50 s, CAS 349.2 kt, qbar 18.9 kPa, M 0.683; S1 onset 349.9 kt, Ps start 277`。
- summary 那一格：`4500 | 350 | 0.30 | 60 | 390 | S1 | S1 | 349.2 | 6.50 | 18.9 | 0.683 | 349.9 (3.52 s, 19.0 kPa, M 0.685) | - | - | 349.9 (4.63 s) | 0.1653 | 0.1347 | - / - | peak-to-peak >= 0.05 g in 3 consecutive 1 s windows from row 210`。
- 60 Hz CSV 391 行（表頭加 390 列），215,732 bytes；10 Hz CSV 66 行，27,204 bytes。兩個 CSV 和這一輪修改前那次 smoke 的逐位元組相同（`cmp`）；results.json 只有 `nz_ref_dev` 不同，差在這一輪加的欄位，兩版都有的讀數相同。
- manifest 的 status 是 complete，`wall_clock_s` 0.046 s，settings 72 鍵；`safe_run` 的 wall 0.5 s，peak 0.52 GB，verdict ok。
- S1 三窗的 p2p 是 0.219、0.087、0.141 g，起點第 210 列（3.52 s）；Ps 起點第 277 列；Ps bin 1 個（340–350 kt）；描述用量：`at_ps_start_g` 0.149，0.05 g 的 `first` 是第 277 列、`at_ps_start_over` True、`first_upcross` 沒有，0.15 g 都沒有；q̄ 最大 19.05 kPa、CAS 最大 350.8 kt，都在 smoke 守門內。
- 停在 S1 的原因：350 kt smoke 的起始段本來就不收斂，殘差 0.1653 g，超過 0.15 g（`TASK-STATE.md:417` 記過同一個值），接上 γ 迴路時 nz 還在擺。這是 smoke 格的性質，不是 ceiling 格點的結果。
- 所以 smoke 只走到 S1、Ps 起點與 Ps bin、描述用量、紀錄、CSV 與重放。S2、S3、10 s 之後的 S4、長段的 `ps_bins`，以及長段在真 plant 上的 wall time 與峰值記憶體，都由 §5.1 的合成與替身測試和 §7 的估計涵蓋，還沒在真 plant 上量過。

## 6. 前置比對（C3 commit 之後、C4 之前）

目的：證明 C3 的工具飛既有實驗時，每一個輸出都和 C0 的工具相同。做法照提案 §4.3，和 C0 → C1 之間的前置比對相同（`docs/batch-d-d3-c0-2026-10-11.md:200`）。

### 6.1 重跑哪些（14 個，一次一個）

`D` 是 `runs/batch-d-ceiling-2026-10-12-windows`。D1、D4、D2、D3a、D3b 的資料夾依序是 `runs/batch-d-open-loop-2026-10-09-windows`、`runs/batch-d-boundary-2026-10-10-windows/main`、`runs/batch-d-envelope-overg-2026-10-10-windows`、`runs/batch-d-d3a-settle-2026-10-11-windows`、`runs/batch-d-d3b-envelope-overg-2026-10-11-windows`。

| # | 名稱 | argv 取自 | `compare_rerun.py` 的參考 | 另跑的既有腳本 |
|---|---|---|---|---|
| 1 | open-loop-d1grid | D1 紀錄 | D3a 資料夾的 `precheck-open-loop-d1grid`（C0 前置比對的輸出） | `compare_open_loop.py`，對 D1 紀錄 |
| 2 | open-loop-d4grid | D4 紀錄 | `precheck-open-loop-d4grid`（同上） | `compare_open_loop.py`，對 D4 紀錄 |
| 3 | open-loop-d1grid-perturb-elev-1e-12 | D1 的 1e-12 對照（`runs/batch-d-open-loop-2026-10-09-windows-perturb-elev-1e-12`） | `precheck-open-loop-d1grid-perturb-elev-1e-12`（同上） | `compare_open_loop.py`，對該紀錄 |
| 4 | d2-envelope-main | D2 `envelope-main` | `precheck-envelope-main`（同上） | `compare_pull.py`，對 D2 紀錄 |
| 5 | d2-overg-main | D2 `overg-main` | `precheck-overg-main`（同上） | `compare_pull.py`，對 D2 紀錄 |
| 6–8 | d3a-settle-{main, perturb-elev-1e-12, perturb-elev-1e-6} | D3a 的三個 run | 紀錄本身 | 無 |
| 9–14 | d3b-{envelope, overg}-{main, perturb-elev-1e-12, perturb-elev-1e-6} | D3b 的六個 run | 紀錄本身 | `compare_pull.py`，對紀錄 |

- 1–5 走 fixed 起始段（C0 前置比對的那五個），6–14 走 qsched（D3a、D3b 的全部 run），照 `TASK-STATE.md:462`。
- argv：每個 run 用它紀錄的 `run_manifest.json` 裡的 argv，只把唯一的 `--out` 換成 `D/precheck-<名稱>`。
- 參考怎麼選：
  - 1–5 的參考是 C0 前置比對的輸出（10-11 06:27，HEAD `4ffc570`，工具 `9e43235f…`，`dirty_repo` False），不是 D1／D4／D2 的紀錄。原因是 D1、D4 的紀錄由 D2 重構前的工具產生，results 沒有 `settle`，settings 也少一個鍵（實查：D1 紀錄 20 鍵、C0 前置比對 21 鍵），`compare_rerun.py` 的全欄比對不適用；D2 的紀錄則已由 C0 前置比對以 `compare_pull.py` 證明和 C0 的輸出相同。既有的 `compare_open_loop.py`、`compare_pull.py` 仍然對原紀錄跑，兩段比對接成一條鏈。
  - 這五個的 argv 和參考的 argv 差一個 `--settle fixed`：C0 前置比對明確加了它，紀錄沒有。核對過：五個都只差這一項，6–14 的 argv 和參考完全相同。`compare_rerun.py` 會比 argv（遮掉 --out 的值），這一項是寫明的唯一例外（`ARGV_EXCEPTION`）；fixed 是預設值，這次重跑順便驗到預設值仍是 fixed。
  - 6–14 的參考就是紀錄本身，由同一個 C0 工具產生。14 個參考的 `git.dirty_repo` 都是 False（實查）。
  - `compare_pull.py` 也對 D3b 跑（C0 時還沒有 D3b）。先確認過它讀得了 D3b 的紀錄：`envelope-main`、`overg-main` 各和自己比，都是 `problems: none`。

### 6.2 `compare_rerun.py` 比什麼

- `results.json`：位元組（sha256）相同；解析後再逐段、逐欄比。浮點完全相等（NaN 等於 NaN，−0.0 不等於 0.0）；每個 dict 的鍵相同、順序也相同；段名不重複、不缺、不多、順序相同；overg 的格與它的每一段都比。
- `csv/` 與 `csv60/`：兩邊都有或都沒有；檔名相同；每個檔的 sha256 相同。
- 其他檔：run 資料夾只能有 results.json、run_manifest.json、summary.txt、`csv/`、`csv60/`；任何一邊多出別的檔都報出來。
- `summary.txt`：行數相同，每一行連行尾逐位元組相同；只遮第 0 行的日期。
- `run_manifest.json`：
  - 兩邊的 status 都是 complete，`git.dirty_repo` 都是 False；
  - `settings` 逐鍵比，鍵的順序也比，沒有例外；
  - `outputs`：每一邊都正好列出磁碟上除了 run_manifest.json 以外的每個檔，bytes 與 sha256 和磁碟上的相同；兩邊的路徑相同、順序相同（檔案本身在上面比過）；
  - argv 遮掉 --out 的值之後相同，只容許 `ARGV_EXCEPTION`（§6.1）；
  - 其他頂層欄位全部比（頂層鍵的順序、巢狀 dict 的鍵與順序也比），包括 `cwd`、`python_executable`（同一台機器、同一個 repo 與 `.venv`，14 個參考都相同）、`versions`、`physics`、`aircraft_model`、`shared_module_sha256`；只有 `MANIFEST_NOT_COMPARED` 列的不比，每個都附理由（`compare_rerun.py:50-60`）：工具雜湊、out、git（head 由包裝腳本比，dirty_repo 上面比過）、三個時間欄位，以及上面另外比過的 argv、outputs、settings、status。
- 輸出：問題依類別分組（results.json、csv/、csv60/、other files、summary.txt、run_manifest.json），每類印前 40 個，全部計數。結束碼 0 是相同，1 是有差異，2 是缺檔。
- 它自己的驗證：每一項檢查都有合成資料夾的測試證明會報錯（§5.1，31 種）；拿既有紀錄比自己是 `problems: none`（§5.4）。

### 6.3 `ceiling_precheck_run.sh`（只做了 `bash -n`，沒有執行）

- 用法：`rtk proxy bash runs/batch-d-ceiling-2026-10-12-windows/ceiling_precheck_run.sh <C3 commit 的 40 字元雜湊>`。整支約 1.5–3 分鐘，超過 Bash tool 預設的 120 s：要給 timeout 600000 ms，或用 run_in_background。中途被砍會留下 status 為 running 的輸出資料夾，下一次會因為資料夾已存在而停下。
- 迴圈開始前只做一次（`:124-150`）：
  - C3 是一個 commit；C0（`0f6a733`）是 C3 的祖先；
  - 凍結檔（`docs/freeze-manifest-2026-10-09.md:62` 的清單）、`tools/batch_a_longitudinal.py`、`tools/batch_b_handling.py`、`tools/batch_c_lowspeed.py`、`compare_open_loop.py`、`compare_pull.py` 在 C3 裡和 C0 相同（`git diff --stat 0f6a733 C3`，沒有輸出）。現況已核對：`0f6a733` 到 HEAD 之間這些檔都沒變；
  - 這支腳本、`compare_rerun.py`、`c0_identity.py` 都在 C3 commit 裡，工作樹的 sha256 等於 C3 的版本。runs/ 底下的 untracked 檔會被乾淨檢查放過，所以要另外釘住；
  - 四支比對腳本（`compare_rerun.py`、`c0_identity.py`、`compare_open_loop.py`、`compare_pull.py`）的 sha256 寫進 log；
  - 跑 `c0_identity.py`，結果存進 `D/precheck-c0_identity.txt`，必須結束碼 0。
- 每個 run 之前檢查（`precheck`，`:94-122`）：
  - HEAD 是 C3 commit；
  - 現在不在官網監看排程的前後 5 分鐘內：10/11–10/31 與 11/02–11/05 是 12:10、20:10，11/01 是 09:10、12:10、15:10、18:10、22:10（`TASK-STATE.md:83`）；不在這個範圍內的日期直接失敗；
  - 沒有改過的 tracked 檔，也沒有 `runs/` 以外的 untracked 檔；`git status` 本身失敗也算失敗；
  - 工作樹工具的 sha256 等於 C3 的版本。
- 每個 run 之前另外檢查（`:158-165`）：輸出資料夾還不存在；紀錄的 manifest 與參考的 results.json 都在；從紀錄的 argv 換出的 `--out` 正好是 `D/precheck-<名稱>`。
- 重跑：`safe_run --mem-gb 4 --timeout 1800 --label precheck-<名稱>`，stdin 接 `/dev/null`，輸出去掉行尾的 CR 後寫進 `D/precheck-run-log.txt`。
- 每個 run 之後：
  - 結束碼 0；
  - 新 manifest 的 status 是 complete、`tool_sha256` 是 C3 的工具、`git.head` 是 C3、`git.dirty_repo` 是 False；
  - `compare_rerun.py` 的結果寫進 `D/precheck-<名稱>.txt`，結束碼 0；
  - 適用的既有腳本，結果寫進 `D/precheck-<名稱>-compare_open_loop.txt` 或 `-compare_pull.txt`，結束碼 0。
- 任何一項失敗就停：結束碼 2 是用法錯，3 是事前檢查，4 是 run、manifest 或比對。停下的腳本會留下輸出資料夾，重跑前要先刪掉。
- 證據（log、14 個輸出資料夾、比對結果）隨 C4 的 commit 進 repo，和 C0 的證據隨 C1 進 repo 相同；CSV 照舊被 `.gitignore:20` 排除。
- **執行前要先處理**：
  - C3 寫完時，工作樹有改過的 tracked 檔（`TASK-STATE.md` 從 `:456` 起的新增，主對話寫的），C3 的檔案也還沒 commit。兩者都會讓乾淨檢查失敗，所以要先一起 commit。本文件引用的 `TASK-STATE.md:456-462` 就在這段新增裡；commit 前如果在這幾行之上改了 TASK-STATE，行號要跟著更新。
  - 官網監看只把結果附加到 tracked 的 `runs/site-watch-2026-10-05/watch.log`（`runs/site-watch-2026-10-05/site_watch.py:46`），不會自己 commit。C3 commit 之後、前置比對跑完之前只要有一次監看觸發，工作樹就變髒，腳本會停在結束碼 3；這時把 watch.log commit 掉，HEAD 又不再是 C3。所以要挑兩次監看之間跑完（例如 12:15 之後到 20:05 之前），或在 C3 之後先處理好 watch.log 再定 C3。腳本照定案只接受 HEAD 等於 C3。

### 6.4 預估時間

- 照紀錄，14 個 run 的 `safe_run` wall 加起來約 43 s，peak 都是 0.52 GB：
  - C0 前置比對的五個：2.9、6.0、2.9、0.7、3.1 s（`runs/batch-d-d3a-settle-2026-10-11-windows/precheck-run-log.txt:80`、`:231`、`:316`、`:356`、`:399`）；
  - D3a 的三個：1.2、1.1、1.1 s（同資料夾 `run-log.txt:59`、`:120`、`:181`）；
  - D3b 的六個：0.9、0.8、0.8、7.1、7.1、6.9 s（`runs/batch-d-d3b-envelope-overg-2026-10-11-windows/run-log.txt:53`、`:108`、`:163`、`:222`、`:281`、`:340`）。
- 加上比對與 `c0_identity.py`，整支約 1.5–3 分鐘。

## 7. 估計：時間、記憶體、CSV 大小（對照 4 GB／1,800 s）

一段最長 600 s，也就是 36,000 tick。

- **smoke 量到的每 tick 時間**：這次的 CLI smoke 390 tick，`wall_clock_s` 0.046 s，平均 118 µs／tick。這個數字不能直接外推：一段只有 390 tick，固定成本（建 plant、ic 校正、寫 CSV、重掃）佔了大半。拿它乘 36,000 是 4.2 s，等於把固定成本多算了約 90 次，所以只當上限的參考。
- **plant 與迴路的每 tick 時間**，改用同一個工具、同一台桌機上的紀錄（含每段的 ic 校正；tick 數由 10 Hz CSV 的列數乘 6 推得，到 6 的倍數）：
  - C0 前置比對 `precheck-open-loop-d1grid`：30.7 µs（54 段、約 70,300 tick、2.156 s）；
  - `precheck-open-loop-d4grid`：31.7 µs（120 段、約 157,350 tick、4.994 s）；
  - `precheck-open-loop-d1grid-perturb-elev-1e-12`：31.3 µs（54 段、約 70,760 tick、2.213 s）；
  - 短段的紀錄高很多，因為 ic 佔了大半：D3b `overg-main` 64.7 µs（192 段、74,880 tick、4.847 s）、`envelope-main` 77.8 µs（12 段、4,680 tick）、D3a `settle-main` 124.8 µs（20 段，每段 210 tick）。
  - 前三個是 open_loop 的固定桿段（起始段 2 s 加 20 s）；ceiling 每 tick 另外多做的事在下一項。
- **ceiling 自己加的成本**：用 36,000 列的合成資料量測（scratchpad 的 `bench_ceiling.py`，不步進 plant；這一輪用目前的工具經 `safe_run` 重跑：wall 4.4 s，peak 0.75 GB，verdict ok）。合成資料一路加速到 S3，S1 窗 596 個、S2 評估 587 次、Ps bin 23 個，重掃比對沒有不一致：
  - `qsched_step`、控制器紀錄與 `CeilingMonitor.push`：0.88 s（24.5 µs／列），其中 monitor 佔 0.70 s（19.6 µs／列）；
  - 飛完的重掃與比對：0.66 s；`ps_bins`、描述用量、路徑指標：0.42 s。這組資料的 w(k) 從不超過 0.05 g，描述用量要掃到最後一列才知道沒有 `first_upcross`，是最壞情形（描述用量單獨量是 0.049 s）；
  - 寫 60 Hz CSV：0.88 s。合成資料每列 458 bytes，實際 smoke 每行 552 bytes，照比例約 1.06 s；
  - 記憶體（tracemalloc）：36,000 列 plant 列 66.8 MB，加上控制器紀錄與 monitor 是 85.6 MB，峰值 89.4 MB。process 的峰值 0.75 GB（含 import 工具與 tracemalloc 本身的負擔）。
- **一段 600 s**：
  - 時間：飛行 36,000 ×（31 + 24.5）µs ≈ 2.0 s，飛完約 0.66 + 0.42 + 1.06 ≈ 2.1 s，合計約 4 s。若改用短段紀錄的 65–78 µs 當 plant 的每 tick 時間（保守），飛行是 3.2–3.7 s，合計約 5–6 s。
  - 記憶體：既有 plant run 的峰值都是 0.52 GB（§6.4），一段 600 s 的列與紀錄約 0.09 GB（上一項，tracemalloc），合成量測的 process 峰值 0.75 GB 可當保守的上限，估約 0.8 GB 以內。每段的列在 `ceiling()` 回傳後就釋放（results 不留列），所以多段的峰值不會累加；D3b `overg-main` 一個 process 飛了 192 段，peak 仍是 0.52 GB。
- **一個 run**：
  - 4 個高度 × 6 個 CAS（500、600、650、700、750、800 kt）的 24 格，約 1.6–2.4 分鐘；
  - 120 格（格數上限）全部飛滿 600 s，約 8–12 分鐘；
  - 都在 `safe_run` 的 1,800 s 與 4 GB 之內。C4 第一個正式 run 的 `safe_run` 行（wall、peak）可以回填這裡。
- **CSV**：
  - 一段 600 s：60 Hz 36,001 行 × 約 552 bytes ≈ 19.9 MB；10 Hz 6,001 行 × 約 412 bytes ≈ 2.5 MB；合計約 22 MB；
  - 24 格約 0.54 GB。若 C4 照 D3a、D3b 跑主 run 加兩個擾動 run，三個 run 約 1.6 GB；
  - CSV 不進 git（`.gitignore:20`）。results.json 每段約數十 KB（每秒一筆 S1 p2p 與 S2 a_eq）。
- **逐列判定與每列重掃的比較**：一次整段重掃（36,000 列）是 0.66 s。如果每一列都呼叫 C0 的整段掃描，一段的總成本約 Σ 0.66·i/n ≈ 0.66 × n/2 ≈ 11,900 s（約 3.3 小時），超過 1,800 s；逐列判定只要 0.70 s。

## 8. 不在 C3 的事、交給 C4 的事

- 不在 C3：commit、push、前置比對（§6），以及 C4 的事前登記（README、`analyze.py`、格點與擾動、各種停止怎麼算、包裝腳本）。
- 沒有改：
  - C0 的任何常數或函式（§5.3）；
  - 凍結檔（`docs/freeze-manifest-2026-10-09.md:62` 的清單，含 `arena/`）；
  - `tools/batch_a_longitudinal.py`、`tools/batch_b_handling.py`、`tools/batch_c_lowspeed.py`、`tools/probe_plant.py`、`tools/energy_probe.py`、`tools/diagnose_speed_ceiling.py`；
  - D1、D4、D2、D3a、D3b 的紀錄資料夾（含 `compare_open_loop.py`、`compare_pull.py`）與 `runs/d3-design-2026-10-11/`；
  - `docs/` 的既有文件與 `TASK-STATE.md`。
- 沒有跑 HOST、`mock_host`、player，或任何綁 UDP 的程式；沒有碰 V3 與部署權重；沒有做 mutation／fuzz（§5.1 對 `compare_rerun.py`、`c0_identity.py` 的測試改的是它們的輸入資料，不是程式碼）。
- 交給 C4 的提醒：
  - `--experiment ceiling` 沒給格點時用 27 格的預設（§3.1），要明確給 `--altitudes-m` 與 `--cas-kt`；
  - 非有限值停止與 S4 停止怎麼算，要寫進事前登記，工具只負責記錄；
  - S1 的窗從第 210 tick 起對齊（C0 §5.1 第 3 點），起始段結束時殘留的擺動會落在最初幾窗。smoke 就是這樣停在 S1（殘差 0.165 g）；D3a 的 500 kt 格殘差最大 0.0330 g（`TASK-STATE.md:423`）。事前登記可以考慮最初幾窗觸發的 S1 要怎麼讀；C3 沒有改任何判準；
  - S1 的描述用量：w(p) > 0.05 g 時，0.05 g 的 `first` 就是 Ps 起點本身（§4 第 7 點）。事前登記要寫明讀哪一個：例如 `at_ps_start_over` 為 True 時讀 `first_upcross`，或記為「未定」；
  - 逐位元重算要用同一個 `.venv`（Python 3.10.20），原因不只 C0 §5.1 第 9 點的 `pow`：Python 3.12 起 `sum()` 對浮點改用補償加總。實測 `sum([0.1]*10)` 在 3.10.20 是 0.9999999999999999，在 3.12.13 是 1.0（本機兩個直譯器）。`s1_window_p2p`（`:404`）與 `batch_a.window_stats`（`tools/batch_a_longitudinal.py:244-262`，`a_eq` 與 `ps_bins` 都用它）都用 `sum()`，C4 的 `analyze.py` 若要逐位元重算 S1、S2、Ps bin，就要用同一個直譯器；
  - smoke 沒有在真 plant 上走到 S2、S3、10 s 之後的 S4（§5.4），事前登記宜寫明這個限制；長段的實際 wall time 與峰值記憶體，等第一個正式 run 回填 §7。

## 9. §7 的實測回填：C4 正式 run（10-13）

- 這是 :392 交代的回填。放在文末、不插進 §7，是為了讓第 1–392 行和 `50f617c` 版逐位元組相同：D 的 README、`analyze.py`、`ceiling_run.sh`、`analysis.txt` 引用的都是那一版的行號（例如 §7 的 :347-374、§8 的 :387–:392）。
- 出處：`runs/batch-d-ceiling-2026-10-12-windows/run-log.txt`、各 run 的 `run_manifest.json` 與 `analysis.txt`。
- 三個 run 各 4 段，12 段都停在 S1，每段 8,310–13,350 列（約 138–223 s）。沒有一段飛到 36,000 tick，所以 §7「一段 600 s」的估計沒有實際用到。
- `safe_run` 的 wall 是 3.1／3.1／3.0 s，peak_process 0.55 GB、peak_job 0.59 GB（`run-log.txt:71`、`:143`、`:215`）；manifest 的 wall_clock_s 是 2.486／2.573／2.51 s。
- 分析一步是 3.9 s、peak 0.09 GB（`run-log.txt:259`）。
