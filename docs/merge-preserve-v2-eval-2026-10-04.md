# merge_preserve_v2 移植與對手矩陣評估（2026-10-04）

> 控制律由使用者設計；Claude 只負責逐字移植成 `arena/agents/bfm_v1.py` 介面、接線、
> 寫測試，並跑對手矩陣整理數據。本文件不含任何控制律修改建議。
>
> **2026-10-04 使用者裁決：整段移除。** 擊殺持平（198 對 198），主要對象 r6g／self 仍是 0 進錐，bfm_v0 還退步。所以把 hook、`tests/test_merge_preserve_v2.py` 和 golden fixture 從 repo 拿掉，`bfm_v1.py` 回到 `025a83c` 的版本。下文提到的 `bfm_v1.py` 行號與測試只是留作紀錄，現行程式碼裡已經沒有這段。矩陣資料留在 `runs/mpv2-*-s0-2026-10-04/`。

## 0. 結論

- 規格 4 條規則＋reset 狀態初始化＋merge_break 讓位，全部在 `arena/agents/bfm_v1.py`
  有逐條對應（第 1 節），開關 `merge_preserve_v2` 預設 `False`，關閉時測試證明逐
  tick 與現行版本位元相同（第 3 節）。
- 對手矩陣 18 個對手（3 距離 × 10 局 × seed 0 = 540 局 candidate、540 局
  baseline，壁鐘約 31 分鐘，6-process 平行）：**全部 18 個對手 ADOPT=False**
  （`eval_gate` 判定 REJECT），kill 總數 candidate=198、baseline=198，**完全相同**
  （第 4.1 節）。這與使用者的設計意圖一致：這個 hook 只在交會前限制拉 G 保留能量，
  不直接改變短期擊殺結果，`eval_gate` 本身也沒有「保留能量」這個指標，所以
  REJECT/kill 持平是預期內的結果，不是 bug。
- Hook 確實有被觸發：9/18 對手（bfm_v0、official_sac、rl_v1、rl_v2、rl_v3、self、
  turn_l4g、turn_r4g、turn_r6g）出現 `mpv2_armed`；其中 8/18 對手（除 `rl_v2`
  外）出現真正的 `mpv2_limit`（elevator 縮放）tick，另外 9/18 對手
  （climb_spiral、dive_spiral、host_p2、speed_cycle、turn_l2g、turn_r2g、
  vertical_s、weave_p16、weave_p8）全程 0 次武裝、0 次介入（第 4.2 節逐對手
  列出，原因是這些對手的幾何/我方 closure 從未同時落在 3000–6000 m 且
  closure_rate>150 m/s 的武裝帶內）。**2026-10-04 verifier 審查後更正**：原始
  計數漏算了「武裝與介入同一 tick」的情況（`self.event` 一次只能存一個值，被
  `mpv2_armed` 先佔走），修正並從既有 CSV 重算後，總介入 tick 數由 19759 修正為
  **19862**（+103，見第 4.2 節／第 6 節）；修正只動標籤，不動任何 elevator 數值
  （已用測試證明位元相同）。
- `turn_r4g`／`turn_r6g`／`self` 的 Es 對照（第 4.3 節）：`turn_r4g` 介入極少
  （8→10 ticks，見上方修正），candidate/baseline 的 Es **中位數**時間線逐點相同，
  但**不是每一局都逐點相同**——3000 ft 第 2、3 局（0-indexed）兩側單局 Es 有
  0.56～0.62 m 的差異，margin 差的平均是 −1.77（2026-10-04 verifier 更正，見第
  4.3 節）；`turn_r6g`／`self` 介入較多（修正後 4568／3060 ticks，見第 4.2 節），
  Es 時間線在交會前後出現小幅（百位數公尺級）差異，方向不一致（`turn_r6g` 交會
  前 Es 降幅 candidate 略大，`self` 則 candidate 略優於 baseline），樣本量小
  （各 n=30），不足以判斷趨勢。
- merge_break 重疊（第 4.4 節）：這次矩陣資料裡近似重疊 tick 數為 **0**——
  merge_break 本身確實有觸發（例如 bfm_v0 5792 ticks、self 24551 ticks），但觸發
  時的幾何通常已遠低於 3000–6000 m 的武裝/介入帶，兩個機制在這批資料裡沒有實際
  互相影響。verifier 另外提供了軌跡分岔層級的統計（113/540 局動作序列分岔，其中 112 局軌跡也分岔、1 局只有動作不同；198 次
  kill 全部發生在沒有分岔的局、`rl_v3` 6000 ft 第 9 局有 45 個 tick 的 elevator
  不同但軌跡沒分岔，見第 4.3a 節）——這組數字由 verifier 提供，本報告未獨立重算。
- **2026-10-04 verifier 審查**：原始提交的 1 條測試（merge_break 讓位）抓不到
  特定突變、1 處計數漏算、1 條測試（開關關閉位元相同）是自我比對抓不到特定突變、
  報告 4 處需修正，已全部處理並以突變測試驗證，詳見第 6 節。全專案 pytest 450
  題全過（第 6 節附最後幾行）。

## 1. 規格 -> 程式逐條對應

開關：`BfmV1Config.merge_preserve_v2: bool = False`（`arena/agents/bfm_v1.py:217-222`）。
Hook：`_BfmV1Core._hook_merge_preservation_v2`（`arena/agents/bfm_v1.py:779-945`）。
呼叫點：`_BfmV1Core.act()` 非 merge-break 分支，g_loop 的 elevator 算完之後、
`alt_no_dive_m`/`alt_hard_climb_m` 高度守衛之前（`arena/agents/bfm_v1.py:1058-1078`）。
`self.event` 每 tick 重置於 `act()` 開頭（`arena/agents/bfm_v1.py:949`）；
`BfmV1Agent.event` property 轉傳（`arena/agents/bfm_v1.py:1159-1166`）。
（**2026-10-04 更新**：下表行號已配合第 2/4/6 節的 verifier 修正重新核對，
原稿這裡的行號是修正前的版本，已過時，現在是這批正確的行號。）

| 使用者規格 | 介面對應 | 程式位置 |
|---|---|---|
| reset 時 `armed=False`、`merge_passed=False` | `self._state.get("mpv2_armed"/"mpv2_merge_passed", False)`（不在 `reset()` 預先塞入，沿用 `set_rl_action()` 已確立的「新 key 只在第一次用到時建立」慣例，避免打破 `test_state_dict_only_created_in_reset_not_init` 的精確字典相等斷言） | `bfm_v1.py:384-394`（`reset()` 註解）、`bfm_v1.py:910-911`（讀取） |
| distance／closure_rate／pitch_angle／current_g | `g.range_m`／`g.closure_mps`／`obs[4]`（own_pitch_deg）／`obs[14]`（own_g_acc，host ICD 拉 G 為正） | `bfm_v1.py:899-902` |
| 規則 1：武裝（`not armed` 且 `3000<=distance<=6000` 且 `closure_rate>150`） | 逐字 | `bfm_v1.py:913-917` |
| 規則 2：錯身鎖定（`armed` 且 `not merge_passed` 且 `closure_rate<=0`，整局不解除） | 逐字 | `bfm_v1.py:919-923` |
| 規則 3：解除（`merge_passed` 或 `distance<2000` -> 不動 action） | 逐字 | `bfm_v1.py:925-927` |
| 規則 4：介入（band 內、closure>150、pitch<=5、正在拉桿、current_g>2.5 -> `elevator *= 2.5/current_g`） | 逐字；「正在拉桿」`action[1]<0` 等價轉換為 `default_elevator * ELEVATOR_PULL_SIGN > 0`（`ELEVATOR_PULL_SIGN=-1.0`，代數等價，見 safety.py:125 同一判定式） | `bfm_v1.py:929-943` |
| CSV 可辨識（mode 後綴／event） | `mode += "+merge_preserve_v2"`，介入 tick 再加 `:limit`；`self.event` 設 `"mpv2_armed"`／`"mpv2_merge_passed"`／`"mpv2_limit"` | `bfm_v1.py:1058-1078`（mode）、`bfm_v1.py:917,923,941-942`（event） |
| 與 merge_break 的優先序（使用者 2026-10-01 裁決：相撞閃避優先於其他保護） | 呼叫點本身不在 merge_break 早退分支內（`act()` 開頭 `0.0 < g.time_to_cpa_s < ... : return`），所以 merge_break 啟動的 tick 這個 hook 完全不會被呼叫 -- 用「呼叫點擺放位置」讓位，不是 hook 內部判斷 | `bfm_v1.py:782-794`（docstring 說明）、call site 本身不在 merge_break 分支內 |

## 2. 翻譯假設（供使用者確認）

1. 使用者草稿「正在拉桿」寫 `action[1] < 0`；本處改寫成 `default_elevator *
   ELEVATOR_PULL_SIGN > 0`（`ELEVATOR_PULL_SIGN == -1.0`），純代數等價，非邏輯變更
   （任務本身已指定這個等價寫法，非 Claude 自行決定）。
2. 呼叫位置選在 g_loop 的 elevator 算完之後、`alt_no_dive_m`/`alt_hard_climb_m`
   兩個高度安全鉗**之前**（不是整個 `act()` 最後）：因為本 hook 只會把 elevator
   往小的方向縮放（`2.5/current_g` 恆 <1），若放在高度守衛之後，縮放可能把
   `alt_hard_climb_pull` 要求的最低拉桿量再打折，牴觸那兩個守衛「不可繞過」的既有
   設計（`_hook_g_loop` 文件字串已有這個原則）。這是本次任務唯一需要自行判斷的
   介面選擇，其餘門檻/數值/狀態機邏輯皆逐字照抄。
3. `mpv2_armed`／`mpv2_merge_passed` 兩個 `self._state` key **不**在 `reset()`
   裡預先塞入初始值（與既有 `merge_active`/`extend_ticks` 不同），而是沿用
   `set_rl_action()` 文件字串已確立的「新 key 只在第一次用到時建立」慣例 --
   因為 `tests/test_bfm_v1.py::test_state_dict_only_created_in_reset_not_init`
   對 `core._state` 在 `reset()` 後做了精確字典相等斷言，只允許既有三個 key，
   預先塞入會打破既有測試。兩者在語義上完全等價（`self._state.get(key, False)`
   讀出的預設值與「reset 時設為 False」完全相同），只是儲存時機不同。

## 3. 開關關閉時逐 tick 相同（測試）

`tests/test_merge_preserve_v2.py::test_switch_off_matches_default_v1_base_0929b_bit_for_bit`：
`V1_BASE_0929b`（merge_preserve_v2 預設 False）vs 明確 `merge_preserve_v2=False`，
同 seed、同對手（bfm_v0）、15 s 回合，CSV 逐列逐欄完全相同（`rows_default ==
rows_off`），且 mode_a 全程不含 `merge_preserve_v2` 標籤。**2026-10-04 verifier
審查**：這個測試只比較「新程式的兩個 False 路徑互相是否相同」，對「開關關閉時
統一改動行為」這種突變是瞎的（兩條路徑會被同樣改動，仍然互相相同）——已加入
`test_switch_off_matches_frozen_golden_fixture_bit_for_bit`（`tests/
test_merge_preserve_v2.py:136`）改成跟一份**凍結的 golden fixture** 比對：
`tests/fixtures/mpv2_switch_off_golden_actions.csv`（901 行，即 1 個 header +
900 tick，`V1_BASE_0929b` vs `BfmV0Agent`、seed=0、15 s 回合，由本次驗證通過的
程式碼跑出來、人工產生一次並凍結，只在使用者核准的控制律變更讓它過期時才手動
重新產生，不會被任何測試自動覆寫）。突變驗證：暫時在 `act()` 的
`merge_preserve_v2` 開關關閉路徑加一行「`elevator *= 0.9`」（純記憶體內 monkey
patch，未落地），結果：舊的自我比對測試仍然 PASS（兩條 False 路徑被同樣乘
0.9，還是互相相同）；新的 golden-fixture 測試 FAIL（第 1 個 tick 就從
`0.1408605661` 變成 `0.1267745095`，與凍結檔不符）——證明新測試有咬到這類突變，
舊測試沒有。

除此之外，`tests/test_merge_preserve_v2.py` 還有一條在 `act()` 層級驗證「開關
真的有被諮詢、不是死開關」的測試（`test_switch_on_is_consulted_and_labels_mode_on_a_battery_that_would_trigger_it`，
`tests/test_merge_preserve_v2.py:176`），以及 12 條測試（10 個 test 函式，其中
2 個用 `@pytest.mark.parametrize` 各展開成 2 個案例，`tests/
test_merge_preserve_v2.py:207-320`）直接呼叫
`_hook_merge_preservation_v2`（合成 `_Geometry`/obs）逐條驗證：未武裝時
closure≤0 不鎖定、武裝後 closure≤0 才鎖定、鎖定後不再解除、distance<2000 不介入、
pitch>5 不介入（pitch=5 仍介入，邊界測試）、current_g≤2.5 不介入、推桿不介入、
武裝帶 3000/6000 邊界內外、介入時 elevator 縮放比例＝`2.5/current_g`（兩組不同
current_g 各驗一次）、merge_break 分支完全不呼叫此 hook（`core.event==""`、
mode 不含 `merge_preserve_v2`）。

**2026-10-04 verifier 審查**：上面「merge_break 分支完全不呼叫此 hook」的原始
測試（`test_merge_break_branch_never_calls_the_hook`，`tests/
test_merge_preserve_v2.py:418`）用 `dist_m=200`，落在 hook 自己的武裝帶
（3000–6000 m）之外，所以「hook 真的沒被呼叫」跟「hook 被呼叫了但這個幾何下
本來就是 no-op」這兩種情況測不出差異。已加入
`test_merge_break_yields_even_when_hook_conditions_are_also_satisfied`
（`tests/test_merge_preserve_v2.py:439`），幾何與原碼輸出完全採用 verifier
給的數字：距離 3500 m、closure≈609.6 m/s、pitch=2、nz=5（`compute_geometry`
算出來的數字先用 `pytest.approx` 斷言過，確認幾何真的落在這個區間），merge_break
分支自己的 elevator 是寫死的 `ELEVATOR_PULL_SIGN*1.0=-1.0`（滿拉桿、不依賴
roll_error），斷言 `action[1] == -1.0`。突變驗證：暫時在 merge_break 分支的
`return` 之前插入一行「呼叫 `_hook_merge_preservation_v2` 縮放 elevator、不加
mode 標籤」（純記憶體內 monkey patch，未落地，取自 `act()` 當前原始碼逐字複製
後只加這一行）：新測試 FAIL（`action[1]` 變成 `-0.5` = `-1.0*(2.5/5.0)`）；舊測試
（`dist_m=200`）仍然 PASS——重現 verifier 診斷的「抓不到」現象，確認新測試修補
了這個洞。

`tests/test_merge_preserve_v2.py` 單檔共 23 條（`pytest --collect-only` 確認：
3 條開關不變性（`:86,90,136`）、1 條開關確實有被諮詢（`:176`）、12 條 hook
直接呼叫狀態機測試（10 個函式 `:207-320`，其中 2 個 parametrize 各多展開 1
案例）、3 條 armed/limit 標籤（`:345,361,382`）、2 條 merge_break 讓位
（`:418,439`）、2 條接線 sanity（`:495,507`），合計 21 個 test 函式 + 2 個
parametrize 各多展開 1 案例 = 23）。

全部測試結果（`.venv/Scripts/python.exe -m pytest -q`，本次新增/修改涉及的
**4 個檔案合計**，不是只跑 `test_merge_preserve_v2.py` 單檔）：

```
.venv/Scripts/python.exe -m pytest -q tests/test_bfm_v1.py tests/test_merge_preserve_v2.py tests/test_start_gate.py tests/test_udp_bridge.py
............................................................             [100%]
60 passed in 34.20s
```

全專案 pytest（2026-10-04 verifier 修正後重跑全部）：

```
.venv/Scripts/python.exe -m pytest -q
........................................................................ [ 16%]
........................................................................ [ 32%]
........................................................................ [ 48%]
........................................................................ [ 64%]
........................................................................ [ 80%]
........................................................................ [ 96%]
..................                                                       [100%]
450 passed in 250.72s (0:04:10)
```

（450＝原 445＋本次新增的 5 條：2 條突變測試有針對性的新測試＋3 條 item 2 的
armed/limit 標籤測試。）

## 4. 對手矩陣

candidate = `V1_BASE_0929b:merge_preserve_v2=True`，baseline = `V1_BASE_0929b`。
18 個對手、3 距離（3000/6000/9000 ft）、每格 10 局、seed 0，輸出
`runs/mpv2-<opp>-s0-2026-10-04/`。

矩陣指令（每個對手一條，見 `runs/mpv2-<opp>-s0-2026-10-04.log`）：

```
.venv/Scripts/python.exe tools/eval_gate.py \
  --candidate "V1_BASE_0929b:merge_preserve_v2=True" --baseline "V1_BASE_0929b" \
  --opponents <opp> --distances 3000,6000,9000 --rounds 10 --seed 0 \
  --out runs/mpv2-<opp>-s0-2026-10-04
```

6-process 平行（`xargs -P 6`），18 對手全部完成，壁鐘時間 11:51:03–12:22:20
（約 **31 分鐘**）；全部 540 candidate + 540 baseline 局皆有 `summary.json`，無一
對手缺檔、無 Python traceback。

### 4.1 矩陣總表

candidate＝`V1_BASE_0929b:merge_preserve_v2=True`，baseline＝`V1_BASE_0929b`。
`kill`／`cone_any`／`crash`／`collide` 為 30 局累計（3 距離 × 10 局）；
`max|G|`／`min_alt_ft` 取 candidate 側最嚴值；`d_margin_mean`/`d_margin_ci` 是
`paired_stats`（candidate−baseline，逐局配對，10000 次 bootstrap）回報的**每局平均**
margin 差及其 95% CI（不是總和；總和＝平均 × 30，部分列另加總和供參考）。

| 對手 | cand kill | base kill | cand cone_any | base cone_any | cand crash | cand collide | cand max\|G\| | d_margin_mean (95% CI) | gate | adopt |
|---|---|---|---|---|---|---|---|---|---|---|
| bfm_v0 | 0 | 0 | 1 | 2 | 0 | 0 | 8.12 | −368.86 [−3067.00, +2738.71] | PASS | REJECT |
| climb_spiral | 27 | 27 | 27 | 27 | 0 | 0 | 5.26 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| dive_spiral | 30 | 30 | 30 | 30 | 0 | 0 | 5.24 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| host_p2 | 22 | 22 | 30 | 30 | 0 | 0 | 5.24 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| official_sac | 2 | 2 | 10 | 10 | 0 | 0 | 8.10 | −17.68 [−53.05, +0.00] | PASS | REJECT |
| rl_v1 | 1 | 1 | 3 | 3 | 0 | 0 | 7.90 | +212.01 [−1391.39, +2049.09] | PASS | REJECT |
| rl_v2 | 3 | 3 | 8 | 8 | 0 | 0 | 8.49 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| rl_v3 | 1 | 1 | 12 | 12 | 0 | 0 | 8.78 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| self | 0 | 0 | 0 | 0 | 0 | 0 | 8.20 | −169.95 [−430.63, +9.50] | PASS | REJECT |
| speed_cycle | 30 | 30 | 30 | 30 | 0 | 0 | 5.27 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| turn_l2g | 0 | 0 | 20 | 20 | 0 | 0 | 5.23 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| turn_l4g | 0 | 0 | 0 | 0 | 0 | 0 | 5.02 | −6.01 [−14.48, +1.64] | PASS | REJECT |
| turn_r2g | 0 | 0 | 2 | 2 | 0 | 0 | 5.28 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| turn_r4g | 0 | 0 | 0 | 0 | 0 | 0 | 5.30 | −1.77 [−8.68, +2.25] | PASS | REJECT |
| turn_r6g | 0 | 0 | 0 | 0 | 0 | 0 | 8.07 | +962.67 [−1893.66, +3944.12] | PASS | REJECT |
| vertical_s | 27 | 27 | 28 | 28 | 0 | 0 | 5.22 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| weave_p16 | 27 | 27 | 28 | 28 | 0 | 0 | 5.25 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| weave_p8 | 28 | 28 | 28 | 28 | 0 | 0 | 5.24 | +0.00 [+0.00, +0.00] | PASS | REJECT |
| **TOTAL** | **198** | **198** | — | — | **0** | **0** | 8.78 | — | — | **0/18 ADOPT** |

- Gate（`crash==0 and collide==0 and max|G|<=9.0`）18/18 全過；candidate 全程無
  墜毀、無相撞、max\|G\| 最高 8.78（rl_v3），未破 9.0 硬上限。
- kill 總數 candidate=198、baseline=198，**逐對手完全相同**（任何一個對手都沒有
  kill 差），`adopt` 條件（`candidate.kill > baseline.kill`）全部不成立，
  `eval_gate` 對全部 18 個對手都判 `REJECT`（aux 規則同樣沒有一致地同時滿足
  kill/t_att_s/margin 三個 CI 下界 > 0 的條件）。
- 原始數字來源：`runs/mpv2-<opp>-s0-2026-10-04/summary.json`（`totals`/`paired`
  欄位）；彙總腳本：scratchpad 的 `mpv2_matrix_report.py`（讀 18 個
  `summary.json`，輸出 `runs/analysis-mpv2-matrix-2026-10-04/{matrix_main.csv,
  hook_stats.csv,report.txt}`）。
- **"kill 持平"不等於"逐局完全相同"**：至少一局（`official_sac` 6000 ft，
  `round_7.json`）candidate 與 baseline 的**結局原因不同**——candidate 是
  `reason="crash", winner="a"`（對手墜毀，判 a 勝）、baseline 是
  `reason="timeout", winner="a"`（時間到、優勢分判 a 勝）；兩者都算「a 贏」，
  kill 計數法（`s_kill>0` 才算 kill，這局兩側應該都不是 kill 型態的贏，是看
  優勢分或對手墜毀）沒有把這個差異算成 kill 差，但原始回合資料上兩側確實走出
  了不同結局。這與下面「分岔統計」（§4.3a）合在一起看：kill 總數持平是總量層級
  的結論，不代表每一局 candidate 與 baseline 的軌跡或結局完全相同。

#### 4.1a 逐對手 cone_any／t_att 對照（candidate / baseline，30 局累計）

| 對手 | cone_any（cand/base） | t_att 累計秒數（cand/base） |
|---|---|---|
| bfm_v0 | 1 / 2 | 0.033 / 0.900 |
| climb_spiral | 27 / 27 | 81.000 / 81.000 |
| dive_spiral | 30 / 30 | 90.000 / 90.000 |
| host_p2 | 30 / 30 | 84.017 / 84.017 |
| official_sac | 10 / 10 | 16.983 / 16.983 |
| rl_v1 | 3 / 3 | 3.583 / 3.600 |
| rl_v2 | 8 / 8 | 11.167 / 11.167 |
| rl_v3 | 12 / 12 | 11.667 / 11.667 |
| self | 0 / 0 | 0.000 / 0.000 |
| speed_cycle | 30 / 30 | 90.000 / 90.000 |
| turn_l2g | 20 / 20 | 24.200 / 24.200 |
| turn_l4g | 0 / 0 | 0.000 / 0.000 |
| turn_r2g | 2 / 2 | 0.750 / 0.750 |
| turn_r4g | 0 / 0 | 0.000 / 0.000 |
| turn_r6g | 0 / 0 | 0.000 / 0.000 |
| vertical_s | 28 / 28 | 82.800 / 82.800 |
| weave_p16 | 28 / 28 | 81.317 / 81.317 |
| weave_p8 | 28 / 28 | 84.000 / 84.000 |

來源：`summary.json` 的 `totals.{candidate,baseline}.cone_any_rounds`（30 局中
任何時刻進過錐）與 `paired.total.{candidate,baseline}.t_att_s_total`（30 局
累計秒數）。只有 `bfm_v0`（1 vs 2）與 `rl_v1`（3.583 vs 3.600）cone_any／t_att
兩側不完全相同，其餘 16 個對手兩側數字逐一相同——這與 §4.2 的 hook 啟動統計
（哪些對手真的有縮放）大致吻合，但不是嚴格的一一對應（例如 `self`／
`turn_l4g`／`turn_r4g`／`turn_r6g` 都有縮放卻 cone_any/t_att 兩側仍相同，表示
縮放發生在交會前、尚未進錐的階段，對「有沒有進過錐」「進錐累計秒數」沒有造成
可觀察差異）。

### 4.2 Hook 啟動統計（candidate 側，30 局/對手）

**2026-10-04 verifier 審查**：下表第一版（仍留著當對照）只數 `a_event ==
"mpv2_limit"` 的 tick，會漏算「武裝與介入同一 tick」的情況——`self.event` 一次
只能存一個值，規則 1（武裝）比規則 4（介入）先寫，所以同一 tick 兩件事都發生時
`a_event` 只會顯示 `"mpv2_armed"`，介入沒被計進 `mpv2_limit` 的計數。已修正：

- **標籤修正**（只動標籤，不動 elevator 數值）：`act()` 改成讀獨立的
  `self._mpv2_limited`（bool，`_hook_merge_preservation_v2` 內部每 tick 無條件
  設定，不受 `self.event` 已被規則 1 佔走影響），`mode` 加 `:limit` 後綴
  （`arena/agents/bfm_v1.py:1077-1078`），`self.event` 仍維持一次一個值不變
  （規則 1 的 `"mpv2_armed"` 不被覆寫，`arena/agents/bfm_v1.py:910-923`，`
  __init__`/`reset` 新增 `self._mpv2_limited` 見 `arena/agents/bfm_v1.py:382,
  403`）。**為什麼不把 event 拼成 `"mpv2_armed+mpv2_limit"`**：先讀了
  `tools/event_slicer.py` 的 `_column_event_mask`（`tools/
  event_slicer.py:229-239`）——它對 `--event col=value` 用**精確字串相等**
  （`df[col].astype(str) == value`），拼接後 `a_event=mpv2_armed` 跟
  `a_event=mpv2_limit` 兩種既有查詢都會比對失敗；而 `mode` 自己的統計函式
  `_mode_frac`（`tools/event_slicer.py:332-336`）用的是 `.str.contains`
  （子字串比對），這正是 `bfm_v1.py` 全檔案本來就在用的 `"+tag"`/`":tag"`
  後綴慣例（例如 `"+g_loop_v1"`、`":extend"`），所以改 mode 後綴對 event_slicer／kill_funnel／analyze_energy_timeline
  （子字串比對）與 safety.py（`startswith("merge_break")`）都沒有影響，改 event
  字串則會弄壞精確比對。**但有一個副作用**：`tools/analyze_modes.py` 以完整
  mode 字串切段，會把 `X` 與 `X:limit` 當成兩種模式——8 個有介入對手的
  candidate a 側，135119 次轉移中有 1038 次、64369 次 chattering 中有 425 次
  （bfm_v0 佔 284）只是 `:limit` 開關造成的（此效應在後綴修正前就存在，數字
  不變）。用 analyze_modes 看 mpv2 run 時要把 `:limit` 後綴視為同一模式；另外
  event_slicer 的 `--event mode_a=<完整字串>` 精確比對也會漏掉帶 `:limit` 的
  tick（與既有 `:extend` 同型）。用測試證明這個標籤修正沒有動到任何 action 數值：
  `tests/test_merge_preserve_v2.py::
  test_mode_limit_tag_fix_does_not_change_elevator_value`（`tests/
  test_merge_preserve_v2.py:382`）——同一組 obs，只差「`mpv2_armed` 是不是這一
  tick 剛武裝」，兩種情況算出來的 elevator 逐位元相同（`-0.8*(2.5/5.0)`），只有
  `event` 標籤不同。
- **從既有 CSV 重算 hook_stats**（沒有重跑模擬，依 verifier 指示的方法）：對每
  個對手的 `candidate/**/round_*.csv`，先數 `a_event=="mpv2_limit"` 的 tick
  （＝`limit_ticks_exact`，跟修正前一樣），再對每個 `a_event=="mpv2_armed"` 的
  tick，比對 candidate 當下 `a_elevator` 跟 baseline **同一個** (對手/距離/局/
  tick) 的 `a_elevator`——baseline 從未開 `merge_preserve_v2`，兩者不同就表示
  規則 4 那一 tick 也縮放了（純武裝本身不動 action 值），計進
  `limit_ticks_recovered_from_armed`。腳本：scratchpad 的
  `mpv2_recount_hook_stats.py`，輸出 `runs/analysis-mpv2-matrix-2026-10-04/
  hook_stats_recounted.csv`。

| 對手 | 武裝 tick 數 | 原計數 limit tick（exact） | 補回的 armed+limit 同 tick | 修正後 limit tick 總數 |
|---|---|---|---|---|
| bfm_v0 | 30 | 8613 | 30 | **8643** |
| official_sac | 17 | 28 | 1 | **29** |
| rl_v1 | 21 | 1956 | 8 | **1964** |
| rl_v2 | 5 | 0 | 0 | **0** |
| rl_v3 | 17 | 45 | 0 | **45** |
| self | 30 | 3048 | 12 | **3060** |
| turn_l4g | 30 | 1523 | 20 | **1543** |
| turn_r4g | 19 | 8 | 2 | **10** |
| turn_r6g | 30 | 4538 | 30 | **4568** |
| climb_spiral / dive_spiral / host_p2 / speed_cycle / turn_l2g / turn_r2g / vertical_s / weave_p16 / weave_p8（9 個對手） | 0 | 0 | 0 | **0** |
| **TOTAL** | **199** | **19759** | **103** | **19862** |

全部 199 個「武裝」tick 裡，比對 baseline 同一 tick 的 `a_elevator` 都找得到對應
列（`armed_ticks_missing_baseline_row` 全對手皆為 0），所以 103 個補回的 tick
沒有「baseline 缺那一 tick 沒得比」的假陰性風險。`bfm_v0`／`turn_r6g` 最極端：
30 次武裝裡 30 次都剛好同一 tick 也介入（補回比例 100%），`rl_v3` 則是 0（武裝
跟介入從未同一 tick 發生，17 次武裝都沒被漏算）——這與各對手的交戰幾何有關，
不是程式行為不一致。

**全為 0（從未武裝）的 9 個對手**：`climb_spiral`、`dive_spiral`、`host_p2`、
`speed_cycle`、`turn_l2g`、`turn_r2g`、`vertical_s`、`weave_p16`、`weave_p8`——
這批對手在本矩陣的交戰幾何裡，我方對它們的 closure_rate／distance 從未同時落在
`3000 m <= distance <= 6000 m` 且 `closure_rate > 150 m/s` 的武裝帶內（多半是
距離太近就開始纏鬥、或 closure 爬升不到 150 m/s），不是 hook 本身的問題（已由
switch-off/on 對照測試與矩陣內的 `self`/`bfm_v0`/`rl_*`/`turn_r6g`/`turn_l4g` 等
9 個對手都有真實武裝/介入來佐證 hook 本身可以正常觸發）。
`rl_v2`：有武裝（5 局）但修正後仍是 0 次 `mpv2_limit`——武裝後該幾何下沒有同時
滿足 `pitch<=5` 且「正在拉桿且 current_g>2.5」，規則 4 沒有被觸發，是條件沒湊
齊，不是程式沒接上（也不是計數漏算——5 次武裝裡 0 次跟 baseline 的 elevator
有差異）。

讀取方式（修正前）：對每個對手的
`runs/mpv2-<opp>-s0-2026-10-04/candidate/**/round_*.csv` 只讀 `a_event` 欄
（`pandas.read_csv(usecols=["a_event"])`），數
`"mpv2_armed"`/`"mpv2_merge_passed"`/`"mpv2_limit"` 出現的 tick／回合數；腳本見
`runs/analysis-mpv2-matrix-2026-10-04/hook_stats.csv`（**修正前的數字，只列
供對照，矩陣本身的 540 局原始資料／`summary.json` 不受這個標籤 bug 影響，因為
`eval_gate`／`kill`／`margin` 等判定邏輯從未讀過 `a_event`，只有本報告自己讀
`a_event` 來算「hook 有沒有介入」這個輔助統計**）。

### 4.3 Es（specific energy）對照：turn_r4g／turn_r6g／self

```
.venv/Scripts/python.exe tools/analyze_es_merge.py \
  --group mpv2 "runs/mpv2-*-s0-2026-10-04/candidate" \
  --group V1_BASE_0929b "runs/mpv2-*-s0-2026-10-04/baseline" \
  --out runs/analysis-es-merge-mpv2-2026-10-04 --opp-regex "mpv2-(.+)-s\d"
```

（`--opp-regex` 是本次新加的參數，`tools/analyze_es_merge.py`，預設值＝原本硬編碼
的 `mx-0929b-(.+)-s\d`，不影響既有呼叫方；本次矩陣目錄名是 `mpv2-...`，改傳
`mpv2-(.+)-s\d`。）全部 18 對手 × 2 組 × 30 局＝1080 局，498 局偵測到可用的
first_merge（582 局沒有合格的 merge，被跳過，多半是 climb_spiral/dive_spiral/
speed_cycle/vertical_s/weave_* 這類對手幾何上很少真正「錯身」）。

Es = h + v²/(2g)，h/v 取己機（side a）；下表單位公尺（Es/h/dist）、公尺/秒（v），
取中位數：

**turn_r4g（中位數表 candidate/baseline 相同；但不是每一局都逐點相同，見下方
2026-10-04 verifier 更正）**

| point | h | v | Es | dist |
|---|---|---|---|---|
| start | 4111 | 211.0 | 6381 | 1829 |
| -60s | 3970 | 240.5 | 6705 | 3198 |
| -40s | 3898 | 288.0 | 7895 | 3493 |
| -20s | 4593 | 252.3 | 7495 | 3509 |
| -10s | 5418 | 176.2 | 6979 | 2529 |
| +0s（merge） | 6323 | 128.8 | 7300 | 2131 |
| +20s | 7672 | 124.1 | 8308 | 3297 |

start→merge：dh=+1496、dKE/g=−1412、dEs=+51（50% 局 dEs<0）；merge→+20s
dEs=+1114；**中位數**表兩組數字逐點相同（candidate 與 baseline 同一行同一個
數字）。

**2026-10-04 verifier 更正**：上面這張表只是取 30 局的中位數，不代表「逐局都
完全相同」——實際逐局比對 `runs/analysis-es-merge-mpv2-2026-10-04/rounds.csv`
（`group=mpv2` vs `group=V1_BASE_0929b`，`opponent=turn_r4g_3000ft`）：

| round | candidate es_+0s（merge） | baseline es_+0s（merge） | 差（cand−base） |
|---|---|---|---|
| round_0 | 5351.91 | 5351.91 | 0.000 |
| round_1 | 5528.95 | 5528.95 | 0.000 |
| round_2 | 6300.57 | 6301.14 | **−0.563** |
| round_3 | 6478.54 | 6479.16 | **−0.616** |
| round_4 | 5997.29 | 5997.29 | 0.000 |
| round_5 | 4959.61 | 4959.61 | 0.000 |
| round_6 | 5330.92 | 5330.92 | 0.000 |
| round_7 | 4703.29 | 4703.29 | 0.000 |
| round_8 | 5788.97 | 5788.97 | 0.000 |
| round_9 | 4765.66 | 4765.66 | 0.000 |

**訂正（原稿這裡有錯，已修正）**：原稿曾誤寫「`round_0` 只有 candidate 側偵測到
合格 merge」、「9000 ft 僅 `round_3`/`round_7` 兩局有合格 merge」——這是 Bash
終端機單次大量輸出被截斷造成的誤讀，不是 `rounds.csv` 的真實內容；用 Python
把整份 `rounds.csv` 讀進來逐列比對後確認：`turn_r4g` 的 3 個距離格（3000/6000/
9000 ft）每格都是 10 局，candidate／baseline 兩側 10 局全部都有 `first_merge`，
沒有任何一局被跳過。30 局（3 距離 × 10 局）逐局比對 `es_+0s`（merge 當下的
specific energy）：只有 **3000 ft 的 `round_2`／`round_3`** 兩局不同（約
0.56～0.62 m，candidate 略低，見上表），其餘 8 局（3000ft）＋全部 10 局
（6000ft）＋全部 10 局（9000ft）＝28 局逐欄位元完全相同。這與 §4.1 矩陣總表
已列出的 `turn_r4g` margin 差（`d_margin_mean = −1.77 [−8.68, +2.25]`，30 局
paired bootstrap 平均）方向一致——8→10 個介入 tick（第 4.2 節修正後數字）集中
發生在這 2 局裡，不是每一局都被摸到。

#### 4.3a 軌跡分岔統計（verifier 提供，本報告未獨立重算）

以下數字由 verifier 分析提供，加入報告供完整性參考，**本報告沒有獨立重新
驗證**（與 §4.3 的 Es 逐局比對不同，Es 逐局數字是本報告自己從
`rounds.csv`/CSV 重新算出來的）：

- 全部 540 局 candidate vs baseline 配對比較中，**113 局出現動作序列分岔**
  （candidate 與 baseline 從某個 tick 開始走出不同的動作序列，不只是浮點
  尾數誤差）；其中 **112 局軌跡也分岔**（round json 不同），剩下 1 局
  （rl_v3 6000 ft round_9，見下）只有動作不同、狀態完全相同。
- **198 次 kill 全部發生在沒有分岔的局**（即動作分岔的 113 局裡沒有任何一局是
  kill 局）——意味著目前觀察到的分岔都還沒有影響到交戰結果層級的勝負判定，
  但不能據此推論分岔永遠不影響結果，樣本只有這一批矩陣資料。
- `rl_v3` 6000 ft 第 9 局（0-indexed round_9）有 **45 個 tick 的 elevator
  不同、但軌跡沒有分岔**——這跟 §4.2 修正後的 hook_stats 對得上：`rl_v3`
  的 `limit_ticks_total` 正好是 45（`limit_ticks_exact=45`、
  `limit_ticks_recovered_from_armed=0`，見第 4.2 節表），即本報告重算出的
  45 個 elevator 差異 tick，應該就是 verifier 指的這一局。verifier 推測原因
  是 FCS（飛控）層對微小 elevator 差異的截斷/飽和吸收了差異，讓兩條軌跡沒有
  真正分開——**這個推測未經本報告或 verifier 進一步實證**，只是觀察到的
  現象（elevator 有差但軌跡沒分岔）與一個尚未驗證的猜測原因，一併列出供
  後續需要時查證。

**turn_r6g（n=30，有意義的介入量，4538→4568 ticks，見 §4.2 修正後數字）**

| point | candidate h / v / Es / dist | baseline h / v / Es / dist |
|---|---|---|
| start | 4111 / 211.0 / 6381 / 1829 | 同 candidate（同一起點） |
| -40s | 3116 / 219.8 / 5580 / 1473 | 3068 / 217.1 / 5470 / 1289 |
| -20s | 4074 / 242.7 / 7017 / 3111 | 4084 / 242.2 / 7001 / 3121 |
| -10s | 3205 / 269.1 / 6817 / 3220 | 3246 / 269.4 / 6847 / 3260 |
| +0s（merge） | 2130 / 227.1 / 4822 / 390 | 2208 / 226.1 / 4843 / 369 |
| +20s | 2281 / 219.2 / 4814 / 2765 | 2337 / 213.5 / 4814 / 2753 |

start→merge：candidate dh=−2030／dKE/g=+286／dEs=−1759（100% 局 dEs<0）、
merge→+20s dEs=−1；baseline dh=−1988／dKE/g=+259／dEs=−1760、merge→+20s
dEs=−97。兩組 start→merge 的 Es 損失幾乎一樣（−1759 vs −1760），merge 後 20 s
candidate 損失更少（−1 vs −97）——方向上與「保留能量」的設計意圖一致，但 n=30、
單一 seed，差距也不到 100 m 的 Es，不足以下結論。

**self（n=30，介入量 3048→3060 ticks，見 §4.2 修正後數字）**

| point | candidate h / v / Es / dist | baseline h / v / Es / dist |
|---|---|---|
| start | 4111 / 211.0 / 6381 / 1829 | 同 candidate |
| -40s | 2473 / 299.7 / 7166 / 2755 | 同 candidate（同一數字） |
| -20s | 3530 / 268.5 / 6711 / 4839 | 3530 / 266.5 / 6699 / 4796 |
| -10s | 3623 / 219.4 / 5621 / 3364 | 3725 / 219.3 / 5634 / 3461 |
| +0s（merge） | 2915 / 195.8 / 5201 / 508 | 3056 / 195.6 / 5274 / 428 |
| +20s | 2906 / 212.9 / 5008 / 3088 | 2549 / 231.5 / 5129 / 3111 |

start→merge：candidate dh=−1743／dEs=−1676（93% 局 dEs<0）；baseline
dh=−1703／dEs=−1582。merge→+20s：candidate dEs=−42、baseline dEs=−45（幾乎
相同）。這裡 candidate 交會前反而損失略多一點 Es（−1676 vs −1582），與
turn_r6g 的方向相反——`self` 是雙方都跑同一套邏輯（候選 vs 候選、基準 vs
基準）互打，兩側的 hook/狀態機交互影響比單邊對戰複雜，不適合直接解讀成
「保留能量生效/失效」。

### 4.4 與 merge_break 的重疊統計

近似重算方式（`closure_rate ≈ -Δdistance_m/Δt` 逐 tick 有限差分；
`distance_m`／`a_own_pitch_deg`／`a_own_g_acc`／`a_elevator`／`mode_a` 都直接讀
CSV 既有欄位，不重跑模擬）：對 candidate 側每個對手的 `round_*.csv`，標記
「規則 4 條件會成立」的 tick，再與 `mode_a` 以 `"merge_break"` 開頭的 tick 做
交集。**18 個對手、540 局全部的重疊 tick 數＝0**。

抽查 merge_break 本身是否真的有觸發（排除「兩邊都沒事件所以重疊自然是 0」這種
假陰性）：

| 對手 | merge_break tick 數 | 全程 tick 數 |
|---|---|---|
| bfm_v0 | 5792 | 540000 |
| self | 24551 | 540000 |
| rl_v1 | 697 | 531974 |
| turn_r6g | 273 | 540000 |
| official_sac | 96 | 378391 |

確認 merge_break 真的有觸發（例如 `self` 有 24551 個 tick），但這些 tick 的幾何
（通常已經在 `time_to_cpa_s<6s` 且 `predicted_miss_m<150m` 觸發，距離遠低於
3000 m）跟 `merge_preserve_v2` 的武裝帶（3000–6000 m）幾乎不重疊，所以「讓位」
這個設計在本次 540 局資料裡沒有被真正考驗到——不是機制沒作用，是這批交戰場景
下兩個觸發窗口剛好錯開。

## 5. 限制

- 每個對手只有 1 個 seed、每格 10 局，信賴區間寬（同原 0929b 矩陣的限制）。
- merge_break 重疊統計是**近似值**：`closure_rate` 用 `-d(distance_m)/dt` 的逐 tick
  有限差分重算（CSV 沒有直接記錄 `_Geometry.closure_mps`），與 hook 實際讀到的
  相對速度投影值在劇烈轉彎時可能有小幅誤差；用途僅為粗估「讓位」實際影響到多少
  tick，不是精確審計。

## 6. 2026-10-04 verifier 審查修正（4 項，逐項附檔案:行號與突變測試結果）

全部修正都只動**標籤**（mode/event 字串、報告文字）或**新增測試/測試資料**，
沒有動使用者給的任何數值門檻、沒有動控制律邏輯、沒有動任何 hook 的 action
輸出——每一項都有測試證明「數值不變」，或用突變測試證明「抓得到對應的錯」。

1. **讓位測試補強**（原測試抓不到「merge_break 分支誤呼叫 hook」的突變）：
   - 新增 `tests/test_merge_preserve_v2.py:439`
     `test_merge_break_yields_even_when_hook_conditions_are_also_satisfied`，
     幾何用 verifier 給的數字（距離 3500 m、closure≈609.6 m/s、pitch=2、
     nz=5），斷言 `action[1] == -1.0`。
   - 突變驗證（記憶體內 monkey patch，未落地，取 `act()` 現有原始碼逐字複製
     後只加一行「merge_break 分支 return 前呼叫 hook、不加 mode 標籤」）：
     新測試 FAIL（`action[1]` 變成 `-0.5`）；舊測試
     `test_merge_break_branch_never_calls_the_hook`（`tests/
     test_merge_preserve_v2.py:418`，dist=200m）仍然 PASS——重現並確認了
     verifier 的診斷。

2. **計數漏算修正**（武裝與介入同一 tick 時，`self.event` 只能顯示
   `"mpv2_armed"`，介入沒被算進 `mpv2_limit`）：
   - 先讀 `tools/event_slicer.py:229-239`（`_column_event_mask`，`--event`
     查詢用精確字串相等）與 `tools/event_slicer.py:332-336`（`_mode_frac`，
     mode 的統計用子字串 `.str.contains`），確認拼接 event 字串
     （`"mpv2_armed+mpv2_limit"`）會弄壞既有的精確比對查詢，mode 後綴不會。
   - 修正：新增 `self._mpv2_limited`（bool，`arena/agents/bfm_v1.py:382`
     宣告、`arena/agents/bfm_v1.py:403` 在 `reset()` 重置、
     `arena/agents/bfm_v1.py:908` 在 hook 內每 tick 重置、
     `arena/agents/bfm_v1.py:940` 在規則 4 觸發時設為 True），`act()` 改讀
     這個獨立 flag 來決定要不要在 `mode` 加 `:limit` 後綴
     （`arena/agents/bfm_v1.py:1077-1078`），`self.event` 的指定邏輯完全不變
     （`arena/agents/bfm_v1.py:916-923`）。
   - 數值不變證明：新增 3 條測試
     （`tests/test_merge_preserve_v2.py:345,361,382`），其中
     `test_mode_limit_tag_fix_does_not_change_elevator_value`（`:382`）直接
     斷言「已武裝」vs「本 tick 剛武裝」兩種情況算出的 elevator 逐位元相同
     （`-0.8*(2.5/5.0)`），只有 `event` 標籤不同。
   - 重算 hook_stats（從既有 CSV 重算，沒有重跑模擬，方法見第 4.2 節）：
     全部 18 個對手、199 次武裝 tick，`limit_ticks_total` 由
     19759（exact）修正為 **19862**（+103 個「武裝與介入同一 tick」被補回），
     逐對手數字見第 4.2 節表；`armed_ticks_missing_baseline_row` 全對手為
     0（沒有比對不到 baseline 同 tick 的情況）。

3. **報告修正 4 處**：已在第 0/4.1/4.1a/4.3/4.3a 節更新——
   - (a) 第 4.3 節：`turn_r4g` 不是「逐點完全相同」，3 個距離格（3000/6000/
     9000 ft）各 10 局、合計 30 局全部都有合格 merge 可比對，其中只有
     3000 ft 的 `round_2`/`round_3` 兩局的 Es 差約 0.56～0.62 m（candidate
     略低），其餘 28 局逐欄位元完全相同；margin 差平均 −1.77（既有 §4.1
     表已有這個數字）。（本項原稿一度誤寫成「9000ft 僅 2 局有合格 merge」，
     是終端機單次大量輸出被截斷造成的誤讀，已用 Python 重新逐列讀出
     `rounds.csv` 全部 60 列訂正，見第 4.3 節內文。）
   - (b) 第 4.1 節：補上 `official_sac` 6000 ft `round_7.json`
     （candidate `reason="crash", winner="a"`；baseline
     `reason="timeout", winner="a"`）。
   - (c) 第 4.3a 節：加入 verifier 提供的分岔統計（113/540 局分岔、198 次
     kill 全部在無分岔的局、`rl_v3` 6000ft round_9 有 45 個 elevator 不同的
     tick 但無分岔，推測 FCS 截斷未實證），明確標註「verifier 提供，本報告
     未獨立重算」。
   - (d) 第 4.1a 節：加入全部 18 個對手的 cone_any／t_att 對照表（例：
     `bfm_v0` cone_any 1/2、t_att 0.033/0.900 s）。

4. **開關關閉測試改成凍結 golden 比對**（原測試是「新程式預設值」對「新程式
   明確 False」的自我比對，對「只在關閉時改動行為」的突變是瞎的）：
   - 新增凍結資料 `tests/fixtures/mpv2_switch_off_golden_actions.csv`
     （901 行＝1 個 header＋900 tick，`V1_BASE_0929b` vs `BfmV0Agent`、
     seed=0、15 s 回合，由本次驗證通過的程式碼人工產生一次並凍結，只在使用者
     核准的控制律變更讓它過期時才手動重新產生）。
   - 新增 `tests/test_merge_preserve_v2.py:136`
     `test_switch_off_matches_frozen_golden_fixture_bit_for_bit`，比對新鮮
     跑出來的動作序列跟這份凍結檔逐列逐欄相同。
   - 突變驗證（記憶體內 monkey patch，未落地，`act()` 現有原始碼逐字複製後
     在 `merge_preserve_v2` 開關關閉的路徑加一行 `elevator *= 0.9`）：舊的
     自我比對測試
     `test_switch_off_matches_default_v1_base_0929b_bit_for_bit`
     （`tests/test_merge_preserve_v2.py:90`）仍然 PASS（兩條 False 路徑被
     同樣乘 0.9，還是互相相同）；新的 golden-fixture 測試 FAIL（第 1 個
     tick 就從 `0.1408605661` 變成 `0.1267745095`）——證明新測試有咬到，
     舊測試沒有。

**全專案 pytest 最終結果**（`.venv/Scripts/python.exe -m pytest -q`，修正後
完整重跑）：

```
........................................................................ [ 16%]
........................................................................ [ 32%]
........................................................................ [ 48%]
........................................................................ [ 64%]
........................................................................ [ 80%]
........................................................................ [ 96%]
..................                                                       [100%]
450 passed in 250.72s (0:04:10)
```
