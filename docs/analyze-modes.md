# tools/analyze_modes.py：模式切換診斷分析工具

對我方規則式 agent（`arena/agents/bfm_v1.py`，具名 preset `V1_BASE_0929b`）而言，每個 tick 都會輸出一個模式標籤（CSV 欄位 `mode_a`/`mode_b`，定義見 `docs/bfm-v1-scaffold.md` 第 2 節）。使用者自己調整模式切換門檻（寫在 `arena/agents/bfm_v1.py` 裡）時，需要資料佐證「門檻實際在什麼幾何條件下觸發」「觸發後停留多久」「有沒有來回跳動」——這個工具只做這件事。

**本工具只做統計量測，不包含、也不提出任何控制律或門檻數值的修改建議**；它不執行模擬，只讀既有的 `round_*.csv`（`arena/logging.py` 的 `CsvWriter` 輸出）與 `round_*.json`（回合結果）。

可重用程式碼（直接 import，非重寫）：`tools/kill_funnel.py` 的 `classify_round`（擊殺／進錐未成／未進錐三分類）與 `find_segments`（布林遮罩的連續 True 段落，用來找攻擊錐內的連續區段）。

## 1. 「我方是哪一側」的假設

`tools/eval_gate.py` 的文件已明定：不論在 `<run>/candidate/...` 還是 `<run>/baseline/...` 底下，受測 agent（`candidate_spec`／`baseline_spec`）永遠是 **side "a"**，對手永遠是 side "b"（`tools/eval_gate.py` 開頭 docstring："Per-cell metrics (side "a", same convention as `compare_agents.py`)"）。因此 `--side` 預設 `a`，這對 `candidate/` 與 `baseline/` 兩個子目錄都成立，不需要分別處理。

`--runs` 給整個 run 根目錄（例如 `runs/mx-0929b-self-s0-2026-10-04/`）時，本工具會遞迴找出 `candidate/` 與 `baseline/` 底下**全部**的 `round_*.csv`（不會自動只挑 `candidate/`）——因為 `baseline_spec` 目前固定是 `bfm_v0`（`arena/agents/bfm_v0.py` 沒有自己的 `self.mode`，`mode_a`/`mode_b` 只在 `SafetyWrapper` 介入時才非空，見 `arena/mode_label.py`），兩種 agent 的模式資料都有意義：candidate 側看 `V1_BASE_0929b` 的完整模式序列，baseline 側則只看得到 safety 覆寫層的行為。輸出表格一律帶 `variant` 欄（`"candidate"`／`"baseline"`／空字串）分辨，`--group-by` 也可以加 `variant` 當分組維度。

`--side b` 技術上可用（統計會改成讀 `mode_b`/`ta_b_deg`/`b_own_*`），但 `tools.kill_funnel.classify_round` 本身的三分類定義**永遠**是以 side a 的 `reason`/`winner`/`scores.a.t_att_s` 判斷（該函式本來就是這樣寫的，import 進來原樣用，不另外改寫），所以 `--side b` 時報告裡的 `result` 欄仍然是「side a 的回合結果」，跟 `--side` 選的模式統計側可能不是同一側——只有在分析 side a 時兩者才一致。這是直接重用既有函式帶來的限制，已在此記錄。

## 2. CLI

```
.venv/Scripts/python.exe tools/analyze_modes.py \
    --runs runs/mx-0929b-self-s0-2026-10-04 \
    --side a \
    --chatter-window-s 1.0 \
    --fail-window-s 5.0 \
    --out runs/analysis-modes-2026-10-04/self \
    --group-by opponent,result
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `--runs` | 必填 | 一個或多個 run 目錄；可以是字面上存在的目錄，也可以是 glob pattern（用 `glob.glob` 展開，例如 `runs/mx-0929b-*-s0-2026-10-04`）。每個解析出的目錄底下遞迴（`rglob`）找 `round_*.csv`，並要求同名 `round_*.json` 必須存在（找不到就直接報錯，不吞掉）。 |
| `--side` | `a` | 哪一側是「我方」。見第 1 節的限制。 |
| `--chatter-window-s` | `1.0` | 來回跳動（chattering）的時間門檻，見第 4 節定義。 |
| `--fail-window-s` | `5.0` | 失敗歸因（第 4 節 `failure_window.csv`）前後各看多少秒。 |
| `--out` | 必填 | 輸出目錄：6 個 CSV＋`report.md`。 |
| `--group-by` | `opponent,result` | 逗號分隔，`report.md` 第 6 節的分組維度，可選 `opponent`／`result`／`run`／`variant`／`none`。 |
| `--top-k` | `15` | `report.md` 每張表最多顯示幾列（完整資料都在對應的 CSV 裡，這個參數只影響 markdown 顯示長度）。 |

## 3. 1-tick 對齊規則（obs/metric 錯位）

沿用 `docs/diagnosis-0929b-energy.md` §0 已驗證過的規則：CSV 同一列（第 `i` 列）的 `a_*`/`b_*` **obs** 欄位（含 `mode_a`/`mode_b`，即該 tick 的決策）是**施加動作前**的狀態；同一列的 referee **metric** 欄位（`distance_m`、`ta_a_deg`、`aa_a_deg`...）是**施加動作、模擬步進後**的狀態。因此第 `i+1` 列的 obs/mode，才是對第 `i` 列那個 metric 描述的物理瞬間做出的實際回應。

套用到「模式第一次變成 M，出現在第 `idx` 列」這個轉移事件：

- 我方自身的量（`own_vt_fps`／`own_alt_ft`／`own_nz_abs`）取**第 `idx` 列**的 obs——這是促成這個決策的輸入。
- 對手相對幾何量（`distance_m`／`ta_deg`／`aa_deg`）取**第 `idx-1` 列**的 metric——這是跟上面那組 obs 同一個物理瞬間的 referee 量測。

`tests/test_analyze_modes.py::test_transition_count_and_1tick_alignment` 用人工序列驗證了這個對齊（distance/ta 故意跟 idx 位置的值不同，確認程式讀的是 `idx-1` 而非 `idx`）。

**例外**：第 4 節「`failure_window.csv`」的「前後 N 秒模式占比」統計是在數秒長的視窗上算模式組成比例，直接用未位移的 `mode` 欄位——單一 tick（1/60 s）的位移在秒級視窗統計上可忽略，這裡不做位移，已在程式與本文件中註明為簡化假設。

## 4. 輸出檔案與欄位定義

### `rounds.csv`（一列一局）

識別欄：`run`／`variant`／`opponent`／`dist_ft`／`round_idx`／`round_key`／`side`。`result`＝`classify_round` 的三分類之一（`kill`／`nokill_cone`／`never_cone`）。`n_ticks`／`round_duration_s`（＝`n_ticks * ArenaConfig().dt`，用實際列數而非固定 300 s，提早結束的局會反映在這裡）。`n_segments`／`n_transitions`／`n_chatter`：這一局的模式段落數／轉移數／來回跳動數。`reason`／`winner`：原始 `round_*.json` 的值。

### `occupancy.csv`（一列一個模式段落）

每一列是一次連續停留在同一個模式值的區段（`tools.analyze_modes.mode_segments`：對 `mode_{side}` 欄位做「跟前一 tick 不同就是新段落」的切分，`mode_a`/`mode_b` 空字串顯示為 `(none)`，但這只是顯示用；內部仍視為一個合法的模式值）。欄位：`mode`、`n_ticks`、`duration_s`、`round_duration_s`。

- **時間占比**＝該模式所有段落 `duration_s` 加總 / 該群組全部局的 `round_duration_s` 加總（每一局的 `round_duration_s` 只算一次，不會因為切成很多段落而重複計入——同一局內所有模式的時間占比相加＝1，`tests/test_analyze_modes.py::test_occupancy_time_fraction_sums_to_one` 驗證過）。
- **進入次數**＝該模式的段落數（`groupby("mode").size()`）。
- **停留時間分布**＝該模式全部段落 `duration_s` 的中位數／P10／P90（pooled，跨局合併）。

### `transitions.csv`（一列一次模式轉移）

每一局內，相鄰兩個段落之間算一次轉移（`from_mode`→`to_mode`），`idx`＝新段落第一個 tick 的列位置（0-based）、`t`＝該 tick 的時間。`distance_m`／`ta_deg`／`aa_deg`／`own_vt_fps`／`own_vt_kts`／`own_alt_ft`／`own_nz_abs`＝第 3 節定義的「轉移當下狀態快照」（`aa_deg` 在來源 CSV 沒有 `aa_{side}_deg` 欄時填 `NaN`，不會中斷）。

- **轉移矩陣**＝對 `(from_mode, to_mode)` 分組計數（`report.md` 第 2 節；完整矩陣在這個 CSV 裡，`groupby(["from_mode","to_mode"]).size()` 即可重算）。
- **轉移當下狀態快照分布**＝對 `(from_mode, to_mode)` 分組後，各量測欄位的中位數／P10／P90（`report.md` 第 4 節）。

### `chattering.csv`（一列一次來回跳動）

定義：在同一局裡，對轉移序列做**不重疊**（non-overlapping）掃描——若轉移序列出現 `X→Y`（某次轉移）接著 `Y→X`（緊接著下一次轉移），且這兩次轉移的 `t` 相差 `<= --chatter-window-s`，就算一次來回跳動（`elapsed_s`＝停留在 `Y` 的時間，即兩次轉移的時間差；因為起點已經在 `X` 裡，這段時間就是「離開又回來」總共花的時間）；**算完這一次之後，這兩次轉移都視為已消耗，下一次掃描從再下一次轉移開始**，不會讓同一次轉移被算進兩個不同的來回跳動事件裡。

這點很重要：連續的 `A B A B A` 這種逐段交替，如果每個相鄰的轉移對都獨立判斷（不排除重疊），會把中間的轉移重複用到——`A→B→A` 用掉了「進 B」與「出 B」這兩次轉移,若接著又拿「出 B」這次轉移去跟下一次「進 A」配對算成第二次來回跳動,`A→B→A→B→A` 這種 5 段序列就會從「2 次不重疊的來回跳動」被錯算成「3 次」，而更長的連續交替序列（例如 `safety:speed_floor` 跟基底模式逐 tick 來回）會被錯算到接近兩倍。**本工具的計數方式是不重疊的**：上面例子（5 段、4 次轉移）只算 2 次。

欄位：`from_mode`（即 X）、`via_mode`（即 Y，短暫停留的那個模式）、`pair`（`"min(X,Y)|max(X,Y)"`，依字串排序的無序對鍵）、`t_leave`／`t_return`／`elapsed_s`，以及離開與返回那一刻的 `distance_m`/`ta_deg` 快照（§3 的 1-tick 對齊，取各自轉移的快照值）。`report.md` 第 3 節用「離開當下」（`_at_leave`）的中位數代表「發生時的距離／TA」，並且**依 `pair` 這個無序對合併顯示**（從 X 來回到 Y、跟從 Y 來回到 X，本質是同一種「X 跟 Y 之間來回跳動」的現象，不分方向分開列兩列；`chattering.csv` 裡仍保留 `from_mode`/`via_mode` 的方向明細,只有 `report.md` 的彙總表合併)。

限制：只偵測 `X→Y→X` 兩段式來回；`X→Y→Z→X`（三段以上才繞回原模式）不算,因為那已經不是單純的「門檻抖動」而是真的經過了第三個狀態；不重疊掃描也代表如果同一局裡 `X↔Y` 連續抖動很多次，相鄰兩次來回跳動之間不會共用轉移，但也因此一個很長的連續交替序列最多只能算出「轉移數 / 2」次，不是「轉移數 - 1」次。

### `failure_window.csv`（一列一個 (回合, 錐點, 模式) 組合）

僅統計 **非擊殺回合**（`result != "kill"`）。兩種「最接近進錐的時刻」錐點（anchor）：

- `ta_min`：整局 `ta_{side}_deg` 最小值所在的 tick（`np.argmin`，並列取第一個）。
- `range_entry`：第一次進入 500–3000 ft 射程帶（`ArenaConfig().attack_min_range_ft`/`attack_max_range_ft` 換算公尺，與 `arena/referee.py` 判 kill 用的同一組常數）的 tick；整局都沒進過射程帶時，寫一列 `mode="(anchor_not_reached)"`、`frac_in_window=1.0` 佔位，不靜默跳過。

每個錐點前後各 `--fail-window-s` 秒（`anchor_idx ± round(window_s * 60)` tick，邊界截斷），統計這段視窗內 `mode` 欄每個值的 tick 數與占比（`frac_in_window`，同一個 (round, anchor) 組合的所有 `frac_in_window` 加總＝1，`tests/test_analyze_modes.py::test_cone_exit_mode_and_failure_window_anchors` 驗證過）。

### `cone_exit.csv`（一列一局，僅統計曾進過錐的局，**不限非擊殺局**）

攻擊錐定義與 `tools/kill_funnel.py`／`arena/referee.py` 相同：`|TA|<=1°` 且 `500<=距離<=3000 ft`。用 `find_segments`（直接 import `tools.kill_funnel.find_segments`）找出整局在錐內的連續區段；取最後一段的最後一個 tick（記為 `exit_idx`，這是 referee **metric** 欄位還顯示「在錐內」的最後一列）。

依 §3／`docs/diagnosis-0929b-energy.md` §0 的 1-tick 對齊規則：`in_cone` 遮罩是用 `distance_m`／`ta_deg` 這兩個 **metric** 欄位算出來的（第 `exit_idx` 列，施加動作、步進後的狀態），而對這個物理瞬間做出**實際回應**的 `mode` 是第 `exit_idx+1` 列（下一列的 obs/決策）——所以 `mode_at_last_cone_exit` 讀的是 `exit_idx+1` 列的 `mode_{side}`，不是 `exit_idx` 列自己的值。例外：若這一段在錐內的區段一路延續到整局最後一列（`exited_before_round_end=False`，即 `exit_idx` 已經是最後一列，沒有第 `exit_idx+1` 列可讀），就直接退回用 `exit_idx` 自己的 `mode`（沒有位移可做）。`exited_before_round_end`＝這段是否在局結束前就已經離開（`False` 表示整局結束時仍在錐內，例如擊殺或計時結束瞬間仍在錐內，這種情況沒有真正的「離開」可報，`mode_at_last_cone_exit` 也因此沒有位移）。

## 5. `report.md` 結構

1. 模式時間占比與停留時間——**預設依 `variant`（`candidate`／`baseline`）分開列表，不合併**（`candidate` 是 `V1_BASE_0929b`、`baseline` 是 `bfm_v0`，兩個是不同的 agent，混在一起統計會失真；只有單一 variant 時只顯示一張表），每個 variant 底下前 `--top-k` 名，依時間占比排序
2. 模式轉移矩陣（次數）——同樣預設依 `variant` 分開,每個 variant 前 `--top-k` 名
3. 來回跳動（chattering，不重疊計數,見第 4 節定義）——同樣預設依 `variant` 分開,每個 variant 前 `--top-k` 名,依次數排序,附中位數停留秒數與「離開當下」距離／TA 中位數,且同一無序對（§4）已合併方向
4. 轉移當下狀態快照（前 `--top-k` 個轉移對，每個量測欄位給中位數＋P10/P90；這一節目前不分 variant，仍是 pooled）
5. 失敗歸因：5a／5b 是兩種錐點前後視窗的模式占比（僅非擊殺局），5c 是每局最後離開錐時的模式（全部局）
6. 依 `--group-by` 分組（預設 `opponent,result`，可自行加 `variant`）：回合數分佈表，以及分組版的表 1／表 2

所有數字格式化用 3 位有效數字（`_fmt`，跟 `tools/event_slicer.py` 同一慣例），完整精度都在對應 CSV 裡。

## 6. 已知限制

- 只讀 CSV／JSON，不讀 ACMI；模式段落切分純粹是「跟前一 tick 字串是否相同」，不做任何平滑或去抖動——`mode_a` 本身可能因為某個 hook 的布林條件每 tick 翻轉而產生大量 1-2 tick 的短段落（真實資料裡確實看到，例如 `safety:speed_floor` 跟基底模式之間逐 tick來回），這是資料本身的行為，本工具只誠實統計，不判斷「這樣正常不正常」。
- `aa_deg` 只有來源 CSV 有 `aa_{side}_deg` 欄時才填值，沒有就是 `NaN`（不中斷、不報錯）。
- `--runs` 傳入 glob pattern 時，`rounds.csv` 的 `run` 欄會是每個展開後的實際目錄字串，不是原始 pattern——跟字面目錄輸入時「`run`＝使用者給的字串本身」不同，使用 `run` 分組時留意這個差異。
- 本工具完全不含、也不應該含任何控制律或門檻邏輯——它不會建議、調整或實作任何一方的模式切換門檻，只負責把既有 round CSV 切段、算統計量。
