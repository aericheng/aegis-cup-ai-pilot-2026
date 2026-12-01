# tools/event_slicer.py：事件切段分析

對「考官型」對手（使用者自己寫的反應式靶機，觸發特定幾何條件就做特定機動）測我方控制律時，只看勝負不夠——要能量測**觸發事件之後 N 秒內**我方表現如何。這個工具只做量測，**不含任何對手或我方控制律**；它只讀 `arena/logging.py` 的 CsvWriter 已經寫好的 round CSV，切出事件前後的時間窗，算一串診斷指標。

`arena/match.py`／`arena/logging.py`／`arena/mode_label.py` 另外新增了一條「事件欄管道」（見下），讓任何 agent 都能選擇性地把自己的狀態標進 CSV；`tools/event_slicer.py` 可以吃這個欄位，也可以完全不靠它、純從既有幾何欄位推導事件。兩者互不依賴。

## 1. 事件欄管道（給寫靶機／寫 agent 的人）

任何 `Agent`（含被 `SafetyWrapper` 包住的）只要在 `act()` 裡設定一個 `self.event` 屬性（`str`，或 `None` 代表這個 tick 沒事件），`arena/match.py` 每 tick 就會把它寫進 round CSV 的 `a_event`／`b_event` 欄（A、B 兩側各一欄，沒設就是空字串）：

```python
class ExaminerAgent(Agent):
    def act(self, obs):
        if self._about_to_break():
            self.event = "break_turn"
        else:
            self.event = None
        return action
```

- `a_event`／`b_event` 是繼 `mode_a`／`mode_b` 之後再新增的兩個**尾端**欄位（CsvWriter 的 header 順序：…→`mode_a`→`mode_b`→`a_event`→`b_event`），既有欄位的順序/內容完全不受影響——不帶 `.event` 屬性的 agent（`straight`、`official_sac`、`bfm_v0`、`bfm_v1`、`udp_bridge`）兩欄永遠是空字串。
- 若 agent 被 `SafetyWrapper` 包住（例如 `SafetyWrapper(MyTargetAgent())`，`arena/cli.py`／`tools/compare_agents.py` 的 `safe_official_sac` 就是這樣接的），事件會穿透 wrapper 讀到內層 agent 的 `.event`（`arena/mode_label.py` 的 `_tick_event`，沿 `.inner` 往內找，寫法跟 `SafetyWrapper` 自己用 `getattr(self.inner, "mode", "")` 偷看內層 `.mode` 的方式一致）。`SafetyWrapper` 本身不需要也沒有被修改。
- `event` 是純字串標籤，沒有語意限制；要配合哪個謂詞/值由寫 agent 的人自己定，`event_slicer.py` 的 `col`／`col=value` 事件來源就是讀這兩欄。

## 2. 事件來源語法（`--event`）

兩種來源，`--event` 傳一個字串，`event_slicer.py` 自動判斷是哪一種：

### (i) CSV 事件欄

- `<欄名>`：該欄「空字串 → 非空字串」的上升緣（例如 `--event b_event`，任何非空值都算一次事件）。
- `<欄名>=<值>`：該欄「變成等於這個值」的上升緣（前一 tick ≠ 值、這一 tick ＝值），例如 `--event b_event=break_turn`。`<欄名>` 不限 `a_event`／`b_event`，CSV 裡任何欄都可以當事件來源（例如 `mode_a=safety:ground`）。

### (ii) 內建幾何謂詞（從既有 CSV 欄推導，不重算 TA/AA——直接讀 referee 自己寫的 `ta_a_deg`／`aa_a_deg`／`ta_b_deg`／`aa_b_deg`／`distance_m` 欄，保證跟裁判定義一致）

| 謂詞 | 觸發時機 | 備註 |
|------|----------|------|
| `cone_entry` | 我方進入攻擊包絡（referee 的 in-cone 定義：`\|TA\|<=cone_half_angle_deg` 且距離落在 `attack_min/max_range_ft` 之間，`ArenaConfig` 預設 1°／500–3000 ft）的上升緣 | 跟裁判判 kill 用的同一個條件，不是單純角度閾值 |
| `cone_exit` | 同上條件的下降緣（離開包絡） | |
| `range_lt:<m>` | 距離首次小於 `<m>` 公尺的上升緣 | 純距離閾值，跟 `cone_entry` 的 1°/500–3000ft 定義無關，給你自訂任意公尺數探索用 |
| `closure_gt:<mps>&range_lt:<m>` | 「接近速度 > `<mps>` 公尺/秒」且「距離 < `<m>` 公尺」同時成立的上升緣 | `closure_mps` 由本工具從連續兩 tick 的 `distance_m` 差分／dt 算出（正值＝正在接近），不在原始 CSV 裡 |
| `ta_lt:<deg>&range_lt:<m>` | 「`\|我方 TA\|` < `<deg>` 度」且「距離 < `<m>` 公尺」同時成立的上升緣 | 自訂角度/距離雙門檻，跟官方 1° 攻擊錐定義無關 |
| `merge` | 兩機距離的每一個局部極小值（`d[i]<d[i-1]` 且 `d[i]<=d[i+1]`） | 「錯身／最近接近點」；一局可能不只一次（見下方限制） |

`&` 只做 AND；多個 `&` 子句都要同時成立。謂詞本身不分邊，但 `cone_entry`/`cone_exit`/`ta_lt`/`closure_gt` 是對 `--side` 指定的那一邊算的（TA 用 `ta_{side}_deg`）。

## 3. CLI

```
.venv/Scripts/python.exe tools/event_slicer.py \
    --runs runs/eg-cas340-0929b-s0-2026-10-04/candidate runs/eg-cas340-0929b-s1-2026-10-04/candidate \
    --side a \
    --event cone_exit \
    --windows 3,5,10 \
    --out runs/analysis/cone_exit \
    --group-by opponent
```

- `--runs`：一个或多个目录，**遞迴**搜尋其下所有 `round_*.csv`（`rglob`）。每個找到的 CSV 推回三個欄位：`run`＝該目錄在 `--runs` 裡原樣的字串（同名但不同 seed 的目錄，例如 6 個 `.../s{0..5}-.../candidate`，靠這個字串本身互相區分，不靠猜路徑深度）；`opponent`＝該 CSV 的父目錄相對這個 `--runs` 目錄的路徑（CSV 直接在 `--runs` 目錄下時為空字串；本倉庫的對手評測結構是 `<run>/<opponent>/round_N.csv`，`opponent` 會是 `safe_official_sac_3000ft` 這類名字）；`round`＝檔名裡的數字。
- `--side`：`a` 或 `b`，哪一邊是「我方」（預設 `a`）。
- `--event`：見上節。
- `--windows`：逗號分隔的秒數清單，每個事件各切一次窗，輸出裡每個 (事件, 窗口) 是一列。
- `--out`：輸出目錄，寫 `events.csv`（逐事件逐窗口一列）與 `summary.md`（每個窗口一張表，含中位數/p25/p75，比例型指標另列比例）。
- `--group-by`：`opponent`（預設）／`run`／`none`，`summary.md` 除了 ALL 欄還會按這個維度分欄。

## 4. 指標定義（`events.csv` 欄位）

每列＝一個 (事件, 窗口) 組合，窗口定義為 `[t_event, t_event + window_s]`（含頭尾，事件當下那個 tick 算進窗內）。

識別欄：`run`、`opponent`、`round`、`side`、`event_source`、`event_index`（CSV 內 0-based 列位）、`event_tick`、`event_time_s`、`window_s`。

| 欄位 | 定義 |
|------|------|
| `window_actual_s` | 窗口實際涵蓋的秒數（回合在窗口結束前就打完時 < `window_s`） |
| `window_truncated` | `window_actual_s < window_s`（回合提早結束，窗口被截斷） |
| `init_distance_m` | 該回合第 1 個 tick 的 `distance_m`（整局初始距離，跟窗口無關，方便事後依距離分組） |
| `ta_start_deg`／`ta_end_deg`／`ta_max_deg`／`ta_delta_deg` | 我方 `ta_{side}_deg` 在事件當下、窗口結束當下、窗口內最大值，以及 `end − start`（referee 的 TA 定義本身是 0–180° 的非負夾角，不用再取絕對值） |
| `cone_time_s`／`cone_frac` | 窗口內我方在攻擊包絡（`cone_entry`/`cone_exit` 用的同一個 in-cone 條件）內的秒數／佔窗口的比例 |
| `started_in_cone` | 事件當下那個 tick 我方是否已在包絡內（`cone_exit` 事件照定義一定是 False——離錐的瞬間剛好已經不在錐內；`cone_entry` 事件一定是 True） |
| `left_cone`／`left_cone_time_s` | 窗口內我方是否（之後）離開包絡、以及第一次離開的時刻（相對事件時間，秒）；從沒離開（或一開始就不在裡面）則 `left_cone=False`、時間留空 |
| `overshoot`／`overshoot_time_s` | 見下方「overshoot 定義」；窗口內第一次發生的時刻，沒發生則留空 |
| `countered`／`countered_time_s` | 對方是否在窗口內進入「對方攻擊我方」的包絡（`ta_{opp}_deg` 版的同一個 in-cone 條件，即「反咬」）；首次發生時刻 |
| `mode_ground_frac`／`mode_alt_no_dive_frac`／`mode_alt_hard_climb_frac`／`mode_g_limit_frac`／`mode_speed_floor_frac` | 窗口內 `mode_{side}` 欄「包含這個子字串」的 tick 佔比（子字串比對，不是精確列舉——`mode_a` 本身是 `+`-join 的多標籤字串或 `safety:<rule>`，見 `arena/mode_label.py`） |
| `min_alt_m` | 窗口內我方最低高度（`{side}_own_alt_ft` 換算公尺） |
| `closure_median_mps` | 窗口內 `closure_mps`（本工具算的接近速度，正值＝接近）中位數 |
| `nz_abs_max` | 窗口內 `{side}_own_g_acc`（即 obs[14]，host 慣例：拉桿為正）絕對值最大值 |

### overshoot 定義與限制

**定義**：距離 < 1500 m 的情況下，對方的 aspect angle（`aa_{side}_deg`，即referee 算的「我方」AA，語意是「我方相對對方 3-9 線的位置」：0°＝我方在對方正後方尾追、180°＝我方在對方正前方）從 < 90° 跨到 ≥ 90°——也就是我方從對方的後半球（尾追位置）飛過了對方的 3-9 線、衝到前半球去,是典型的「衝過頭」。實作上找「`aa_{side}_deg` 上一 tick <90 且這一 tick >=90」且「這一 tick `distance_m`<1500」同時成立的第一個 tick。

**限制**：
- 只看「有沒有跨過 90°」這一個 tick 的瞬間距離，不要求跨越前後全程都 <1500 m；窗口外的跨越不算（只看 `[t_event, t_event+window_s]` 內）。
- 1500 m／90° 兩個數字是寫死的（`OVERSHOOT_RANGE_M`／`OVERSHOOT_AA_DEG`），不是 CLI 參數；要測別的門檻目前得改程式常數。
- AA 本身用 `aa_reference="attitude"`（`ArenaConfig` 預設、跟裁判一致）算，即用對方姿態軸而非速度向量——這是 referee 自己 CSV 欄位的定義，不是這個工具另外選的。

### `merge` 的限制

`merge` 找距離序列的**每一個**局部極小值，不是「只找第一次」；正常一局只會錯身一次，但如果雙方距離曲線因為戰術動作在同一次接近裡小幅起伏（例如繞圈追逐時距離暫時回升又下降），可能被切成多個 `merge` 事件。沒有做平滑/去抖動。

### `countered`／`cone_entry`／`cone_exit` 的 in-cone 定義

這三者共用同一個「攻擊包絡」判斷：`|TA| <= cone_half_angle_deg` 且 `attack_min_range_ft <= 距離 <= attack_max_range_ft`（換算公尺），常數來自 `ArenaConfig()` 預設（1°、500–3000 ft），跟 `arena/referee.py` 判 kill 用的條件完全一樣（本工具直接 import `arena.config.ArenaConfig` 與 `arena.geometry`，不重新寫一份常數）。`range_lt`／`ta_lt`／`closure_gt` 這三個自訂謂詞**不**套用這組常數，是獨立的使用者自訂閾值。

## 5. 已知限制

- 只讀 CSV，不讀 ACMI/JSON；`distance_m`／`ta_*_deg`／`aa_*_deg` 全部直接取自 CSV 既有欄位（即 referee 算好的值），本工具不重新從原始 ICD obs 推導幾何——如果以後要分析的量 CSV 裡沒有，要嘛擴充 `arena/logging.py` 的 `_METRIC_KEYS`（不在本工具範圍內），要嘛自己从 `a_own_*`/`b_own_*` 欄位另外算。
- `closure_mps` 用「這一 tick 與上一 tick 的 `distance_m` 差 / dt」，`dt` 用整個回合 `t` 欄的中位數差估計（對固定 60 Hz 的 round CSV 等於 1/60 s）；第一個 tick 沒有上一筆可比，值是 NaN。
- 大型 round CSV（本倉庫常見 ~14 MB/90 欄）用 `pandas.read_csv(usecols=...)` 只讀分析需要的欄位，單檔約 0.05–0.1 s；`--runs` 底下檔案很多時仍是線性時間，沒有平行化。
- `events.csv`／`summary.md` 的數值格式化用 3 位有效數字（`_fmt`），原始精度仍在 `events.csv` 裡（pandas 預設寫出全精度浮點數，只有 `summary.md` 的顯示做了捨入）。
- 本工具完全不含、也不應該含任何控制律——它不會建議、調整或實作任何一方的機動邏輯，只負責把既有 round CSV 切段、算指標。

## 6. 範例輸出

```
.venv/Scripts/python.exe tools/event_slicer.py \
    --runs runs/eg-cas340-0929b-s{0..5}-2026-10-04/candidate \
    --side a --event cone_exit --windows 3,5 \
    --out <out-dir>

.venv/Scripts/python.exe tools/event_slicer.py \
    --runs runs/eg-cas340-0929b-s{0..5}-2026-10-04/candidate \
    --side a --event "ta_lt:5&range_lt:1500" --windows 3,5 \
    --out <out-dir-2>
```

`<out-dir>/events.csv` 每列一個 (事件, 窗口)；`<out-dir>/summary.md` 每個 `window_s` 一張表，`ALL` 欄＋依 `--group-by`（預設 `opponent`）分欄。
