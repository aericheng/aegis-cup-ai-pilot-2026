# 對手狀態預測器離線評估框架（`tools/eval_predictor.py`）

> 本文件只描述評估框架本身（介面、CLI、座標系、分組/對齊假設），**不包含任何預測模型／導引律／控制律的建議**。框架唯一附帶的預測器是 `tools/predictors/hold_last.py`——一個「零階保持」空模型，只用來當基準對照，不是範例解法。預測邏輯一律由使用者自己的 `--predictor` 檔案提供。

## 1. 動機

評估「我方 agent 對敵機未來狀態的預測有多準」：拿既有錄好的回合 CSV（`arena/logging.py` `CsvWriter` 輸出），把預測器在當下能拿到的資料餵進去，跟 horizon 之後 CSV 裡的真值比對、打分。不跑新的模擬，不碰 `arena/`、`player/`、既有 `tools/`。

## 2. 要寫的 `Predictor` 介面

```python
class Predictor:
    def reset(self) -> None: ...
    def update(self, obs: np.ndarray, t_s: float) -> None: ...
    def predict(self, horizon_s: float) -> dict: ...
```

- `reset()`：每個 (round, side) 評估開始前呼叫一次，清空內部狀態。
- `update(obs, t_s)`：`obs` 是 `shape=(26,)` 的 `float64`，**跟真實比賽 `Agent.act(obs)` 收到的 26 維 ICD 向量一模一樣**（own[0:20] + enemy[20:26]，`arena/sim.py:42-52` `OBS_ICD_KEY_NAMES` 順序；單位呎/fps/度，見 `docs/bfm-v1-control-reference.md` §1）。框架只會從 CSV 選出被評估那一側的 `{a,b}_<OBS_ICD_KEY_NAMES 欄名>` 欄位組成這個向量，不會夾帶任何其他欄位（裁判量測欄、對手內部狀態、未來資料）。`t_s` 是這筆觀測的模擬時間（CSV 的 `t` 欄）。
- `predict(horizon_s) -> dict`：至少要有 `"enemy_pos_ned_m"`（`shape=(3,)`，NED 公尺，見 §3 座標系）。可選附 `"enemy_vel_ned_mps"`。**語意**：預測「以最近一次 `update()` 收到的資料為基準，`horizon_s` 秒之後」敵機的狀態——`predict()` 不會被告知「現在真實時間」，因為介面本身沒有這個參數（框架也不會額外塞給它），所以任何預測器唯一能依賴的時間基準就是它自己上次 `update()` 拿到的 `t_s`。

框架一律還會同時餵同一份資料給 `tools/predictors/hold_last.py`（零階保持：預測位置＝最近一次觀測到的敵機位置，不管 `horizon_s` 多大），用來算「相對 hold-last 改善 %」。

## 3. 座標系（重要，請照這個寫 `predict()` 的回傳值）

`enemy_pos_ned_m` 是 **NED（North-East-Down）公尺，原點＝最近一次 `update()` 收到的那筆資料裡，本機（own）當下的經緯度**；垂直分量 `down = -alt_m`（絕對高度，不是相對本機高度的差）。這跟 `arena/agents/bfm_v1.py` `compute_geometry` 既有的 `own_pos_ned`/`enemy_pos_ned` 慣例完全一致（`docs/bfm-v1-control-reference.md` §4），都是直接呼叫既有、未修改的 `arena.geometry.latlon_alt_to_ned_m(lat_deg, lon_deg, alt_m, origin_lat_deg, origin_lon_deg)`。

框架評分時，也是用**同一個原點**（最近一次送達封包時的本機經緯度）把 horizon 之後的真實敵機位置轉成 NED 再跟你回傳的向量相減——所以只要你的 `predict()` 照這個慣例做，就不會有座標系不一致混進誤差裡。`tools/predictors/hold_last.py` 本身就是最小可抄的範例。

## 4. 誤差指標與分解

對每個評估點，誤差向量 `err = predicted_ned_m - true_ned_m`：

- `total = ||err||`
- `along`（有號）：`err` 投影在「預測基準當下，本機→敵機視線方向（LOS，用本機→敵機的實際位置算，不含前置）」上的分量。正值＝預測點比真值更遠離本機（沿視線方向超前），負值＝更靠近。
- `perp`：`err` 減掉 `along` 分量後的殘餘向量長度（無號），即垂直視線方向的分量。
- 三者滿足 `total == hypot(along, perp)`。

輸出報表的每個分組（見 §6）都同時報：位置誤差（`total`）的中位數／P90／RMSE；`along` 的訊號偏差（平均，有號）、絕對值中位數／P90；`perp` 的中位數／P90。同一批樣本上 hold-last 的對照分數，以及「相對 hold-last 改善 %」（中位數與 RMSE 兩種算法，`100*(ref-cand)/ref`，正值＝你的預測器比 hold-last 準）。

## 5. 封包遺失／延遲模擬（`--drop-rate`、`--delay-ticks`）

比賽的收發是 UDP，一個封包＝一次完整的 26 個 `float64`（208 bytes，`docs/udp-selftest.md` 已核對），own 跟 enemy 的欄位是**綁在同一個封包**裡一起送的，沒有「own 永遠即時」的獨立通道——所以模擬遺失/延遲時，整包一起丟或一起晚到，不會把 own 跟 enemy 拆開處理。

- `--drop-rate P`：每個 tick 的封包，獨立以機率 `P` 整包遺失（永久丟失，不是晚到）。
- `--delay-ticks D`：沒被丟的封包，固定晚 `D` 個 tick 送達（常數延遲，所以送達順序不會被打亂，不需要額外的重排邏輯）。

框架**每個真實時間（wall-clock）tick 都會嘗試評分**（不是只在封包送達那一刻），用預測器手上最新（可能是舊的）那包資料。評分的目標時間＝「真實當下 tick + horizon_s」，但預測器本身的基準／座標系原點永遠是它最後一次 `update()` 收到的那包（因為那是它唯一能依賴的時間基準，見 §2）。

**`predict()` 對每個（基準, horizon）組合最多呼叫一次，結果會快取**：基準 tick 指最近一次送達封包的那個 tick。基準沒變時，後續的 wall-clock tick 直接重用快取，不會再呼叫你的 `predict()`。
- **沒有遺失（含只有固定延遲 `--delay-ticks`）**：基準仍然每個 tick 前進一格，所以每個計分 tick 都會呼叫一次。實測 drop=0、delay=5 時呼叫 935 次，等於計分 tick 數。
- **有遺失**：同一個基準會橫跨多個 wall-clock tick，呼叫次數會少於計分 tick 數。實測 drop=0.5 時是 491／940，drop=0.9 時是 92／935。
- 回合尾端「horizon 目標時間已超出資料範圍」的基準不會被呼叫。

如果你的 `predict()` 有副作用，或依賴「被呼叫了幾次」，要注意上述行為。

整體來說這代表：

- `--delay-ticks`/`--drop-rate` 設為 0（預設）時，基準 tick＝真實當下 tick，退化成最單純的「horizon 秒之後」評分。
- 延遲/遺失會讓「有效前瞻秒數」變成 `horizon_s + (真實當下-基準 tick 的秒數差)`，直接反映在誤差數字上——這是故意的：目的是量「如果我的 UDP 掉包/延遲，我的預測器實際準度會掉多少」，不是測預測器有沒有能力去偵測掉包（介面本身不會把「現在幾點」告訴它，所以沒有任何預測器能靠自己校正這個落差）。
- `tests/test_eval_predictor.py` 的 `test_delay_ticks_increases_error_by_exact_amount` 用解析解驗證了這個關係：等速直線敵機軌跡下，延遲 `D` tick 造成的誤差增量精確等於 `|v| * D * dt`。

## 6. 分組依據

- **對手（scenario）**：沿用 `tools/analyze_energy_timeline.py` 既有慣例——`opponent = csv_path.parent.name`（round CSV 上層目錄名，例如 `self_3000ft`）。這份 run 目錄本身沒有逐回合的「對手名稱」欄位，baseline/candidate 這種上一層的變體差異由呼叫者用各自的 `--run NAME PATH` 區分（見 §7 範例），不是這個工具自己解析路徑猜的。
- **回合階段（first_merge 前/後）**：用 `tools/kill_funnel.py` 的 `find_first_merge_idx`（原樣重用，不重寫 zigzag/prominence 邏輯）餵該回合的 `distance_m` 欄。**已知坑**（`docs/diagnosis-0929b-energy.md` §0）：CSV 同一列的 obs 是施加動作前的狀態，`distance_m` 等裁判量測欄是步進後的狀態，兩者差 1 tick——所以 metric 欄回傳的 row index 轉成 obs row 索引時要 `+1`（`phase_label()` 已處理，`tests/test_eval_predictor.py::test_phase_label_merge_boundary_one_tick_offset` 驗證邊界)。
- **距離區間**：沿用 `arena/geometry.py` `distance_factor` 既有的 R19 DF table 分段邊界（150/500/1500/3000 m）當分組邊界，只借邊界值，不套用 DF 本身。
- 上述兩項分組都以「預測基準當下」（最近一次送達封包那個 tick）為準，跟預測器自己看到的資料一致；horizon 的目標時間則是「真實當下 tick + horizon_s」（見 §5）。

## 7. CLI

```bash
.venv/Scripts/python.exe tools/eval_predictor.py \
  --predictor path/to/your_predictor.py \
  --run self-baseline   runs/mx-0929b-self-s0-2026-10-04/baseline \
  --run self-candidate  runs/mx-0929b-self-s0-2026-10-04/candidate \
  --side both \
  --horizons 0.5,1,2,3 \
  --drop-rate 0.0 --delay-ticks 0 \
  --seed 0 \
  --out runs/analysis-predictor-xxx
```

| 參數 | 說明 |
|---|---|
| `--predictor` | 使用者的 `.py` 檔，須定義 `class Predictor`（見 §2），用 `importlib` 以檔案路徑載入（同 `arena/sim.py`／`arena/agents/official_sac.py` 既有手法） |
| `--run NAME PATH` | 可重複；`PATH` 下遞迴找 `round_*.csv`（`rglob`），`NAME` 是這批資料的標籤（見 §6 對手分組說明） |
| `--side {a,b,both}` | 評估哪一側的 obs 流，預設 `both`（兩側都算，樣本數加倍） |
| `--horizons` | 逗號分隔秒數，預設 `0.5,1,2,3` |
| `--drop-rate` | `[0,1]`，預設 0 |
| `--delay-ticks` | `>=0` 整數，預設 0 |
| `--seed` | drop/delay 模擬用的 RNG 種子，預設 0（固定種子＋固定檔案列舉順序＝可重現） |
| `--max-rounds-per-scenario` | debug 用，限制每個 (run, scenario) 最多處理幾個 round，不給就跑全部 |
| `--out` | 輸出目錄 |

## 8. 輸出

- `by_group.csv`：每個 (run, scenario, phase, distance_bucket, horizon_s) 一列，§4 的全部統計量。
- `by_run.csv`：每個 (run, horizon_s) 一列（跨 scenario/phase/distance 合併）。
- `overall.csv`：每個 horizon_s 一列（跨全部資料合併）。
- `report.md`：執行參數、overall／by_run 表格（Markdown），並指向 `by_group.csv` 看完整分組明細。

三個 CSV 用「只在最細分組（`by_group`）存一份原始樣本陣列，較粗的分組用重新分桶合併同一批陣列」的方式算中位數/P90/RMSE——避免同一批上千萬筆樣本被重複存三份。

## 9. 寫自己的 Predictor（範例骨架）

```python
import numpy as np

class Predictor:
    def reset(self):
        ...  # 清空內部狀態

    def update(self, obs: np.ndarray, t_s: float):
        own_lat, own_lon, own_alt_ft = obs[0], obs[1], obs[2]
        enemy_lat, enemy_lon, enemy_alt_ft = obs[20], obs[21], obs[22]
        enemy_vn_fps, enemy_ve_fps, enemy_vd_fps = obs[23], obs[24], obs[25]
        ...  # 你的邏輯，自己決定怎麼預測

    def predict(self, horizon_s: float) -> dict:
        return {"enemy_pos_ned_m": ...}  # NED 公尺，原點＝最近一次 update() 的 own 經緯度（見 §3）
```

`tools/predictors/hold_last.py` 是這個骨架唯一的完整實作（零階保持對照組），可以直接讀來當起點，但它本身**不是**預測方法的建議。
