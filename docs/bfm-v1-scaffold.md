# BFM v1 工程骨架（2026-09-25）

這份文件記錄 `arena/agents/bfm_v1.py` 骨架＋固定評估集工具的工程細節（開關清單、
hook 簽章、模式標籤、reset 規範、`tools/eval_gate.py` 用法）。**開關開啟後的實際
控制邏輯（診斷文件 §4 建議 1–4、rudder）完全沒有寫在這裡** — 每個 hook 只有
docstring 加 `raise NotImplementedError`，使用者自己填。分工依據：使用者七點指示
（TASK-STATE.md §2j）。診斷背景見 `docs/bfm-v1-diagnosis.md`；未完成的舊規格草稿
見 `docs/bfm-v1-spec.md`（本文件取代它作為「骨架已完成」的權威記錄，診斷文件仍是
控制律設計的權威依據）。

## 0. 核心保證：預設行為與 v0 逐 tick 位元相同

`BfmV1Config` 五個開關全部預設 `False`；此時 `BfmV1Agent` 對任何 obs 序列的輸出
與 `BfmV0Agent` **逐 tick 位元相同**（`tests/test_bfm_v1.py::
test_equivalence_default_config_matches_bfm_v0_bit_for_bit` 已驗證：同 seed 對
`straight` 跑一局，CSV 除 `mode_a`/`mode_b` 外逐列逐欄字串相同）。`arena/agents/
bfm_v0.py`、`arena/agents/safety.py` 兩個檔案本身一個位元組都沒有改動
（`git diff --stat` 不含這兩個檔案）。

## 1. 開關清單與 hook 簽章

| 開關（`BfmV1Config` 欄位） | 對應 diagnosis §4 | Hook 方法 | 呼叫點 |
|---|---|---|---|
| `far_throttle_v1` | 建議 1（遠距/追趕油門不被站位邏輯節流） | `_hook_far_throttle` | `arena/agents/bfm_v1.py:306`，`_BfmV1Core.act()` 內，算完 `default_throttle = _throttle_for_range(...)` 之後 |
| `g_loop_v1` | 建議 2（target_g 與實際 G 落差） | `_hook_g_loop` | `arena/agents/bfm_v1.py:333`，`_BfmV1Core.act()` 內，算完 v0 的 P 控制 `default_elevator` 之後、**高度守衛之前** |
| `coarse_lead_v1` | 建議 3（粗追階段更積極的前置/落後追蹤） | `_hook_coarse_lead` | `arena/agents/bfm_v1.py:365`，在模組層級函式 `compute_geometry()`（`arena/agents/bfm_v1.py:176`）內部，僅粗追模式（`off_boresight_actual_deg >= fine_track_deg`）呼叫 |
| `merge_lag_v1` | 建議 4（merge 後轉尾追） | `_hook_merge_lag` | `arena/agents/bfm_v1.py:406`，`_BfmV1Core.act()` 內，確認**不在** merge-break 分支、算完 v0 的 `default_roll_error_deg`/`default_target_g`（含 `lag_range_m` 軟化）之後 |
| `merge_break_v1` | 無（2026-09-25 主對話加：自打相撞局最後 3 s 雙方全在 merge-break 分支，`_hook_merge_lag` 碰不到） | `_hook_merge_break` → `(aileron, elevator, throttle)` | `arena/agents/bfm_v1.py:453`，merge-break 條件成立時、提早 return 之前 |
| `use_rudder` | 無（獨立開關，v0 從未輸出非零 rudder；符號 `directions.RUDDER_YAW_SIGN = -1`，+rudder＝機頭左偏） | `_hook_rudder` | `arena/agents/bfm_v1.py:489`，`_BfmV1Core.act()` 的**每一個**分支（含 merge-break）回傳前 |

五個 hook 都遵守同一個模式：**v0 會算出的預設值當輸入，hook 回傳取代值**——這樣
「開關 False → 完全不呼叫 hook → 逐位元同 v0」的保證是結構性的，不依賴 hook 內部
邏輯。簽章：

```python
def _hook_far_throttle(self, g: _Geometry, obs: np.ndarray, default_throttle: float) -> float
def _hook_g_loop(self, g: _Geometry, obs: np.ndarray, own_nz: float, target_g: float, default_elevator: float) -> float
def _hook_coarse_lead(self, obs: np.ndarray, los_actual_ned: np.ndarray, enemy_vel_ned: np.ndarray,
                       off_boresight_actual_deg: float, default_aim_ned: np.ndarray) -> np.ndarray
def _hook_merge_lag(self, g: _Geometry, obs: np.ndarray,
                     default_roll_error_deg: float, default_target_g: float) -> Tuple[float, float]
def _hook_rudder(self, g: _Geometry, obs: np.ndarray) -> float
```

每個 hook 的完整輸入/輸出定義、單位、符號慣例、可用的 `self._state` 都寫在該 hook
自己的 docstring 裡（`arena/agents/bfm_v1.py` 對應行號見上表），這裡不重複。呼叫端
一律對 hook 回傳值再 clip 一次（throttle→[0,1]、elevator/aileron/rudder→[-1,1]），
`coarse_lead`/`merge_lag` 的回傳值不是最終舵面指令、不 clip。

**設計取捨（假設，供使用者確認/調整）**：

- `coarse_lead_v1` 的回傳值是完整的 NED 瞄準點（`default_aim_ned` 同型），不是單純
  的「前置秒數」純量——這樣使用者要做 PN 式角速率導引或任意落後追蹤都有全部自由度，
  框架只保證細追階段（`off_boresight_actual_deg < fine_track_deg`）永遠用 v0 原本
  「前置量收斂到 0」的公式，不經過這個 hook（診斷文件的風險註記要求保留這個機制）。
- `merge_lag_v1` 的 hook **每個非 merge-break tick 都會呼叫**（不是先做「是否剛
  merge 完」的判斷才呼叫）——那個偵測＋狀態機本身就是建議 4 要做的事（診斷文件原話
  「需要新的幾何判斷＋模式切換狀態機」），這支骨架檔不預先幫忙判斷，只保證每個 tick
  都把 v0 的預設轉向目標交給 hook、由 hook 自己決定要不要接管。
- `merge_lag_v1` 覆寫 `roll_error_deg`/`target_g` 之後，下游仍沿用 v0 原本的
  aileron/elevator 換算公式（`roll_kp`/`roll_kd`、`roll_track_gate`、`elev_g_kp`
  或 `g_loop_v1` hook）——這個 hook 只換「目標」，不重做「目標轉舵面指令」的控制律。

## 2. 模式標籤（`self.mode` / CSV `mode_a`/`mode_b`）

`_BfmV1Core.act()` 每個 tick 都設定 `self.mode`（純字串），`BfmV1Agent.mode`
property 轉傳；`arena/match.py:24` 的 `_tick_mode()` 把它寫進 CSV 的
`mode_a`/`mode_b` 欄（`arena/logging.py` header 最後兩欄，**附加在既有欄位之後**，
不影響既有欄位順序/索引）。

**基底模式（互斥）**，依 `_BfmV1Core.act()` 的分支順序：

1. `merge_break` —— 觸發 v0 既有的 merge-break 逃逸機動（`time_to_cpa_s`/
   `predicted_miss_m` 條件），完全不變。
2. `fine` —— 一般追蹤，`off_boresight_actual_deg < fine_track_deg`。
3. `coarse` —— 一般追蹤，`off_boresight_actual_deg >= fine_track_deg`。

**修飾詞（可疊加，用 `+` 接在基底模式後面，依程式碼執行順序）**：

| 修飾詞 | 觸發條件 | 意義 |
|---|---|---|
| `lag_range` | `g.range_m < cfg.lag_range_m` | v0 既有的近距軟化（roll_error_deg/target_g 乘 `lag_scale`） |
| `coarse_lead_v1` | `cfg.coarse_lead_v1` 且 coarse 模式 | `compute_geometry` 內已呼叫 `_hook_coarse_lead`（純標籤，見下方「consulted」語意） |
| `merge_lag_v1` | `cfg.merge_lag_v1`（非 merge_break 分支） | 已呼叫 `_hook_merge_lag` |
| `g_loop_v1` | `cfg.g_loop_v1` | 已呼叫 `_hook_g_loop` |
| `alt_no_dive` | `own_alt_m < cfg.alt_no_dive_m` | v0 既有的高度守衛一（elevator 鉗制 <=0） |
| `alt_hard_climb` | `own_alt_m < cfg.alt_hard_climb_m` | v0 既有的高度守衛二（強制爬升＋滾轉回平飛），可與 `alt_no_dive` 同時出現（`alt_hard_climb_m=900 < alt_no_dive_m=1000`） |
| `far_throttle_v1` | `cfg.far_throttle_v1` | 已呼叫 `_hook_far_throttle` |
| `rudder_v1` | `cfg.use_rudder` | 已呼叫 `_hook_rudder`（merge_break 分支也會加這個修飾詞） |

範例：`"coarse+lag_range+merge_lag_v1+g_loop_v1+alt_no_dive+far_throttle_v1"`。

**"consulted" 語意（重要）**：修飾詞只代表「這個 tick 該 hook 被呼叫了」（開關開著
且程式碼流程走到那個呼叫點），**不代表**「hook 真的覆寫了什麼」——hook 內部要不要
介入是 hook 自己的決定（目前全部 stub，一律 raise，這個語意在 hook 真正實作後才有
意義）。框架只保證這個標籤是誠實、機械式地照同一個布林條件算出來的，不是猜測。

**SafetyWrapper 覆寫的標籤**（`arena/match.py:24` `_tick_mode`）：如果
`SafetyWrapper` 這個 tick 的 `.stats` 計數器（`ground`/`g_limit`/`speed_floor`）
比呼叫 `act()` 前多，回報 `"safety:<rule>"`（優先序同 `safety.py` 模組 docstring：
ground > g_limit > speed_floor），**蓋過**上面 `_BfmV1Core.mode` 的值。已知限制：
`g_limit` 的計數器只要 `|nz|` 超過 `g_soft` 就 +1，即使那個 tick 的縮放檢查
（`would_increase`）判定「這個指令不需要縮放」也一樣算——這是沿用 `safety.py`
自己「envelope was tight」vs「wrapper had to intervene」的語意，不能改 `safety.py`
去拿更精確的「真的改了指令」旗標。沒有 `.stats` 也沒有 `.mode` 的 agent（straight/
official_sac/udp_bridge、或不帶 wrapper 的裸 core）回報空字串 `""`。

## 3. reset() 規範（狀態只在 reset() 建立）

`_BfmV1Core.__init__` **不建立** `self._state`；只在 `reset()`（`arena/agents/
bfm_v1.py:292`）建立 `self._state: Dict[str, Any] = {}`。原因：`player/
player_bfm.py` 的開賽閘門（announcement §6.2）只在**經緯度真的開始偏離回合初始
封包**那一刻才呼叫 `agent.reset()`——不是 process 啟動時、也不是每個 UDP 封包都呼叫
——所以任何在 `__init__` 建立的狀態都會在賽局邊界之間被靜默保留下來，等同破壞
「每回合乾淨重來」的假設。日後任何 hook 需要的跨 tick 累計/積分/記憶（例如
`merge_lag_v1` 判斷「剛通過近距」需要記住最近幾 tick 的 range，或
`coarse_lead_v1` 做 PN 導引需要記住上一 tick 的 LOS 方向）**一律**只能放
`self._state`。

`self.mode` 例外：它不是跨 tick 記憶（每個 `act()` 呼叫都完整覆寫，不累加），所以
`__init__`/`reset()` 都會初始化成 `""`，純粹方便還沒呼叫過 `act()` 時檢查。

驗收：`tests/test_bfm_v1.py::test_state_dict_only_created_in_reset_not_init`
（`reset()` 前 `hasattr(core, "_state")` 是 False）、
`test_reused_instance_second_round_matches_fresh_instance`（同一個 `BfmV1Agent`
實例連跑兩局，第二局 CSV 與全新實例單局 CSV 逐列相同）。

## 4. `tools/eval_gate.py` 用法

```
.venv/Scripts/python.exe tools/eval_gate.py \
  --candidate bfm_v1:far_throttle_v1=True \
  --baseline bfm_v0 \
  --rounds 10 --seed 0 \
  --out runs/eval-far-throttle
```

- `--candidate`／`--baseline`：agent spec，語法同 `tools/compare_agents.py`
  （`name` 或 `name:field=value,...`）；內部直接呼叫 `compare_agents.build_agent`/
  `aggregate_side`（`importlib.util` 載入，見 `tools/eval_gate.py`
  `_load_compare_agents`，因為 `tools/` 沒有 `__init__.py`），不重做 spec 解析或
  CSV 統計。
- `--rounds`（預設 10）／`--seed`（預設 0，整份評估共用同一個頂層 seed）／
  `--score-preset`／`--out`／`--quick`（每格 1 局，供煙霧測試）。
- **評估格**：對手 `{straight, safe_official_sac, self}` × 初始距離
  `{3000, 6000, 9000}` 呎（`cfg.init_dist_ft` 固定＋`init_dist_random=False`，
  關掉隨機抽樣）= 9 格 × `--rounds` 局，candidate 和 baseline 各跑一遍（共 18
  格 match）。**`self` 的定義（假設，見下方「待確認事項」）**：受測方（candidate
  或 baseline）各自對「用同一個 spec 建出的另一個全新實例」自打——candidate 的
  self 格是 candidate vs candidate、baseline 的 self 格是 baseline vs
  baseline，不是 candidate vs baseline（那個比較是 `compare_agents.py` 的事）。
- **seed 重用說明**：每一格都用同一個 `--seed`（不依格另外造 seed），距離/對手
  的差異只靠 `cfg.init_dist_ft`/opponent agent 本身區分，不靠改 seed；
  candidate 與 baseline 在同一格用同一個 seed，逐局配對（同
  `compare_agents.py` X/Y 的機制，`arena/match.py` 的 `SeedSequence` 派生，沒
  有另外發明配對邏輯）。
- **輸出欄位**（每格）：`rounds`／`kill`（累積 ≥3s 錐內，`SideScore.s_kill>0`）／
  `cone_any`（任何時刻進錐，`t_att_s>0`，同 `tools/regress.py` 的
  `_cone_any_rounds`）／`min_alt_ft`／`max|G|`／`crash`（觸地局數，CSV 最後一列
  高度直接判定，同 `compare_agents.aggregate_side` 的 `crash_rounds` 定義，逐局
  外推）／`collide`（相撞局數，`RoundResult.reason=="collision"`）。
- **閘門**（只查 candidate 的 9 格總和，baseline 不受閘門約束、只當 kill 數的
  對照組）：`crash_rounds_total==0` 且 `collision_rounds_total==0` 且
  `max|G|<=9.0`。
- **採用條件**：過閘門 **且** candidate 總 kill 局數 > baseline 總 kill 局數。
  印出 `ADOPT` 或 `REJECT: <原因>`；`REJECT` 時 process exit code 非 0；
  `summary.txt`／`summary.json` 寫進 `--out`。
- 純判定邏輯抽成 `tools/eval_gate.py` 的 `evaluate_gate(totals) -> (gate_ok,
  adopt, verdict_reason, gate_reasons)`（不跑模擬，吃現成的彙總字典），
  `tests/test_bfm_v1.py` 用假資料單元測試 ADOPT 一例＋REJECT 三種原因各一例
  （觸地/相撞/超 G、以及過閘門但 kill 沒進步）。

**待確認事項（`self` 對手定義）**：TASK-STATE.md §2j（本任務開工前使用者已留的
筆記）寫的是「對手 straight／safe_official_sac／bfm_v0 自打」，字面上像是把第三個
對手固定成 **bfm_v0**（不論受測的是 candidate 還是 baseline，都跟 bfm_v0 自打）；
但本次任務指示的原文明確寫「self（＝與受測方相同 spec 的另一個實例）」。兩者不
一致，本骨架採用**後者**（任務指示原文的明確定義）實作。如果使用者的本意其實是
TASK-STATE.md 那則筆記（固定用 bfm_v0 當第三個對手），只需要改
`tools/eval_gate.py` 的 `OPPONENTS`/`_run_cell` 一處（`opponent_label ==
"self"` 分支改成永遠 `build_agent("bfm_v0")`），影響範圍很小。

### 4.1 實測耗時（`--quick`，2026-09-25）

`.venv/Scripts/python.exe tools/eval_gate.py --candidate bfm_v1 --baseline
bfm_v0 --quick --out runs/eval-gate-smoke`：9 格 × 2 側 × 1 局 = 18 局，總耗時
**70.3 秒**（含 JSBSim/agent 建構開銷，不含一次性的 JSBSim 啟動訊息列印）。
candidate（`bfm_v1` 全預設 False）與 baseline（`bfm_v0`）的每一格數字**完全相同**
（kill/cone_any/min_alt_ft/max\|G\|/crash/collide 逐格逐欄一致）——這是等價性
在 `eval_gate.py` 這條路徑上的端到端證明，補齊 `tests/test_bfm_v1.py` 只驗證
`run_round`/`_BfmV1Core` 兩層、沒有經過 `eval_gate.py` 本身聚合邏輯的缺口。這次
smoke 還意外命中一個真實現象：`self` 對手在 9000 呎格發生 1 局相撞（candidate 與
baseline 這一格數字仍然相同，證明不是 v1 骨架引入的新行為）——`bfm_v0.py` 自己的
docstring（`merge_break_warning_s` 欄位註解）已經記載自對戰不保證 0 相撞，屬已知
限制,不是本次任務的 bug。

**完整評估（`--rounds 10`，非 quick）耗時估算**：quick 模式量到的 18 局（每格恰好
是完整評估 10 局中的第 0 局，因為 `SeedSequence(seed).spawn(n)` 對同一個 seed 的
第 0 個子序列不受 n 影響）平均 3.9 秒/局；另外直接量測（不寫 CSV）`bfm_v0` vs
`straight` 4 個 seed 平均 76–112 模擬秒/局、壁鐘僅 0.6–0.9 秒，而**有寫 CSV**時
`bfm_v0` vs `safe_official_sac` 3 個 seed 全部跑滿 300 模擬秒（timeout）、壁鐘
8.4–9.0 秒——CSV 逐 tick 格式化寫檔是主要耗時來源，且對手是 `safe_official_sac`
時明顯更常跑滿全長。線性外推（70.3 s × 10）≈ **12 分鐘**；保守上界（全部 180 局
都像 `safe_official_sac` 那樣跑滿 300 秒＋CSV，180 × 9 s）≈ **27 分鐘**。建議
抓 **15–30 分鐘**區間規劃一次完整評估。

## 5. 官方 host 驗證指令（沿用 `docs/e2e-official-host.md` §6.1 的 `--dump-raw`
流程；本節只列指令，未執行）

`player/player_bfm.py` 的 `--agent` 已含 `bfm_v1`（2026-09-25 主對話補上，
verifier 以 `--help` 實查）。驗證流程與 `docs/e2e-official-host.md` §6 完全相同，
只是把 `--agent` 從當時預設的 `bfm_v0`（2026-10-04 起已無預設值）換成 `bfm_v1`（agent spec 的 config 覆寫目前
`player/player_bfm.py` 不支援命令列傳入，要測非預設開關組合需要暫時改
`build_agent("bfm_v1")` 那行的預設 cfg，或另外寫一個小的啟動腳本用
`BfmV1Agent(cfg=BfmV1Config(far_throttle_v1=True))` 之類直接建構）：

```
.venv/Scripts/python.exe -u -m player --duration 1800 \
  --agent bfm_v1 \
  --log-dir runs/official-host/<YYYY-MM-DD-HHMM> \
  --dump-raw runs/official-host/<YYYY-MM-DD-HHMM>/raw_obs.bin
```

`JSB_host_GUI_publish.exe` 啟動方式、INIT/START 手動點擊步驟、`--dump-raw`
的位元級記錄格式與讀回工具（`tools/read_raw_dump.py`）、`player2_runtime.log`
手動複製的已知限制，都與 `docs/e2e-official-host.md` §3／§6.1／§6.2 完全相同，
這裡不重複。跑完後，`runs/official-host/<...>/player_bfm_*.csv` 的 `mode`（若
`player/player_bfm.py` 自己的 CSV writer 有記錄 agent 內部狀態的話——目前它是
獨立於 `arena/logging.py` 的另一支 CSV writer，欄位不含 `mode`，**不在本次任務
範圍內同步**）不會有 `mode_a`/`mode_b`；本骨架的 `mode` 標籤只存在於
`arena/match.py`／`arena/logging.py` 這條本地模擬路徑（`python -m arena`、
`tools/compare_agents.py`、`tools/eval_gate.py`），不會出現在官方 host 對戰的
CSV 裡。

## 6. 檔案清單

- `arena/agents/bfm_v1.py`（新增）—— `BfmV1Config`／`_BfmV1Core`／`BfmV1Agent`。
- `arena/logging.py`（改）—— `CsvWriter` header／`write_tick` 加 `mode_a`/
  `mode_b`（附加在最後，不動既有欄位順序）。
- `arena/match.py`（改）—— `_tick_mode()`／`_SAFETY_RULE_PRIORITY`；
  `run_round()` 內 snapshot `.stats`、傳 `mode_a`/`mode_b` 給 `CsvWriter`。
- `arena/cli.py`（改）—— `AGENT_FACTORIES["bfm_v1"] = BfmV1Agent`。
- `tools/compare_agents.py`（改）—— `_build_bfm_v1`／`AGENT_BUILDERS["bfm_v1"]`；
  `_no_config_builder` 錯誤訊息更新支援清單。
- `tools/eval_gate.py`（新增）—— 固定評估集＋ADOPT/REJECT 閘門。
- `tests/test_bfm_v1.py`（新增）—— 等價性、五個開關的 hook 接通、reset 規範、
  CSV mode 欄、`eval_gate.evaluate_gate` 假資料單元測試。
- `docs/bfm-v1-scaffold.md`（本檔，新增）。

`arena/agents/bfm_v0.py`、`arena/agents/safety.py`、`official/`、`runs/` 既有
內容、`AirCombat_Train_Test/` 均未修改。
