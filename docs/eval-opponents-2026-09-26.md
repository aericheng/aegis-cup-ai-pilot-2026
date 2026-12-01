# tools/eval_gate.py：`--opponents`／`--geometry`／`--distances` 擴充，與官方 host Player2 外接查證（2026-09-26）

## 1. 程式改動

`tools/eval_gate.py` 原本的 3x3 評估格（opponent in {straight, safe_official_sac, self} x
init_dist in {3000, 6000, 9000} ft）改為可設定，預設值不變：

- `--opponents`：逗號分隔的對手 spec 清單，語法與 `--candidate`/`--baseline` 相同
  （`name` 或 `name:field=value,...`，任何 `tools/compare_agents.py` 支援的 spec 都可用，
  例如 `bfm_v0`、`bfm_v1:elev_g_kp=0.2`）；`self` 語意不變（受測 side 的第二個獨立實例）。
  不帶此參數時預設 `straight,safe_official_sac,self`（`DEFAULT_OPPONENTS`）。
- `--geometry`：直接傳給 `ArenaConfig.init_geometry`（choices 同 `arena/cli.py`：
  `head_on`/`abeam_neutral`/`diverging`/`beam_passing`/`tail_to_tail`）；不帶則維持
  `ArenaConfig` 自己的預設值（`beam_passing`，同 `arena/cli.py --geometry` 的預設行為）。
- `--distances`：逗號分隔的初始距離（呎）；不帶時預設 `3000,6000,9000`
  （`DEFAULT_DISTANCES_FT`）。

程式碼位置（`tools/eval_gate.py`）：
- `DEFAULT_OPPONENTS`/`DEFAULT_DISTANCES_FT`：eval_gate.py:103-104（原 `OPPONENTS`/`DISTANCES_FT` 改名，值不變）。
- `_sanitize_for_path`：eval_gate.py:110-116——`--opponents` 允許的 spec 含 `:`/`,`/`=`，
  `:` 在 Windows 路徑非法，cell 目錄名稱（`<opponent>_<dist>ft`）需要消毒；預設 opponent
  labels（純英文名，無特殊字元）消毒後不變，不影響既有 run 的目錄結構。
- `_run_cell`：新增 `geometry` 參數（eval_gate.py:125-185），套用方式與
  `arena/cli.py:45-46`（`build_config`）一致：`geometry is not None` 才覆寫
  `cfg.init_geometry`。
- `_parse_opponents`/`_parse_distances`：eval_gate.py:404-421，逗號分隔＋`strip()`，
  空字串（`--opponents ""` 或全是逗號）報 `ValueError`。
- `render_table`：opponent 欄寬從硬編碼 20 改成 `max(20, max(len(o) for o in opponents) + 2)`
  （eval_gate.py:306-313）——預設三個 opponent 最長是 `safe_official_sac`＝18 字元，
  `opp_w` 仍算出 20，因此**不帶新參數時輸出格式與改動前逐字元相同**（見下方驗收）。

### `--opponents` 的 B 側觸地統計：設計取捨（工作說明本身用字有歧義，此為選定的讀法）

原本 `_run_cell` 只在 `opponent_label == "self"` 時，把 side b（同一份受測 spec 的第二個
實例）的觸地／min_alt／max_G 併入該格的 `crash_rounds`/`min_alt_ft`/`max_abs_g`
（這幾個欄位會被 `evaluate_gate` 的閘門讀到）。工作說明要求「若對手 spec 以 `bfm_v1`
開頭也視同可能觸地的受測系列」但同時又說「不要擴大到其他對手（閘門只看 candidate
側＋self 的 B 側）」——這兩句字面上有點互相牽制，此處採用的讀法是：**兩者都要滿足**，
所以拆成兩個獨立欄位：

- `self` 對手：B 側觸地/高度/G 力邏輯完全不變，繼續併入 `crash_rounds`/`min_alt_ft`/
  `max_abs_g`（會影響閘門）。
- 非 `self` 但 spec 以 `bfm_v1` 開頭的對手：B 側觸地局數記到新欄位
  `opponent_touchdown_rounds`（每格與每側 totals 都有），**不**併入
  `crash_rounds`/`min_alt_ft`/`max_abs_g`，因此不影響 `evaluate_gate` 的閘門判定——只是
  多一個可觀察欄位。
- 其他對手（`straight`/`safe_official_sac`/`bfm_v0`/`official_sac`）：兩個欄位都不追蹤
  （`opponent_touchdown_rounds` 恆為 0），與改動前行為一致。

程式位置：`_run_cell` 的 `elif` 分支，eval_gate.py:164-174。這條分支**沒有被下面兩個真實
run 觸發**（run1 的非 self 對手是 `bfm_v0`，run2 唯一對手也是 `bfm_v0`），只有
`tests/test_eval_gate_cli.py` 的 monkeypatch 測試直接驗證了這條邏輯的三種情形（self 併入
閘門／bfm_v1 對手只記資訊欄位／一般對手兩個欄位都不記）。

## 2. 測試

新增 `tests/test_eval_gate_cli.py`（17 個測試，4.2s）：
- 參數解析：`_parse_opponents`/`_parse_distances` 預設值、逗號切分＋strip、空字串報錯；
  `build_arg_parser` 新旗標預設 `None`；`--geometry` 錯誤值觸發 `SystemExit`（argparse choices）。
- 預設輸出不變：`run_eval`（`_run_cell` 用 monkeypatch 換成假函式，不跑模擬）驗證不帶
  `--opponents`/`--distances`/`--geometry` 時，grid 仍是舊的 3x3、18 個 cell、
  `meta.opponents`/`meta.distances_ft` 等於舊常數、`geometry` 傳遞為 `None`；
  `render_table` 對假 report 資料的表頭逐字元比對舊的固定 20 字寬格式。
- 自訂 grid：`--opponents`/`--distances`/`--geometry` 改變 cell 數與 meta。
- opponent 欄寬：長 spec 字串不被截斷、表頭變寬；預設短 opponent 名稱表頭字元不變。
- `_run_cell` 的 B 側統計三種分支（monkeypatch `run_match` 寫假 CSV，不跑 JSBSim，
  4.2s 內全部測完）：`self`（B 側觸地仍併入 `crash_rounds`，`opponent_touchdown_rounds`
  維持 0）、`bfm_v1`（非 self，B 側觸地只進 `opponent_touchdown_rounds`，
  `crash_rounds` 仍是 0）、`straight`（兩個欄位都是 0）。
- 端對端：`--opponents bfm_v0 --distances 3000 --quick`（candidate/baseline 都用
  `straight`，換掉平常的 `safe_official_sac`/`straight` 對手，避免 300 秒滿局＋SAC
  模型載入拖慢；bfm_v0 追著不機動的 straight 目標，實測 2.3 秒跑完 2 個 round-sim）
  真的呼叫 `eval_gate.main()`（不 monkeypatch），確認整條路徑（argparse → run_eval →
  `_run_cell` → 真正的 `run_match`/JSBSim → summary.json/summary.txt 落地）能跑通。

**全套 `tests/` 測試結果**：`.venv/Scripts/python.exe -m pytest -q tests/` → **114 passed
in 136.55s**（原本 97 個既有測試 + 17 個新增，無 UDP port 佔用問題，未見偶發失敗）。

**預設輸出不變驗收**（改動前 commit `4a864be`）：用 `git show 4a864be:tools/eval_gate.py`
取出改動前版本，與新版本各自以 `--candidate bfm_v0 --baseline bfm_v0 --seed 0 --quick`
（不帶任何新參數）在同一台機器跑一次：
- 兩者 stdout（扣掉含 wall-clock 的 `total wall time`/`wrote ...` 兩行）**逐字元相同**。
- `summary.json` 的 `meta`（扣掉新增的 `geometry`/`elapsed_s`）、`cells`（扣掉新增的
  `opponent_touchdown_rounds`）、`totals`（同）、`gate_ok`/`adopt`/`verdict_reason`
  **完全相等**。
- 兩者 exit code 都是 1（REJECT，candidate==baseline 所以 kill_rounds 打平）。

`git diff --stat` 只動到 `tools/eval_gate.py`（+126/-22）與新增的
`tests/test_eval_gate_cli.py`，未觸碰 `arena/agents/`。

## 3. 兩個真實 run 的結果

V1_BASE_0926 spec（candidate＝baseline，刻意相同，只為了取得這組設定在特定幾何下的
安全與行為數據，見任務說明）：
`bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150`

### 3.1 run1：`--geometry head_on --opponents bfm_v0,self`（`runs/eg-v1base0926-headon-2026-09-26/`）

`.venv/Scripts/python.exe -m pytest` 之外另跑：candidate/baseline 相同、`--rounds 10 --seed 0`，
總耗時 546.6s，`gate FAIL`（`REJECT: candidate collision_rounds=20`）。逐格（candidate＝baseline，
數字兩側相同）：

| opponent @ dist | rounds | kill | crash | collide | merge_break tick 佔比 | :extend tick 佔比 | 備註 |
|---|---|---|---|---|---|---|---|
| bfm_v0 @3000ft | 10 | 0 | 0 | 0 | 2738/180000＝**1.5%** | 2023/180000＝1.1% | 全部 timeout，win_a=10 |
| bfm_v0 @6000ft | 10 | 0 | 0 | 0 | 4042/180000＝**2.2%** | 3151/180000＝1.8% | 全部 timeout，win_a=3 |
| bfm_v0 @9000ft | 10 | 0 | 0 | 0 | 5635/180000＝**3.1%** | 3808/180000＝2.1% | 全部 timeout，win_a=7 |
| self @3000ft | 10 | 0 | 0 | **10/10** | 1691/1691＝**100.0%** | 0/1691＝0.0% | 平均每局僅 169 tick≈2.8s 就相撞 |
| self @6000ft | 10 | 0 | 0 | **10/10** | 3026/3176＝**95.3%** | 0/3176＝0.0% | 平均每局僅 318 tick≈5.3s 就相撞 |
| self @9000ft | 10 | 0 | 0 | 0 | 12056/180000＝**6.7%** | 7259/180000＝4.0% | 全部 timeout，win_a=6 |
| **TOTAL** | 60 | 0 | 0 | **20** | 29188/724867＝**4.0%** | 16241/724867＝2.2% | 60 局中 20 局相撞（全部集中在 self@3000/6000ft） |

**最重要的發現**：`--geometry head_on` 搭配 `self`（兩台都是這個 V1_BASE_0926 設定）在
**3000ft／6000ft 初始距離下相撞率 100%（各 10/10）**，且相撞前的每個 tick `mode_a` 幾乎
全部都在 `merge_break`（3000ft 甚至整局 100% 都在 merge_break 分支，`:extend` 從未觸發
過——代表根本沒撐到 merge_break 分支結束）。9000ft 則完全沒有相撞（0/10），`merge_break`
佔比降到 6.7%。這代表 `merge_break_warning_s=6.0`／`merge_break_safety_radius_m=150`
這組參數，在 head-on 幾何的高相對速度（兩機對頭接近，closure rate 遠高於 beam_passing）
下，對 3000/6000ft 這種短初始距離完全不夠用——**這是本次擴充 `eval_gate.py` 才第一次被
量化到的安全缺口**，因為原本的預設評估格只用 `beam_passing` 幾何，從未把兩台這個設定
的飛機放在 head_on 近距離對測過。vs `bfm_v0` 的三格（無論距離）都正常 timeout、無相撞，
`merge_break` 佔比也遠低於 self 對戰（1.5%–3.1% vs 6.7%–100%），因為 `bfm_v0` 不是主動
對頭接近的机動邏輯，不太會觸發 `time_to_cpa_s`／`predicted_miss_m` 門檻。

### 3.2 run2：`--geometry beam_passing --opponents bfm_v0`（`runs/eg-v1base0926-vs-v0-2026-09-26/`）

同一組 spec、同樣 `--rounds 10 --seed 0`，總耗時 434.6s，`gate PASS`（`REJECT` 只是因為
candidate==baseline 打平，kill_rounds 兩邊都是 0，不是安全性問題）：

| opponent @ dist | rounds | kill | crash | collide | merge_break tick 佔比 | :extend tick 佔比 | win_a / win_b |
|---|---|---|---|---|---|---|---|
| bfm_v0 @3000ft | 10 | 0 | 0 | 0 | 318/180000＝0.2% | 147/180000＝0.1% | 6/4 |
| bfm_v0 @6000ft | 10 | 0 | 0 | 0 | 1089/180000＝0.6% | 595/180000＝0.3% | 9/1 |
| bfm_v0 @9000ft | 10 | 0 | 0 | 0 | 1680/180000＝0.9% | 1071/180000＝0.6% | 8/2 |
| **TOTAL** | 30 | 0 | 0 | 0 | 3087/540000＝**0.6%** | 1813/540000＝0.3% | 23/7 |

`beam_passing`（原本 `eval_gate.py` 預設格用的幾何）下這組設定對 `bfm_v0` 完全乾淨——
無觸地、無相撞、`max|G|` 全在 7.8–8.1 之間（閘門 9.0 安全內）、`merge_break` 佔比壓在
1% 以下（幾乎不太會遇到 `merge_break` 觸發條件）。兩次 run 對照下，**問題明確是
head_on＋近距離＋self 的組合**，不是這組參數本身普遍不安全。

（原始 per-round CSV/JSON/ACMI 都落在各自 `runs/eg-v1base0926-*-2026-09-26/{candidate,baseline}/<opponent>_<dist>ft/round_*.{csv,json,acmi}`；merge_break/:extend 統計方法：逐 tick 讀 CSV `mode_a` 欄，`"merge_break" in mode_a` 與 `":extend" in mode_a` 兩個子字串判定，對應 `arena/agents/bfm_v1.py:619,624,671` 設定 `mode` 的方式。）

## 4. 官方 host 能否外接 Player2（只讀查證，未執行 exe）

**結論：不能——至少「本機自測用的這一份 host 程式」不支援。** 若要用我們自己的程式當
Player2 在真實 host 物理／計分引擎上測迎頭交會，目前拿到的材料裡沒有支援這條路的機制；
以下是完整證據鏈。

### 4.1 這份自測工具明確設計成單人對內建 Player2

`AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/readme_part1.txt:6-10`：

> 這是一套提供參賽者快速驗證 Player1 連線程式的 Host 測試平台。使用者扮演 Player1，
> 系統會在按下 INIT 後自動啟動內建 Player2，讓 Player1 可透過既有通訊介面與 Player2
> 進行模擬對戰。**本公告版不需要另外啟動 Player2。**請勿重複開啟多個 Host 程式，以免
> 通訊埠衝突。

同一段文字**逐字出現在官方公告 PDF 本身**（不是只在展示用 readme 裡）：
`official/pdftxt_pypdf/3-host-conn.txt:23-25`（對應
`official/ai-pilot-extracted/AI空戰飛行競賽公告文件_0918.pdf` 的「三、比賽用主辦方連線
程式」章節）、`readme_part2.txt:9`「本公告版會在此時自動啟動內建 Player2，**不需要另外
執行 Player2 程式**」。`official/pdftxt_pypdf/announcement-0918.txt:319-320` 也明講：
「D. 比賽用主辦方連線程式：本程式係供參賽隊伍於**比賽前建構自測環境**所需要的主辦方
連線程式」——即這是官方公告文件自己定性的「賽前自測工具」。

### 4.2 執行期證據：內建 Player2 是同一支 exe 的子行程，寫死規則式控制器

`AirCombat_Train_Test/D.../player2_runtime.log:1-9`（上一輪 e2e 測試留下的真實 log）：

```
[P2] Built-in Player2 started
[P2] Launch command: [..., 'JSB_host_GUI_publish.exe', '--internal-player2']
[P2] Child PID=47416
[BOOT] Random level-flight PID controller ready (SAC disabled)
[BOOT] Command sender target initialized: 127.0.0.1:8101
[UDP] Listening on 127.0.0.1:8201
```

即：`JSB_host_GUI_publish.exe` 按下 INIT 後，用 `--internal-player2` 旗標**啟動自己的
另一份子行程**當 Player2，寫死走 loopback `127.0.0.1:8101`/`8201`，控制邏輯是固定的
「Random level-flight PID controller」（log 明講 `SAC disabled`，不是我們原本以為可能
是 SAC 的對手）。`docs/e2e-official-host.md:46,59`（2026-09-19 對這份 exe 的完整 e2e
實測）交叉印證同一份 log 內容與比賽中觀察到的行為（Player2 全程貼近初始高度、機鼻
從未指向 Player1，符合 level-flight PID 的描述）。

`Setting.txt:3-4,8-9` 確實有 `PLAYER2_INPUT_IP/PORT`、`PLAYER2_OUTPUT_IP/PORT` 四個欄位
（`0.0.0.0:8101`／`127.0.0.1:8201`），理論上可以改；但 runtime log 顯示內建 Player2
子行程送/收的目標是寫死的 `127.0.0.1:8101`/`8201`，不像是有讀 `Setting.txt` 的值——改了
`Setting.txt` 的 `PLAYER2_*` 欄位，內建 Player2 子行程大機率還是會照樣啟動並佔用同樣的
port，而不是被停用。**這條路沒有被任何文件記載為支援的用法，也沒有實測過**，屬於
未驗證／不建議嘗試的範疇，不等於「查到了可行方法」。

### 4.3 但正式比賽的系統架構本身確實是雙方各自連線（非我們能觸發的自測情境）

官方公告 PDF 的系統架構章節（`official/pdftxt_pypdf/announcement-0918.txt:44-68`）：

> (2). 參賽者：**兩組參賽者各別執行各自開發之飛行控制軟體**...
> 圖 1. AI 飛行員擂台賽系統架構：...參賽者1電腦 AI模型 網路線連接(UDP封包收送)... 參賽者2電腦 AI模型 網路線連接(UDP封包收送)...

以及 `announcement-0918.txt:80-85`：「(2). 參賽者電腦：兩組參賽者分別使用參賽者 1
電腦、參賽者 2 電腦，各別執行各自開發之飛行控制軟體」。`official/pdftxt_pypdf/
0-data-desc.txt:37-39` 也說「比賽用主辦方連線程式」這份文件「說明**競賽當天**應該如何
設定 IP 與 PORT 進行連線」——暗示同一套連線機制在正式比賽當天會被重新指向**兩台真的
參賽者電腦**，而不是自動啟動的內建 Player2。換句話說：正式比賽的 Player2 槽位本身**不是
被寫死成 host AI**——只是我們目前拿到、且被官方文件自己定性為「賽前自測用」的這份
`JSB_host_GUI_publish.exe`（民眾公告版）把它接死成內建 AI，讓單一隊伍能自己練習。

### 4.4 結論與對使用者需求的實際意義

- 目前這份可執行檔／Setting.txt 組合**沒有文件記載、也沒有實測驗證過**的方式，能讓
  我們自己的程式取代內建 Player2，在**本機**用真實 host 物理／計分引擎測迎頭交會
  （`--geometry head_on`）。
- 正式比賽當天的架構（兩台參賽者電腦各自連線）意味著「Player2」這個角色概念上不是
  host-only；但那是主辦方在賽事現場才會啟用的連線模式，不是我們能在自己電腦上單方面
  觸發的東西，材料中也沒有另一份「雙外接」版本的 host 程式或文件——**未記載**。
- 因此，目前驗證「我方程式 vs 我方程式」在迎頭幾何下的安全性/行為，唯一可行、且本任務
  已經在用的管道，是本機 `arena/` 模擬器（`--geometry head_on` + `self` 對手，見上面
  run1）——不是真實 host 的物理/計分，但是唯一可重複、可本機執行的替代方案。
