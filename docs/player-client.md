# Player1 連線程式現場操作手冊（`player/player_bfm.py`）

給比賽當天在現場操作筆電的人看。技術細節（協定、封包格式）見 `docs/udp-selftest.md`；本文件只講「現場怎麼開、怎麼看、出事怎麼辦」。

## 1. 開機指令

比賽現場網路拓樸：我方筆電用網路線接主辦方的 HUB，JSBSim 飛行動力學跑在**主辦方電腦**上，我方只收 obs、送 action。所以現場唯一一定要改的參數是 `--host-ip`：

```bash
# 在專案根目錄 <repo> 下執行
.venv/Scripts/python.exe -m player --agent-spec "korea_gylee20k_rg" --host-ip <主辦方電腦的IP>
```

**一定要從完整專案根目錄執行**：player 行程會 import `tools.predictors.kinematic_predictor`，只有專案根目錄在 `sys.path` 上才找得到 `tools` 套件；從別的目錄啟動會 import 失敗。

**一定要指定 agent**：2026-10-04 起沒給 `--agent-spec`／`--agent` 會直接報錯、不啟動（以前會默默跑舊的 `bfm_v0`）。比賽當天用 `korea_gylee20k_rg`（2026-10-16 使用者裁示採用 M60，2026-10-20 改為 M60L8＝M60 加 `look_ahead_s=8`，2026-10-21 改為 B150＝M60L8 加 17 個搜尋出的 bfm 參數值，2026-10-25 改為 A150＝M60L8 加 `state3_A` 的 17 個值、`merge_break_safety_radius_m=150.0`，2026-11-01 改為 `safe_korea_gylee20k_rg`＝韓國冠軍 PPO gylee_20k 外包 RamGuard 與 SafetyWrapper、全用預設值，2026-11-02 改為 `korea_gylee20k_rg`＝同一個策略只外包 RamGuard、不經 SafetyWrapper、全用預設值；第一備援是 `safe_korea_gylee20k_rg`（launcher `launch/p1_safekorea.cmd`／`p2_safekorea.cmd`），第二備援是 A150（`launch/p1_a150.cmd`／`p2_a150.cmd`），第三備援是 B150（`launch/p1_b150.cmd`／`p2_b150.cmd`）；名稱與 `tools/preflight.py` 的 `FINALS_CANDIDATE_SPEC` 逐字相同，見 `docs/finals-day-sop.md` §0 假設 B）。底座 `V1_BASE_0929b` 仍是具名 preset，當退回選項。

或直接跑腳本（效果相同；一樣要在完整專案根目錄執行：player 行程會 import `tools.predictors.kinematic_predictor`，只有專案根目錄在 `sys.path` 上才找得到）：

```bash
.venv/Scripts/python.exe player/player_bfm.py --agent-spec "korea_gylee20k_rg" --host-ip <主辦方電腦的IP>
```

其餘參數平常不用動，列出來備查（預設值對應 `Setting.txt` 的官方標準配置）：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--host-ip` | `127.0.0.1` | **比賽當天一定要改**成主辦方 HOST 電腦在 HUB 上的 IP（跟 `Setting.txt` 的 `PLAYER1_INPUT_IP` 概念對應，那個是主辦方那邊要填的） |
| `--send-port` | `8099`（P1） | 我方送 CMD 給 host 的目的埠，對應 `Setting.txt` 的 `PLAYER1_INPUT_PORT`；**抽到 P2 要改成 `8101`**（`PLAYER2_INPUT_PORT`） |
| `--recv-port` | `8199`（P1） | 我方監聽 OBS 的本地埠，對應 `Setting.txt` 的 `PLAYER1_OUTPUT_PORT`；**抽到 P2 要改成 `8201`**（`PLAYER2_OUTPUT_PORT`）；**要確保主辦方那邊的 `PLAYER1_OUTPUT_IP`（P2 則是 `PLAYER2_OUTPUT_IP`）有填我方筆電的真實區網 IP**（這是主辦方要設定的，出發前先跟他們核對） |
| `--bind-ip` | `0.0.0.0` | 本地監聽哪張網卡，預設全部監聽即可 |
| `--log-dir` | `player/logs/` | 每次執行會在這裡新增一組 `player_bfm_<timestamp>.log`/`.csv` |
| `--agent-spec` | 無（**必填其一**） | 比賽用 `korea_gylee20k_rg`（見上方開機指令；建構在 `arena/agent_spec.py` 的 `KOREA_BUILDERS`；備援 `safe_korea_gylee20k_rg`／A150／B150 的字串見 `docs/finals-day-sop.md` §4；底座 `V1_BASE_0929b` 是具名 preset）；和 `--agent` 二選一，都沒給就報錯 |
| `--agent` | 無（**必填其一**） | 不帶參數的基本 agent（`bfm_v0`／`bfm_v1`／`straight`…），測試用，見第 4 節 |
| `--duration` | 不設（跑到 Ctrl+C） | **正式比賽不要加這個參數**，只有測試/demo 才用；一場比賽之內讓它一直跑，靠自動偵測回合切換撐過整場，不需要每局重開；換下一場才重開（`docs/finals-day-sop.md` §2） |
| `--resume` | 不設 | **只在回合進行中、經裁判獲准重啟時加**：這一回合第一個有效位置的 CMD 就送 `player_state=2`（主辦 Q28 允許），不必花約 1 秒走 0→1→2；位置無效時照舊送 0。只對重啟當下那一回合有效：封包中斷超過 2 秒（例如 STOP→INIT）之後的新回合，自動恢復正常握手。正常開局與回合間重開都不要加；正常開機時 `[BOOT]` 行應顯示 `resume=off`。見第 3 節最後一列 |

正式比賽下指令（依抽籤結果二選一；Host 電腦是 192.168.1.1，port 與範例程式 `pkg1008/AirCombat_Train_Test/player1_Loadmodel.py:32-45` 相同，主辦 Q33 確認比賽當天必須相同；檢入時以主辦現場給的值為準，不同就照現場改；要在完整專案根目錄執行，原因同上）。P1／P2 每場比賽抽一次、回合間不換，換場時抽到的位置可能不同，要重設 IP（`docs/static-ip-sop.md` §2）並用對應的那條重啟 player：

抽到 P1（我方電腦 192.168.1.3）：

```bash
.venv/Scripts/python.exe -m player --agent-spec "korea_gylee20k_rg" --host-ip 192.168.1.1 --send-port 8099 --recv-port 8199
```

抽到 P2（我方電腦 192.168.1.4）：

```bash
.venv/Scripts/python.exe -m player --agent-spec "korea_gylee20k_rg" --host-ip 192.168.1.1 --send-port 8101 --recv-port 8201
```

> P2 這條路徑已在本機測過：2026-10-22 在 HOST 副本用 8102/8202 通過（`runs/p2-host-probe-2026-10-22/`），11/01、11/02 在 10/08 HOST exe 用 8101/8201 打過（`runs/korea-exe-p2-2026-11-01/REPORT.md`、`runs/korea-exe-p2-2026-11-02/`，都是同機 `127.0.0.1`，只是測試配置）。還沒測的是賽日雙機配置和決賽 build（見 `docs/finals-day-sop.md` §0）。
>
> **抽到 P2 時，本文件與 `docs/finals-day-sop.md` 其他沒有帶 port 旗標的 player 指令（第 1 節開頭的指令、`--resume`、`--no-start-gate`、退回 `bfm_v0`／`straight` 等）都要自己補上 `--send-port 8101 --recv-port 8201`**；沒補就會用 P1 的預設 8099／8199，送不到 P2 的 Host 輸入埠。

啟動後終端機會即時印出（同時寫進 log 檔）每一輪的 `[ROUND] starting round N`、逾時提示等訊息；程式是單執行緒、封包驅動（不是自己的時鐘），收到 host 的 OBS 才會動作，沒收到就用「保持上一動作」或安全預設值撐著，絕不會因為漏包而丟例外中斷。

## 1a. 如何停止 player（2026-09-25 決賽筆電實測踩雷後新增）

**決賽當天 2026-09-25 的實測教訓**：`player_bfm.py` 被背景啟動、沒有接自己的 console 時，
`taskkill /F` 是當時唯一能用的停止手段，但那是硬殺（`TerminateProcess`，不會跑任何 Python
收尾程式碼）——`--dump-raw` 的 `raw_obs.bin` 與 CSV 都停在 0 bytes、log 沒有 `[SUMMARY]`
收尾行（詳見 `docs/e2e-official-host.md` §6.5）。現在程式內建三種**乾淨**停止方式，全部會走
同一個收尾（印 `[SUMMARY]`、flush/close 所有檔案），另外 CSV／`--dump-raw`／log 本身也已
經改成至少每秒（或每 60 個封包）落地一次，就算真的被硬殺，頂多只丟最後不到 1 秒的資料：

| 方式 | 怎麼做 | 適用情境 |
|---|---|---|
| **stop-file（現場背景啟動時優先用這個）** | 建立旗標檔（預設路徑 `player/STOP`，可用 `--stop-file` 改）：<br>PowerShell：`New-Item player/STOP`　Bash：`touch player/STOP` | 沒有自己 console、送不到 Ctrl+C 的情況（背景啟動、遠端代管）；程式每秒檢查一次，偵測到後會印 `[SUMMARY]`、flush/close 所有檔案、**自動刪除該旗標檔**，2 秒內結束 |
| **Ctrl+C** | 終端機視窗按 `Ctrl+C` | 一般現場操作（本檔第 1 節說的「一場比賽之內讓程式一直跑」，終端機視窗保持可見的情況） |
| **CTRL_BREAK_EVENT**（`SIGBREAK`） | 需要啟動子行程時就加 `CREATE_NEW_PROCESS_GROUP`，再送 `CTRL_BREAK_EVENT`；一般是寫控制腳本的人才會用到，現場手動操作用不到 | 有代管腳本、需要送訊號但沒有互動 console 時 |
| `taskkill /F`（**不得已才用**） | `taskkill /PID <該PID> /F`（只用精確 PID，絕不用程式名稱批次砍，見 `docs/udp-selftest.md` 已知坑#3） | 上面三種都用不了時的最後手段；**現在也只會丟最後不到 1 秒的資料**（每秒 flush/fsync 已經落地大部分內容），不再是 0 bytes，但收尾不到、log 不會有 `[SUMMARY]`，能免則免 |

**怎麼確認收尾乾淨**：看終端機或 log 檔尾端有沒有
`==================== SUMMARY ====================` 區塊；有就是乾淨收尾，沒有就代表是被
硬殺（`taskkill`／工作管理員強制結束等）。

**fsync 的成本量測**（2026-09-25，本機微基準測試，模擬 60Hz、600 tick／10 秒的處理迴圈，三
組對照：A 完全不 flush、B 每個封包都 flush（`--dump-raw` 舊行為）、C 現在的設計——每秒或
每 60 個封包才 flush+fsync 一次）：

| 組別 | 一般 tick 平均 | 一般 tick p99 | 備註 |
|---|---|---|---|
| A（完全不 flush，基準） | 0.038ms | 0.141ms | 純 struct pack/unpack + 寫入緩衝區的成本 |
| B（每個封包都 flush，舊 `--dump-raw`） | 0.081ms | 0.191ms | 約基準的 2 倍，因為每個 tick 都多一次 flush syscall |
| **C（現行設計，每秒/60 tick 一次 flush+fsync）** | **0.040ms**（582/600 個非維護 tick） | **0.072ms** | 跟基準幾乎沒差——維護 tick 只佔 18/600（3%） |

C 組真正執行 flush+fsync 的那 18 個維護 tick，另外單獨量測：平均 **3.286ms**、最大
**11.858ms**——遠低於 60Hz 一個 tick 的 16.7ms 週期，也低於 `RECV_POLL_TIMEOUT_S`
的 30ms，不會造成漏包判定。結論：**每秒一次 fsync 的成本可接受**——一般 tick 的處理延遲沒
有明顯上升（0.038ms → 0.040ms，在量測雜訊範圍內），只有大約每 33 個 tick 才會出現一次幾
毫秒等級的短暫停頓，且時機是可預期的（固定節奏，不是隨機卡頓），這是採用「每秒/每 60 個
封包才 fsync 一次、不逐封包 fsync」設計的依據。

## 2. 賽前檢查清單

出發前一天與到場後各做一次：

- [ ] **venv 可以跑**：`cd` 到專案根目錄後執行 `.venv/Scripts/python.exe -c "import numpy, arena; print('ok')"`，能印出 `ok` 才算過。
- [ ] **防火牆已放行**：現場第一次執行 `player_bfm.py`（或先前已用同一台筆電、同一個 Windows 帳號跑過）時，若跳出 Windows 防火牆詢問視窗，**必須手動點「允許」**（公用與私人網路都要勾），否則收不到 host 送來的 OBS 封包。建議提早在家照下方「先跑一次乾跑」跑一次，先把這個對話框處理掉，現場才不會臨時卡關。2026-11-04 主辦另要求出發前把防火牆網域、私人、公用三個設定檔全關（`docs/static-ip-sop.md` §2.1），全關後就不會跳這個視窗。
- [ ] **電源**：筆電接電源線，不要只靠電池（比賽可能持續數小時，且掉電比掉封包更致命）。
- [ ] **網路線接妥**：確認接到主辦方 HUB 而不是自己的 wifi/熱點；`ipconfig` 確認拿到區網 IP（不是 169.254 開頭的 APIPA 位址，那代表沒真的連上）。
- [ ] **`--host-ip` 已改成主辦方電腦的真實 IP**（不是 `127.0.0.1`）——這是現場最容易漏改的一步，建議寫在便利貼貼在筆電上。
- [ ] **跟主辦方核對 `Setting.txt`**：口頭或書面確認他們那邊的 port 跟我們這一場抽到的位置一致（抽到 P1：`PLAYER1_INPUT_PORT=8099`、`PLAYER1_OUTPUT_PORT=8199`；抽到 P2：`PLAYER2_INPUT_PORT=8101`、`PLAYER2_OUTPUT_PORT=8201`）、`RUN_FPS=60`；對應的 `PLAYER1_OUTPUT_IP`（P2 則 `PLAYER2_OUTPUT_IP`）已經填成我方筆電的真實 IP（P1 範例 192.168.1.3、P2 範例 192.168.1.4，不是 `127.0.0.1`）。（Q30 補註：主辦沒有回答 Setting.txt。公告寫主辦單位於檢入區指定參賽雙方的 IP 與 PORT，再由雙方自行輸入（`official/pdftxt_pypdf/announcement-0918.txt:252-253`；1008 版用詞是「檢錄」，`docs/package-diff-2026-10-08.md:76`）；09-30 主辦也說「固定 IP，由主辦指定」（`docs/line-questions.md:43`）。參賽者 1 或 2 由抽籤決定（`official/pdftxt_pypdf/announcement-0918.txt:250`），主辦 10-19 答每場比賽抽一次、回合間不換，且比賽當天 IP 與 port 必須與範例程式相同（`docs/arena-spec.md` Q33）。）
- [ ] **先跑一次乾跑**：正式開賽前照下方指令自己模擬一次 host，`tools/mock_host.py` 用嚴格模式，模擬正式比賽版的規則。確認 `player_bfm.py` 能正常握手、mock 的 `[SUMMARY]` 顯示 START 後被拒 0 筆（`CMD ignored after START: 0`）、logs/ 有新檔案產生，再拔線接去主辦方 HUB。（指令要在完整專案根目錄執行：player 行程會 import `tools.predictors.kinematic_predictor`，只有專案根目錄在 `sys.path` 上才找得到。）

```bash
# 1) 主要視窗：先啟動 player，等它印出 [BOOT]（收 OBS 的 socket 已經 bind 好）
.venv/Scripts/python.exe -m player --agent-spec "korea_gylee20k_rg" --duration 60
# 2) 另開一個終端機視窗：看到 [BOOT] 之後才啟動 mock（嚴格模式＋1.5 秒靜止期）
.venv/Scripts/python.exe tools/mock_host.py --duration 10 --hold-init-s 1.5 --strict-player-state
```

為什麼這樣跑：正式比賽版的規則是回合開始（START）後只採用 `player_state=2` 的 CMD，state≠2 的一律不採用（主辦 Q26；2026-10-10 Q29 確認，`docs/arena-spec.md`）。`--strict-player-state` 模擬這個規則；`--hold-init-s 1.5` 讓每回合開頭先送 1.5 秒靜止不動的封包、之後才 START，我方在這段時間走完 0→1→2 握手（第 61 個封包變 2，約 1 秒），就像正常開局；`--duration 10` 已經包含這 1.5 秒。**player 一定要先啟動**：mock 一啟動就送回合的第一個封包，player 晚了約半秒以上才開始收，握手就會拖到 START 之後，那幾筆 state=1 的 CMD 會被算成被拒。mock 印完 `[SUMMARY]` 就可以在主要視窗按 Ctrl+C 停 player（一樣會印 player 的 `[SUMMARY]`）。`tools/preflight.py` 第 5 項照同樣的順序自動跑一次（player 用 `--agent bfm_v0`），要求下面的 mode 是 strict、`CMD after START` 大於 0、`CMD ignored after START` 是 0。不加 `--strict-player-state` 就是預設模式（模式只由這個旗標決定；`--hold-init-s` 只決定靜止期多長、也就是 START 在第幾秒，不影響模式），模擬的是 10/08 新版 HOST（測試版）：回合開始後任何 `player_state` 的 CMD 都採用（測試版還沒加入這個限制），所以乾跑不用預設模式。

mock 結束時印的 `[SUMMARY]` 裡，和 `player_state` 有關的是下面四行（2026-10-10 照上面兩行指令實跑一次的輸出，另加 `--log-dir`、`--stop-file` 指到暫存目錄、player 用 stop-file 停；行首時間省略）：

```text
[SUMMARY] player-state mode   : strict (Q26 text: after START only state 2 is applied)
[SUMMARY] CMD after START     : 511
[SUMMARY] CMD ignored after START: 0 (by state: {})
[SUMMARY] last applied CMD: roll=-1.000 pitch=+0.287 yaw=+0.000 throttle=1.000 state=2
```

- `player-state mode`：用的是哪種規則。標準乾跑要是 `strict (...)`；不加旗標的預設模式印 `as measured on the 10/08 HOST (every state is applied)`。
- `CMD after START`／`CMD ignored after START`：START 之後收到幾筆 CMD（10 秒的回合扣掉 1.5 秒靜止期，約 500 筆）／其中幾筆沒被採用（括號裡按 state 分開計數）。**標準乾跑的被拒筆數必須是 0**；不是 0 代表正式比賽版會丟掉這些指令，state 1 表示 START 時握手還沒走完。
- `last applied CMD`：最後一筆被採用的 CMD，應該是 `state=2`。

## 3. 故障排除對照表

每次執行結束（Ctrl+C 或程式自己停）都會在 log 檔尾端印出 `[SUMMARY]` 區塊，裡面有 `elapsed`、`rounds started`、`OBS recv`、`CMD sent`、`hold ticks`、`bad-size OBS`、`unpack errors`、`last player_state`、`csv` 幾個欄位，出狀況時先看這裡。

| 症狀 | 可能原因 | 怎麼查 / 怎麼救 |
|---|---|---|
| Host GUI 上 Player1 初始化狀態方塊一直不亮（INIT 按了但沒反應） | (a) `--host-ip` 沒改成主辦方 IP、或打錯；(b) 我方 `player_bfm.py` 根本沒啟動或已經當掉；(c) 防火牆擋住入站 UDP；(d) 網路線沒接好 | 先看我方終端機有沒有在跑、有沒有印錯誤訊息；`netstat -ano \| findstr 8199` 確認有人在聽這個埠；`ping <主辦方IP>` 確認網路通；重新確認 `--host-ip` 拼字 |
| 完全沒收到封包（`OBS recv` 一直是 0） | 同上，另外可能是主辦方那邊的 `PLAYER1_OUTPUT_IP` 沒填對我方 IP，或他們根本還沒按 START | 跟主辦方確認他們畫面上的 `HOST STATE` 是不是已經到 `RUNNING`；用 `tools/mock_host.py` 先驗證我方程式本身沒問題，排除是不是我方的鍋 |
| `hold ticks` 數字一直往上衝、且長時間居高不下 | 網路品質差／掉包率高，或主辦方那邊卡頓；**注意**：乾淨連線下本來就會有約 5-20% 的 hold（Windows 計時器精度限制，屬於已知、無害的現象，見 `player/player_bfm.py` 的 `RECV_POLL_TIMEOUT_S` 註解），只有「持續飆高、幾乎每個 tick 都 hold」才是真的異常 | 看 `hold ticks` 相對 `OBS recv` 的比例（正常應該遠小於 1:1）；比例接近 1:1 才需要緊張，檢查網路線/HUB 埠是否鬆脫 |
| `last player_state` 卡在 `0.0` 或 `1.0` 不會變 `2.0` | host 一直沒有連續送滿 60 個封包讓狀態機跳到「RUNNING」（`packet_count > 60`），可能是 host 端還沒真正開始送、或封包遺失率太高 | 看 `OBS recv` 是否持續在增加；若持續增加但 `player_state` 卡住，可能封包內容有問題（看 `bad-size OBS`/`unpack errors` 是否非 0）。主辦 2026-10-06 答覆說回合開始後 state≠2 的 CMD 不採用、host 沿用上一筆有效指令；2026-10-10 主辦確認正式比賽版照此執行（`docs/arena-spec.md` Q29）。10/08 新版 HOST 實測照樣採用，是因為那一版是測試版、還沒加入限制（`docs/host-parity-runtime-2026-10-08.md` §4）。所以在正式比賽，卡在 0 或 1 時我方的指令全部不會被採用，要立刻處理：回合中先報告裁判，獲准後加 `--resume` 重啟（最後一列）。 |
| `bad-size OBS` 或 `unpack errors` 非 0 | 收到的封包大小/格式跟預期的 208-byte／26 個 float64 不符——通常代表協定版本不對，或收到別的程式的雜訊封包 | 確認主辦方用的是官方最新版 host、埠號沒有被別的程式佔用（`netstat` 檢查 8199 是不是只有我方 client 在聽） |
| 程式印出例外或直接關掉終端機視窗 | 理論上不應該發生（設計上所有例外都會被接住、寫進 log、不會讓主迴圈中斷），若真的整個程式跳出，去看 log 檔最後幾行的錯誤訊息 | 這是設計外行為，**回合間**：立刻重新執行同一條開機指令（第 1 節指令）即可，不影響下一局，因為每次重啟都是乾淨狀態。**回合進行中**：先向裁判報告、獲准後才重啟（主辦 2026-10-06；比賽不暫停），重啟指令加 `--resume`，見最後一列。重啟後看到程式開始送 CMD 就立刻離開操控設備（主辦 2026-10-06 追問答覆：HOST 順利再次收到我方封包時隊員應立即離開） |
| 一局打完換下一局，Player1 狀態沒有自動重置 | 正常情況下 `player_bfm.py` 會自己偵測到 host STOP→INIT 造成的封包空窗（超過約 2 秒），自動幫內部 agent 重置，log 會印 `[ROUND] starting round N`；如果沒看到這行，代表沒偵測到空窗（Q30 補註：回合中的 OBS 空窗超過 2 s 也會觸發這個重置，`--resume` 不會延續到那之後（`player/player_bfm.py:357-371`）。10/08 測試版在 STOP 後約 0.1 s 停送 OBS（r09，`runs/host-parity-2026-10-08/r09-ig/ig_analysis.txt:30`）；決賽 HOST 的 STOP→INIT 與 FREEZE 會不會停送 OBS，沒測過。） | 檢查 log 有沒有 `[ROUND]` 字樣；真的沒有自動重置的話，回合間直接 Ctrl+C 重開（第 1 節指令）最保險，不用等 |
| 回合進行中 player 當掉／軟硬體異常 | 我方斷線，比賽不暫停。主辦 2026-10-06 答覆（Q26）：重連方須自動送 `player_state=2`，回合開始後 state≠2 的 CMD host 不採用；2026-10-10 主辦確認正式比賽版照此執行（Q29）。10/08 新版 HOST 實測照樣採用，是因為那一版是測試版、還沒加入限制 | 先向裁判報告，獲准後用開機指令**加 `--resume`** 重啟（`docs/finals-day-sop.md` §5）：`.venv/Scripts/python.exe -m player --agent-spec "korea_gylee20k_rg" --host-ip <主辦方電腦的IP> --resume`。這一回合第一個 CMD 就送 state=2（主辦 Q28 允許），下一回合自動恢復正常握手。log 應依序出現 `[BOOT] … resume=on`→`[ROUND] starting round 1`→`[RESUME] round 1: …`→`[GATE] … closed`→`[GATE] … opened`→`[ROUND] round 1 reset`→`[GSIGN]`；飛機若剛好在推桿，`[GSIGN]` 後面會多一行 `[WARN] obs[14] sign check`，重啟時屬正常（第 6 節）。忘了加 `--resume` 也能重連，只是前約 1 秒送 state=1：正式比賽版會丟掉這約 1 秒的指令（Q26、Q29）；10/08 的測試版照樣採用。用嚴格模式的 mock 實測：正常重啟 60 筆被拒，`--resume` 0 筆（`runs/resume-2026-10-08/demo_summary.txt`）。看到程式開始送 CMD 就立刻離開操控設備（主辦 2026-10-06：HOST 順利再次收到封包時隊員應立即離開）；這條指令要在完整專案根目錄執行（player 行程會 import `tools.predictors.kinematic_predictor`） |

## 4. 中途換演算法（比賽規則允許 3 分鐘內換算法）

`--agent` 參數決定內部真正在下決策的演算法，目前可選：

- `bfm_v0`（舊主力；2026-10-04 起 `--agent` 沒有預設值）：規則式追蹤 + `SafetyWrapper`（防撞地/過載/失速保護），本地測試對直飛對手 10/10 達成錐形攻擊條件。
- `straight`：最簡單的直飛 baseline，只在需要對照或 `bfm_v0` 出狀況時的備援用。

換法：**這個參數只能在啟動時指定，不能在跑起來的時候動態切換**，所以「換演算法」在實務上等於「Ctrl+C 停掉目前的 process，用新的 `--agent` 值重新執行開機指令」：（指令要在完整專案根目錄執行：player 行程會 import `tools.predictors.kinematic_predictor`，只有專案根目錄在 `sys.path` 上才找得到。）

```bash
# 例：改用 straight
.venv/Scripts/python.exe -m player --host-ip <主辦方電腦的IP> --agent straight
```

因為 `player_bfm.py` 重開後會用乾淨狀態等待下一次 host 的 INIT／OBS，只要在比賽規則允許的「回合之間、3 分鐘內」這段空檔做這件事，不會影響裁判認定的連線狀態；回合進行中的重啟是另一回事：要先經裁判獲准，並加 `--resume`（第 3 節最後一列）；只是要注意**重開後前一段的 log/csv 會是新的檔案**（檔名帶新的 timestamp），賽後要對照多段 log 記得都收集起來。

## 5. 開賽閘門（Start Gate，協定合規）

依據 `official/pdftxt_pypdf/announcement-0918.txt` PAGE13「六、參賽者注意事項」第 2 點：參
賽方如果內部有積分/累計等功能，必須確實收到「經緯度開始變化、且該數值不等於初始化時收
到的經緯度初始位置」之後才正式開始競賽。`player_bfm.py` 內部會驅動 agent（有內部狀態/決
策累積），所以屬於這條規則管的對象，因此在封包處理層（不是 agent 決策邏輯本身）加了這個
閘門，**預設開啟**。

行為：每回合開始時記錄第一筆封包的 lat/lon 當作這回合的「初始值」；在收到的 lat/lon 還沒
跟初始值不同之前，**不會把 obs 交給 agent、也不會呼叫 agent 的 `reset()`/`act()`**（不累
積任何回合內狀態），只送出中性/安全控制（wings-level、不轉不偏、油門用既有的安全預設
值）。一旦收到的 lat/lon 跟該回合初始值不同，閘門解除，這時才呼叫 `agent.reset()`（用「閘
門解除那一刻」的封包當作 agent 的起始位置/姿態/速度，不是用被扣住的那筆初始封包），接著
才開始呼叫 `agent.act()` 真正飛。`player_state`（0→1→2）握手（`docs/finals-day-sop.md` §3）
不受這個閘門影響，照常進行。回合進行中重啟時，閘門約第 2 筆封包就開（不會卡住）。`player_state` 平常要到第 61 個封包（約 1 秒）才回到 2；獲准重啟時加 `--resume`，第一個封包就送 2。正式比賽版在回合開始後只採用 state=2 的指令（主辦 Q26；2026-10-10 Q29 確認）；10/08 新版 HOST 實測也採用 state 0／1，是因為那一版是測試版、還沒加入限制。加了 `--resume`，就不會丟掉這約 1 秒。每次 STOP→INIT 造成的新回合（第 3 節「一局打完換下一局」那一
列），閘門會跟著重新關上、重新等待。

**Log 關鍵字**（出狀況時先看這幾行，`grep GATE player/logs/player_bfm_<timestamp>.log`）：

- `[GATE] round N closed: waiting for lat/lon to change from init (lat=..., lon=...)`：這回
  合閘門剛關上，正在等飛機真的開始動。
- `[GATE] round N opened at tick=... t=...s (lat=... lon=...)`：閘門解除的那一刻，`tick` 是
  該回合第幾個封包、`t` 是程式啟動後經過幾秒；緊接著下一行應該就是
  `[ROUND] round N reset: lat=...`（agent 從這裡才真正開始飛）。
- 若某回合遲遲看不到 `opened` 那一行，代表閘門還關著——正常情況下應該是「飛機真的還沒開
  始動」（跟主辦方或 Host GUI 核對），不是我方故障；只有確認是我方判斷邏輯誤判時才考慮下
  面的繞過選項。

**何時用 `--no-start-gate`**：只有在確認閘門判斷邏輯本身有問題（例如一直卡在 `closed:`
但主辦方那邊飛機明明已經在動）時才加這個旗標繞過。這種情況通常發生在回合進行中，所以要先向裁判報告、獲准後才 Ctrl+C 重開，而且同時加 `--resume`（第 3 節最後一列）：（指令要在完整專案根目錄執行：player 行程會 import `tools.predictors.kinematic_predictor`，只有專案根目錄在 `sys.path` 上才找得到。）

```bash
.venv/Scripts/python.exe -m player --agent-spec "korea_gylee20k_rg" --host-ip <主辦方電腦的IP> --no-start-gate --resume
```

之後在回合間（3 分鐘窗口）改回預設：`--no-start-gate` 與 `--resume` 都拿掉，再重開一次。

停用後，agent 從每回合的第一個封包就直接開始 `reset()`/`act()`，不會再等 lat/lon 變化，也
不會再印 `[GATE]` 相關 log。**正式比賽預設不要加這個旗標**——這是主辦方明文要求的合規行
為，停用等於放棄這條保護；只在明確判斷是誤判、且時間壓力下需要先求能動再說時才用。

## 6. G 值（obs[14]）的符號（2026-10-08 起）

10/08 新版 HOST 送來的 G 值（obs[14]）是 JSBSim 原值：平飛約 −1，拉桿時更負（實測見 `docs/host-parity-runtime-2026-10-08.md` §2）。我方所有控制程式——`bfm_v1`、`bfm_v0`、`SafetyWrapper`（防撞地／過載／失速保護）——用的是「拉桿為正」的慣例：平飛約 +1，拉桿時更正。這也是舊版 HOST 與 arena 的慣例。

`player_bfm.py` 收到封包後只做一次轉換：交給 agent 的那一份把 obs[14] 取負（`arena/host_obs.py` 的 `host_obs_to_agent_obs`）。其他地方一律保留 HOST 送來的原值：

- CSV 的 `obs14` 欄是原值（新版 HOST 平飛約 −1），不是 agent 看到的值。
- `--dump-raw` 是原始封包，一個位元組都不改。
- 握手與開賽閘門也看原值。

`tools/mock_host.py` 與 `arena/agents/udp_bridge.py` 是我方自製的「假 HOST」，也照新版 HOST 送原值，所以乾跑測到的是同一條路徑。

**Log 關鍵字**：每回合 agent 重置時（`[ROUND] round N reset:` 的下一行）會印一行：

- `[GSIGN] round N: agent obs[14]=+0.307 (HOST raw -0.307)`：正常。新版 HOST 開局的原值約在 −0.9 到 −0.3 之間，轉換後是正的。（Q30 補註：決賽 HOST 是主辦方自用的 build，不是 10/08 這一版；這一行是現場開局時看得到的符號檢查。）
- 如果 agent 看到的值不是正的，會再印一行 `[WARN] obs[14] sign check: ...`。這代表這台 HOST 送的可能不是原值，例如換回了舊版的「拉桿為正」。這時 agent 的 G 迴路、過載保護、低空改出全部會反向：**不要開打**，先跟主辦方核對 HOST 版本，再回報。程式不會自動判斷或修正符號。
- 例外：回合進行中重啟時，如果飛機剛好在推桿（負 G），也會出現這行警告。這種情況屬於正常。

## 賽日啟動檔（2026-10-21）

**賽日不要手打也不要手貼第 1 節的 `--agent-spec` 字串，改執行 `launch/` 下的啟動檔**（`p1.cmd`／`p2.cmd`；回合中獲准重啟用 `p1_resume.cmd`／`p2_resume.cmd`；換座設 IP 用 `seat_p1.cmd`／`seat_p2.cmd`；備援另有 `*_safekorea*.cmd`、`*_a150*.cmd`、`*_b150*.cmd`）。它們由 `tools/make_launchers.py` 從 `tools/preflight.py` 的 `FINALS_CANDIDATE_SPEC` 產生，本檔與 `docs/finals-day-sop.md`、`docs/static-ip-sop.md` 內的字串副本由 `tests/test_launchers.py` 自動逐字核對。用法見 `docs/finals-day-sop.md` §2 第 4 步。何時從候選退回 `safe_korea_gylee20k_rg`／A150／B150、由誰決定、怎麼切，見 `docs/finals-day-sop.md` §5「退回判準」。
