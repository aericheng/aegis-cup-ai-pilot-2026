# A5：官方主辦方連線程式（JSB_host_GUI_publish.exe）端對端驗證

狀態：**GUI 自動化在「Windows 防火牆同意對話框」這一步被系統本身擋下，無法再往前**。以下記錄已驗證的事實、已排除的假設，以及交接給人工操作者的確切步驟。`player_bfm.py` 本身（deliverable #1）已透過 `tools/mock_host.py` 完整驗證（見 A1/A3/A4 測試與 `docs/player-progress.md`），本文件只涵蓋「對官方 exe 實測」這一項。

## 1. 已確認的事實

- exe 路徑：`AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/JSB_host_GUI_publish.exe`，設定檔在同目錄 `Setting.txt`。
- `Setting.txt` 內容（原始，未修改）：`PLAYER1_INPUT_PORT: 8099`、`PLAYER2_INPUT_PORT: 8101`、`PLAYER1_OUTPUT_IP/PORT: 127.0.0.1 / 8199`、`PLAYER2_OUTPUT_IP/PORT: 127.0.0.1 / 8201`、`RUN_FPS: 60`，與 `player/player_bfm.py` 的預設值（`--send-port 8099`、`--recv-port 8199`）一致。
- **新發現，與 `docs/udp-selftest.md` 原先記載不符**：`JSB_host_GUI_publish.exe` 一啟動就立刻 bind UDP `0.0.0.0:8099` 與 `0.0.0.0:8101`（用 `netstat -ano` 實測確認），**不等**按下 INIT、也不等 Windows 防火牆同意——`udp-selftest.md` 先前記載「啟動 3 秒內不開 socket」的說法在這個 build 上不成立，需要更新（本次任務範圍不含修改該文件，僅記錄於此）。
- GUI 是 Tkinter 寫的（UI Automation ClassName 全是 `TkTopLevel` / `TkChild` / `Static` / `Button`），視窗標題 `JSBsim HOST - Match Control`。畫面上有 `INIT PLAYERS STATE`、`START`、`FREEZE`、`STOP` 四顆按鈕，以及 `HOST STATE`（目前 `STOPPED`）、`MATCH TIMER`（`00:05:00.00`）、Player1/Player2 初始化完成狀態方塊。
- 啟動後 Windows 立刻彈出防火牆同意對話框：「是否要允許公開和私人網路存取此應用程式？JSBsim Host Publish GUI」，含「允許」/「取消」兩顆鈕，**本 agent 全程未點擊此對話框**，目前仍原樣開著。

## 2. 嘗試過的自動化方法（依任務指示上限 3 種，實際用了 2 種即得到明確、可解釋的失敗結論）

### 方法 1：UI Automation `InvokePattern`（失敗，確定不可行）
用 `System.Windows.Automation` 列舉整棵視窗樹（32 個子元素），逐一呼叫 `GetSupportedPatterns()`。結果：**沒有任何一個元素支援任何 UIA pattern**（`Name` 全是空字串），包含 INIT/START/STOP 按鈕在內。這是純 Tkinter 自繪元件常見的狀況——canvas/Label 偽裝成按鈕，沒有走 Win32 標準控制項也沒有暴露 accessibility 介面。**結論：這條路線對這個 exe 完全不通，不用再試。**

### 方法 2：`user32.dll` `SetForegroundWindow` + 座標點擊（失敗，且已排除所有能自行修正的假設）
步驟與觀察：
1. 用 UIA 取得視窗的 `NativeWindowHandle`（=329014），呼叫 `SetForegroundWindow` 兩次都回傳 `False`；`GetForegroundWindow()` 事後查詢，前景視窗始終是防火牆對話框（`PickerHost.exe`，標題「Windows 安全性」），不是 JSBSim 視窗。
2. 即便 `SetForegroundWindow` 失敗，仍用 `mouse_event` 對 `INIT PLAYERS STATE` 按鈕的螢幕座標送出點擊（`mouse_event` 是依游標實際螢幕位置送出點擊，理論上不需要前景焦點）。第一次座標抓錯了一列（點到 `MATCH TIMER` 文字列），修正座標後（用截圖量測 button 的 `BoundingRectangle` 反推，並用 `GetDeviceCaps(LOGPIXELSX)`／`AppliedDPI` 確認本機是 96 DPI／100% 縮放、`GetCursorPos` 回報游標確實移動到目標像素）再點一次，**畫面仍完全沒有變化**：`HOST STATE` 仍是 `STOPPED`，INIT 按鈕外觀不變，Player1/Player2 狀態方塊仍是灰的。
3. 每次點擊後都立即重新截圖比對，且額外確認：這兩次點擊**都沒有誤觸防火牆對話框**（對話框「允許」「取消」兩顆鈕全程完整未變化）——點擊座標本來就落在防火牆對話框範圍之外（對話框在畫面右側，INIT 按鈕在左側視窗內）。

**根因判斷**：`SetForegroundWindow` 對這個目標視窗失敗、且座標精準的合成滑鼠點擊仍完全無效，兩者合在一起強烈指向 Windows 本身在有未處理的權限／安全性對話框（本例即防火牆同意框）待決期間，會刻意阻擋所有*對背景應用程式*的合成輸入——這是作業系統對「point-and-click 穿透攻擊」的既有防護機制，不是座標算錯或 DPI 縮放這類可修正的技術問題（DPI 已查證是 100%，座標也已用截圖反推校正並經 `GetCursorPos` 二次確認）。也就是說，**在防火牆對話框被人工按下「允許」之前，任何滑鼠/鍵盤合成輸入都不太可能打到 JSBSim 視窗**——第三種方法（例如改用 `SendInput`、`keybd_event` 鍵盤 Tab+Enter 導覽、或 `AttachThreadInput`）大機率會撞上同一個系統層阻擋，故依任務指示「不要硬試超過 3 種方法」，在此停止自動化嘗試。

### 為何沒有嘗試方法 3
方法 1、2 的失敗原因已經收斂到同一個根因（系統阻擋輸入穿透安全性對話框），而非「這個特定技巧沒選對」；繼續換技巧（SendInput／鍵盤導覽／AttachThreadInput）預期會撞上同一道牆，價值很低。且不論如何都不能自動點防火牆對話框本身，所以卡點是固定的：**必須先有人工介入按下「允許」**，這一步之後才有意義再嘗試任何自動化按鈕點擊。

## 3. 交接給人工操作者的確切步驟

**後續更新（2026-09-19 16:40）**：自動化實際上在使用者按下防火牆「允許」後，用 `SetForegroundWindow`+`SetCursorPos`+`mouse_event` 座標點擊 INIT(340,319)、START(197,464) 成功——第 2 節「方法 2 失敗」的結論僅適用於防火牆對話框待決期間，防火牆一旦放行、系統不再阻擋合成輸入穿透到背景視窗，座標點擊就正常生效。完整跑一輪的結果見第 4 節。

目前現場狀態（截至本文件撰寫時）：
- `JSB_host_GUI_publish.exe`（PID 31040）正在執行中，`HOST STATE = STOPPED`，Windows 防火牆同意對話框開著、未處理。
- `player/player_bfm.py` client 也正在執行中（`python -m player --duration 1800 --log-dir player/logs`，本次重啟於 2026-09-19 16:22:11，log 檔 `player/logs/player_bfm_20260919-162211.log`），已經 bind 好 `0.0.0.0:8199` 在等 OBS 封包，只要 host 開始送封包就會立刻開始運作，不需要重開。若操作者拖太久導致 30 分鐘逾時，重新執行同一條指令即可（見 `docs/player-client.md` 開機指令）。

人工需要依序做的事：

1. **點防火牆對話框「允許」**（私人與公用網路皆允許，若分開兩個核取方塊都勾選）。這一步是本 agent 依指示不能代做的部分。
2. 在 `JSBsim HOST - Match Control` 視窗點 **`INIT PLAYERS STATE`** 按鈕。
3. 等待 Player1／Player2 兩個狀態方塊變成「Host 已收到 Player1/Player2 回傳初始化完成」（因為 player_bfm.py 已經在監聽，理論上應該很快亮起；若 Player1 方塊一直不亮，先檢查 `player/player_bfm.py` 是否還在跑、`netstat -ano | findstr 8199` 有沒有人在聽）。
4. 點 **`START`**（綠色按鈕）開始比賽，`MATCH TIMER` 會開始倒數（預設 5 分鐘）。可以讓它跑完，也可以照 SOP 提前點 **`STOP`** 結束（`3-host-conn.txt` 允許提前結束）。
5. 比賽結束或手動 STOP 後，蒐集以下資訊寫回本文件／回報：
   - Host 的判定結果（GUI 畫面顯示的勝負、或任何 log/CSV 輸出）。
   - `output_acmi/` 目錄下新產生的 acmi 檔檔名。
   - `player2_runtime.log`（若存在）裡記載的官方內建 Player2 是什麼（規則式直飛？SAC？）。
   - `player/logs/player_bfm_20260919-162211.log` 結尾的 `[SUMMARY]` 區塊：OBS recv / CMD sent / hold ticks 數量，藉此確認我方 client 有沒有跟上 60Hz、掉包情況如何。
6. 把上述結果補進本文件的「4. 人工測試結果」章節（目前留白，因為到本 agent 停止自動化為止，比賽尚未真正跑過一輪）。

## 4. 人工測試結果

已於 2026-09-19 16:40 完整跑完一輪（5 分鐘整），資料落在 `runs/official-host/2026-09-19-1640/`（`host_record.csv`/`host_record.acmi`/`player2_runtime.log`/`player_bfm_20260919-162211.{csv,log}`）。逐 tick 計分公式的完整逆向分析見 `docs/host-scoring-reverse.md`；本節只記錄這一局的結果數字。

- **勝負**：`host_record.csv` 的 `system_Final_whoiswinner` 全程 0，只有最後一列（t=300.05）翻成 1，判定 **Player1（我方 `player_bfm.py` / bfm_v0）獲勝**。比賽是跑滿 300 秒、`system_time_remaining` 倒數到 0 結束（timeout 判定，非擊殺結束）。
- **HP／擊殺**：Player1 全程 `RemainingHP=180`（未被鎖定過）；Player2 從 180 掉到 **136**（累積 44 個 tick 進入攻擊錐，分 7 段：t≈80.8、103.8、109.9、126.9、219.6、222.1、238.8 秒），未達成擊殺門檻（需累積滿 180 tick＝3 秒）。
- **攻擊錐時間**：Player1 累積攻擊優勢時間（host `Kills` 欄位語意其實是累積秒數）44/60 ≈ **0.733 秒**；Player2 全程 0（TA2 從未小於 90°，代表 Player2 的機鼻從未指向 Player1）。
- **高度**：Player1 7,688.7–10,985.3 ft；Player2 9,892.6–10,234.0 ft（Player2 全程貼近初始高度，符合「level-flight」的描述，沒有主動掉高度）。
- **G 力**：Player1 -2.49G ~ **+9.33G**（8 個 tick 超過 9G、36 個 tick 超過我方 SafetyWrapper 的 8.5 硬上限——經查是 `arena/agents/safety.py:104-109` 的 G-limit 規則因 elevator/g_acc 符號假設與官方主機實際符號相反而**全程未生效**，屬競賽等級安全性 bug，詳見 `docs/host-scoring-reverse.md` E 節/F 節第 5 條）；Player2 -1.47G ~ +4.08G。
- **對手身分**：`player2_runtime.log` 明確記載 `[BOOT] Random level-flight PID controller ready (SAC disabled)`，PID 目標固定 `Turn Right, Target Roll=+60°`，確認是主辦公告的內建規則式對手（非 SAC）。
- **我方 client 60Hz 表現**（`player_bfm_20260919-162211.log` `[SUMMARY]`）：`OBS recv=18879`、`CMD sent=32104`、`hold ticks=13225`、`bad-size OBS=0`、`unpack errors=0`——協定層零異常，hold（重送）比例偏高但均為 Windows socket-timeout 輪詢造成的無害重送（見 `docs/player-client.md` 已知現象），實際 60Hz 對位無漏包。
- **主機計分公式**：AttackAdvantage/PositionAdvantage/攻擊錐門檻/g_acc 定義/FinalAdvantage 分解，均已逐 tick 精確擬合（最大誤差 <1e-3，多數欄位到浮點精度等級），完整公式、混淆矩陣與 `arena/` 需要修改的清單見 `docs/host-scoring-reverse.md`。

## 5. 給未來維護者的補充

- 若之後想再挑戰自動化：真正的前提是「先讓防火牆對話框消失」（不論是人工點、或是這台機器上此程式已經被加進防火牆允許清單而不再跳出）。防火牆已經允許之後，再重新試方法 2（座標點擊，本文件已提供正確座標推算方式：用截圖 + `BoundingRectangle` 反推，記得畫面縮放係數是螢幕實際解析度／截圖顯示解析度）。
- 若仍然點不動，才值得認真試方法 3（鍵盤 Tab/Enter 導覽、或 `SendInput` 取代 `mouse_event`、或 `AttachThreadInput` 後再 `SetForegroundWindow`）。
- `docs/udp-selftest.md` 「啟動 3 秒內不開 socket」的敘述已被本次實測推翻，建議之後有機會時一併更正（本任務未修改該檔案，因為它不在本次七項交付物清單內）。

## 6. 09-24 開賽閘門的官方 host 二次端對端驗證＋raw 封包位元級證據（2026-09-25）

動機：09-24 幫 `player/player_bfm.py` 加了開賽閘門（經緯度≠回合初始值前不把 obs 交給
agent）與 `SO_RCVBUF` 1 MiB，但只在 `tools/mock_host.py` 上驗過；9/19 那局的
`host_record.csv` 只存 9 位有效數字，理論上無法排除官方主機在 INIT 期間有亞公分抖動讓閘門
提早開——TASK-STATE.md §2h 已記為已知侷限。09-24 主辦已在 LINE 群確認比賽當天系統與這支
`JSB_host_GUI_publish.exe` 完全一致（§7 Q16），值得再實測一次，並這次留下**位元級原始封包**
把這個侷限徹底解掉。

### 6.1 新增的 `--dump-raw`（`player/player_bfm.py`）

在 `PlayerClient._handle_obs_packet` 裡，凡是通過大小/`struct.unpack` 檢查、會讓
`[SUMMARY] OBS recv` 計數器 +1 的封包，*原始 bytes*（未經任何格式化/四捨五入）連同
`time.time()` 收包時間戳，用

```
RAW_DUMP_HEADER = struct.Struct("<dI")   # (recv_wall_time: float64, payload_len: uint32)
```

附加寫進 `--dump-raw PATH` 指定的二進位檔（`player_bfm.py:190-200` 附近
`RAW_DUMP_HEADER`／`PlayerClient._dump_raw`；CLI 定義見 `parse_args` 的
`--dump-raw`）。預設關閉、不影響任何協定/agent 行為；只用於診斷。設計上刻意讓
dump 記錄數與 `[SUMMARY] OBS recv` 永遠算術相等（同一個計數器遞增點），方便驗收。

讀回工具 `tools/read_raw_dump.py`（`iter_records()`／`unpack_obs()`，standalone script，
`tools/` 沒有 `__init__.py`，用法同 `tools/compare_agents.py` 的
`importlib.util.spec_from_file_location`）。

新增 pytest：`tests/test_player_client.py::test_dump_raw_records_match_obs_recv_and_replay_csv_lat_lon`
（對 `tools/mock_host.py` 跑一局，驗證 dump 記錄數＝CSV round-1 非 hold 列數＝
`[SUMMARY] OBS recv`，且每筆記錄用 `unpack_obs()` 解出的 lat/lon 四捨五入到 CSV 同樣的
`{:.9g}` 精度後逐列相符）。`pytest -q tests/` 全數 **60 passed**（59 舊 + 1 新）。

### 6.2 實測：`runs/official-host/2026-09-25-0322/`

流程與 9/19 相同（`docs/finals-day-sop.md`／本文件 §3 SOP），差異只在這次額外加了
`--dump-raw` 且**改用新 cwd 啟動 exe**：

```
.venv/Scripts/python.exe -u -m player --duration 1800 \
  --agent-spec V1_BASE_0929b \
  --log-dir runs/official-host/2026-09-25-0322 \
  --dump-raw runs/official-host/2026-09-25-0322/raw_obs.bin
# （09-25 當次實際是預設 --agent bfm_v0；2026-10-04 起 --agent 沒有預設值，必須明確指定，重做時用 --agent-spec V1_BASE_0929b）
```

exe 以 `Start-Process -FilePath <exe絕對路徑> -WorkingDirectory
runs/official-host/2026-09-25-0322 -PassThru` 啟動（PowerShell）。

**新發現 1：cwd 重導向這次真的生效，但只對部分輸出**——`JSB_host_GUI_publish.exe`
是自解壓/自安裝架構：啟動的 process（本次 PID 48200，`AirCombat_Train_Test/D.../`
下那份）立刻自我結束，真正在跑的是它 fork/relaunch 出的子行程（本次 PID 20216，鏡像路徑
`%LOCALAPPDATA%\JSBsimHost_1_0_0_0\JSB_host_GUI_publish.exe`，但
`Win32_Process.CommandLine` 仍顯示原始路徑字串）。實測結果：`飛行競賽Host端Record_*.csv`
與 `output_acmi/*.acmi` **確實直接寫進我們指定的新 cwd**（`runs/official-host/2026-09-25-0322/`），
不用再像 9/19 那樣人工搬檔；但 `player2_runtime.log`（內建 Player2 的除錯記錄，本身是
`JSB_host_GUI_publish.exe --internal-player2` 的另一個子行程寫的）**仍然固定寫回原始
exe 所在目錄**（`AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/`），
與 cwd 無關——判斷是這個特定 log 路徑用 `sys.argv[0]`／自身模組路徑算出，不是用 cwd。
本次跑完後已手動 `cp` 一份進 `runs/official-host/2026-09-25-0322/player2_runtime.log`
存底；下次仍要記得跑完手動複製這一個檔案。

**新發現 2：Tkinter 視窗自動點擊的完整可行配方**——9/19 的紀錄（§2/§3）只驗過
「防火牆放行後 `SetForegroundWindow`+`SetCursorPos`+`mouse_event` 可行」，但沒說清楚
為什麼、也沒處理「本 agent 自己所在的終端機視窗蓋住目標視窗」這個新坑。本次實測釐清：

1. `CopyFromScreen`（一般螢幕截圖）截到的是**當下實際疊在最上層的視窗**，不是目標視窗
   本身——如果執行 PowerShell 指令的終端機視窗剛好覆蓋同一塊螢幕區域（本次就撞到了：
   第二張截圖截到的是這個 Claude Code 終端機自己的 statusline，不是 JSBsim 視窗），截圖
   會截錯，用這張截圖去反推按鈕座標完全不可靠。**改用 `PrintWindow(hwnd, hdc,
   PW_RENDERFULLCONTENT=2)`**——這是直接向目標視窗要求把內容畫進我們的 bitmap，跟
   z-order／有沒有 focus 無關，驗證用截圖一律用這個，不要用 `CopyFromScreen`。
2. 座標定位改用**顏色比對**而非肉眼估讀：截圖後用 PIL/numpy 找目標按鈕的已知底色
   （INIT 金色 `(200,160,0)`、START 綠色 `(46,125,50)`）的 bounding box 中心，比人眼讀
   截圖精準很多；視窗位置**每次啟動都不同**（本次 `Left=338,Top=338`，9/19 記錄是
   `(340,319)`／`(197,464)` 這組絕對座標——不要沿用舊絕對座標，要重新截圖、重新量測）。
3. 對 Tkinter 視窗送 `WM_LBUTTONDOWN`/`WM_LBUTTONUP` 用 `SendMessage`／`PostMessage`
   **直接送給 hwnd 完全無效**（實測：send 完 `HOST STATE` 仍是 `STOPPED`，Tk 的事件迴圈
   不理會這種合成訊息）；一定要走真正的**全域游標點擊**（`SetCursorPos`+`mouse_event`）。
4. 但全域游標點擊只有在目標視窗真的在最上層/有 focus 時才會打中它，而單純呼叫
   `SetForegroundWindow(hwnd)` 常常靜默失敗（本次第一次呼叫回傳沒報錯但
   `GetForegroundWindow()` 讀回來還是別的視窗）——Windows 的 foreground-lock 限制擋下來
   了。**解法**：`GetWindowThreadProcessId` 拿到目標視窗的 thread id，
   `AttachThreadInput(currentThreadId, targetThreadId, true)` 先把輸入佇列接上，
   再依序 `ShowWindow(SW_RESTORE)`→`BringWindowToTop`→`SetForegroundWindow`，成功後才
   `AttachThreadInput(..., false)` 解開；`GetForegroundWindow()==hwnd` 驗證成功後**在同一次
   PowerShell 呼叫裡**立刻接著 `SetCursorPos`+`mouse_event`，全程不能分成兩次個別的工具
   呼叫（呼叫之間的空檔會被其他視窗搶回 foreground，本次實測踩過一次：INIT 第一次點擊
   因為分成兩次 PowerShell 呼叫而完全沒打中，狀態仍是 `STOPPED`）。
5. 每次點擊後都用 `PrintWindow` 重新截圖驗證狀態真的變了（INIT 後兩個「Host已收到
   PlayerN 回傳初始化完成」方塊由灰轉綠、頂部按鈕變灰色disabled顯示`P1/P2 READY ...
   2`；START 後 `HOST STATE` 由紅色`STOPPED`轉藍色`RUNNING`、`MATCH TIMER`開始倒數），
   不能只信賴函式回傳值。

全程未再跳出防火牆對話框（上次已放行，Windows 記住了這個 exe 的允許狀態），也沒有任何
需要人工介入的對話框。

### 6.3 位元級證據：閘門開啟時機

`raw_obs.bin` 這局共 **12,156** 筆記錄（`tools/read_raw_dump.py` 讀回），與
`player_bfm_20260925-032253.csv` 這局 round=1 且 hold=0 的列數 **12,156** 完全一致
（[SUMMARY] 區塊這次沒有——見 §6.5 收尾的說明——但兩份獨立寫出的檔案互相核對，效力等
同）。逐筆比對每筆 payload 前 16 bytes（lat/lon 兩個 float64，offset 0/8）：

- 第 0～1333 筆（共 1,334 筆）的 lat/lon **bytes 逐位元組完全相同**於第 0 筆
  （`lat=25.328253729889255 lon=121.21691387073766`）——不是四捨五入後相同，是
  `struct.pack` 出來的原始 8 bytes 完全一致，徹底排除「host 在 INIT 期間有亞公分抖動」
  的疑慮（TASK-STATE.md §2h 記的侷限這次解掉了）。
- 第 1334 筆（`player_bfm_*.log` 記的 `tick=1335`，1-indexed）第一次出現位元級不同：
  `lat: 25.328253729889255 -> 25.32822405040909`、`lon: 121.21691387073766 ->
  121.21692517701865`，與 log 行 `[GATE] round 1 opened at tick=1335 t=307.177s`
  完全吻合。
- **跟 host 自己的 `飛行競賽Host端Record_*.csv` 交叉核對**：host CSV 第 0 列（`time=0.033`，
  也是 host CSV 唯一有的最早一筆，host 的 CSV 記錄從 START 才開始寫，不含 INIT-hold 期間）
  的 `player1_lat_deg` 就是 `25.32822405040909`——跟我們 raw dump 判定的「閘門開啟那一筆」
  的 lat 值**位元級完全相同**（同一個 float64）。這是兩份完全獨立寫出的檔案（我方 UDP
  收包 vs. host 自己的模擬記錄）互相印證，比單一來源的 9 位精度 CSV 更硬的證據。
- 閘門關閉期間（第 0～1333 筆）我方送出的動作全部逐列核對為
  `(aileron,elevator,rudder,throttle)=(0,0,0,0.8)`（`SAFE_DEFAULT_ACTION`），0 個例外；
  閘門開啟後第一筆（第 1334 列）動作變成 `(-1.0, 0.074124, 0.0, 1.0)`——明顯不是安全預
  設值，證實 agent 真的在該筆才開始接手。`player_state` 則早在第 60 筆（round 相對）就
  已經到 2（`player_state` handshake 與閘門互不影響，設計上如此，這次實測再次證實）。

**誠實補充（延遲的歸因）**：這次閘門開啟延遲到 tick 1335（round 相對約 22.9 秒，比 9/19
的 tick 877／約 15 秒更長），乍看像是系統延遲變大，但交叉比對 host 自己的 CSV 後發現
**host CSV 從 START 才開始記錄，且第 0 列（t=0.033s）的位置就已經等於閘門判定的「已移動」
位置，緊接著第 1 列（t=0.050s）位置就繼續變化**——代表 START 之後幾乎立刻就有真實位移，
閘門幾乎是在 START 後的下一筆封包內就偵測到並開啟，沒有額外的系統延遲。這次 22.9 秒的
「關閉期」絕大部分落在**本 agent 自己按 INIT 到按 START 之間的操作間隔**（因為這次多做了
每步都截圖驗證，手續比 9/19 那次人工快速依序點擊慢），不是主機或閘門本身的固定延遲——
換句話說，**閘門延遲主要取決於操作者多快連續按 INIT→START，不是系統瓶頸**；比賽當天若
INIT 後盡快接著按 START，延遲可以壓到跟 9/19 一樣的量級甚至更短。這點對分數的實際影響見
下一節的比較（這次延遲更長，但比分反而更好，說明延遲不是決定性因素，至少不是唯一因素）。

### 6.4 比賽結果：這次是真的擊殺，不是 timeout（跟 9/19 對比）

`飛行競賽Host端Record_20260925_0328.csv` 共 10,822 列（`time` 0.033～180.383s）。
`system_Final_whoiswinner` 全程 0，**在最後一列（t=180.383s）翻成 1**，判定 Player1
（我方）獲勝——但這次不是跑滿 300 秒 timeout，而是 `player1_Score_Kills`（累積錐內秒數）
同一列剛好摸到 **3.000**、`player2_Score_RemainingHP` 同一列剛好掉到 **0**，兩者同時發生，
是規則明文的「累積滿 3 秒」擊殺門檻真正觸發（`player2_Score_RemainingHP` 在最後 19 列逐列
19→18→...→1→0，與 `player1_Score_Kills` 逐列 2.683→...→3.000 完全同步遞減/遞增，機制
清清楚楚）。Host GUI 端也同步反應：`HOST STATE` 由 `RUNNING` 變回 `STOPPED`、
`MATCH TIMER` 凍結在 `00:01:59.64`（=300−180.36），INIT 按鈕恢復可按、兩個初始化狀態方塊
變回灰色——與時間到自然結束時的畫面不同（時間到只會timer歸零，這次是提前凍結＋方塊重置）。

| 項目 | 9/19（`2026-09-19-1640/`） | 09-25（本次，`2026-09-25-0322/`） |
|---|---|---|
| 結束方式 | timeout（跑滿 300.05s） | **擊殺**（t=180.383s，累積錐內滿 3.0s） |
| whoiswinner | 1（Player1，靠分數領先） | 1（Player1，直接擊殺判定） |
| FinalAdvantage（終列） | 35,333 vs 505 | 45,087 vs 872.6 |
| Player2 RemainingHP | 180→136（未歸零） | 180→**0**（歸零，真擊殺） |
| Player1 累積錐內秒數 | 44/60 tick ≈ 0.733s（7 段） | **3.000s（2 段）**，達門檻 |
| Player1 max｜G｜ | **9.33**（8 tick 超 9G、36 tick 超 8.5G——`SafetyWrapper` 符號 bug，G 限制全程未生效） | **4.874**（0 tick 超 9G、0 tick 超 8.5G） |
| Player2 max｜G｜ | 4.08 | 3.825 |
| Player1 高度範圍 | 7,688.7–10,985.3 ft | 6,248.7–13,108.7 ft |
| Player2 高度範圍 | 9,892.6–10,234.0 ft | 12,780.4–13,097.2 ft |
| 閘門開啟 tick（round 相對） | 877（約 15s，CSV 9 位精度） | 1335（約 22.9s，**raw dump 位元級精度**） |
| 對手身分 | 同一支內建規則式 Player2（level-flight/Turn Right PID，非 SAC） | 同一支（`player2_runtime.log` 同樣是 `Turn Right, Target Roll=+60°`），退出訊息 `Host state changed to STOPPED`／`exit code 1`（正常收尾，非當機） |

max｜G｜這一項是本次最重要的驗證：TASK-STATE.md §2f／`docs/host-scoring-reverse.md` 記載
9/19 那次因為 `SafetyWrapper` 的 G 判斷方向假設跟主機慣例相反，G 上限**全程未生效**；
09-19 傍晚的 arena v0.5 已經修好符號（`sim.py` obs[14] 取負、`safety.py` 改用
`action[1]*ELEVATOR_PULL_SIGN` 判方向），但當時只用 CSV parity 測試驗證過，**這是第一次
在真正的官方 host exe 上跑一整局並確認修好之後 0 tick 超過安全上限**——修復在真實環境下
有效，不只是離線重算對得上。

### 6.5 收尾與限制

- 只關閉本 agent 自己啟動的三個行程，關閉前逐一 `Get-CimInstance Win32_Process` 核對
  PID＋完整 `CommandLine` 相符才 `taskkill /F`：PID 35060
  （`python.exe -u -m player --duration 1800 --log-dir runs/official-host/2026-09-25-0322
  --dump-raw runs/official-host/2026-09-25-0322/raw_obs.bin`）、PID 20216（host exe 實際
  執行的子行程，綁 UDP 8099）；PID 48200（Start-Process 啟動的自解壓外層行程）在收尾前
  已自行結束，`taskkill` 對它回 `ERROR: not found` 是預期結果，不是失敗。收尾後
  `netstat -ano` 確認 8099/8199 都已釋放，過程未動到任何其他視窗/行程。
- **已知限制（2026-09-25 決賽日排練發現，已於同日修好）**：本次以 `taskkill /F` 強制關閉
  player 行程（沒有乾淨的方式對一個從 git-bash 背景啟動、未接自己 console 的 Windows 子行
  程送真正的 Ctrl+C），所以 `player_bfm_*.log` 這次**沒有 `[SUMMARY]` 收尾區塊**（`TeeLog`
  本身每行都 flush，比賽過程中的 `[BOOT]`/`[ROUND]`/`[GATE]` 关键行都完整；只有末尾統計行
  缺失）。改用「raw dump 記錄數 vs. CSV round-1 非 hold 列數」兩份獨立檔案互相核對（§6.3，
  結果完全一致）取代 `[SUMMARY] OBS recv` 這一個數字，效力相同甚至更強（不依賴單一檔案自
  報）。`player_bfm_*.csv`／`raw_obs.bin` 因為預設緩衝，最後幾分鐘（比賽結束後、我方仍在等
  下一回合、只送 hold tick 那段閒置期）沒有落到磁碟就被砍了，但那段沒有任何比賽相關資料
  （純心跳），不影響本節任何結論。
  **修復狀態**：`player/player_bfm.py` 已加上 CSV／`--dump-raw`／log 至少每秒（或每 60 個
  封包）flush+fsync、外加回合邊界/開賽閘門事件額外 flush（module docstring
  "Durability"），以及三種乾淨停止方式（Ctrl+C／`SIGBREAK`（`CTRL_BREAK_EVENT`）／
  `--stop-file`，見 `docs/player-client.md` §1a）；`--stop-file` 正是為「背景啟動、無自己
  console」這個情境設計的，取代這次只能 `taskkill /F` 硬殺的窘境。就算不得已還是要
  `taskkill /F`，現在也只會丟最後不到 1 秒的資料，不再是整段 0 bytes。回歸測試見
  `tests/test_player_client.py`（`test_kill_flushes_most_of_the_run_csv_and_raw_dump_survive`
  等 4 個新測試）。
- `runs/official-host/2026-09-25-0322/raw_obs.bin` 大小 2.67 MB（12,156 筆 × 216 bytes/筆），
  遠低於 20 MB 門檻，**未修改 `.gitignore`**（原本就沒有 `*.bin` 規則會擋到它，不需新增
  忽略規則）；同目錄的 `飛行競賽Host端Record_20260925_0328.csv`／`player_bfm_*.csv` 已被
  既有的 `runs/**/*.csv` 規則忽略，`*.acmi` 同理；`player2_runtime.log`
  （11.9 MB）與 `player_stdout.log` 目前不在任何忽略規則內——但因為使用者這次任務要求
  不 commit/push，暫不處理，留給下次真的要進版控時再一併決定。
- 留存檔案：`runs/official-host/2026-09-25-0322/{飛行競賽Host端Record_20260925_0328.csv,
  飛行競賽Host端Record_20260925_0328.acmi(於 output_acmi/), player2_runtime.log,
  player_bfm_20260925-032253.{log,csv}, raw_obs.bin, player_stdout.log}`。

## 7. V1_BASE_0926 官方 host 端對端一局（2026-09-26）

- Spec：`bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,merge_break_safety_radius_m=150`，以新的 `player_bfm.py --agent-spec` 帶入（`[BOOT]` 行印出完整 spec）；`--dump-raw` 開啟、開賽閘門預設開啟。
- 輸出：`runs/official-host/2026-09-26-v1base/`（host 以 `Start-Process -WorkingDirectory` 啟動，record CSV 檔名改為 `飛行競賽Host端Record_20260926_0420.csv`、ACMI 在 `output_acmi/`；`player2_runtime.log` 從 exe 原目錄複製）。防火牆這次未跳窗；INIT／START 用 `AttachThreadInput`＋`SetForegroundWindow`＋`SetCursorPos`＋`mouse_event` 座標點擊（視窗 rect 286,286–752,750：INIT 視窗內 (234,215)、START (92,359)）。收尾用 `--stop-file`（`[SUMMARY]` 完整），host 兩個行程核對 ExecutablePath 後關閉。
- 閘門：INIT 後 942 筆靜止封包，第 943 tick（t=53.98 s）開啟並 `reset()`。
- 結果：**真擊殺**，host `system_Final_whoiswinner=1`，t=117.48 s（開賽後約 63.5 s）；Player2 HP 180→0（第一次下降 t=71.67 s）；player1 `Score_Kills=3`、FinalAdvantage 39,660.9 vs 342.2；player1 max|G| 4.79（>9G 0 tick）、最低高度 16,011 ft。
- Player SUMMARY：OBS recv 7,990、CMD sent 15,673、hold 7,683、bad-size 0、unpack 0；`raw_obs.bin` 7,990 筆＝OBS recv。
- **行為一致性**：用 `raw_obs.bin` 原始 bytes 離線餵同一 spec 的 `BfmV1Agent`（閘門開啟時 reset），7,048 個動作 tick 與 player CSV 記錄的指令全部相符（最大差 5.0e-7，為 CSV 格式化誤差）。重建模式：`coarse+merge_lag_v1` 4,805 tick、`fine+merge_lag_v1` 2,243 tick；本局未觸發 merge_break／extend（對手為 host 內建定高右轉 PID）。
- 已知缺口：`player_bfm.py` 的 CSV 沒有 mode 欄（arena CSV 有），本節模式是離線回放重建。

## 8. V1_BASE_0929b 官方 host 端對端一局（2026-09-29）

- **Spec**：`--agent-spec V1_BASE_0929b`（具名 preset，`[BOOT]` 行印出展開後的完整 spec，含 `g_loop_v3=True`）。另開 `--dump-raw` 與 `--stop-file`，開賽閘門使用預設（開啟）。
- **輸出**：`runs/official-host/2026-09-29-v1base0929b/`。
  - host 以 `Start-Process -WorkingDirectory` 啟動，record CSV 為 `飛行競賽Host端Record_20260929_1534.csv`。
  - INIT／START 由使用者手動按下，防火牆沒有跳出視窗。
- **干擾事件**（player 前 8 個回合作廢）：
  - 當時另一個 agent 正在跑 `tests/test_start_gate.py`，它啟動的 mock_host 子程序對 UDP 8199 送出多次小批封包，player 被觸發出 8 個假回合。
  - 第一次啟動的 player 資料另存於 `aborted-contaminated/`。
  - 真正的比賽是第 9 回合：15:34:16 閘門開啟，此時 lat/lon 已偏離 INIT 值。
  - **教訓**：跑官方 host 前，先確認沒有任何 pytest 或 mock_host 程序在執行。
- **結果：真擊殺**。
  - host 記錄 `system_Final_whoiswinner=1`，t=258.88 s，剩餘 41.2 s。
  - Player2 HP 180→0 共分四段扣完：t=75.7–76.0、87.0–88.1、239.9–240.7、256.1–258.9 s。錐內累積秒數不歸零，與 arena 裁判的規則一致。
  - player1 `Score_Kills=3`，FinalAdvantage 61,330.5 vs 24.4。
  - player1 max|G| 5.05（>9G 共 0 tick），最低高度 11,748 ft。
- **Player SUMMARY**：OBS recv 17,308、CMD sent 25,059、bad-size 0、unpack 0。`raw_obs.bin` 共 17,308 筆，與 OBS recv 相同。
- **行為一致性**：
  - 用 `raw_obs.bin` 的原始 bytes 離線餵給同一 preset 的 agent（第 9 回合，閘門開啟時 reset），共 15,532 個動作 tick，與 player CSV 記錄的指令逐 tick 相符。最大差 5.0e-7，來自 CSV 格式化誤差。
  - player CSV 的 mode 欄：coarse 7,830 tick、fine 7,702 tick，全部帶 `g_loop_v3`。本局沒有觸發 merge_break，也沒有 safety 介入。對手是 host 內建的定高 PID。
