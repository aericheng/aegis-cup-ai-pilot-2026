# UDP 連線自測：player1_Loadmodel.py ↔ 主辦方端

建立 2026-09-18。目標：在 11/7 決賽前，先在本機打通「參賽方連線程式」
（`AirCombat_Train_Test/player1_Loadmodel.py`）的 UDP 收發路徑，並留下可重複的自測流程，
因為比賽當天「自備電腦接主辦 HUB」是唯一會臨場出事的環節。

## 結論摘要

- **路線 B（mock host，本機自打）：通了。** 30 秒實跑，`player1_Loadmodel.py` 收送 1773／1773
  筆封包 0 遺失、0 格式錯誤，`player_state` 依官方規則正確走過 0→1→2，兩邊 log 都無 Traceback。
- **路線 A（官方 `JSB_host_GUI_publish.exe`）：確認為純 GUI、需人手操作，未強行自動化。**
  ~~程式啟動後 3 秒內不會開任何 UDP socket（`netstat` 實測 0 筆）~~ **更正（2026-09-19 實測，`docs/e2e-official-host.md` §1）：exe 一啟動就 bind `0.0.0.0:8099` 與 `:8101`（PyInstaller 父程序先起、5 秒後子程序才 bind，09-18 的 3 秒觀測太早）；防火牆同意框也會在啟動時彈出。** 要等使用者依 SOP 按下
  「INIT PLAYERS STATE」才會啟動內建 Player2 並開始收送封包，再按「START」才真正開賽。
  **09-19 已用座標點擊自動化跑完整一局（防火牆「允許」需人工按一次）**：流程與結果見 `docs/e2e-official-host.md`，主機輸出檔（CSV/ACMI）寫在**啟動時的 cwd**（不是 exe 目錄）。

## 一、官方設定值（附 檔案:行號）

### 位址與埠（本機測試組，127.0.0.1）

| 角色 | 設定 | 值 | 來源 |
|---|---|---|---|
| Player1 監聽（收 OBS） | `LISTEN_IP` / `LISTEN_PORT` | `127.0.0.1` / `8199` | `AirCombat_Train_Test/player1_Loadmodel.py:25-26` |
| Player1 送出（發 CMD） | `target_ip` / `target_port` | `127.0.0.1` / `8099` | `AirCombat_Train_Test/player1_Loadmodel.py:28-29` |
| Host 對 P1 送 OBS 的目的位址 | `PLAYER1_OUTPUT_IP` / `PORT` | `127.0.0.1` / `8199` | `AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/Setting.txt:6-7` |
| Host 收 P1 CMD 的監聽埠 | `PLAYER1_INPUT_IP` / `PORT` | `0.0.0.0`（萬用位址寫法）／ `8099` | 同上 `Setting.txt:1-2` |
| 手冊文字確認 | — | 「Player1 會監聽 127.0.0.1:8199。Player1 會把控制命令傳送至 Host 的 127.0.0.1:8099。」 | `official/pdftxt_pypdf/2-player-conn.txt:52` |

比賽當天現場設定（P1／P2 各自的實際 IP）已寫在 `player1_Loadmodel.py:32-45` 的註解區塊裡
（`192.168.1.3`／`192.168.1.4` 為 P1／P2 電腦、`192.168.1.1` 為 Host），切換時「只能同時啟用一組，
且必須先註解掉舊設定再解除新設定的 `#`」（`official/pdftxt_pypdf/2-player-conn.txt:64-72`）。

### 頻率

- `RUN_FPS: 60`（比賽用主辦方連線程式的模擬迴圈頻率）——
  `AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/Setting.txt:16`。
- `player1_Loadmodel.py` 的接近率計算也假設 60Hz（`# 假設 Host 為 60 Hz，接近率單位：m/s`，
  `AirCombat_Train_Test/player1_Loadmodel.py:177`）。

### 封包格式（ICD）

**OBS（Host → Player1）**：208 bytes = 26 個 little-endian double，前 20 個為本機 6-DOF 資料、
後 6 個為敵機資料。表格見 `official/pdftxt_pypdf/announcement-0918.txt:100-101`（表1 標題）
與其後至 `announcement-0918.txt:136` 的完整 26 欄定義；程式端對應
`AirCombat_Train_Test/player1_Loadmodel.py:59-86`（`OBS_ICD_KEYS`）與
`player1_Loadmodel.py:290`（`struct.unpack("<26d", data_bytes)`）。
封包長度不是 208 bytes 會被直接忽略（`official/pdftxt_pypdf/2-player-conn.txt:84`，
程式端見 `player1_Loadmodel.py:283-288`）。

**CMD（Player1 → Host）**：30 bytes = 5 個 little-endian float（roll, pitch, yaw, throttle,
player_state）+ 10 bytes 尾碼字串 `"PLAYER_CMD"`。表格見
`official/pdftxt_pypdf/announcement-0918.txt:142-151`（表2）；程式端對應
`AirCombat_Train_Test/player1_Loadmodel.py:325`
（`struct.pack("<fffff10s", roll_cmd, pitch_cmd, yaw_cmd, throttle_cmd, float(player_state), b"PLAYER_CMD")`）。

**`player_state` 轉換規則**：0＝尚未收到有效初始化資料；收到第一筆有效經緯度後回傳 1；
`state==1` 且累計封包數 `packet_count > 60` 後切換為 2（「已進入持續連線模式」）。（主辦 2026-10-06 補：回合開始後 host 只採用 state=2 的 CMD，state≠2 不採用；斷線重連方須自動繼續送 state=2。）
手冊敘述見 `official/pdftxt_pypdf/2-player-conn.txt:53-54` 與
`official/pdftxt_pypdf/announcement-0918.txt:145-151`（表2 狀態欄 0/1/2 定義）；
程式端邏輯見 `AirCombat_Train_Test/player1_Loadmodel.py:442-445`。

## 二、路線 A：官方 Host GUI（`JSB_host_GUI_publish.exe`）

### SOP（人手操作，來源 `official/pdftxt_pypdf/3-host-conn.txt:34-69` 與同目錄
`D.../readme_part1.txt:21-50`）

1. 先啟動 Player1 連線程式（本機測試即 `player1_Loadmodel.py`）。
2. 執行 `JSB_host_GUI_publish.exe`，確認 HOST STATE 顯示 STOPPED。
3. 按「INIT PLAYERS STATE」——Host 會重設回合並在背景自動啟動內建 Player2（不需另外執行）。
4. 等右側 Player2 初始化狀態亮起、左側 Player1 初始化狀態亮起（代表 Host 已收到雙方的
   `player_state` 初始化回傳）。
5. 兩個狀態都亮起後畫面倒數，倒數結束顯示 GO 仍需**手動**按「START」才會真正開始
   （`HOST STATE` 才會變成 RUNNING）。
6. 演訓中可用 FREEZE/RESUME/STOP；5 分鐘倒數（可切換啟用/停用）到時自動 STOP。
7. STOP 後系統存檔並轉出 `output_acmi/*.acmi`，需等 STOPPED 才能開下一回合。

### 本機實測結果

- 啟動指令：`Start-Process` 直接執行
  `AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/JSB_host_GUI_publish.exe`
  （PowerShell 版本資訊顯示 `PE32+ GUI executable`，無命令列參數/headless 模式可用）。
- 啟動後 3 秒，`tasklist` 確認程序仍在跑，但 `netstat -ano` 對該 PID 過濾**沒有任何一筆** TCP/UDP
  socket——證實它在按下「INIT」前完全不會碰網路，純粹等待人手點按鈕。
- 沒有嘗試 SendKeys／UI Automation 之類的黑魔法去模擬點擊（環境沒有 Windows 桌面自動化工具，
  且手冊本身就是為人手操作設計的多步驟 SOP，含「倒數結束仍需手動按 START」這種刻意的人工介入點）。
- 已確認測試完的程序用自己記下的 PID `taskkill /PID <pid> /F` 正常結束，`tasklist` 複查無殘留。

> ⚠ Git Bash（Claude Code 的 Bash tool）下 `taskkill /PID` 會被 MSYS 路徑轉換成 `C:/Program Files/Git/PID` 而失敗，要寫 `taskkill //PID <pid> //F`；PowerShell／cmd 用單斜線即可（2026-09-18 verifier 實測）。
- **結論：路線 A 需使用者手動操作**，無法被目前的自動化工具鏈驗證到「持續收發封包」這一步。
  若日後想驗證這條路，建議由使用者親自照上面 SOP 跑一次，同時開著本文件路線 B 的
  `mock_host.py` 的 log 概念（觀察 terminal 輸出）比對是否與官方 exe 行為一致。
- 防火牆：本次啟動未觸發 Windows 防火牆詢問視窗（可能因為尚未真正呼叫 `bind`/`sendto`；
  一旦按下 INIT 開始收送封包，依手冊 `2-player-conn.txt:42`／`3-host-conn.txt:31`
  「若電腦的防火牆跳出網路存取詢問，請允許本程式及 Player1 連線程式通訊」，**跳出時需使用者
  親自按允許**，這一步任何自動化都不該代按。

## 三、路線 B：`tools/mock_host.py`（本機自打，新增檔案）

`tools/mock_host.py` 是**新增**的本機自測工具，不是官方程式、不取代 `JSB_host_GUI_publish.exe`，
只依 ICD 與 `player1_Loadmodel.py` 的收發邏輯重現封包格式與 60Hz 頻率，讓 `player1_Loadmodel.py`
能被動測到完整的收發迴圈與 `player_state` 0→1→2 轉換。沒有修改 `official/` 或
`AirCombat_Train_Test/` 內任何既有檔案。

### 啟動指令

**Terminal 1 — 啟動 Player1（cwd 必須在 `AirCombat_Train_Test/`，理由同
`docs/env-setup.md`：`model/jsbsim_sac_314400000_steps.zip` 是相對路徑）：**

```bash
cd <repo>/AirCombat_Train_Test
../.venv/Scripts/python.exe -u player1_Loadmodel.py
```

（`-u` 讓 stdout 不緩衝，若重導向到檔案不加 `-u` 可能因 Windows 下 block-buffering 而好幾秒看不到輸出。）

**Terminal 2 — 啟動 mock host（等 Terminal 1 印出 `[BOOT] Model loaded successfully` 再開，
cwd 建議在專案根目錄）：**

```bash
cd <repo>
./.venv/Scripts/python.exe -u tools/mock_host.py --duration 30
```

`--duration` 可調整測試秒數（預設 30），跑完自動印出 SUMMARY 並結束；`player1_Loadmodel.py`
不會自己停，測完要用自己記下的 PID `taskkill /PID <pid> /F` 結束（見下方程序管理）。

### 預期輸出

**`mock_host.py` 開頭**（確認雙方位址、頻率、封包大小）：

```
20:37:43 [BOOT] mock_host.py started, duration=30.0s, RUN_FPS=60
20:37:43 [BOOT] recv CMD on 127.0.0.1:8099 (30 bytes, expect tail=b'PLAYER_CMD')
20:37:43 [BOOT] send OBS to 127.0.0.1:8199 (208 bytes @ 60Hz)
20:37:43 [HOST][TX #1] sent OBS to 127.0.0.1:8199 t=0.00s
20:37:43 [HOST][RX #1] from ('127.0.0.1', 64341) roll=-0.050 pitch=-0.026 yaw=+0.000 throttle=0.804 state=1 tail='PLAYER_CMD'
```

**`mock_host.py` 結尾 SUMMARY**（本次實跑結果）：

```
20:38:13 ==================== SUMMARY ====================
20:38:13 [SUMMARY] OBS sent  : 1773
20:38:13 [SUMMARY] CMD recv  : 1773
20:38:13 [SUMMARY] states seen (player_state values observed): [1, 2]
20:38:13 [SUMMARY] bad-size CMD packets: 0
20:38:13 [SUMMARY] unpack errors       : 0
20:38:13 [SUMMARY] bad-tail CMD packets: 0
20:38:13 [SUMMARY] last CMD: roll=-0.558 pitch=-0.247 yaw=+0.000 throttle=0.545 state=2 tail='PLAYER_CMD' from=('127.0.0.1', 64341)
20:38:13 ==================================================
```

**`player1_Loadmodel.py`**（每收一包印一段 TELEMETRY，`state` 前 60 包為 1、之後變 2）：

```
[BOOT] player_connect.py started
[BOOT] Loading model: model/jsbsim_sac_314400000_steps.zip
[BOOT] Model loaded successfully
[UDP] Listening on 127.0.0.1:8199
[UDP] Waiting for packet...
==================== TELEMETRY & MODEL DATA ====================
[OWN STATE] Pos:  Lat=25.330975 deg, Lon=121.237633 deg, Alt=15651.4 ft
...
[發送端] sent to 127.0.0.1:8099 | roll=-0.56, pitch=-0.25, yaw=+0.00, throttle=0.54, state=2
```

### 本次實跑驗收證據（2026-09-18 20:37-20:38，30 秒）

- `mock_host` log：`OBS sent=1773`／`CMD recv=1773`（1:1 無遺失）、
  `states seen=[1, 2]`（確認完成 0→1→2，於第 60 幾筆左右切到 2）、
  `bad-size=0`、`unpack errors=0`、`bad-tail=0`。
- `player1_Loadmodel.py` log 共 24,830 行，`grep -c "traceback\|error\|exception\|nan"`
  皆為 0（大小寫不敏感）。
- 程序管理：全程只啟動了 `mock_host.py`（1 個 PID）與 `player1_Loadmodel.py`
  （2 個 PID——`.venv/Scripts/python.exe` 是 uv 建的轉接殼，會再啟一個
  `%APPDATA%\uv\python\cpython-3.10-...\python.exe` 子行程做實際運算；兩個都要記下並各自
  `taskkill /PID <pid> /F`）。測試結束後用 `tasklist /FI "IMAGENAME eq python.exe"` 複查，
  只剩其他專案原本就在跑的無關 python.exe（`Image_Video_Generation/train.py`），未誤殺。
- 檔案完整性：`player1_Loadmodel.py` 與 `official/` 內容 mtime 全程未變（僅
  `AirCombat_Train_Test/JSBSimRecording.txt.acmi` 是先前 `test.py` 驗收留下的舊檔，
  `player1_Loadmodel.py` 執行過程不會寫入它）。

## 四、已知坑

1. **cwd 錯了模型會載入失敗**：`player1_Loadmodel.py` 用相對路徑
   `model/jsbsim_sac_314400000_steps.zip`（`player1_Loadmodel.py:51`），一定要在
   `AirCombat_Train_Test/` 下執行，否則 `SAC.load()` 會找不到檔案而炸掉。
2. **Windows 下 Python 輸出重導向到檔案會 block-buffer**：不加 `-u`（或 `PYTHONUNBUFFERED=1`）
   時，log 檔可能好幾秒甚至到程式結束前都是空的，本次已踩到（第一次沒加 `-u`，log 檔 0 bytes）。
3. **port 佔用**：`8099`／`8199` 若前一輪測試的行程沒關乾淨會 `OSError: [WinError 10048]`
   （位址已在使用中）。收工前務必用自己記下的 PID `taskkill /PID <pid> /F` 關掉，
   不要用程式名稱字串批次殺（跨專案可能撞名，見 `tasklist` 複查步驟）。
4. **uv 建的 venv 執行 .exe 時，Windows PID 與 Git-Bash `$!` 對不上**：`.venv/Scripts/python.exe`
   在這台機器上是轉接殼，會再 fork 出 `%APPDATA%\uv\python\cpython-3.10-...\python.exe`
   當實際解譯器；Bash 背景執行 `&` 拿到的 `$!` 常常只是轉接殼或根本對不上，**務必用
   `Get-CimInstance Win32_Process | Where CommandLine -like '*player1_Loadmodel.py*'`
   之類的方式核對命令列後再記 PID**，不要只信 `$!`。
5. **防火牆詢問視窗**：路線 A 按下 INIT 之後才會開始真正收送封包，若跳出 Windows 防火牆
   詢問，必須由使用者本人按「允許存取」，任何自動化都不該代按（見上方路線 A 段落）。
6. **官方兩份手冊語氣裡的「只能同時啟用一組」設定**：`player1_Loadmodel.py` 檔案內同時放了
   本機測試（127.0.0.1）與比賽當天現場（192.168.1.x）兩組設定用 `#` 註解切換，
   比賽當天記得先把本機測試那組整段註解掉，只留現場那組不被註解，順序反過來會被
   後面出現的設定覆蓋（`official/pdftxt_pypdf/2-player-conn.txt:71-72`）。

## 五、假設

- mock host 的送包頻率採 60Hz，依據 `Setting.txt:16` 的 `RUN_FPS: 60`；官方 GUI exe
  實際內部迴圈是否嚴格鎖 60Hz 未實測（路線 A 未能自動化跑起來驗證），這裡假設手冊寫的
  頻率即為實際頻率。
- OBS 數值（己機/敵機經緯度、姿態、速度）不是真實 JSBSim 模擬輸出，是以
  `D.../player2_runtime.log`（官方內建 Player2 的實測封包首筆）數值為基準，疊加小幅正弦擾動
  構造出的「格式正確、數值合理但非物理精確」測試資料——本次目的是驗證封包格式與握手時序，
  不是驗證飛行物理；`2-player-conn.txt:25-26` 本身也註明範例程式「不具備 F-16 之運動模擬」。
- 30 秒測試視窗為本次任意選定的觀察窗（對應驗收條件「至少 30 秒無錯誤」），非官方或
  比賽規則規定值；正式比賽每回合 5 分鐘（`announcement-0918.txt` 表3 附近敘述），
  之後如要做更長時間的穩定性測試，可直接調高 `--duration`。
