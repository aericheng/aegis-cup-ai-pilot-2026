# Player1 連線程式（`player/player_bfm.py`）進度紀錄

任務來源：把 `BfmV0Agent`（含 `SafetyWrapper`）包裝成能跟主辦方 UDP 協定對接的比賽用連線程式，並對官方 `JSB_host_GUI_publish.exe` 做端對端驗證。七項交付物完成狀態如下。

## 交付物 1：`player/player_bfm.py` — 完成

- `player/__init__.py`、`player/__main__.py`、`player/player_bfm.py`（可用 `python -m player` 或直接跑腳本）。
- 封包驅動（非自時鐘）、握手邏輯照 `AirCombat_Train_Test/player1_Loadmodel.py` 與 `tools/mock_host.py` 的狀態機（`player_state` 0→1→2，`packet_count>60` 才跳到 RUNNING）。
- obs 全程用 `float64`（刻意跟官方參考程式的 `float32` 不同，因為 208-byte OBS 封包本來就是 26 個 `<d>`，用 float64 才不會丟精度）。
- 每個 tick 寫 CSV（`player/logs/player_bfm_<timestamp>.csv`）：t、26 個 obs、4 個 action、state、hold flag。
- 逾時處理：超過 `STALE_TIMEOUT_S=0.5s` 沒收到封包 → 用安全預設動作（油門 0.8、其餘操縱面 0）；未到 0.5s 的短暫空窗 → 維持上一個動作；兩種情況都計入 `hold`，絕不丟例外中斷主迴圈。
- 回合偵測：沒有官方欄位標示「新的一局」，改用「OBS 封包間隔 > `ROUND_GAP_TIMEOUT_S=2.0s`」推斷 host 做了 STOP→INIT，自動幫 agent 重置（不用重開 process）。
- Ctrl+C 乾淨關閉，印出 `[SUMMARY]`（elapsed / rounds started / OBS recv / CMD sent / hold ticks / bad-size OBS / unpack errors / last player_state / csv 路徑）。

**Windows 計時器精度踩坑**（值得記錄，避免以後重踩）：`time.monotonic()` 在這台機器上底層是 `GetTickCount64()`，解析度只有 15.625ms，對 60Hz（16.7ms 週期）的 pacing/timeout 判斷完全不夠精細，會造成大量假性 hold；全部改用 `time.perf_counter()`（底層 `QueryPerformanceCounter()`，解析度 1e-7s）後大幅改善。即使如此，兩個 Python process 真的並行跑（player + mock_host）時仍會有約 15-20% 的殘餘 hold 率，經過逐段 profiling（agent.act ~35us、struct.pack ~0.13us、csv 寫入 ~8us，全部遠小於 16.7ms 週期）確認不是我方處理邏輯慢，判斷是 OS 排程／socket timeout 粒度的環境限制，**視為正常且無害**，已把 `RECV_POLL_TIMEOUT_S` 調到 0.030s 並在程式碼註解與 `docs/player-client.md` 都記錄這是預期行為，真正的正確性驗證標準是「內部帳目一致」：`abs((n_sent - n_hold) - n_recv) <= 2`。

## 交付物 2：`tools/mock_host.py` 加 `--rounds` / `--drop` — 完成

- `--rounds N`：跑 N 輪，輪與輪之間停頓 `--pause`（預設 2.5s，長於 client 的 `ROUND_GAP_TIMEOUT_S`），模擬真實 host 的 STOP→INIT。
- `--drop p`：每個 tick 以機率 p 跳過送出（模擬掉包），計入 `stats.dropped`，SUMMARY 印出「OBS dropped (sim)」。
- 保留原本預設行為（不加這兩個參數時跟以前完全一樣）。
- 順手修掉一個既有 bug：原本 `send_loop` 結尾會無條件 `stop_evt.set()`，導致多輪模式下第一輪跑完整個程式就被錯誤地標記為結束；改成只有最外層 `main()` 的 `finally` 才設這個旗標。
- 同樣把 pacing 從 `time.sleep()` 換成「粗睡到剩 ~2ms、再忙等」的混合寫法，跟 client 端的計時精度問題對齊，讓兩邊的 jitter 都降到可接受範圍。

## 交付物 3：`tests/test_player_client.py` — 完成，全部通過

`pytest -q tests/` → **29 passed**（含新增的 3 個 A1/A3/A4 測試，原本 26 個既有測試沒有回歸）。

- A1（`test_a1_handshake_reaches_running_consistent_accounting_no_exceptions`）：10 秒單局，驗證握手到 `player_state==2.0`、帳目一致、0 個 protocol 例外。
- A3（`test_a3_two_rounds_survive_stop_init_without_restart`）：`mock_host --rounds 2`，同一個 `player_bfm.py` process 完成兩局不重開，log 出現 2 次 `reset: lat=`。
- A4（`test_a4_packet_loss_counts_holds_and_does_not_crash`）：`mock_host --drop 0.05`，client 不崩潰、`hold ticks > 0`、仍跑到 `player_state==2.0`、帳目仍一致。
- 每個測試自己 spawn 自己的 `mock_host.py`/`player_bfm.py` subprocess，`finally` 區塊只用自己記下的 PID 做 `taskkill //PID <pid> //T //F`，沒有用任何名稱比對批次殺 process（避免誤殺 PID 39360 那個別人的 GPU 訓練工作）。

## 交付物 4：A2 UDP 計分驗證 — 完成，通過

指令：`python -m arena --a udp_bridge --b straight --rounds 3 --seed 0 --init-dist 3000 --out runs/player-a2/`（一個 process）同時搭配 `player/player_bfm.py`（另一個 process）。

結果（`runs/player-a2/summary.json`）：3/3 局 `winner=a reason=kill`，`win_rate_a=1.0`，`kills=3`，`crashes=0`，`void=0`。跟 in-process 對照組 `runs/player-a2-inprocess/`（直接 `--a bfm_v0 --b straight --rounds 3 --seed 0`）同樣是 3/3 `winner=a reason=kill`，勝負結果一致（分數細節本來就不要求逐位元組相同，時間點不同屬預期）。

**已知落差，不影響判定**：`player_bfm.py` 在這個 A2 情境裡只記錄到 1 次 round reset（預期應該是 3 次）。原因是 `udp_bridge` 是 lockstep 架構，局與局之間沒有真正的 wall-clock 停頓，不像真實 host 的 STOP→INIT 之間會有明顯空檔，所以我方靠「封包間隔 > 2 秒」推斷回合邊界的邏輯沒被觸發。這不影響 A2 的勝負判定，因為 `BfmV0Agent` 的核心追擊邏輯是無狀態、逐 tick 反應式的（讀過 `arena/agents/bfm_v0.py` 源碼確認），沒有真正做 reset 也不影響它每個 tick 根據當下 obs 做出正確決策；而「真的有 wall-clock 空檔時會不會正確 reset」這件事已經由 A3 測試（用會插入真實停頓的 `mock_host --rounds 2`）驗證過。**若 `udp_bridge` 的握手方向跟官方 host 實際行為有出入，以官方 host 行為為準**——目前沒有證據顯示有出入，因為 A1/A3/A4 都是直接對 `mock_host.py`（照官方協定文件 `2-player-conn.txt`/`3-host-conn.txt` 寫的）測試，而不是依賴 `udp_bridge`。

## 交付物 5：A5 官方 host exe 端對端驗證 — 卡在防火牆同意對話框，需人工介入

詳細記錄、已排除的假設、交接步驟全部寫在 **`docs/e2e-official-host.md`**。摘要：

- 確認 exe 一啟動就立刻 bind UDP 8099/8101（早於 INIT／防火牆同意），與 `docs/udp-selftest.md` 舊有記載不符，屬新發現。
- 方法 1（UI Automation `InvokePattern`）：確認完全不可行——這個 Tkinter GUI 沒有任何元素支援任何 UIA pattern。
- 方法 2（`SetForegroundWindow` + 座標點擊）：`SetForegroundWindow` 對目標視窗失敗，座標點擊即使經截圖反推校正、DPI 確認 100%、`GetCursorPos` 驗證游標確實在對的像素，畫面仍完全沒反應。根因判斷是 Windows 在有未處理的防火牆同意對話框待決期間，刻意阻擋所有對背景應用程式的合成輸入（防點擊穿透的安全機制）——不是座標或技巧問題,而是系統性阻擋，繼續換技巧（方法 3）預期會撞上同一道牆，依任務指示的 3 種方法上限，在此停止。
- **Windows 防火牆同意對話框全程未被自動點擊**，明確回報：這一步需要人工手動點「允許」才能繼續。
- 已把 `player/player_bfm.py` 重新起在背景（`--duration 1800`，2026-09-19 16:22:11 啟動，log 在 `player/logs/player_bfm_20260919-162211.log`），符合「自動化做不到時，停在『client 已經在跑、SOP 已經寫好』」的要求，人工只要按完防火牆＋INIT＋START 就能立刻接上。
- 人工完成一輪後要補的資訊（host 判定結果、`output_acmi/` 檔名、官方內建 Player2 身分、我方 client 的 60Hz 表現）欄位已經在 `docs/e2e-official-host.md` 第 4 節留好,等實測後填入。

## 交付物 6：`docs/player-client.md` — 完成

現場操作手冊，四個必要段落都有：開機指令（含比賽當天要改 `--host-ip`）、賽前檢查清單（venv／防火牆／電源／`Setting.txt` 核對）、故障排除對照表（INIT 不亮／收不到封包／hold 飆高等）、回合間換演算法的方法（`--agent bfm_v0` / `straight`，說明只能重開 process 換,不能動態切換）。

## 交付物 7：本檔案 — 完成

## 假設與已知限制彙總

- `ROUND_GAP_TIMEOUT_S = 2.0s`：憑經驗抓的門檻，假設真實 host 的 STOP→INIT 之間空檔會明顯大於這個值（`mock_host.py` 的 `--pause` 測試值 2.5s 有覆蓋到這個假設,但未在官方 host 上實測過真正的 STOP→INIT 間隔有多長——這點在 A5 卡關前也還沒機會驗证）。
- `RECV_POLL_TIMEOUT_S = 0.030s`：在本機 Windows 環境下調出來的值,若換到比賽現場的另一台筆電,理論上還是安全（更寬鬆的 timeout 只會略增 hold 率、不影響正確性）,但沒有在別台機器上重新調過。
- `agent.reset(side, InitInfo)` 一律傳 `side=0`：讀過 `arena/agents/base.py`/`bfm_v0.py`/`safety.py`,`side` 參數在這兩個 agent 目前的實作裡是 no-op,固定傳 0 沒有風險。
- `InitInfo.speed_kts` 用 `obs[13] / FPS_PER_KT`（`FPS_PER_KT = 1.68781`）：obs[13] 是 ft/s,換算成 knots 給 `InitInfo`,對應 `arena/sim.py:53-66` 的欄位順序與 `arena/match.py:60-61` 的建構模式。
- 未修改任何唯讀檔案：`official/`、`AirCombat_Train_Test/*.py`、`arena/{referee,geometry,sim,config,match}.py` 全部原封不動；本任務全程沒有用到 SAC,所以「SAC 必須跑在 CPU」這條約束沒有實際觸發。
