# selfplay 模型上真 Host（10/08 版 exe）

現任最佳 `selfplay/out/sp-v4/pool/snap_000010000000.npz` 加地面保護（100 m／5 s）接上真 Host 的驅動器與離線量測。
這個資料夾的東西只放在 `selfplay/`，輸出只放 `selfplay/out/sp-v6-p0/`。

| 檔案 | 用途 |
|---|---|
| `run_exe_selfplay.py` | 真 Host 驅動器：啟動 Host exe、起 player、自動點 INIT／START、收尾、分析、寫 `REPORT.md` |
| `host_ctl.py` | 驅動器用的 Host 視窗控制（啟動 exe、截圖、點擊、只停自己啟動的 Host 行程、讀 Record CSV） |
| `latency_offline.py` | 不需要 Host 的離線延遲量測（arena 飛一局，記 `agent.act()` 耗時） |

## 跑之前（使用者要做的）

1. 螢幕不鎖、不休眠；人在電腦前但跑的時候**不要動滑鼠和鍵盤**（驅動器用全域游標點 Host 視窗，會搶滑鼠）。
2. 關掉其他會用 UDP 8099／8101／8199／8201 的東西：沒有 Host、`mock_host`、`python -m player`、pytest 在跑。驅動器開頭會檢查，被佔就直接拒絕（**不會 kill 任何行程**）。
3. Host 的 Windows 防火牆規則沿用 11/01–11/02 的（綁內層 exe 路徑）。如果跳出防火牆／安全性對話框，驅動器會中止（它不會替你按）；你自己關掉或按允許後重跑一次。
4. 可選：先跑 `--dry-run`（不啟動 exe，只檢查檔案雜湊、`Setting.txt`、兩個 spec 能建、每個 player 單獨跑 5 秒）。

## 一行啟動指令（在專案根目錄）

```
.venv/Scripts/python.exe -B selfplay/hostrun/run_exe_selfplay.py --seat p1 --rounds 3
.venv/Scripts/python.exe -B selfplay/hostrun/run_exe_selfplay.py --seat p2 --rounds 3
```

- `--seat p1`：我方 P1（送 8099、收 8199），對手是 Host 內建 Player2（`--opponent builtin`，預設）。
- `--seat p2`：我方 P2（送 8101、收 127.0.0.1:8201，INIT 前先佔住 8201），Host 沒有內建 Player1，所以 P1 由 `host_p2`（`arena/agents/host_p2.py`，我們重寫的內建 P2 法則）占 8099／8199；也可 `--opponent bfm_v0` 或 `bfm_v1`。
- 預設每個座位 3 局（`--rounds`，上限 10）。其他參數：`--model`（快照）、`--guard 0|1`、`--out-dir`（只能在 `selfplay/out/sp-v6-p0/host/` 底下）、`--dist-abort-m`（兩機距離小於這個值就中止整場，預設 30；給 0 就不因距離中止，最小距離照樣記錄）。
- 對手全部是專案內非韓國模型的；沒有任何韓國權重或第三方對手。

## 要多久

每局：啟動 Host 約 7 秒＋player 起動、INIT、等 READY、間隔 3 或 10 秒、飛行（Host 自己在擊殺／墜地／時間到時停；最長 320 秒由驅動器按 STOP）、收尾約 10 秒。
經驗上一局 2–6 分鐘；3 局約 6–18 分鐘；兩個座位各 3 局合計約 12–36 分鐘（11/02 的 6 局一組是 12.5 分鐘）。

## 結果在哪、怎麼看

輸出資料夾：`selfplay/out/sp-v6-p0/host/<時間戳>/`（驅動器開頭印出完整路徑）。

- `REPORT.md`：每局一列（結果、最低高度、最小距離、G、延遲、保護啟動 tick、`[GSIGN]` 行、`gsign_ok`）。
- `<group>-rNN/`（每局一個資料夾，也是 Host 的 cwd）：`飛行競賽Host端Record_*.csv`（Host 65 欄紀錄）、`output_acmi/*.acmi`、`p1/` 或 `p2/` 下的 `player_bfm_*.log|csv`（我方 player log）、`<tag>_stdout.txt`、`<tag>_raw_obs.bin`、**`latency_<tag>.json`**（`act()` 耗時，見下）、`player2_runtime.log`、`host_launch.json`、`driver.log`、`gui/*.png`、`round_summary.json`。
- `session.log`、`launches.log`、`rounds.jsonl`。出事會有 `ABORT.txt` 寫原因與下一步。

**延遲 JSON**：`n`、`mean_ms`、`p50_ms`、`p99_ms`、`max_ms`、`n_over_frame`（超過 16.67 ms 的筆數）、`guard_ticks`，以及每個 round 的同樣統計與 `first_obs14_agent_facing`。只量 `agent.act()`，不含 UDP 與 CSV。離線基準在 `selfplay/out/sp-v6-p0/host/latency_offline.json`（p99 約 0.3 ms）。

**保護何時啟動**：player CSV 的 `mode` 欄在保護接管的那些 tick 是 `guard`（其他是空字串、`gate_closed`、`hold`），`round_summary.json` 的 `guard_ticks_csv` 是個數，應與 `latency.guard_ticks` 一致。

## 怎麼判定「G 拉桿符號正確」

Host 送的 obs[14] 是 raw JSBSim 值（平飛約 −1，拉桿更負）；player 用 `arena/host_obs.py` 取負一次再交給 agent（agent 看到的是拉桿為正，平飛約 +1）。四項證據，驅動器每局都自動算進 `round_summary.json` 的 `gsign_checks`，`gsign_ok` 為四項全過：

1. **`[GSIGN]` 行**（`<tag>/player_bfm_*.log` 或 `<tag>_stdout.txt`）：`[GSIGN] round 1: agent obs[14]=+0.3xx (HOST raw -0.3xx)`，agent 端為正、HOST raw 為負。決賽 log 的值是 +0.303…+0.312。
2. **沒有** `[WARN] obs[14] sign check`（有就代表 agent 端不是正的；驅動器遇到會立刻中止）。
3. **`latency_<tag>.json` 的 `rounds[0].first_obs14_agent_facing` > 0**：agent 實際第一次 `act()` 收到的值（獨立於 player 的 log 行）。
4. **Record CSV 的 `player{1,2}_g_acc`（自己那側）大多為負**（`own_g_raw_neg_frac` ≥ 0.8，平飛約 −1），拉桿時更負（`own_g_raw_min` 比 −1 小很多）。

前三項是硬條件（任一失敗該局後檢查就中止）；第四項是啟發式，沒過只記警告。**第四項不適用會倒飛推桿的模型**：sp-v4 10M 有兩到三成時間是負 G，自己那側 raw G 為負的比例只有 0.67–0.81（11/11、11/12 實測），`gsign_ok` 會是 False 但符號其實是對的。這時改看一致性證據：對手側 raw G 為負的比例（內建 Player2 是 99% 以上）、我方 raw G 與升降舵命令的相關（應為正）、與俯仰率的相關（應為負）。符號反了的樣子：`[GSIGN]` agent 端為負、地面保護的 G 回授變正回授（一直全拉）、Record CSV 的 G 一路被推到 −9 以下。

另外每局的後檢查會確認：我方 CMD 出現在 Host 的 `player{1,2}_*_cmd`（lag 0–4 tick，吻合率 ≥ 0.9）、`error_fallback` 為 0、player log 無 `[ERROR]`／Traceback、P2 座位時內建 Player2 的 `[OWN STATE]` 區塊數為 0、行程與埠號都乾淨。

## 驅動器的安全行為

- 啟動前拒絕：已有 Host／mock_host／player 行程、四個埠被佔、檔案雜湊對不上（Host 外層 exe、`Setting.txt`、版本檔、模型）。
- 只停自己啟動的東西：player 走 stop-file（15 秒後才 kill 自己的 Popen）；Host 只終止「這次啟動後記下的 Host 行程與其子行程」。不碰任何別人啟動的行程。
- 中止條件：防火牆／安全性對話框、點擊失敗、BOOT 不符、沒到 READY、START 沒生效、我方高度 < 50 m、距離 < `--dist-abort-m`（預設 30 m；會貼身交錯的模型用 0，真 Host 在 15 m 內會自己判相撞並結束該局）、`error_fallback`、player 輸出有錯誤，等等。中止時留 `ABORT.txt`。
- 使用紀錄：11/11 與 11/12 用 sp-v4 10M＋保護真跑過兩個座位各 3 局（`host/20261112-053048`、`host/20261112-053637`，都用 `--dist-abort-m 0`），六局正常結束；第一次用預設 30 m 時在第 2 局 28.7 m 被自己的距離條件中止（`host/20261111-204654`）。
