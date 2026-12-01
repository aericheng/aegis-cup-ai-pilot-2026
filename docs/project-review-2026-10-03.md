# 專案整體現況審查（2026-10-03）

> 範圍：工程面、驗證面、賽前準備面、流程面。**不含控制律／機動邏輯／reward 設計建議**（`arena/agents/bfm_v1.py` 的內容本身不在本次審查範圍）。
> 方法：讀 `TASK-STATE.md`（551 行全讀）、`docs/finals-day-sop.md`、`docs/laptop-setup.md`、`docs/player-client.md`、`docs/line-questions.md`、`tools/preflight.py`、`arena/*.py`、`player/player_bfm.py`、`.gitignore`；實跑 `tools/preflight.py`（11/11 PASS）與 `pytest -q`（320 passed, 142s）；`git log`/`git status`/`git diff` 盤點版控狀態。
> 日期基準：2026-10-03（10/05 新公告、10/21 報名截止〔已完成〕、11/01 賽制公告、11/07 成大決賽）。

---

## P0（決賽前必做）

| # | 發現 | 證據 | 估時 |
|---|------|------|------|
| P0-1 | **決賽筆電自 09-25 之後完全沒有重新驗證**，但這段期間控制律經過 V1_BASE_0926→0926b→0929→0929b 四次迭代、一個安全層 bug 修正（speed_floor 讓位 merge_break）、一次計分權重改版，全部只在桌機做過 | `TASK-STATE.md:92-97`（唯一一次筆電操作記錄在 09-25，且「主對話未能獨立驗證」）；`docs/e2e-official-host.md` §6–§8（三次官方 host 端對端測試關鍵字搜尋「筆電」= 0 筆，全在桌機做）；`requirements-lock.txt` 最後一次 commit `7928157`（09-25），之後 10+ 個 commit 未同步到筆電側驗證紀錄 | 1–2 小時 |
| P0-2 | **`docs/player-client.md` 的「正式比賽下指令範例」是過時指令**：範例只有 `--host-ip`，未加 `--agent-spec V1_BASE_0929b`；而 `player/player_bfm.py:660` 的 `--agent` 預設值就是 `bfm_v0`（較弱的上一代）。若現場緊急時查的是這份文件而非 `finals-day-sop.md`，會**靜默**跑到舊版控制律（不會報錯、不會被察覺）。同份文件 §4「中途換演算法」也只列 `bfm_v0`/`straight` 兩個選項，完全沒提 `bfm_v1`/`--agent-spec` | `docs/player-client.md:32-36`（範例指令缺 `--agent-spec`）、`docs/player-client.md:110-124`（§4 選項過時）、`player/player_bfm.py:660`（`default="bfm_v0"`）；對照 `docs/finals-day-sop.md:118-127` 才是正確指令 | 15–30 分鐘 |
| P0-3 | **斷線重連完全未測試、未寫進 SOP**。主辦 09-30 已明確答覆「參賽端斷線時比賽不暫停，可在回合結束前自行重連」，但 repo 內搜尋「reconnect／重連」在 `tests/`、`player/player_bfm.py`、所有 docs 全部 0 筆命中。（2026-10-06 更新：主辦答覆須先向裁判提出、獲准後才可手動重啟，比賽不暫停；重連方須自動送 state=2，回合開始後 state≠2 不採用。見 `docs/arena-spec.md` §7 Q25、Q26。）既有測試 `test_a3_two_rounds_survive_stop_init_without_restart` 測的是「host 主動 STOP→INIT」情境，和「我方 process 中斷、host 仍在跑同一回合、我方需重新連上」是不同情境（重新 bind port 是否成功、agent 是整段重置還是從當下 obs 接手、遺漏的封包期間裁判怎麼看），三者都沒有答案 | `docs/line-questions.md:41`（主辦 09-30 回覆第 3 點）；`tests/test_player_client.py:173`（唯一相關測試，情境不同）；grep 全專案 0 命中 | 2–3 小時（寫 mock_host 重連情境測試 + 更新 SOP + verifier） |
| P0-4 | **現場固定 IP、只能有線連線，但三份文件都沒有「如何手動設定靜態 IP」的步驟**。已知主辦採固定 IP（非 DHCP），檢入階段壓力大、只有一次機會 | grep「靜態 IP／static ip／netsh interface」於 `docs/finals-day-sop.md`、`docs/player-client.md`、`docs/laptop-setup.md` 全部 0 命中；`TASK-STATE.md:536`（§2l (d) 本身就列為待辦） | 30 分鐘文件 + 15 分鐘現場演練 |
| P0-5 | **評估對手池的結構性盲點**：目前所有「ADOPT/REJECT」裁決都只對 `straight`（純直飛）、`official_sac`/`safe_official_sac`（已證實「背離時幾乎不轉向」）、`bfm_v0`（我方自己的舊世代）三種對手驗證過；`arena/agents/` 目錄裡沒有第四種對手型態。LINE 群組已知至少一隊「Seeker」的陪練對手能「3–6 成回合打滿 5 分鐘」，暗示真實對手可能會主動迴避、拉開距離、用能量機動——和我方測過的三種對手（不太會轉向的 SAC、不會動的直飛機、自己的血統）差異可能很大。官方 host exe 本身也**不支援外接 Player2**，所以連「用官方 host 驗證打真實對手」這條路都走不通，只能在 arena 自建模擬裡驗證。這代表目前所有「0929b 比 0926b 好」之類的統計顯著性結論，都只證明了「對弱/同源對手更好」，無法推論對真實競爭對手的勝率 | `TASK-STATE.md:298`（Seeker 情報）；`TASK-STATE.md:123`（官方 host 不支援外接 Player2）；`arena/agents/` 目錄只有 `bfm_v0.py`/`bfm_v1.py`/`official_sac.py`/`straight.py`/`udp_bridge.py` 五種；`TASK-STATE.md:46-49`（official_sac 背離時不轉向的根因分析） | 若使用者決定建第三方對手驗證：工程接線＋跑評估約 4–8 小時（不含對手本身設計，那屬於控制律範疇、不在本次建議範圍） |
| P0-6 | **10/05 新版公告文件＋新版 host exe 尚未釋出**，屆時 S_kill 公式、相撞判定時機（<15 m）等都要重做 parity 與計分反推；目前 arena 的 `collision_dist_m=15.0`（`arena/config.py:98`）已先行對齊公告數字，但新 host 是否在「同一 tick 立即終止」還是有延遲，完全未知且無法在 10/05 前驗證 | `TASK-STATE.md:541-542`；`arena/referee.py:229-231` | 已有雲端保險絲 `<routine-id>`（10/05 20:00）覆蓋，此處僅提醒這是本週最大不確定因子，非遺漏 |

---

## P1（應做）— 共 4 條

1. **player CSV 的合規疑慮未解**：CSV 多記了 `mode` 等內部狀態欄位，主辦已說「log 僅限大會公告規範的資料交換參數」，是否違規沒有定論（`TASK-STATE.md:537` §2l (e)）。建議 10 月上中旬去現場測試平台時順便問清楚，或保守起見加一個關閉額外欄位的開關。估時：討論 30 分鐘＋若要加開關 1 小時。
2. **eval_gate 的「採用規則」本身還在迭代中**（`kill_or_aux` 規則被使用者標註「暫行，10/03 權重公布後定案」，同一批資料前後兩次判定的理由不完全一致：`TASK-STATE.md:161-164` vs `:188`），建議在控制律參考文件裡統一記一次「目前生效的最終採用規則」，避免之後對照舊紀錄時混淆。估時：30 分鐘文件整理。
3. **現場平台測試仍卡在「打電話約時間」**（`TASK-STATE.md:521-523`），是既定待辦非新發現，但距審查日已經是 10/03，建議排進五週時程第一週（10/03 權重公布後、10 月上中旬，避開 10/23 NIICC 文件、10/30 專題期中大綱、11/01 NIICC 實地測試）。估時：電話 15 分鐘 + 現場半天。
4. **版控衛生**：`TASK-STATE.md` 有 1 行未 commit 差異；`docs/diagnosis-0929b-inrange.md`、`tools/diagnose_inrange_0929b.py`、`tools/energy_probe.py` 三個 09-30/10-01 完成的分析產出未納入版控；246 個 `runs/` 分析目錄未提交（不影響比賽當天運作，match day 只依賴已 commit 的 `arena/`、`player/`、`tools/preflight.py`，但累積越久日後盤點越難）。估時：10–20 分鐘決定是否 commit。

---

## P2（有空再做）— 共 3 條

1. `runs/` 本地佔用 108 GB（`du -sh runs` 實測；磁碟目前 300 GB 可用，非緊急），建議決賽前再跑一次類似 09-30 的清理（保留 summary/json，清掉逐 tick CSV/ACMI）。估時：30 分鐘。
2. 多份早期進度文件（`bfm-v0-progress.md`、`arena-progress.md`、`env-analysis.md` 等）內容已被後續版本取代，建議在檔頭加一行「現狀以 TASK-STATE.md 為準，本檔為歷史記錄」避免日後誤讀成現況。估時：20 分鐘。
3. `docs/bfm-v1-control-reference.md` 的行號索引在多輪 hook 疊代後可能已偏移（文件內已自述一次偏移，`TASK-STATE.md:124`），建議抽查校正一次。估時：30 分鐘。

---

## 詳述

### (a) TASK-STATE §2l (a)–(e) 待辦現況

- (a) 新版 host exe 重做 parity：**未到期**（10/05），保險絲已建（`<routine-id>`）。
- (b) 斷線重連實測：**完全未做**，見 P0-3。
- (c) 回合間換程式 SOP：`finals-day-sop.md` §4 已有操作步驟，但**從未用 mock_host 端對端驗證「重啟後换 agent-spec」這個動作本身**（`tests/test_player_client.py` 沒有涵蓋換 agent 的測試案例）。建議列入 P0-3 的同一次驗證腳本順便測。
- (d) 現場固定 IP、手動設靜態 IP 步驟：**未做**，見 P0-4。
- (e) client log 合規疑慮：**未解**，見 P1-1。

### (b) 決賽當天風險

除 P0-1～P0-4 外，另外兩個背景事實：
- `git tag finals-ready` 目前尚未建立（`git tag` 輸出為空，`finals-day-sop.md:80-93` 已預告），但已有 11/05 09:00 的雲端保險絲（`<routine-id>`）會提醒執行，不是遺漏。
- `pytest -q` 本次實跑 **320 passed**（142 秒，`TASK-STATE.md:497` 記錄的安全修正後數字一致），`tools/preflight.py` 本機 **11/11 PASS**，桌機端工程狀態健康；風險集中在「桌機驗證過的東西，筆電還沒重新驗證過」（P0-1）。

### (c) 評估方法的盲點

核心發現即 P0-5。補充兩點細節：
- 官方 host 的內建 Player2 是「定高定速的 PID 直飛/固定坡度轉彎」（`TASK-STATE.md:67`），連官方自己的端對端測試環境都不是「真實對手的樣子」。
- 所有「安全回歸」（0 相撞、0 觸地）也只在這三種對手 + 自打情境下驗證過；對一個會主動利用我方弱點（例如高速迎頭接近後急拉）的對手，merge_break／safety 層會如何反應，完全是未知數。這不代表現有裁決是錯的，而是裁決的**適用範圍**需要被清楚認知：目前能確定的是「0929b 在已知對手上優於前代」，不能確定「0929b 能贏真實參賽隊伍」。

### (d) repo 衛生

- `.gitignore` 設計合理（個資目錄、逐 tick 大檔、RL 訓練產物都已排除），報名個資 `報名/` 確認被排除、未曾進版控。
- 未追蹤檔案共 249 個：246 個在 `runs/`（分析產出，見 P1-4）、2 個在 `tools/`、1 個在 `docs/`（見 P1-4 細節）。
- 無任何 `xfail`/`skip` 標記掩蓋測試失敗（grep `tests/` 0 命中）。
- 無 git tag（見上）。

---

## 查無或未能驗證的項目

- 未實際撥打電話確認現場平台測試時間（屬使用者待辦，非本次審查範圍）。
- 未能驗證筆電當下的實際狀態（本次審查只在桌機上進行，筆電不在此次可存取範圍內）——這正是 P0-1 的證據，不是驗證疏漏。
- 未重新核對雲端保險絲（`RemoteTrigger`）目前是否仍 enabled——TASK-STATE 自述已於建立當下 list/get 實查過，本次審查未重複驗證（非本次工具範圍內、且非本次審查請求的驗收項）。
