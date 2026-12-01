# Freeze manifest（2026-10-09）

Freeze Gate A–D 的落檔紀錄（Gate 的定義見 `TASK-STATE.md` 檔頭的「Freeze Gate」）。從本檔所在的 commit 起，下面列的東西視為凍結。要改，先對照「重開條件」寫明是哪一條，再照「重開程序」做。

## A 證據

| 項目 | 值 | 出處 |
|---|---|---|
| 官方套件 zip（10/08 版） | sha256 `458223858092ba4226ecf9d23639fe4e7fb705713b555c61929cf6f5ba3a6ede`，27,617,313 B | `official/package-2026-10-08/SOURCE.json:11-12` |
| HOST exe（`JSB_host_GUI_publish.exe`，外層） | sha256 `751a938bab09105063e772540a1025be40ffb4e342d7124dbdc2041f6b2abae5`，19,065,344 B（Q30 補註：這是 10/08 公告版，也就是測試版；決賽用的是主辦方自用的 build，功能不完全相同，核心功能一樣。） | 完整值：`runs/host-kill-2026-10-09/r01/host_launch.json:23`；縮寫與位元組數：`docs/package-diff-2026-10-08.md:145` |
| f16.xml | sha256 `78edd90534338204913c35ed50d7c222eecac1b83c454c73ad70bf6d4907ea2f`。arena 用 `FGFDMExec(None)` 載入的是 jsbsim 1.3.1 pip 套件裡的這一份。HOST payload 裡的也是這一份；HOST 實際載入它是推論，前提是 HOST 沒有傳自訂路徑。安裝包裡的 `aircraft/f16/f16.xml`（`b620d39e…`）是另一份檔案 | `arena/host_plant.py:105`、`docs/package-diff-2026-10-08.md:147` |
| JSBSim | 1.3.1 | `arena/host_plant.py:104` |
| HOST 執行期證據 | `runs/host-parity-2026-10-08/EVIDENCE_MANIFEST.txt`、`runs/host-kill-2026-10-09/EVIDENCE_MANIFEST.txt` | 報告 `docs/host-parity-runtime-2026-10-08.md` |

## B 回歸

凍結的行為由下面兩個測試檔守住。證據檔缺少或 sha256 不符時一律 FAIL，不會 skip。

- `tests/test_host_kill_parity.py`（64 個測試）：四場 kill、10-08 r10 try3（過 G）、r08（墜毀），以及 a、b 對調。
  - 容差（使用者定案）：t_kill 1e-9 s、s_kill 1e-7、每 tick 的項 1e-4、累計 FinalAdvantage 0.05。
  - kill 發生在哪一列、每列在不在攻擊錐內，必須完全相同。
- `tests/test_host_physics_replay.py`（21 個測試）：
  - r01-gsign 2,570 列、r10 try3 1,719 列，13 欄逐位元相同；
  - 27 個 HOST INIT 封包（P1 的 20 欄）、25 個 Record CSV 的第一步，逐位元相同。
- 凍結時的全套測試：在 commit `dc2ca61` 上跑，1191 passed，0 failed、0 error、0 skipped（49 個測試檔，457 s）。上面兩個檔分別是 64、21 個 passed。證據在 `runs/freeze-2026-10-09/`（JUnit XML、逐檔數字、執行紀錄）。

- **平台範圍（使用者 10-09 定案）**：
  - 逐位元回歸的 canonical validation 是 **Windows 桌機**（HOST 也是 Windows 程式）；上面的 1191 passed 就是在那台跑的。
  - Linux／雲端容器上，同樣的檔會因為末位浮點差異失敗（10-09 實測：四個回歸檔 203 passed、17 failed；kill／計分 64 個全過，失敗的是物理重播、gsign 基準與 measurement T4／T5，差 1e-13～1e-17，振盪區會放大；`docs/batch-a-longitudinal-2026-10-09.md` §6）。
  - **以 Windows 的 canonical 證據為準**（使用者 10-09 晚改寫本條）。跨平台複現的差異本身不讓凍結重開，即使它改變了某個已知對平台敏感的診斷量的印出值。例子是 Batch A `energy_probe` 的兩個俯衝列：報告 §5 C 早就標明它們對微小差異敏感，Windows 正式紀錄有 12 格和 Linux 不同（報告 §8）。只有下列任一情況才算重開條件 5：
    - 改變了設計或安全上的決策；
    - 跨過某個決策門檻；
    - 和 HOST 證據矛盾；
    - Windows 上的 canonical 回歸失敗。
  - 這是文件澄清：不放寬任何測試容差，也不重新定義物理。原本的條文是「只有兩種情況才算重開條件 5：(a) 差異影響報告的印出精度或某個決策；(b) Windows 上的凍結回歸也失敗」。Batch A 那 12 格讓 (a) 字面上成立，但沒有推翻凍結的前提（`TASK-STATE.md` 第 6 小節）。
  - 所以正式紀錄（canonical official record）一律在 Windows 跑；Linux／雲端的結果只當跨平台複現（cross-platform replication），而且要先確認它在報告精度上不受末位差異影響（例如 Batch A 的 1e-12 擾動對照）。振盪、high-q、速度上限這類會放大末位差的量測（Batch D）只在 Windows 跑。

## C plant 與慣例

- **plant**：`arena/host_plant.py` 的 `HostPlant`。
  - IC 寫入順序：lat、lon、h、psi、theta、phi，vc 最後寫。
  - 第一次 `run()` 之前收起落架、油箱加滿；`step()` 每次重新鎖住油量。
  - `fuel_mode="host_full"`、`gear_mode="host_up"`，也是 `ArenaConfig` 的預設（`arena/config.py:76`、`:84`）。
- **量測工具**：`tools/energy_probe.py`、`tools/diagnose_speed_ceiling.py` 必須明確給 `--plant`、`--fuel-mode`、`--gear-mode`、`--out`，沒有預設值。`--plant official_fdm` 只用來重現舊數據。
- **G 的正負號**：
  - 協定：raw `n-pilot-z-norm`，平飛約 −1，拉桿時更負。
  - arena 內部：拉桿為正。
  - 協定和 arena 內部之間，只在 `arena/host_obs.py` 轉換一次（`host_obs_to_agent_obs`、`agent_obs_to_host_obs`；commit `5a7ee69`，測試 `tests/test_host_gsign.py`）。
  - arena 自己的模擬不經過協定：`arena/sim.py` 的 `icd_obs()` 把 JSBSim 的 raw 值取負號，直接給出內部慣例（`docs/arena-spec.md` R12）。
- **計分**（10/08 HOST）：
  - 角度正規化的分母是 90（`arena/geometry.py:120`）；AA 用姿態（`arena/config.py:176`）。
  - S_kill = 30000 ×（1 +（300 − T_kill）/ 300），T_kill =（K + 1）/ 60。
  - 規格：`docs/arena-spec.md` 的 R12、R17、R18（commit `89df409`）。
- **開局**：`ArenaConfig()` 的預設不變（`init_geometry="beam_passing"`，`arena/config.py:96`）。和 HOST 開局對齊的作法是另加一個選用 preset。差距的量測見 `docs/opening-parity-2026-10-09.md`。（Q30 補註：`host_1008` 只對齊測試版的左側開局；正式比賽左右隨機。本列的 `arena/config.py:96` 現在是 `:97`。）

## 凍結的程式

- commit：`dc2ca6115d3b95ee36deed191450b340aadf84c3`（`dc2ca61`）；當時 `arena/` 的 git tree 是 `11b841ec80883fe7b8d363800ba2adc64a8bbfd1`（`git rev-parse dc2ca61:arena`）。
- 檢查有沒有動到：

  ```bash
  git diff --stat dc2ca61 -- arena tools/energy_probe.py tools/diagnose_speed_ceiling.py tools/probe_plant.py tests/test_host_kill_parity.py tests/test_host_physics_replay.py tests/test_host_gsign.py tests/test_measurement_tools.py
  ```

  `git diff` 看不到未追蹤的新檔，所以另外跑 `git status --porcelain -- arena tools tests`。

  除了下一節列的改動，兩個指令都應該沒有輸出；有其他改動，就要照重開程序走。

## 凍結期間不必重開就能做的事

- ⑥ 的開局 preset（使用者 10-09 定案：做成選用 preset、預設不變，10/17 shadow 之前補上；`TASK-STATE.md` 檔頭「Claude 的 5 點補充」第 5 點）。（Q30 補註：本條實作的 `host_1008` 只涵蓋 10/08 測試版的左側開局；正式比賽左右隨機（使用者 10-12 轉貼的 Q30 (1)）。右側怎麼處理，見 `TASK-STATE.md` 檔頭 Q30 段 A1、B1。）限制：
  - 只能新增選用的 preset；
  - `ArenaConfig()` 的預設不變；
  - 控制器基準要照舊通過：`tests/data/make_gsign_controller_golden.py --check`（基準檔 `tests/data/gsign_controller_golden.json`）。
  - **已實作（10-09，commit `6766f75`）**：`ArenaConfig.opening_preset`＝`"arena"`（預設）／`"host_1008"`。這是上面「凍結的程式」檢查指令會看到的 `arena/` 改動（`arena/config.py`、`arena/sim.py`、`arena/match.py`、`arena/rl/env.py`），屬於允許的範圍。預設不變的證據在 `runs/opening-preset-2026-10-09/`（Linux 上改動前後逐位元相同）；Windows 上的 `--check` 列在 `TASK-STATE.md` 第 12 小節。
- 修文件；加新的測試（不改既有測試的斷言與容差）。
- 受控體量測（Batch A 起）。兩支凍結的工具只涵蓋 3300 m 的能量探針和速度上限掃描，其他格點要另寫量測腳本。新腳本的條件：
  - 只能建在 `HostPlant` 與 `tools/probe_plant.py` 上，不改凍結的檔；
  - 同樣必填 `--plant`、`--fuel-mode`、`--gear-mode`、`--out`，並寫 `run_manifest.json`。
- 開發控制器。
- Q29 後續的乾跑（使用者 10-10 23:20 定案，`TASK-STATE.md` 第 6 小節「（10-10 晚）主辦答覆 Q29 之後的四件事」；10-11 使用者定案把這條記進本檔）：`tools/preflight.py` 第 5 項改用 `tools/mock_host.py --hold-init-s 1.5 --strict-player-state`，要求 START 後被拒 0 筆（commit `d231f5e`）。`tools/preflight.py` 不在上面「凍結的程式」檢查指令的清單裡；`tools/mock_host.py` 的預設和既有測試都沒改，新測試是 `tests/test_preflight_mock_strict.py`。
- 新增選用的腳本對手 preset：`weave_vs`、`reversal`、`climb_dive_turn`（`arena/agents/targets.py` 的 `PRESETS`，使用者 10-15 定案；參數與自飛驗證見 `docs/opponent-pool.md` 新節、`runs/opponent-presets-2026-10-15/`）。既有 preset 與 `ArenaConfig()` 預設不變。
- 新增選用對手 `official_sac_1008`／`safe_official_sac_1008`（10/08 套件的官方 SAC，權重 `pkg1008/AirCombat_Train_Test/model/jsbsim_sac_140800000_steps.zip`，sha256 `d0a16a51…3e2b88`；使用者 10-15 定案納入對手池當 benchmark）。`arena/cli.py`、`arena/paths.py` 只新增項目；`arena/agents/official_sac.py` 與 `ArenaConfig()` 預設不變；`make_gsign_controller_golden.py --check` 照舊 OK；測試 `tests/test_official_sac_1008.py`。
- 決賽候選採用 V3.3 M60（使用者 10-16 定案）：賽日直接把完整字串傳給 player 的 `--agent-spec`，不新增具名預設集，`arena/` 不動。完整 spec 見 `tools/preflight.py` 的 `FINALS_CANDIDATE_SPEC`。`tools/preflight.py` 新增第 9 項「finals candidate spec (M60)」（commit `4503747`），現在共 9 項，實跑 12 項檢查、0 FAIL；`tools/preflight.py` 不在上面「凍結的程式」檢查指令的清單裡。證據：V3.3 confirm `5db5ae0`（seed 3，kill +10.81 pp、win ±0）；player 路徑乾跑 `runs/m60-adoption-2026-10-16/player_path_report.txt`（5 段、80,691 tick，與 arena 逐位元相同）。賽日 SOP 與 `docs/player-client.md` 的現行指令已同步（`docs/finals-day-sop.md` §0 假設 B）。

## 重開條件

任一條成立就重開：

1. 官方發布新的套件或 HOST exe（sha256 和 A 不同）。（Q30 補註：依本條字面，只更新主辦方自用的 host、不對外發布時，不會觸發（推論）。）
2. 官方發布勘誤。
3. 11/01 的賽制公告改了物理、計分或協定。
4. Q26 或 Q28 的回覆改了 state 的語意。
5. 新證據推翻凍結的前提，例如 B 的回歸**在 Windows 上**失敗，或新的 HOST 執行期對照不符。跨平台複現（Linux／雲端）的差異本身不算，即使它改變了已知對平台敏感的診斷量的印出值；除非它改變設計或安全上的決策、跨過決策門檻，或和 HOST 證據矛盾（見 B「平台範圍」，10-09 晚改寫）。

## 重開程序

1. 在 `TASK-STATE.md` 記下是哪一條、證據在哪裡。
2. 改程式，B 的回歸要全部通過。容差不放寬；要放寬，先問使用者。
3. 更新本檔對應的欄位，單獨建一個 commit。

## 重開紀錄

- **2026-10-15 referee 同幀優先序（Q32 第 4 題）**：
  - 依據：主辦 LINE 答覆（別隊提問，使用者 10-15 轉貼；`docs/arena-spec.md` 檔尾 Q32 條目）說同一幀多個事件的優先序是碰撞 > 墜毀 > 擊殺 > 時間到；凍結的 `arena/referee.py` 先判墜毀、再判碰撞。這不屬於上面五條重開條件的任何一條（不是新套件、勘誤或 11/01 公告，也不改 state 語意或推翻凍結前提），是使用者 10-15 明確授權（「修」）的規則對齊，照重開程序記錄。
  - 改動：`arena/referee.py` 只把碰撞判定移到墜毀判定之前、更新註解；`instant_loss` 模式（非預設）仍在最前。只在「同一幀有一方低於 50 m，且兩機距離小於 15 m」時結果會不同：原本判沒墜毀的一方勝，現在比 S_adv。
  - 新測試（`tests/test_referee.py`）：同幀碰撞優先於墜毀、含高度差的 3D 相撞、攻擊錐與距離邊界包含（恰好 1.0°、500 ft、3000 ft）、同幀擊殺優先於時間到、同幀墜毀優先於擊殺。既有測試的斷言與容差沒改。
  - B 的回歸：Windows 桌機上完整 `pytest -q tests/` 1507 passed（含 `tests/test_host_kill_parity.py`、`tests/test_host_physics_replay.py`）。修改前的程式跑新的同幀碰撞測試會失敗（`assert 'crash' == 'collision'`）。
  - 凍結的其他欄位（A 證據、C plant 與慣例、計分公式與權重）不變。


## 2026-10-20 補記

決賽候選改為 M60L8（M60 加 `look_ahead_s=8`），依據 `runs/m60l8-pool-eval-2026-10-20/REPORT.md`，commit 701e41a。本檔上述內容為 2026-10-09 凍結當時的紀錄，原文不改；現行賽日字串見 `docs/finals-day-sop.md` §0 假設 B 與 `tools/preflight.py` 的 `FINALS_CANDIDATE_SPEC`。


## 2026-10-21 補記

決賽候選由 M60L8 改為 B150（M60L8 加 17 個紅隊搜尋出的 bfm 參數值，`merge_break_safety_radius_m=150.0`）。依據（commit `acd3ea4` 含前兩個 run，`a6e4757` 為確認測試）：`runs/b150-validation-2026-10-21/`（除 D2）、`runs/b150-host-player-2026-10-21/`、`runs/b150-r6g-confirm-2026-10-21/`（D2 的唯一確認）；採用時的字串等價性與 player 路徑乾跑見 `runs/b150-adoption-2026-10-21/`。本檔上述內容（含 2026-10-20 補記）為當時的紀錄，原文不改；現行賽日字串見 `docs/finals-day-sop.md` §0 假設 B 與 `tools/preflight.py` 的 `FINALS_CANDIDATE_SPEC`。

2026-10-25 補記：決賽候選由 B150 改為 A150（M60L8 加 `runs/redteam-pool-search-2026-10-20/state3_A/best.json` 的 17 個值，`merge_break_safety_radius_m=150.0`；B150 退為第一備援）。依據：關卡 G2 的預登記確認批 `runs/g2-confirm-2026-10-25/`（REPORT.md，機械判定 CHANGE_TO_A150，commit `a53af33`）；換候選鏈（preflight、tests、launcher、SOP）的字串等價性與重播證明見 `runs/a150-switch-2026-10-25/`（CHANGES.md、equiv_report.txt）。本檔上述內容（含 2026-10-20、2026-10-21 補記）為當時的紀錄，原文不改；現行賽日字串見 `docs/finals-day-sop.md` §0 假設 B 與 `tools/preflight.py` 的 `FINALS_CANDIDATE_SPEC`。
