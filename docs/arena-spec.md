# 本機 1v1 競技場（arena）規格 v0.5

> 2026-09-19 主對話撰寫，待使用者過目後派實作。
> 規則來源：`official/ai-pilot-extracted/AI空戰飛行競賽公告文件_0918.pdf`（版別 2026/09/18，下稱「公告」；抽字版 `official/pdftxt_pypdf/announcement-0918.txt`，頁碼以 PDF 頁腳為準）。
> 官方環境事實：`docs/env-analysis.md`；UDP 介面：`docs/udp-selftest.md`。
> **v0.5 變更摘要（2026-09-19，`docs/host-scoring-reverse.md` 逐 tick 對答案後）**：R17 的 `TA_norm`/`AA_norm` 分母由 90 改回 180（`(180-|angle|)/180`，實測對主機 CSV 誤差 <1.2e-5）；R2/R19 註明 NED 原點須逐 tick 用 A 的當下經緯度重算，不能用回合開始或固定的一點；新增 R22「分數權重 preset」（`score_preset="host_exe_0919"` 現為預設，實測擬合殘差 ~3e-11，取代原本單一的公告參考值）；`obs[14]`（own_g_acc）符號改成主機慣例（拉桿為正）；`SafetyWrapper` 的 G 上限判斷同步改用主機慣例的符號，修正一個「本機測試會過、對真正比賽主機完全失效」的 G-limit bug（詳見 `docs/host-scoring-reverse.md` E/F）。 **2026-10-09 註**：預設 preset 現為 `official_1003`；`host_exe_0919` 僅留給重放 0919 舊 HOST 資料。
> **10-09 校正（依 10/08 新版 HOST 執行期對照，`docs/host-parity-runtime-2026-10-08.md`）**：R12 改寫 obs[14]：協定用 JSBSim 原始值（拉桿為負），arena 內部拉桿為正，只在協定轉接層轉換一次；R17 的分母回到 90，180 只用來重播 0919 舊 HOST；R18 寫明 AA 預設用敵機姿態（v0.3 起就是）；Q20 補上新版 HOST 的實測。上面 v0.5 摘要裡的「分母由 90 改回 180」與「obs[14] 改成主機慣例」，是當時依 0919 舊 HOST 得出的結論，已被這次校正取代。

## 0. 一句話

在本機讓任意兩個 agent 用官方 JSBSim F-16 模型打 5 分鐘 1v1，由**照公告逐條實作的裁判**判勝負與計分，批次跑 N 回合出統計。它是後面所有東西（規則式 agent、RL reward、對手池）的共同量尺。

## 1. 範圍

做：雙機模擬、裁判、計分、agent 介面、批次對戰、log（CSV＋Tacview acmi＋JSON 摘要）、CLI、驗收測試。
不做（v0.1）：GUI、RL 訓練迴圈（v0.2 再包 gymnasium wrapper）、網路對戰（用 `UDPBridgeAgent` 接外部程式即可）。

## 2. 規則對照表（每條附公告頁碼；「可設定」＝寫進 `ArenaConfig`，預設值＝公告值）

| # | 規則 | 公告值 | 來源 | 實作備註 |
|---|------|--------|------|----------|
| R1 | 回合時間 | 5 分鐘 | 公告 p.6 三、1.(2) | `round_seconds=300` |
| R2 | 初始距離 | 3,000／6,000／9,000 呎三選一（09-19 主辦再確認：側向錯開距離） | p.6 (3)；LINE 09-19 | `init_dist_random=True` 每回合隨機抽（v0.4 起預設），或 `init_dist_ft` 指定；**v0.5**：`arena/sim.py` 出生點常數改成主機這局的實際 Player1 起點（25.328313N/121.216911E，取代原本 250 km 外的 23N/121E 假想原點），且雙機 NED 距離一律逐 tick 用 A 的當下經緯度重算原點（不是回合開始那一刻的原點）——見 R19 備註與 `docs/host-scoring-reverse.md`「重要地雷」 |
| R3 | 初始高度 | 10,000–20,000 呎隨機 | p.6 (4) | 雙機同高（信件摘要「雙方無高度差」；公告只寫隨機，**是否同高為開放問題 Q4**） |
| R4 | 初始速度 | 340 節 | p.6 (5) | 雙機相同 |
| R5 | 初始航向 | **LINE 已答（09-17）**：隨機主航向、兩機互差 180°、Beam/Passing、同高度、距離＝斜距 | p.6 圖 3 只示意；LINE 記錄 2026-09-17 14:25 | `init_geometry` 可設定：`head_on`／`abeam_neutral`／`diverging`／`beam_passing`；**v0.2 預設 `beam_passing`**，Q5。**Q30（使用者 10-12 轉貼）**：正式比賽敵機隨機出現在左側或右側；10/08 測試版固定把 P2 放在 P1 左側正橫（實測），主辦說固定初始位置是為了方便分析。arena 的 `beam_passing` 固定把 B 放在 A 右側（`arena/sim.py:461-466`），`opening_preset="host_1008"` 固定左側（`arena/sim.py:402`）；對外評估用的正橫開局，arena 沒有換邊的設定。右側的放置公式與抽籤方式，主辦沒有說明。**Q31（使用者 10-14 轉貼）**：主辦說正式比賽的開局條件和 10/08 公告版 Host 完全相同（同高、平行反向、正側方、側向 3,000／6,000／9,000 呎、初始校正空速 340 節），敵機分到右側時只是從我機正左方改到正右方的鏡像，其他物理條件不變。A1 與 G limiter sweep 的 R 開局（B 的方位由 (psi+270)%360 改成 (psi+90)%360，其餘照 `host_1008`）在這些條件上和答覆一致（Q31 (1)）；右側的確切公式仍沒有 HOST 證據，抽籤方式仍沒說明，arena 也還沒有右側的 preset（B1，待使用者決定）。 |
| R6 | 有效攻擊範圍 | 鼻軸線 2 度、距離 500–3,000 呎 | p.6 (6)、圖 4 | 圖 4 把「2°」標在整個錐角上 → 解讀為**全錐角 2°（半角 ±1°）**，與系辦信件「±1 度」一致；`cone_half_angle_deg=1.0` 可設定（Q1） **Q32（別隊提問、使用者 10-15 轉貼、答覆未附日期）**：邊界值包含在內（恰好 1.0°、500／3,000 呎都算），距離是三維直線距離；arena 一致（`arena/referee.py:205-206`）。詳見檔尾 Q32 第 6 題。 |
| R7 | 擊殺 | 攻擊方**累積**射擊滿 3 秒 → 回合提前結束 | p.7 表 3 A | 累積（非連續），`kill_seconds=3.0`；Q2 確認是否需連續 |
| R8 | 同時擊殺 | 優勢分高者勝 | p.7 表 3 A | 同一 tick 兩邊都滿 3 s |
| R9 | 墜毀 | 高度 < 50 公尺 → 存活方勝 | p.7 表 3 B | `crash_alt_m=50`（注意官方訓練文件寫 50 英尺、程式碼比公尺，見 env-analysis §4）。公告原文是「單方失控/墜毀」（`official/pdftxt_pypdf/announcement-0918.txt:183`）。**Q30（使用者 10-12 轉貼）**：主辦說目前的毀機條件只有 50 m 與兩機碰撞，姿態與速度沒有任何限制；「失控」沒有另外的判定條件（答覆沒有逐字提到「失控」，這是依答覆的推論）。10/08 HOST 實測在第一個低於 50 m 的 tick 結束回合（`docs/host-parity-runtime-2026-10-08.md:225`）。 **Q32（別隊提問、使用者 10-15 轉貼、答覆未附日期）**：同幀優先序是碰撞 > 墜毀 > 擊殺 > 時間到；修正前的 arena 是墜毀先於相撞（`arena/referee.py:223-231`），使用者 10-15 決定修正，修正 commit 待補。詳見檔尾 Q32 第 4 題。 |
| R10 | 相撞 | 兩機距離 < 15 公尺 → 優勢分高者勝 | p.7 表 3 B | `collision_dist_m=15`。**Q30（使用者 10-12 轉貼）**：主辦再提到兩機碰撞限制，沒有給數字與量法。10/08 HOST 只有靜態證據（`docs/package-diff-2026-10-08.md:164`），執行期沒測（`docs/host-parity-runtime-2026-10-08.md:148`）；HOST 用 3D 斜距還是水平距離，還不知道。**Q31（使用者 10-14 轉貼）**：主辦答 15 m 是三維空間直線距離（X、Y 平面距離加 Z 高度差）；任一 step 兩機距離第一次小於 15 m，就判雙方相撞，回合立即終止、進入分數結算。arena 一致（X、Y 是局部平面近似，見 Q31 (2)）：距離取兩機 NED 位置差的範數，D＝−海拔（`arena/referee.py:167`、`arena/geometry.py:209`），嚴格 `<`、當 tick 結束（`arena/referee.py:229-231`）。這是主辦的文字答覆；HOST 端還沒有任何 build 實測過相撞會結束回合（Q18 記的公告版 Host（0919 build）實測接近到約 4.5 m 回合沒有結束，本檔 :132）。 **Q32（別隊提問、使用者 10-15 轉貼、答覆未附日期）**：同幀優先序碰撞高於墜毀（見 R9 補註）；回合在相撞當幀停止、分數只結算到該幀，arena 一致（`arena/referee.py:187-231`）。詳見檔尾 Q32 第 2、4 題。 |
| R11 | 時間到 | 雙方存活 → 優勢分高者勝；完全平手 → 無效回合重打 | p.7 表 3 C | 平手回報 `result=void` |
| R12 | 9G | `T_G`＝超過 9G 的秒數，扣 `W_G·T_G` | p.8 3.(3) | **公告只扣分不判負**；系辦信件說「超過 9G 直接判負」→ `g_limit_mode = penalty｜instant_loss`，預設 `penalty`（Q3）。G 值取 ICD #15 `accelerations/n-pilot-z-norm`；裁判內部一律用 `abs(g)` 比較，不受下面的符號慣例影響（Q15：主辦以絕對值判定）。**10-09 校正（10/08 新版 HOST 實測，`docs/host-parity-runtime-2026-10-08.md` §2、§5.4、§8.0–8.1）**：新版 HOST 送給參賽者的 `obs[14]`（`own_g_acc`）是 JSBSim 原始值 `n-pilot-z-norm`：平飛約 −1、拉桿更負，與本機 JSBSim 重播逐位元相等。過 G 在拉桿方向逐 tick 計入（r10：原始值 ≤ −9 的 181 個 tick 各記 1 格），每秒扣 100；推桿到 +9 G 物理上做不到，所以和 `abs(g) > 9` 無法區分。**協定慣例和內部慣例分開**：協定（HOST↔player 的封包、HOST CSV、player 的 CSV 與 `--dump-raw`）用原始值，拉桿為負；arena 內部（`arena/sim.py` `icd_obs()` 給 agent 的 obs、BFM、`SafetyWrapper`、測試）一律拉桿為正，`icd_obs()` 照舊把 obs[14] 取負號。兩種慣例只在協定轉接層轉換一次：`arena/host_obs.py` 的 `host_obs_to_agent_obs`／`agent_obs_to_host_obs`；`player/player_bfm.py` 收到封包就轉出 agent 用的那一份，`arena/agents/udp_bridge.py` 與 `tools/mock_host.py` 對外改送原始值（commit `5a7ee69`；回歸測試 `tests/test_host_gsign.py`）。**歷史**：v0.5 依 0919 舊 HOST 實測（舊 HOST 送的是平飛約 +1、拉桿為正）讓 `icd_obs()` 取負號，並修正 `SafetyWrapper` 的 G 上限方向（`directions.ELEVATOR_PULL_SIGN`；細節與實測 9.33G 事故見 `docs/host-scoring-reverse.md` E/F#5）。當時說的「主機慣例」現在就是 arena 的內部慣例，新版 HOST 已不送這個慣例 |
| R13 | 戰場邊界 | **公告未記載**；信件提「超出戰場上下邊界判負」 | — | `bounds=None` 預設關閉並在摘要標「未套用邊界」（Q6） |
| R14 | 總分 | `S = S_adv`（T_att<3）或 `S_adv + S_kill`（T_att=3） | p.8 3.(1) | **Q32（別隊提問、使用者 10-15 轉貼、答覆未附日期）**：無人擊殺時只比 S_adv，有人擊殺則擊殺方直接贏；arena 一致（`arena/referee.py:101-106`、`:238`）。詳見檔尾 Q32 第 3 題。 |
| R15 | 擊殺分 | `S_kill = W_base × (1 + (300 − T_kill)/300)`，`W_base`＝30000（2026-10-03 LINE 預告，官網 10/05 更新；舊版為 `W_base + (300 − T_kill)`、參考值 1000） | p.8 3.(2) | `T_kill`＝擊殺發生的回合秒數；主辦 2026-10-06 確認新版 HOST 依此公式與權重計算（Q24）；10-09 新版 HOST 實測：T_kill＝START 後的步數（含 kill 那一步）÷60，與 arena 相同，沒有量化（四場 P1 kill；量化的排除以 HOST 每場用同一種步長為前提；Q24） |
| R16 | 優勢分 | `S_adv = W_time·T_att − W_G·T_G + W_pos·ΣP_t`；參考值 `W_time=2000, W_G=1000, W_pos=10` | p.8 3.(3)；勘誤 09-18 | `ΣP_t` 逐 tick（60 Hz）直接加總（不乘 1/60 s、不是時間積分；W_pos 直接乘在逐格總和上，主辦 2026-10-06 確認，Q23）——勘誤定義 P_t 為「即時」指標（Q7 已答）→ **v0.2 預設 `p_tick_mode="raw_sum"`**；`dt_weighted` 版仍同時輸出在 SideScore 供對照；權重實際數值見 **R22（v0.5 新增）** **Q32（別隊提問、使用者 10-15 轉貼、答覆未附日期）**：T_att、T_G、ΣP_t 從 START 後第一幀就累積，arena 一致（`arena/referee.py:187-213`）；W_base 30000、W_time 10000、W_G 100、W_pos 1 主辦確認為最終值、不再調整（`arena/config.py:37`）。詳見檔尾 Q32 第 1、9 題。 |
| R17 | 位置優勢指標 | `P_t = TA_norm·DF + AA_norm·DF`；`TA_norm = (90−\|TA\|)/90`（TA<90°，否則 0）；`AA_norm` 同式 | p.9 3.(4) | 全部 3D 夾角；分母 **90**：`TA_norm = AA_norm = norm_angle_advantage(angle) = (90−\|angle\|)/90`（`\|angle\|<90` 才非 0）；`arena/geometry.py` 的 `ANGLE_NORM_DENOM_DEG = 90.0`，`ArenaConfig.angle_norm_denom_deg=90.0`（預設）。主辦 10-04 答覆最終採 90（Q20），**10/08 新版 HOST 實測也是 90**：20 份 Record CSV 共 18,360 tick，最大誤差 2.7e-5；改用 180，誤差變成 0.05（攻擊項）與 0.50（位置項）（`docs/host-parity-runtime-2026-10-08.md` §5.2）。**180 只用來重播 0919 舊 HOST**：v0.5 依 0919 exe 逐 tick 實測把分母改成 180（`docs/host-scoring-reverse.md` A/B），那是舊 build 的行為；現在只留常數 `ANGLE_NORM_DENOM_DEG_HOST_0919 = 180.0`，由 `tests/test_host_parity.py` 重播三份舊 HOST CSV（09-19 一份、09-25 兩份）時明確傳入；該測試是抽樣比對，門檻 1e-4。09-19 那份全 18,002 tick 的最大絕對誤差是 1.04e-05（`docs/host-scoring-reverse.md` A/B 的量測表）。`arena/geometry.py` 分成 `attack_advantage_term(TA,DF)` 與 `position_advantage_term(AA,DF)`，`position_advantage(ta,aa,df)` 回傳 `(attack_term, position_term)` 兩者的 tuple（供逐 tick 對答案；只要總和用 `sum(...)`）。兩項在 HOST CSV 的對應欄：舊 HOST 是 `*_Score_AttackAdvantage`／`*_Score_PositionAdvantage`（當格值）；新版 HOST 改在 `score_attack_advantage_frame`／`score_position_advantage_frame`，原本那兩欄變成累計值（報告 §5.2） |
| R18 | TA／AA 定義 | TA＝本機機頭指向與敵機位置的 3D 夾角；AA＝本機位置與敵機機尾的 3D 夾角 | p.9 | 機頭指向用機體 x 軸（由 φθψ 求）；「敵機機尾」預設用**敵機姿態**的機體 x 軸反向：`ArenaConfig.aa_reference="attitude"`（v0.3 起預設；Q8 已答：主辦評分用敵機姿態軸），`"velocity"`（敵機速度向量反向）保留可切換；兩者在有攻角或側滑時不同。10/08 新版 HOST 實測 AA 用的是對手姿態：位置項用姿態算最大誤差 2.7e-5，改用速度向量誤差變成 0.031／0.048（`docs/host-parity-runtime-2026-10-08.md` §5.2）。參賽端只拿得到敵機速度向量，agent 只能用速度估（Q8） **Q32（別隊提問、使用者 10-15 轉貼、答覆未附日期）**：TA 的機頭指向用本機姿態軸（機體 X 軸），不是速度向量；arena 一致（`arena/geometry.py:56-65`）。詳見檔尾 Q32 第 5 題。 |
| R19 | 距離因子 DF | <150 m→0.1；150–500→1.2；500–1500→1.0；1500–3000→0.5；>3000→0.1 | p.9 表 4（圖片，已目視抽出） | 邊界值歸屬（=150 算哪邊）Q9，預設左閉右開；**v0.5 修正**：DF 是公尺表，門檻依賴 NED 距離的精確度——`arena/sim.py` `DualSim.aircraft_state()` 原本用「回合開始那一刻 A 的經緯度」當固定原點算全程 NED，主機實際做法是**每 tick 用 A 當下的經緯度**重新當原點（兩機同一 tick 共用同一個瞬時原點）；固定原點若離場地夠遠會讓 `cos(origin_lat)` 系統性偏差，實測「250 km 外固定原點」讓 1500/3000 m 邊界偏成 ~1522/3033 m，改成逐 tick 本地原點後距離誤差降到浮點精度等級。對 arena 自己內部對戰通常無感（兩機出生點彼此很近），但要跟外部 telemetry 對答案（`tests/test_host_parity.py`）或講究邊界精確度時必須是逐 tick 重算 |
| R20 | 步頻 | 主辦方 60 Hz（`Setting.txt:16 RUN_FPS: 60`；官方環境 `jsbsimFdm.py:63-64` `set_dt(1/60)`） | udp-selftest.md | `sim_hz=60`；agent 每 tick 收 obs、回 action（比賽即如此） |
| R21 | 回合間可調 AI | 回合切換 3 分鐘內可換演算法 | p.10 四、8 | 對 arena 無影響，記著就好 |
| R22 | 分數權重 preset（v0.5 新增） | 見 R16（公告參考值 `W_time=2000, W_G=1000, W_pos=10`） | `docs/host-scoring-reverse.md` F#3/G | 對一場真實主機對戰（`runs/official-host/2026-09-19-1640/host_record.csv`）逐 tick 最小平方擬合，殘差 ~3e-11，得出 `W_time=10000, W_G=100, W_pos=1`，與公告參考值差 5–10 倍。`ArenaConfig.score_preset: Literal["host_exe_0919","announced_ref","official_1003"]`，**預設 `"official_1003"`**（10/03 公告值 `W_time=10000, W_G=100, W_pos=1`，與 `host_exe_0919` 的擬合值數值相同；`W_base=30000` 由 `ArenaConfig.w_base` 另設；主辦 2026-10-06 確認新版 HOST 照此組計算，Q24。v0.5 當時的預設是 `"host_exe_0919"`＝擬合值，取代舊預設的公告參考值）；`"announced_ref"` 保留公告參考值供對照；CLI `--score-preset` 可切換；`w_base` 未被 preset 影響（這局沒有擊殺事件，觀測不到）。`Referee.SideScore` 另外分開累計 `attack_adv_sum`（ΣAttackAdvantage_t）與 `position_adv_sum`（ΣPositionAdvantage_t），`sum_p_raw == attack_adv_sum + position_adv_sum` |

> **R20 補充（實作細節，非公告條文，2026-09-19 bfm-v0 驗收 R2 修正）**：`run_match`（`arena/match.py`）批次跑 N 回合時，每回合的種子原本用 `base_seed = seed + i`，導致 `--seed 1 --rounds 5` 產生的 5 局與 `--seed 0 --rounds ≥6` 的第 2–6 局位元組相同（線性位移下，不同頂層 seed 只是把同一組回合序列往後平移）。已改為 `np.random.SeedSequence(seed).spawn(n_rounds)` 每回合各取一個獨立 child、再用 `generate_state(1)[0]` 轉成一般整數 seed，使不同頂層 seed（0/1/2/…）與不同回合索引的組合互不重疊；同一 seed 重跑仍決定性相同（T8／D1 不受影響），但新舊 seeding 下同一 `(seed, i)` 不再對應同一局。細節見 `docs/bfm-v0-progress.md` F1。

## 3. 架構

```
arena/
  config.py      ArenaConfig（上表所有可設定值＋權重＋seed）
  sim.py         DualSim：兩個官方 Fdm（import AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.Fdm，不改它）
                 → step(a1, a2) 各推進 1/60 s；提供 icd_obs(side) 產出 26 個 double（表 1 順序與單位）
  geometry.py    TA、AA、距離、鼻軸夾角（純函式，可單獨測）
  referee.py     Referee.update(state1, state2, dt) → 累積 T_att／T_G／ΣP、判 kill／crash／collision／timeout
                 → RoundResult（winner, reason, per-side {T_att, T_G, sumP, S_adv, S_kill, S}）
  agents/base.py Agent 介面（§4）
  agents/straight.py       直飛保持高度（＝官方訓練環境的敵機行為）
  agents/official_sac.py   包官方 player1_Loadmodel 的 get_state＋SAC 權重（只 import，不改）
  agents/udp_bridge.py     以主辦方協定（mock_host 那套）把外部程式接進來，讓 player1_Loadmodel.py 原封不動參賽
  match.py       run_round(cfg, agent1, agent2, seed) / run_match(n_rounds, ...) → 批次統計
  logging.py     每 tick CSV（雙機 26 欄＋action＋TA/AA/DF/P_t/T_att/T_G）、Tacview .acmi、回合 JSON
  cli.py         python -m arena --a official_sac --b straight --rounds 20 --seed 0 --out runs/xxx
tests/           §6 的驗收測試（pytest）
```

裁判是**純函式**（吃兩機狀態＋dt，不碰 JSBSim），所以之後 RL reward 可直接 import `referee` 的累加器，保證訓練目標＝比賽計分。

## 4. Agent 介面

```python
class Agent:
    def reset(self, side: int, init: InitInfo) -> None: ...
    def act(self, obs: np.ndarray) -> np.ndarray:
        """obs: shape (26,), float64, 表 1 順序與單位（呎、fps、deg、rad/s、G）。
        回傳 (aileron, elevator, rudder, throttle)，範圍同表 2（前三 -1~1，油門 0~1）。"""
```

- obs 用 float64（比賽端自己轉 float32 是 `player1_Loadmodel.py` 的事，arena 不替它做；env-analysis §7(K)）。
- action 直接寫進各自 Fdm 的 `fcs/*-cmd-norm`；**不套** player1 的 deadband／超音速 elevator 夾限——那是 agent 自己的事，`OfficialSACAgent` 內部照 player1 的邏輯做，其他 agent 自行決定。
- 每個 agent 只看得到自己的 26 欄（敵機只有 6 欄），跟比賽一樣。

## 5. 輸出

- `runs/<name>/round_<k>.csv`：每 tick 一列。
- `runs/<name>/round_<k>.acmi`：Tacview 2.1 格式（官方 `test.py` 已在寫同格式，照抄欄位）。
- `runs/<name>/summary.json`：每回合 `RoundResult`＋整批 `{win_rate_a, win_rate_b, void, kills, crashes, collisions, mean_S_a, mean_S_b, mean_T_att, mean_T_G, max_G_seen}`。
- CLI 結束時印一張表。

## 6. 驗收測試（實作者要交、verifier 要跑）

| T | 測什麼 | 通過標準 |
|---|--------|----------|
| T1 | `geometry`：把敵機放在本機機頭正前方 1,000 呎 | TA=0°；敵機機尾正對本機（本機在敵機正後方且同向）→ AA=0°；敵機側面 → AA=90° 附近 |
| T2 | 裁判擊殺：用假狀態餵 referee，讓 A 連續在錐內 | 第 180 tick（3.0 s @60 Hz）判 A 勝、reason=kill、`S_kill = 30000 × (1 + (300 − 3.0)/300) = 59,700`（R15 的新公式；`tests/test_referee.py:43` 用 `cfg.w_base` 與 `cfg.round_seconds` 算，舊公式 `1000 + (300 − 3.0)` 已廢） |
| T3 | 累積 vs 連續：錐內 2 s → 出錐 1 s → 錐內 1 s | 預設（累積）判 kill；`kill_requires_continuous=True` 時不判 |
| T4 | 墜毀：A 高度降到 49 m | B 勝、reason=crash |
| T5 | 相撞：距離 14 m | reason=collision，優勢分高者勝 |
| T6 | 時間到：Straight vs Straight | 300 s 結束、reason=timeout、無 NaN、兩邊 T_att=0 |
| T7 | DF 表：距離 100／300／1000／2000／5000 m | 0.1／1.2／1.0／0.5／0.1 |
| T8 | 決定性：同 seed 跑兩次 official_sac vs straight | 兩份 CSV `sha256` 相同 |
| T9 | 官方 baseline 初戰：official_sac vs straight ×10 回合（3,000 呎、`diverging`） | 跑完不炸；回報勝率、擊殺數、平均 T_G（**這就是「官方權重會不會 9G 自爆」的答案**） |
| T10 | UDP 橋：`UDPBridgeAgent` 接原封不動的 `player1_Loadmodel.py` 對 straight 打 1 回合 | 握手到 state 2、收發 1:1、回合正常結束 |
| T11 | 只讀承諾：`official/` 與 `AirCombat_Train_Test/*.py` sha256 不變 | 全同 |
| T12（v0.5 新增） | 主機對答案：`tests/test_host_parity.py` 重放 `runs/official-host/2026-09-19-1640/host_record.csv`（若檔案不存在則 skip） | 每 20 tick＋所有 44 個 HP 掉血 tick：`arena.geometry`（改完後）算出的 AttackAdvantage/PositionAdvantage 與 CSV 欄位誤差 <1e-4；攻擊錐旗標與「HP 本 tick 有下降」完全一致（44 中 44、其餘全不中）；`score_preset="host_exe_0919"` 權重重算的 FinalAdvantage 逐 tick 增量與 CSV 差 <1e-6 |

## 7. 開放問題（寫信／LINE 群問主辦，回答前用預設值）

> **2026-09-19 主辦於 LINE 群逐題回覆（使用者轉貼）**，逐題標「已答」；spec 預設值全部定案，只剩 Q5 措辭需再確認、Q10 權重 ~10/03 前公告。**2026-10-06 又答四題（Q23–Q26）**：ΣP_t 純逐格加總、新版 HOST 的權重與 S_kill 公式、回合中異常須先經裁判獲准才可手動重啟、重連後須自動送 state=2。**2026-10-10 又答 Q29**：10/08 釋出的 HOST 是測試版，還沒加入 state 限制；正式比賽版只接受 `player_state = 2` 的 CMD，與 Q26 一致。**使用者 10-12 轉貼 Q30 的答覆（三題，答覆本身的日期不明）**：正式比賽敵機隨機出現在左側或右側；主辦說固定初始位置是為了方便分析（10/08 測試版實測是左側）。主辦方自用的 HOST 因即時繪圖、回放、評分等需求，和公告版功能不完全相同，但核心功能一樣，有更新會再次公告。主辦說目前的毀機條件只有 50 m 與兩機碰撞，姿態與速度沒有任何限制。**使用者 10-14 轉貼 Q31 的答覆（追問 Q30 的三題，答覆本身的日期不明）**：正式比賽的開局條件和 10/08 公告版 Host 完全相同，敵機分到右側時只是從我機正左方改到正右方的鏡像，高度、速度等不變；15 m 是含高度差的三維直線距離；任一 step 兩機距離第一次小於 15 m，就判雙方相撞，回合立即終止、進入結算。**使用者 10-15 轉貼 Q32 的答覆（別隊提問十題，答覆本身的日期未附）**：T_att、T_G、ΣP_t 從 START 後第一幀累積；無人擊殺時只比 S_adv，有人擊殺則擊殺方直接贏；同幀優先序是碰撞 > 墜毀 > 擊殺 > 時間到（arena 修正前是墜毀先於相撞，使用者 10-15 決定修正，修正 commit 待補）；TA 用本機姿態軸；邊界值包含在內、距離一律三維；初始並排無前後錯開；W_base 30000、W_time 10000、W_G 100、W_pos 1 是最終值、不再調整；自寫連線程式可以。詳見檔尾 Q32。**使用者 10-19 轉貼 Q33 的答覆（三題，答覆日期不明）**：P1／P2 每場比賽抽一次、回合間不換；遮罩 255.255.255.0、不需設 gateway；比賽當天 IP 與 port 必須與範例連線程式相同（P1：我方 192.168.1.3、收 8199、送 192.168.1.1:8099；P2：我方 192.168.1.4、收 8201、送 192.168.1.1:8101）。詳見檔尾 Q33。

- Q1 攻擊錐「2 度」是全錐角（±1°）還是半角（±2°）？ → **已答：全錐角 ±1°**。`cone_half_angle_deg=1.0` 定案。
- Q2 3 秒是累積還是連續？出錐後歸零嗎？ → **已答：累積滿 3 秒，出錐不歸零**。`kill_requires_continuous=False` 定案。
- Q3 超過 9G 是只扣分（公告）還是直接判負（系辦信件）？ → **已答：T_G 只是扣分項不判負，超過 9G 持續累積扣分**。`g_limit_mode="penalty"` 定案；系辦信件的「判負」是誤傳。
- Q4 初始雙機是否同高度？ → **已答（LINE 2026-09-17 14:25 主辦管理員）：同高度**，「兩機之初始相對高度、相對速度、相對航向條件皆相同」。`init_same_altitude=True` 定案。
- Q5 初始航向為何（對頭／並列／背離）？圖 3 看起來是背離。 → **已答（同上）：「系統隨機決定一主航向後兩機航向互差 180 度（平行反向）」「採用相向通過（Beam/Passing）」；距離 3,000/6,000/9,000 呎是三維斜距（同高度故＝水平距離）**。實作為 `init_geometry="beam_passing"`（v0.2 預設；主航向隨機 `init_random_main_heading=True`，B 在 A 正側方、航向相反，雙方起始 TA=AA=90°）。**殘餘假設**：「Beam/Passing」解讀為 t=0 兩機已正側方（連線 ⟂ 航向）。**09-19 主辦對我們 Q5 的回覆：「兩機同高度，初始航向是 180 度背離」**——「背離」可能指機尾相對、沿連線反向飛離（t=0 彼此在正後方，TA=180°），與 09-17 的「Beam/Passing」（t=0 正側方，TA=90°）不同；已加 `init_geometry="tail_to_tail"` 備援，**09-19 追問已獲主辦確認：「對方在正側方（兩機平行反向、側向錯開 3,000 呎、6,000 呎、9,000 呎）」→ `beam_passing` 定案**，`tail_to_tail` 降為對照用、不再是備援；主辦這句同時再次確認 R2 的三種側向距離（實測主辦 exe 內建測試局是 4,585 ft／1,397.5 m 側方，見 `docs/host-scoring-reverse.md`，比賽用值以公告 3,000/6,000/9,000 為準）。舊預設 `diverging` 保留供對照（`runs/t9`）。
- Q6 有沒有戰場邊界（水平範圍、高度上限）？ → **已答：沒有戰場邊界；只有高度下限 50 m（JSBSim 海平面高），低於即判墜毀輸**。`bounds=None` 定案；墜毀用 `position/h-sl-meters`（`sim.py:184`）與主辦一致。
- Q7 `ΣP_t` 的 tick 是 1/60 s 還是 1 s？直接影響 `W_pos=10` 的量級。 → **已答（第二次確認）：每 1/60 秒累加**。`p_tick_mode="raw_sum"` 定案。 → **已答（LINE 2026-09-18 13:16 主辦管理員 勘誤 p.8）：P_t 是「即時位置優勢指標，用以計算累積位置優勢分 (ΣP_t)」**，原公告的「總平均」是誤植；勘誤圖 `official/errata-0918/p8.png`。公式 Σ 對 tick（60 Hz）求和 → `p_tick_mode="raw_sum"`（v0.2 預設）。量級後果：T9 round 2 raw 1425×10＝14,252 分 vs dt 加權 237 分；平飛尾追 P_t 最大 2.4/tick → 每秒 1,440 分，與 T_att 的 2,000/秒同量級——**優勢分回合裡「黏在敵機後方 150–500 m」與「進錐」幾乎等值**。是否仍為 Σ(t=1..18000) 而非每秒，等主辦回你的第 6 題最終確認。→ **2026-10-06 主辦明確確認（Q23）**：60 Hz 逐格累加時每一項「沒有」乘 1/60 秒，是純逐格加總、不是時間積分；W_pos 直接乘在逐格總和上。`p_tick_mode="raw_sum"` 定案，`dt_weighted` 只留作對照（程式裡沒有任何 CLI 旗標會切到它）。
- Q8 AA 的「敵機機尾」用姿態軸還是速度向量？ → **已答：主辦評分用敵機姿態軸；參賽者只拿到敵機速度向量，須自行推估**。arena 裁判看得到兩機姿態 → **`aa_reference="attitude"` 定案（v0.3 預設）**，裁判與主辦完全一致；agent 端只能用速度向量估（差＝敵機攻角／側滑，通常 2–10°）。
- Q9 距離因子邊界值歸屬。 → **已答：<150 未滿 150；150–500 為 150 以上未滿 500；500–1500、1500–3000 同理；>3000 為 3000 以上**＝左閉右開。`df_boundary="left_closed_right_open"` 定案。
- Q10 主辦方模擬器的 F-16 模型與 `aircraft/f16/*.xml` 是否完全相同？ → **已答：一致**。`aircraft_model_assumed_identical_to_host=True` 定案。（2026-10-05 補：這一題問的是機型 XML；主辦對燃油與起落架的處理不在 XML 裡，新版 HOST 兩者都改了，見 Q21、Q22。）
- Q12（單位，主辦 09-19 於群組另答）：**p.6 攻擊距離 500–3,000 為呎、p.9 表 4 距離因子為公尺，兩處各自照字面（引自不同文獻），參賽者自行換算**。arena 已如此：`attack_min/max_range_ft` 以 `FT2M` 換算後比 NED 距離（`referee.py:184-187`），DF 表直接用公尺（`geometry.py:103-113`）。定案，無需改。
- Q13（他隊 09-21 20:45 問、主辦管理員 22:26 答）：Host 收到 UDP 的 aileron／elevator／rudder／throttle 後，會不會再套 `process_joystick_action()`（deadband／非線性曲線／平滑／每幀變化率限制）？ → **已答：Host 不再處理 action，直接把收到的值當 JSBSim 控制命令；任何 action 處理都必須在傳送前自己做**。arena 早已如此（本檔 §4「action 直接寫進各自 Fdm 的 `fcs/*-cmd-norm`，不套 player1 的 deadband」）＝**裁判端與主機一致，定案，無需改**。對 agent 端的含義：`player1_Loadmodel.py:331-374` 那層只是官方 SAC 自己的搖桿模擬（`OfficialSACAgent` 內部照做），BFM v0/v1 送出的就是 JSBSim 實際吃到的 stick，控制器若要平滑／限變化率要自己加，主機不會替你補。
- Q14（同一則補充，主辦管理員 09-21）：CMD 封包除 4 個控制命令外還要回傳**狀態欄**——參賽者程式內部初始化完成後回傳 `player_state=2` 代表「備便、可隨時開賽」。→ 我們的 `player/player_bfm.py` 早已送第 5 個 float `player_state`（`_update_player_state`：0→收到第一筆有效位置 1→`packet_count>60` 後 2，照 `player1_Loadmodel.py:437-445`），mock host A1/A4、官方 player1 T10、官方 host exe 端對端（§2f）都實測走到 2。**定案，無需改**。已知假設：回合間 host STOP→INIT 時我們靠 OBS 間隔 >2 s 偵測新回合並把 `player_state` 歸 0 重新握手（與重啟一次 player1 的行為相同；官方文件說 STOP 後可直接 INIT 不用重啟 Player1）。**2026-10-06 補（Q26）**：回合開始後 host 只採用 `player_state=2` 的 CMD，state≠2 不採用；斷線後重連方須能自動繼續送 state=2。我方回合中重啟時，前 60 個 CMD 帶 state=1、第 61 個起才是 2（`player_bfm.py:383-388`，約 1 秒），依答覆推論這段期間的指令不會被採用（10-08 的測試版實測照樣採用；正式比賽版不採用，見本條末與 Q29）；`tools/mock_host.py` 只記錄 state、不拒收，所以 `tests/test_player_reconnect.py` 測不到這個空窗。要不要縮短空窗等使用者決定（TASK-STATE 第 6 小節）。**10-08 更新**：新版 HOST 實測回合開始後 state 0／1 也照樣採用（**2026-10-10 主辦答（Q29）**：那一版是測試版，還沒加入限制；正式比賽版只接受 `player_state = 2` 的 CMD，與 Q26 一致）；已實作 `player_bfm.py --resume` 與 `tools/mock_host.py --strict-player-state`，見 Q26、Q28。
- Q15（使用者 09-22 問 7 題、主辦 09-22 全答）：
  - **G 值判定（Q2/3/4 綜合回覆）**：主辦「統一以 Z 軸 G 值的**絕對值**判定，60 Hz 逐幀，只要 `|G| > 9` 即開始累加秒數；超過 +9G 或低於 −9G 皆計入；**不另設負過載門檻（無 −3G 這類限制）**，最終依累積秒數扣分」。→ arena 完全一致：`referee.py:195-200` 用 `abs(state_a.g) > cfg.g_limit` 逐 tick 加 `dt`、`max_g` 也取 abs；`config.py:84-85` `g_limit=9.0`、`g_limit_mode="penalty"`（只扣分不判負＝Q3 已答）。安全層 `safety.py:113-127` 的 `abs(nz) > g_soft` 與 `pull_cmd * nz > 0` 判斷本來就對推桿負 G 對稱生效。**定案，無需改**（主辦未回答我們問的「判定變數與正負號」細節，但既然取絕對值，正負號慣例對 T_G 不再有影響）。
  - **擊殺判定（Q5）**：範例程式的 `target_attack_frames=300` 是前期測試殘留、`accumulated_attack_frames` 確實沒有實作累加與門檻，主辦要求「**依正式公告規則（3 秒／180 幀）自行完善**」。→ arena 早已照公告：`config.py:73-74` `kill_seconds=3.0`、`kill_requires_continuous=False`（Q2 已答的累積制）。**定案，無需改**。
  - **Rudder（Q6）**：鎖 0 只是為了加快訓練收斂，**不是規則限制；團隊要用可直接解鎖回 −1~+1**。→ **這是可行動項，不是確認**：`bfm_v0.py:418,511` 目前一律送 `rudder=0.0`，BFM v1 可評估用方向舵做小角度修正（現有瓶頸是進帶後 TA 收不進 5°）與協調轉彎。
  - **Mach>0.8 升降舵夾限（Q7）**：主辦說那是範例程式早期的防失速保護、**不強制**，並明確重申「比賽當天 HOST 端不會對參賽者送來的 action 做任何額外限制、干預或保護」，只要輸出落在 aileron／elevator／rudder −1~+1、throttle 0~1 即可。→ 與 Q13 一致；BFM 本來就不套這個夾限（`bfm_v0.py`／`safety.py` 全檔無 mach 相關邏輯），G 防護走 `nz` 回授。**定案，無需改**。
  - **權重（Q1）**：仍在測試最佳化，正式賽前會調整，定案即發公告，時程維持先前回覆。→ 10/03 保險絲照舊（§3）。
- Q16（09-24 LINE 問答，使用者轉貼）：比賽當天主辦用的模擬系統，飛行動態與模擬設定與公告提供的「比賽用主辦方連線程式」**完全一致**；之後若有修改會提前正式公告。→ arena 以官方 host exe 為對拍標準（`tests/test_host_parity.py`、`score_preset=host_exe_0919` 預設）的方向正確；權重仍以 10/03 公告為準（Q15 權重條），公告若改 exe 設定就重跑 host 端對端＋parity。**2026-10-06 補**：主辦確認新版 HOST 依 10/03 公告的權重與 S_kill 公式計算（Q24）。 **2026-10-09 註**：預設 preset 現為 `official_1003`；`host_exe_0919` 僅留給重放 0919 舊 HOST 資料。
- Q17（2026-10-02 LINE，使用者代問、主辦答，使用者轉貼）：比賽當天能否不跑 `player1_Loadmodel.py`，改跑檔名與架構都不同、但收送格式完全照官方規格的自寫程式？ → **已答：可以**，條件是「現場能切換通訊設定、能正常與 Host 連線，並符合公告文件中的連線注意事項」。→ `player/player_bfm.py` 可以直接當比賽程式用：IP／Port 由 `--host-ip`／`--send-port`／`--recv-port` 現場輸入，連線注意事項的檢查照 `docs/finals-day-sop.md` 做。
- Q18（2026-10-02 LINE，使用者問、主辦答，使用者轉貼）：(a) 空中相撞——使用者回報公告版 Host 實測兩機接近到約 4.5 m，回合沒有結束 → **已答：正式比賽會判相撞（兩機距離 <15 m），由作戰優勢分高者勝；近期會發佈新版 host 測試程式，也會判相撞，並可查詢優勢分數據**。「首次 <15 m 當下立即結束、以當下累計優勢分判勝」這一子題主辦沒有逐字回答，arena 目前是當 tick 立即結束＋`_tiebreak()`（`arena/referee.py:228-230`、`collision_dist_m=15.0`），等新版 host 出來再對拍確認。舊 host exe（0919 build）沒有相撞判定，這是與 arena 唯一已知的終止條件差異，新 exe 出來後應該就一致了。(b) 賽制 → **已答：目前預計採淘汰賽、以回合決定勝負、不算勝率；每次對戰主要依作戰優勢分及有無擊殺／毀機判定勝負**。若決賽改為循環賽會另外公告；屆時勝率相同時，以**各場含擊殺分的總分 S**排名（不是只看 S_advantage）。
- Q19（2026-10-04 LINE，他隊問、主辦答，使用者轉貼）：公開版 Host 與訓練環境 `envs/jsbsimEnv` 的兩項差異 → **已答：(1) 燃油在正式比賽全程保持全滿**（等同 `propulsion/refuel = 1`，arena 用官方 `jsbsimFdm.py:90` 本來就有設，一致——**此判斷已被 Q21 更正**：新版 HOST 改成每個 step 直接鎖滿油）；**(2) 正式比賽兩機的初始校正空速固定為 340 kts**。⚠️ **arena 目前跟正式比賽不一致**（主對話 10-04 實查）：官方 `jsbsimFdm.py:67` 是在設定位置和高度之前先設 `ic/vc-kts`，所以 arena 開局時 vt 固定在 477.3 ft/s（145 m/s），vc 只有 220–228 kts（`runs/regress-official_1003-2026-10-03/*/round_*.csv` 第 0 列）；公開版 Host 開局 obs[12] vc＝573.7 ft/s＝340 kts、vt 713.7 ft/s（217 m/s，15,657 ft；`runs/official-host/2026-09-29-v1base0929b/player_bfm_20260929-152952.csv` 第 1 列）。也就是 arena 的開局真空速比正式比賽慢約 33%，到目前為止所有 arena 評估（包含 0929b 的 55 殺）都是在偏低的開局能量下跑的。待修，修完要重跑基準。（**已修**：commit `54af0da`「Arena CAS-340 start」，`ArenaConfig.init_speed_mode="host_cas"` 為預設，`"legacy_fdm"` 可重現舊行為；此註記 2026-10-05 補上。）
- Q20（2026-10-04 LINE，參賽者問、主辦答，使用者轉貼）：位置優勢指標的角度正規化，最終會用 90 度還是 180 度？（提問附註：官方 Host 實測是 180，09/18 PDF 寫 90。）→ **已答：最終採「90 度」，10/5（一）發佈新 HOST 時一併更新**。（v0.5 的 R17 曾依 0919 exe 逐 tick 實測改成 180；10-09 已把 R17 改回 90，180 只留給重播 0919 舊 HOST。）**2026-10-04 使用者裁決：定案 90**，已實作：`ArenaConfig.angle_norm_denom_deg=90.0`（預設），`arena/geometry.py` 的 `ANGLE_NORM_DENOM_DEG=90`；`tests/test_host_parity.py` 重放 0919 exe 的 CSV 時明確傳 `ANGLE_NORM_DENOM_DEG_HOST_0919=180`。**10-08 新版 HOST 實測確認是 90**（新版實際在 10/08 釋出）：20 份 Record CSV（r01–r06、r07 的 12 次、r08、r09）共 18,360 tick、兩機合計 36,720 筆，用 90 時攻擊項最大誤差 1.0e-5、位置項最大誤差 2.7e-5；改用 180，誤差變成 0.05（攻擊項）與 0.50（位置項）（`docs/host-parity-runtime-2026-10-08.md` §5.2）；r10 單獨驗證，90 優於 180 的結論相同（r10 沒有非零的攻擊項，`runs/host-parity-2026-10-08/r10-overg/scoring_r10.txt`）。同一份對照也確認 AA 用對手姿態（R18）。原本「新 host 出來後要用它的 CSV 對拍一次」已經做完；把這份對照鎖進回歸測試是 Freeze Gate B 的工作，還沒做（TASK-STATE 檔頭「10-09 清晨補記」）。
- Q21（LINE，他隊追問 Q19 (1)、主辦答，使用者 2026-10-05 轉貼；截圖只有時間 15:45–18:05，日期推定為 2026-10-04）：正式比賽的「滿油」是只開 `propulsion/refuel = 1`（JSBSim 依補油速率逐步補），還是每個 simulation step 直接把各油箱設成滿油？ → **已答：只用 `refuel = 1` 時，補油速率與引擎即時耗油之間在每個 60 Hz step 仍有極小的時間差，油量與重心會有微小變化；大會決定 HOST 端改成「每個 step 直接把 `propulsion/tank[x]/contents-lbs` 強制設為滿油」，隨下一版 HOST 釋出**。主辦另發指引：在訓練環境 `AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py` 的 `step()` 裡、每次 `self.fdm.run()` 的前一行加四行，把 `propulsion/tank[0]`～`tank[3]` 的 `contents-lbs` 設為 3486、3486、2991、2991。主辦說明：已用 `refuel = 1` 訓練的模型不必重訓，可在滿油鎖定的環境繼續微調。⚠️ **更正 Q19 (1) 的「一致」**（主對話 10-05 實查）：arena 經 `arena/sim.py:29-37` 直接載入官方 `jsbsimFdm.py`，該檔只有第 90 行的 `refuel = 1`，`step()`（246–248 行）沒有鎖油；`arena/sim.py:424-428` 的 `DualSim.step()` 也沒有。也就是公告當下 arena 與新版 HOST 的燃油處理不同。**當時的待做（已於 10-05 完成，見本條末段）**：在 arena 端讓兩機每個 step 鎖滿油（`arena/sim.py` 檔頭訂了官方檔不修改、不複製，所以預計在 `DualSim.step()` 呼叫 `Fdm.step()` 之前設這四個屬性），量測與現行作法的差異、重跑基準，新版 host 出來後對拍。（**2026-10-05 晚已量測並實作，未 commit**：差異不小——f16 模型開局只有 3,000 lb（油箱 1500／1500／0／0），`refuel = 1` 補油（淨補油率起始約 98 lb/s、之後降到約 83 lb/s），約 110–120 秒（看油門）才滿到 12,954 lb，全機重量從 20,630 lb 爬到 30,584 lb；鎖油後第 1 步起就是 30,584 lb。實作為 `ArenaConfig.fuel_mode="host_full"`（預設；`"legacy_fdm"` 重現舊行為），`arena/sim.py` 的 `DualSim.step()` 在兩機 `Fdm.step()` 之前寫四個油箱，`tests/test_fuel_gear.py`。兩個模式都設 `legacy_fdm` 時與改動前的決定性基準逐位元相同。新版 host 對拍仍待做。量測與影響整理在 `docs/physics-fuel-gear-impact-2026-10-05.md`。）
- Q22（LINE，他隊提問、主辦答，使用者 2026-10-05 轉貼兩則文字＋一張程式截圖；原訊息的日期時間未附）：開局時起落架的狀態 → **已答：這是系統初始設定的遺漏。比賽初始條件都是空中起始（Air Start），起落架應該完全收起；下一次釋出的更新版 HOST 與訓練環境，會統一在系統初始化時強制把起落架設為完全收起**。更新釋出前的指引：在訓練環境 `AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py` 的初始化階段（`reset()` 或 `__init__` 中載入初始條件之後）加五行：`gear/gear-cmd-norm = 0.0`、`gear/gear-pos-norm = 0.0`、`gear/unit[0]/pos-norm = 0`、`gear/unit[1]/pos-norm = 0`、`gear/unit[2]/pos-norm = 0`（截圖把這五行放在 `def reset(self):` 的開頭，行號 263–267；本機那份的 `reset()` 在第 258 行，加上 Q21 的四行後正好是 262，兩者對得上）。主辦第二則說明：起落架收起後阻力大幅降低，同推力下加速與極速都會提高；舊模型直接掛上去，初期可能速度過快、衝過頭、轉彎半徑變大，建議載入舊模型在新環境繼續微調。⚠️ **arena 現況（主對話 10-05 實查，只讀程式、尚未實測）**：`arena/`、`tools/`、`tests/`、`player/` 的 `.py` 裡沒有任何 `gear` 字樣（Grep 0 筆）；官方 `jsbsimFdm.py` 的 `__init__`（第 9–101 行）與 `reset()`（第 258–274 行，只重設 PID 狀態）也沒有設定起落架；arena 每回合在 `DualSim.reset()`（`arena/sim.py:402-411`）重建兩個 `Fdm` 物件。所以 arena 目前的起落架狀態是 JSBSim f16 模型的預設值，**公告當下尚未實測（10-05 實測結果：放下，見本條末段）**。若是放下，到目前為止所有 arena 評估與增益掃描都是在起落架放下的阻力下跑的（與 Q19 (2) 開局速度偏低是同一類問題；Q19 (2) 已在 commit `54af0da` 修好，`ArenaConfig.init_speed_mode="host_cas"` 為預設，舊行為是 `"legacy_fdm"`——起落架與鎖油預計照同樣的作法做成有預設值的設定欄位）。**當時的待做（已於 10-05 完成，見本條末段）**：(1) 實測 arena 開局的起落架屬性值，以及照主辦作法設這五個屬性後的變化（設一次是否就維持收起、後續 tick 會不會被模型裡的起落架作動元件改回去）；(2) 在 arena 端每回合開局收起起落架（同 Q21，不改官方檔）；(3) 量測對速度與轉彎的影響、重跑基準；(4) 新版 host 出來後對拍。排在 shadow 收尾交付之後，與 Q21 鎖油一起做。（**2026-10-05 晚已實測並實作，未 commit**：(a) 實測確認 arena 開局起落架是**放下**的（`gear/gear-cmd-norm`＝`gear/gear-pos-norm`＝1），整回合不變；340 kts 開局時起落架阻力 3,058 lb、總阻力 5,482 lb，約 56%。模型裡 `CDgear = qbar × Sw × gear-pos-norm × 0.027`，前緣襟翼排程也看 `gear-pos-norm`（收起時攻角 >15° 襟翼到 25°，放下時只到 15°）。(b) 照主辦的五行寫一次，`gear-pos-norm` 立刻變 0，之後 100 秒一直是 0，`CDgear`＝0。(c) 實作為 `ArenaConfig.gear_mode="host_up"`（預設；`"legacy_fdm"` 重現舊行為），`DualSim.reset()` 建完兩個 `Fdm` 後各寫這五個屬性。(d) ⚠️ 官方訓練環境的坑：`envs/jsbsimEnv/jsbsimEnv.py` 的 `reset()` 在第 202 行對舊的 `fdm2`（上一回合的；第一次呼叫時是 `__init__` 建的那個）呼叫 `reset()`，之後第 237、252 行才新建兩個 `Fdm`，`fdm1.reset()` 從未被呼叫——照截圖把五行加在 `JsbsimFdm.reset()` 裡，在官方訓練環境不會作用到實際飛的那兩架；放在 `__init__` 的 `run_ic()` 之後才有效。arena 不走 `jsbsimEnv.py`，不受影響。新版 host 對拍仍待做。量測與影響整理在 `docs/physics-fuel-gear-impact-2026-10-05.md`。）
- Q23（LINE，使用者提問、主辦 2026-10-06 回覆，使用者 10-06 轉貼；原訊息的日期時間未附）：ΣP_t 每 1/60 秒累加時，每一項有沒有乘上 1/60 秒（也就是對時間積分）？圖上的 W_pos = 1 是乘在逐格加總上，還是乘在時間積分上？ → **已答（主辦原文）：「系統在每一幀（60Hz）累加時『沒有』乘上 1/60 秒，它是單純的逐格加總，不是對時間積分。因此，圖上的權重 W_pos 也是直接乘在『逐格加總的總和』上。」** arena 完全一致：`arena/referee.py:189-190` 逐 tick 把 P_t 直接加進 `_sum_p_raw`（沒有 dt），`referee.py:98-99` 用這個總和乘 `w_pos`；`arena/config.py:170` 預設 `p_tick_mode="raw_sum"`，`config.py:184` `sim_hz=60`，`arena/match.py:93-99` 每個 60 Hz 步進呼叫裁判一次（一局 18,000 項）。`dt_weighted` 只是對照用、沒有 CLI 旗標會切到它。**定案，無需改。**（10-06 查核：一位讀取員＋兩位獨立反證員逐行核對，無異議。）
- Q24（同上，10-06）：10/02 公布的權重圖（W_base 30000、W_time 10000、W_G 100、W_pos 1，S_kill = W_base × (1 + (300 − T_kill)/300)），新版 HOST 是否就照這組權重和公式計算作戰優勢分與擊殺分？ → **已答（主辦原文）：「新版 host 程式將根據新公告公式進行計算」。** arena 預設 `score_preset="official_1003"`＝(10000, 100, 1)（`arena/config.py:36,146`）、`w_base=30000`（`config.py:150`）、`referee.py:113-115` 的 S_kill 公式相同，`T_kill` 是裁判自己的模擬時鐘（回合開始為 0，第一個 tick 為 1/60 s；`referee.py:76,165,239`）。**定案，無需改**。原本有兩個無法從文件判定的點。第一點是主辦量 T_kill 的時間原點是否和 arena 相同（差 d 秒會讓 S_kill 差 100·d 分）：**10-09 已用新版 HOST 實測，和 arena 相同**——T_kill＝START 後的步數（含 kill 那一步）÷60，沒有量化，四場 P1 kill 的 S_kill 都與 `30000*(1+(300-n/60)/300)` 逐位元相同（r05 的 n 不是 3 的倍數，單場就排除了「HOST 把 T_kill 量化到 0.05 s」以及 1/30 s 以外的其他步長；1/30 s 由 r01 排除；兩場合起來推出沒有量化，以 HOST 每場用同一種步長為前提；詳見 `docs/host-parity-runtime-2026-10-08.md` §9.3 第 3、4 點）；新版 HOST 把 S_kill 寫在 CSV 的 `Score_Kills` 欄（kill 那一列），不加進 `Score_FinalAdvantage`（`docs/host-parity-runtime-2026-10-08.md` §9）。第二點是權重圖的公布日期：主辦原先預告約 10/03 公布；本題提問稿記載權重圖實際於 10/02 發布，實際發布日期待原始 LINE／公告紀錄核對（使用者 10-06 定案：看到原始時間戳之前不批次統一成任一日期）。
- Q25（同上，10-06）：09/30 回覆說參賽端程式異常時可在該回合結束前自行恢復連線。我們的理解：回合中我方程式當掉時，隊員舉手告知裁判、同時回到筆電重新啟動程式、啟動後立即離開，這樣不違反公告六(8)（比賽開始後不得介入、必須離開操控設備）——理解正確嗎？需要等裁判同意才能動作嗎？ → **已答（主辦原文）：「比賽進行中若參賽者發現自己軟硬體發生異常狀況應立即向裁判提出，經裁判獲准後得以手動重啟，但比賽不得因此暫停」。** 也就是**要先獲准**，不是舉手同時就動手；比賽不暫停，等待期間照樣計分。「啟動後是否要立即離開操控設備」第一次回覆沒有直接回答（公告六(8) 原文在 `official/pdftxt_pypdf/announcement-0918.txt:351-353`）。已改寫 `docs/finals-day-sop.md` §5 與 `docs/player-client.md` 第 3 節，09-30 的「自行重連」在 `docs/line-questions.md` 加了更新註記。已追問並獲答（Q27）：HOST 順利再次收到我方控制命令封包時，隊員應立即離開操控設備。
- Q26（同上，10-06）：斷線後重新連線時，HOST 是否需要再收到 player_state = 2 才採用我們的指令？state = 1 的指令算不算「有效指令」？ → **已答（主辦原文）：「斷線後需再次連線的重連方必須能自動繼續發送 state=2 接續比賽，回合開始後 state 不等於 2 則 host 不會接受該命令」。** 對我方的影響（10-06 主對話＋查核員逐行核對 `player/player_bfm.py`）：重啟後的新程序從 0 起算，收到第一筆有效 OBS 就變 1，`packet_count>60` 才變 2（`player_bfm.py:383-388`），所以第 1–60 個 CMD 帶 state=1、第 61 個起才是 2，約 1 秒；開賽閘門在重啟後第 2 筆封包就開、agent 開始出指令，但這些指令在 host 眼裡 state≠2，依本題答覆不會被採用，host 沿用上一筆有效指令（09-30 第 2 點）。官方範例 `player1_Loadmodel.py:436-445` 是同一套邏輯，官方文件（`official/pdftxt_pypdf/2-player-conn.txt:92-95`）也只定義了 0／1／2 的意義，沒有寫「state≠2 不採用」，這是本題第一次講明。`tools/mock_host.py` 只記錄 state、不拒收（`mock_host.py:140-156`），所以 `tests/test_player_reconnect.py` 對這個空窗是空驗。**待使用者決定**（TASK-STATE 第 6 小節）：(a) 要不要把「開賽閘門在 state 仍是 1 時打開（代表飛機已在動＝回合已開始）→ 立刻送 2」做成修正，空窗從約 1 秒縮到約 1/60 秒，正常開局不受影響（INIT 期間飛機靜止、閘門不會開）；(b) 要不要給 mock_host 加一個選用的「回合開始後拒收 state≠2」模式並補測試；(c) 都等新版 HOST 到手、在對照第 (8)(10) 步實測 host 行為後再做。凍結期間先不動程式。**使用者 10-06 定案：選 (c)**——新版到手後先實測 state 0／1／2 握手與回合中重連，再決定是否改成「偵測已開賽後立即送 2」；mock_host 嚴格模式也等 parity 後照真 HOST 行為寫。追問已獲答（Q28）：重新連線狀況中可以直接使用 player_state=2 接續比賽——所以未來的修法不必靠「飛機是否已在動」間接判斷，可以用明確的重連模式（例如 `--resume` 旗標）從第一個 CMD 就送 2；實作仍照使用者定案排在新版 HOST 對照之後。**10-08 新版 HOST 實測**：回合開始後 state 0／1 的指令也照樣採用，沒有新指令就沿用上一筆（`docs/host-parity-runtime-2026-10-08.md` §4），當時與本題文字不一致；使用者 10-08 決定向主辦確認決賽 HOST 照哪一種。**2026-10-10 主辦已答（Q29）**：10/08 那一版是測試版，還沒加入限制；正式比賽版只接受 `player_state = 2` 的 CMD，也就是本題文字的規則，決賽照此執行。程式兩種情況都能跑：`tools/mock_host.py --strict-player-state` 模擬正式比賽版（本題文字），預設模式模擬 10/08 測試版；`player_bfm.py --resume` 讓重啟後第一個 CMD 就送 2（Q28）。
- Q27（LINE 追問，使用者 2026-10-06 提問、主辦同日回覆，使用者轉貼）：若比賽中程式異常，經裁判獲准手動重啟後，隊員是否需要在啟動完成後立即離開操控設備？ → **已答（主辦原文）：「當主辦方HOST程式順利再次收到參賽隊伍的控制命令封包時，隊員應立即離開操控設備。」** 對 SOP 的意義：獲准重啟後只做「執行開機指令」這一步，看到新程式開始送 CMD（新 log 檔出現 `[BOOT]` 與第一筆 `[ROUND]`／`[GATE]` 行）就立刻離開，不留在筆電旁看畫面；「順利收到」以 HOST 端為準，裁判或主辦若說還沒收到才回去處理。已寫進 `docs/finals-day-sop.md` §5 與 `docs/player-client.md` 第 3 節。
- Q28（同上，10-06）：若是在「回合已經開始後」重新連線，重連程式的第一個 CMD 封包是否可以直接送 player_state=2？還是仍需要先經過 state=1 的連線／初始化階段？ → **已答（主辦原文）：「在重新連線狀況中，可以直接使用 player_state = 2 接續比賽。」** 意義：Q26 的約 1 秒空窗可以用明確的重連模式消掉——重啟時帶旗標（例如 `--resume`），第一個 CMD 就送 2，不必經過 state=1，也不必靠「飛機是否已在動」間接判斷；正常開局不帶旗標，行為不變。`tools/mock_host.py` 的嚴格模式屆時可照「回合開始後只接受 state=2、重連第一包可為 2」寫。**使用者 10-06 定案：實作排在新版 HOST 對照之後（第 10 小節第 5 步的必測項做完再改）；凍結期間不動 `player_bfm.py`。** **10-08 已實作**：`player_bfm.py --resume`，只對重啟當下那一回合有效；`tools/mock_host.py --strict-player-state`。在嚴格模式的 mock 下實測重啟：正常重啟有 60 筆被拒，`--resume` 0 筆（`docs/host-parity-runtime-2026-10-08.md` §8）。
- Q29（LINE 追問 Q26，使用者 2026-10-10 轉貼；原訊息的日期時間未附）：提問原文未留存（由使用者在 LINE 發出；`TASK-STATE.md` 第 9 小節只記了 10-08 晚定案要問的兩點：(1) 10/08 新版 HOST 在回合開始後 state 0／1 的指令也照樣採用，這是不是預期行為；(2) 11/07 決賽的 HOST 會維持 10/08 的行為，還是改成回合開始後只接受 state=2）。 → **已答（主辦原文，四行照錄）：「感謝您的提問」「目前測試版程式尚未加入限制，正式比賽版會以`player_state = 2` 的 CMD 才會被接受」「目前可以在新版1008版本的csv的數據中檢查自己的連線程式是否有異常」「若在更新環境或接續訓練上有遇到任何技術問題，歡迎隨時在群組提出與我們討論。」** 對我方的意義：(1) Q26 文字和 10/08 實測的落差有答案了：10/08 釋出的 HOST 是測試版，還沒加入限制，所以 state 0／1 也照樣採用（`docs/host-parity-runtime-2026-10-08.md` §4）；正式比賽版只接受 `player_state = 2` 的 CMD。這次回覆沒有重提「回合開始後」，和 Q26 合讀，就是回合開始後 state≠2 的 CMD 不採用。決賽照 Q26 的規則準備，不能依賴測試版「state≠2 也採用」的行為。(2) 正常開局不受影響：0→1→2 握手在 START 前就走完；10-09 用正式 player 路徑在測試版上飛的四回合，HOST CSV 的 `player1_state` 全部是 2（同檔 §9.3 第 9 點）。(3) 回合中獲准重啟一定要加 `--resume`（Q28），第一個 CMD 就送 2。不加的話，重啟後前 60 個 CMD（約 1 秒）帶 state=1，正式比賽版不會採用；10-08 r06 在測試版上重啟 player_bfm 兩次（當時還沒有 `--resume`），兩次都是前 60 個 CMD 帶 state=1（同檔 §4 第 3 列；`runs/host-parity-2026-10-08/r06-reconnect/states_timeline.txt`）。(4) `tools/mock_host.py --strict-player-state` 模擬的是正式比賽版的規則；不加旗標的預設模式模擬的是 10/08 測試版。(5) 主辦建議用 1008 版的 CSV 自查連線程式。CSV 的 `player1_state` 記的是 HOST 那個 tick 收到的 CMD 帶的 state；那個 tick 沒收到新 CMD 時記 0，指令沿用上一包（同檔 §4 第 1、5 列）。所以回合中出現 0，不一定是我方送了 0。
- Q30（LINE，使用者提問、主辦答，使用者 2026-10-12 轉貼；原訊息的日期時間未附）：三題一起問、一起答。
  - **提問原文（照錄，四行）**：

    ```text
    您好，想再請教三點，謝謝：
    1. 正式比賽的起始位置，敵機是固定在我機的左側、固定在右側，還是每回合隨機？10/08 公告第 6 頁圖 3 畫的是敵機在右後方，但我們用 10/08 版 Host 測試的 13 局，敵機都在 P1 的左側。請問以哪一個為準？
    2. 比賽當天使用的 Host，是否就是 10/08 公告附的版本（JSB_host_GUI_publish.exe 與 Setting.txt）？10/25 前還會更新嗎？如有更新，會先公告嗎？
    3. 「失控」除了高度低於 50 公尺之外，還有其他判定條件嗎？例如攻角過大、姿態翻轉或速度過低。
    ```

  - **主辦原文（照錄，五行）**：

    ```text
    感謝您的提問
    1. 為了方便參賽者可以分析不同模型完成後的優劣，因此有固定初始位置方便觀察以及分析飛行軌跡，實際比賽時會隨機出現左側或是右側
    2. 主辦方的host因為有即時繪圖、回放、評分等需求，因此與公告版的功能不完全相同，但核心功能是一樣的，若後續有更新會再次公告
    3.目前除了50米毀機條件以外還有兩機碰撞限制，除此之外並沒有針對姿態與速度等進行任何限制
    若在更新環境或接續訓練上有遇到任何技術問題，歡迎隨時在群組提出與我們討論。
    ```

  - **(1) 起始位置的左右** → **已答：實際比賽時，敵機會隨機出現在左側或右側。固定初始位置是為了方便參賽者分析不同模型的優劣、觀察與分析飛行軌跡（依提問脈絡，指的是 10/08 公告版 Host）。**
    - 主辦沒有直接回答的部分：
      - 公告 p.6 圖 3 的「右後方」，主辦沒有評論。R5 原本就記「p.6 圖 3 只示意」（`docs/arena-spec.md:26`）。
      - 右側時 P2 怎麼放，主辦沒有說明。最自然的讀法是左側的鏡像：`CalculateCoordinates(lon1, lat1, (psi+90)%360, d×0.3048)`，航向 (psi+180)%360。這是**假設**，沒有任何 HOST 證據。10-09 開環量測的 R-V-H arm 用的就是這個式子（`runs/opening-parity-2026-10-09/measure_opening.py:141-142`）。
      - 怎麼抽也沒有說明：每回合獨立抽，或是在一場 BO3 裡平衡，都不知道。09-30 主辦說距離是「每回合開始前隨機抽選」（`docs/line-questions.md:42`）；左右是不是也這樣抽，沒說。
      - 「固定初始位置」可能也包含 P1 每次相同的初始經緯度（`docs/host-parity-runtime-2026-10-08.md:137`）。正式比賽這一點會不會跟著改，主辦沒說（推論）。
    - 對我方的意義：
      1. 10/08 測試版固定左側（實測）。10/08 的 23 次 INIT，P2 相對 P1 航向的方位全部在 −90.1°～−90.6°（`runs/host-parity-2026-10-08/geometry_table.txt:2-24`）。加上 10/09 的 4 回合，27 個 INIT 封包都逐位元符合 (psi+270)%360 的左側公式（`runs/opening-parity-2026-10-09/step0/p2_placement_table.txt:284-285`）。
      2. 9 月的舊版 HOST 也是左側（計算）。repo 裡 9 月舊版 HOST 的 Record CSV 共 5 個 session（09-25 03:22 那個 session 有兩份 sha256 相同的 CSV，都是 `a7183340…`，只算一次）。用每份第一列（time=0.033 s）的兩機經緯度與 P1 航向算 P2 的相對方位，全部在左側：
         - 09-19：−90.55°（`runs/official-host/2026-09-19-1640/host_record.csv:2`）；
         - 09-25：−90.67°（`runs/official-host/2026-09-25-0322/host_record.csv:2`）；
         - 筆電 09-25：−90.38°（`runs/official-host/laptop-2026-09-25-1150/host_record.csv:2`）；
         - 09-26：−90.50°（`runs/official-host/2026-09-26-v1base/飛行競賽Host端Record_20260926_0420.csv:2`）；
         - 09-29：−90.30°（`runs/official-host/2026-09-29-v1base0929b/飛行競賽Host端Record_20260929_1534.csv:2`，這份沒進 git，`.gitignore:20`）。
         - 算法：WGS-84 子午圈與卯酉圈半徑的局部平面；改用半徑 6378137 m 的球面平面近似，是 −90.15°～−90.77°。
      3. 所以 repo 裡所有 HOST 的開局紀錄（10/08 版 27 個 INIT 封包、9 月舊版 5 個 session）都是左側，沒有右側（實測與計算）。
      4. 圖 3 的讀法（推論，看圖）：藍機箭頭朝左上，紅機箭頭朝右下，紅機在藍機的右上方，兩機互見對方在右後方。出處是 `official/ai-pilot-extracted/AI空戰飛行競賽公告文件_0918.pdf` 第 7 頁，頁腳標示第 6 頁、共 13 頁；2026-10-12 把這一頁渲染成圖重看過（pdftoppm，圖檔在 scratchpad，沒有進 repo）。10/08 版的內嵌圖片和 0918 版逐位元組相同（`docs/package-diff-2026-10-08.md:78`）。圖上沒有標哪架是我機，也沒有指北。
      5. 主辦 09-19 附的 Tacview 截圖（`docs/line-questions.md:33`）是紅機在左、機頭朝上，藍機在右、機頭朝下。若是由上往下看，兩機互見對方在右側（推論，視角未知）。
      6. arena 的兩種開局各固定一側（讀碼）。預設 `beam_passing` 把 B 放在 A 右側正橫，方位 (main+90)%360（`arena/sim.py:461-466`）。`opening_preset="host_1008"` 把 P2 放在 P1 左側正橫，方位 (psi+270)%360（`arena/sim.py:402`）。
      7. 對外評估用的正橫開局，arena 沒有換邊的設定（讀碼）。`opening_preset` 只有 `"arena"` 與 `"host_1008"` 兩個值（`arena/config.py:219`）；`host_1008` 只接受 `beam_passing` 加上 HOST 的油量、起落架、速度與同高設定（`arena/config.py:222-236`）。`ArenaConfig` 也沒有指定初始經緯度或方位的欄位。RL 訓練用的 `offensive`／`defensive`（`arena/config.py:12-14`）不算在內：它們用拒絕抽樣把對手放在本機機頭前或機尾後 ±30° 內（`arena/sim.py:236-244`、`:298-301`），航向差在 ±20° 內（`:272`），對手可能偏左，但不是兩機航向相反的正橫開局。本機 `runs/` 有記錄幾何的 summary.json 裡也沒有這兩個值（推論，由 Grep 推得）：`geometry` 欄共 159 份，155 份是 null（也就是預設 `beam_passing`），4 份有值（1 份 `beam_passing`、3 份 `head_on`）；另有 4 份用 `init_geometry` 欄，值都是 `beam_passing`；其餘的 summary.json 沒有記錄幾何。
      8. 換座位換不到另一側（推論，幾何）。兩機航向相反的正橫開局，P2 在 P1 左側時，P1 也在 P2 左側（`docs/opening-parity-2026-10-09.md:225`）。所以同一回合兩隊面對的是同一側；參賽者 1 或 2 的角色由抽籤決定（`official/pdftxt_pypdf/announcement-0918.txt:250`），抽到哪一邊都一樣。
      9. 現有評估各只涵蓋一側：
         - arena 的評估裡，受測方（A 座）的開局是右側或軸線上，沒有左側（讀碼）。`tools/eval_gate.py` 不帶 `--geometry` 時用 `ArenaConfig` 的預設 `beam_passing`（`tools/eval_gate.py:172-176`），`tools/regress.py:102`、`:113` 只用預設；`beam_passing` 把 B 放在 A 右側正橫。09-26～09-29 另有用 `--geometry` 跑的組：head_on、tail_to_tail 在軸線上（`arena/sim.py:452-454`、`:467-474`），abeam_neutral、diverging 的 B 在 A 右側（`arena/sim.py:455-460`）。例：`runs/eg-gloop1-headon-2026-09-28/summary.json:18` 記 `"geometry": "head_on"`；`runs/pool-rob-diverging-2026-09-29.txt:3-4` 合併的兩個 run 資料夾名稱帶 diverging，`docs/diagnosis-0929b-tracking.md:19` 也記 `eg-rob-{geom}` 這幾組是 abeam_neutral／diverging／tail_to_tail 幾何（run 資料夾不在本機，原始設定沒查到，所以仍標推論）。
         - 自打（self）時坐 B 座的也是同一個控制器；B 座的安全項計入 gate，kill 只算 A 座（`tools/eval_gate.py:191-200`）。照幾何，abeam_neutral 與 diverging 的 B 座會看到對手在左側（同向平行；左後方），其他三種幾何的 B 座和 A 座一樣是右側或軸線上（讀碼推論，`arena/sim.py:452-474`）。但 09-29 的 abeam_neutral、diverging 組對手只有 `safe_official_sac`（`runs/pool-rob-abeam_neutral-2026-09-29.txt:6`、`runs/pool-rob-diverging-2026-09-29.txt:6`），沒有自打。另有 `eg-gl3-others-s{0,1}` 有自打（對手 straight、self，`docs/diagnosis-0929b-tracking.md:21`）。它的幾何有二手紀錄，是預設 `beam_passing`：`tools/diagnose_tracking_0929b.py:94-100` 的註解寫這幾組是依各 run 的 summary.json `meta.geometry` 為 null 判定的，`runs/diagnosis-0929b-tracking-2026-09-30/manifest.json:33-34` 也記成 `beam_passing`。run 資料夾不在本機，原始 summary.json 沒有重查，所以標推論（二手紀錄）。照 `arena/sim.py:461-466`，`beam_passing` 的 B 座看到的也是右側。HOST 那種兩機航向相反、對手在左側正橫的開局，arena 的五種評估幾何都沒有（讀碼推論）。
         - HOST 語意（以 10/08 版為準）的左側，在 10/08 HOST 上的閉環只有 10/09 的 4 回合：V1_BASE_0929b 對內建 P2，4 場都是 P1 kill（`docs/host-parity-runtime-2026-10-08.md:444-449`）。9 月舊版 HOST 上另有 09-26（V1_BASE_0926）與 09-29（V1_BASE_0929b）各一局端對端（`docs/e2e-official-host.md:272`、`:282`），開局也是左側（第 2 點）。
      10. HOST 語意的右側開局沒有閉環測過（推論：repo 查不到紀錄）。Step 4（閉環對打）沒跑（`docs/opening-parity-2026-10-09.md:8`、`:334`）。arena 裡用 `opening_preset="host_1008"` 的閉環也沒跑過，左右都沒有（推論：由下面讀碼與 Grep 查不到推得）：`tools/` 搜 `host_1008` 是 0 筆；`tests/test_opening_preset_host_1008.py` 沒有 `run_round`／`run_match`；`runs/` 的腳本裡唯一提到 `host_1008` 的是 `runs/opening-preset-2026-10-09/snapshot.py`（只在檔頭說明裡），它跑的是預設 `ArenaConfig()`（`runs/opening-preset-2026-10-09/snapshot.py:25-27`）。開環只有 10-09 的 R-V-H 這一組：固定命令 C1／C2，用的是修正前的 `HostPlant`（`runs/opening-parity-2026-10-09/README.md:51`）。
      11. 開環的數字（實測）。命令 C2 下，R-V-H 和 arena 預設 L0 的兩機距離最大差，10 s 是 13.42 m，60 s 是 15.78 m（`runs/opening-parity-2026-10-09/q3_C2/q3_C2_divergence_table.txt:119`）。換到左側的 L-V-H，10 s 是 13.42 m，60 s 是 737.9 m（同檔 :123）。
         - 推論：開環、不含 agent 時，arena 預設的物理與放置接近 HOST 語意的右側。
         - 但 `InitInfo.speed_kts` 兩邊差 74.4–81.6 kt（`docs/opening-parity-2026-10-09.md:154`），讀這個值的對手，速度目標因此不同：`StraightAgent`（`arena/agents/straight.py:47`）、`TargetAgent`（`arena/agents/targets.py:118`）；10-05 配對矩陣的 18 個對手裡有 11 個是 `TargetAgent`（`runs/physics-fuel-gear-2026-10-05/impact_matrix.py:23-24`）。arena 第 1 個 tick 另有約 0.15 的 g 跳動，HOST 上沒有，會進入讀 g 的回授迴路；原報告判斷只有一個 tick、影響應該小（推論）（`docs/opening-parity-2026-10-09.md:56`、`:247`）。
         - 推論：現有 arena 評估不能直接代表 HOST 語意的右側；閉環沒有驗證。
      12. 左右的受控體反應不是彼此的鏡像。實測：單機打同樣大小的左、右副翼 2 秒，10 s 後「右減左」的側向殘差平均 +25.1 m，坡度殘差 +3.92°（C1；定義在 `docs/opening-parity-2026-10-09.md:202`，數字在 `:208`）；不是地球造成的（同檔 :211-217）。這是單機、開環的量測；原報告把「左右兩種開局不能當成彼此的鏡像」標成推論（同檔 :66）。推論：左側和右側要各自評估。
      13. 控制程式不用為側別改（讀碼推論，只抽查，沒有全檔審過）。部署的 V1_BASE_0929b 沒有依開局側別寫死的邏輯。已知刻意的左右不對稱是 merge_break 的 2 m 死區：剛進入 merge_break 的那個 tick，預測 CPA 橫向距離小於 2 m 就一律向右滾；其餘情況照幾何決定 break 側（`arena/agents/bfm_v1.py:709-719`）。另有一個只在 `break_side_signed` 剛好等於 0 時才分邊的平手規則（`bfm_v1.py:935`、`arena/agents/bfm_v0.py:414` 的 `>= 0.0`），`merge_break_v1=True` 時它的輸出會被 hook 覆寫（`bfm_v1.py:938-942`）。缺的是兩側各自的評估，不是程式。
      14. 對外（官方）口徑的評估（TASK-STATE 第 6 小節「⑥ 開局 preset 的 5 個細節」；`docs/opening-parity-2026-10-09.md:258`）現在只涵蓋左側。依使用者 10-11 的授權，這屬於 Claude 照推薦決定的事（使用者可推翻）：從 Q30 之後的第一次閉環試跑起，對外口徑的評估改成左右各半、分側回報；Step 4 換預設的門檻改套在 HOST 語意右側對 arena 預設那一組，數值不變。兩項都是修改使用者 10-09 的定案。`ArenaConfig()` 預設不變。分類、跑法與理由見 TASK-STATE 檔頭的 Q30 段（A1–A3）。
      15. 提問裡的「13 局」出處不明，待使用者確認。repo 查不到對應的紀錄：在 `*.md`、`*.txt` 搜 13 局、13 場、13 回合，只命中 arena 對局（例：TASK-STATE 第 2e 節 09-19 的 verifier 那條；`docs/relative-motion-shadow-report-2026-10-05.md:14`）。紀錄上的數字是：10/08 的 23 次 INIT（`runs/host-parity-2026-10-08/geometry_table.txt:2-24`）；10/09 的 4 回合；兩天合計 27 個 INIT 封包、25 份 Record CSV（`docs/opening-parity-2026-10-09.md:50-51`）。這裡不統一成任何一個數字。**10-13 使用者結案：來源不明**，不是計數錯誤，也不改成 23、25 或 27。之後的文件要講同一件事，直接引用本題 (1)「對我方的意義」第 1–3 點（:170-179）的實際紀錄，不另外手抄數字；「13 局」不得當 repo 事實引用。
  - **(2) 比賽當天的 Host** → **已答：主辦方的 host 因為有即時繪圖、回放、評分等需求，和公告版的功能不完全相同，但核心功能一樣。後續有更新會再次公告。**
    - 主辦沒有直接回答的部分：
      - 「10/25 前還會更新嗎」：答覆沒有日期，只有條件句「若後續有更新會再次公告」。
      - 「會先公告嗎」：只說會公告。沒說在更新生效前公告，也沒說比賽前多久公告。
      - Setting.txt：答覆沒有提到。
      - 「核心功能」包含哪些：沒有定義。
      - 10/25 的來源：`official/` 底下的文字檔（0918 版公告的抽字檔、10/08 公告頁 `official/package-2026-10-08/announcement-1008/news-page.html`）與官網快照 `runs/site-watch-2026-10-05/*.html` 都搜不到「10/25」。10/08 版公告 PDF 只在 zip 裡，repo 沒有它的抽字檔；2026-10-12 把它取出到 scratchpad 用 pdftotext 抽字，中文抽不出來（CJK 字元 0），內文的阿拉伯數字抽得到（例：`(3). 3,000/6,000/9,000`），含 25 的只有 obs 表的一行索引，沒有 10/25，也沒有 10 和 25 相鄰的日期殘片。推論：10/25 不是官方日期（用中文數字寫的日期抽不到，所以不是定論）。repo 裡唯一的 10/25 是內部排程「10/20–10/25：實作與小規模受控評估」（TASK-STATE 檔頭「10-09 清晨補記」）；提問裡的 10/25 是使用者自己寫的。
    - 對我方的意義：
      1. 和 Q16 並列，兩段都保留。Q16（09-24）說比賽當天的「飛行動態與模擬設定」和公告提供的主辦方連線程式「完全一致」，修改會「提前正式公告」（`docs/arena-spec.md:130`）。Q30 (2) 說「與公告版的功能不完全相同，但核心功能是一樣的」，更新會「再次公告」。Q30 (1) 又說有固定初始位置，「實際比賽時會隨機出現左側或是右側」。
         - 推論：開局的側別，公告版和正式比賽不同，所以 Q16 的「完全一致」至少在開局這一項，字面上不成立。
         - 飛行動態是否一致，Q30 只說「核心功能是一樣的」。
         - 兩段並列，不統一成任何一段。承諾的字面也變了：Q16 是「提前正式公告」，Q30 是「再次公告」。
      2. 和 Q29 一致，是補充。Q29 說 10/08 版是測試版，正式比賽版只接受 `player_state = 2` 的 CMD（`docs/arena-spec.md:143`）。Q30 再補一類差異：即時繪圖、回放、評分。
      3. 目前知道的公告版與正式比賽差異至少六類（只列 repo 查得到的，不保證完整）：
         - 一、state 規則（Q26、Q29）。
         - 二、開局左右（本條第 (1) 題）。
         - 三、即時繪圖、回放、評分（本題）。
         - 四、公告版按 INIT 會自動啟動內建 Player2（`official/pdftxt_pypdf/3-host-conn.txt:22-25`，這是 09-03 版的文件；10/08 HOST 的內建 P2 見 `docs/host-parity-runtime-2026-10-08.md:206`）；正式比賽是兩隊各自扮演參賽者 1 或 2（`official/pdftxt_pypdf/announcement-0918.txt:158`），角色由抽籤決定（同檔 :250）。
         - 五、IP 與 PORT 由主辦於檢入區指定，再由雙方自行輸入（`official/pdftxt_pypdf/announcement-0918.txt:252-253`；1008 版公告把「檢入」改成「檢錄」，`docs/package-diff-2026-10-08.md:76`）。09-30 主辦也說「固定 IP，由主辦指定」（`docs/line-questions.md:43`）。
         - 六、比賽時 Host 的 CSV／ACMI 不提供給參賽者（`docs/line-questions.md:44`）；自己跑公告版拿得到 Record CSV。
      4. 評分這一項和先前的答覆有張力（推論）。09-30 主辦說計分以「更新版公告公式」加「新版 `jsb_host_GUI_public.exe`」為準（`docs/line-questions.md:39`）。Q24 說新版 host 照新公式計算（`docs/arena-spec.md:138`）。Q30 把「評分」列為功能不同的原因之一。
         - 差在顯示與裁判流程，還是連計算也不同，主辦沒說（未驗證：repo 只有主辦的文字可依）。
         - 公告版 `Setting.txt` 已有飛行狀態顯示面板的兩組位址（主要繪圖區；隊伍資訊與分數）與 `ENABLE_REALTIME_ANALYSIS`（`pkg1008/AirCombat_Train_Test/D.比賽用主辦方連線程式_驗證是否符合能正確連線/Setting.txt:11-14`、`:17`；`pkg1008/` 是本機解壓、被 `.gitignore:11` 排除）。這些可能就是 Q30 說的即時繪圖與評分（推論）。
      5. 對拍與凍結的範圍（讀檔）。HOST parity、freeze manifest、計分回歸的結論，都是對 10/08 公告版成立；凍結的 HOST exe 是 `JSB_host_GUI_publish.exe`，sha256 `751a938b…`（`docs/freeze-manifest-2026-10-09.md:10`）。
         - 對決賽 HOST，除了「核心功能是一樣的」，還有主辦對比賽條件的逐條答覆可以依靠：Q18（相撞 <15 m、優勢分高者勝，`docs/arena-spec.md:132`）、Q19（全程滿油、初始 CAS 340 kt，`:133`）、Q21（每個 step 鎖滿油，`:135`）、Q22（Air Start、起落架收起，`:136`）、Q24（照新公告公式計分，`:138`）、Q29（只接受 state=2，`:143`），以及本條 (1)、(3)。
         - 其中 Q21、Q22、Q24 答的是當時下一版（也就是 10/08 版）HOST 的做法。
         - 這些答覆都沒有在決賽 build 上實測；決賽 build 沒有釋出。
      6. Q30 不觸發凍結重開（推論，依條文判讀）。重開條件是新套件或 exe、勘誤、11/01 公告改了物理／計分／協定、Q26／Q28 的回覆改了 state 語意、新證據推翻凍結的前提（`docs/freeze-manifest-2026-10-09.md:85-91`）。
         - Q30 沒有附新檔；說的是決賽 HOST 的新條件，沒有和 10/08 HOST 的任何量測矛盾，凍結的回歸仍成立，所以條件 5 也不成立。
         - 先例：Q29 已經說正式比賽版和測試版不同（state 規則），當時沒有重開，只把對應的乾跑記進 manifest（同檔 :81）。
         - 之後的「再次公告」若附新套件或 exe，就是條件 1（同檔 :87）。只更新主辦方自用的 host、不對外發布時，條件 1 字面上不會觸發。
      7. 現場的檢查要保留（推論）。決賽 HOST 和公告版不是同一個 build。開局的 `[GSIGN]` 符號檢查（`docs/player-client.md:199-202`）、握手確認與開賽閘門，是現場能抓到差異的地方。
      8. 公告的來源。官網監看排到 11/05（TASK-STATE 第 9 小節）。只發在 LINE 的公告，仍要靠使用者轉貼。
  - **(3) 「失控」的判定** → **已答：主辦說目前除了 50 m 毀機條件，還有兩機碰撞限制；姿態與速度沒有任何限制。**
    - 主辦沒有直接回答的部分：
      - 答覆沒有逐字提到「失控」。公告表 3 B 寫「單方失控/墜毀-存活方勝利。(高度低於 50 公尺即判定為墜毀)」（`official/pdftxt_pypdf/announcement-0918.txt:183`）。依答覆，「失控」沒有另外的判定條件（推論）。
      - 碰撞的數字與量法沒有再說明。公告是「兩機距離小於 15 公尺即判定為相撞」，由作戰優勢分高者勝（`official/pdftxt_pypdf/announcement-0918.txt:184`）。
      - 答覆用「目前」兩字，之後可能再改。
    - 對我方的意義：
      1. arena 裁判已一致，**無需改**（讀碼）。終止判斷的順序是：`g_limit`（只在 `g_limit_mode="instant_loss"` 時判，預設是 `"penalty"`；`arena/referee.py:216-221`、`arena/config.py:151-152`）；墜毀（任一方 `alt_m < 50`；`referee.py:223-227`、`config.py:144`）；相撞（`distance_m < 15`；`referee.py:229-231`、`config.py:147`）；kill（`referee.py:233-239`）；時間到或無效回合（`referee.py:241-244`）。沒有攻角、姿態、速度類的終止條件。
      2. 50 m 已有 HOST 實測（實測）。10/08 r08 在第一個低於 50 m 的 tick 結束回合，HP 歸 0、對方勝、不另外扣分（`docs/host-parity-runtime-2026-10-08.md:225`）。這一點已鎖進凍結回歸（`docs/freeze-manifest-2026-10-09.md:19`）。
      3. 碰撞只有靜態證據。10/08 HOST 有常數 `15` 與碰撞事件欄（`docs/package-diff-2026-10-08.md:164`），執行期沒測（`docs/host-parity-runtime-2026-10-08.md:148`）。arena 用 3D 距離、當 tick 結束（`arena/referee.py:167`、`:229-231`）。HOST 用 3D 斜距還是水平距離、是不是當 tick 結束，都還不知道。
      4. 9 G 不是毀機條件。答覆列的毀機條件不含 9 G；9 G 只扣分、不判負的出處是 Q3、Q15（`docs/arena-spec.md:113`、`:125`）。`g_limit_mode="penalty"` 不變。我方 eval gate 的 max|G| ≤ 9.0（`tools/eval_gate.py:142`）是內部驗收政策，不是規則。
      5. 對 safety 層的意義（推論）。規則沒有速度與姿態限制，所以 `SafetyWrapper` 的最低空速 `min_speed_kt=180`（`arena/agents/safety.py:66`）沒有規則上的對應，只能用性能或可控性來論證。地面規則的 `floor_m=600`（同檔 :53）對應 50 m 墜毀。`g_soft=7.0`、`g_hard=8.5`（同檔 :62-63）對應 9 G 扣分。常數要到 safety／energy 修訂才改，修訂內容由使用者決定（TASK-STATE 檔頭「10-12 14:50 D3b 完成」的下一步）。
      6. 失速、高攻角、倒飛本身沒有規則上的代價（推論）。代價都是間接的：掉到 50 m 以下、能量低被咬尾、優勢分輸。
      7. 下一個核對點是 11/01 的賽制公告（TASK-STATE 檔頭「10-09 清晨補記」的內部期限）。
- Q31（LINE，使用者提問、主辦答，使用者 2026-10-14 轉貼；原訊息的日期時間未附）：追問 Q30，三題一起問、一起答。提問由使用者 10-13 從 LINE 送出（`TASK-STATE.md:746`）；答覆本身沒有附日期，這裡不推斷。
  - **提問原文（照錄 `TASK-STATE.md:600-603` 的定稿，四行）**：使用者沒有回貼實際送出的文字，以定稿為準（`TASK-STATE.md:746`）。「開頭：」「第 1 題：」這類標籤是定稿的寫法，實際訊息怎麼編號不知道。

    ```text
    開頭：您好，針對上次的回覆想再確認三點，謝謝：
    第 1 題：正式比賽的開局，除了敵機會隨機出現在我機左側或右側之外，其他條件是否都和 10/08 公告版 Host 相同（兩機同高度、平行反向、正側方、側向錯開 3,000／6,000／9,000 呎、初始速度 340 節）？也就是說，敵機出現在右側時，只是從我機的正左方改到正右方？
    第 2 題：公告中「兩機距離小於 15 公尺即判定為相撞」的距離，是含高度差的三維距離嗎？
    第 3 題：兩機距離第一次小於 15 公尺時，回合就立即結束嗎？
    ```

  - **主辦原文（照錄，十一行）**：

    ```text
    感謝您的詳細提問！針對您所確認的三項比賽細節，回覆如下：
    1. 關於正式比賽開局條件
    是的，您的理解完全正確。
    正式比賽的開局條件皆與 10/08 公告版 Host 完全相同（兩機同高度、平行反向、正側方、側向距離 3,000／6,000／9,000 呎、初始校正空速 340 節）。
    當敵機隨機分配到右側時，即為單純的幾何位置鏡像調換（從我機的正左方改為正右方），其餘所有高度與速度等物理條件皆保持不變。
    2. 關於相撞判定距離（15 公尺）
    是的，此距離為「三維空間直線距離」。
    系統計算時會同時包含 X、Y 軸的平面距離以及 Z 軸的高度差，只要兩機在三維空間中的絕對直線距離小於 15 公尺，即會觸發相撞判定。
    3. 關於相撞後的回合終止機制
    是的，回合將立即結束。
    只要在模擬過程中（任何一個 step），兩機的三維距離第一次小於 15 公尺，系統會立刻判定雙方「相撞」，該回合的模擬會立刻強制終止並進入分數結算階段，不會繼續往下執行。
    ```

  - **(1) 正式比賽的開局** → **已答：開局條件和 10/08 公告版 Host 完全相同（兩機同高度、平行反向、正側方、側向距離 3,000／6,000／9,000 呎、初始校正空速 340 節）。敵機分到右側時，只是幾何位置的鏡像：從我機的正左方改到正右方，高度、速度等其他物理條件都不變。**
    - 主辦沒有直接回答的部分：
      - 右側的確切公式。答覆是條件層級的描述，沒有給公式。A1 與 G limiter sweep 的 R 用 `CalculateCoordinates(lon1, lat1, (psi+90)%360, d×0.3048)`、航向 (psi+180)%360（Q30 (1) 的假設，本檔 :167），在條件上和答覆一致（本題「對我方的意義」第 2 點）；逐位元的放法沒有 HOST 證據，決賽 build 也沒有釋出。幾何上等價的其他寫法（例如用 psi−270 代替 (psi+90)%360）只差浮點數最後幾位（推論，比照左側的同類量測，`docs/opening-parity-2026-10-09.md:124`）。
      - 左右怎麼抽：每回合獨立抽、機率是否各半、一場 BO3 裡是否平衡，仍沒說（本檔 :168）。
      - 括號裡只列五項。高度範圍 10,000–20,000 ft（R3，本檔 :24）、高度與主航向取整數（`arena/sim.py:391-392`）、距離怎麼抽（09-30 主辦說每回合開始前隨機抽，`docs/line-questions.md:42`）沒有逐項提到；字面上「完全相同」涵蓋這些（推論）。
      - P1 每次相同的初始經緯度（`docs/host-parity-runtime-2026-10-08.md:137`）：字面上「完全相同」也涵蓋；但 Q30 (1) 說固定初始位置是為了方便分析（本檔 :164），兩段合讀，決賽是否仍固定，不確定（推論，本檔 :169）。
      - 公告 p.6 圖 3 的「右後方」，主辦仍沒有評論（本檔 :166、:180）。
      - 我方是參賽者 1 還是 2：本題答覆沒提；公告寫由抽籤決定（`official/pdftxt_pypdf/announcement-0918.txt:158`、`:250`）。抽到哪一個，看到的都是同一側（推論，本題「對我方的意義」第 4 點）。**2026-10-19 補（Q33）**：主辦已答，P1／P2 每場比賽抽一次，回合間不會再更換隊伍；網路設定也已答，見檔尾 Q33。
    - 對我方的意義：
      1. 和 Q30 (1) 一致，是補充（讀檔）。Q30 (1) 說正式比賽敵機隨機出現在左側或右側（本檔 :164）；本題補上右側只是鏡像、其他條件不變。Q30 (1)「主辦沒有直接回答」裡的右側怎麼放（本檔 :167），現在在條件層級有答案；公式本身與怎麼抽（本檔 :168）仍沒有。答覆列的條件和先前的紀錄一致：R5 的隨機主航向、兩機互差 180°、Beam/Passing、同高（本檔 :26），R2 與 Q5 的三種側向距離（本檔 :23、:115），Q19 (2) 的初始校正空速 340 kt（本檔 :133）。Q30 (2) 推論 Q16 的「完全一致」在開局這一項字面上不成立（本檔 :207）；照本題，開局這一項只差左右（推論）。
      2. A1 與 G limiter sweep 的 R 開局，在條件層級就是答覆說的鏡像（讀碼＋計算）。
         - 做法：兩個 runner 都在子程序裡把 `arena.sim.host_1008_plans` 換成 `make_plans(offset_deg=90.0)`（`runs/q30-a1-sides-2026-10-13-windows/a1_matrix.py:72-91`；G sweep 逐字沿用，`runs/g-limiter-sweep-2026-10-13-windows/g_matrix.py:96-115`、`runs/g-limiter-sweep-2026-10-13-windows/README.md:138-139`）。它和 `arena/sim.py:396-405` 只差 B 的方位，(psi+270)%360 改成 (psi+90)%360；B 的航向 (psi+180)%360、高度、CAS、距離、P1 起點都不變。identity：`make_plans(270)` 和原函式在 3,240 個組合上全部相同，負對照 `make_plans(90)` 3,240 個全部不同（兩個資料夾的 `identity/identity.txt:1`）。
         - 逐局重算（10-14 只讀重算已 commit 的 `runs/q30-a1-sides-2026-10-13-windows/main/matrix.json` 與 `runs/g-limiter-sweep-2026-10-13-windows/main-R/matrix.json`、`main-L/matrix.json`；腳本在 scratchpad，沒有進 repo）：R 的 540 局（A1）與 630 局（G sweep）全部符合答覆列的條件。A 都在 HOST 的 P1 起點；兩機同高，是 10,000–20,000 的整數 ft；主航向是整數，B 的航向逐位元等於 (psi+180)%360；兩機的 CAS 都是 340；B 的經緯度和官方 `CalculateCoordinates` 用 (psi+90)%360、d×0.3048 重算的結果逐位元相同。用 Vincenty 反算，橢球距離和 d×0.3048 差 ≤2.5e-6 m，方位和 psi+90 差 ≤1.9e-10°。L 的 540／630 局用 (psi+270)%360 也全部符合。
         - L 與 R 成對比較（同上的只讀重算；同一格、同一局序，A1 540 對，G sweep 630 對）：種子、attempts、A 的開局全部相同；B 的高度、航向、速度全部相同。在 A 的切平面上，L 的 B 全在左、R 的 B 全在右；兩邊的側向距離相加 ≤6.5e-6 m，B 沿航向的分量 ≤6.0 mm，高度分量差 ≤1.3e-6 m。所以 L 與 R 只差左右。
         - R 用的式子是不是 HOST 的式子，仍沒有證據（上面「主辦沒有直接回答」第 1 點）。
         - 限制（計算）：兩個實驗都是 seed 0、每格 10 局，所有格用同樣 10 組（高度, 主航向），每組配 3 個距離；R 只涵蓋這 10 組。
      3. 紀錄裡方位與距離的小偏差，是量法造成的，不是放置偏差（計算）。`bearing_ab_deg` 與 `dist_ab_m` 是用球面公式量的，距離的球半徑是 6,378,137 m（`runs/q30-a1-sides-2026-10-13-windows/a1_matrix.py:42`、`:94-106`、`:189-190`）。在這個緯度，子午圈半徑 M≈6,347,100 m、卯酉圈半徑 N≈6,382,048 m，球面公式把南北向放大約 0.489%、東西向縮小約 0.061%：方位偏差的理論上限是 ±0.157°；距離的理論範圍是 d×0.3048 的 −0.061%～+0.489%，紀錄裡實測 −0.061%～+0.447%。用 M、N 預測，和紀錄值逐局差 ≤3.2e-5°、≤4.5 mm。`runs/q30-a1-sides-2026-10-13-windows/README.md:218` 記的「偏差來源沒有查證」（identity 0.101°、主 run 0.157°）由此得到解釋：identity 只用一組開局（psi 110），主 run 的 0.157° 出現在 psi 44 的開局。G sweep 的 L、R 也是 0.157°（`runs/g-limiter-sweep-2026-10-13-windows/README.md:440`）。
      4. 換座位仍換不到另一側（計算；和 Q30 (1) 第 8 點一致，本檔 :184）。逐局在 B 那一端反算 A 的方位，相對 B 的航向，L 全是 270°、R 全是 90°（最多偏 0.0117°，子午線收斂造成），A1 與 G sweep 的 L、R 共 2,340 局全部同側。所以左右是回合的屬性，不是角色的屬性；抽到參賽者 1 或 2，看到的都是同一側，準備與評估只需要分左、右兩種開局（推論）。地球自轉讓兩機都往右偏，右側回合兩機互相靠近、左側回合互相遠離（`docs/opening-parity-2026-10-09.md:185-188`），對兩隊相同（推論）。
      5. arena 預設（D，`beam_passing`）和答覆描述的右側只是近似（讀碼＋計算）。相同的是：B 在 A 右側正橫、B 看 A 也在右側、同高、航向差 180°。不同的是：高度與主航向是連續亂數（`arena/sim.py:446`、`:462`）；放置用半徑 6,378,137 m 球面的平面近似（`arena/geometry.py:164-186`），換到橢球上，距離是 d 的 −0.478%～+0.061%，方位偏 −0.145°～+0.147°；A 在 arena 原點，和 HOST 的 P1 起點相距 3.385 m（`docs/opening-parity-2026-10-09.md:150`）；第一次 `run()` 時的收輪與油量、`InitInfo.speed_kts` 也不同（同檔 :153-154）。量到的差：開環 C2 下兩機距離的最大差，10 s 是 13.42 m、60 s 是 15.78 m（本檔 :190）；A1 的閉環 R 對 D 未過門檻，勝率差 0，擊落率差 +0.93 個百分點 [−4.95, +6.80]（`runs/q30-a1-sides-2026-10-13-windows/README.md:210`），區間寬。推論：要代表正式比賽的右側，R 比 D 貼近；用 D 跑的舊評估，仍不能直接當成右側的結果（Q30 (1) 第 11 點，本檔 :193）。
      6. 對 A1 與 G limiter sweep 結論的影響（推論）：
         - A1：`docs/q30-a1-a3-comparison-2026-10-13.md:153` 事先寫的分支「答覆和 R 的假設相符……本檔 R 的數字可以沿用（推論）」成立。R、第一組（L 對 R）、第二組（R 對 D）與 A2（L＋R）的數字都不必重跑。成立的範圍是條件層級，公式本身仍是假設。
         - G limiter sweep：R 開局的結果（例：C3 按開局分，base 是 L 22、R 13、D 20；最大的 13.1991 G 出現在 R 開局；`runs/g-limiter-sweep-2026-10-13-windows/README.md:419`、`:423`）同樣可以當成正式比賽右側的代表來讀。結論（沒有候選通過，同檔 :420）不變：三組在 L、R、D 都有超過 9 G 的局（同檔 :419）。
         - 兩份 README 的第 0–5 節是事前登記，裡面寫的「假設的鏡像」「不把 R 當正式的右側開局（等主辦回答，Q31）」（`runs/q30-a1-sides-2026-10-13-windows/README.md:47`、`:60`；`runs/g-limiter-sweep-2026-10-13-windows/README.md:138`、`:399`）不改。
      7. B1（右側要不要做成正式的 preset，`TASK-STATE.md:595-598`）現在可以提。:598 的兩個條件都到了：A1 已完成（`TASK-STATE.md:722-729`），本題在條件層級回答了右側怎麼放（公式本身仍沒有 HOST 證據）。「改 `ArenaConfig()` 預設」那一半不提出，因為 A1 第二組沒過門檻（`TASK-STATE.md:724`）。剩下的「把右側做成正式的選用 preset」要改凍結的 `arena/`：現有 preset 只有 `"arena"`、`"host_1008"`（`arena/config.py:22`、`:219`），`host_1008` 寫死左側（`arena/sim.py:402`）。依 `TASK-STATE.md:595-597` 的歸類，這要使用者決定，本條不替使用者決定：
         - (a) 要不要加。加的話，做法等於 A1 的 `make_plans(90)`（已有 identity 證明），可以用新測試要求右側的開局參數和 `make_plans(90)` 逐位元相同、左側的 `host_1008` 不變。不加的話，右側繼續在 runner 端替換，每個新實驗都要自己附 identity 證明，RL 訓練環境也用不到右側（推論）。
         - (b) 加的話，是否當成凍結允許清單 ⑥ 的延伸（`docs/freeze-manifest-2026-10-09.md:71-75`；三條限制：只新增選用的 preset、`ArenaConfig()` 的預設不變、`tests/data/make_gsign_controller_golden.py --check` 照舊通過），不走重開程序（同檔 :93-97）。⑥ 原本只涵蓋左側的 `host_1008`（同檔 :71 的 Q30 補註）。
         - 介面（新的 preset 值，或另加側別欄位）、要不要提供隨機側（抽法主辦沒說）、時機（⑥ 原定在 10/17 shadow 之前，同檔 :71），等 (a)、(b) 定了再定。
  - **(2) 相撞的距離** → **已答：15 公尺是「三維空間直線距離」，同時包含 X、Y 軸的平面距離與 Z 軸的高度差；兩機在三維空間中的直線距離小於 15 公尺，就觸發相撞判定。**
    - 主辦沒有直接回答的部分：
      - X、Y、Z 是哪一種座標（例如以哪一架為原點的局部平面、橢球或地心座標），沒說。在 15 m 的尺度影響很小（本題「對我方的意義」第 2 點）。
      - 第 2、3 題答覆的主詞是「系統」，沒有指明哪一版 build；只有第 1 題明說「正式比賽」。所以這裡不寫成「10/08 HOST 已確認」。
    - 對我方的意義：
      1. arena 裁判一致，**無需改**（讀碼）。距離取兩機 `pos_ned_m` 相減後的三分量範數（`arena/referee.py:167`）。`pos_ned_m` 由 `DualSim.aircraft_state()` 讀 JSBSim 的 `position/lat-gc-deg`、`position/long-gc-deg`、`position/h-sl-meters`（`arena/sim.py:577-579`），以 A 機當下的經緯度為原點、每個 tick 重算（`arena/sim.py:591-594`）。換算是等距圓柱的局部平面近似：N＝Δlat·R、E＝Δlon·R·cos(lat0)，R＝6,378,137 m；D＝−海拔（`arena/geometry.py:202-209`），所以 D 分量就是兩機的海拔差，單位公尺。門檻 `collision_dist_m=15.0`（`arena/config.py:147`），比較用嚴格的 `<`（`arena/referee.py:229`），對應「小於 15 公尺」。
      2. 和真實直線距離的差，在 15 m 的尺度可以忽略（計算＋推論）。垂直分量是兩機海拔直接相減，沒有近似。水平分量用固定的 R，比例誤差上界約 0.5%（同一套近似在這個緯度的量級，見 `docs/host-parity-runtime-2026-10-08.md:202`），換到 15 m 最多約 0.07 m；平面取代曲面的差約 d²/2R≈2e-5 m。實測過的接近率是持續 210–217 m/s、瞬間 380–400 m/s（`arena/agents/bfm_v0.py:109-110`），每 tick 走 3.5–6.7 m；只有最近一筆取樣剛好落在 15 m±0.07 m 的擦身而過，判定才可能和主辦不同（推論）。
      3. 和先前答覆的關係（讀檔）。公告只寫「兩機距離小於 15 公尺即判定為相撞」（`official/pdftxt_pypdf/announcement-0918.txt:184`）；Q18 答 <15 m 判相撞（本檔 :132）；Q30 (3) 只說有兩機碰撞限制，沒給量法（本檔 :234）。本題第一次講明是含高度差的三維距離。R10（本檔 :31）與 Q30 (3) 第 3 點（本檔 :239）寫的「HOST 用 3D 斜距還是水平距離，還不知道」，在主辦的文字上有了答案；R10 已在行內補註，:239 這次沒改。
      4. HOST 上仍只有靜態證據，和答覆不矛盾，也無法佐證（讀檔）。10/08 HOST 的 exe 有碰撞事件欄與常數 `15`（`docs/package-diff-2026-10-08.md:164`），常數的用途與單位不明（同檔 :182）；執行期沒測（`docs/host-parity-runtime-2026-10-08.md:148`），使用者定案不硬測（同檔 :605）。DF 分界的資料也分不出 3D 或水平：最接近 1,500 m 與 3,000 m 分界的四列（`runs/host-kill-2026-10-09/df_boundary.txt:2-5`），兩機高度差只有 0.2–40.8 m，3D 和水平距離只差 0–0.28 m，兩種量法都落在分界的同一邊（10-14 只讀重算，腳本在 scratchpad，沒有進 repo）。其他列沒有用水平距離重算；DF 和相撞是不是用同一個距離函式，也不知道（推論）。
      5. 沒有測試鎖住「高度差也算進去」（讀碼）。唯一的相撞單元測試 T5 只有水平相距 14 m，兩機的 D 都是 0（`tests/test_referee.py:98-109`）；凍結回歸的六份資料，最近距離是 109.50 m，沒有一列以相撞結束（`tests/test_host_kill_parity.py:81-82`）。凍結期間允許加新測試（`docs/freeze-manifest-2026-10-09.md:76`）。要不要補（例：水平 0、高度差 14 m 要判相撞；水平 10 m 加高度差 12 m，約 15.6 m，不判），還沒定。
      6. 評估工具與控制器用的是同一個距離（讀碼）。`tools/eval_gate.py` 用 `run_match` 跑同一個裁判（:182），`collision_rounds` 是 `reason=="collision"` 的局數（`tools/compare_agents.py:272`），閘門要求 0（`tools/eval_gate.py:276-277`）；同 tick 墜毀加相撞時記成 crash，不算進 `collision_rounds`（優先序見 (3) 第 3 點）。逐局 CSV 的 `distance_m` 也是同一個 3D 範數（`arena/match.py:31`）。控制器預測最接近點的距離同樣是 3D 範數（`arena/agents/bfm_v1.py:352-356`）。
  - **(3) 相撞後的回合終止** → **已答：只要在任何一個 step，兩機的三維距離第一次小於 15 公尺，系統就立刻判定雙方「相撞」；該回合的模擬立刻強制終止、進入分數結算，不再往下執行。**
    - 主辦沒有直接回答的部分：
      - 誰勝：答覆只說「進入分數結算階段」，沒有重述勝負規則。公告是「由作戰優勢分高者勝利」（`official/pdftxt_pypdf/announcement-0918.txt:184`），Q18 相同（本檔 :132）。
      - 相撞那一 step 本身的分數算不算。
      - 同一個 step 裡墜毀、相撞、kill 同時成立時的優先序。
      - 相撞時雙方的優勢分完全相同，怎麼判。
    - 對我方的意義：
      1. arena 一致，**無需改**（讀碼）。`run_round` 的每一圈是一個 60 Hz tick（`arena/match.py:82-100`、`arena/config.py:203`）：agent 出指令，`sim.step` 讓兩機各走一步，取兩機的 state，呼叫 `ref.step`。相撞那一 tick，`ref.step` 回傳 `RoundResult`（`arena/referee.py:229-231`），`while result is None` 結束（`arena/match.py:82`），不再呼叫 `sim.step`；之後只把該 tick 的 CSV／ACMI 寫完（`arena/match.py:102-116`）。`_finish` 會設 `_done`（`arena/referee.py:135`），之後再呼叫 `step` 會丟錯（`arena/referee.py:162-163`）。RL 環境同樣一出結果就 break（`arena/rl/env.py:392`、`:416-418`）。第一次 <15 m 就結束，所以「第一次」由結構保證。勝負由 `_tiebreak()` 比兩方的 S_adv（`arena/referee.py:101-106`）；相撞沒有 t_kill，兩方的 S_kill＝0（`arena/referee.py:112-115`），S＝S_adv，和公告、R10、R14、Q18 一致（本檔 :31、:35、:132）。
      2. 和 Q18 的關係（讀檔）。Q18 記「『首次 <15 m 當下立即結束、以當下累計優勢分判勝』這一子題主辦沒有逐字回答」，要等新版 host 出來再對拍（本檔 :132）。本題回答了「首次 <15 m 當下立即結束」那一半；「以當下累計優勢分判勝」，這次只說進入結算，勝負規則照公告與 Q18。:132 這次沒改；它引用的 `arena/referee.py:228-230` 現在是 `:229-231`（:228 是空行），本檔 :55 寫的 `Referee.update`，實際方法名是 `step`（`arena/referee.py:160`），也都沒改。
      3. 答覆沒說的邊界，arena 怎麼處理（讀碼；影響大小是推論）：
         - 相撞那一 step 的分數：arena 算進去，因為 P_t、T_G、T_att 的累加（`arena/referee.py:187-213`）在終止判斷之前。影響上限：<150 m 時 DF＝0.1（`arena/geometry.py:105-106`），P_t ≤ 0.2；這個距離在攻擊距離下限 500 ft 以內（`arena/config.py:136`），T_att 不會增加（`arena/referee.py:203-206`）；那一步如果超過 9 G，另扣約 1.67 分（W_G＝100 乘 1/60 s）。合計每方最多約 1.9 分。
         - 優先序：arena 是 g_limit（只在 `g_limit_mode="instant_loss"` 時判，預設是 `"penalty"`，`arena/config.py:151-152`）＞墜毀（`arena/referee.py:223-227`）＞相撞（`:229-231`）＞kill（`:233-239`）＞時間到或無效回合（`:241-244`）。kill 和相撞不會落在同一 tick：相撞那一 tick 不在攻擊距離內，T_att 不增加，連續模式的 streak 也歸零（`arena/referee.py:203-213`）；如果前一 tick 已滿 3 s，回合在前一 tick 就以 kill 結束了（讀碼推論）。會用到優先序的，只有墜毀加相撞落在同一 tick（兩機都在約 65 m 以下），或剛好在第 18,000 tick 相撞，都很罕見（推論）。
         - 優勢分完全相同：arena 記 winner＝None，reason 仍是 `collision`（`arena/referee.py:104-105`、`:229-231`），不重打；只有 `void` 才重打（`arena/match.py:190`）。
         - 要不要為這幾個邊界再問主辦，還沒定；要問的話，得由使用者本人從 LINE 發。
      4. 「判定雙方相撞」在 arena 的記法（讀碼）：只有回合層級的一個 `reason="collision"`（`arena/referee.py:17`、`:231`），沒有逐方的相撞或毀機旗標；ACMI 只在 kill 時標 Destroyed（`arena/match.py:114-115`）。相撞本來就是雙方的事件，所以不影響計分（推論）。
      5. 取樣粒度相同（推論）。10/08 HOST 回合中是 60 Hz（`docs/host-parity-runtime-2026-10-08.md:139`），arena 也是 60 Hz（`arena/config.py:203`），「任何一個 step」的粒度兩邊一樣。HOST 的相撞仍沒有實測（本題 (2) 第 4 點）。
  - **三題合讀：凍結與受影響的地方**
    - Q31 不觸發凍結重開（推論，依條文判讀）。逐條對照 `docs/freeze-manifest-2026-10-09.md:85-91`：沒有附新套件或 exe（條件 1）；這是 LINE 上的澄清，不是勘誤，凍結後的 Q29、Q30 也沒有當勘誤處理（條件 2）；不是 11/01 的賽制公告（條件 3）；沒提到 state（條件 4）；內容和 arena 裁判（3D 距離、當 tick 結束）以及 `host_1008` 的開局條件都一致，凍結的回歸也沒有鎖住相撞（`tests/test_host_kill_parity.py:81-82`），所以沒有推翻凍結的前提（條件 5）。把 Q31 寫進文件屬於「修文件」（`docs/freeze-manifest-2026-10-09.md:76`）。先例：Q30（本檔 :225-228）、Q29（`docs/freeze-manifest-2026-10-09.md:81`）。
    - 10-14 記錄 Q31 時只改了本檔：本條、R5 與 R10 的行內註記、本節開頭總結（本檔 :109）的句尾。下面這些地方受影響、這次沒改，怎麼補由主對話決定；本檔 :243 之前的行與事前登記檔，都只能行內補註或在檔尾附加，避免其他檔引用的行號位移：
      - 本檔：:55（`Referee.update`）、:132（Q18 的子題與舊行號）、:167（Q30 (1) 的右側放法「這是**假設**」）、:239（Q30 (3) 第 3 點）。
      - `docs/line-questions.md`：照 Q30 的先例（:62-70）在檔尾加一節；:68 可以行內短註。
      - `TASK-STATE.md`：:595-598（B1）；:747-748 與 :766（「主辦答覆來了之後……記成 Q31」）。
      - `docs/q30-a1-a3-comparison-2026-10-13.md:7`、`:134`、`:152-156`；`docs/opening-parity-2026-10-09.md:355`。
      - 事前登記檔 `runs/q30-a1-sides-2026-10-13-windows/README.md`、`runs/g-limiter-sweep-2026-10-13-windows/README.md`：第 0–5 節不改；要補只在第 6 節檔尾附加，附加後確認舊版是新檔的位元組前綴。
      - `docs/freeze-manifest-2026-10-09.md:71`（右側怎麼處理，見 A1、B1）：B1 定案後再改。
      - 建議不改：`docs/host-parity-runtime-2026-10-08.md:148`、`docs/package-diff-2026-10-08.md:164`、`:182`（Q31 是主辦的文字，不是執行期實測）；`docs/project-review-2026-10-03.md:18`（10-03 的歷史審查）。
    - 下一個核對點是 11/01 的賽制公告。決賽 build 沒有釋出，Q31 三題都還沒在決賽 build 上實測；10/08 測試版也只實測過左側開局。
- Q11（原第 10 題）權重 W_base／W_time／W_G／W_pos → **已答：仍在測試，會依參考值小幅調整，兩週內（~2026-10-03）公告最終值**。**v0.5 更新**：對 2026-09-19 這局實測主機（`host_exe.exe` 這個 build）逐 tick 最小平方擬合，`W_time=10000, W_G=100, W_pos=1`，殘差 ~3e-11（近乎精確吻合，見 R22／`docs/host-scoring-reverse.md` G），現為 `ArenaConfig` 預設（`score_preset="host_exe_0919"`）。**這只是這個特定測試 build 在這個日期的實測值，不是主辦正式公告**——10/03 前後仍要追最終公告值，若與此不同就再開一個 preset 或更新 `announced_ref`。**2026-10-06 更新**：權重已公布（W_base 30000、W_time 10000、W_G 100、W_pos 1，preset `official_1003`，與這裡的擬合值相同），主辦確認新版 HOST 依此計算（Q24）；仍待新版 HOST 的 CSV 對拍。 **2026-10-09 註**：預設 preset 現為 `official_1003`；`host_exe_0919` 僅留給重放 0919 舊 HOST 資料。

## 8. 實作順序與估時

1. `geometry` ＋ `referee` ＋ T1–T5、T7（純 Python，無 JSBSim）— 半天。
2. `sim` ＋ `straight` ＋ T6、T8 — 半天到一天（主要是把官方 Fdm 的初始化改成可指定經緯度／高度／航向／速度，看 `jsbsimFdm.py:26-64` 的介面夠不夠，不夠就在 arena 端 subclass，不改原檔）。
3. `official_sac` ＋ T9 — 半天。
4. `udp_bridge` ＋ T10、logging、CLI、T11 — 半天到一天。

總計 2–3 天。實作派 sonnet，第 2 步若 Fdm 初始化介面不夠用（sonnet 連錯兩次）升 opus。

## 7（續）Q32（附加於檔尾，避免位移既有行號）

- Q32（LINE，**提問者是別隊，不是我方**；使用者 2026-10-15 在對話中轉貼；主辦答覆本身沒有附日期時間，這裡不推斷）：計分累積起點、同幀事件、角度與距離定義、初始幾何、權重、自寫連線程式，共 10 題一起問、一起答。
  - **轉貼的處理**：使用者貼的原文，提問的第 4 題出現兩次，第一次在 (e) 被截斷；這裡只記完整版一次。主辦答覆結尾的客套語省略，未照錄。逐字以下列為準（含原文的「度度」「將在立即停止」，不修正）。
  - 因為是別隊的提問，我方沒有送出過這些題目，不存在「定稿 vs 實際送出」的差異；題號與分組標籤（`<計分累積>` 等）照轉貼原文。

  - **提問原文（照錄；別隊提問）**：

    ```text
    <計分累積>
    1. T_att、T_G、ΣP_t 是從哪一幀開始累積？ (A) 按下 START 後的第一幀 (B) 兩機經緯度開始變化後
    2. 回合因擊殺、墜毀或空中相撞提前結束時，作戰優勢分是否以「結束當幀為止」的累積值計算？另外，空中相撞是否在兩機距離首次小於 15 公尺的那一幀就立即結束回合？（曾有人詢問此點）
    3. 勝負判定中「作戰優勢分高者勝」所比較的，是僅 S_advantage，還是含擊殺分的總分 S？
    <同幀事件>
    4. 若以下事件發生在同一幀，結果為何 (a) 一方達成擊殺，同時另一方（或自己）高度低於 50 m (b) 達成擊殺的同一幀兩機距離小於 15 m (c) 墜毀與相撞同時發生 (d) 兩機同時墜毀 (e) 擊殺或墜毀恰好發生在第 300 秒（倒數歸零）那一幀
    <角度與距離定義>
    5. TA（本機機頭指向與敵機位置的夾角）的「機頭指向」，是用本機的姿態軸（機體 X 軸），還是速度向量？（AA 已確認使用敵機姿態軸）
    6. 有效攻擊範圍的邊界值是否計入：恰好 1.0° 是否算在錐內？恰好 500 呎、3000 呎是否算在範圍內？500–3000 呎是三維直線距離（斜距）嗎？另外，距離因子所用的 Dist 是否也是三維直線距離？
    7. 超 G 判定所用的「Z 軸 G 值」，是否就是封包中的 accelerations/n-pilot-z-norm？
    <初始幾何>
    8. 9/17 回覆初始為「相向通過（Beam/Passing）」，9/18 回覆為「180 度背離」。想確認實際配置：(A) 兩機在 t=0 時正好並排（兩機連線垂直於航向），之後逐漸拉開 (B) 兩機沿航向方向有前後錯開，起始時彼此接近 (C) 兩機沿航向方向有前後錯開，起始時彼此遠離。若為 (B) 或 (C)，前後錯開的距離如何決定？
    <權重>
    9. 10/08 公告中的權重（W_base 30000、W_time 10000、W_G 100、W_pos 1）標示為「競賽預計使用值」，請問是否即為最終值？若還會調整，預計何時公告？
    10. 另外想確認：使用自行撰寫、封包格式與範例完全相同的連線程式，是否符合規定？
    ```

  - **主辦答覆原文（照錄；結尾客套語省略）**：

    ```text
    1. 累積起始點：答案為 (A)。各項分數T_att、T_G、ΣP_t皆從「按下 START 後的第一幀」就開始計算並累積，無需等待經緯度變化。
    2. 提前結束的結算與相撞機制：結算時機： 是的，只要達成擊殺、墜毀或相撞條件，回合將在立即停止，作戰優勢分也僅結算至該結束幀為止。相撞判定： 只要兩機三維距離首次小於 15 公尺的那一幀，回合就會立即終止並進入結算。
    3. 勝負判定比較基準：在沒有任何一方達成擊殺的情況下（例如：時間結束、雙方相撞等），勝負是僅以「作戰優勢分（S_advantage）」高者獲勝。擊殺分主要是用來區別模型好壞及鼓勵主動攻擊，若有一方達成擊殺，則由擊殺方直接獲勝。
    4. 同幀多重事件的優先順序：若多個極端事件發生在同一幀，系統判定的絕對優先順序為：碰撞 (Collision) > 墜毀 (Crash) > 擊殺 (Kill) > 時間到 (Time-out)
    5. TA（機頭指向）的基準：計算 TA 所使用的機頭指向，是採用本機的「姿態軸（機體 X 軸）」，並非速度向量。（與 AA 採用敵機姿態軸的邏輯相對應）。
    6. 邊界值與距離計算：邊界值皆包含在內： 恰好 1.0° 算在錐內；恰好 500 呎與 3000 呎皆算在有效攻擊範圍內。距離定義： 無論是判斷 500–3000 呎的攻擊範圍，還是距離因子 Dist，皆是採用兩機的「三維直線距離」。
    7. 超 G 判定的參數：是的，超 G 判定所使用的 Z 軸 G 值，就是封包中的 accelerations/n-pilot-z-norm。
    8. 初始條件：兩機在 t=0 時為並排（沿航向方向沒有前後錯開），航向相差 180 度度，僅在水平側向錯開 3,000、6,000 或 9,000 呎。比賽開始後兩機會各自往前飛並逐漸拉開。
    9. 權重確認：10/08 公告文件中的各項權重（W_base 30000、W_time 10000、W_G 100、W_pos 1）即為最終使用數值，後續不會再做調整，請團隊以此基準進行最佳化。
    10. 自行撰寫連線程式：完全可以。只要封包格式與官方規範完全一致、能夠穩定與 Host 連線，且未違反競賽規則（如作弊或惡意癱瘓系統），參賽者可自由撰寫、修改與最佳化本地端的連線程式。
    ```

  - **行號基準**：下面的 `arena/referee.py` 行號是**修正前**的 HEAD 版（墜毀 :223-227 在相撞 :229-231 之前）。使用者 10-15 決定依第 4 題修正先後順序，另一個 agent 正在改 `arena/referee.py` 與測試，修正後行號會位移；修正 commit 待補。其他檔的行號是 10-15 讀碼時的現況。
  - **逐題判讀（一致／不一致／未涵蓋；讀碼＋讀檔）**：
    1. **一致**。答 (A)，從 START 後第一幀累積。`Referee.step` 的累加（`arena/referee.py:187-213`）每個 tick 都跑，第一個 tick 就算進去，不等經緯度變化。10/08 HOST 實測 START 時分數歸零、第一列等於第一格的 P_t（`docs/host-parity-runtime-2026-10-08.md:70`、`:143`）。
    2. **一致**。先累積（`arena/referee.py:187-213`）後判終止（`:215-244`），所以結算到結束幀為止；相撞用兩機 NED 差的三維範數、嚴格 `<` 15 m（`arena/referee.py:167`、`:229-231`；`arena/config.py:147`），回合當 tick 結束，與 Q31 (2)(3) 同（本檔 :297、:308）。
    3. **一致**。無人擊殺時用 S_adv 比（`_tiebreak` 用 `_s_adv`，`arena/referee.py:101-106`）；有擊殺則擊殺方直接贏（`:238`）。未涵蓋：雙方同一幀都達成擊殺時，arena 用 S_adv 比（`:238`），主辦答覆沒講這種情形。
    4. **不一致**。主辦的優先序是碰撞 > 墜毀 > 擊殺 > 時間到；修正前的 arena 是墜毀 > 相撞（`arena/referee.py:223-231`），其餘（墜毀 > 擊殺 `:223-239`、擊殺 > 時間到 `:233-244`）一致。逐小題：(a) 一致，墜毀先於擊殺，第 300 秒同幀的 (e) 也是擊殺先於時間到（一致）；(b) 擊殺幀同時距離 <15 m：arena 修正前 `:229` 在 `:233` 之前，判相撞，與主辦一致（相撞不在攻擊距離內，這種同幀其實不會發生，見 Q31 (3) 第 3 點，本檔 :319）；(c) 墜毀加相撞：**不一致**，使用者 10-15 決定修正，修正 commit 待補；(d) 兩機同時墜毀：**未涵蓋**勝負，arena 用 S_adv 比（`:226`），主辦只給事件優先序；(e) 一致。另外未涵蓋：主辦沒提 G 即輸模式，arena 預設 `penalty` 不判負（`arena/config.py:151-152`、`arena/referee.py:216-221`）。
    5. **一致**。TA 用本機姿態（psi、theta）算出的機頭方向，不是速度向量：`track_angle_deg` 取 `nose_direction_ned(own_psi, own_theta)` 與視線的夾角（`arena/geometry.py:56-65`、`:37-45`）；呼叫處傳的是姿態角（`arena/referee.py:169-170`）。
    6. **一致**。邊界值包含在內：錐內與距離都用 `<=`（`arena/referee.py:205-206`）；常數 `cone_half_angle_deg=1.0`、500／3000 呎（`arena/config.py:135-137`）。距離是三維範數，DF 與攻擊範圍共用同一個 `distance_m`（`arena/referee.py:167`、`:182`）。（DF 表本身的邊界歸屬 Q9，本檔另有，主辦這次只答攻擊範圍與 Dist 的量法。）
    7. **一致；方向未涵蓋**。arena 的 g 讀的就是 JSBSim 的 `accelerations/n-pilot-z-norm`（`arena/sim.py:604`）；超 G 比較用 `abs(g)`（`arena/referee.py:196-199`）。10/08 HOST 封包送的就是這個原始值（約 −1 為平飛，拉桿更負；`player/player_bfm.py:12-16`）。答覆沒說正負方向，所以不影響 arena（R12 列也是 abs）。
    8. **一致**。並排、沿航向沒有前後錯開、航向差 180°、側向 3,000／6,000／9,000 呎。`host_1008` 的 B 放在 A 的 (psi+270)%360 方位、航向 (psi+180)%360、同高（`arena/sim.py:396-405`）；10/08 HOST 的 27 個 INIT 封包逐位元符合（本檔 :171），沿航向分量 ≤6.0 mm（本檔 :283，Q31）。與 Q31 (1) 同（本檔 :270）。arena 預設的 `beam_passing` 只是近似（本檔 :288）。
    9. **一致**。權重與 `official_1003` preset 相同：(W_time, W_G, W_pos)＝(10000, 100, 1)（`arena/config.py:37`），`w_base=30000`（`arena/config.py:168`），預設 preset 是 `official_1003`（`arena/config.py:164`）。新增資訊：主辦說這就是最終值、不再調整；Q11 的「預計」「仍待追」（本檔 :335）因此定案。
    10. **一致**。我方的自寫連線程式是 `player/player_bfm.py`（檔頭說明它是參照官方 `player1_Loadmodel.py` 與 mock host 的封包格式寫的 Player1 UDP 程式，`player/player_bfm.py:1-22`）。格式一致與否的比對由 `docs/player-client.md` 與 T10 負責，這次沒重驗。
  - **未涵蓋，主辦沒說（本檔不推斷）**：雙方同幀都達成擊殺的勝負；兩機同幀墜毀、或相撞時誰勝（只能依公告「優勢分高者勝」，`official/pdftxt_pypdf/announcement-0918.txt:183-184`）；超 G 的正負方向；答覆適用的是哪一版 build（第 1 題起用「系統」「皆」，沒指明決賽 build）。
  - **對我方的意義**：只有第 4 題需要改 arena，使用者 10-15 已決定修，修正與測試由另一個 agent 處理；本條不改程式。修正前的 `crash` 與 `collision` 優先序註記，見 Q31 (3) 第 3 點（本檔 :319）：該段寫的「墜毀＞相撞」已被本條取代，Q31 本身的文字沒有改。
  - **凍結判讀（推論，依條文；逐條對照 `docs/freeze-manifest-2026-10-09.md:85-91`）**：條件 1 沒有新套件或 exe，不成立；條件 2 是 LINE 上的答覆、不是勘誤，不成立（比照 Q31，本檔 :325）；條件 3 不是 11/01 的賽制公告，不成立；條件 4 沒提 state，不成立；條件 5 沒有推翻凍結的前提：凍結的回歸（`tests/test_host_kill_parity.py`、HOST 對拍）沒有鎖住同幀的墜毀與相撞順序，第 4 題是主辦的規則文字，不是 HOST 的執行期量測，所以**不觸發重開**。但是修正會改到凍結的 `arena/referee.py`，不在「凍結期間不必重開就能做的事」清單內（同檔 :68-84 只允許選用 preset、修文件、加新測試、受控體量測、開發控制器等），所以修正是一個需要使用者明確授權的動作；使用者 10-15 已決定修，需要在 manifest 記一筆（另案，本條不改該檔）。

## 7（續）Q33（附加於檔尾，避免位移既有行號）

- Q33（LINE，使用者提問、主辦答，使用者 2026-10-19 轉貼；原訊息的日期時間未附，答覆日期不明）：P1／P2 抽籤頻率、子網路遮罩與 gateway、比賽當天 IP 與 port，三題一起問、一起答。編號說明：使用者交辦時說要記成 Q31，但 Q31 已被 10-14 那組（追問 Q30）使用，這裡順延為 Q33。
  - **提問原文（使用者寫，照錄）**：

    ```text
    1. P1/P2 是每場比賽抽一次，還是每一回合都可能交換？
    2. 子網路遮罩(netmask)是固定設定為 255.255.255.0 即可嗎？是否有需要額外設定 gateway？
    3. 比賽當天的 IP 與 port 設定是否跟範例程式裡面的一樣？
    ```

  - **主辦回覆原文（照錄）**：

    ```text
    1. 每場比賽抽一次 回合間不會再更換隊伍
    2. 遮罩預設建議設定255.255.255.0 不需要再額外設定gateway
    3. 必須與範例連線程式相同 可參考"比賽用參賽方連線程式" 內有詳細設定
    ```

  - **範例程式的設定（讀檔，`pkg1008/AirCombat_Train_Test/player1_Loadmodel.py:32-45`，被註解的現場設定）**：

    | 抽到 | 我方電腦 IP（`LISTEN_IP`） | `LISTEN_PORT`（收 OBS） | `target_ip`（Host） | `target_port`（送 CMD） |
    |---|---|---|---|---|
    | P1 | 192.168.1.3 | 8199 | 192.168.1.1 | 8099 |
    | P2 | 192.168.1.4 | 8201 | 192.168.1.1 | 8101 |

    本機測試用的未註解設定（:23-29）是 127.0.0.1、8199、127.0.0.1、8099，檔內註明那是扮演 P1。
  - **各版本核對（讀檔，位元組比對用 `cmp` 與 `sha256sum`，不用 `diff`）**：
    - `player1_Loadmodel.py` 三份：`AirCombat_Train_Test/`、`official/ai-pilot-extracted/install-guide/.../AirCombat_Train_Test/`、`pkg1008/AirCombat_Train_Test/`。前兩份位元組相同；`pkg1008/` 那份和它們只差 `:51` 的 `MODEL_PATH`（`jsbsim_sac_314400000_steps.zip` 對 `jsbsim_sac_140800000_steps.zip`），**IP 與 port 三份逐字相同**，沒有不一致。
    - `official/pdftxt_pypdf/2-player-conn.txt`（NCSIST-AIPilot-03，版別 2026/09/03）只寫本機測試的 127.0.0.1:8199／8099（:46、:52）和「五個設定」的格式（p.5），**沒有列 192.168.1.x，也沒有 P2 的任何數字**。「比賽用參賽方連線程式」的詳細設定，實際只在 `player1_Loadmodel.py` 的註解裡。
    - `Setting.txt`（主辦 Host 端）：`PLAYER1_INPUT_PORT: 8099`、`PLAYER2_INPUT_PORT: 8101`、`PLAYER1_OUTPUT_PORT: 8199`、`PLAYER2_OUTPUT_PORT: 8201`，與範例程式的 port 一致；`PLAYER1_OUTPUT_IP`、`PLAYER2_OUTPUT_IP` 在套件裡都是 127.0.0.1（本機測試值），範例程式沒給 Host 端要填的 IP，但 target_ip 都是 192.168.1.1，推論 Host 電腦就是 192.168.1.1（推論）。`Setting.txt` 四份（`AirCombat_Train_Test/`、`official/.../AirCombat_Train_Test/`、`pkg1008/`、`pkg1008-ig/`）之間，P1／P2 的 IP 與 port 相同；只有 `HOST2IG_TARGET_IP` 不同（`pkg1008/` 是 192.168.1.5，`pkg1008-ig/` 是 127.0.0.1，前兩份沒有這個欄位），那是 Host 送 IG 的位址，與 player 無關。
  - **對我方的意義**：
    1. 每場比賽抽一次，回合間不換。換場（下一場比賽）時抽到的位置可能不同，要重設 IP（`docs/static-ip-sop.md`）並重啟 player 換 port（`docs/player-client.md` §1）。這回答了 Q31 補記裡「我方是參賽者 1 還是 2」只答到抽籤、沒答頻率的缺口。
    2. 遮罩 255.255.255.0，不設 gateway：`netsh` 用 `gateway=none`。
    3. 比賽當天的 IP 與 port「必須與範例連線程式相同」，所以預設值是上表。舊文件假設的 Host IP `192.168.1.10` 是我方自己編的範例，已改成 192.168.1.1。
    4. 與先前紀錄的關係（讀檔）：公告寫由主辦在檢入區指定 IP 與 PORT（`official/pdftxt_pypdf/announcement-0918.txt:252-253`），09-30 主辦說固定 IP 由主辦指定（`docs/line-questions.md:43`）；本題第一次講明值要與範例程式相同。兩者不矛盾，但現場檢入時主辦給的值若與範例不同，仍以現場為準（使用者 10-19 的指示，保守處理）。
    5. 沒有改任何 .py。player 的預設 port 是 P1 的 8099／8199（`player/player_bfm.py:129-130`），P2 要明確帶 `--send-port 8101 --recv-port 8201`；player 是否還有其他寫死 P1 的地方、有沒有以 P2 身分連過 Host，見 `docs/finals-day-sop.md` §0 的「P2 路徑未實測」。

## 7（續）Q34（附加於檔尾，避免位移既有行號）

- Q34（LINE，使用者提問、主辦答，使用者 2026-10-19 轉貼，另附一張主辦的「藍機鼻軸線左右各 1 度攻擊範圍示意圖」；原訊息的日期時間未附，答覆日期不明）：擊殺與命中、作戰優勢分、勝負判定、現場連線，共 10 題一起問、一起答。
  - **提問原文（使用者寫，照錄）**：

    ```text
    <擊殺與命中>
    1. 擊殺所需的累積攻擊時間是 3 秒（180 幀）還是 1 秒（60 幀）？10/08 公告寫 3 秒，先前群組的說明是 60 幀。
    2. 有效攻擊範圍「鼻軸線 2 度」是指錐的全寬，也就是 TA ≤ 1° 嗎？（10/14 回覆提到恰好 1.0° 算在錐內）
    3. 除了 TA 與 500–3,000 呎之外，命中是否還有「脫靶距離 ≤ 15 呎」的條件？若有，脫靶距離如何計算？
    <作戰優勢分>
    4. S_advantage 是否包含 ΣCF 項？10/08 公告的公式只有 W_time·T_att − W_G·T_G + W_pos·ΣP_t。
    5. 距離因子是否以 10/08 公告表 4 為準（<150 m 0.1、150–500 m 1.2、500–1,500 m 1.0、1,500–3,000 m 0.5、>3,000 m 0.1）？
    6. 超 G 只計超過 +9G，還是低於 −3G 也算？以 n-pilot-z-norm 而言，門檻值是多少？
    <勝負判定>
    7. 雙方在同一幀墜毀（高度皆低於 50 公尺）時如何判定？
    8. 相撞或時間到時，若雙方作戰優勢分完全相同，是否都視為無效回合、重新開始？
    <現場連線>
    9. 正式 Host 在 INIT 之後、按下 START 之前，是否會持續送出封包？我們的程式需要在 START 前回傳 player_state = 2。
    10. 比賽現場 Host 與 P1／P2 的 IP、Port 是否已有預定值，可以先設定測試？
    ```

  - **主辦回覆原文（照錄；只把每題標題與內文之間的換行和空行併掉，文字未改）**：

    ```text
    1. 擊殺累積時間：最終確認為 3 秒（即 180 幀）。10/08 公告文件為準，請以此作為擊殺判定的依據。
    2. 有效攻擊範圍角度 (TA)：「鼻軸線 2 度」意指錐的全寬為 2 度，因此判定條件為 TA ≤ 1°（即機頭指向左右各 1 度內）。
    3. 脫靶距離條件：沒有「脫靶距離 ≤15 呎」的條件。系統僅依照 TA 角度與 500–3,000 呎的三維距離來判定是否位於有效攻擊範圍內。
    4. S_advantage 公式計算：作戰優勢分不包含 ΣCF。請完全依照 10/08 公告文件中的公式實作，即：W_time·T_att − W_G·T_G + W_pos·ΣP_t。
    5. 距離因子的邊界條件：區間邊界嚴格定義如下（採「包含下限、不含上限」原則）：
       < 150m： 未滿 150m
       150m～500m： 150m 以上，未滿 500m
       500m～1500m： 500m 以上，未滿 1500m
       1500m～3000m： 1500m 以上，未滿 3000m
       > 3000m： 3000m 以上
    6. 超 G 判定門檻：這部分僅計算正負 9G（即 n-pilot-z-norm > 9G 或 < -9G）。沒有 -3G 的限制。
    7. 同幀墜毀判定：若雙方在同一幀發生墜毀（高度皆低於 50m），系統將依據結算至該幀的「作戰優勢分」高低來決定勝負。
    8. 同分平手與重賽機制：在相撞或時間結束的情況下，若雙方的作戰優勢分「完全相同」，系統會自動判定並顯示為平手（Draw），該回合不計分，並將直接進行重賽。
    9. INIT 與 START 階段封包：回傳 player_state = 2 的核心目的，是讓雙方參賽者主動告知 Host：「本地端已初始化完成！準備完畢，隨時可以開始。」 Host 必須確認雙方皆處於就緒狀態後，才會開始推進模擬進度。
    10. IP 與 Port 預設值：官方提供的「比賽用參賽方連線程式」內已寫有詳細的預定數值。比賽當天將根據抽籤結果，由隊伍填寫對應的參數即可完成配對連線，請團隊屆時依照現場指示設定即可。
    ```

  - **逐題對照 arena（讀碼，2026-10-19）**：
    1. **一致**。`arena/config.py:140-141` `kill_seconds=3.0`、`kill_requires_continuous=False`（累積制）；`arena/referee.py:234-237`。與本檔 :126（Q5 擊殺判定）同。
    2. **一致**。`config.py:135` `cone_half_angle_deg=1.0`，`referee.py:205-206` 用 `abs(ta) <= 1.0`，恰好 1.0° 算在錐內。示意圖也是左右各 1°、500–3,000 ft。
    3. **一致**。arena 的錐內判定只有 TA 與距離（`referee.py:203-206`），沒有脫靶距離條件；距離是兩機 NED 位置差的三維範數（`referee.py:167`），500 ft 與 3,000 ft 都含（`min_m <= distance_m <= max_m`）。
    4. **一致**。`referee.py:99` `S_adv = w_time·T_att − w_g·T_G + w_pos·ΣP`，沒有 CF 項。
    5. **一致**。`arena/geometry.py:103-113` 左閉右開，數值 0.1／1.2／1.0／0.5／0.1，邊界 150、500、1500、3000 m 與主辦相同；`config.py:200` `df_boundary="left_closed_right_open"`。
    6. **一致**。`referee.py:196-199` 用 `abs(g) > g_limit`、`config.py:151` `g_limit=9.0`，正負 9G 都算，沒有 −3G。與本檔 :125（G 值判定）同。
    7. **一致**。雙方同幀墜毀時 `referee.py:228-231` 用 `_tiebreak()` 比 S_adv。這補上 Q32 第 4 題 (d) 的「未涵蓋」（本檔 :392、:399）。
    8. **時間到一致；相撞的平手只差標籤**。`_tiebreak()`（`referee.py:101-106`）完全平手回傳 `None`；時間到時 reason 會改成 `void`（`:242-245`），相撞則保留 `reason="collision"`、`winner=None`（`:224-226`），沒有標成 `void`。勝負本身一致（都沒有贏家），只差統計時的分類。兩機 S_adv 在浮點下完全相同的機率極低，**不改凍結的 `arena/referee.py`**。
    9. **與我方作法一致，沒有新資訊**。主辦只說 Host 要等雙方都回報就緒才開始推進，沒有直接回答 START 前會不會持續送封包。我方 player 在 START 前回報 `player_state=2`，已用 `tools/mock_host.py --strict-player-state` 與 `tools/seat_drill.py`（P1／P2 都測過交握 1→2）驗證。
    10. **與 Q33 相同**：值在範例連線程式裡（`pkg1008/AirCombat_Train_Test/player1_Loadmodel.py:32-45`），現場依抽籤填 P1 或 P2 的參數，另以現場指示為準。操作見 `docs/static-ip-sop.md` §2。
  - **對我方的意義**：10 題都和 arena 現行實作一致，沒有要改的程式。M60 的控制律凍結不受影響：三個重開條件裡，「官方規則重大變更」不成立，因為這組答覆只是確認既有規則。exploiter v2 以 S_adv 差當 reward（`runs/exploiter-v2-m60-2026-10-20/`），第 4、5、6 題確認了它用的計分定義正確。

## 7（續）群組公告：開局初始幾何（附加於檔尾，避免位移既有行號）

- 主辦在 LINE 群組對全體參賽隊伍發的公告，不是回答我方提問；使用者 2026-10-20 轉貼，原訊息的日期時間未附。附圖存在 `official/line-2026-10-20/initial-geometry-beam-passing.jpg`（使用者上傳的原檔，sha256 `96795e80…`）。
  - **公告原文（照錄）**：

    ```text
    各位參賽團隊好！針對許多團隊詢問的「開局初始幾何狀態」，特此詳細說明：

    初始位置（側向錯開）：
    藍、紅兩機固定位於設定距離（3,000、6,000 或 9,000 呎）的圓形直徑兩端。

    初始航向（圓切線方向）：
    兩機的機頭航向皆與該直徑成 90 度垂直（即沿著各自位置的圓切線方向前進）。

    相對姿態（平行反向）：
    雙方航向恆呈 180 度完全反向，開局瞬間兩機處於完全平行的狀態。
    ```

  - **附圖內容（看圖）**：標題「初始幾何狀態：平行反向 (Beam / Passing)」。藍機在左、機頭朝上，紅機在右、機頭朝下；兩機連線是直徑，標「距離：3000 / 6000 / 9000 ft」，中點標「圓心」；兩機航向都標「與直徑成 90°」，沿各自的圓切線。照圖的畫法，紅機在藍機的右側正橫，藍機也在紅機的右側正橫。圖上沒有標哪架是 P1，也沒有指北。
  - **對照 arena（讀碼）**：
    1. **一致**。arena 預設 `init_geometry="beam_passing"`（`arena/config.py:97`）：B 放在 A 的方位 (main+90)%360、距離 d，航向 main 與 (main+180)%360（`arena/sim.py:461-466`），即兩機在距離 d 的直徑兩端、航向與直徑垂直、彼此反向。距離從 3,000／6,000／9,000 ft 隨機抽（`arena/config.py:47-49`）。與公告的三點相同。
    2. **附圖是右側那一種**。照圖，紅機在藍機右側，與 arena 預設（B 在 A 右側）同一種；10/08 HOST 實測是左側（P2 在 P1 的 (psi+270)%360，本檔 Q30 (1) 第 1 點、`arena/sim.py:402`）。公告沒有提左右，也沒有說附圖代表哪一側；Q30 主辦說正式比賽敵機「隨機出現在左側或右側」，這則公告與它不矛盾（推論：附圖只是其中一例）。
    3. 公告沒有提高度、速度、主航向怎麼抽，也沒有說左右怎麼抽；這些維持本檔既有的紀錄（R3、R4、Q19、Q30）。
  - **對我方的意義**：開局幾何沒有新的變化，不用改程式；M60 控制律凍結不受影響（只是確認既有規則，不算規則重大變更）。左右兩側都要評估的作法維持不變（Q30 (1) 第 14 點）。exploiter v1 的開局已含左右兩側與 arena 預設，各 1/3（L＝`host_1008` 左側、R＝`host_1008` 改成右側、D＝arena 預設；`runs/exploiter-m60-2026-10-17/PREREG.md:23`），距離是 3,000–9,000 ft、100 ft 網格，涵蓋公告的三個值。

## 7（續）Q35（附加於檔尾，避免位移既有行號）

- Q35（LINE，使用者提問、主辦答，使用者 2026-10-22 轉貼；原訊息的日期時間未附，答覆日期不明）：雙方同幀觸地的勝負。同一則回覆共三點，分記為 Q35（第 1 點）、Q36（第 2 點）、Q37（第 3 點）。編號說明：交辦時以 Q33 當最大編號舉例，實際最大編號是 Q34（本檔 :441），所以這組順延為 Q35–Q37；`docs/format-decision-matrix-2026-10-21.md` 原本寫「12 題送出後從 Q35 起」，已在該檔改成 Q38 起。
  - **日期**：2026-10-22（使用者約 16 點轉貼）。
  - **來源**：主辦 LINE 回覆，使用者轉貼。
  - **提問原文對應**：**使用者本人送出**（送出日期：待補；使用者 2026-10-22 轉貼主辦回覆時一併貼出提問原文），對應**第 1 題**。主辦回覆（下方原文）的第 1 點「同時墜毀則以優勢分高者勝」＝該題選 (A)「比作戰優勢分，高者勝」。這三題是使用者另外送的，不在 `docs/format-decision-matrix-2026-10-21.md` §4.1 的 12 題清單內（12 題是否已送出，仍待使用者確認）。提問原文（逐字，三題同一則；來源是使用者 10-22 的貼文）：

    ```text
    主辦方您好，想請教三個回合勝負判定的邊界情況：

    1. 兩機同時墜毀
    兩機在同一幀高度同時低於 50 公尺，而且兩機距離沒有小於 15 公尺（也就是沒有判定相撞）。這時勝負如何判定？
    (A) 比作戰優勢分，高者勝
    (B) 作廢重賽
    (C) 雙方皆判負
    (D) 其他方式

    2. 相撞後作戰優勢分相同
    兩機距離小於 15 公尺判定相撞後，由作戰優勢分高者獲勝。如果雙方作戰優勢分完全相同，是否比照「時間到」平手的規定作廢重賽？

    3. 同時擊殺且作戰優勢分相同
    雙方在同一幀同時累積滿 3 秒時，由作戰優勢分高者獲勝。這時雙方擊殺時間相同，擊殺分也相同。如果作戰優勢分也完全相同，是否同樣作廢重賽？

    謝謝！
    ```
  - **主辦回覆原文（整則照錄；本條對應第 1 點，Q36、Q37 也各自照錄整則）**：

    ```text
    非常感謝細心整理的提問！針對您列出的問題，回覆如下：
    1. 同時墜毀則以優勢分高者勝
    2.相撞後且優勢分相同則本回合平手並且重賽
    3.同時擊殺且優勢分相同則本回合平手並且重賽

    若還有任何實作上的疑問，歡迎隨時提出
    ```

  - **判讀（第 1 點）**（用語：主辦原文的「墜毀」「擊殺」，下面寫成觸地、kill）：
    1. 「優勢分」就是本檔既有的 S_adv（作戰優勢分）：`W_time·T_att − W_G·T_G + W_pos·ΣP_t`，權重 10000／100／1，不含 ΣCF（本檔 :37、:383、:469）；結算到結束那一幀為止（Q32 第 2 題，本檔 :376）。「同時觸地」＝雙方在同一幀高度都低於 50 m（Q34 第 7 題的主辦原文，本檔 :477）。
    2. **重述，沒有新資訊**。這一點與 Q34 第 7 題的問答相同（本檔 :456、:477、:490）；Q32 第 4 題 (d)「兩機同時墜毀」原本標為未涵蓋（本檔 :392、:399），Q34 第 7 題已補上，這則是第二次確認。
    3. 與同幀優先序「碰撞 > 觸地 > kill > 逾時」（Q32 第 4 題，本檔 :378）的關係：優先序處理的是**不同種**事件落在同一幀；「雙方同時觸地」是**同一種**事件發生在兩架，優先序分不出先後，主辦改用 S_adv 比。疊加的情形（兩條主辦文字合讀，推論）：同一幀兩機距離也 <15 m 時碰撞優先，勝負仍是比 S_adv，所以結果與單純的同時觸地相同，只有結束原因記成相撞；只有一方觸地又相撞時，碰撞優先、比 S_adv，不是判存活方勝（即 Q32 第 4 題 (c)）。
    4. **主辦沒說**：雙方同時觸地且 S_adv 完全相同。這一點只寫「優勢分高者勝」，沒有等分條款；Q34 第 8 題的平手重賽條款只列相撞與逾時（本檔 :457、:478）。比照 Q36、Q37 判平手重賽是推論，沒有證據；等分機率約為 0（前提見 Q36 判讀 4），實務上多半用不到。
  - **arena 對照（讀碼，2026-10-22）**：行號基準是 10-15 修正同幀優先序之後的現況（`docs/freeze-manifest-2026-10-09.md:104-109`）；`arena/referee.py` 讀碼時的 sha256 是 `e1627c15…`（全 247 行）。
    - **勝負：一致**。`arena/referee.py:228-232`：兩機都 `alt_m < cfg.crash_alt_m`（50 m，嚴格 <，`arena/config.py:144`）時 `winner = self._tiebreak()`（:231）；`_tiebreak` 比 `_s_adv`（:96-99、:101-106），高者勝。P_t、T_G、T_att 的累加（:187-213）在終止判斷（:215 起）之前，所以是結算到該幀。同幀也相撞時先走 :224-226，同樣 `_tiebreak()`，只有 `reason` 變成 `collision`。
    - **完全等分**：差 <1e-9（:104-105）→ `winner=None`、`reason="crash"`（:232），不標 `void`。主辦沒涵蓋這種情形（判讀 4），所以不構成不一致。
    - 測試：`tests/test_referee.py` 有單方觸地（:88-96）、碰撞優先於觸地（:128-139）、觸地優先於 kill（:218-230）；沒有「雙方同幀觸地」的 referee 測試（`tests/test_compare_agents.py:262` 測的是批次統計的歸類，不是裁判）。
  - **對我方的意義**：不用改程式，凍結不受影響（見 Q37 的凍結判讀）。同時觸地不是平手，S_adv 高的一方贏，包括自己也觸地的那一方；所以單看 `winner` 分不出誰觸地，評估工具已改用逐局高度判斷自己是否觸地（`tools/compare_agents.py:300-311`）。主辦沒說同時觸地且 S_adv 完全相同的結果，是否再問由使用者決定。

## 7（續）Q36（附加於檔尾，避免位移既有行號）

- Q36（LINE，使用者提問、主辦答，使用者 2026-10-22 轉貼；原訊息的日期時間未附，答覆日期不明）：相撞且優勢分相同——本回合平手並重賽。同一則回覆的第 2 點，整則原文在下面（與 Q35、Q37 相同）。
  - **日期**：2026-10-22。
  - **來源**：主辦 LINE 回覆，使用者轉貼。
  - **提問原文對應**：**使用者本人送出**（送出日期：待補；使用者 2026-10-22 轉貼主辦回覆時一併貼出提問原文），對應**第 2 題**。主辦回覆（下方原文）的第 2 點「相撞後且優勢分相同則本回合平手並且重賽」＝該題答「是」（相撞後雙方優勢分完全相同，比照「時間到」平手作廢重賽）。這三題是使用者另外送的，不在 `docs/format-decision-matrix-2026-10-21.md` §4.1 的 12 題清單內（12 題是否已送出，仍待使用者確認）。提問原文（逐字，三題同一則；來源是使用者 10-22 的貼文）：

    ```text
    主辦方您好，想請教三個回合勝負判定的邊界情況：

    1. 兩機同時墜毀
    兩機在同一幀高度同時低於 50 公尺，而且兩機距離沒有小於 15 公尺（也就是沒有判定相撞）。這時勝負如何判定？
    (A) 比作戰優勢分，高者勝
    (B) 作廢重賽
    (C) 雙方皆判負
    (D) 其他方式

    2. 相撞後作戰優勢分相同
    兩機距離小於 15 公尺判定相撞後，由作戰優勢分高者獲勝。如果雙方作戰優勢分完全相同，是否比照「時間到」平手的規定作廢重賽？

    3. 同時擊殺且作戰優勢分相同
    雙方在同一幀同時累積滿 3 秒時，由作戰優勢分高者獲勝。這時雙方擊殺時間相同，擊殺分也相同。如果作戰優勢分也完全相同，是否同樣作廢重賽？

    謝謝！
    ```
  - **主辦回覆原文（整則照錄，與 Q35、Q37 相同；本條對應第 2 點）**：

    ```text
    非常感謝細心整理的提問！針對您列出的問題，回覆如下：
    1. 同時墜毀則以優勢分高者勝
    2.相撞後且優勢分相同則本回合平手並且重賽
    3.同時擊殺且優勢分相同則本回合平手並且重賽

    若還有任何實作上的疑問，歡迎隨時提出
    ```

  - **判讀**：
    1. 「優勢分」＝S_adv（Q35 判讀 1）；「相撞」＝兩機三維距離第一次小於 15 m，回合當幀立即結束並結算（Q31 (2)(3)，本檔 :297、:308；Q32 第 2 題，本檔 :376）。
    2. **重述，沒有新資訊**。Q34 第 8 題已答：相撞或逾時，雙方優勢分「完全相同」→ 平手（Draw）、該回合不計分、直接重賽（本檔 :457、:478）；Q31 (3) 曾把「相撞時雙方的優勢分完全相同，怎麼判」列為主辦沒回答的部分（本檔 :313）。這一點是相撞那一半的第二次確認，只是把「完全相同」寫成「相同」，沒有交代精度。公告本來只對逾時的完全平手寫了「平手 (無效回合) 該回合重新開始」（`official/pdftxt_pypdf/announcement-0918.txt:187`），相撞沒有等分條款。
    3. 與同幀優先序「碰撞 > 觸地 > kill > 逾時」（本檔 :378）的關係：碰撞排最前，同一幀即使有一方或雙方觸地，也走碰撞的規則——比 S_adv、相同則平手重賽，不會轉成「存活方勝」（兩條主辦文字合讀，推論）。kill 與相撞不會落在同一幀（相撞那一 tick 不在攻擊距離內，T_att 不增加，讀碼推論，本檔 :319），所以相撞規則下的等分只有「S_adv 完全相同」這一種。
    4. **等分發生的機率（推論）：實務上約為 0。**這個推論靠下面四個前提，任何一個不成立都要重估：
       - (a) 計分是連續量。S_adv＝10000·T_att − 100·T_G + 1·ΣP_t（本檔 :37、:383），其中 ΣP_t 是逐 tick（60 Hz，最多 18,000 格）累加 `(90−|角|)/90 × DF` 這類連續值（本檔 :38、:40；`arena/geometry.py:103-113`、`:124-145`），不是整數計分；兩機的角度歷程不同，加總出來是兩個不同的實數，不會剛好相等。
       - (b) 兩機軌跡不會互為嚴格鏡像：兩隊的控制器不同；即使兩隊跑同一個控制器，兩機在 HOST 裡的經緯度、航向與浮點捨入也不會逐位元對稱。只有兩條位元相同的鏡像軌跡，累加值才可能逐位元相同；我方沒有證據可驗，列為前提（推論）。
       - (c) 主辦比較的是未捨入（或高精度）的分數。主辦只寫「相同」「完全相同」（Q34 第 8 題），沒給精度與捨入規則；若 HOST 先捨入再比，等分的機率會變大，大多少取決於捨入位數，這裡不估。
       - (d) 除了 (b) 的鏡像情形，另一個不靠巧合的等分來源是「雙方都沒有任何分數」（T_att＝T_G＝ΣP_t＝0，0 對 0），而官方開局下它不會發生。P_t 在某一格為 0 的條件是該格 |TA| ≥ 90° 且 |AA| ≥ 90°（DF 最小 0.1，不會是 0；`arena/geometry.py:103-135`）。並排、反向的開局（Q32 第 8 題）在 t=0 時 TA 與 AA 都約 90°，兩機各走一個 tick（約 3 m）後，AA 就降到 90° 以下（少約 2vΔt/d 弧度；d＝3,000 ft＝914 m 時約 0.4°）而開始得分（幾何估算，推論），之後 ΣP_t 只增不減。0 對 0 要求回合在雙方第一次得分前就結束，但開局相距至少 914 m、高度至少 3,048 m（R2、R3），頭幾格不可能相撞、觸地或 kill。
       - 結論：三種等分（相撞、雙方同幀 kill、雙方同幀觸地）在連續計分下都近乎不會發生；「平手重賽」是一條實務上幾乎不會觸發的規則。這是依規則與幾何的推論，沒有 HOST 實測。
    5. **重賽的操作含義**：重賽＝該回合不計分、直接重打（Q34 第 8 題原文，本檔 :478）。主辦沒描述重賽怎麼做，這裡推論它和一般的下一回合一樣：HOST 經 STOP→INIT→START，對我方等同再來一個回合，player 的處理與一般回合間相同（`docs/finals-day-sop.md` §4）。預設不用動，player 偵測到 STOP→INIT 的封包空窗（超過 `ROUND_GAP_TIMEOUT_S`＝2.0 s）會自己重置 agent（SOP §4 註明這是公告版 HOST 的行為，決賽 HOST 沒測過）；要重開 process 時，一樣等舊 player 印出 `[SUMMARY]` 且 `player/STOP` 消失才起新的。SOP §4 已加一句（標 10-22 與 Q36、Q37）。**主辦沒說**：重賽有沒有 3 分鐘窗口、開局（距離、左右、高度、主航向）是否重抽（矩陣 §4.1 第 9 題）、重賽回合是否算進各隊的總回合數（矩陣 §4.1 第 12 題）；P1／P2 不會因重賽更換（推論，Q33 說回合間不再更換隊伍，本檔 :417）。
  - **arena 對照（讀碼，2026-10-22；行號基準同 Q35）**：
    - **勝負：一致**。`arena/referee.py:224-226`：`distance_m < cfg.collision_dist_m`（15.0，`arena/config.py:147`；三維範數 :167；嚴格 <）→ `winner = self._tiebreak()` → `self._finish("collision", winner)`。`_tiebreak`（:101-106）在差 <1e-9 時回傳 `None`＝沒有贏家（平手）。相撞那一幀的分數也算進去（累加 :187-213 先於終止判斷，本檔 :318）。
    - **重賽：不一致，但只差標籤與自動重打**。referee 本身不重賽，只回傳 `winner=None`、`reason="collision"`；逾時的完全等分才會被標成 `void`（:244）。`run_match` 只對 `reason == "void"` 重擲（`arena/match.py:185-191`，上限 `void_reround_max_attempts=5`，`arena/config.py:212`；重擲換 seed `base_seed + attempt*100_000`，`arena/match.py:186`，即重抽開局）。所以相撞等分的局在 arena 裡記成一局完成、沒有贏家：兩邊勝場都不加、`collisions` 加 1（`arena/match.py:198-207`），`tools/compare_agents.py:271-273` 把它算進「平」，不會自動重打。這與本檔 :320（Q31 (3)）和 :491（Q34 第 8 題）記的是同一個差異。
    - **影響評估：不需要改 referee**。(1) 等分機率約為 0（判讀 4），arena 的批次統計幾乎不會碰到；(2) 差別只在結束原因的標籤與是否自動重打，不影響誰勝；(3) `arena/referee.py` 是凍結的程式，改它要使用者明確授權並跑完整回歸（`docs/freeze-manifest-2026-10-09.md:104-109` 記著 10-15 為 Q32 重開過一次）。若將來要補：成本最低的是讓 `run_match` 把 `winner is None` 也當作重擲（不碰 referee）；把等分一律改標 `void` 會改變 `MatchSummary` 的 `collisions`／`kills` 計數與 `arena/rl/env.py:174-175` 的 terminated／truncated 分類，影響面較大，不建議。
    - 測試：`tests/test_referee.py:99-110`（T5 相撞）只檢查勝者是 S_adv 較高的一方，沒有完全等分的案例；以 `void|tiebreak|winner is None` 搜尋 `tests/`，只找到逾時 void 的重擲測試與 `tests/test_compare_agents.py:262` 的雙觸地統計，沒有「相撞且 S_adv 完全相同」的測試。
  - **對我方的意義**：不用改程式。重賽對操作的影響只有 SOP §4 那一句；矩陣的結論不變（`docs/format-decision-matrix-2026-10-21.md` 已補一小段）。相撞局的勝負由 S_adv 決定，平手重賽幾乎不會發生，不能把它當成相撞後的退路（推論）。

## 7（續）Q37（附加於檔尾，避免位移既有行號）

- Q37（LINE，使用者提問、主辦答，使用者 2026-10-22 轉貼；原訊息的日期時間未附，答覆日期不明）：雙方同幀 kill 且優勢分相同——本回合平手並重賽。同一則回覆的第 3 點，整則原文在下面（與 Q35、Q36 相同）。
  - **日期**：2026-10-22。
  - **來源**：主辦 LINE 回覆，使用者轉貼。
  - **提問原文對應**：**使用者本人送出**（送出日期：待補；使用者 2026-10-22 轉貼主辦回覆時一併貼出提問原文），對應**第 3 題**。主辦回覆（下方原文）的第 3 點「同時擊殺且優勢分相同則本回合平手並且重賽」＝該題答「是」（同樣作廢重賽）。這三題是使用者另外送的，不在 `docs/format-decision-matrix-2026-10-21.md` §4.1 的 12 題清單內（12 題是否已送出，仍待使用者確認）。提問原文（逐字，三題同一則；來源是使用者 10-22 的貼文）：

    ```text
    主辦方您好，想請教三個回合勝負判定的邊界情況：

    1. 兩機同時墜毀
    兩機在同一幀高度同時低於 50 公尺，而且兩機距離沒有小於 15 公尺（也就是沒有判定相撞）。這時勝負如何判定？
    (A) 比作戰優勢分，高者勝
    (B) 作廢重賽
    (C) 雙方皆判負
    (D) 其他方式

    2. 相撞後作戰優勢分相同
    兩機距離小於 15 公尺判定相撞後，由作戰優勢分高者獲勝。如果雙方作戰優勢分完全相同，是否比照「時間到」平手的規定作廢重賽？

    3. 同時擊殺且作戰優勢分相同
    雙方在同一幀同時累積滿 3 秒時，由作戰優勢分高者獲勝。這時雙方擊殺時間相同，擊殺分也相同。如果作戰優勢分也完全相同，是否同樣作廢重賽？

    謝謝！
    ```
  - **主辦回覆原文（整則照錄，與 Q35、Q36 相同；本條對應第 3 點）**：

    ```text
    非常感謝細心整理的提問！針對您列出的問題，回覆如下：
    1. 同時墜毀則以優勢分高者勝
    2.相撞後且優勢分相同則本回合平手並且重賽
    3.同時擊殺且優勢分相同則本回合平手並且重賽

    若還有任何實作上的疑問，歡迎隨時提出
    ```

  - **判讀**：
    1. **新資訊**。雙方同一幀都累積滿 3 秒的情形，公告只寫「同時達成擊殺 (極端狀況)-作戰優勢分高者勝利」（`official/pdftxt_pypdf/announcement-0918.txt:181`），沒有等分條款；Q32 第 3 題與「未涵蓋」清單都把雙方同幀 kill 的勝負列為主辦沒講（本檔 :391、:399）。這一點補上等分的那一半：優勢分完全相同 → 平手並重賽。優勢分不同時仍是高者勝（依公告，推論）。
    2. 比的是 S_adv，總分 S 會得到同一結果：雙方 T_kill 相同，`S_kill = W_base × (1 + (300 − T_kill)/300)` 兩邊相等（本檔 :36），S 的差等於 S_adv 的差。
    3. 與同幀優先序（本檔 :378）的關係：觸地、相撞都排在 kill 前面，所以同幀 kill 加（一方或雙方）觸地 → 走觸地規則；kill 加相撞不會同幀（本檔 :319）；kill 與逾時同幀 → kill（Q32 第 4 題 (e)）。只有「雙方都 kill、沒有觸地與相撞」才走這一點。
    4. 等分機率與重賽的操作含義同 Q36 判讀 4、5。雙方同幀 kill 時兩邊的 T_att 都是 180 個 tick（3.0 s，容差 1e-9，W_time 項各 30000 分，相等），S_adv 是否相同只取決於 ΣP_t 與 T_G，這兩項是連續量（Q36 判讀 4 (a)），等分機率同樣約為 0。雙方的錐內累計 tick 數要剛好在同一幀同時到 180，本身就很罕見（推論，沒有統計）。
  - **arena 對照（讀碼，2026-10-22；行號基準同 Q35）**：
    - **勝負：一致**。`arena/referee.py:234-240`：kill 用累積的 T_att（`kill_requires_continuous=False`，`arena/config.py:141`），`kill_a = att_a >= cfg.kill_seconds - 1e-9`（:236）、`kill_b`（:237）；兩邊都成立時 `winner = self._tiebreak()`（:239），完全相同回傳 `None`，`self._finish("kill", winner, t_kill=self.t)`（:240）。
    - **完全等分的結果**：`winner=None`、`reason="kill"`；兩邊的 `s_kill` 都按同一個 `t_kill` 算出且相等（:113-115），`s_total` 的差等於 `s_adv` 的差。
    - **重賽：不一致，但只差標籤與自動重打**（同 Q36）：reason 不是 `void`，`run_match` 不重擲（`arena/match.py:190`）。這種局還會被算成一個 kill 局（`MatchSummary.kills`，`arena/match.py:205`；`tools/compare_agents.py:280` 的 `kill_rounds` 看 `s_kill > 0`），兩邊的 S_kill 也會進平均分（`arena/match.py:208-209`），與主辦說的「該回合不計分」不同。`arena/rl/env.py:156-161` 對這種局回 0.0 獎勵，註解寫「not in spec」；現在主辦已有規定（平手重賽），0.0 的行為與平手一致，註解過時但不影響結果。
    - **影響評估：不需要改 referee**。理由同 Q36（機率約為 0、只影響統計、凍結的程式）。
    - 測試：`tests/test_referee.py:29-46`（T2，單方 kill）、`:203-215`（kill 優先於逾時）、`:218-230`（觸地優先於 kill）；沒有雙方同幀 kill 的測試。
  - **三點合讀：規則對照表**（主辦文字對 arena 現況；引用都是上面各條已列的行號；「公告」＝`official/pdftxt_pypdf/announcement-0918.txt`）：

    | 情形 | 勝負（主辦） | 優勢分完全相同（主辦） | arena 現況（`arena/referee.py`） |
    |---|---|---|---|
    | 相撞（<15 m） | S_adv 高者勝（公告 :184；Q31；Q34） | 平手並重賽（Q34 第 8 題、Q36） | :224-226；等分 `winner=None`、reason `collision` |
    | 雙方同幀觸地 | S_adv 高者勝（Q34 第 7 題、Q35） | 主辦沒說（推論：比照相撞） | :228-232；等分 `winner=None`、reason `crash` |
    | 雙方同幀 kill | S_adv 高者勝（公告 :181） | 平手並重賽（Q37） | :234-240；等分 `winner=None`、reason `kill` |
    | 逾時（對照用） | S_adv 高者勝（公告 :186） | 平手、無效回合、重新開始（公告 :187） | :242-245；等分 reason `void`，`run_match` 重擲（`arena/match.py:185-191`） |

  - **三點合讀：凍結與受影響的地方**：
    - **凍結判讀（推論，依條文；逐條對照 `docs/freeze-manifest-2026-10-09.md:90-94`）**：條件 1 沒有新套件或 exe；條件 2 是 LINE 上的答覆，不是勘誤（比照 Q31、Q32）；條件 3 不是 11/01 賽制公告；條件 4 沒提 state；條件 5 沒有推翻凍結的前提——凍結的回歸沒有針對這三種同幀情形的測試（見 Q35–Q37 各條的「測試」項），arena 的勝負判定與主辦一致。所以 Q35–Q37 **不觸發重開**，也沒有改任何程式；把它們寫進文件屬於「修文件」（同檔 :76）。（Q31、Q32 引的 `:85-91` 現在是 `:90-94`：manifest 後來加了三條允許項而位移，那兩條的文字沒改。）
    - 本檔既有的行這次都沒改，只在檔尾附加。受影響、這次沒改，怎麼補由主對話決定：R8（:29，可補「優勢分相同 → 平手重賽，Q37」）、R10（:31）、R11（:32），以及 :109 的總結；`docs/line-questions.md` 照先例在檔尾加一節（Q34 的摘要在該檔 :84-99，其中 :94-95 已有第 7、8 題）；`docs/improvement-plan-2026-10-21.md:29` 的同幀優先序一行不矛盾，可補等分。
    - 還沒涵蓋：雙方同時觸地且優勢分相同（Q35 判讀 4）；重賽的窗口、重抽、回合計數（Q36 判讀 5）。是否再問主辦，由使用者決定。
  - **對我方的意義**：不用改程式；沒有新的賽日操作，重賽的操作見 Q36 判讀 5。

## 7（續）Q38（附加於檔尾，避免位移既有行號）

- Q38（LINE 群組，主辦管理員 貼出「競賽公告文件勘誤第 4／7／8／9 頁」四張圖；使用者 2026-10-22 轉貼 5 張截圖；**截圖日期未知**，只知道在 2026-10-08 之後，因為 21:03 那句提到「10/8 公告修調」）：公告文件勘誤頁重貼，以及「以官網最新文件為準」的提醒。**不是新規則，也不是新答覆。**
  - **日期**：2026-10-22（使用者轉貼日）；群組訊息時間 20:50–21:03，日期待補。
  - **來源**：LINE 群組截圖（主辦管理員、<redacted>、<redacted> 的對話）。截圖與 sha256 在 `official/line-2026-10-22/`（`README.md` 有逐字對話與每張圖的描述）：`line-chat-errata-repost-full.jpg`（整段對話）、`errata-p4-obs-fields.jpg`、`errata-p7-round-win-conditions.jpg`、`errata-p8-score-formula.jpg`、`errata-p9-ta-aa-norm.jpg`。
  - **對話要點（逐字見 README）**：<redacted> 20:50 連發四則「競賽公告文件勘誤第 4／7／8／9 頁」加四張圖；<redacted> 20:51 回 <redacted>：「其實您只要重新下載一次競賽文件，就會收到最新版」；<redacted> 20:52：「請先參考以上公告內容圖片，官網方面我們會再確認狀態」；<redacted> 21:03：「另請注意計分公式與權重值部分還有再於 10/8 公告修調，請以目前官網供下載之最新競賽文件為準」。起因是 <redacted> 回報「最新公布勘誤的消息，圖片連結損壞」（<redacted> 原話被截斷，截圖上只見前半）。
  - **逐頁要點與判定**（「公告抽字」＝`official/pdftxt_pypdf/announcement-0918.txt`，版別 2026/09/18；「10/08 版」＝`official/package-2026-10-08/ai-pilot-materials-2026-10-08.zip` 內 `AI空戰飛行競賽公告文件_1008.pdf`，sha256 `0d7f2717b39e2b74c6a84f287dd0bec9b109772654825055e5a7374e6e79ba33`，頁眉「版別：2026/10/08」；這份 PDF 抽不出中文字（`pdftotext` 只剩英文與數字），所以 10/08 版的判定是我把第 5、8、9、10 頁轉成圖片目視的結果，解析度低，字樣標「目視」）：
    1. **第 4 頁（表 1 的 ID 12–17）**：紅字是 ID 13 `vc-fps`「本機**校正**空速」、ID 14 `vt-fps`「本機**真實**空速」；ID 15 是 `accelerations/n-pilot-z-norm`「本機飛行員 Z 軸 G 值」。**文件面已反映**：公告抽字 :114-116 已是這些文字；10/08 版第 4 頁（PDF 第 5 頁）目視也是黑字同文。**我們的實作面沒有差異**：`arena/sim.py:59` 讀 `velocities/vc-fps`、`velocities/vt-fps`、`accelerations/n-pilot-z-norm`，G 值取 `n-pilot-z-norm`（`arena/sim.py:604`；`docs/arena-spec.md:395`、:476 的主辦回覆一致）；`docs/bfm-v1-control-reference.md:45-46` 記 vc＝校正空速、vt＝真空速。**本檔沒有逐列記 ICD 的 ID 13、14 兩列**（R12 :33 只談 G 值），這是文件缺口，不影響程式；是否補列，待使用者決定。
    2. **第 7 頁（B. 毀機、C. 積分判定）**：紅字「高度低於 50 公尺即判定為墜毀」「兩機距離小於 15 公尺即判定為相撞」；C. 完全平手（極端狀況）平手（無效回合）該回合重新開始。**已反映**：公告抽字 :183（50 公尺）、:184（15 公尺）、:187（完全平手）；本檔 R9（:30）、R10（:31）；Q31（相撞距離為三維，本檔 :297）、Q34 第 7、8 題（本檔 :456-457、:477-478）。**程式一致**：`arena/config.py:144` `crash_alt_m = 50.0`（`arena/referee.py:228-229` 用 `alt_m < cfg.crash_alt_m`，嚴格 <）；`arena/config.py:147` `collision_dist_m = 15.0`（`arena/referee.py:224` 用 `distance_m < cfg.collision_dist_m`）。10/08 版第 7 頁（PDF 第 8 頁）目視同文，紅字已改成黑字。補一點：公告抽字 :181「同時達成擊殺（極端狀況）-作戰優勢分高者勝利」與 :187 的平手條款，主辦 10-22 回覆（Q35–Q37）又補了相撞與同幀 kill 的等分處理，不在這四頁裡。
    3. **第 8 頁（作戰優勢分）**：公式 `W_time·T_att − W_G·T_G + W_pos·ΣP_t`，**參考值 W_time 2000、W_G 1000、W_pos 10**，紅字是 `P_t`「即時位置優勢指標」與 `ΣP_t`。**公式與 P_t 的說法已反映**：公告抽字 :215、:217、:219（參考值）、:220（即時位置優勢指標）；本檔 R16（:37，「參考值 `W_time=2000, W_G=1000, W_pos=10`」）、Q7（:117，記 09-18 13:16 主辦管理員 的勘誤 p.8、勘誤圖 `official/errata-0918/p8.png`）。**參考值與最終權重有差異，而且這個差異早已記錄**：最終權重是 W_base 30000、W_time 10000、W_G 100、W_pos 1（10/03 預告、官網 10/05 更新，本檔 R15 :36、R22 :43、Q11 :335；主辦「後續不會再做調整」，本檔 :383）；`arena/config.py:37` `official_1003 = (10000.0, 100.0, 1.0)`、`arena/config.py:168` `w_base = 30000.0`。10/08 版第 8 頁（PDF 第 9 頁）目視是「30000／10000／100／1」，括號寫成預計使用值（字樣待查，解析度低），與 <redacted> 21:03 那句「還有再於 10/8 公告修調」一致。所以**截圖的 2000／1000／10 是舊參考值，不是目前的值**；我們用的是最終值，沒有被這四張圖推翻。
    4. **第 9 頁（TA_norm、AA_norm、P(t)）**：`TA_norm`、`AA_norm`＝(90°−|角|)/90°（角 <90°，否則 0），`P(t) = TA_norm × DF + AA_norm × DF`；紅字是「3D」夾角與「Aspect」。**已反映**：公告抽字 :239-240（「3D 夾角」）；本檔 R17（:38，分母 90，主辦 10-04 答覆最終採 90，10/08 新版 HOST 實測也是 90）、R18（:39）；`arena/geometry.py:28`（兩向量的 3D 夾角）、`:124`（`norm_angle_advantage`）。10/08 版第 9 頁（PDF 第 10 頁）目視同式、同文。
  - **這 5 張圖與既有的勘誤圖是同一批內容**：`official/errata-0918/p4.png`、`p7.png`、`p8.png`、`p9.png`（09-18 的勘誤圖）與這次的 `errata-p4/p7/p8/p9-*.jpg` 尺寸相同，縮放到同尺寸後逐像素平均差 0.53–0.66／255（JPEG 重新編碼的程度，2026-10-22 以 PIL 比對，推論為同一批圖；沒有逐位元證據）。所以這四頁沒有任何新的頁面內容。群組貼它們是因為 <redacted> 那邊的圖片連結壞了（推論，依對話）。
  - **判定摘要**：
    - **已反映（4／4）**：第 4、7、8（公式與 P_t 文字）、9 頁的勘誤文字，我們的公告抽字、本檔 R9／R10／R12／R16／R17／R18 與 arena 程式都已一致；50 m、15 m 常數與公告相同（`arena/config.py:144`、`:147`）。
    - **有差異（1 處，已知且已處理）**：第 8 頁的參考值 2000／1000／10 與最終權重 10000／100／1（W_base 30000）不同，我們用最終值（來源見上）。
    - **文件缺口（1 處，不影響程式）**：本檔沒逐列記表 1 的 ID 13、14（校正空速、真實空速）。待使用者決定要不要補。
    - **待查**：(a) 截圖貼出的實際日期；(b) 官網現在下載到的文件版別是否仍是 10/08 版（<redacted> 20:52 說「官網方面我們會再確認狀態」；<redacted> 說重新下載就是最新版；site-watch 在 20:10 時大小未變，見下）——本次沒有連官網重抓，只用 10/08 的下載包（`official/package-2026-10-08/SOURCE.json` 記 2026-10-08 18:21 下載、包的 sha256 `458223858092…`）；(c) 10/08 版 PDF 的中文因抽字失敗，只有目視，若要逐字確認需要 OCR 或截圖比對。
  - **「以官網最新文件為準」的提醒與 site-watch 的關聯**：2026-10-09 起官網監看改成「監看勘誤、hotfix、Q&A 與 11/01 賽制公告」，11/01 升頻（`TASK-STATE.md:1267`）；監看腳本 `runs/site-watch-2026-10-05/site_watch.py` 比對 `/competition`、`/news`、首頁的內嵌 JSON 與可見文字，並看資料包下載連結回報的檔案大小（`runs/site-watch-2026-10-05/README.md:10`）。所以文件若在官網被換版且大小改變，會報 `CHANGED`；新公告文字也會被可見文字比對抓到。`runs/site-watch-2026-10-05/watch.log` 的 10-22 紀錄（讀檔）：12:10 與 20:10 兩次排程都報 `CHANGED`，變的是研討會資料包 materials 26 與新聞列表（10-22 的論壇報名公告），AI 飛行員資料包（materials-39）的 HEAD 回報 `content-length` 仍是 27617313，與 10/08 包相同（`watch.log` 的 20:10:02 那幾行）。但 20:10 早於群組這幾則訊息（20:50–21:03），之後官網有沒有換文件，這份 log 沒有證據，**待查**；而且只比大小，換了內容但大小相同的文件抓不出來。群組這幾句話等於提醒：11/01 前要再下載一次官網文件、對照第 4、7、8、9 頁與計分權重（本檔 §7 與 `docs/format-decision-matrix-2026-10-21.md` §3 的 11/01 checklist）。
  - **對我方的意義**：不用改程式，不觸發凍結重開（沒有新套件或 exe、不是新的勘誤內容、不是 11/01 賽制公告；比照 `docs/freeze-manifest-2026-10-09.md:90-94` 的條件，推論）。主要動作只有兩個：11/01 前（或官網確認狀態後）重新下載官網文件，確認版別與權重沒有再變；若要補文件，可在 R12 附近補 ICD 的 ID 13、14。

## 7（續）Q39（附加於檔尾，避免位移既有行號）

- Q39（LINE 群組；使用者 2026-10-25 晚轉貼文字，群組訊息日期沒寫，推定為 2026-10-25）：誰要到現場。
  - **原文（照錄）**：
    > 19:23 <redacted>：主辦方您好 請問比賽當天需要所有成員都到現場嗎？還是只要操控電腦的人到現場就好？
    > 21:40 <redacted>：我們鼓勵所有選手到現場，但如果只有電腦操控人員來，他個人必須有能力排除自己的連線問題，主辦單位不會介入。
    > 21:42 <redacted>：好的 謝謝答覆🙏 所以比賽當天流程是甚麼 不用報告嗎
  - 「<redacted>」是不是我方，轉貼裡看不出來（待使用者確認）。21:42 的追問（流程是什麼、要不要報告）**截至轉貼時主辦還沒回**。
  - **判讀**：
    1. 不強制全員到場，只操控人員到也可以。
    2. **連線問題由現場人員自己排除，主辦不介入。** 這和公告的檢入規則一致：連線測試失敗就由下一組遞補，見公告抽字 :253 與下一頁。實際意思是：現場的人必須能獨立處理網路線、轉接器、靜態 IP、port、player 啟動與故障排除，不能靠主辦。
    3. 「要不要報告」：公告 §四「競賽流程」（公告抽字 :245 起）只有九步，依序是分組、抽籤、檢入、初始化、回合開始、回合過程、回合終止、回合切換、賽局結束，**沒有簡報或口頭報告的步驟**；全文也搜不到「簡報」。但這只是「公告沒寫」，不等於主辦確認不用報告。最終以主辦對 21:42 追問的回覆與 11/01 賽制公告為準（待查）。
  - **對我方的意義**：不用改程式。賽日文件要確認三件事：
    - 到場的人能獨立照 `docs/finals-day-sop.md` 與 `docs/static-ip-sop.md` 排除連線問題。
    - 網路線與 USB-RJ45 轉接器一定要帶，並且在家先測（SOP :103-106）。
    - 主辦回覆「報告」問題後要補記。
