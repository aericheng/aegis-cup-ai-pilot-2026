# 設計數據包（2026-10-05）

> 用途：供使用者自行設計控制架構與實驗計畫。本檔**只有數據與出處**，不含設計建議。
> 來源：2026-10-05 五份盤點（規則版本史／物理極限／對手矩陣／感測安全預測器／f16.xml FCS），每筆附 `檔案:行號`，路徑相對專案根目錄。數字未改寫；文件間口徑不同或互相衝突的，在 §5 並列，未調和。
> 全矩陣口徑：18 對手 × 3 距離 × 10 局 × seed 0 = 540 局；配對同 seed 同局序；bootstrap 10000 次 seed 0（`tools/compare_matrices.py:27-52`）。
> **2026-10-05 晚間補記：飛機換了。** 主辦公告下一版 HOST 起落架收起、每步鎖滿油（`docs/arena-spec.md` Q21、Q22），`ArenaConfig` 的預設已跟著改。本檔所有模擬量測（開局重量、開環響應、閉環掃描、速度上限與能量表、對手矩陣、速度下限統計）都是在**舊飛機**（起落架放下、燃油 3,000 lb 起逐步加滿）上量的，數字沒有更新。新舊差異與哪些數據要重量，見 `docs/physics-fuel-gear-impact-2026-10-05.md`。

---

## 1. 賽局常數（目標函數相關）

| 項目 | 值 | 出處 |
|---|---|---|
| 決策／模擬頻率 | 60 Hz | `arena/config.py:164`；`docs/arena-spec.md:40` |
| 回合長度 | 300 s | `config.py:41` |
| 攻擊錐 | 半角 1.0°，152.4–914.4 m（500–3000 ft） | `config.py:97-99` |
| 擊殺 | 累積 3.0 s（180 tick），出錐不歸零，回合立即結束 | `config.py:102-103`；`arena-spec.md:27,111` |
| 墜毀／相撞 | 高度 <50 m 判負；距離 <15 m 相撞（優勢分高者勝；0919 host 無此判定，10/05 新版加） | `config.py:106,109`；`arena-spec.md:30,131` |
| 9G | `|G|>9` 秒數只扣分，正負皆算，無負 G 門檻 | `config.py:113-114`；`arena-spec.md:32,124` |
| 邊界 | 無水平邊界、無高度上限 | `config.py:119` |
| 計分 | `S = S_adv (+ S_kill)`；`S_kill = 30000×(1+(300−T_kill)/300)`；`S_adv = W_time·T_att − W_G·T_G + W_pos·ΣP_t`，preset `official_1003`＝(10000,100,1)、`announced_ref`＝(2000,1000,10)；2026-10-06 主辦確認：新版 HOST 依 W_base=30000、W_time=10000、W_G=100、W_pos=1 與此 S_kill 公式計算，ΣP_t 為 60 Hz 逐格純加總、不乘 1/60 s（W_pos 直接乘在總和上；`docs/arena-spec.md` Q23、Q24）。`announced_ref` 只供對照。 | `config.py:19,31-35,130`；`arena-spec.md:34-37,42` |
| P_t | `norm(TA)·DF + norm(AA)·DF`，`norm(a)=(90−|a|)/90`（|a|<90 才非 0），分母 90 定案 | `config.py:127-129`；`arena-spec.md:37,133,544` |
| DF（m，左閉右開） | <150→0.1；150–500→1.2；500–1500→1.0；1500–3000→0.5；≥3000→0.1 | `arena/geometry.py:103-113`；`arena-spec.md:39,120` |
| 勝負優先序 | 墜毀 > 相撞 > 擊殺 > 時間到（比優勢分） | `docs/brief-predictor-controller-2026-10-04.md:102` |
| 初始幾何 | 同高度 10,000–20,000 ft 隨機；兩機 CAS 340 kt；beam（航向互差 180°、t=0 TA=AA=90°）；側向 3k/6k/9k ft 隨機 | `config.py:44-80`；`arena-spec.md:22-25,114` |
| 主機對 action | 不平滑、不限速率、不 deadband、不 Mach 夾限；缺包沿用上一筆；多筆取最新 | `arena-spec.md:121,127`；`docs/line-questions.md:40` |
| 賽制 | 至少 BO3；回合間 3 分鐘可換程式；淘汰賽以回合定勝負 | `line-questions.md:42`；`arena-spec.md:41,130-131` |
| 10/05 變動 | 新公告＋新 host，權重與相撞判定要重做 parity | `TASK-STATE.md:569` |

---

## 2. 感測層數據

### 2.1 觀測向量（26 × float64，`arena/sim.py:42-52`；官方 `player1_Loadmodel.py:59-86`）

| idx | 項目 | 單位／慣例 |
|---|---|---|
| 0–2 | own lat／lon／alt_ft | deg／deg／ft（海平面） |
| 3–5 | own roll／pitch／yaw | deg；roll ±180（倒飛不連續）、pitch ±90、yaw 0–360 |
| 6–8 | own vn／ve／vd | ft/s NED；vd 正＝下降 |
| 9–11 | own p／q／r | rad/s |
| 12–13 | own vc／vt | ft/s（CAS／TAS） |
| 14 | own nz | host 慣例：平飛≈+1、拉桿更正（與 raw JSBSim 反號） |
| 15–17 | own u／v／w | ft/s 機體軸 |
| 18–19 | own alpha／beta | deg |
| **20–22** | **enemy lat／lon／alt_ft** | 位置 |
| **23–25** | **enemy vn／ve／vd** | ft/s NED 速度向量 |

- 敵機**沒有**姿態、角速度、α/β、G、空速（`sim.py:64-67`）。裁判算 AA 用敵機真實姿態軸；由速度向量推估的差值＝敵機 α/β，文件記「通常 2–10°」（`brief-predictor-controller:57-58`）。
- 場地原點 `_ORIGIN_LAT_DEG=25.328313, _ORIGIN_LON_DEG=121.216911`（`sim.py:80-90`）。arena 內 NED 原點以本機位置每 tick 重算（`docs/bfm-v1-control-reference.md:143,148`）。

### 2.2 精度與時序
- arena 內 obs 為 float64（`bfm-v1-control-reference.md:27`）；官方 host 路徑 `player1_Loadmodel.py:291` 轉 float32：距離 ulp 約 0.21／0.78 m，Vc 量化放大約 47 m/s（`docs/env-analysis.md:388-396`）；540 配對中 113 局動作分岔、112 局軌跡分岔，198 次 kill 全在無分岔局（`docs/merge-preserve-v2-eval-2026-10-04.md:429-434`）。
- CSV 同列 obs 比裁判欄（distance_m、ta_a_deg）早 1 tick（`docs/analyze-modes.md:39-50`）；TA 重算誤差中位 0.072°、p99 0.350°（`docs/cone-exit-analysis.md:73-75`）。
- 主機 hold ticks（socket-timeout 輪詢）：09-19 局 69.9%、09-26 局 96.2%，文件記為正常現象（`docs/e2e-official-host.md:60,278`；`docs/player-client.md:107`）。官方 UDP 實際送包頻率未驗（`env-analysis.md:403-405`）。

### 2.3 敵機預測器（離線評估，540 round side a，`docs/predictor-kinematic-eval-2026-10-04.md`）
- 三種：hold_last（零階）、cv（等速）、kinematic（差分速度得加速度、EMA α=0.2、等加速度外推；`tools/predictors/kinematic_predictor.py:36-41,56-60`）。
- perp 誤差改善（kin 相對 hold／相對 cv）：1 s 99.7%／90.8%；2 s 99.1%／86.8%（P90：88.1%／79.1%）（`:20-23`）。
- 2 s perp 中位（hold／cv／kin，m）：bfm_v0 357.54／30.93／6.16；official_sac 261.71／33.39／10.40；turn_r4g 300.13／12.31／1.70（`:25-46`）。
- 壓力（drop 5%＋delay 2 tick）：kin 相對 cv 降到 1 s 54.3%／2 s 80.6%，惡化幾乎全來自 delay（`:65-95`）。
- **已接入一條控制律、未接入 RL**：`geometric_intercept=True`（預設關閉）時，`arena/agents/bfm_v1.py` 的 `_BfmV1Core.reset()` 建立 kinematic `Predictor`、`act()` 每 tick `update`、`_hook_geometric_intercept` 內 `predict`；RL 特徵沒有用它（`arena/rl/features.py` 無 Predictor）。

---

## 3. 執行層／受控體數據

### 3.1 模型內建 FCS（`AirCombat_Train_Test/aircraft/f16/f16.xml`，1943 行，F-16A Block-32，JSBSim 1.3.1；與 `official/` 版逐位元組相同）

> 2026-10-05 深夜補記：模擬實際載入的是 pip 套件內附的 `.venv/Lib/site-packages/jsbsim/aircraft/f16/f16.xml`（官方 `jsbsimFdm.py:52` 用 `jsbsim.FGFDMExec(None)`），不是上面這一份。兩份只差檔頭寫法、空白與飛行員質點 `<location>` 標籤的一個 `name` 屬性，內容相同、套件那一份的行號少 1（`docs/physics-fuel-gear-impact-2026-10-05.md` §3.1）。本節的行號是照 `AirCombat_Train_Test/` 這一份寫的。

四個指令進模型後的路徑（元件順序照 XML）：

**Roll**（:354-491）
`fcs/aileron-cmd-norm` → 誤差＝cmd − 0.31821·p_aero（:357-369）→ PID kp 3.0／ki 0.0005／kd −0.00125（vc<20 kt 關）（:376-389）→ PID 輸出＋原始 cmd，clip ±1（:391-398）→ `fbw-override` 直通分支（:412-417）→ **kinematic 全行程 0.3 s**（:419-432）→ **mach 排程增益：M0→1.0、M1→0.15（兩點表）**（:434-443）→ 左右副翼 ±0.375 rad≈±21.5°（:473-489）

**Pitch**（:493-672）
`fcs/elevator-cmd-norm`＋pitch-trim → **clip [−1, +0.44]**（註解：9G 正／4G 負限制器）（:516-528）→ **alpha 排程增益：−0.5236 rad→0、−0.5→0.11、0→1.0、0.5→0.11、0.5236→0**（:539-551）→ 誤差＝排程後 cmd ＋ 6.2·q_aero − 0.020·(nz − cosθcosφ)（:502-514,560-580）→ PID kp 0.3／ki 0.025／kd 0，clip ±1（vc<5 關）（:587-604）→ 排程後 cmd ＋ alpha-limiter（α_rad×1.0472）＋ PID，clip ±1（:554-557,610-618）→ `fbw-override` 直通（:623-628）→ **kinematic 0.3 s**（:630-643）→ ±0.436 rad≈±25°（:645-652）→ 水平尾差動 ＝ elevator ± aileron，clip ±0.436（:654-670）

**Yaw**（:674-763）
`fcs/rudder-cmd-norm` ＋ r_aero×gain(vg)（**80 fps→0、100→15、150 fps→100**）＋ 0.25·ny（:676-702）→ PID kp 0.1055／ki 1e-5／kd 5e-5（vc<10 關）（:709-727）→ cmd＋trim＋PID，clip ±1（:729-737）→ **kinematic 0.4 s**（:739-752）→ ±0.524 rad≈±30°（:754-761）。無 fbw-override。

**Throttle**（:859-867）
`fcs/throttle-cmd-norm`×2 → `throttle-pos-norm ∈ [0,2]`。XML 內無後燃判斷；「pos>1 切 AugThrust」屬 JSBSim 核心行為，**未在本專案實測驗證**。引擎 `Engines/F100-PW-229.xml`：milthrust 17,800 lbf（:4）、maxthrust 29,000（:5）、augmented=1／augmethod=2（:14-15）、MilThrust 表 mach×density-alt（:42-58）、AugThrust 表到 M2.6（:60-82）。

**其他**：無 `<rate_limit>`／`<lag_filter>`，速率限制全靠 `<kinematic>`；無自動配平；LEF ±25°／3 s（:833-853）；減速板 0–60°／1 s（:912-919）；氣動 alpha 表 −10°～+45°、不外插（:536-537）；無獨立失速元件。

### 3.2 質量與幾何（`f16.xml:37-83,270-298`）
S=300 ft²、b=30 ft、c=11.32 ft；Ixx/Iyy/Izz/Ixz = 9,496／55,814／63,100／−982 slug·ft²；空重 17,400 lb；飛行員 230 lb；內油 2×3,486 容量、起始各 1,500；外掛起始 0。起始總重（計算值）＝17,400＋230＋3,000＝20,630 lb。

### 3.3 實測開環響應（只有一個飛行條件：~340 kt trim、throttle 0.5；`arena/agents/directions.py`）
| 指令 | 持續 | 結果 | 出處 |
|---|---|---|---|
| aileron +0.5／−0.5 | 1 s | p = +1.18／−1.24 rad/s | :12-13 |
| elevator −0.5 | 1 s | theta +8.33° | `bfm-v1-control-reference.md:71` |
| rudder +0.5 | 1 s | r −0.005 rad/s、psi −0.32°、beta +0.30°、phi +0.01° | :31 |
| rudder +1.0 | 1 s | psi −0.51°、beta +0.47°（無 phi 欄） | :33 |
| rudder +0.5 | 3 s | psi −0.62°、beta +0.42°、phi −1.06° | :34 |
| rudder +1.0 | 3 s | psi −0.96°、beta +0.65°、phi −1.67° | :35 |
文件原文：「yaw rate washes out (r at 3 s ~1/3 of 1 s)…Only this one flight condition was probed」（:37-39）。
**未量**：滿舵滾轉速率與上升時間；elevator→nz／q 的時間常數；其他空速／高度；作動器速率實測；油門→推力實測。

### 3.4 現行結構（0929b）下的閉迴路掃描（結構改了即不適用）
- 現行 fine 段：TA<3° 時 target_g = 1.3＋TA/3×1.2；elevator = 0.3×(nz − target)＋g_loop_v3（TA<1.5° 衰減＋0.8q）；roll_kp 依 TA/3 在 1/120～1/90 內插（`arena/agent_spec.py:27-31`；`bfm_v1.py:82-91`）。
- **P 掃描**（`runs/sweep-kp-2026-10-04/sweep.md:7-12`，host_p2 9000 ft）：

| elev_g_kp | 0.3 | 0.6 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| elevator 中位 | −0.80 | −0.39 | −0.27 | −0.14 | −0.03 | −0.00 |
| 舵面飽和 | 0% | 4% | 16% | 48% | 80% | 86% |
| \|az\| 中位 | 1.40 | 1.07 | 1.12 | 1.13 | 1.34 | 1.15 |
| az std | 1.37 | 1.35 | 1.35 | 1.42 | 1.59 | 1.46 |
| TA 中位 | 2.22° | 2.09° | 2.07° | 2.06° | 2.21° | 2.08° |
| TA≤1° | 7% | 10% | 10% | 10% | 10% | 12% |
- **D 掃描**（`sweep-kd:7-12`）：fine_kd 0／0.8／3.2／6.4 → 飽和 41／38／27／17%；TA 中位 2.16／2.15／2.06／1.98°；turn_r2g 6000 全 0/3 殺。
- **roll_kp 掃描**（`sweep-rollkp:7-21`）：名目 0.004167／0.016667／0.066667 → 有效 0.0087／0.0127／0.0271；|roll_err|>45° 時間 43–73%、不隨名目增益單調改善；副翼飽和(fine) 32–56%。
- **rudder_az_kp 掃描**（`sweep-rudder:7-24`）：host_p2 方向舵飽和 56–64%；turn_r2g 86–87%、kp 8 擊殺 1/3（kp 0 為 3/3）。
- **fine 段殘差 nz − target_g 中位**：V2 −0.68（59,730 tick，TA 中位 2.62°，nz 與所需 G 相關 0.400）；V2+PI −0.32（TA 中位 1.75°，相關 0.056）（`runs/analysis-bottlenecks-2026-10-04/summary.md:3-7`；`-pi/summary.md:3-7`）。所需 G 1.6–1.8 桶（32,151 tick）TA≤1° 占 0%（`:9-20`）。
- **H5**（bfm_v0 對 safe_official_sac，`bfm-v1-diagnosis.md:92-104`）：target_g 中位 3.4–6.05 vs 實際 G 中位 2.18–2.77，落差 1.36–2.38 G，elevator 飽和僅 0.4–2.3%。
- PI 律：擊殺 226:226（+0，CI[−11,+11]）、錐內 +57.4 s；閘門 FAIL（rl_v2 3000 ft r7 相撞 14.96 m）（`fine-pi-eval:17-18,48-49`）。

### 3.5 速度／能量
- **v_max(h)**：16 高度全油門配平 1200 s 量得；1000 m 328.2 m/s、12000 m 448.9 m/s（Ma 1.521）（`docs/diagnosis-speed-ceiling-2026-10-04.md:110-157`）。遠距 tick（n=9,105,486）v/v_max 中位 **0.630**、p10/p90 0.331/0.924、≥0.95 占 4.74%（`:16-19,174`）。
- 按對手類（`:203-226`）：

| 類別 | TAS 中位 m/s | CAS kt | v/v_max | 油門中位 | \|nz\| 中位 | Es 趨勢 m/s |
|---|---|---|---|---|---|---|
| safe_official_sac | 256.7 | 426.8 | 0.707 | 1.00 | 2.51 | −5.37 |
| self | 177.4 | 308.3 | 0.503 | 1.00 | 3.20 | −12.50 |
| host_p2 | 246.5 | 401.1 | 0.672 | 0.66 | 2.23 | +3.85 |
| turn 盤旋靶機 | 154.0 | 191.0 | 0.365 | 1.00 | 1.48 | +17.63 |
| 其他靶機 | 335.4 | 550.6 | 0.910 | 1.00 | 1.35 | +20.59 |
- 油門使用（(c) 類 n=356,113，`docs/diagnosis-0929b-energy.md:61-75`）：中位 1.0、=1.0 占 59.3%、<0.5 占 4.6%。現行 `station_base_throttle=0.5`（`bfm_v1.py:96-102`）；host_p2 油門 0.390（`host_p2.py:94-99`）。
- A−B 地速（(c) 類，`energy:94-106`）：0.9–1.5 km +15.2；1.5–3 km +4.0；3–5 km +4.3；>5 km +1.8 m/s；整體 +6.3（p10 −25.7）。
- 帶內 vt（`docs/funnel-cas340-2026-10-04.md:217-218`）：A 444 kt／B 392 kt。
- Es 交會前後（`runs/analysis-es-merge-2026-10-04/summary.md:18,33,123,153`）：vs bfm_v0 dh −2439 m、dEs −2661；vs official_sac +150／−200；vs turn_r2g +8739／+7612；vs turn_r6g −1988／−1760（throttle 0.85、nz 4.61）。
- turn_r4g 單局交會（`merge-preserve-v2-eval:379-387`）：merge 時 h=6323 ft、v=128.8 kt、Es=7300；60 s 前 h=3970、v=240.5、Es=6705。
- **未量**：失速速度；轉彎率對空速曲線（持續／瞬時）；推力對油門／馬赫／高度實測；AB 門檻實測。

### 3.6 安全層（`arena/agents/safety.py`；稽核 `docs/safety-audit-2026-10-04.md`）
- 優先序 ground > g_limit > min_speed（:82-152）。門檻：floor 600 m、look_ahead 5 s、recover 200 m、ground_pull_g 8.0；g_soft 7.0／g_hard 8.5；min_speed 180 kt、elevator ±0.3，merge_break 時讓位（:53-67,139-146）。
- 介入成本（750 side-round、11.56M tick，`safety-audit:62-90`）：

| 守衛 | tick 占比 | 吃掉進錐秒數 |
|---|---|---|
| ground | 1.882% | 3.08 s |
| g_limit | 0.105% | 0 s |
| speed_floor | 9.833% | **863.12 s**（turn_l2g 399.60、rl_v3 245.23、rl_v2 168.18、safe_official_sac 43.85） |
| speed_floor_yield | 0.011% | 0.80 s |
- 敏感度（1140 局）：min_speed 160 vs 180 擊殺差 CI 含 0（McNemar p=0.864）；floor 800 → 1 相撞（`:9-13,157-178`）。極值：最低高度 228.25 m、46/750 局 <600 m；max|nz| 8.78；最小距離 34.60 m（`:98-109`）。
- ground 接管後再 6.5–8.8 s、再掉 650–1936 m（中位 986 m）才觸底（`docs/diagnosis-0929b-safety.md:38-48`）。
- 180 kt 這個數字的最初推導未在文件找到（`safety.py:43-52` 只有增益史）；g_soft／g_hard／look_ahead／recover／ground_pull_g 未掃描。

---

## 4. 決策層／幾何與戰況數據

### 4.1 缺殺分布（V2+PI，540 局）
| 組 | 對手 | 局數 | 擊殺 | 缺 |
|---|---|---|---|---|
| 不看我方的靶機 | climb_spiral、dive_spiral、host_p2、speed_cycle、vertical_s、weave_p8、weave_p16 | 210 | 210 | 0 |
| 定高持續盤旋 | turn_l2g、turn_r2g、turn_l4g、turn_r4g、turn_r6g | 150 | 5 | 145 |
| 會反應的同儕 | bfm_v0、self、rl_v1、rl_v2、rl_v3、official_sac | 180 | 11 | 169 |
（由 §4.2 表加總；分類沿用 `docs/opponent-matrix-2026-10-04.md:35-53`。）

### 4.2 逐對手戰績（30 局；kill／cone_any；來源 `docs/geometric-intercept-v2-eval-2026-10-04.md:17-34`、`docs/fine-pi-eval-2026-10-04.md:25-42`）
| 對手 | 0929b | V1 | V2 | V2+PI | cone_any 0929b/V1/V2/V2+PI | V2+PI 按 3k/6k/9k |
|---|---|---|---|---|---|---|
| bfm_v0 | 0 | 0 | 0 | 0 | 2/3/6/8 | 0/0/0 |
| self | 0 | 0 | 0 | 0 | 0/0/0/1 | 0/0/0 |
| rl_v1 | 1 | 0 | 0 | 0 | 3/0/1/1 | 0/0/0 |
| rl_v2 | 3 | 5 | 12 | 3 | 8/25/25/22 | 0/1/2 |
| rl_v3 | 1 | 4 | 3 | 7 | 12/22/17/20 | 1/2/4 |
| official_sac | 2 | 3 | 2 | 1 | 10/12/7/7 | 1/0/0 |
| turn_l2g | 0 | 0 | 1 | 3 | 20/19/16/30 | 0/1/2 |
| turn_r2g | 0 | 1 | 2 | 2 | 2/2/3/19 | 0/1/1 |
| turn_l4g | 0 | 0 | 0 | 0 | 0/0/0/0 | 0/0/0 |
| turn_r4g | 0 | 0 | 0 | 0 | 0/0/0/9 | 0/0/0 |
| turn_r6g | 0 | 0 | 0 | 0 | 0/0/0/7 | 0/0/0 |
| host_p2 | 22 | 25 | 26 | 30 | 30/30/30/30 | 10/10/10 |
| climb_spiral | 27 | 30 | 30 | 30 | 27/30/30/30 | 10/10/10 |
| dive_spiral | 30 | 30 | 30 | 30 | 30/30/30/30 | 10/10/10 |
| speed_cycle | 30 | 30 | 30 | 30 | 30/30/30/30 | 10/10/10 |
| vertical_s | 27 | 30 | 30 | 30 | 28/30/30/30 | 10/10/10 |
| weave_p8 | 28 | 30 | 30 | 30 | 28/30/30/30 | 10/10/10 |
| weave_p16 | 27 | 30 | 30 | 30 | 28/30/30/30 | 10/10/10 |
| **合計** | **198** | **218** | **226** | **226** | | |
閘門：0929b／V1／V2 540 局 0 墜 0 撞；V2+PI 1 撞（rl_v2 3000 ft r7）。V2+PI 對靶機擊殺數不變但擊殺時間延後 8–42 s（`fine-pi-eval:59`）。

### 4.3 對手定義（`arena/agents/targets.py`、`host_p2.py`、`agent_spec.py`）
| 對手 | 反應我方 | 行為與參數 | 出處 |
|---|---|---|---|
| turn_l2g／r2g | 否 | 定高 ±60° 坡度、target_g 2.0；g_kp 0.3／kd 0.6／ki 0.05 | `targets.py:233,237` |
| turn_l4g／r4g | 否 | ±75.52°、target_g 4.0 | `:238,234` |
| turn_r6g | 否 | +80.41°、target_g 6.0、g_kp 0.6／kd 0.7／ki 0.15；先卸載 4.5 s 再拉；實測穩定 5.67–5.69 G、最低高度 ≥6300 ft | `:247-251`；`opponent-pool.md:67` |
| climb_spiral／dive_spiral | 否 | ±30° 坡度，±15 ft/s，上限 30000／下限 4000 ft | `:256-263` |
| weave_p8／p16 | 否 | 水平 S，振幅 35°，週期 8／16 s | `:265-266` |
| speed_cycle | 否 | 直飛，速度正弦 ±60 kt，週期 20 s | `:268` |
| vertical_s | 否 | 翼平，高度正弦 ±1500 ft，週期 30 s | `:270` |
| host_p2 | 否 | 定高定速 ±60° 坡度，每 20 s 擲左右；油門 0.390；擬合坡度均值 57.4° vs 真實 39.0°、真實 std 21–30° vs 重現 5–7° | `host_p2.py:94-99`；`opponent-pool.md:44-55` |
| bfm_v0／self／official_sac | 是 | 規則式 v0／候選自打／官方 SAC（無 SafetyWrapper） | `opponent-pool.md:22-25`；`official_sac.py:34-44` |
| rl_v1／v2／v3 | 是 | 0929b＋自家 RL checkpoint（非外隊） | `agent_spec.py:43-51` |

### 4.4 逐對手幾何量測
- `docs/opponent-matrix-2026-10-04.md:41-46`（0929b）：

| 對手 | 帶內時間 | 最近距離中位 | 帶內 TA 中位 | vt 我／敵 m/s | speed_floor |
|---|---|---|---|---|---|
| turn_l2g | 40.4% | 673 m | 5.3° | 221／205 | 11.3% |
| turn_r4g | 2.9% | 2037 m | 6.2° | 147／159 | 31.4% |
| turn_r6g | 15.5% | 369 m | 73.0° | 138／141 | 16.3% |
| host_p2 | 80.2% | 220 m | 2.7° | 211／210 | 0% |
- 視線效率中位（遠距 tick，`diagnosis-speed-ceiling:239-250`）：safe_official_sac 0.957；**self 0.019**；host_p2 0.985；**turn 靶機 0.617**；其他靶機 0.9995。excess_speed 中位：self 183.2、turn 58.59、host_p2 3.58 m/s。拉開子集效率：safe_official_sac 0.375（拉近 0.983）、self −0.398、host_p2 −0.042（`:254-273`）。
- 時間預算（`:279-290`）：遠距占局時間中位 safe_official_sac 85.9%、self 87.4%、host_p2 18.8%、**turn 靶機 96.7%**；720 局 82.6% 時間 >914 m，其中 36.7% 在拉開。V2 每局平均 179.4 s 太遠（0929b 201.4 s）（`analysis-bottlenecks/summary.md:44,88`）。
- turn_r4g（analyze-modes，60 局）：speed_floor 0.314、fine 0.0318、53 局從未進帶（`runs/analysis-modes-2026-10-04/turn_r4g/report.md:13-26,104`）。turn_l2g cone_exit 3 s 窗 closure 中位 −3.07 m/s、speed_floor frac 1.00（`docs/turn-and-peer-diagnosis-2026-10-04.md:210-215`）。
- 文件原文診斷（`opponent-matrix:48-53`）：turn_l2g「20/30 局進過錐，卻沒有一局累積到 3 秒」；turn_r4g「幾乎進不了帶（2.9%）…我方速度比目標還慢，約 1/3 tick 由 speed_floor 接管」；turn_r6g「會進帶，但帶內 TA 中位 73°」（bfm_v0 對 r6g 帶內 45.9%、TA 中位 12.6°）；同儕「輸 11/30、15/30、6/30 全是時間到比優勢分輸」；混淆因素「左轉只有 2G、右轉只有 4G／6G，方向和 G 值綁在一起」。

### 4.5 錐內保持／離錐（safe_official_sac 60 局，`docs/cone-hold-analysis.md`；`docs/cone-exit-analysis.md`；`docs/diagnosis-0929b-tracking.md`）
- 擊殺局（11）錐內 tick 中位 180、段數 5、段長中位/p90/max 0.425/1.25/2.617 s；非擊殺局（49）44 tick、1 段、0.300/0.75/1.217 s（`cone-hold:25-28`）。
- 離錐原因：純 TA 超 1° **100%**，距離 0%（`:97-103`）。
- 離錐型態（舊 104 次→0929b 183 次）：穿心 43.3%→24.6%；側漂 28.8%→37.2%；目標在機頭上 5.8%→10.4%；G 不足 1.0%→6.0%（`tracking:255-263`）；穿心 66% 以俯仰為主（`cone-exit:59-60`）；擊殺局與非擊殺局型態分布幾乎一樣（`:40`）。
- 帶內 TA 直方（擊殺／非擊殺）：0–1° 4.6／1.1%；1–2° 6.0／2.9%；2–3° 5.5／3.9%；3–5° 14.0／9.8%；5°+ 69.9／82.3%（`cone-hold:129-133`）。帶內 >30° 分箱占最大 32.6%（`funnel-cas340:160-168`）；離錐時目標方位 side 44–46%、below 29–33%、above 23–24%（`:187-202`）。
- TA≤1° 的 tick 96.19% 距離在帶外，全部太遠（`tracking:108-135`）。「角度對但距離不合格」最長段中位 7.37 s、p90 16.0 s、最長 104.9 s，closure 中位 +29.1 m/s；「為何在收進 914 m 前結束，未量測」（`energy:164-178`）。
- 卡點三類（`tracking:57-89`）：(a) 整局 TA 從未 <5°；(b) 曾 <5° 未 ≤1°；(c) 曾 ≤1° 未滿 3 s。bfm_v0 90 局 7/42/41；safe_official_sac 360 局 kill 102、(c) 258。

### 4.6 模式占比（現行狀態機）
- 全 tick token（`funnel-cas340:220-230`）：fine 19.85%、coarse 72.33%、speed_floor 4.61%、alt_no_dive 13.53%。
- (a)/(b)/(c) 類（`tracking:150-154`）：fine 0／1.14／17.6%；coarse 94.4／89.6／75.9%；speed_floor 4.83／7.04／2.69%。
- self 情境 chattering `coarse<->safety:speed_floor` 2027 次（`runs/analysis-modes-2026-10-04/self/report.md:76-88`）。

### 4.7 RL 嘗試（`TASK-STATE.md:362-487`）
RL-V1（1M 步）、V2（2M）、V2@1.8M、V3（2M＋EvalCallback）全 REJECT：kill 0 vs 56；V2 speed_floor 占 67.9% tick（vc 中位 172 kt）；V3 1 墜 2 撞。封存理由：gamma 0.99@15 Hz 視野 ~6.7 s；訓練 beam 僅 10%。

---

## 5. 文件間口徑不同／互相衝突（並列，未調和）
| 項目 | 數字 A | 數字 B | 說明 |
|---|---|---|---|
| 「指著拉開」我−敵速度中位 | V2 −28.0 m/s（`analysis-bottlenecks/summary.md:44`） | 0929b −15.8（`:88`）；(c) 類 A−B 整體 +6.3（`energy:94-97`） | 子集定義不同 |
| GI 介入占太遠比例 | V2 85% | 0929b 0% | 同上來源 |
| speed_floor 占比 | (c) 類子集 0.22%（`energy:144`） | 全 tick 4.61%／1.36%（`funnel:227`）；稽核 9.833%（`safety-audit:66`） | 分母不同 |
| 離錐型態分母 | 非擊殺 81 局 183 次 | 全部 302 次（`q2_summary_0929b.json:17-44`） | 分母不同 |
| es-merge 排除數 | 368/322 | 498/582 | 兩次分析 |
| 帶內 TA 中位（turn_r6g） | pooled-tick 6.5° | round-level 72.8° | `turn-and-peer:154-160` |
| fine 殘差 tick 數 | 59,730 | 59,713 | 兩腳本重算 |

---

## 6. 未量測總表（按層）
**受控體**：滿舵滾轉速率與上升時間（只有 ±0.5）；elevator→nz／q 時間常數（只有 1 s 階躍角度）；其他空速／高度下的三軸響應（只有 ~340 kt 一點）；作動器速率實測；油門→推力實測與 AB 門檻；失速速度；持續／瞬時轉彎率對空速曲線；高空 v_max 收斂值是否真實極限。
**感測**：官方 UDP 實際頻率；推論逾時上限；敵機 α/β 推估誤差的實測分布（文件只記「通常 2–10°」）；delay 對預測器的逐對手影響。
**對手**：對手轉彎率直接量測；側向偏置公尺量值；左／右與 G 值的混淆未拆（左只有 2G、右 4G/6G）；bfm_v0 對 turn_l2g cone_exit 對照；主動規避型外隊（Seeker 類）無法在本機重現（`docs/project-review-2026-10-03.md:17`）。
**幾何／戰況**：段落為何在收進 914 m 前結束；轉向前後速度逐回合比對；按起始距離／mode 子狀態交叉；fine 段 TA≈2° 根因；speed_floor 在 (b) 類占比高的原因；p 對 az/el 耦合。
**安全層**：180 kt 推導；g_soft／g_hard／look_ahead／recover／ground_pull_g 敏感度。

---

## 7. 既有評估與量測工具（給實驗計畫用）
| 工具 | 用途 | 口徑／備註 |
|---|---|---|
| `runs/run-gi2-1004.sh` | 540 全矩陣樣板（18 對手 xargs -P 6，約 31 分） | seed 0 |
| `tools/compare_matrices.py --a <prefix>:candidate --b <prefix>:candidate --names ...` | 配對比較＋bootstrap CI | kill 定義 `reason=="kill" and winner=="a"` |
| `tools/eval_gate.py`／`eval_gate_pool.py` | 閘門：0 墜 0 撞 max\|G\|≤9；adopt `kill>base` 或 `kill_or_aux` | `TASK-STATE.md:161-164` |
| `tools/gain_sweep.py --base "<spec>" --param <field>=v1,v2 --out runs/<名>` | 3 情境×3 局小掃；`--report-only` 會覆寫 | 情境 host_p2:9000／turn_r2g:6000／weave_p8:6000 |
| `tools/diagnose_bottlenecks.py`＋`summarize_bottlenecks.py` | 太遠／帶內 TA／fine 殘差分解 | |
| `tools/analyze_modes.py` | 模式占比、dwell、chattering | 不去抖 |
| `tools/eval_predictor.py` | 預測器離線評分（perp／along，可加 drop/delay） | |
| `tools/energy_probe.py`、`diagnose_speed_ceiling.py`、`diagnose_energy_0929b.py` | v_max(h)、Es、油門 | |
| `tools/analyze_cone_hold.py`、`analyze_cone_exit.py`、`kill_funnel.py` | 錐內段落、離錐型態、漏斗 | 注意 1-tick 錯位 |
| `arena/agents/directions.py` | 開環階躍探針範本（DualSim side A） | 只做過一個飛行條件 |
| `tools/compare_agents.py` | A/B 同 seed | |
**接線約束**（既有）：新開關預設 False、關閉逐位元相同；agent 狀態只在 `reset()` 建；不可改 `official/`、`AirCombat_Train_Test/*.py`、`arena/referee.py`、`arena/geometry.py`、`arena/agents/safety.py`、`tools/eval_*.py`（`brief-predictor-controller:28-29`）；派工只用 sonnet；改完 `pytest -q tests/`。
