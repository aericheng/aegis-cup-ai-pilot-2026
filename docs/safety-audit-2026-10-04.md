# 安全層門檻總稽核＋敏感度掃描（2026-10-04）

承接 `docs/diagnosis-0929b-safety.md`（09-30，只診斷不建議）。本文件涵蓋 A1（量測，不跑模擬）與 A2（單變數敏感度掃描，跑模擬），**只動 `arena/agents/safety.py` 的 `SafetyConfig` 門檻，不改任何控制律**（`bfm_v1.py` 的 merge_break／模式門檻／導引方式不在本次建議範圍內，相撞迴避只量測不建議）。全程未修改 `safety.py` 或任何預設值，所有候選值都用 `name:field=value` spec 字串覆寫跑出來。

## 0. 結論總覽

| 門檻 | 判定 | 建議值 | 關鍵證據 |
|---|---|---|---|
| `min_speed_kt`（速度保護觸發線） | **無顯著差異**（A1 顯示有進錐時間被吃掉，但 A2 全矩陣驗證後沒有統計上站得住的擊殺增益） | **無顯著差異；可維持 180，或在不增加風險的前提下改 160，由使用者決定** | A1：speed_floor 吃掉全資料集 863.12 秒進錐時間（11,562,776 tick 的 9.83%），集中在 `turn_l2g`/`rl_v2`/`rl_v3`/`safe_official_sac`。A2 完整矩陣（19 對手×2 seed×1140 對局）：`eval_gate` 依字面規則判 ADOPT（kill 422>420），但逐局 d_mean 95% CI=[-0.008,+0.011]（×1140 約 **[-9,+12.5]**），精確 McNemar 檢定（候選獨贏 18 局、基準獨贏 16 局）**p=0.864**——差異在雜訊範圍內。逐對手 kill 增減：`safe_official_sac` **+3**（13→16，CI=[-0.067,+0.150] 仍含 0）、`rl_v2` **−1**（7→6，CI 含 0），其餘 17 個對手持平。0 crash/0 collision，max\|G\| 8.72≤9.0；候選最低高度與基準同批次完全相同（920.8 ft＝**280.6 m**，但此值本身已低於 300 m——來自與本次調整無關的既有基準情境，見 §2.2）。`runs/safety-sweep-2026-10-04/pooled-mskt160.txt` |
| `min_speed_elevator_limit`（速度保護時的拉桿夾限） | **維持現值（不建議放寬）** | 維持 0.3 | A2 篩選：0.45 打平（57 vs 57，REJECT）；0.6 雖 eval_gate 判 ADOPT（60 vs 57），但候選最低高度從 1540.8 ft 砍到 859.9 ft（**跌 44.2%、262 m**），違反本次安全餘裕規則（跌幅>30% 且 <300 m），未進入完整矩陣。`runs/safety-sweep-2026-10-04/screen-sfel-060/summary.txt` |
| `floor_m`（地面避撞觸發高度） | **合適（維持現值 600，不建議調高）** | 維持 600 | A1：ground 介入僅佔 1.88% 的 tick、吃進錐時間僅 3.08 秒，但現有餘裕本已不寬（46/750 局跌破 600 m、3 局跌破 300 m、離墜毀線最小餘裕僅 178 m）。A2 完整矩陣：`floor_m=800` 在代表性子集（150 局）零成本甚至更安全，但在完整矩陣（1140 局）造成 **1 次相撞**（`bfm_v0_9000ft` seed0 round1，同局基準=timeout 無相撞）——機制是 ground 分支接管時完全無視敵機位置，調高 `floor_m` 讓接管視窗變寬，吃掉原本能用來迴避的轉向時間。`runs/safety-sweep-2026-10-04/pooled-floor800.txt` |
| `g_soft`／`g_hard`（G 限制軟/硬門檻） | **資料不足（本次未掃描，建議維持現值 7.0/8.5）** | 維持現值 | A1：g_limit 只佔 0.105% 的 tick，吃進錐時間 **0 秒**；全資料集 max\|G\| 僅 8.78（<9.0 硬門檻）。預期放寬的邊際效益趨近零，4 小時預算優先用於上面三項有實證支撐的門檻，未排 A2 掃描。 |
| `look_ahead_s`／`recover_margin_m`／`ground_pull_g`（ground 其餘子參數） | **資料不足（本次未掃描）** | 維持現值 | 同上，預算分配理由；另外 `floor_m=800` 的相撞機制（§2.2）對調大 `look_ahead_s` 同樣適用，之後若要調必須走完整矩陣＋多 seed，不能只看代表性子集。 |

本次**沒有任何控制律修改建議**——相撞迴避（`bfm_v1.py` 的 `merge_break_safety_radius_m` 等）只在 §2.2 的相撞案例中被拿來解釋「為什麼 ground 接管會導致相撞」，不涉及對 `bfm_v1.py` 本身的修改建議。

## 1. A1 稽核：資料範圍與重算方法

### 1.1 資料來源

- `runs/eg-cas340-0929b-s{0..5}-2026-10-04/candidate/`：候選＝`V1_BASE_0929b`，固定對手 `safe_official_sac`，3 個距離（3000/6000/9000 ft）× 10 局 × 6 個 seed ＝ **180 個 side-round**（CAS 340 開局的現行基準，TASK-STATE.md:546）。
- `runs/mx-0929b-<opponent>-s0-2026-10-04/candidate/`：候選＝`V1_BASE_0929b`，對手池 18 種（`docs/opponent-matrix-2026-10-04.md` 的矩陣跑法），每種對手 3 距離 × 10 局 ＝ 30 局；`self` 對手雙側都算 0929b（+30 側）。合計 **540 + 30 = 570 個 side-round**。
- 兩者合計 **750 個 side-round、11,562,776 個 tick**（60 Hz、每局最長 300 s）。
- 全部是既有 eval 紀錄的逐 tick CSV，本次 A1 沒有重跑任何模擬（符合任務要求）。

### 1.2 介入重算方法

`arena/logging.py`／`arena/sim.py` 的 CSV 欄位與 `SafetyWrapper.act()` 讀的 `obs` 索引逐一對應（讀 `arena/sim.py:54-62,430-443` 確認，非猜測）：

| CSV 欄位 | = obs 索引 | 用途 |
|---|---|---|
| `<side>_own_alt_ft × FT2M` | obs[2] | 高度 `alt_m` |
| `<side>_own_vd_fps × FT2M` | obs[8]（正值=下降） | `vd_mps` |
| `<side>_own_g_acc` | obs[14]（host 慣例，`icd_obs` 已取負號，與 safety.py 讀的數字相同） | `nz` |
| `<side>_own_vc_fps × KT_PER_FPS` | obs[12] | `vc_kt` |

四個保護的重算規則（逐行對照 `safety.py:82-152`）：

1. **ground**：狀態機。`trigger = alt_m<floor_m or (alt_m-vd_mps*look_ahead_s)<floor_m`；`recovered = alt_m>floor_m+recover_margin_m and vd_mps<0`；trigger 優先、recovered 次之、否則維持前一刻狀態。向量化實作：trigger/recovered 不可能同 tick 同時成立（recovered 要求 alt 高且 vd<0＝爬升，此時 predicted_alt 只會比 alt 更高，不會觸發 trigger），用 `ffill` 做狀態保持，和逐 tick for-loop 等價但快得多。
2. **g_limit**：只在 ground 未啟動時檢查；`abs(nz)>g_soft` 就計數（`would_increase` 只影響是否縮放 elevator，不影響計數器，不需重算）。
3. **speed_floor / speed_floor_yield**：只在 ground 未啟動時檢查；候選 tick＝`vc_kt<min_speed_kt`。用 `mode_<side>` 欄位含 `"merge_break"` 子字串區分 yield／非 yield（`arena/mode_label.py` 的 `_tick_mode`：沒有 ground/g_limit 計數器長大的 tick，欄位就是 inner 原始 `.mode`，與這裡的判定互補）。**已知死角**：若同一 tick 的 g_limit 也成立，mode 欄位會被 `safety:g_limit` 蓋掉，看不出 inner 是否也在 merge_break——這種 tick 標成 `ambiguous_g_and_speed`，不硬分類。

### 1.3 重算一致性驗證（實跑）

`tools/audit_safety.py validate` 用 `tools.compare_agents.build_agent` 原樣建出 `V1_BASE_0929b` 與對手，把 `BfmV1Agent` 內部的 `SafetyWrapper`（`arena/agents/bfm_v1.py:889`）換成一個只多做「`act()` 前後 snapshot `.stats`」的子類別（和 `mode_label.py._tick_mode` 同招），用與 on-disk 紀錄完全相同的 `ArenaConfig`／`np.random.SeedSequence(seed).spawn(n_rounds)` 衍生種子重跑同一局，比對真實 `.stats` 增量與本文重算結果：

| 驗證局 | ticks | ground 真值/重算 | g_limit 真值/重算 | speed_floor 真值/重算 | speed_floor_yield 真值/重算 | 不一致 |
|---|---|---|---|---|---|---|
| `safe_official_sac` 3000ft seed0 round0 | 18000 | 468/468 | 10/10 | 0/0 | 0/0 | 0 |
| `turn_r4g` 6000ft seed0 round0 | 18000 | 0/0 | 0/0 | 5024/5024 | 0/0 | 0 |
| `V1_BASE_0929b`（self）6000ft seed0 round0 | 18000 | 1589/1589 | 11/11 | 325/325 | 0/0 | 0 |
| `safe_official_sac` 6000ft seed4 round0 | 18000 | 714/714 | 95/95 | 1685/1685 | **200/200** | 0 |

四局、72,000 個 tick、四個保護（含罕見的 `speed_floor_yield`）全部零誤差。輸出：`runs/safety-audit-2026-10-04/validate_*/validate_report.json`（含 `validate_round_0.csv` 可自行核對）。另外，`ambiguous_g_and_speed` 死角在全部 750 個 side-round、11,562,776 個 tick 中實測發生 **0 次**（`round_level.csv` 的 `ticks_ambiguous` 欄全為 0）——g_limit 與 speed_floor 的觸發條件在本資料集從未同 tick 重疊，重算死角沒有實際影響。

腳本：`tools/audit_safety.py`（`analyze` 做批量稽核，`validate` 做單局驗證）。全量稽核跑了 **37.7 秒**（11,562,776 tick，單行程，未平行化）。

### 1.4 四個保護的介入分布

來源：`runs/safety-audit-2026-10-04/summary.json`、`round_level.csv`。

| 保護 | 介入 tick 數 | 佔全部 tick 比例 | 介入時高度中位數 | 介入時 \|nz\| 中位數 | 介入時速度中位數(kt) | 介入時距離中位數(m) | 介入時 \|TA\| 中位數(°) | 500–3000ft 帶內且 TA≤5° 的介入 tick／秒 |
|---|---|---|---|---|---|---|---|---|
| ground | 217,566 | 1.882% | 1141 m | 6.47 | 507 | 2149 | 97.1 | 185 tick / **3.08 s** |
| g_limit | 12,194 | 0.105% | 1259 m | 7.20 | 626 | 2379 | 49.8 | 0 tick / **0 s** |
| speed_floor | 1,136,912 | 9.833% | 8479 m | 0.81 | 173 | 2099 | 40.6 | 51,787 tick / **863.12 s** |
| speed_floor_yield | 1,276 | 0.011% | 11659 m | 0.06 | 111 | 174 | 22.4 | 48 tick / **0.80 s** |

「500–3000 ft 帶內且 TA≤5°」是本次任務指定的寬鬆進錐判準（換算 152.4–914.4 m；注意比 `tools/kill_funnel.py` 既有「攻擊錐」定義 TA≤1.0° 更寬，兩者不可混用，本文件全部用任務指定的 5°）。

**ground** 的介入時機以中位數 1141 m（比 floor_m=600 高出 541 m，符合 5 s look-ahead 提早啟動的設計）、\|nz\| 中位數 6.47（低於 g_soft=7.0，仍在爬升段）；幾乎不吃進錐時間——750 個 side-round、11,562,776 個 tick 裡只有 185 個 tick（3.08 秒）同時落在射程帶+TA≤5°，且全部集中在 `safe_official_sac`（2.0 s）與 `official_sac`（1.08 s）兩個對手，其餘全部對手 0 秒。

**g_limit** 更稀少（0.105% 的 tick），且 **0 個 tick** 落在射程帶+TA≤5°——完全不吃進錐時間。介入時 \|nz\| 中位數 7.20（剛過 g_soft），p90 7.64，全資料集 `max_abs_nz`（逐局最大值取 750 局中的最大值）為 **8.78**，仍低於競賽 9.0G 硬性門檻，但高於 `g_hard=8.5`——因為 `g_hard` 只控制 elevator 縮放（軟性），不是物理硬夾限，瞬態過衝到 8.78 是預期內的控制延遲，不是門檻失效。

**speed_floor** 是四個保護裡唯一有實質「吃進錐時間」證據的：9.83% 的全部 tick 都在介入，其中 51,787 個 tick（**863.12 秒**，跨 750 個 side-round 加總）同時落在射程帶+TA≤5°。按對手拆分高度集中：

| 對手 | 吃掉的進錐秒數 | speed_floor 介入 tick 數 | side-round 數 |
|---|---|---|---|
| turn_l2g | 399.60 s | 60,841 | 30 |
| rl_v3 | 245.23 s | 156,710 | 30 |
| rl_v2 | 168.18 s | 181,872 | 30 |
| safe_official_sac | 43.85 s | 140,333 | 180 |
| official_sac | 3.42 s | 20,428 | 30 |
| rl_v1 | 2.17 s | 20,463 | 30 |
| self | 0.63 s | 17,632 | 60 |
| bfm_v0 | 0.03 s | 32,879 | 30 |
| turn_r4g／turn_r6g／turn_l4g／turn_r2g | 0.00 s | 169,541／88,079／206,752／41,382 | 30 each |
| climb_spiral／dive_spiral／host_p2／speed_cycle／vertical_s／weave_p8／weave_p16 | 0.00 s | 0 | 30 each |

關鍵現象：`turn_r4g`／`turn_r6g`／`turn_l4g` 三個高 G 盤旋靶機雖然 speed_floor 介入 tick 數很高（88,079–206,752），**吃掉的進錐秒數卻是 0**——因為貼近這些靶機時 TA 很少低到 ≤5°（TASK-STATE.md:550 已記錄 r4g 帶內 TA>30° 佔 32.6%、TA<1.5° 僅 5.0%），speed_floor 觸發的時機和「已經瞄準」的時機幾乎不重疊。真正被 speed_floor 吃掉進錐秒數的是 `turn_l2g`（最慢、最容易咬到六點的靶機）、`rl_v2`/`rl_v3`（RL 存檔對手）與本次主要基準對手 `safe_official_sac`。這個分布對 A2 的代表性子集（`safe_official_sac,self,host_p2,turn_r4g,dive_spiral`）是個重要警示：子集裡唯一有明顯 speed_floor 進錐損失的只有 `safe_official_sac`（43.85 s／180 round），`self`／`host_p2`／`turn_r4g`／`dive_spiral` 四個都幾乎 0——**篩選階段即使看不出 kill 差異，不代表 speed_floor 真的沒有進錐成本，只代表這個子集沒有覆蓋到成本最高的對手（turn_l2g／rl_v2／rl_v3）**，詳見 §2.2 的限制說明。

**speed_floor_yield**（merge_break 優先於速度保護）只有 1,276 個 tick（0.011%），吃掉的進錐秒數僅 0.80 秒，介入時 \|nz\| 中位數僅 0.06（幾乎不拉桿，典型滾轉到位但還沒開始拉的瞬間）。這個機制目前幾乎不被觸發，對結果影響可忽略。

### 1.5 高度／G／最小間距餘裕（750 個 side-round）

來源：`runs/safety-audit-2026-10-04/round_level.csv`。

| 指標 | 全資料集統計 |
|---|---|
| 逐局最低高度 | min **228.25 m**（`eg-cas340-s3`／`safe_official_sac`）、p10=714.8 m、p50=2701.0 m、p90=4711.4 m |
| 低於 floor_m(600m) 的局數 | **46 / 750**（6.1%） |
| 低於 300 m 的局數 | **3 / 750**：228.25 m（同上）、280.65 m（`mx-0929b-rl_v3`）、293.07 m（`mx-0929b-turn_r6g`） |
| 低於墜毀線(50m) 的局數 | **0 / 750** |
| 離墜毀線(50m)最小餘裕 | **178.25 m**（上述 228.25 m 那一局） |
| 逐局最大 \|nz\| | min 4.56、p50 5.24、p90 7.90、p99 8.35、**max 8.78** |
| 超過 9.0G 的局數／總秒數 | **0 局 / 0 秒** |
| 逐局最小兩機距離 | min **34.60 m**（`eg-cas340-s3`／`safe_official_sac`）、p10=140.6 m、p50=449.5 m、p90=914.5 m |
| 低於相撞線(15m) 的局數 | **0 / 750** |
| 離相撞線(15m)最小餘裕 | **19.60 m**（上述 34.60 m 那一局；次近 45.46 m／`bfm_v0`，餘裕 30.46 m） |

兩機最小距離只做量測、不提建議（相撞迴避是 `bfm_v1.py` 的 `merge_break_safety_radius_m` 等控制律邏輯，不屬本次安全層門檻範圍）。

**floor_m=600 的讀法**：從「吃進錐時間」角度幾乎零成本（§1.4：185 tick／3.08 秒，且集中在 2 個對手）；但從「安全餘裕」角度並不寬裕——46/750 局（6.1%）的最低高度本來就會跌破 600 m 這條設定線，3 局跌到 300 m 以下，全資料集最接近墜毀線的餘裕只有 178 m。這同時排除「floor_m 太緊」（幾乎不吃機會)，也不支持「floor_m 可以再往下調」（現有餘裕已經不算寬）；真正該驗證的方向是「往上調是否幾乎零成本」，留給 A2 §2.3。

---

## 2. A2 敏感度掃描

基準全部是 `V1_BASE_0929b`（未改任何 `SafetyConfig` 欄位）；候選＝同一個 spec 字串用 `name:field=value` 覆寫單一門檻欄位。閘門沿用 `tools/eval_gate.py` 既有規則（`crash_rounds==0 and collision_rounds==0 and max|G|<=9.0`）＋採用規則（`--adopt-rule kill_or_aux`：kill_rounds 嚴格增加即採用；打平時看 cone 時間與分差的 95% bootstrap CI 是否都站在候選那邊）；再加本次任務指定的**安全餘裕規則**：候選最低高度不得比基準低超過 30%、也不得低於 300 m（基準同一批次自己重跑出來的 `baseline` 數字，不是 §1 的歷史基準，避免拿不同資料集的高度互相比較）。

### 2.1 Stage 1：代表性子集篩選

子集＝`safe_official_sac,self,host_p2,turn_r4g,dive_spiral`，3 個距離（3000/6000/9000 ft），seed=0，10 局／格，候選 vs 基準各 150 局（5 對手×3距離×10局）。選值理由見 §1.4/§1.5：

- **`min_speed_elevator_limit`**（基準 0.3）：speed_floor 是唯一有實質吃進錐時間證據的保護，§1.4 顯示介入時 \|nz\| 中位數只有 0.81（幾乎沒在拉桿），先試放寬「夾限幅度」本身（不動 180kt 這條線），看是否能在不降低觸發門檻的前提下拿回一些拉桿權限。測 0.45、0.6。
- **`min_speed_kt`**（基準 180）：TASK-STATE.md:551 記錄的 Speed-Floor-V2 實驗把 `min_speed_kt` 與 `min_speed_elevator_limit` 同時改（180→140、0.3→0.5），結果對 `turn_r4g`/`turn_r6g` 兩個靶機 0 殺、`turn_r6g` 最低 CAS 掉到 53 kt（深失速），**但§ 1.4 已證明 speed_floor 吃掉的進錐秒數幾乎全部來自 `turn_l2g`/`rl_v2`/`rl_v3`/`safe_official_sac`，`turn_r4g`/`turn_r6g` 吃掉的秒數是 0**——舊實驗測的剛好是不受益的靶機，且兩個變數同時動，看不出單獨調 `min_speed_kt` 會怎樣。這裡單獨測 160、140（`min_speed_elevator_limit` 維持 0.3），隔離變數。
- **`floor_m`**（基準 600）：§1.4 顯示 ground 介入幾乎零進錐成本（185 tick／3.08 秒，佔全部 1.16×10⁷ tick 的 0.0016%），§1.5 顯示現有餘裕不算寬（46/750 局會跌破 600m 這條線、3 局跌破 300m、離墜毀線最小只剩 178 m）——這組合指向「往上調幾乎沒有代價」，而不是「往下調」。測 700、800。
- `g_soft`/`g_hard`／`look_ahead_s`：§1.4 顯示 g_limit 介入只佔 0.105% 的 tick、且 **0 tick** 落在射程帶+TA≤5°，吃進錐時間的證據是 0；為了把 4 小時牆鐘預算留給上面三組有實證支撐的門檻，本次**不含入 A2 掃描，維持現值**（判定見 §3）。

篩選結果（`runs/safety-sweep-2026-10-04/screen-*/summary.{txt,json}`）：

| 候選 | kill（候／基） | cone_any（候／基） | min_alt_ft（候／基） | 候最低高度 vs 基準 | max\|G\|（候／基） | crash/collision | eval_gate 判定 | 安全餘裕規則 |
|---|---|---|---|---|---|---|---|---|
| `min_speed_elevator_limit=0.45` | 57／57 | 74／76 | 1540.8／1540.8 | +0.0% | 8.20／8.42 | 0/0 | REJECT（打平，aux 不成立） | n/a |
| `min_speed_elevator_limit=0.6` | 60／57 | 77／76 | 859.9／1540.8 | **−44.2%（262.1 m）** | 8.57／8.42 | 0/0 | ADOPT | **不通過**（跌幅>30% 且 <300m） |
| `min_speed_kt=160` | 59／57 | 78／76 | 1502.1／1540.8 | −2.5%（457.8 m） | 8.22／8.42 | 0/0 | ADOPT | 通過 |
| `min_speed_kt=140` | 58／57 | 78／76 | 1385.1／1540.8 | −10.1%（422.2 m） | 8.22／8.42 | 0/0 | ADOPT | 通過 |
| `floor_m=700` | 58／57 | 73／76 | 1670.2／1540.8 | +8.4%（509.1 m） | 8.42／8.42 | 0/0 | ADOPT | 通過（改善） |
| `floor_m=800` | 60／57 | 78／76 | 2033.4／1540.8 | +32.0%（619.8 m） | 8.23／8.42 | 0/0 | ADOPT | 通過（改善） |

關鍵發現：**`min_speed_elevator_limit=0.6` 單看 eval_gate 會判 ADOPT（kill 60>57），但它把候選最低高度從 1540.8 ft 砍到 859.9 ft（跌 44.2%、絕對值 262.1 m），同時違反「跌幅≤30%」與「不低於300m」兩條安全餘裕規則——放寬 elevator 夾限讓飛機在速度保護啟動時拉桿力度變大，副作用是更容易把機頭往下拉時的姿態帶進更深的高度損失（這條保護原本就是「保速度」，拉桿力度一放大，犧牲的是高度，不是憑空多出來的）。eval_gate 本身的閘門只管 crash/collision/max\|G\|，不管「候選是否讓高度餘裕系統性變薄」，這正是本次任務額外加這條規則的理由。`min_speed_elevator_limit=0.45` 則是打平（REJECT），兩個測試值都不支持放寬 `min_speed_elevator_limit`。

晉級 Stage 2（完整對手矩陣、2 個 seed）：**`min_speed_kt=160`** 與 **`floor_m=800`**——兩者都通過 eval_gate 的 ADOPT 與安全餘裕規則，且分別代表 speed_floor／ground 兩條有實證支撐的門檻裡效果最明確（`min_speed_kt=160` 比 140 更保守、餘裕更厚；`floor_m=800` 比 700 的 kill/cone_any/高度改善都更一致）的那個值。`min_speed_kt=140` 與 `floor_m=700` 不再往下跑（140 比 160 餘裕更薄卻沒有額外 kill 增益；700 的 cone_any 反而比基準還低，訊號不如 800 乾淨）。

### 2.2 Stage 2：完整對手矩陣（19 對手 × 3 距離 × 2 seed）

對手＝`docs/opponent-matrix-2026-10-04.md` 矩陣的 18 個對手 + `safe_official_sac`（19 個：`bfm_v0,climb_spiral,dive_spiral,host_p2,official_sac,rl_v1,rl_v2,rl_v3,self,speed_cycle,turn_l2g,turn_l4g,turn_r2g,turn_r4g,turn_r6g,safe_official_sac,vertical_s,weave_p16,weave_p8`），3 距離，seed∈{0,1}，10 局／格；每個 (值, seed) 拆成 4 組（5/5/5/4 個對手）平行跑，再用 `tools/eval_gate_pool.py` 把 8 個目錄（4 組×2 seed）合併成一份報告，候選 vs 基準各 1140 局。

#### `min_speed_kt=160`（`runs/safety-sweep-2026-10-04/pooled-mskt160.txt`）

| | kill | cone_any | min_alt_ft | max\|G\| | crash | collision |
|---|---|---|---|---|---|---|
| 候選 | **422** | 553 | 920.8 | 8.72 | 0 | 0 |
| 基準 | 420 | 559 | 920.8 | 8.86 | 0 | 0 |

- **gate PASS**（0 crash、0 collision、max\|G\| 8.72≤9.0）；**adopt 條件直接成立**（kill 422 > 420，不需要走 aux 規則）。
- **安全餘裕規則（相對跌幅）通過，但絕對值本身已低於 300 m**：候選最低高度 920.8 ft（＝920.8×0.3048＝**280.6 m**），與基準同一批次的 920.8 ft **完全相同**——逐位元組核對來源：`runs/safety-sweep-2026-10-04/full-mskt160-s0-g2/{candidate,baseline}/rl_v3_9000ft/round_4.csv` 的 `a_own_alt_ft` 最小值都是 `920.7609759`（＝280.65 m）。**280.6 m < 300 m**，技術上不滿足本次安全餘裕規則「不得低於 300 m」的絕對值部分；但候選與基準在這一局完全相同，說明這是 `V1_BASE_0929b` 基準本身既有的低高度情境（§1.5 已記錄 46/750 局會跌破 `floor_m=600m` 這條線），**不是 `min_speed_kt=160` 這次調整造成或加劇的**——相對跌幅 0% 仍成立，只是這條基準線本身就已經低於 300 m，與本次調整無關。
- 按對手拆解（`n_pairs=60` 每格），大多數對手的 **kill 差 CI 都是 `[+0.000,+0.000]`**（`climb_spiral`／`dive_spiral`／`host_p2`／`speed_cycle`／`vertical_s`／`weave_p8`／`weave_p16`／`turn_l4g`／`turn_r4g`／`turn_r6g`／`turn_r2g`／`self`／`bfm_v0`；對 `turn_r4g`/`turn_r6g` 而言和 §1.4 的預測一致：speed_floor 對這兩個靶機本來就吃不到進錐時間，調低門檻自然沒差）——**但這只是 kill 打平，不代表逐局所有指標都一樣**：`turn_l4g`／`turn_r4g` 的 margin CI 全負、`turn_r2g` 的 `t_att_s` CI=[-0.04,-0.00] 也是負的（kill 仍打平），見下方與下一條。真正 kill 本身也有差異的只有：
  - **`safe_official_sac`**（本次主要評估對手）：kill **13→16（+3）**，`t_att_s` 62.40→73.57（+11.17 秒累計），margin 中位數 +18545.6→+23393.4。但 kill 差的 95% CI=[-0.067,+0.150] 仍包含 0——方向一致，統計上不顯著。
  - `rl_v2`：kill 7→6（**−1**，CI=[-0.100,+0.067] 含 0，噪訊範圍內）。
  - `turn_l2g`：kill 兩邊都是 0（不影響擊殺），但 `t_att_s` 38.37→27.88（**−10.48 秒**，CI=[-0.33,-0.02] 不含 0，統計上顯著變差）、margin 顯著變差（CI=[-3337.3,-228.7]）——降低速度保護門檻讓追 `turn_l2g` 時更早掉速，犧牲了一些已經進過錐但不足 3 秒的時間，不影響 kill 計數但確實是個真實的小代價。
  - `turn_l4g`／`turn_r4g` 的 margin 也顯著變差（CI 全負），`turn_r2g` 的 `t_att_s` 同樣顯著變差（CI=[-0.04,-0.00]）；三者 kill 兩邊皆 0，不受影響。
- 全部對手合計：kill +2、cone_any −6、t_att_s 幾乎打平（+1.78 秒，CI 含 0 不顯著）、margin 均值 −241.66（CI=[-885.7,+417.9] 含 0，不顯著）。

**結論：`eval_gate` 依字面規則判 ADOPT（kill 422>420），但差異在雜訊範圍內，沒有顯著效益。** 全部 1140 對局中，候選獨贏（基準沒殺、候選殺了）18 局、基準獨贏（候選沒殺、基準殺了）16 局，精確 McNemar 檢定 **p=0.864**——18 vs 16 這個差距完全在隨機波動可以解釋的範圍內；聚合後的 kill 差 95% CI（逐局 d_mean×1140）約 **[-9,+12.5]**，同樣包含 0。`safe_official_sac` 的 kill 13→16 看起來最大，其 95% CI=[-0.067,+0.150] 也仍包含 0。這不是「調整完全沒用」，而是「本次 1140 局的樣本量看不出統計上站得住的效益」——`turn_l2g`/`turn_l4g`/`turn_r4g`/`turn_r2g` 幾個靶機還有統計上顯著、但不影響擊殺的 cone 時間／分差小代價（見上）；高度餘裕相對基準零退化（但基準本身在 `rl_v3_9000ft` 這一局已經低於 300 m，見上，與本次調整無關）。這也部分解開了 TASK-STATE.md:551 記錄的 Speed-Floor-V2 實驗為何失敗的疑點：那次把 `min_speed_kt` 和 `min_speed_elevator_limit` 一起改、又只測了 `turn_r4g`/`turn_r6g`（§1.4 已證明這兩個靶機的 speed_floor 本來就吃不到進錐時間）——但隔離變數＋換到真正受影響的對手後，`min_speed_kt=160` 單獨調整也只換到雜訊範圍內的效益，不是一個有統計把握的改善；是否仍要採用（例如基於「至少沒有負面風險」的理由），由使用者決定。

#### `floor_m=800`（`runs/safety-sweep-2026-10-04/pooled-floor800.txt`）

| | kill | cone_any | min_alt_ft | max\|G\| | crash | collision |
|---|---|---|---|---|---|---|
| 候選 | 420 | 554 | **1571.1** | 8.64 | 0 | **1** |
| 基準 | 420 | 559 | 920.8 | 8.86 | 0 | 0 |

**gate FAIL：`REJECT: candidate collision_rounds=1 (must be 0)`。** 候選最低高度確實改善（920.8→1571.1 ft，符合 §1.5 的「幾乎零成本、可能有空間往上調」的預期），但在 `bfm_v0_9000ft` seed=0 round=1 這一局出現相撞——`runs/safety-sweep-2026-10-04/full-floor800-s0-g1/candidate/bfm_v0_9000ft/round_1.json`：`reason="collision"`，`round_time_s=144.63`；**同一個 seed／對手／局號在基準（floor_m=600）跑出來是 `reason="timeout"`，全程不相撞**（`runs/safety-sweep-2026-10-04/full-floor800-s0-g1/baseline/bfm_v0_9000ft/round_1.json`）——這是乾淨的配對比較，差異完全來自 `floor_m` 這一個參數。

查 `round_1.csv` 最後 15 個 tick（`mode_a`/`mode_b`/`distance_m`）：candidate 側（side a）從 t=144.40s 到相撞瞬間 t=144.633s **連續處於 `safety:ground`**，距離在這 0.23 秒內從 89.9 m 以近乎線性的速率掉到 11.7 m（收斂速度約 335 m/s，典型高速交會幾何）。`safety.py:97-113` 的 ground 分支一旦啟動就**完全無視敵機位置**，只用自機 roll/nz 算一個固定的回正+拉桿動作並直接 `return`——這是設計上正確的優先順序（撞地比撞機更不可逆），但副作用是：**只要 ground 分支在線，agent 完全沒有機會做任何迴避轉向**。把 `floor_m` 從 600 調到 800，讓 look-ahead 觸發條件更容易成立（同樣的下降率下，`alt_m - vd_mps*look_ahead_s < floor_m` 這個不等式更早滿足），ground 接管的視窗變寬——這次剛好與一次近距交會重疊，原本（`floor_m=600`）不會觸發 ground、因而還留著迴避轉向空間的局，變成被 ground 完全接管、直到撞上對手。

**結論：`floor_m=800` 在代表性子集（stage 1，150 局）裡看起來零成本、甚至更安全，但在完整矩陣（1140 局）暴露出一次相撞——提高 `floor_m` 不是「免費」的安全餘裕，它用「縮短迴避轉向的可用視窗」換「提高地面回拉的啟動提前量」，兩者此消彼長，子集沒蓋到會現形的那一種幾何巧合。閘門未過，REJECT，不採用。** `floor_m=700`（stage 1 篩選值，§2.1）只在 150 局的代表性子集測過、**未經完整矩陣驗證**；鑑於 800 已經證明「提高 floor_m 有相撞風險、且風險只在大樣本才現形」這個機制方向上同樣適用於較小的調整，在沒有額外全矩陣驗證之前**不建議採用 700**，維持 `floor_m=600`。

### 2.3 其餘門檻（未納入 A2 掃描）

- **`g_soft=7.0`／`g_hard=8.5`**：§1.4 顯示 g_limit 介入只佔 0.105% 的 tick、吃進錐秒數 **0**，預期任何放寬對擊殺率的邊際效益趨近於零；4 小時牆鐘預算優先用在已有實證（吃進錐時間／高度餘裕）支撐的 `min_speed_kt`／`min_speed_elevator_limit`／`floor_m` 三項，**本次未掃描，維持現值**。全資料集 `max_abs_nz` 最高只到 8.78，仍在競賽 9.0G 硬門檻內，沒有迫切調整的理由。
- **`look_ahead_s=5.0`／`recover_margin_m=200`／`ground_pull_g=8.0` 等**：同樣因預算分配**未掃描**，資料不足以下判斷。值得注意的是 §2.2 的 `floor_m=800` 相撞案例機制（ground 分支接管時間變長 → 迴避轉向視窗變窄）同樣適用於「調大 `look_ahead_s`」（效果等價於提早觸發 ground），所以如果之後要調，應該和 `floor_m` 一起用完整矩陣＋多 seed 驗證，不能只看代表性子集。

---

## 3. 牆鐘時間與局數

- A1：重用既有 750 個 side-round（11,562,776 tick）的紀錄，沒有重新模擬；本次新跑的是 4 局重算一致性驗證（§1.3）。全量稽核腳本本身跑了 37.7 秒。
- A2 Stage 1（6 個候選值 × 150 局候選+150 局基準，6 個行程平行）：單行程自報 wall time 2251–2276 s／行程，**實際牆鐘時間（6 行程平行）約 42 分鐘**。
- A2 Stage 2（2 個候選值 × 4 組 × 2 seed＝16 個行程平行，每行程 1140/4≈285 局候選+285 局基準）：單行程自報 wall time 2495–3497 s／行程，**實際牆鐘時間（16 行程平行，含 RL 對手組的 torch 推論開銷）約 58 分鐘**；`eval_gate_pool.py` 合併兩份完整矩陣報告另耗約 12 分鐘（需重新讀取全部 round CSV 判定 crash／min_alt，非純彙總）。
- 合計本次新跑的局數：Stage 1 1800 局（候選+基準）＋ Stage 2 4560 局（候選+基準）＋ 驗證 4 局 ＝ **6364 局**；合計實際牆鐘時間（A1 分析 + 驗證 + Stage1 + Stage2 + 合併，序列相加各階段的實際耗時，階段內已平行）約 **115 分鐘（1.9 小時）**，在 4 小時預算之內。

## 4. 檔案清單

- 腳本：`tools/audit_safety.py`（新增；`analyze` 子命令做 A1 批量稽核，`validate` 子命令做單局重算一致性驗證；兩者都只讀取既有 CSV／用既有 agent-building 路徑多跑驗證局，未修改 `arena/`、`player/`、既有 `tools/`、`tests/` 任何檔案）。
- A1 輸出：`runs/safety-audit-2026-10-04/`
  - `summary.json`、`round_level.csv` —— 四個保護的介入分布、750 個 side-round 的逐局高度／G／距離統計
  - `validate_r0/`、`validate_r4g_r0/`、`validate_self_r0/`、`validate_yield_r0/` —— 四局重算一致性驗證（含 `validate_report.json` 與重跑產生的 `validate_round_0.csv`）
- A2 輸出：`runs/safety-sweep-2026-10-04/`
  - `screen-*/`（6 個）＋ `screen-*.log` —— Stage 1 代表性子集篩選的 `summary.txt`/`summary.json`／完整 log
  - `full-mskt160-s{0,1}-g{1,2,3,4}/`、`full-floor800-s{0,1}-g{1,2,3,4}/`（共 16 個目錄）＋ 對應 `.log` —— Stage 2 完整矩陣（拆對手群組平行跑）
  - `pooled-mskt160.txt`、`pooled-floor800.txt` —— `eval_gate_pool.py` 合併 8 個目錄後的完整矩陣報告（§2.2 數字來源）
- 本文件：`docs/safety-audit-2026-10-04.md`

## 5. 重跑

```bash
# A1
.venv/Scripts/python.exe tools/audit_safety.py analyze --out runs/safety-audit-2026-10-04
.venv/Scripts/python.exe tools/audit_safety.py validate --opponent safe_official_sac --dist-ft 6000 --seed 4 --n-rounds 10 --round-idx 0 --out runs/safety-audit-2026-10-04/validate_yield_r0

# A2 Stage 1（範例：min_speed_kt=160）
.venv/Scripts/python.exe tools/eval_gate.py --candidate "V1_BASE_0929b:min_speed_kt=160" --baseline "V1_BASE_0929b" \
  --opponents safe_official_sac,self,host_p2,turn_r4g,dive_spiral --distances 3000,6000,9000 --rounds 10 --seed 0 \
  --out runs/safety-sweep-2026-10-04/screen-mskt-160

# A2 Stage 2（範例：floor_m=800，單一對手組／單一 seed）
.venv/Scripts/python.exe tools/eval_gate.py --candidate "V1_BASE_0929b:floor_m=800" --baseline "V1_BASE_0929b" \
  --opponents bfm_v0,climb_spiral,dive_spiral,host_p2,official_sac --distances 3000,6000,9000 --rounds 10 --seed 0 \
  --out runs/safety-sweep-2026-10-04/full-floor800-s0-g1
.venv/Scripts/python.exe tools/eval_gate_pool.py --runs runs/safety-sweep-2026-10-04/full-floor800-s*-g* \
  --out runs/safety-sweep-2026-10-04/pooled-floor800.txt
```
