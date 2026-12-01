# 官方主機計分公式逆向分析（host_record.csv 逐 tick 對答案）

資料來源：`runs/official-host/2026-09-19-1640/host_record.csv`（18,002 tick，60 Hz，Player1=`player/player_bfm.py`(bfm_v0) vs Player2=主辦內建 Random level-flight PID controller）與同目錄 `player_bfm_20260919-162211.csv`（client 端 obs/action log）。

分析腳本（可重跑，順序：`load.py` → `recompute_local.py` → 其餘依需求）都在
`<scratch>`：
`load.py`（讀 CSV）、`recompute_local.py`（**關鍵修正**：用逐 tick 本地原點算 NED，見下）、`fit_final3.py`（A/B 最終公式與誤差）、`task_c_cone.py`（C：錐內門檻與混淆矩陣）、`task_e_gacc.py`/`task_e_gacc2.py`/`task_e_9g.py`/`task_e_sign.py`（E：g_acc 對齊與 9G 事件、SafetyWrapper 符號分析）、`task_g_finaladv.py`（G：FinalAdvantage 分解與 offset）、`task_summary.py`（比賽總結數字）。中間過程診斷腳本（`diag_*.py`、`fit_ab.py`、`fit_final.py`、`fit_final2.py`）保留在同目錄，記錄了排除掉的錯誤假設（見下方「重要地雷」）。

## 重要地雷：NED 原點距離競賽場地 250 km，造成 1-2% 距離縮放誤差

`arena/sim.py:73-74`（`_ORIGIN_LAT_DEG=23.0, _ORIGIN_LON_DEG=121.0`）把這個固定原點同時用來（a）產生 arena 自己內部對戰的出生點（`sim.py:122`），也用來（b）每個 tick 把 lat/lon 轉 NED（`sim.py:159-160,203`）。官方主機這場比賽的實際地點在北緯 25.3°（`host_record.csv` 第一列 `player1_lat_deg=25.328`），離 23°N 的假想原點約 250 km。`latlon_alt_to_ned_m`（`arena/geometry.py:154-175`）的東西分量用 `cos(origin_lat)` 換算，原點緯度 23° 與實際緯度 25.3° 的 `cos` 差約 1.9%，導致：
- 用固定原點算出來的距離系統性偏大 1.1%–1.5%；
- R19 距離因子表（150/500/1500/3000 m）的邊界因此偏移到約 1522–1524 m 與 3033 m，而非真正的 1500 m / 3000 m；
- 這個誤差**不影響 arena 自己的內部對戰**（出生點就是原點，兩者一致，誤差趨近 0），但只要拿 `arena/geometry.py`/`referee.py` 去跟外部主機 telemetry 對答案，就會踩到這個坑。

修法（已在 `recompute_local.py` 採用）：每個 tick 用 **Player1 當下自己的 lat/lon** 當本地原點（`geo.latlon_alt_to_ned_m(lat, lon, alt_m, origin_lat_deg=player1_lat[i], origin_lon_deg=player1_lon[i])`），兩機共用同一個瞬時原點換算 NED，距離誤差降到浮點精度等級（見下方 A/B 最大誤差）。修正前後在 t=0 的距離：1423.20 m（固定原點，錯）→ 1399.06 m（本地原點，對）。

---

## A／B：AttackAdvantage_t 與 PositionAdvantage_t 的精確公式

**最終公式（兩者共用同一形狀，只差輸入角與作用對象）：**

```
norm180(angle) = (180 - angle) / 180   若 angle < 90   否則 0      # 注意：不是 (90-angle)/90！
DF_m(d)        = R19 公尺表：<150→0.1, 150–500→1.2, 500–1500→1.0, 1500–3000→0.5, ≥3000→0.1

AttackAdvantage_t(side)   = norm180(TA_side)          * DF_m(distance_m)
PositionAdvantage_t(side) = norm180(AA_side_attitude)  * DF_m(distance_m)
```

- `TA_side`：side 自己機鼻朝向（用 `psi/theta` 姿態，非速度向量）與 LOS(side→敵機) 的夾角，即 `geo.track_angle_deg`。**用速度向量算 TA 會明顯變差**（在同一距離窄帶內，host 值幾乎純粹是 TA(姿態) 的函式，散布 std≈0.002；換成速度向量版本後同一 TA 值對應的 host 值散布到 std 遠大於此，見 `diag_ta_vel.py` / `diag_attack_shape.py`）。
- `AA_side_attitude`：對方（敵機）的**姿態軸**（psi/theta，非速度向量）尾流方向與 LOS(敵機→side) 的夾角，即 `geo.aspect_angle_deg(..., use_attitude=True)`，正好對應 `arena/config.py` 現有的 `aa_reference="attitude"` 預設。
- distance 用上面「本地原點」修正後的距離。

**逐 tick 誤差（全 18,002 tick，`fit_final3.py` 輸出）：**

| 欄位 | 最大絕對誤差 | RMSE |
|---|---|---|
| player1 AttackAdvantage | 1.13e-06 | 3.79e-08 |
| player2 AttackAdvantage（全程理論與實際皆為 0） | 0 | 0 |
| player1 PositionAdvantage | 1.04e-05 | 4.15e-06 |
| player2 PositionAdvantage | 2.74e-10 | 1.59e-11 |

全部遠低於驗收門檻 1e-3（殘留的 1e-5～1e-6 等級誤差集中在 distance 剛好卡在 1500 m/3000 m 桶界的極少數 tick，屬浮點/桶界離散化雜訊，非公式錯誤）。

**排除掉的錯誤假設（過程記錄，避免重踩）：**
- `TA_norm=(90-|TA|)/90`（R17 現有寫法，即 `arena/geometry.py:116-121` 的 `norm_angle_advantage`）乘 DF：RMSE 0.11（player1 AttackAdvantage），誤差在 500–1500 m 桶內就已達 20%+，且誤差隨 TA 系統性增大——**不是距離桶或角度定義本身有錯，而是正規化的分母尺度錯了**（應該是 180 不是 90；上限判斷仍是 90°，只是分母換成 180）。
- DF 用呎表（150/500/1500/3000 ft）：明顯更差（RMSE 0.55），確認 DF 一定是公尺表。
- `AA_norm` 用速度向量：RMSE 略差於姿態軸版本，且 player2 PositionAdvantage 的 165 個非零 tick 邊界對不上，確認 `aa_reference="attitude"` 是對的。

---

## C：攻擊錐（HP 扣血）門檻

用 Player2 HP 下降的 44 個 tick（`task_c_cone.py`）做混淆矩陣，判定式：`|TA1(姿態)| <= half_angle` 且 `min_m <= distance_m <= max_m`，**條件在「HP 已顯示新數值」的那個 tick 本身**成立（不是前一 tick）。

**結果：half_angle = 1.0°，range = [500, 3000] 英呎（= [152.4, 914.4] 公尺）——注意這是英呎，跟 A/B 的 DF 公尺表是兩套完全不同的距離單位/門檻！**

混淆矩陣（18,002 tick 全集）：

| | 實際 HP 扣血 (44) | 實際未扣血 (17,958) |
|---|---|---|
| 判定「錐內」 | TP = 44 | FP = 0 |
| 判定「錐外」 | FN = 0 | TN = 17,958 |

完全吻合（44/44，零假陽性零假陰性）。這組門檻正好等於 `arena/config.py` 現有預設：`cone_half_angle_deg=1.0`、`attack_min_range_ft=500.0`、`attack_max_range_ft=3000.0`（R6/Q1 已答的全錐 2°=半角 1°），以及 `kill_seconds=3.0`、`kill_requires_continuous=False`（180 HP / 60 Hz = 3.0 秒累積，7 段不連續的 44 tick 總和，證實是累積制不是連續制）——**這部分 `arena/referee.py:184-194` 現有邏輯已經正確，不用改**。

---

## E：g_acc 定義與 9G 事件

**結論：host 的 `player{1,2}_g_acc` 欄位就是 client 封包 `obs[14]`（ICD `own_g_acc`，`arena/sim.py:46` `OBS_ICD_KEY_NAMES[14]`）本身，沒有任何轉換。**

對齊方法：client CSV 只有一個 round（`round==1`，32,104 列），其中 `hold==0`（真實新封包，非重送）的有 18,879 列——比賽實際 18,002 tick 多 877 筆。用 lat/lon/alt 核對，取 hold==0 序列的第 877 筆之後對齊 host 的第 0 筆，逐 tick lat/lon 誤差 < 3e-5°（float32 傳輸精度等級），g_acc 兩邊相關係數 **0.99999999526**，全程平均絕對差 2.6e-6，本質上就是同一個數字（`task_e_gacc2.py`）。

**9G 事件（8 個 tick，t=222.650–222.767，峰值 9.331G @ t=222.683）：**

| t | host g_acc | client obs14 | client elevator | host elevator |
|---|---|---|---|---|
| 222.650 | 9.0522 | 9.0522 | -1.0000 | -1.0000 |
| 222.667 | 9.1951 | 9.1951 | -1.0000 | -1.0000 |
| 222.683 | 9.3309（峰值） | 9.3309 | -1.0000 | -1.0000 |
| 222.700 | 9.2746 | 9.2746 | -1.0000 | -1.0000 |
| 222.717 | 9.2190 | 9.2190 | -1.0000 | -1.0000 |
| 222.733 | 9.1610 | 9.1610 | -1.0000 | -1.0000 |
| 222.750 | 9.0983 | 9.0983 | -1.0000 | -1.0000 |
| 222.767 | 9.0314 | 9.0314 | -1.0000 | -1.0000 |

（前後每個 tick 一致，見 `task_e_9g.py` 完整輸出；elevator 在整段窗口前後都釘在 -1.0000，沒有任何降低。）

**根因：不是量測量不同（兩邊 g 完全一致），是 SafetyWrapper 的 G-limit 規則沒有生效，而且是全程系統性失效，不只這 8 個 tick。**

`arena/agents/safety.py:104-109`：
```python
if abs(nz) > cfg.g_soft:                       # g_soft=7.0
    would_increase = action[1] * nz > 0.0      # <-- 問題在這行
    if would_increase:
        scale = clip((cfg.g_hard - abs(nz)) / (cfg.g_hard - cfg.g_soft), 0, 1)  # g_hard=8.5
        action[1] = action[1] * scale
```
這行假設「elevator 指令與 nz 同號代表繼續往同方向拉會讓 |G| 更大」，此假設抄自 `arena/agents/directions.py:26-32`（`ELEVATOR_PULL_SIGN=-1.0`，在 **arena 自己本機的 JSBSim 測試**中量到：拉桿（elevator 負）→ nz 變得更負）。但官方主機的實際 telemetry 完全相反：整場比賽 `player1_elevator_cmd` 與 `player1_g_acc` 相關係數 **-0.943**，`elevator*g_acc` 乘積在 **99.88%** 的 tick 是負的（`|elevator|>0.5` 的強指令 tick 則是 **100%** 反號，`task_e_sign.py`）——也就是說在官方主機上，拉桿（elevator 負）對應 **g_acc 變正**且持續升高。因為符號完全相反，`would_increase = action[1]*nz>0` 在真正拉 G 的時候幾乎永遠算出 `False`，G-limit 規則形同**從未對官方主機生效**，才會讓這次 9.33G（超過 8.5 硬上限 110%）全程零介入。這是一個在 arena 自己本機測試會通過、但對真正比賽主機完全失效的競賽等級安全性 bug。

---

## F：`arena/geometry.py` / `referee.py` / `config.py` / `sim.py` / `agents/safety.py` 需要修改的清單

| # | 檔案:行號 | 主機的定義 | 我們現有的定義 | 建議改法 |
|---|---|---|---|---|
| 1 | `arena/geometry.py:116-121`（`norm_angle_advantage`） | `(180-|angle|)/180`，`|angle|>=90` 時為 0 | `(90-|angle|)/90`，`|angle|>=90` 時為 0 | 分子分母改成 180；上限判斷（90°）不變 |
| 2 | `arena/geometry.py:124-126`（`position_advantage`） | AttackAdvantage 與 PositionAdvantage 是主機 CSV 裡**分開輸出**的兩個欄位（TA 項、AA 項），供逐 tick 比對 | 目前把兩項直接加總成單一 `P_t` | 若只要 `S_adv` 總分不用拆；若要跟主機 CSV 逐欄位對答案（本任務需求），建議 `position_advantage` 改回傳 `(attack_term, position_term)` tuple 或新增兩個獨立函式 |
| 3 | `arena/config.py:79-82`（`w_base/w_time/w_g/w_pos`） | 用本局資料最小平方精確擬合（殘差 ~3e-11）：`ΔFinalAdvantage = 1×AttackAdvantage_t + 1×PositionAdvantage_t − 100×ΔGForceOverload_cum + 10000×ΔKills_cum`，即 `w_time=10000, w_g=100, w_pos=1`（`w_base` 本局未觸發擊殺，無法驗證） | `w_time=2000, w_g=1000, w_pos=10`（註解標明是「公告參考值」） | 公告參考值與官方主機實測明顯不同（`w_time`/`w_pos` 差 5 倍、`w_g` 差 10 倍），建議把這組實測值另存一份 preset（如 `w_time=10000,w_g=100,w_pos=1`），並在註解註明兩者出處與差異，供隊伍決策要用哪組 |
| 4 | `arena/sim.py:73-74,159-160,203`（固定原點 `_ORIGIN_LAT/LON_DEG=23,121`） | 主機實際場地在 25.3°N，任何用固定遠端原點算的距離都會偏 1-2% | `DualSim` 每個 tick 都用這個固定遠端原點轉 NED | 對 arena 自己的內部對戰無影響（出生點=原點）；但若要拿 `arena/referee.py`／`geometry.py` 回放/驗證官方主機 CSV（就是本任務在做的事），必須改用**逐 tick 本地原點**（例如以 Player1 當下 lat/lon 當原點），本任務的 `recompute_local.py` 已示範作法 |
| 5 | `arena/agents/safety.py:104-109`（G-limit `would_increase`） | 官方主機上 elevator 與 g_acc(`obs[14]`) 符號相反（見 E 節），與 `arena/agents/directions.py` 本機量測的符號假設矛盾 | `would_increase = action[1]*nz > 0`，直接套用本機量測的同號假設 | 這是本次分析中最關鍵的競賽風險：G-limit 對官方主機形同沒開。建議不要寫死符號常數，改成比賽開局用前幾個 tick 的 `(elevator_cmd, Δnz)` 動態校準符號，或至少把判斷式改成同時接受兩種符號並取「會讓 |nz| 更接近/超過 g_hard」的那個方向，而不是預設同號 |
| 6 | `arena/referee.py:184-194`（攻擊錐 `in_env`/`kill_seconds`/`kill_requires_continuous`） | half=1.0°、range=[500,3000] ft、累積制（非連續）3 秒 | 同上（`cone_half_angle_deg=1.0`, `attack_min/max_range_ft=500/3000`, `kill_requires_continuous=False`, `kill_seconds=3.0`） | **已正確，不用改**（Task C 混淆矩陣 44/44 全對） |

---

## G：FinalAdvantage 起始值 439.97 的解釋

**成立，且擬合殘差達機器精度等級。**

用整場資料最小平方回歸：
```
ΔFinalAdvantage[i] = c1*AttackAdvantage[i+1] + c2*PositionAdvantage[i+1] + c3*(-ΔGForceOverload[i]) + c4*ΔKills[i]
```
解出 `c1=1.0, c2=1.0, c3=100.0, c4=10000.0`，最大殘差 3.13e-11（`task_g_finaladv.py`）——這就是 F 節第 3 條的權重來源，同時也證實 `FinalAdvantage` 是「瞬時 AttackAdvantage/PositionAdvantage 值逐 tick 累加」而非平均。

起始值：`FinalAdvantage[0] = 439.97`，此時 `AttackAdvantage[0]=0`、`PositionAdvantage[0]=0.50263`，`439.97 / 0.50263 = 875.34`。這代表「相當於 875 個 tick、每個都貢獻 t=0 那個瞬時 PositionAdvantage 值」的累積量——與 client 端獨立觀察到的「hold==0 的 OBS 封包數 18,879 減去比賽正式 18,002 tick ＝ 877」幾乎完全吻合（差 2 tick／0.2%，因為 pre-round 期間 PositionAdvantage 並非完全常數，875 vs 877 的落差完全在合理範圍內）。**結論：host 在正式計分的 t=0.033 之前，已經用同一套公式對 INIT→START 之間、大約 875–877 個 tick（約 14.6 秒）的暖機/初始化畫面持續累加分數，`host_record.csv` 只是從某個時間點開始落地記錄，並非從分數真正歸零那刻開始。**

---

## 本局比賽總結（供 `docs/e2e-official-host.md` 第 4 節引用）

- 勝負：`system_Final_whoiswinner` 全程 0，只有最後一列（t=300.05）變成 1，判定 **Player1（我方 bfm_v0）獲勝**（FinalAdvantage 終值 35,333 vs 505；比賽跑滿 300 秒以 `time_remaining=0` 計時器到時結束，非擊殺結束）。
- HP：Player1 全程 180（未被鎖定）；Player2 從 180 掉到 136（44 tick 錐內，分 7 段：t≈80.8/103.8/109.9/126.9/219.6/222.1/238.8，皆未達成連續/累積 3 秒＝180 tick 的擊殺門檻）。
- 錐內／攻擊時間：Player1 累積攻擊優勢時間（`Kills` 欄位）44/60 = 0.733 秒；Player2 全程 0。
- 高度：Player1 7,688.7–10,985.3 ft；Player2 9,892.6–10,234.0 ft（Player2 全程接近初始高度，符合「level-flight PID controller」的描述）。
- G 力：Player1 -2.49G ~ +9.33G（8 tick 超過 9G，36 tick 超過 8.5 硬上限）；Player2 -1.47G ~ +4.08G。
- 對手身分：`player2_runtime.log` 明確記載 `[BOOT] Random level-flight PID controller ready (SAC disabled)`，PID 模式固定 `Turn Right, Target Roll=+60°`，證實是主辦公告的內建規則式對手，非 SAC。
- 我方 client 端 60 Hz 表現（`player_bfm_20260919-162211.log` SUMMARY）：OBS recv 18,879、CMD sent 32,104、hold（重送）13,225、bad-size 0、unpack errors 0；bad-size/unpack errors 均為 0 代表協定層完全無異常。
- 檔案位置：全部原始資料在 `runs/official-host/2026-09-19-1640/`（`host_record.csv`/`host_record.acmi`/`player2_runtime.log`/`player_bfm_20260919-162211.{csv,log}`）。
