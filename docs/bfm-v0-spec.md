# BFM v0 ＋ 安全包裝 規格（2026-09-19）

> 對應 `TASK-STATE.md` §2c「下一步（規格 ②）」。競技場規則見 `docs/arena-spec.md`；agent 介面見 `arena/agents/base.py`、範例 `arena/agents/straight.py`。
> 里程碑：在 arena（`beam_passing`、`raw_sum`）**對 straight 10/10 勝且 ≥9 局擊殺；對 official_sac 勝率 ≥ 0.6；全程 0 撞地、0 相撞、T_G = 0**。

## 0. 為什麼是規則式

- 官方 SAC baseline 實測無害（`runs/t9-beam/`：10 局 T_att 全 0、從未拉近到 914 m 內、4 局不轉向、常俯衝到 ~400 m）。
- 計分結構（勘誤後）：優勢分回合裡 `W_pos·ΣP_t`（尾追 150–500 m、TA/AA 小 → P_t 最高 2.4/tick ≈ 1,440 分/s）與 `W_time·T_att`（2,000 分/s）同量級；擊殺（累積 3 s 在 ±1° 錐＋500–3,000 ft）直接結束回合。→ 目標函數＝**轉向 → 拉近 → 黏在後方 150–450 m → 進錐累積 3 s**。（**2026-10-06 補**：本句的 2,000 分/s 與 1,440 分/s 是公告參考值 W_time=2000、W_pos=10 的舊算法。10/03 公布、2026-10-06 主辦確認新版 HOST 採用的權重是 W_time=10000、W_G=100、W_pos=1，ΣP_t 為逐格純加總不乘 1/60 s：錐內 1 秒＝10,000 分，位置分最高約 2.4/tick≈144 分/s，「黏在後方與進錐幾乎等值」的結論已不成立。）
- 敵機資訊只有位置＋速度向量（ICD 20–25），沒有姿態；己機 20 項見 `arena/sim.py:53-61`。

## 1. 模組

### 1a. `arena/agents/safety.py` — `SafetyWrapper(inner, SafetyConfig)`
包住任何 agent，`act(obs)` 先呼叫 inner 再覆寫／限幅。優先序：地面迴避 > G 限制 > 速度下限。每條規則觸發時計數（`stats` dict），供 log 與測試。

| 規則 | 觸發 | 動作 | 解除 |
|---|---|---|---|
| 地面迴避 | `alt_m < floor_m`（預設 600 m）或 `alt_m − vd_mps·t_look < floor_m`（t_look 預設 5 s；vd 向下為正） | 滾轉回水平（aileron 依 phi 反向）、拉桿到約 5 G（用 nz 回授）、油門 1.0 | alt > floor + 200 m 且爬升中（遲滯） |
| G 限制 | `|nz| > g_soft`（預設 7.0） | 若 inner 的 elevator 會讓 |G| 再增加，按 `(g_hard − |nz|)/(g_hard − g_soft)` 線性縮到 0（g_hard 預設 8.5）；反向解除負荷的指令不縮 | 自然 |
| 速度下限 | `vc < 180 kt` | 油門 1.0；拉桿幅度限 0.3 | 自然 |

注意：JSBSim `accelerations/n-pilot-z-norm` 平飛 ≈ −1（負＝拉）；`velocities/v-down-fps` 向下為正；elevator／aileron 的正負方向**不准用記憶**，用 1b 的 S3 實測定案並寫成常數。

### 1b. `arena/agents/bfm_v0.py` — `BfmV0Agent`（內建 SafetyWrapper）
1. 由 26 個 obs 算敵機相對己機的 LOS：NED 向量（可用 `arena/geometry.py` 現有函式）→ 用己機 phi/theta/psi 轉到機體座標 → 方位角 az、仰角 el、距離 R、接近率 Vc（LOS 方向的相對速度）。
2. **Roll-and-pull 純追蹤**：目標滾轉角 = 讓 LOS 落在機體 x-z 平面（`atan2(y_b, −z_b)`）；aileron = PD（滾轉誤差，p）；elevator = 依 LOS 在 x-z 平面的離軸角比例拉桿，G 目標上限 6.5（留給包裝 7.0 以上處理）；離軸 < 3° 時降增益細追。可加簡單前置（LOS ＋ 敵速×t_lead，t_lead ≤ 1 s）。
3. **距離管理**：R > 800 m 油門 1.0；300–800 m 依 Vc 比例收；R < 300 m 且 Vc > 30 m/s 油門 0；**R < 150 m 禁止再接近**（DF 掉到 0.1、15 m 相撞判負）：油門 0 並把機鼻偏離 LOS（lag）。目標站位 250–450 m（同時在 DF 1.2 帶與錐距 152–914 m 內）。
4. 高度：alt < 1,000 m 時禁止指令俯衝（elevator 不得為推桿），不跟敵機往地面去。
5. rudder 恆 0。輸出 `[aileron, elevator, rudder, throttle]`，範圍 [−1,1]³×[0,1]。
6. 只用 obs 決策，不碰 sim 內部（比賽時 UDP bridge 餵的就是這 26 個值）。

### 1c. 註冊
`arena/cli.py` `AGENT_FACTORIES` 加 `bfm_v0`（含包裝）與 `safe_official_sac`（SafetyWrapper 包 OfficialSACAgent，展示包裝價值）。

## 2. 驗收（tests/test_safety.py、tests/test_bfm_v0.py；arena 跑批放 `runs/bfm-v0-*/`）

| 編號 | 內容 | 通過標準 |
|---|---|---|
| S1 | 合成 obs：alt 300 m、vd +80 m/s、phi 60° | 包裝輸出 aileron 朝水平、elevator 為拉桿（依 S3 常數）、throttle 1.0；`stats["ground"]` +1 |
| S2 | 合成 obs：nz −8.8 且 inner 再拉 vs nz −2.0 | 前者 |elevator| < inner；後者原樣通過 |
| S3 | 真 JSBSim 各 1 s：aileron +0.5 → 記 `p-rad_sec` 正負；elevator −0.5 → 記 Δtheta、nz 正負 | agent 內的方向常數與實測一致（測試直接 assert） |
| B1 | 合成幾何：敵在正前同高／正右 90°／正前上方 30° | 分別：|aileron|<0.05 且 |elevator| 小；aileron 為右滾方向；elevator 為拉桿 |
| B2 | `bfm_v0 vs straight` seed 0 ×10、3000 ft；另 6000 ft ×3、9000 ft ×3 | 3000 ft：10 勝、≥9 擊殺；6000/9000：6 勝、≥4 擊殺；全程 0 撞地／相撞、T_G=0、max|G| ≤ 8.5 |
| B3 | `bfm_v0 vs official_sac` seed 0 ×10、3000 ft | 勝 ≥ 6、bfm 0 撞地、T_G=0 |
| B4 | `bfm_v0 vs bfm_v0` ×4 | 0 撞地、0 相撞（可打滿 300 s） |
| B5（僅回報） | `safe_official_sac vs straight` ×10 | 記撞地次數（對照 t9-beam 的行為） |
| P1 | `act()` 1,000 次平均 | < 0.5 ms（60 Hz 加 UDP 餘裕） |
| D1 | 同 seed 重跑 | `round_0.json` 位元組相同 |
| R1 | 既有 14 測試全過；`official/` 與 `AirCombat_Train_Test/*.py` sha256 不變 | — |

## 3. 不准動

`arena/{referee,geometry,sim,config,match}.py` 原則不改（非改不可時最小改動＋寫進進度檔理由，T1–T11 必須仍過）；`official/`、`AirCombat_Train_Test/*.py` 絕不改；SAC 推論 CPU；不 kill 非自己啟動的程序（PID 39360 是別的訓練 job）。

## 4. 估時
S3 方向實測＋幾何 半天；追蹤律＋距離管理調參 1 天（用 `--rounds 2` 快速迭代，滿跑留到最後）；測試＋跑批 半天。
