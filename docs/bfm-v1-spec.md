# BFM v1 規格（2026-09-19 晚，主對話依 `docs/bfm-v1-diagnosis.md` 撰寫）

> 目標：在 SafetyWrapper 的 G 上限（軟 7.0／硬 8.5）與高度地板不變的前提下，把 v0「進得了射程帶、但 TA 收不到 1°」與「拉近後彈開到 3–8 km」兩個問題解掉。
> 實作為**新檔** `arena/agents/bfm_v1.py`（從 v0 複製再改，`BfmV1Config`／`BfmV1Agent`），`arena/cli.py` 註冊 `bfm_v1`；**不動** `bfm_v0.py`（A/B 對照用）、`safety.py`、`directions.py`、`arena/` 其他檔、`official/`、`AirCombat_Train_Test/`。
> 計分背景（`docs/arena-spec.md` R22）：主機 exe 權重下錐內 1 秒＝10,000 分、位置分每 tick ≤2.4、超 9G 每秒只扣 100——**錐內時間壓倒一切**，v1 的目標函數就是「帶內 |TA|≤1° 的 tick 數」。

## 0. 診斷結論（摘自 `docs/bfm-v1-diagnosis.md`，v0 對 safe_official_sac 5 局）
- 進帶（152–914 m）tick 佔 15–51%，但帶內 |TA|<1° 只有 0.05–3.6%。
- 五局都反覆「拉近 <300 m → 彈開到 3,000–8,000 m」數次（round 3：t=150 s 233 m／TA 3.5° → t=200 s 6,604 m）。
- 轉向段 25–32 s 才把 TA 收到 10°，同段距離膨脹 0.5–2.6 km；追擊段實際 G 中位數 2.2–2.8，但律法內部 target_g 中位數 3.4–6.1（p90 頂 6.5）——`elev_g_kp=0.16` 純 P 控制有 1.4–2.4 G 穩態落差、elevator 飽和只 0.4–2.3%。
- 遠距油門被站位 P 控制壓到 0.5 附近（全油門 tick 只 33–49%），雖然 A 的 TAS 仍高於 B。
- 對手主要靠垂直能量機動（高度擺幅 4–7 km、TAS 擺幅 244–489 kt），偏航率中位數 2.7–4.6°/s。
- 不成立：速度劣勢、高度地板擋路、轉向方向錯、G 上限不夠。

## 1. 規則變更（v1 = v0 + 下列 R1–R5；v0 的高度守衛、lag_range 後備、SafetyWrapper 全部保留）

### R1 G 迴路：前饋 + P + 小積分（治「target_g 到不了」）
- 先做**校準**：scratchpad 腳本用 JSBSim（同 arena 的 F-16 設定）在 10,000 ft、CAS 250／340／450 kt 各做 elevator 階躍 −0.2／−0.4／−0.6／−0.8／−1.0 各持 3 s，記穩態 nz（obs[14] 慣例，拉為正）。擬合 `elevator_ff(target_g, vc_kt) = −a(vc)·(target_g − 1)`（a 可用三點線性內插或單一常數，看擬合誤差決定），結果寫成 `BfmV1Config` 的表／常數並在 docstring 附校準數字。
- 控制律：`elevator = clip(ff + kp·(nz − target_g) + ki·I, −1, 1)`，`kp` 0.16→0.30 起調，`ki` 小（例 0.05/s）且積分有夾限（|I| ≤ 2 G·s）、在 merge/overshoot 期間與 elevator 飽和時不累積（anti-windup）。
- 驗收 T1（pytest，用真 JSBSim）：340 kt 平飛命令 target_g=5.0，2 s 內 |nz − 5.0| ≤ 0.5 且不超過 6.0；命令 1.3 G 時 2 s 內 |nz − 1.3| ≤ 0.3。

### R2 追蹤律：LOS 角速率前饋（治「5°→1° 收不進」）
- 由 obs 的雙方 NED 速度算相對速度 `v_rel = v_enemy − v_own`，LOS 單位向量 `r̂`，LOS 角速率向量 `ω = (r̂ × v_rel_perp)/range`（`v_rel_perp = v_rel − (v_rel·r̂)

> **（本檔到此中斷、未完成：R2 之後的內容與驗收條件尚未寫入。診斷與排序建議見 `docs/bfm-v1-diagnosis.md` §5。）**
