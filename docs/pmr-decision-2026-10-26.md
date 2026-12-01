# PMR 結論與控制律研究線關案（2026-10-26）

> 依據：`runs/pmr-2026-10-26/PMR_PREREG.md`（使用者審過後鎖定）、`runs/pmr-2026-10-26/REPORT.md`、`runs/pmr-2026-10-26/verify/report.md`。`runs/` 的資料與程式不進 git。
> 使用者 10-26 裁決：接受結果，PMR 正式關案。

## 結果

**NO TEMPORAL SEPARATION → KEEP_A150**（由 `pmr_analyze.py` 依 §11 決策表機械判定，fresh verifier 不 import `runs/*.py`、從原始資料獨立重算確認）。

- 912 個全新計畫（round_seed 與歷史零交集），全部有效、0 錯誤；cohort 506（≥300，不追加）。
- **H2 88.93%** [86.6, 90.9]，過：merge 後 TA≤1° 的時間大多在 3000 ft 之外。
- **H1-b 35.52%** [31.4, 39.7]，不過：「機頭先對準、距離 ≥5 s 後才回到攻擊帶」不是普遍型態；6 個 family 沒有一個達到 60%。
- **H3 主 episode B = 229、C = 1**：射程外對準之後，入錐前 TA 又超過 5°，而不是一直對準但距離回不來。
- H4：沒有任何 panel 有 ≥10 個 C 類 episode，無法計算（判定已停在 H1）。

## 解讀

TA 小時通常很遠（H2）是真的，但不能推到「距離拉不回來是主因」。A150 偶爾在遠距把機頭對好，卻在重新形成攻擊幾何前又把角度丟掉。這是 range–angle coupled trajectory problem，不是 throttle、standoff、merge recovery 或單純 aim point 能獨立解掉的局部問題。

## 決定

| 研究線 | 狀態 |
|---|---|
| V4 aim-point（V4-RQC） | CLOSED |
| V5 post-merge recovery（V5-A） | CLOSED |
| PMR／throttle re-closure | CLOSED |
| V6 | NOT OPENED |
| Finals candidate | **A150** |

- 不因 B 類多而另開 range–angle coupling 的 V6：那需要 lead／cut-in／energy／trajectory guidance，是新的大控制律假說，不符合 10/31 前低風險候選切換的時間條件。
- 分支 `origin/v4-rqc`、`v5a-recovery`（本機）只保留作歷史證據，不 merge。
- 到 2026-10-31 23:59（Asia/Taipei）控制律凍結前，只做 finals engineering，不再新增控制律實驗。11/01 公布賽制後，只在 rr panel 驗過的 A150／B150／J2 內依規則判斷是否重選，預設 A150（rr 結論 KEEP_A150；J2 目前沒有 launcher／preflight spec）。賽日出事時的退回鏈另依 `docs/finals-day-sop.md`：A150 → B150 → M60L8 → `V1_BASE_0929b` → `bfm_v0` → `straight`。
