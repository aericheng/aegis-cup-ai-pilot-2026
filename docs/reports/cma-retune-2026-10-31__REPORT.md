# pc5 CMA 放寬邊界重調（2026-10-31 → 11-01）— 結果報告

**機械判定（PREREG §7）：REJECT（G1 安全不過）→ NOT_ADOPTED。候選仍是 A150。** 採用與否由使用者拍板；本報告只給數字與解讀。

## 1. 流程摘要

| 項目 | 內容 |
|---|---|
| 搜尋 | `pc5_search.py` CMA-ES，16 維（PREREG §3 邊界，使用者 10/31 確認後未改），λ=16、σ0=0.2、起點 A150；8 workers、BelowNormal；10/31 13:39 啟動 → 11/01 03:22 完成 100 代（reason=max-gens），0 錯誤 |
| 中斷 | 11/01 02:22 第 18 段因 lock mismatch 停機（主對話在搜尋期間改了鎖內三檔；見 §5），三檔還原、53/53 sha 相符後 02:32 從 94 代續跑；對結果無影響（state／bounds 未動） |
| 驗證曲線 | 每 5 代 90 局：20 次全部高於 A150 的 6.52，範圍 7.07–8.06，最高 gen54 8.06，最後 gen99 7.47；σ 0.200 → 0.052 |
| select（§3） | 540 局、0 錯誤、343 s：`selected=best`（gen 55），dJ best +1.62、latest +1.12。逐 seed：95778436 best J 7.96／win 93.3%／kill 66.7% vs A150 6.40／93.3%／52.2%；61387513 best 7.63／96.7%／60.0% vs A150 5.94／88.9%／45.6%；crash 皆 0 |
| Tier 3（§4） | `sp_run.py` 臂 P5＝`pc5/sp_arm_best.txt`；E3 1200、HOST 360、E1 1296，全 rc 0；variant lock 3 檔；HOST 階段第一次以 8 workers 被 `sp_host.py` 拒（上限 6），改 6 重跑 |
| 閘門 | `eng_gates.py --kind D` → `data/P5/gates.json` |

## 2. 閘門結果（對 A150，同 g2-confirm 基準）

| 閘門 | 規則 | P5 | A150 | 結果 |
|---|---|---|---|---|
| G1 安全（E3 1200 局） | 相撞＋觸地 V ≤ A150+1 | **3** | 1 | **不過** |
| G2-E1（15 P+U panel macro） | 配對有效勝率差下界 > −2 pp | +3.24 pp，CI [+1.81, +4.72] | — | 過 |
| G5 HOST（對 M60L8 360 局） | 勝場差 ≥ −2 pp | 346 | 347 | 過（−0.28 pp） |
| Tier-4 旗標 | G2-E1 點估計 ≥ +2 pp | True | — | 被 G1 擋，不進 Tier 4 |

只記錄的指標：
- E3：kill P5 593 vs A150 395（對 `official_sac_1008` 492/600 vs 310/600）；min_dist < 50 m 局數 39 vs 26（幾乎全是對 SAC）；max|G| > 9 局數 0 vs 2；min_alt p1 640 m vs 479 m（P5 飛得較高）。
- E1：min_dist < 50 m 18 vs 5；max|G| > 9 0 vs 1；min_alt p0.1 632 m vs 707 m、最低 409 m vs 583 m。
- HOST：kill 勝 32 vs 27；timeout 勝 314 vs 320；timeout 負 14 vs 13。
- E1 逐 panel 差：thr30_V1B +0.250、thr16_V1B +0.153、dir_M61a +0.063、M60_L5 +0.042、thr30_sac1008 +0.021、V1_BASE_0929b −0.042，其餘 9 個 panel 0（兩臂皆滿勝）。

三次相撞（P5）全對 `official_sac_1008`：L 3000 ft idx 39（min_dist 13.9 m，高度 1942 m）、L 3000 ft idx 5（14.9 m，2644 m）、R 6000 ft idx 3（14.9 m，1761 m）。A150 的 1 次也是對 SAC：R 3000 ft idx 21（14.1 m）。

## 3. 解讀

1. **搜尋確實找到了更強的攻擊參數**：E3 kill +50%、對 SAC 的 kill 由 52% 升到 82%，E1 對能量優勢型對手（thr30_V1B、thr16_V1B）大幅改善，HOST kill 也多 5 局。這和 pc5 目標函數加重 kill 的設計一致。
2. **代價是對 SAC 的近距風險**：P5 的 `merge_break_warning_s` 從 5.0 縮到 3.03 s、`standoff_m` 402 → 576 m、`intercept_min_dist_m` 2000 → 1238 m、`fine_track_deg` 1.5 → 0.5°，整體更貼近對手；E3 min_dist < 50 m 由 26 局增至 39 局，其中 3 局進到 15 m 以內判相撞。相撞在正式計分是雙方皆負，而且只發生在對 SAC（官方範例模型，決賽很可能有隊伍直接用）。
3. **G5 持平、G1 退步 → 依 PREREG 不採用**。這是預登記的規則，不是事後判斷。
4. 可能的後續（需使用者決定，且要另開 PREREG／臂檔）：P5b＝P5 但 `merge_break_warning_s` 回 5.0（或 4.0）只重跑 Tier 3（約 45 分鐘，8/6 workers）。風險：單點回調可能把 kill 增益一起吃掉；而且是搜尋後的事後修補，證據強度低於預登記搜尋。

## 4. fresh verifier

fresh verifier（opus，獨立腳本只讀 jsonl、`python -I`、不 import `runs/*.py`）**6/6 通過**，輸出 `data/P5/verifier_recompute_P5.txt`（80 行）：
- G1：E3 配對 1200/1200，V 3 件全為相撞（觸地 0）、A150 1 件，事件清單與 §2 相同；3 ≤ 2 不成立。
- G2-E1：配對 1296（P 6×144、U 9×48），點估計 +3.2407 pp；用 harness 等價 seed `SeedSequence([20261025031,90,71])` 的 CI [0.018056, 0.047222] 與 gates.json 逐位相同，用 31102026 得 [0.018056, 0.047685]；15 個 panel 差逐一相符。
- G5：360/360 配對，346 vs 347，−0.2778 pp；reason×勝負分布與 §2 相同。
- Tier-4 flag True、verdict REJECT、failed ["G1_safety"]；報告型指標 10 格全部一致（另算 E1 kill 737 vs 733）；不變量：`arm_spec_sha16` 單一、`error` 全 None、manifest spec 與臂檔相同、variant lock 3 檔仍相符。
- 補充觀察：E1 不在 G1 範圍，但 V 在 E1 也有 2 局相撞（A150 0 局），相撞增加不只在 E3。

## 5. 不變量與事故

- 臂：`pc5/sp_arm_best.txt` sha256 `cc5981b68fadd60d3415f9c63ddc2c3fe212a88d3598bbd40ee8a71a2bda7886`；三個 jsonl 的 `arm_spec_sha16` `652c12d58a3ff21c`、`arm_impl` `arena.agents.bfm_v1`。
- 鎖：pc5 `prereg_lock.sha256.txt`（53 檔，`lock=ok:8e7a58d16c4e`）在搜尋每段啟動與 select 時驗過；strong-pool `prereg_lock.sha256.txt`（sp-lock-1／2 rc 0）與 variant lock 3 檔（PREREG.md、sp_arm_best.txt、select_result.json）在 Tier 3 前後驗過。
- 事故：11/01 02:22 driver 因主對話修改鎖內的 `arena/cli.py`、`tools/compare_agents.py`、`arena/agents/udp_bridge.py`（為接公開對手）而 lock mismatch 停機；還原後續跑。Tier 3 結束後（04:4x）三檔已重套修改；**若要再跑 strong-pool（P5b 等），需先還原三檔**。教訓已記 私人的教訓紀錄 2026-11-01 條。
- 檔案：搜尋狀態 `pc5/state5/`（gens.jsonl 100 代＋start-val、best.json gen 55、mean_latest.json、state.json、launches.log）；select `pc5/select_result.json`、`select_console.txt`；Tier 3 `data/P5/{g2_e3,host_g2,g2_e1}.jsonl`、`gates.json|txt`、各階段 console；`sp_launches.log`。

## 6. 後續

- 候選維持 A150；本線記 NOT_ADOPTED。
- 使用者若想試 P5b（單點回調 merge_break_warning），由主對話另開 PREREG 補充段與臂檔再跑 Tier 3。
- 其餘方向：公開對手評估（`runs/public-opponents-2026-11-01/`）進行中。
