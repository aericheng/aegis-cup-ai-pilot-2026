# 評估對手池（opponent pool）

目的：讓 `tools/eval_gate.py --opponents ...`／`tools/compare_agents.py --opponent ...` 能用名字直接叫出多樣化對手，用來評估我方備戰版本（目前 `arena/agent_spec.py` 的具名 preset `V1_BASE_0929b`）對哪類對手強、哪類弱。三類對手的反應式空戰戰術（追擊/閃避/攔截判斷）一律不在本池內設計——只有既有 agent 重包裝（A 類）、官方 host 內建 Player2 的重現（B 類）、不看敵機的預錄腳本（C 類）。

新增檔案：`arena/agents/host_p2.py`（B 類）、`arena/agents/targets.py`（C 類，含全部 11 個 preset 的 `PRESETS` dict）。註冊點：`tools/compare_agents.py` 的 `AGENT_BUILDERS`（`eval_gate.py` 透過 `compare_agents.build_agent` 解析 `--opponents`，所以新對手都要進這個 dict）、`arena/agent_spec.py` 的 `NAMED_SPECS`（RL 具名 preset）與 `LIGHT_AGENT_BUILDERS`（host_p2／targets 額外註冊一份，讓 `player/player_bfm.py --agent-spec` 也能用，不需要 torch/SB3）。

## 用法

```
.venv/Scripts/python.exe tools/eval_gate.py \
    --candidate V1_BASE_0929b --baseline bfm_v0 \
    --opponents turn_l2g,turn_r4g,turn_r6g,climb_spiral,dive_spiral,weave_p8,weave_p16,speed_cycle,vertical_s,host_p2,rl_v1,rl_v2,rl_v3,self \
    --distances 6000 --quick --out runs/opp-eval
```

`self`（候選/基準各打自己的第二個實例）、`bfm_v0`、`official_sac`、`safe_official_sac` 是既有名字，直接可用，不在本次新增範圍內。每個 B/C 類對手都可以用 `name:field=value,...` 覆寫其 config dataclass 欄位（例如 `turn_r6g:energy_dive_s=5.0`），語法與既有 agent 完全一致（`arena/agent_spec.parse_agent_spec`）。

## A 類：既有 agent 重新包裝

| 名字 | 行為 |
|---|---|
| `self` | 候選/基準各自對自己的新實例（eval_gate 內建語意，見其 module docstring） |
| `bfm_v0` | 既有 B 層規則式 agent，未改動 |
| `official_sac` | 官方 SAC checkpoint（`arena/agents/official_sac.py`），未包 SafetyWrapper |
| `safe_official_sac` | `official_sac` 外包 `SafetyWrapper` |
| `rl_v1` | `V1_BASE_0929b` 的 bfm_v1 控制律＋`models/deploy/rl_v1.zip`（RL-tracking，`rl_tracking=True`；複製自 `runs/rl/rl-v1-1m-2026-09-30/final_model.zip`）驅動粗追/G 決策 |
| `rl_v2` | 同上，模型換成 `models/deploy/rl_v2.zip`（複製自 `runs/rl/rl-v2-2m-2026-09-30/final_model.zip`；feature_version=2，43 維觀測，`arena/rl/deploy.py` 依 checkpoint 的 `observation_space` 維度自動判斷） |
| `rl_v3` | 同上，模型換成 `models/deploy/rl_v3.zip`（複製自 `runs/rl/rl-v3-2m-2026-09-30/best_model.zip`；09-30 的評估用的是這個 best，不是該 run 結束時另存的 `final_model.zip`） |

`rl_v1`/`rl_v2`/`rl_v3` 是 `arena/agent_spec.py` `NAMED_SPECS` 的具名 preset，展開後就是 `V1_BASE_0929b` 的完整 spec 字串再加 `,rl_tracking=True,rl_model=<checkpoint>`——除了模型路徑以外，與 `runs/eg-rlv{1,2,3}*-sac-s*-2026-09-30.log` 裡歷史上實際跑過的 `--candidate` 字串逐字一致，只是包成好記的名字。模型路徑在 2026-10-06 由 `runs/rl/...`（訓練輸出，被 `.gitignore` 排除）改成 `models/deploy/` 底下進了 git 的副本；兩邊的檔逐位元組相同，來源對照在 `models/deploy/README.md`，sha256 在同資料夾的 `SHA256SUMS`。三個 checkpoint 檔案存在性有獨立測試覆蓋（`tests/test_opponent_pool.py::test_class_a_rl_named_presets_registered_and_point_at_real_checkpoints`），內容的 sha256 由 `tests/test_deploy_models.py` 核對。`docs/rl-spec.md` 記載 RL-V1 當時的評估結論是 0 擊殺／REJECT；這裡只是把既有、已評估過的 checkpoint 包裝成可點名的評估對手，不代表重新採用。

## B 類：官方 host 內建 Player2 重現（`host_p2`）

`arena/agents/host_p2.py` 的 `HostP2Agent`：不看敵機，定高定速、以 ±60° 坡度盤旋，每 20 秒重新擲一次「左轉/右轉」銅板。

**擬合依據**（4 場真實官方 host 對局：`runs/official-host/{2026-09-19-1640,2026-09-25-0322,2026-09-26-v1base,2026-09-29-v1base0929b}/`）：

- `player2_runtime.log` 開機訊息 `[BOOT] Random level-flight PID controller ready (SAC disabled)`，`[PID]` 逐 tick 列印 `Mode: Turn Right/Left, Target Roll=±60.0 deg, Target Pitch=... deg, Target Alt=... ft, Target Vc=... kts`——目標坡度在 4 場比賽裡全部恰好是 ±60.0°。
- 4 場比賽裡 `Turn Left/Right` 切換的時間點全部落在 20 秒的整數倍（例：0/60/120/160/180/200/240s；0/20/60/80/100/120s），與「每 20 秒獨立擲一次銅板，擲到同邊就看不出切換」的模型一致。
- `Target Alt`／`Target Vc` 整場等於該局的初始高度／初始校正空速，從不漂移。
- `Target Pitch` 從未超出 (-5°, +10°) 的範圍，且與高度誤差的關係（例：約 340 ft 誤差 → +3.4°）跟 `arena/agents/straight.py` 的 `ALT_ERROR_TO_PITCH_DEG_PER_FT=0.01` 與 `PITCH_CLAMP_DEG=(-5,10)` 完全一致——`host_p2.py` 直接從 `straight.py` import 這些常數與同一組滾轉/俯仰/油門 PID 結構，只把目標坡度從 0 換成 ±60° 並加上 20 秒重擲計時器。
- `base_throttle` 從 `straight.py` 的 0.5（平飛配平）重新擬合成 0.390（4 場 `player2_throttle_cmd` 欄位平均：0.378／0.385／0.410／0.386）。

**數值驗證**（`arena` 目前的 ArenaConfig 下重新模擬，4 個 seed、t=30–210s 窗口內的統計，對照 4 場真實紀錄 t≥30s 的統計平均）：

| 指標 | 真實平均 | 模擬平均 | 差距 |
|---|---|---|---|
| 校正空速均值（kt） | 341.0 | 339.7 | 1.3 |
| 校正空速標準差（kt） | 0.31 | 0.39 | 0.09 |
| 油門指令均值 | 0.390 | 0.429 | 0.04 |
| G 值均值 | 1.40 | 1.63 | 0.23 |
| 高度標準差（ft） | 61.6 | 69.8 | 8.2 |
| \|坡度\| 均值（deg） | 39.0 | 57.4 | 18.4 |

前四項擬合良好；最後一項（`|坡度|` 均值）是已知殘留落差：本重現的滾轉 PID 約 1–2 秒內收斂到 ±60° 並幾乎整個 20 秒窗口都停在那裡，所以時間平均的 |坡度| 偏高且標準差偏小（5–7°）；真實紀錄的坡度標準差高達 21–30°，代表真機大部分時間其實停留在中間角度——可能是更慢/更軟的真實滾轉律，或是一個連續來回擺動而非「每 20 秒重新鎖定一個新目標」的模型。沒有 `player2_pid.py` 原始碼可比對，只能誠實記錄這個落差，不聲稱完全重現。

**2026-10-05 注意**：上表的「模擬」欄是舊飛機（起落架放下、燃油逐步加滿）的結果，「真實」欄來自舊版 HOST。下一版 HOST 的 P2 也會換成起落架收起、鎖滿油的飛機；`base_throttle = 0.390` 要等新版 HOST 的對局紀錄才能重新擬合與驗證（`docs/physics-fuel-gear-impact-2026-10-05.md` §5）。

## C 類：不看敵機的腳本式目標剖面（`arena/agents/targets.py`）

共用控制設計：滾轉/俯仰/油門沿用 `straight.py` 的 PID 增益與限幅（只是把目標從「恆為 0／平飛」換成各 preset 自己的目標），固定 G 轉彎則改用 `safety.py` 同款的 nz（G 值）直接回授（`elevator = clip(g_kp*(nz-target_g)+..., -1, 0)`），並加俯仰率（`own_q_radps`，阻尼係數與 `bfm_v1.py` 的 g-loop hook 同量級）做阻尼。全部 11 個 preset 的 `act()` 只讀 `obs[0:20]`（己方 ICD 欄位），`obs[20:26]`（敵機欄位）完全不讀，由 `tests/test_opponent_pool.py::test_class_c_ignores_enemy_obs` 逐 tick 餵入巨大隨機敵機資料驗證動作位元不變。`tools/compare_agents.py`／`arena/agent_spec.py` 的 builder 一律外包 `SafetyWrapper`。

| 名字 | 行為 | 關鍵參數 |
|---|---|---|
| `turn_l2g` | 定高左轉 2G 等速盤旋 | 坡度 -60.0°（=acos(1/2)），直接 G 回授目標 2.0G |
| `turn_r2g` | 定高右轉 2G（turn_l2g 鏡像，2026-10-04 補，拆轉向／G 混淆） | 坡度 +60.0° |
| `turn_l4g` | 定高左轉 4G（turn_r4g 鏡像，同上） | 坡度 -75.52° |
| `turn_r4g` | 定高右轉 4G 等速盤旋 | 坡度 +75.52°（=acos(1/4)），直接 G 回授目標 4.0G |
| `turn_r6g` | 定高右轉 6G 等速盤旋 | 坡度 +80.41°（=acos(1/6)），目標 6.0G；**冷啟動直接拉桿 G 只會頂到約 4.5G 就不再上升**（實測：不論增益怎麼調都卡住，速度持續衰減），改成先 4.5 秒翼平卸載俯衝全油門「積能」再拉起（`energy_dive_s=4.5,energy_dive_elevator=0.25`，真實空戰的「unload 增速再拉」能量管理手法），6 個隨機 seed 實測穩定在 5.67–5.69G（誤差 0.31–0.33，在 ±0.5G 內），最低高度 ≥ 6300 ft（遠高於 SafetyWrapper 的 1968 ft 觸地保護線），`SafetyWrapper` 全程不需介入 |
| `climb_spiral` | 30° 坡度緩爬升螺旋 | 爬升率 +15 ft/s（約 900 ft/min），高度上限 30000 ft（到頂後改為定高） |
| `dive_spiral` | 30° 坡度緩下降螺旋 | 下降率 -15 ft/s，高度下限 4000 ft（守下限；`SafetyWrapper` 的 1968 ft 觸地保護是更底層的備援） |
| `weave_p8` | 水平 S 形蛇行，週期 8 秒 | 坡度正弦振幅 35° |
| `weave_p16` | 水平 S 形蛇行，週期 16 秒 | 坡度正弦振幅 35° |
| `speed_cycle` | 直飛，油門/速度週期變化 | 速度正弦振幅 ±60 kt，週期 20 秒 |
| `vertical_s` | 翼平，高度上下波動 | 高度正弦振幅 ±1500 ft，週期 30 秒 |

**2026-10-05 注意：上表的 G 值是在舊物理下調校與驗收的**（開局只有 3,000 lb 油、起落架放下；`ArenaConfig(fuel_mode="legacy_fdm", gear_mode="legacy_fdm")` 可重現）。主辦公告新版 HOST 每個 step 鎖滿油、開局收起落架（`docs/arena-spec.md` Q21、Q22），arena 預設已跟著改：飛機從第 1 步起就是 30,584 lb（舊物理是 20,630 lb 起、邊飛邊補油，30 秒時約 23,200 lb）。G 迴路的目標沒變，但實際拉得到的 G 變了（3 個 seed、8–25 秒平均，`tests/test_opponent_pool.py` 兩種物理都有釘）：

| 名字 | 舊物理 | 新物理（預設） | 新物理下的樣子 |
|---|---|---|---|
| `turn_l2g`／`turn_r2g` | 1.88–1.96 G | 1.83–1.95 G | 與標稱相符 |
| `turn_l4g`／`turn_r4g` | 3.68–3.85 G | 3.43–3.56 G | 邊爬升邊掉速（25 秒時校正空速約 275–305 kt），G 從 16 秒時的約 3.65 掉到 25 秒時的 2.9–3.3 |
| `turn_r6g` | 5.67–5.69 G | 4.38–4.41 G | 校正空速約 367–383 kt 的下降盤旋，穩定在 4.4 G 左右 |

把 `turn_r6g` 的積能俯衝拉長（`energy_dive_s` 試了 6／8／10／12／15 秒）沒有辦法乾淨地回到 6 G：6 秒時平均 4.6–5.0 G、最低高度 3,200–5,450 ft；8 秒時平均有 5.5–5.6 G，但那是俯衝到 2,350–3,000 ft 之後的高 G（最大 7.7 G），推測是 `SafetyWrapper` 拉起造成的（沒有直接量），不是穩定盤旋；10 秒以上平均反而更低（2.9–4.7 G），最低高度掉到 650–2,400 ft。也就是滿油的飛機在這個速度與高度撐不住名義上的 6 G。**這三個 preset 沒有重調也沒有改名**——要重調、改名還是照現狀當「拉到極限的轉彎靶機」用，待使用者決定。

## 測試與驗收

`tests/test_opponent_pool.py`（66 項，`.venv/Scripts/python.exe -m pytest -q tests/test_opponent_pool.py`）涵蓋：三類對手皆可用名字由 `compare_agents.build_agent`／`arena.agent_spec` 解析＋建構；`rl_v1`/`rl_v2`/`rl_v3` 的 checkpoint 檔案確實存在；11 個 C 類 preset 逐 tick 證明不讀敵機欄位；每個新對手都能建構並跑完一局短回合（`run_round`，不崩潰、不相撞、分數非 NaN）；`dive_spiral`／`climb_spiral`／`host_p2`／`turn_r6g` 30 秒內最低高度不觸地；五個定 G 盤旋 preset（`turn_l2g`／`turn_r2g`／`turn_l4g`／`turn_r4g`／`turn_r6g`）各三個 seed 實測 G 值在 ±0.5G 內且不超過 9G 硬上限（2026-10-05 起這一項釘在舊物理 `legacy_fdm`；另加一項在新物理預設下釘實測值 1.9／3.5／4.4 G ±0.25）；`V1_BASE_0929b` 搭配 eval_gate 既有的 `self` 選項確認可用。

## 新增三個轉彎＋垂直對手（2026-10-15，使用者定案，選用）

目的：逼出追蹤器在視線角速率（LOS rate）與能量管理上的缺陷（`turn_r6g` 已讓我方擊落率 0%，再補會轉彎又會上下的對手）。只新增 `arena/agents/targets.py` 的 `PRESETS` 三條，不改既有 preset 與邏輯；`target_g` 不設，走高度保持俯仰迴路（含坡度補償，`targets.py:200-210`）。名字可直接當 `--opponents` / agent spec 使用（`compare_agents.AGENT_BUILDERS`、`agent_spec.LIGHT_AGENT_BUILDERS` 由 `PRESETS` 自動展開）。

| 名字 | 行為 | 關鍵參數 |
|---|---|---|
| `weave_vs` | S 形蛇行＋高度波動 | 坡度正弦 ±35°／16 秒；高度正弦 ±1500 ft／30 秒 |
| `reversal` | 大角度反轉＋高度波動 | 坡度正弦 ±75°／24 秒；高度正弦 ±2000 ft／40 秒 |
| `climb_dive_turn` | 60° 坡度定向盤旋＋大幅爬降 | 坡度 +60.0°；高度正弦 ±3000 ft／40 秒 |

驗證（`runs/opponent-presets-2026-10-15/validate_presets.py`，結果 `results.json`，90 局）：preset 當 A 方、`straight` 當 B 方，**未包 `SafetyWrapper`**（比 `compare_agents` 的 builder 嚴格）；開局 `arena` 預設與 `host_1008`，初始距離 3000／6000／9000 ft × 每格 5 局（seed 0 的 `SeedSequence.spawn`），每局 300 秒。下表每列彙整 15 局（3 距離 × 5 局）；CAS 為校正空速，G 為 `obs[14]`（`own_g_acc`），坡度為實際滾轉角。

| preset | 開局 | 墜毀 | 結束原因 | 最低高度 (m) | max｜G｜ | 最低 G | CAS (kt) | 實際坡度 (°) |
|---|---|---|---|---|---|---|---|---|
| `weave_vs` | arena | 0/15 | 全為 timeout（300 s） | 3923 | 2.85 | -0.85 | 340–531 | -36 至 36 |
| `weave_vs` | host_1008 | 0/15 | 全為 timeout（300 s） | 3591 | 2.81 | -0.67 | 340–439 | -36 至 36 |
| `reversal` | arena | 0/15 | 全為 timeout（300 s） | 3781 | 4.82 | -1.62 | 340–531 | -77 至 77 |
| `reversal` | host_1008 | 0/15 | 全為 timeout（300 s） | 3398 | 4.94 | -2.36 | 340–439 | -78 至 78 |
| `climb_dive_turn` | arena | 0/15 | 全為 timeout（300 s） | 3898 | 4.52 | -1.74 | 340–530 | -0 至 64 |
| `climb_dive_turn` | host_1008 | 0/15 | 全為 timeout（300 s） | 3443 | 4.30 | -1.93 | 340–438 | -0 至 65 |

門檻（0 墜毀、最低高度 > 600 m、max｜G｜≤ 9.0）三者皆過。觀察：實際坡度峰值比設定多 1–3°（`reversal` 到 ±77–78°）；`reversal` 與 `climb_dive_turn` 的 max｜G｜ 為 4.3–4.9 G，含俯仰轉換的暫態，高於 75° 或 60° 坡度的平飛等效 G（約 3.9 G、2.0 G）；三者在俯衝改出時都會出現負 G（最低約 -2.4 G，`reversal` host_1008）。`host_1008` 開局的最高 CAS（約 439 kt）低於 `arena` 開局（約 531 kt）。

## D 類：公開的他隊模型（2026-11-01，使用者定案納入）

網路上公開的**其他參賽者**訓練成果，用來看候選對「別人真的訓練出來的策略」強不強。權重放 `models/opponents/`（來源、commit、sha256 與隔離載入測試結果見該資料夾的 `README.md`），載入器是 `arena/agents/third_party_sac_1008.py`：和 `official_sac_1008` 用同一份 10/08 官方 `player1_Loadmodel.py` 做前後處理，只換權重檔，所以只收「觀測 20 維、動作 4 維、沒改官方介面」的 SAC checkpoint。註冊點同 A 類（`tools/compare_agents.py` 的 `AGENT_BUILDERS`、`arena/cli.py` 的 `AGENT_FACTORIES`），名字由 `THIRD_PARTY_SAC_MODELS` 自動展開成 `<name>`（裸策略）與 `safe_<name>`（包 `SafetyWrapper`，可用 `safe_<name>:look_ahead_s=8.0` 覆寫 `SafetyConfig`）。

| 名字 | 來源 | 說明 |
|---|---|---|
| `thirdparty_sac156`／`safe_thirdparty_sac156` | （他隊公開 repo，名稱略） | 10/08 官方套件只改 reward 後微調的 SAC。強度未知 |

安全規則：SB3 的 `SAC.load` 會 unpickle，等於執行第三方資料；新增前必先用 `tools/safe_run.py` 在隔離、限記憶體的程序載入並比對 space，通過才登記。測試：`tests/test_third_party_sac.py`（sha256、space、兩個名字可建、兩實例互不干擾、同 seed 逐 tick 決定性）。

另一個公開專案 （另一位參賽者的公開 repo，名稱略；UDP Player 形式）不是 SAC checkpoint，若要接進來要走 `udp_bridge`（arena 扮 HOST、他的 player 另開程序），評估紀錄在 `runs/public-opponents-2026-11-01/`。

（此節描述未附的第三方模型轉接層，公開版略去）
