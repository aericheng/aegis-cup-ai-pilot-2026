# 公開空戰 AI 對手盤點（2026-11-25）

本專案環境（來源：`docs/opponent-pool.md`、`arena/config.py` 的 `sim_hz=60`）：JSBSim 1v1 F-16（`aircraft/f16`）；官方介面為輸入 26 個 double（己機 20＋敵機 6）、輸出 roll/pitch/yaw/throttle；擊殺＝敵機進鼻軸 ±1°、500–3000 ft 累計 3 秒。arena 已註冊對手：腳本類 `straight`、`bfm_v0`、`bfm_v1`、`host_p2`、`selfplay`、`rl_v1/v2/v3`、C 類 `turn_*`／`weave_*`／`reversal`／`climb_dive_turn` 等；模型類 `official_sac(_1008)`、`thirdparty_sac156`、`korea_gylee20k`、`korea_gylee46k`。

clean-room 聲明：本次未開啟任何 korea_*.py、models/opponents/korea/、含 gylee／korea_1st／gpu_probe 的本機檔、DESIGN-sp6.md。韓國 repo 只看了頁面上的 README 摘要與檔案／資料夾名稱，未讀原始碼，也不轉述實作。

## 結論先講

有線索比現有兩個韓國模型「可能更強」的公開模型，但**只確認到檔名，強度證據為零**：韓國冠軍 repo 的 `final_team_models/` 資料夾列有 另外六個同隊模型（名稱略） 等（頁面註明清單可能不完整）。這些是同一隊的後期／隊友模型，名稱上比 20k／46k 後期，但沒有任何對戰紀錄或名次佐證，且我不能看其內容，無法判斷介面。要不要納入需使用者決定（來源無 LICENSE，本專案既有規則「只供內部評估」仍適用）。除此之外，沒有找到其他可用的公開權重。

## 表格

| 名稱 | URL | 模擬器／機型 | 有權重 | 授權 | 介面相容性 | 強度證據 | 分類 | 備註 |
|---|---|---|---|---|---|---|---|---|
| 韓國冠軍 repo：`final_team_models/` 其餘模型（六個，名稱略） | （網址略） | JSBSim F-16，2026 AI Pilot Top Gun Challenge（韓國）；README 稱觀測／動作／計分跟隨該賽事 BattleServer | 資料夾存在，已開頁面確認名稱；內容與副檔名未確認 | 未見 LICENSE（頁面查無） | 未確認（20k／46k 已有 214D 轉接層，其餘模型是否同介面未確認，且有 GRU 命名者可能需要隱藏狀態） | 無對戰紀錄；僅知該隊為該賽事第 1 名（README 自述） | B（待確認，可能降為 A 或 C） | 最值得下一步查的候選；資料夾內另有說明檔 `모델_실행_안내.md`（模型執行說明），本次未讀（超出 README／檔案清單範圍），建議由使用者決定是否讀 |
| 韓國冠軍 repo：`baselines/` 的 8 個 BT／MPC 對手（行為樹的 .dll／.xml 與兩個 MPC 控制器；名稱略） | （網址略） | 與韓國賽事 BattleServer 的 DLL 介面 | 無神經網路權重；是 Windows DLL 行為樹／MPC 控制器 | 未見 LICENSE | 需要韓國賽事的 DLL 執行環境（README 提到 BattleServer_V1.2_VeryLow）；與本專案 UDP 官方介面不同，要寫轉接層並確認 DLL 能獨立執行 | 無數據；是各隊員手寫的 BT／MPC，強度未知 | B（工作量中到高，且有執行未知 DLL 的安全風險，須走 safe_run） | 價值：多樣化的非學習型對手 |
| 韓國冠軍 repo 本體（已有 gylee_20k、gylee_46k） | （網址略） | 同上 | 已有 | 無 LICENSE | 已接上 | 該賽事第 1 名自述；專案內已有對戰紀錄 | 已在用 | 頁面未顯示最後更新日 |
| 韓國冠軍隊的另一個 repo（帳號略；exploiter／pool 訓練與提交包） | （網址略） | JSBSim F-16、CUDA FDM、PPO＋league self-play、MPC／BT 控制器 | **無**：README 明說權重不上傳 git，Releases 為空 | 無 LICENSE（另有 docs/PROVENANCE.md、NOTICE.md 提及第三方 DLL 權利） | 不適用 | 自稱 1 名解 | C（沒有權重） | 只能當訓練方法參考，clean-room 立場下不讀 |
| 韓國冠軍 repo README 連結的 Release 資產 `final_submission.3-9.zip`（隊伍最終提交包） | 連結由韓國冠軍 repo 的 README 指向；本次未取得實際下載頁，Releases 頁面顯示為空 | 同上 | 未確認（README 說有） | 未確認 | 未確認 | 為「最終提交」，名義上最強 | 未確認，可能 B | 建議使用者人工開 Releases 頁確認是否真的可下載（本次不下載） |
| 他隊公開 repo（名稱略） | （網址略） | JSBSim F-16（本賽事主辦官方範例改版） | 有（SAC 權重，專案內已取得） | 無 LICENSE | 直接可用（已接，`thirdparty_sac156`） | 強度未知 | A（已在用） | 本賽事公開的他隊模型 |
| 另一位參賽者的公開 repo（名稱略） | （網址略） | JSBSim；2026 賽事 | README 未明示權重，未開內容 | 無 LICENSE | 走 UDP Player 形式，需 `udp_bridge`（專案內 docs 已評估） | 該 repo 自述不能推論勝率；專案內已有評估紀錄 `runs/public-opponents-2026-11-01/` | B（專案內已評估過） | — |
| LAG（帳號略） | （網址略） | JSBSim，PPO／MAPPO baseline；SingleCombat 1v1（含無武器任務），機型非 F-16（未確認） | **無**：頁面看不到 results／checkpoints 目錄，README 未提預訓練 | GPL-3.0 | 觀測／動作空間與本專案不同；要自己重寫轉接並重訓 | 無 | C | 253 commits。GPL 與「隨我方模型公開」有傳染疑慮 |
| BVRGym（帳號略） | （網址略） | JSBSim；以超視距為主，有 WVR 場景 | **無**（Releases 空） | GPL-3.0 | 不相容（導彈任務） | 無 | C | 66 commits |
| gym-jsbsim（帳號略） | （網址略） | JSBSim，Cessna172P／F15／A320 | 無訓練權重 | MIT | 只有航向控制任務，不是空戰 | 無 | C | 243 commits |
| jsbgym_models（Hugging Face，帳號略） | （網址略） | JSBSim，J3／F-15／747／PA-28 | 有，但非 F-16 空戰 | 未確認 | 非空戰 | 無 | C | 只從搜尋結果看到清單，未開頁面（未確認） |
| PHI-CTRL-F16-Models（帳號略） | （網址略） | JSBSim F-16 | 有 PPO checkpoint | 未確認 | 任務是致動器故障恢復，非空戰 | 無 | C | 只從搜尋結果看到，未開頁面（未確認） |
| 階層式 MARL 論文（arXiv 2510.11474） | https://arxiv.org/abs/2510.11474 | JSBSim 1v1 dogfight | 頁面無 GitHub／HF 連結：未釋出 | 不適用 | 不適用 | 論文宣稱優於 PPO／SAC | C | 已開頁面確認 |
| 碩士論文（Politecnico di Milano，2026-03，JSBSim F-16 dogfight 基準） | （網址略） | JSBSim F-16 | 未確認（搜尋摘要未提） | 未確認 | 未確認 | 無 | C（未確認，建議之後讀論文內容） | 未開 PDF |
| DARPA AlphaDogfight Trials（Heron Systems） | https://www.darpa.mil/news/2020/alphadogfight-trial | JSBSim | 搜尋結果找不到任何程式碼或權重公開 | 不適用 | 不適用 | 2020 年決賽 5-0 勝人類飛行員 | C | 未公開 |
| 其他韓國賽事隊伍／主辦方 | 無 | 無 | 未找到 | 無 | 無 | 無 | C | 搜尋只找到新聞（290 隊報名、2026-09-17 決賽），沒有第二名以後的 repo |
| 規則式／經典導引律（pure pursuit、lead pursuit） | 無獨立可用的 repo | 無 | 無 | 無 | 無 | 無 | C | 專案內已有 `bfm_v0`／`bfm_v1`、`host_p2` 與 C 類腳本，沒有必要找外部版本 |

## 分類統計

- A（可直接用）：1 項（thirdparty_sac156，已在用）；另 2 個韓國模型已在用，不重複計。
- B（需轉接層）：4 項：韓國 `final_team_models` 其餘模型、韓國 `baselines` 的 BT／MPC DLL、另一位參賽者的公開訓練指南 repo、`final_submission.3-9.zip`（未確認）。
- C（不可用）：LAG、BVRGym、gym-jsbsim、韓國冠軍隊另一個 repo（無權重）、jsbgym_models、PHI-CTRL-F16-Models、arXiv 2510.11474、碩士論文、AlphaDogfight、其他隊伍、規則式獨立 repo。

## 查過的關鍵字與管道

英文：gylee 20k 46k dogfight JSBSim open source model Korea competition github；open source 1v1 dogfight JSBSim reinforcement learning pretrained weights github F-16；AI Pilot Top Gun Challenge 2026 Korea dogfight github solution；LAG Lagrangian air combat JSBSim github CloseAirCombat pretrained models；huggingface dogfight air combat reinforcement learning agent checkpoint JSBSim PPO；AlphaDogfight Trials open source agent Heron Systems released code github。
中文：神盾盃 AI飛行員擂台賽 JSBSim 開源 模型 github 參賽 隊伍。
韓文：AI Pilot Top Gun Challenge 한국항공대 AI 파일럿 공중전 강화학습 github 공개 모델 2위 3위。
直接開啟的頁面：韓國冠軍 repo 主頁、`final_team_models/`、`baselines/`、韓國冠軍隊另一個 repo、另一位參賽者的 repo、他隊的 repo、LAG、BVRGym、gym-jsbsim、arXiv 2510.11474。

查無結果的管道：GitHub 全站搜尋未直接使用（只用網頁搜尋，可能漏掉冷門 repo）；Hugging Face 與 Kaggle 沒有直接搜尋站內，只靠網頁搜尋；神盾盃其他隊伍沒有找到公開 repo（搜尋只命中公告 PDF）；韓國賽事第二名以後無 repo；最後更新日期在 GitHub 頁面抓取結果中全都未顯示，故皆標未確認；完全未查：DCS 社群、中文論文附帶 checkpoint、近三年所有論文的附屬 repo（只看了搜尋摘要）。
