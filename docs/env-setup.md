# 環境建置紀錄：AI 飛行員擂台賽官方範例（uv 版）

建立 2026-09-18。目標：在不使用 conda 的前提下，用 uv 建獨立 Python 3.10 環境，跑起官方
`AirCombat_Train_Test/test.py`，載入官方預訓練 SAC 權重 `jsbsim_sac_314400000_steps.zip`，
證明「能飛」（baseline 可用）。

## 目錄結構

- 官方原版（**不可修改**）：`official/ai-pilot-extracted/install-guide/AI空戰競賽系統安裝及測試指引/AirCombat_Train_Test/`
- 工作副本（實際執行處）：`AirCombat_Train_Test/`（整包複製，未改動任何官方程式邏輯，只多跑出 `JSBSimRecording.txt.acmi` 輸出檔）
- 虛擬環境：`.venv/`（uv 建立，位於專案根目錄）

## 指令對照表：官方手冊（conda）vs 實際（uv）

| 步驟 | 官方手冊指令（`1-env-install.txt`） | 實際等價指令（本專案） |
|---|---|---|
| 建立環境 | `conda create -n f16_ai python=3.10` | `uv venv --python 3.10 .venv`（於 repo 根目錄執行；uv 自動下載 CPython 3.10.20，不需先裝 Anaconda） |
| 啟用環境 | `conda activate f16_ai` | 不需 activate；直接用 `.venv/Scripts/python.exe` 或 `.venv/Scripts/uv` 呼叫，或 `uv pip install/run` 在該目錄下會自動偵測 `.venv` |
| 裝模擬器/RL 套件 | `pip install jsbsim`<br>`pip install gymnasium`<br>`pip install "stable-baselines3[extra]==2.4.0"`<br>`pip install tensorboard` | `uv pip install jsbsim gymnasium "stable-baselines3[extra]==2.4.0" tensorboard`（一行裝完，四項合併） |
| 移除 CPU 版 torch | `pip uninstall torch torchvision torchaudio -y` | `uv pip uninstall torch torchvision torchaudio` |
| 裝 CUDA 版 torch | 依顯卡系列擇一 index-url | 本機顯卡為 **RTX 5070 Ti**（RTX 50 系列）→ `uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128` |
| 執行測試 | 雙擊 `B.一鍵啟動test.bat`（內部 `cd /d "%~dp0"` 後 `python test.py`） | `cd AirCombat_Train_Test && ../.venv/Scripts/python.exe test.py`（**cwd 必須是 `AirCombat_Train_Test/`**，因為 `jsbsimFdm.py` 用 `jsbsim.FGFDMExec(None)` 載入的是 pip 安裝的 jsbsim 套件內附的那一份（`<site-packages>/jsbsim/aircraft/f16/f16.xml`，sha256 `78edd905...`），不是 `AirCombat_Train_Test/aircraft/f16/f16.xml`（見 `docs/freeze-manifest-2026-10-09.md` A 節、`docs/physics-fuel-gear-impact-2026-10-05.md` §3.1）；cwd 仍須是該目錄，是因為 `test.py` 用相對路徑載入 `model/jsbsim_sac_314400000_steps`） |

## 實際安裝結果（版本）

```
Python 3.10.20
jsbsim 1.3.1
gymnasium 1.0.0
stable-baselines3 2.4.0
torch 2.11.0+cu128（torch.cuda.is_available() = True，裝置 NVIDIA GeForce RTX 5070 Ti）
torchvision 0.26.0+cu128
torchaudio 2.11.0+cu128
tensorboard 2.21.0
```

## 追加套件（2026-09-19，arena 測試用）

`uv pip install --python .venv/Scripts/python.exe pytest` 裝了 `pytest==9.1.1`（連帶 `exceptiongroup 1.3.1`／`iniconfig 2.3.0`／`pluggy 1.6.0`／`tomli 2.4.1`）。給 `arena/`＋`tests/`（本機 1v1 競技場，`docs/arena-spec.md`）用，跑法：`.venv/Scripts/python.exe -m pytest -q tests/`。

SB3 2.4.0 的 `Requires-Dist` 宣告 `gymnasium<1.1.0,>=0.29.1`、`numpy<2.0,>=1.20`、`torch>=1.13`，
實裝的 gymnasium 1.0.0 / numpy 1.26.4 / torch 2.11.0 均落在允許區間內。

## 遇到的坑與最小修補

1. **torch 預設裝到 CPU 版**：`stable-baselines3[extra]` 會拉一個無 CUDA 的 torch 當依賴（本次解出
   `torch==2.14.0` CPU 版）。必須照手冊先 `uv pip uninstall torch torchvision torchaudio`，
   再用 `--index-url https://download.pytorch.org/whl/cu128` 重裝，否則 GPU 不會被使用
   （這正是 uv-python skill 记录的「地雷 4」）。
2. **未修改任何官方程式碼**。envs 底層以 namespace package 方式匯入（`envs/` 沒有 `__init__.py`
   但 Python 3 支援隱式命名空間套件），在 Python 3.10 下可直接 `import envs.jsbsimEnv.jsbsimEnv`
   不需要補檔。
3. **`test.py` 的迴圈設計上不會自動結束**：`JsbsimEnv.step()` 回傳 `(obs, reward, terminated, truncated, info)`，
   但官方 `test.py` 寫的是 `obs, reward, done, _, _ = env.step(action)`——把 `terminated` 綁到
   `done`、**捨棄了 `truncated`**。環境內建 `max_steps = 18000`（5 模擬分鐘，60Hz）到了只會把
   `truncated` 設 True，`test.py` 完全沒讀這個旗標，所以在正常飛行（未墜毀）時迴圈不會自然停止，
   這與 `5-test.txt` 手冊原文一致：「測試將會持續進行，除了撞地墜毀外不會自動停止，欲結束測試
   請按 Ctrl+C」。這是**官方設計行為**，不是本環境的錯誤。
4. **驗收作法**：因此本次驗收不是等它自然印出 `totalreward`（那要等墜毀），而是**外部加 90 秒
   timeout 的方式終止**（`subprocess.Popen(...).terminate()`，未改動 `test.py` 原始碼一個字），
   驗證重點放在：能不能無錯誤地連續執行大量步數、飛機是否維持在安全高度（未觸發 `own_alt<=50`
   墜機判定）。

## 執行方式（可終止版）

```bash
cd <repo>/AirCombat_Train_Test
../.venv/Scripts/python.exe test.py
# 手動結束：Ctrl+C；或用外部 timeout/subprocess.terminate() 強制中斷（本次驗收採用後者，90 秒）
```

## 驗收結果摘要

- 90 秒內完整跑了約 **15,380 步**（無 traceback、無 error/exception/NaN，`grep` 全部 0 命中）。
- 模型成功用 GPU 推論：`model.device == cuda`。
- 換算模擬時間約 259.8 秒（4.3 模擬分鐘），飛機海拔維持在約 1336 公尺（≈4383 英尺），
  遠高於 50 英尺墜機門檻，全程未觸發墜機判定 → **飛機持續穩定飛行，沒有摔機**，即「能飛」。
- 輸出檔 `AirCombat_Train_Test/JSBSimRecording.txt.acmi` 有持續寫入（46,770 行，含雙機座標／姿態
  時序），可用 Tacview 開啟回放驗證軌跡（本次未安裝 Tacview，未做視覺回放）。
- 進程以外部 timeout 正常終止（非官方程式崩潰），符合「測試持續進行、不撞地不會自動停」的官方
  設計預期。

## 假設

- 已知裝有 Tacview 才能視覺回放 `.acmi`；本次驗收僅以文字時序/是否墜機判定「能飛」，未安裝
  Tacview 做圖形驗證。
- 顯卡型號以 `nvidia-smi` 查得 RTX 5070 Ti（RTX 50 系列）為準，對照手冊選用 cu128 wheel。
- 90 秒 timeout 為本次驗收任意選定的觀察窗，非官方或 SB3 建議值；只用於證明 baseline 可跑，
  不代表完整戰術評估。
