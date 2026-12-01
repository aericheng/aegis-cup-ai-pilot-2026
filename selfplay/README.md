# selfplay：從零訓練的 PPO self-play 空戰模型

JSBSim 1.3.1 F-16 1v1，物理用 `arena.sim.DualSim`、規則用 `arena.referee.Referee`（與比賽 Host 一致），觀測／獎勵／網路／對手都是自己寫的。設計理由見 [`DESIGN.md`](DESIGN.md)。

所有指令都在 repo 根目錄執行，用 repo 的 venv。輸出一律寫到 `selfplay/out/`（已 gitignore）。

## 測試

```
.venv/Scripts/python.exe -m pytest selfplay/tests -q
```

## 訓練

```
# 新訓練（run 名稱自訂；輸出在 selfplay/out/<run>/）
.venv/Scripts/python.exe selfplay/train.py --run smoke --total-steps 500000 --n-envs 16 \
  --save-every 100000 --snapshot-every 100000

# 從 checkpoint 續訓（--total-steps 是「再多訓練幾步」；沿用原 run 目錄與 config.json）
.venv/Scripts/python.exe selfplay/train.py --resume selfplay/out/smoke/checkpoints/latest.zip --total-steps 100000

# 正式實驗建議參數（約 8 小時／1 億步，見 DESIGN.md §7–8）
.venv/Scripts/python.exe selfplay/train.py --run sp-v1 --total-steps 100000000 --n-envs 16 \
  --n-steps 2048 --batch-size 8192 --snapshot-every 1000000 --save-every 2000000
```

常用參數：`--seed`、`--lr`、`--gamma`、`--ent-coef`、`--net 256,256`、`--device cpu|cuda`、`--opening host_1008|arena`、`--round-seconds`、
`--opp-mix selfplay=0.5,a150=0.25,dive_low=0.2,straight=0.05,latest_frac=0.5`。完整清單：`selfplay/train.py --help`。

`selfplay/out/<run>/` 內容：

| 路徑 | 內容 |
|---|---|
| `config.json`（續訓另存 `config_sNN.json`） | CLI 參數與 EnvConfig |
| `checkpoints/ppo_*.zip`、`latest.zip` | SB3 checkpoint，可續訓 |
| `pool/snap_*.npz` | 歷史策略快照（self-play 對手池；也是 numpy 部署格式） |
| `logs/sNN/` | 每個 session 的 `progress.csv` 與 tensorboard event（`tensorboard --logdir selfplay/out/<run>/logs`） |
| `episodes.csv` | 每局一列：對手、勝負、結束原因、雙方最低高度、局長… |
| `throughput_sNN.json` | 該 session 扣掉啟動時間的 env-steps/s |

## 評估

```
.venv/Scripts/python.exe selfplay/evaluate.py --ckpt selfplay/out/smoke/checkpoints/latest.zip \
  --games-per-seat 4 --workers 12 --tag smoke_latest
```

對 `straight`、A150、`dive_low` 各打 `2 × games-per-seat` 局（兩個座位各半，同一組 seed），完整 300 s 規則局，策略走部署路徑（只看 ICD obs 的 `PolicyAgent`）。輸出 `selfplay/out/<run>/eval_<tag>.json`（逐局＋彙總）與 `eval_<tag>.md`：勝／負／平、擊殺、被擊殺、我方墜毀、敵方墜毀、相撞、時間到、最低高度、平均最低高度、平均局長。`--ckpt` 也接受 `pool/*.npz`。
