# tools/compare_agents.py：A/B 比較工具

比較兩個 agent（或同一 agent 的兩組設定）對同一 opponent、同一組 seed 各跑 N 局，逐局配對後輸出對照表。`arena/agents/*.py` 完全不動，只是重複呼叫既有 `run_match`。

```
.venv/Scripts/python.exe tools/compare_agents.py \
    --x bfm_v0 --y bfm_v0:standoff_m=450,g_target_max=5.5 \
    --opponent straight --rounds 10 --seed 0 --out runs/compare-standoff
```

X、Y 在各自的對局中永遠是 side a、`--opponent` 永遠是 side b（各建一個全新實例）；同一頂層 `--seed`＋`--rounds` 讓兩邊逐局初始幾何相同（`arena/match.py` 的 `SeedSequence` 派生），之後才因 X/Y 操控不同而分岔。

- Agent spec：`name` 或 `name:field=value,field2=value2`；覆寫套到該 agent 的 config dataclass（`bfm_v0`→`BfmV0Config`+`SafetyConfig`、`safe_official_sac`→`SafetyConfig`）；`straight`／`official_sac`／`udp_bridge` 沒有 config dataclass，帶 override 會報清楚的錯。
- 支援與 `python -m arena` 相同的 `--init-dist`／`--geometry`／`--round-seconds`／`--score-preset`。
- 輸出：`<out>/x/`、`<out>/y/`（各自的 round_*.csv/acmi/json + summary.json，格式同 `python -m arena --out`）＋頂層 `summary.md`／`summary.json`（逐側彙總：勝/負/平、kill 局數、錐內 tick 總數與比例、`|TA|<1°/5°` tick 比例、最小距離、最低高度、`max|G|`、>G限秒數、觸地/相撞局數、最終分數平均；逐局配對表）。
- `>G限秒數` 用 `ArenaConfig.g_limit`（預設 9G）；`錐內(攻擊包絡)` 是 referee 的 cone+range 合併定義（同 kill 判定用的那個），`|TA|<N°` 是純角度、從 CSV 算，兩者不同。
- CSV 同一列的 obs 欄與 metric 欄有 1 tick 位移（`match.py:70-91`），本工具只在單一欄位內做 min/ratio，不跨欄對照，不受影響。
- **觸地局數（`crash_rounds`）**：逐局直接判定——該局 CSV 最後一列的 `a_own_alt_ft`（這側自己的高度）與 `ArenaConfig.crash_alt_m` 換算成呎後比較，低於門檻即記一局；`b_own_alt_ft`（對手）同法算出但不計入這個彙總（`crash_rounds` 定義上只算「這一側自己」有沒有觸地）。舊版 `reason=="crash" and winner!=side` 近似仍保留在 `summary.json` 的 `crash_rounds_reason_approx` 欄位當交叉檢查（該近似在雙方同時觸地、tiebreak 仍判本側獲勝的罕見情形會少算）；兩者不一致時 `summary.md` 會在 Aggregate 表格後面加一段警示。
- **spec 驗證時機**：`--x`／`--y`／`--opponent` 三個 agent spec 都在**任何一局模擬開始前**就解析＋建構完畢（`build_agent()` 呼叫全部移到 `run_match` 之前）；打錯欄位名（`field=value` 對不到該 agent 的 config dataclass）或打錯 agent 名稱會立刻報錯，不會等 X 那組（可能很花時間）先跑完才發現 `--y` 打錯。
