# selfplay/diag6 - mechanism diagnostics for sp-v6

General replacement of the four-gap old diagnostic scripts (`selfplay/out/research/diag/{trace,analyze,detail}.py`,
gaps listed in `selfplay/out/research/p0a_code_map.md` section 7.3). Nothing under `selfplay/out/research/` is touched; the
old traces are read-only inputs. Always run with `.venv/Scripts/python.exe -B` from the repo root (no `.pyc` files).

| file | job |
|---|---|
| `trace.py` | replay any agent (L) against any agent (E), gate-identical rounds, save 10 Hz traces + `results.json` |
| `metrics.py` | read run directories, compute every mechanism metric for BOTH sides, write JSON + markdown |
| `crosscheck.py` | compare a run with gate JSON rows and/or an older trace run, game by game |
| `verify_equiv.py` | proof that `metrics.py` equals the old scripts on the old traces (135 cells, plus role-swap symmetry) |
| `make_baseline.py` | baseline table (new 400 games vs old 40 games vs DESIGN 7.2), flags large differences |

## trace.py

```
.venv/Scripts/python.exe tools/safe_run.py --mem-gb 4.0 --job-mem-gb 20.0 --timeout 3600 --label diag6-<name> -- \
  .venv/Scripts/python.exe -B selfplay/diag6/trace.py --run <run name> --L <spec> --E <spec> \
  --n-seeds 200 --workers 8 [--seed-start 0] [--seats a,b] [--out-root DIR]
```

Side spec (same grammar for `--L` and `--E`):

| spec | meaning |
|---|---|
| `label=path/to/snap.npz` / `label=path/to/snap.npz+guard` | `NumpyPolicy` snapshot, `+guard` = `selfplay.guard.GuardConfig()` defaults (as `gate.py --ref`) |
| `straight`, `a150`, `dive_low` | scripted opponents (`selfplay.opponents`) |
| `deck_bait`, `boom_zoom`, `evader`, `turn_fighter` | held-out scripted opponents (`selfplay.holdout`) |
| `korea_gylee20k_rg` | Korea 20k, evaluation opponent only, built by the existing `gate._opponent` path |
| `factory=pkg.module:func` or `factory=path/to/file.py:func` (optional `+guard`) | `func(seed) -> arena Agent`; a new scripted opponent needs no edit to this tool |

`korea_gylee46k_rg` (sealed final yardstick) is refused.

- Rounds: `host_1008`, 300 s, argmax, for each seed both seats (seat = the side L flies; the run's L is always "L").
- Seeds: `np.random.SeedSequence(0).spawn(1000)[start:start+n]`. Children depend only on their index, so the first 50 seeds
  are those of `gate.py` and the old `trace.py`; `--n-seeds 200` therefore gives 400 rounds and the first 100 equal the gate's rows.
- Output: `<out-root>/<run>/` with default out-root `selfplay/out/sp-v6-p0/diag/runs/`. A non-empty run directory is refused; any
  out-root under `selfplay/out/research/` is refused. Files: `results.json`, `run_args.json`, `<seat>_<seed>.npz`.
- `results.json`: `cols`, `games` (one row per round, same fields as the old trace), `errors` (a failing round is reported, the
  others still run; exit code 1 if any), `seeds`, and `sides.L` / `sides.E` = spec, kind, label, snapshot path + sha256, guard,
  **`nvec` and optional `throttle_levels`** read from the snapshot `.npz` (a future `throttle_levels` key is recorded as is).
- `S` columns in the npz: the 45 old columns (`t`, `L_*` x20, `E_*` x20, `d`, `rel_n/e/d`) plus `L_thr_intent`, `E_thr_intent`.
  `X_u_thr` = throttle actually executed at that tick (after the ground guard); `X_guard` = guard held the stick at that tick;
  `X_thr_intent` = the agent's own throttle command before the guard (for an unguarded scripted agent, equal to `X_u_thr`).
  For snapshot sides the decision bins are saved too (`bins` for L, `opp_bins` for E, with `feat`, `maxp`, `ent`).
- Verified: a 4-game smoke run reproduced the old trace bit for bit (45 columns, bins, features, every result field).

## metrics.py

```
.venv/Scripts/python.exe -B selfplay/diag6/metrics.py RUN_DIR [RUN_DIR ...] [--pool NAME] --out-json X.json --out-md X.md
```
One report per run directory (`--pool` merges all given directories into one report). Refuses to overwrite outputs. With neither
`--out-*` flag the markdown goes to stdout. Old traces work too; missing pieces degrade and are listed in the report's `notes`
(no action spec -> 21 throttle levels assumed; no decision bins for a scripted E -> intent throttle `null`).

Each report has `L` and `E`, computed with the side as X and the other as Y. For X = L every definition is bit-identical to the old
scripts; for X = E only the roles swap (proved by the role-swap test in `verify_equiv.py`). Counts and denominators are in the JSON
next to every share; `ci95_game_bootstrap` = 95 % percentile bootstrap over whole games (2000 resamples, fixed seed; samples in a
game are autocorrelated, so no per-sample interval), `median_ci95_game_bootstrap` likewise for medians (500 resamples), Wilson for the win rate.

| JSON key (per side X) | definition | old script |
|---|---|---|
| `outcomes` | W/L/D from X's view, end-reason counts (all, and split by win/loss/draw), kills (X shot Y), killed, X ground crash, collisions, timeout wins/losses, mean guard seconds | `analyze.py:113-123`, `gate.py:136-150` |
| `ata_lt10` | share of ALL 10 Hz samples with ATA_X < 10 deg (not only d<3000); `num`/`den` = samples, `games` | `analyze.py:265` (`np.mean(a < 10)`) |
| `t3_defense` | X is chased: entry = `ATA_Y<30 & ATA_X>90 & d<1500`; consecutive entries at least 3 s (30 samples) apart, measured from the previous in-state sample; share of entries where Y gets a cone sample within the next 150 samples (15 s, window starts at the entry sample). `entries`, `entries_with_cone_in_15s`, `entries_per_game` | `detail.py:53-79` |
| `t4_under_fire` | X's true airspeed, G, throttle at the samples where Y gains cone time (cone sample = `Y_t_att` increased since the previous sample). Throttle twice: `throttle_intent` (policy decision, before the guard) and `throttle_executed` (after the guard). Median/p25/p75/mean and sample counts | `detail.py:82-97`, cone `analyze.py:81-82` |
| `afterburner_share.intent` | share of X's decisions at the top throttle level (level count from `nvec[3]` in `results.json`, or the argmax of `throttle_levels`; scripted agents: command >= 0.999) | `detail.py:23` (`b == 20`), `:204-218` |
| `afterburner_share.executed` | share of 10 Hz samples with executed throttle >= 0.999 | `detail.py:28` |
| `neutral_5_60s` | per game the mean over 5 <= t < 60 s of (X - Y) turn rate (also TAS, G), then median over games; rounds that end before 60.1 s are skipped. Turn rate = angle between consecutive velocity vectors / dt | `detail.py:32-50`, `analyze.py:70-75` |
| `nose_on_first` | first sample with ATA<10 and d<1500: X first / Y first / tie / neither (ties are in "Y first" in the old counting) | `analyze.py:144-179` |
| `low_altitude` | games whose X altitude trace goes below 300 m (10 Hz), the same by the simulator minimum, share of samples below 300 m | `analyze.py:672-677`, `:199` |
| `cone_time` | referee `t_att_s` per game: mean, median, games with any | gate/trace result rows |

To read "T3 of sp-v5 against a scripted opponent" put sp-v5 on L: `L.t3_defense` is "sp-v5 is chased, the opponent gets cone
time" (DESIGN 6.3 check a). The opponent's own numbers are in `E` (`E.ata_lt10`, `E.outcomes`, `E.afterburner_share`).

## Measuring a new scripted opponent (DESIGN 6.3 checks a-c)

```
# a, b: ace against sp-v5 50M (200 games per seat = 400 rounds)
.venv/Scripts/python.exe tools/safe_run.py --mem-gb 4.0 --job-mem-gb 20.0 --timeout 3600 --label diag6-ace-sp5 -- \
  .venv/Scripts/python.exe -B selfplay/diag6/trace.py --run ace_vs_sp5 \
  --L sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard --E factory=selfplay.ace:build_ace --n-seeds 200 --workers 8
.venv/Scripts/python.exe -B selfplay/diag6/metrics.py selfplay/out/sp-v6-p0/diag/runs/ace_vs_sp5 \
  --out-json selfplay/out/sp-v6-p0/diag/ace_vs_sp5.json --out-md selfplay/out/sp-v6-p0/diag/ace_vs_sp5.md
```
Read: (a) `runs[0].L.t3_defense.share` >= 0.40; (b) `runs[0].E.outcomes`: `win_rate` >= 0.70 and `kills * 2 >= wins`
(`kills` = wins by shooting down); (c) repeat with `--L sp4_10M=selfplay/out/sp-v4/pool/snap_000010000000.npz+guard` and read
`E.ata_lt10.share` >= 0.03. `selfplay.ace:build_ace` is a placeholder name: the factory is any `func(seed) -> Agent`.

## Checks that were run

- `verify_equiv.py` -> `selfplay/out/sp-v6-p0/diag/equivalence/equivalence.md`: the old print functions (`sec_aim`, `defense`,
  `under_fire`, `turn_fight`, `sec_initiative`, `throttle_bins`, `sec_low_alt_drag`, `sec_states`, `sec_outcomes`) are executed at 12-digit
  print precision on the 9 old trace sets and compared cell by cell; loader arrays are compared bit for bit; role-swapped data must give
  E-side = L-side metrics.
- The same check re-run with the OLD scripts pointed at the new 400-game runs (`verify_equiv.py --override k20=<run> --override vs4=<run>`,
  output `selfplay/out/sp-v6-p0/diag/equivalence_new400/`): 135 of 135 cells identical, so the new traces are also read correctly by the old code.
- `crosscheck.py` compares a run with gate JSON rows (`selfplay/out/gate_sp5/gate_sp5_50M_guard.json`, opponent names
  `korea_gylee20k_rg`, `best_sp4_10M_guard`) and with the old 40-game traces.
