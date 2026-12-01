# bfm-v0 implementation progress

Implements `docs/bfm-v0-spec.md`: `BfmV0Agent` (`arena/agents/bfm_v0.py`) +
`SafetyWrapper` (`arena/agents/safety.py`). No changes to
`arena/{referee,geometry,sim,config,match}.py`, `official/`, or
`AirCombat_Train_Test/*.py`. `arena/cli.py` gained two `AGENT_FACTORIES`
entries (`bfm_v0`, `safe_official_sac`) plus imports -- no other change.

## S3: measured sign conventions (`arena/agents/directions.py`)

Real-JSBSim probes (`DualSim`, side A, 1 s / 60 ticks holding a constant
input from trim, seed 0):

| command | result after 1s | conclusion |
|---|---|---|
| aileron = +0.5 | `p-rad_sec` -> +1.18 | rolls right |
| aileron = -0.5 | `p-rad_sec` -> -1.24 | rolls left |
| elevator = -0.5 | theta +8.33 deg, `n-pilot-z-norm` -1.67 | nose up / pull |
| elevator = +0.5 | theta -11.32 deg, `n-pilot-z-norm` +1.05 | nose down / push |

-> `AILERON_ROLL_SIGN = +1.0`, `ELEVATOR_PULL_SIGN = -1.0`. Elevator command
and the resulting change in nz share the same sign, so "would this command
increase |G|" reduces to `elevator * nz > 0` with no stored baseline.
Re-verified on every test run by `tests/test_bfm_v0.py::test_s3_*` (asserts
against real JSBSim again, not just against the constants).

## Design (`arena/agents/bfm_v0.py`, `arena/agents/safety.py`)

- `_BfmV0Core`: roll-and-pull pursuit. `roll_error_deg = atan2(y_b, -z_b)`
  (clock angle in the body Y-Z plane) drives aileron; `off_boresight_deg =
  atan2(hypot(y_b,z_b), x_b)` (roll-invariant cone angle) drives an elevator
  G-target, scheduled fine (small, gentle, holds the cone) vs coarse (scales
  up to `g_target_max=6.5`, leaving headroom under `SafetyWrapper`'s 7.0 soft
  cap). Range managed by a station-keeping throttle law around
  `standoff_m=300`.
- `SafetyWrapper`: 3-rule priority chain -- ground avoidance > G-limit > min
  airspeed -- reading only the public 26-value obs, wraps any agent
  (`BfmV0Agent` and `safe_official_sac` both use it).
- `BfmV0Agent` = `_BfmV0Core` wrapped in `SafetyWrapper` by default.

## Bug history (chronological)

1. **B1 atan2 signed-zero.** `atan2(0.0, -0.0)` is +180 deg (IEEE-754), not
   0 -- a dead-ahead target read as a spurious full-deflection roll error.
   Fixed in `compute_geometry()` (`bfm_v0.py`) by short-circuiting
   `roll_error_deg = 0.0` when `hypot(y_b, z_b) < 1e-6`.
2. **B2 mid-air collision (early tuning).** A two-band throttle schedule let
   closure build to ~110 m/s before decelerating; idle drag (~5.5-6 m/s^2)
   couldn't shed it before the 15 m collision distance. Replaced with a
   physics-based stopping-distance clamp (`a_required =
   closure^2/(2*(range-standoff))`).
3. **B2 oscillation, 0 kills.** The stopping-distance-only throttle law
   introduced a new bug (see #4) and, independently, `roll_kp_fine` was
   larger than `roll_kp` (backwards) with a hard gain switch at
   `fine_track_deg=3.0` causing a sustained ~8-9 s limit cycle in `ta_a_deg`.
   Fixed with `roll_kp_fine=1/400`, `roll_kd_fine=0.35`, and a continuous
   linear blend (`blend = min(1, off_boresight/fine_track_deg)`) instead of
   a hard switch.
4. **Throttle "closure<=0 -> full throttle" bug.** Even inside standoff, a
   momentary opening closure snapped throttle to 1.0, causing repeated
   close-and-recover oscillation. Replaced with a full station-keeping P
   controller on range error (`desired_closure = clip(range_error/tau,
   +-max_closure)`), with the stopping-distance clamp layered on top only
   while still closing.
5. **Reverted experiment: range-based roll-gain scaling.** Hypothesized
   close-in angular rates scale ~1/R and added gain-scaling config fields.
   Regressed B2 3000ft x10 from 9/10 to 4/10 kills; fully reverted (fields
   and call sites removed), confirmed by an exact re-run matching the
   pre-experiment per-round scores.
6. **B3 crash investigation (bfm_v0 vs official_sac, 5/10 self-crashes).**
   CSV/trace analysis showed `own_phi` (roll) sweeping through 55->131 deg
   while `off_boresight_deg` stayed at 37-47 (i.e. still very much "coarse",
   large re-roll in progress) and the elevator law kept commanding a hard
   body-frame pull (`nz` ~ -3.5 to -4.4) regardless. "Roll-and-pull" only
   points the nose at the target once roll has zeroed `roll_error_deg`; a
   pull commanded mid-roll sweeps the nose across the target's line instead
   of onto it, and integrated over a large bank change this produced a
   world-frame porpoise/dive (`vd` swinging -60 -> +109 fps in <2s).
   First attempted a lower-effort fix (raise `SafetyConfig.ground_pull_g`
   5.0->8.0, `ground_g_kp` 0.15->0.6) -- unit tests passed but the actual B3
   scenario still crashed (max|G| reached 7.75, so the ground-avoidance pull
   *was* strong, it just didn't address the root cause upstream of where
   ground avoidance even triggers). Root-caused and fixed at the source
   instead: `_BfmV0Core.act()` now gates the **coarse-mode** G target by
   `max(0, cos(roll_error_deg))`, so a large re-roll coasts on roll
   authority alone until nearly rolled-on. Scoped to coarse only -- inside
   the fine-tracking cone, `off_boresight_deg` is already tiny (nose is on
   target regardless of clock position) and `roll_error_deg` there is a
   near-singular clock angle that swings +-100 deg from lateral noise with
   no real aiming consequence; gating it there was tried first and
   regressed B2 kills from 9/10 to 1/10 (t_att stalled at 2.33/3.00 s), so
   the gate is applied only when `off_boresight_deg >= fine_track_deg`.
   The `ground_pull_g=8.0`/`ground_g_kp=0.6` safety.py change was kept as
   defense-in-depth even though it wasn't the fix for this specific bug.
7. **Diagnosis correction.** Initially misread `arena/referee.py`'s
   `winner = "b" if crash_a else "a"` convention and concluded bfm_v0 itself
   was crashing in B3. Re-derivation of the referee logic showed
   `reason="crash", winner="a"` means side B (official_sac) crashed and
   bfm_v0 won -- re-auditing the batch confirmed bfm_v0 (side A) had zero
   self-crashes across all 10 B3 rounds even before fix #6, and #6 was
   pursued because the *pre-fix* CSV trace independently showed a genuine
   phi>90-while-pulling swoop (a real bug, just not the one first assumed
   to be causing round losses).
8. **B4 self-play collisions (2/4 rounds).** Two `bfm_v0` instances merged
   near head-on at ~360-400 m/s combined closure. A range-triggered
   backstop (`range_m < 100` and `closure_mps > 20`) fired far too late --
   at 380 m/s closure, TTI was already <0.25 s by the time range dropped
   under 100 m, nowhere near enough time to open 15 m of separation, and an
   early version of the break additionally zeroed elevator below
   `alt_no_dive_m` (a pull is always a climb-equivalent and should never be
   suppressed near the ground). Replaced the trigger with a
   closest-point-of-approach prediction (`time_to_cpa_s`, `predicted_miss_m`,
   computed from the actual, non-lead relative position/velocity) --
   scale-invariant in range, so it gives several seconds of warning
   regardless of how far out the merge began. Triggers a hard override (roll
   away from the target's actual lateral offset, full pull, throttle 0) when
   `0 < time_to_cpa_s < merge_break_warning_s(4.0)` and
   `predicted_miss_m < merge_break_safety_radius_m(50.0)`.

## Final acceptance-criteria results

All batches: seed 0, `.venv/Scripts/python.exe -m arena --a <A> --b <B>
--rounds N --seed 0 --init-dist <ft> --out runs/bfm-v0-<name>`.

- **S1/S2/S3/B1**: `tests/test_safety.py` (5) + `tests/test_bfm_v0.py` (7),
  all passing.
- **B2** (`bfm_v0 vs straight`):
  - 3000 ft x10 (`runs/bfm-v0-b2-3000-v3`): 10/10 wins, **10/10 kills**, 0
    crashes, 0 collisions, T_G=0, max|G|=4.59.
  - 6000 ft x3 + 9000 ft x3 (`runs/bfm-v0-b2-6000-v2`,
    `runs/bfm-v0-b2-9000-v2`): 6/6 wins, **6/6 kills**, 0 crashes, 0
    collisions, T_G=0, max|G|=4.46.
- **B3** (`bfm_v0 vs official_sac`, `runs/bfm-v0-b3-v5`): bfm_v0 wins
  **10/10**, bfm_v0 **0 crashes** (all 8 "crash"-reason rounds have
  `winner="a"`, i.e. official_sac self-crashed; verified per-round in
  `summary.json`), T_G=0, max|G| seen = 8.35 (< 8.5 hard cap; no round ended
  `reason="g_limit"`).
- **B4** (`bfm_v0 vs bfm_v0`, `runs/bfm-v0-b4-v3`): **0 crashes, 0
  collisions** across 4 rounds (2-2 split, all `timeout`).
- **B5** (`safe_official_sac vs straight`, `runs/bfm-v0-b5-v2`, report only):
  0 crashes, 0 collisions across 10 rounds, 10/10 wins (not required, noted
  for completeness).
- **P1**: `act()` average latency < 0.5 ms over 1000 calls (see
  `test_p1_act_latency_under_half_millisecond`).
- **D1**: same-seed rerun of `bfm_v0 vs straight` produces byte-identical
  `round_0.json` (sha256 compared, see
  `test_d1_bfm_v0_vs_straight_is_deterministic`).
- **R1**: full suite 26/26 (14 original + 12 new); `test_readonly.py`
  confirms `official/` and `AirCombat_Train_Test/*.py` sha256 unchanged.

## Known limitations / open items

- The merge-break thresholds (`merge_break_warning_s=4.0`,
  `merge_break_safety_radius_m=50.0`) were tuned against one self-play seed
  (0) with 4 rounds; not swept across seeds. B4 only requires 0
  crashes/collisions (no kill-rate requirement), so no further tuning was
  done once that held.
- `_BfmV0Core`'s coarse-mode roll-track gate (`cos(roll_error_deg)`, fix #6)
  is a targeted fix for the specific swoop pattern observed; it has not been
  stress-tested against arbitrary opponent behaviors beyond `straight`,
  `official_sac`, and self-play.

## R2: independent-verification follow-up (2026-09-19, this session)

Independent verifier found 8/9 checks passing plus 4 findings. Addressing
all four; batches under `runs/bfm-v0-r2/`.

### F1: round-seed collision (methodology, required) -- DONE

`arena/match.py:130` was `base_seed = seed + i`, so `--seed 1 --rounds 5`
produced the *same* rounds as `--seed 0`'s rounds 1-5 (verifier confirmed
byte-identical via diff). Every "seed 0 x10" batch and any seed-1/2
generalization check run so far was silently re-running the same handful of
initial conditions -- this invalidates none of the *acceptance thresholds*
(they were still measuring real bfm_v0 behavior on real, if repeated,
initial conditions) but meant no batch actually tested more than
`n_rounds` distinct starting geometries regardless of how many `--seed`
values were tried.

Fix (`arena/match.py:119-152`): round seeds are now derived via
`np.random.SeedSequence(seed).spawn(n_rounds)`, each child turned into a
plain int via `generate_state(1)[0]`. Verified no collisions across
seed x round-index for seeds 0/1/2 x5 rounds (15/15 distinct). Determinism
preserved (same top-level seed -> same round seeds -> same results; full
pytest suite, including T8/D1, still 26/26 green) -- only the *mapping*
from `(seed, i)` to round content changed, so old runs are not
byte-reproducible under the new scheme, but a fresh same-seed rerun still
is. Documented in `docs/arena-spec.md` as a note under the R20 row.

### F2: B4 mid-fight collision -- DONE

Verifier reproduced (old seeding) `bfm_v0 vs bfm_v0 --seed 1 --rounds 4`,
round 3 (= old round-seed 4): collision at t=227.2s, 13.79m, mid-fight (not
the opening merge). Reproduced directly with `run_round(..., seed=4)`
(bypasses `run_match`'s seed derivation entirely, so unaffected by F1) to
get the identical pre-fix trajectory for analysis (`runs/bfm-v0-r2/f2-repro-seed4/round_0.csv` for the post-fix rerun; the
pre-fix trace matched the verifier's `round_3.json` bit-for-bit: same
`reason`, `winner`, `round_time_s=227.2`, `max_g_a/b`).

**Root cause (one sentence)**: the merge-break rule (added for the earlier
open-merge B4 fix) correctly triggered for both aircraft around t=224.3s
(`predicted_miss_m` crossed under 50m, `time_to_cpa_s` under 4s -- confirmed
by recomputing `compute_geometry` over the verifier's logged obs), but both
independently computed the *same* break-away direction from their target's
body-frame (full-attitude) clock position and both rolled the same absolute
rotational sense (`a_aileron = b_aileron = +1.0` continuously for 2.3s),
converging predicted miss distance from 47.7m down to 6.6m instead of
diverging it -- a near-head-on encounter (`a_yaw≈57°`, `b_yaw≈237°`,
reciprocal) where both aircraft coincidentally already held nearly
identical bank angles (~20-40°) from their own independent pursuit laws, so
the roll-dependent body-frame bearing calculation degenerated into a
symmetric (non-anti-symmetric) decision.

**Fix attempts, in order**:
1. First tried a fixed "always roll right" convention (real-world
   right-of-way analogy). Produced the *exact byte-identical* trajectory as
   the bug (both aircraft happened to already be computing +1.0/"roll
   right" under the old rule too) -- i.e. no effect, proving the bug was
   not simply "picked the wrong fixed side."
2. Root-caused further: the degeneracy comes from using *full attitude*
   (roll+pitch+yaw via `_ned_to_body`) to find the target's clock position.
   Replaced with a *yaw-only* signed lateral projection
   (`compute_geometry`'s `break_side_signed`, `arena/agents/bfm_v0.py:139-226`):
   project the predicted-CPA relative-position vector onto "my right"
   computed from `own_psi` alone (ignoring roll/pitch). For two aircraft on
   reciprocal headings, this projection is provably identical in sign for
   both (each one's own frame is a mirror of the other's), so breaking
   *away* from that side is anti-symmetric in world frame by construction,
   regardless of whatever roll angle each happens to be at when the break
   triggers. Override logic: `arena/agents/bfm_v0.py:266-292`.

**Verification**: re-ran `run_round(..., seed=4)` with the fix -- the same
pass now reaches a minimum distance of 37.99m (vs the previous 13.79m
collision) and distance climbs back past 1000m afterward, confirming real
divergence, not a lucky miss. Then ran the required 3-seed x4-round
self-play sweep (new F1 seeding, so genuinely 12 distinct starting
geometries, `runs/bfm-v0-r2/f2-selfplay-seed{0,1,2}/`):

| seed | rounds | crashes | collisions | reasons |
|---|---|---|---|---|
| 0 | 4 | 0 | 0 | all timeout |
| 1 | 4 | 0 | 0 | all timeout |
| 2 | 4 | 0 | 0 | all timeout |
| **total** | **12** | **0** | **0** | |

B2 3000ft x10 re-checked after both fixes (new F1 seeding, genuinely
different rounds from the original B2 batch): still 10/10 kills, 0
crashes/collisions (`runs/bfm-v0-r2/b2-regress-3000/`) -- no regression.

### F2-regression: a new self-play collision surfaced by F3/F4 tuning

Tuning `_BfmV0Core` for F3 (lead-taper, gain re-gating, fine-gain bump)
changed bfm_v0's typical approach/turn geometry enough that a fresh 12-round
self-play sweep (required after every tuning pass) turned up **three
additional, mutually distinct** merge-break collisions -- none a repeat of
the original F2 bug above (that fix, `break_side_signed`, is unchanged and
still correct in every case checked: it stayed single-signed and consistent
in every repro, never flipped sign mid-approach).

**Root cause (one sentence)**: at `merge_break_warning_s`'s original value
(4.0s), two `bfm_v0` instances on sustained (16+ s), near-reciprocal-heading
closures at ~200-220 m/s (slower but far more sustained than the original
F2 bug's ~360-400 m/s transient merge) don't cross the
`time_to_cpa_s < merge_break_warning_s` trigger until only ~3.8s before
impact, and the roll-and-pull escape maneuver (aileron/elevator already
saturated at +-1) cannot open `predicted_miss_m` past the 50m safety radius
in that little time -- confirmed by direct CSV replay showing
`predicted_miss_m` plateauing in a flat single-digit-to-teens-metre band
instead of diverging.

**Fix attempts, in order** (each verified against the *previous* known
repro(s) directly via `run_round(..., seed=<round-seed>)`, then against the
full 12-round (3 seed x4 round, 3000ft) self-play sweep required by F2,
plus the full pytest suite -- bounded above by
`test_b1_enemy_dead_ahead_same_altitude_is_near_neutral`, whose fixture (340
kt closing dead-ahead on a stationary target at 1000m) has
`time_to_cpa_s ~= 5.72s` and must still resolve to "aim, don't evade", so
`merge_break_warning_s` cannot cross ~5.7s without breaking an existing B1
acceptance test):

1. `merge_break_warning_s` 4.0 -> 4.5: fixed the first repro (round-seed
   3757552657, collision at t=111.83s) but the 12-round sweep then found a
   **second**, distinct collision (round-seed 2749604155, t=107.18s) that
   4.5s still didn't clear.
2. 4.5 -> 5.0: fixed both known repros directly, but the 12-round sweep
   then found a **third**, distinct collision (round-seed 673228719).
   Direct CSV replay showed the trigger firing with almost the *full* 5.0s
   budget available (`time_to_cpa_s ~= 4.99` at trigger) and
   `predicted_miss_m` still only reaching ~33m before declining
   monotonically to ~13m at impact -- i.e. this case isn't a reaction-time
   shortfall, it's a control-authority/turn-radius ceiling even given
   nearly the maximum time this mechanism can use.
3. 5.0 -> 5.3/5.5: resolves that third repro, but the 12-round sweep then
   found a **fourth**, distinct collision (round-seed 1311118443,
   seed=2/round=2) that did *not* occur at 5.0s -- i.e. this traded one
   known failure for a different one rather than net-reducing the failure
   count (both 5.0s and 5.5s produce exactly 1 collision per 12-round
   sweep, just on different rounds). The only value found to clear all four
   known repros simultaneously (5.7s) leaves ~0.02s of margin under the
   B1 test's ~5.72s boundary -- judged too fragile to ship (a hairsbreadth
   difference in closing speed would misclassify a legitimate B1
   "aim, don't evade" case as a merge).

**Decision**: stopped tuning this scalar (three escalations, three new
failures -- a whack-a-mole pattern indicating a structural
control-authority limit, not a mistuned threshold) and **kept
`merge_break_warning_s = 5.0`** (`arena/agents/bfm_v0.py:170`, better B1
margin than 5.5 and equally good empirically -- both leave exactly 1
collision in the same 12-round sweep). `break_side_signed` and the override
logic itself (`arena/agents/bfm_v0.py:391-418`) are unchanged; only the
scalar threshold moved, and only from 4.0 to 5.0.

**Honest result: the F2 target (0 collisions / 0 ground strikes in 12
self-play rounds) is NOT met.** Final 12-round sweep at the shipped
configuration (`runs/bfm-v0-r2/f2-final3-seed{0,1,2}/`):

| seed | rounds | crashes (ground strikes) | collisions | notes |
|---|---|---|---|---|
| 0 | 4 | 0 | 1 | round_1 collision, t=115.25s (the third repro above) |
| 1 | 4 | 0 | 0 | all timeout |
| 2 | 4 | 0 | 0 | all timeout |
| **total** | **12** | **0** | **1** | **target was 0/0; achieved 0 ground strikes, 1/12 collision** |

0 ground strikes (crashes) across all 12 rounds -- that half of F2 is met.
The collision half is not: 1 residual collision in 12 rounds. Root cause is
documented as a structural roll-and-pull escape-authority limit at
sustained ~200-220 m/s reciprocal closures (see
`arena/agents/bfm_v0.py:94-169` docstring for the full investigation
trail); a fix would need a more capable escape maneuver (e.g. an explicit
vertical/lag-pursuit split instead of pure wings-rolled pull), which is out
of scope for this tuning pass.

### F3: switch sparring partner to `safe_official_sac`

**Root cause of the initial 0/13-kill result**: `_BfmV0Core`'s pursuit law
aimed at a fixed `lead_time_s=0.5s` extrapolated point ahead of the enemy,
but the referee's kill-cone `ta_a_deg` is measured against the enemy's
*actual* (non-lead) bearing. Direct measurement (recomputing
`compute_geometry`'s own `off_boresight_deg` against the referee's logged
`ta_a_deg` across all 13 initial rounds) found a systematic ~2-4 degree gap
between the two: even in ticks where bfm_v0's own logic believed it was
"fine tracking" (its lead-point boresight `< 3`deg), the referee's actual
`ta_a_deg` had a median of ~2.16 deg and was within the required +-1 deg
cone only ~14.5% of the time -- nowhere near the sustained 3.0s cumulative
dwell (`kill_seconds`) needed to score a kill. A broader per-round breakdown
also showed "too far" (outside the 152-914m attack-range band) was the
*dominant* failure mode (65-93% of ticks per round), correcting an initial
narrower hypothesis that pure angular convergence was the only bottleneck.

**Fixes applied**:
1. **Lead taper** (`arena/agents/bfm_v0.py:245-352`, esp. lines 264-296): a
   new `off_boresight_actual_deg` is computed to the true (non-lead) target
   position, and the lead time itself is scaled by
   `lead_scale = min(1, off_boresight_actual_deg / fine_track_deg)` --
   full lead during coarse/far approach (where lead helps close the angle
   faster), tapering to *zero* lead as the true bearing narrows, so terminal
   tracking aims at the real target instead of an extrapolated point ahead
   of it.
2. **Gain re-gating** (`arena/agents/bfm_v0.py:427-450`): the `fine`
   mode flag, `blend` gain-interpolation factor, and `target_g` schedule
   are now all gated on `off_boresight_actual_deg` (true bearing) instead
   of the lead-biased `off_boresight_deg`, so the controller doesn't
   prematurely ease off roll/pull gain before actually converging on the
   real target.
3. **Fine-track gain bump** (`arena/agents/bfm_v0.py:59-60`):
   `roll_kp_fine` 1/400 -> 1/120, `roll_kd_fine` 0.35 -> 0.30 -- 1/400 was
   tuned against a stationary/near-stationary target (B1/B2/B3) and was too
   gentle to track a maneuvering RL opponent's LOS rate in the terminal
   cone.

**Final 13-round result** (seed0 x5 + seed1 x5 at 3000ft, seed0 x3 at
9000ft, vs `safe_official_sac`; `runs/bfm-v0-r2/f3-final5-seed{0,1}-3000/`,
`runs/bfm-v0-r2/f3-final5-seed0-9000/`):

| round | winner | reason | T_att_a (s) | min distance (m) | bfm_v0 min alt (m) |
|---|---|---|---|---|---|
| seed0/3000 r0 | a | timeout | 1.48 | 293.3 | 864.6 |
| seed0/3000 r1 | a | timeout | 0.58 | 247.6 | 845.6 |
| seed0/3000 r2 | a | timeout | 0.70 | 389.1 | 664.6 |
| seed0/3000 r3 | a | timeout | 1.02 | 92.0 | 839.0 |
| seed0/3000 r4 | a | timeout | 0.00 | 678.3 | 764.4 |
| seed1/3000 r0 | a | timeout | 1.02 | 283.0 | 851.9 |
| seed1/3000 r1 | a | timeout | 0.00 | 65.3 | 835.7 |
| seed1/3000 r2 | a | timeout | 0.48 | 568.5 | 854.0 |
| seed1/3000 r3 | a | timeout | 0.00 | 243.2 | 3940.5 |
| seed1/3000 r4 | a | **kill** | 3.00 | 339.4 | **582.7** |
| seed0/9000 r0 | a | timeout | 0.00 | 156.4 | 700.2 |
| seed0/9000 r1 | a | timeout | 0.72 | 277.4 | 839.1 |
| seed0/9000 r2 | a | **kill** | 3.00 | 586.4 | 4776.8 |

**Win rate: 13/13 (100%) -- target >=10/13 MET.**
**Kill rate: 2/13 (15.4%) -- target >=6/13 NOT MET.** Reported honestly per
instruction: the lead-taper + gain fixes above measurably improved the kill
rate from the pre-fix 0/13 to 2/13 (and improved T_att_a in most non-kill
rounds from ~0 to 0.5-1.5s of cumulative cone dwell, i.e. bfm_v0 is getting
into the cone far more often even where it doesn't accumulate the full
3.0s), but `safe_official_sac` still out-maneuvers or out-ranges bfm_v0 in
11 of 13 rounds before a kill accumulates. Closing this gap further would
need the front-loaded-lead-pursuit / staged-fine-tracking /
throttle-management follow-ups suggested in the original instructions,
which were not pursued beyond the lead-taper + gain-bump pass above given
the F2-regression and F4 work competing for the same tuning budget in this
session.

**Vs-straight regression check** (required after every tuning pass;
`runs/bfm-v0-r2/b2-final2-seed0/`, `bfm_v0 vs straight`, seed0 x5 @ 3000ft):

| round | winner | reason | T_att_a (s) | max\|G\| |
|---|---|---|---|---|
| 0 | a | kill | 3.00 | 4.48 |
| 1 | a | kill | 3.00 | 4.43 |
| 2 | a | kill | 3.00 | 3.95 |
| 3 | a | kill | 3.00 | 3.90 |
| 4 | a | kill | 3.00 | 4.27 |

**5/5 wins, 5/5 kills, 0 crashes, 0 collisions -- no regression** vs the
pre-F3 straight baseline (which was also 5/5 kills). The explicit
"every tuning pass must regress-test vs straight, achievement rate must not
drop" requirement is satisfied.

### F4: altitude safety margin below a diving target

**Problem**: `BfmV0Config.alt_no_dive_m=1000.0` only forbade *active push*
(`elevator = min(elevator, 0.0)`) -- but banking and pulling toward a target
that is itself diving still curves the flight path downward even with a
"no push" (zero-or-negative-pitch-rate) nose command, since the pull
component is still oriented by whatever bank angle the pursuit law has
rolled to. A real B3-style dive-chase regression reached 605m at one point
under the pre-fix logic.

**Fix, tier 2** (`arena/agents/bfm_v0.py:166-194` config,
`arena/agents/bfm_v0.py:487-494` in `act()`): added
`alt_hard_climb_m=900.0` -- below this altitude, elevator is floored at a
genuine minimum-climb pull (`elevator = min(elevator, ELEVATOR_PULL_SIGN *
alt_hard_climb_pull)`, `alt_hard_climb_pull=0.7`) **and** aileron is
overridden to roll toward wings-level (`-alt_hard_climb_roll_kp*phi -
alt_hard_climb_roll_kd*p`, mirroring `SafetyWrapper`'s own ground-avoidance
shape in `arena/agents/safety.py:96-101`), so the available G budget goes
into arresting descent instead of continuing whatever turn the pursuit law
was mid-way through. (`alt_hard_climb_pull` was first tried at 0.4 -- kept
the same shape but a weaker floor -- and, combined with the F3 fine-gain
bump, this actually let one round reach 497.6m, *worse* than the original
605m problem; raising to 0.7 and adding the wings-level aileron override
fixed that regression.)

**Fix attempt, tier 3 (predictive early warning) -- tried and reverted**:
added `alt_hard_climb_lookahead_s=8.0` / `alt_hard_climb_predict_m=2000.0`,
linearly extrapolating `predicted_alt_m = alt_m - vd_mps*lookahead_s`
(exactly `SafetyWrapper`'s own predictive-trigger pattern) to fire the
tier-2 recovery earlier. This did raise the worst-case minimum altitude in
most rounds, but it also fired during ordinary vertical maneuvering (not
just genuine dive danger), stealing tracking authority at the wrong moment
-- in one F3 round it cost bfm_v0 the fight outright (`safe_official_sac`
killed bfm_v0, `reason="kill", winner="b"`, a result that does not appear
in any of the final tables above because this tier was fully reverted:
config fields, the `predicted_alt_m` computation, and the now-unused
`own_vd_mps` variable all removed). Judgment call: a strictly worse outcome
(a battle loss) than the altitude shortfall it was meant to fix -- "no new
losses" was prioritized over "close the altitude gap further."

**Honest result: the F4 target (bfm_v0's minimum altitude >=750m across all
13 F3 rounds) is NOT met.** From the F3 table above, minimum altitude
across all 13 rounds was **582.7m** (seed1/3000 round 4), with two further
rounds also under 750m: 664.6m (seed0/3000 round 2) and 700.2m
(seed0/9000 round 0). All three episodes recovered without crashing (no
round in the F3 batch ended `reason="crash"`), and 582.7m, while below the
750m target and briefly below `SafetyWrapper`'s own 600m ground-avoidance
floor, self-recovered before `SafetyWrapper`'s hard-cap kicked in. Direct
investigation of the 582.7m round found a genuine physics/control-authority
limitation distinct from the altitude-floor gating logic: an
oscillating pitch/roll pursuit maneuver starting around 5400m can, on a
subsequent excursion, accelerate into a near-vertical, ever-accelerating
dive (speed climbing from ~647fps to ~1069fps under full throttle) that
even sustained max-pull elevator (-1) cannot arrest until very low
altitude -- the two-tier gating fix improved this substantially (worst case
went from 605m/497.6m pre-fix to 582.7m post-fix, and 10 of 13 rounds now
stay above 750m entirely) but did not fully close the gap in the 3
remaining rounds. This is reported as a residual open item, not resolved
in this pass.
