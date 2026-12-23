# Aegis Cup AI Pilot 2026

Autonomous 1-v-1 air combat on the JSBSim F-16: a competition-faithful local arena, a rule-based dogfight controller, and a from-scratch self-play PPO pipeline with a GPU-batched flight simulator.

Built for the **AI 飛行員擂台賽**, the AI air-combat event of the 2026 神盾盃國際邀請賽暨國防 AI 競賽, organised by 國家中山科學研究院 (NCSIST), Taiwan, where team *Dogflight* reached the **round of 16**. The event has no official English name; "Aegis Cup" and "AI Pilot Arena" in this repository are my own translations. The repository also documents the month of post-competition research that followed.

> **Read this first.** The agent that flew in the finals was a *publicly released third-party PPO model* wrapped in my own integration and safety layer; it is credited below and is **not** redistributed here. The self-trained models described in this repository were built **after** the competition and never competed.

https://github.com/user-attachments/assets/7c048cce-9ce9-46f7-9715-ac6224014a23

*A 71-second overview (sound on). The match footage is the organiser's recording of the event; the first-person and replay shots are reconstructed from match telemetry and from local simulation. A 1080p copy is attached to the [showcase-video release](https://github.com/aericheng/aegis-cup-ai-pilot-2026/releases/tag/showcase-video).*

![The final self-trained model against the rule-based BFM v1 controller: flight paths and separation in one round](docs/readme_duel.png)

*The final self-trained model against my own rule-based controller (BFM v1), both from this repository. Over 50 rounds at seed 0 the model won all 50: 42 on points at timeout, 4 by kill and 4 because BFM v1 flew into the ground. The figure shows round 20, the first round that ended in a kill. With the organiser's package in place (see [Setup](#setup-for-registered-teams-who-have-the-organisers-package)), this reruns the 50 rounds and redraws the figure:*

```bash
python tools/make_readme_figure.py
```

---

## At a glance

| | |
|---|---|
| Competition result | Won two best-of-three qualifying rounds on day one (2–0, 2–0); lost 1–2 in the round of 16 (placed 9th–16th) |
| Local arena | Two synchronised JSBSim instances and a referee checked against recorded host matches (scoring weights fitted with a residual of 3e-11; per-tick terms to about 1e-5) |
| Rule-based controller | BFM (basic fighter manoeuvres) controller with a safety wrapper, tuned through pre-registered A/B gates |
| GPU simulator | Batched PyTorch port of the JSBSim F-16 flight model (about 3,400 lines), bit-identical to the CPU reference on 400 full duels in exact mode |
| Training throughput | 300 M samples in about 28 minutes on one RTX 5070 Ti (16,384 parallel duels), versus roughly 2,500–3,500 environment steps/s on CPU |
| Final self-trained model (post-competition) | Wins 84–90 % against the public PPO checkpoint it sparred with, and 71.5 % against a second public checkpoint it never trained against (mostly on points; see below) |
| Tests | About 1,190 pytest functions across the arena, the CPU self-play stack and the GPU simulator |
| Research hygiene | In the final research line, each experiment's pass/fail rule was written down before the run and its numbers recomputed by an independent checker |

Honest limits are in [What did not work](#what-did-not-work) and [Caveats](#caveats).

---

## The task

Two F-16s start abeam of each other, flying in opposite directions. Each side receives a UDP packet of 26 doubles at 60 Hz (own state plus partial enemy state) and answers with stick, rudder and throttle.

- **Kill**: hold the enemy within ±1° of the nose, at 500–3,000 ft, for a cumulative 3 seconds.
- **Crash**: dropping below 50 m loses the round.
- **Collision** (within 15 m) ends the round; the side with the higher combat-advantage score wins.
- **Timeout**: after 5 minutes the higher combat-advantage score wins. The score combines attack geometry, positional advantage and a penalty for time spent above 9 G.

The flight dynamics run on the organiser's machine; a team only exchanges packets. Anything goes on the agent side: rules, behaviour trees or learning.

---

## System overview

```mermaid
flowchart LR
    subgraph Competition stack
        H[Organiser HOST<br/>JSBSim + scoring] <-- UDP 60 Hz --> P[player/<br/>match-day client]
        P --> AG[agent]
    end
    subgraph Local arena
        S[arena/sim.py<br/>two JSBSim F-16s] --> R[arena/referee.py<br/>kill / crash / score]
        AG2[agents:<br/>BFM v0/v1, scripted targets,<br/>RL policies] --> S
        R --> E[tools/eval_gate.py<br/>paired A/B statistics]
    end
    subgraph Self-play research
        C[selfplay/<br/>CPU env + SB3 PPO] --> SN[policy snapshots]
        G[selfplay/gpu/<br/>batched F-16 port + PPO] --> SN
        SN --> EV[fixed-seed evaluation<br/>selection + confirmation]
    end
    AG -. same agent code .- AG2
    SN -. evaluated in .-> S
```

---

## Part 1: a local arena that agrees with the host

The organiser's host is a Windows executable, so iterating against it is slow. `arena/` reimplements the match so that thousands of rounds can run unattended.

- **`arena/sim.py`** steps two JSBSim F-16 instances in lock-step; **`arena/referee.py`** is a JSBSim-free referee for the kill cone, G time, advantage score and the termination order (collision, then crash, then kill, then timeout).
- **Host parity.** I recorded matches against the host and fitted its scoring: the terminal-score weights reproduce a recorded match with a residual of 3e-11, and the per-tick terms agree to about 1e-5. The exercise found three places where my implementation disagreed with the host (the angle normalisation, the per-tick origin of the distance term, and the sign convention of the G channel) and showed that the executable's score weights differed from the announced ones by a factor of 5–10. The organiser later confirmed the final rules, and the arena follows them.
- **`arena/host_plant.py`** rebuilds the host's own plant so an agent can be replayed against the dynamics it meets on match day; `tools/mock_host.py` speaks the UDP protocol for client rehearsals.
- **`tools/preflight.py`** is the match-day self-check (ports, timing, model hashes, launchers).

## Part 2: a rule-based controller, tuned like an experiment

`arena/agents/bfm_v1.py` is a hand-written BFM controller (pursuit geometry, merge handling, energy and altitude guards) behind a `SafetyWrapper` (G limiter, ground avoidance, minimum speed).

Changes went through the same loop: write the hypothesis and thresholds first, run the candidate and the incumbent on the same seeds, and have a separate checker recompute the result.

| Change | Outcome |
|---|---|
| A150: a searched 17-parameter set with a 150 m merge-break safety radius | **Adopted**: +4.75 pp win rate on held-out opponents (95 % CI +2.43 to +7.06) |
| V4 "RQC" control law | Rejected: −3.23 pp win rate; kills moved the wrong way |
| V5-A smooth post-merge recovery | Rejected: +0.59 pp kills (CI −0.56 to +1.73), a neutral change |
| Proportional deceleration guard | Rejected: more kills, but more collisions and a lower host win rate |
| CMA-ES retune with wider bounds | Not adopted: better kills, but three collisions in the stress test against one |

The follow-up diagnostics are in `docs/reports/`. One example, from an exploratory (not pre-registered) analysis of A150: in the 60 seconds after a merge, on the ticks where the nose was within 1° of the target, the target was beyond gun range 92.7 % of the time.

## Part 3: the finals

Shortly before the finals a publicly released PPO model, the first-place solution of a 2026 Korean AI-pilot challenge, beat my best rule-based controller 30–0 in local tests. I switched to it, with two additions of my own:

- an adapter that maps the competition packet onto the model's observation and action space and runs its unmodified weights through a NumPy forward pass;
- **RamGuard**, a small wrapper that stops the model from ramming inside minimum gun range.

It won both day-one rounds 2–0 and lost the round of 16 by 1–2. The two lost games were ground impacts: the fight went down to very low altitude, a situation my test pool did not contain, and I had removed the heavier ground-avoidance layer because it cost too much in mirror matches. Both the gap in the opponent pool and that trade-off are recorded as lessons, not excuses.

## Part 4: after the competition, training my own

The question for the following month was whether I could train a comparable agent myself.

### CPU self-play (`selfplay/`)

A gymnasium environment around the arena, Stable-Baselines3 PPO, a snapshot pool with prioritised fictitious self-play, scripted and held-out opponents, a ground guard used both in training and deployment, and a fixed 1,200-round evaluation gate.

### A GPU port of the F-16 (`selfplay/gpu/`)

CPU self-play ran at roughly 2,500–3,500 environment steps per second, which made every experiment an overnight job. So I ported the JSBSim F-16 model (equations of motion, aerodynamics, turbine engine, flight control system, atmosphere, mass properties and table lookup) to batched PyTorch tensors.

- **Validation.** Each subsystem is tested against step-by-step recordings from the CPU plant. In exact mode, 400 full duels are bit-identical to the CPU reference. In the faster training mode, 986 of 1,000 replayed games ended with the same result.
- **Speed.** 16,384 duels in parallel; a 300 M-sample PPO run finishes in about 28 minutes on one RTX 5070 Ti.
- A PPO implementation written for this batched environment (`ppo.py`, `train_gpu.py`).

### What the cheap experiments revealed

Being able to run 10 seeds in an afternoon changed the conclusions:

- **Seed variance swamped treatment effects.** Two reward changes that looked promising were indistinguishable from noise across 20 runs (p = 0.62 and 0.73).
- **A single run's strength swings by about 5 percentage points between snapshots.** One run went from 80 % to 38 % against a fixed population within 30 M samples, and back to 90 % after about 33 M more. "Evaluate the last checkpoint" is therefore a noisy protocol.
- The protocol I settled on: evaluate a ladder of snapshots on one set of seeds, pick by a rule written in advance, then **confirm the pick on seeds it has never seen**.

### The final model

| Model | vs public checkpoint "20k" (a training opponent) | Kill rate vs "20k" | vs public checkpoint "46k" (never trained against) |
|---|---|---|---|
| GPU baseline: self-play plus scripted opponents, no third-party model (300 M samples; the best of 15 runs) | 69–73 % | 2–5 % | 30.0 % |
| **Final model**: the baseline, then 69 M CPU steps with "20k" as 20 % of the opponents (head-on openings added for the last 9 M) | **84–90 %** | **24–30 %** | **71.5 %** (95 % CI 66.9–75.7) |
| For reference: "20k" itself | — | — | 46.5 % |

How to read this table:

- "20k" and "46k" are two checkpoints of the public Korean PPO. "20k" was a training opponent, so the first two columns are training-distribution results.
- Each "20k" cell is the range over three disjoint batches of 200 seeds (400 rounds each, both seats per seed).
- The "46k" column is one 400-round exam, run once, on seeds not used for selection. It is a single opponent and a single exam. The 286 wins were 242 timeout wins, 43 kills and one enemy crash, against 45 losses by being shot down, so it is a win on points rather than air superiority.
- The final model is one snapshot chosen from 15 by a rule fixed in advance and then confirmed on fresh seeds (600–799). On two later seed batches it kept its win rate against "20k" (89.5 % and 84.0 %) but missed the confirmation rule on the internal-yardstick criterion. It comes from one training seed; two reruns with other seeds passed the same confirmation on seeds 600–799, but only the stage after the 60 M checkpoint was rerun (15 M steps per rerun), and on three later seed batches (starting at seeds 800, 1000 and 1200) the reruns failed it in five of six checks (g3_s2 passed on seeds 800–999).
- All figures use the deployed configuration (snapshot plus ground guard), fixed competition openings and argmax actions.

### What did not work

The remaining weakness is that about two thirds of the wins are timeout wins on points, not kills. A diagnostic of 128 timeout wins (taken from two sibling runs, not from the final model) showed why: for a median of 74 % of the round neither aircraft had its nose within 30° of the other. Five follow-up experiments, each run as two seeds against a same-seed baseline with thresholds fixed in advance, did not raise the kill rate:

| Experiment | Change | Verdict by the pre-set rule |
|---|---|---|
| G4 | Double the terminal reward for a kill | Partly effective: +4.5 pp kills with a confidence interval touching 0; neither run passed confirmation |
| G5 | Per-second penalty while nobody engages | No effect; the policy accepted the penalty |
| G6 | Learning rate 1e-4 to 3e-5 (aimed at stability, not kills) | Better on my internal yardstick, worse against "20k" |
| G7 | Widen the pursuit reward from 5° to 30° | No effect; more reward collected, same behaviour |
| G8 | Timeout wins worth one fifth, kills doubled, twice the steps | No effect on kills; lower win rate |

In G5 and G7 the training logs confirm the new reward term was active and the behaviour still did not move, which suggests the limit is not simply a missing reward term. The possible causes were not tested. The full pre-registration and results are in `selfplay/gpu/DESIGN-6f.md` (in Traditional Chinese).

---

## How the experiments were run

This describes the final research line (`selfplay/gpu/DESIGN-6f.md`); earlier phases were less strict, and the design file marks the places where an analysis was written after seeing results.

- **Pre-registration.** The design file states the metric, the thresholds and what each outcome will lead to before the run starts. All thresholds are my own choices.
- **Independent recomputation.** After each run a separate checker recomputes the numbers from the per-round result files without importing the analysis script. Its objections are written into the report, including the ones that weaken my conclusions.
- **Seed hygiene.** Selection and confirmation use disjoint seed ranges; when the unused seeds ran out, a new range was added and its disjointness checked.
- **Deterministic evaluation.** Fixed openings, both seats per seed, argmax actions.
- **Negative results are kept.** Most experiments in this repository end in "not adopted".

## Caveats

- **Not runnable standalone.** The arena and everything built on it import the organiser's example package (`AirCombat_Train_Test/`, in particular its JSBSim wrapper), which was distributed to registered teams and is not redistributed here. The F-16 definition itself comes from the `jsbsim` 1.3.1 pip package.
- **The headline numbers cannot be reproduced from this repository alone**, because the "20k" and "46k" opponents are not included. The one result that needs only this repository and the organiser's package is the match against BFM v1 shown under the video (`tools/make_readme_figure.py`; outcome counts in `docs/readme_duel.json`). BFM v1 is a much weaker opponent than "20k" or "46k", so that result says little about the model's strength.
- `tests/test_host_parity.py` skips without my host recordings, which are not included. The GPU whole-duel validation needs reference recordings and two policy snapshots that are not included either.
- The reward option added for G8 was reverted after the experiment was judged ineffective. It is kept as `selfplay/gpu/g8_timeout_win_scale.patch` and applies to the CPU training path only; the GPU reward code never implemented it.
- With the organiser's package in place, 1,516 tests pass and 411 skip (measured on a copy without `.git`; a git checkout un-skips four tests that record the commit). The skips are tests that need files left out of this repository (recordings, match outputs, third-party models); the root `conftest.py` turns those missing-file failures into skips.
- The final model was never run against the real host executable.
- My internal yardstick (two older self-trained models) regressed for the final model relative to the GPU baseline, and on the later seed batches it did not stay within the 5-point tolerance I had set.

---

## Repository layout

```
arena/            two-aircraft simulator, referee, agents, RL environment
  agents/         BFM v0/v1, scripted targets, safety wrappers, UDP bridge
player/           match-day UDP client
tools/            evaluation gates, paired statistics, mock host, preflight, diagnostics
tests/            arena, referee, host-parity and agent tests
selfplay/         CPU self-play: environment, PPO training, opponents, evaluation gate
  gpu/            batched F-16 port (f16/), duel and training environments, PPO, validation
  diag6/          fixed-seed replay and metrics tool used for the model evaluations
models/selfplay/  the final self-trained model (post-competition; see models/README.md)
docs/             specifications, diagnostics and evaluation reports (mostly Traditional Chinese)
  reports/        the evaluation reports cited in this README
conftest.py       skips tests whose input files are not part of this repository
```

The documents under `docs/` and the design notes under `selfplay/` are working records. They cite a private work log (`TASK-STATE.md`) and private directories (`runs/`, `official/`, `launch/`) that are not in this repository; those references are left as they were written.

## Setup (for registered teams who have the organiser's package)

Python 3.10. Install PyTorch first, so that the pinned packages do not pull in a CPU-only build.

```bash
uv venv --python 3.10 .venv
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick your CUDA build
uv pip install -r requirements-lock.txt

# unpack the organiser's example package to AirCombat_Train_Test/ in the repository root, then:

python -m arena --a bfm_v1 --b straight --rounds 10 --seed 0 --out runs/demo
python -m pytest tests selfplay/tests -q
python selfplay/train.py --run smoke --total-steps 500000 --n-envs 16
```

---

## Not included, and credits

- **Organiser materials** (host executable, example package, baseline weights, rule documents) belong to the organiser and are not redistributed.
- **The public Korean PPO model** ("2026 AI Pilot Challenge, 1st-place solution", published at `github.com/idearendil/2026_AI_Pilot_Challenge-1st_Solution`) carries no licence, so neither its weights nor my adapter for it are in this repository. It was used in two ways: as the finals agent (weights converted to NumPy, not modified), and as a black-box sparring and evaluation opponent for the self-trained models, which only played rounds against it. Scripts that reference it are kept for the record and will not run from this repository.
- **Other teams' public models** used as local opponents are likewise omitted.
- **JSBSim** is the flight dynamics model behind both the competition and this work. The files under `selfplay/gpu/f16/`, and `selfplay/gpu/f16_batch.py`, are a port of parts of JSBSim 1.3.1 and are distributed under the LGPL 2.1, as JSBSim is. See `NOTICE.md`.

## Use of AI assistance

Much of the code, the experiment scripts and the documents here were written with an AI coding assistant (Claude) under my direction; the working documents refer to it as 「主對話」 and to its independent checking runs as `verifier`. Most of the control laws of the rule-based controller are my own design, the decisions at each step were mine, and I am responsible for everything in this repository.

---

## Licence

Original code in this repository is released under the MIT Licence (see `LICENSE`), with the exception of the JSBSim port named above, which is LGPL 2.1 (see `NOTICE.md`).

---

## 中文摘要

這是我參加「2026 神盾盃國際邀請賽暨國防 AI 競賽」的「AI 飛行員擂台賽」（國家中山科學研究院主辦，JSBSim F-16 一對一空戰）的完整工作，以及賽後一個月的自訓研究。

- **比賽**：隊名 Dogflight，第一天兩輪皆 2–0 晉級，16 強賽 1–2 落敗（第 9–16 名）。**決賽上場的是韓國公開的 PPO 模型，加上我自己寫的整合層與防撞保護**；該模型沒有授權條款，本 repo 不含它的權重與轉接程式。
- **本機競技場**：兩架 JSBSim 同步模擬，加上照公告實作、並與主辦方主機的對局紀錄比對過的裁判。
- **規則式控制器**：自己寫的空戰機動控制律與安全層；改動先寫好判準、同種子對照、再由獨立查核重算。
- **賽後自訓**：從零做 PPO 自我對戰；把 JSBSim 的 F-16 飛行模型移植成 GPU 批次版（約 3,400 行，400 局整局與 CPU 版逐位元相同），一次訓練從一個晚上縮到約 28 分鐘。
- **定案模型（賽後訓練，不是參賽模型）**：以韓國公開模型 20k 當 20 % 的陪練對手；對 20k 勝率 84–90 %（訓練對手），對從未陪練過的 46k 勝率 71.5 %（單次考試，多數是逾時判贏）。
- **沒做到的事**：約三分之二的勝場靠逾時判贏，不是擊落。五組後續實驗都沒有把擊落率推高，結果照實保留。
- **限制**：程式需要主辦方發給參賽隊伍的範例套件才能執行；20k、46k 不在 repo 內，所以主要數字無法只靠本 repo 重現。

設計書與各實驗報告以繁體中文撰寫，放在 `docs/` 與 `selfplay/gpu/`。

## Author

Cheng, Ming-Siang (鄭名翔), CS @ NYCU (Arete Honors), National Yang Ming Chiao Tung University.
