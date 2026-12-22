"""Fly the final self-trained model against the rule-based BFM v1 controller and draw the README figure.

    python tools/make_readme_figure.py [--rounds 50] [--seed 0] [--out runs/readme_figure]
    python tools/make_readme_figure.py --replot      # redraw from the logs already in --out

Needs the organiser's example package in AirCombat_Train_Test/ (see the README, "Setup").
Side A is models/selfplay/g3_s0_snap_9M.npz with its ground guard (the deployed configuration),
side B is arena/agents/bfm_v1.py. Both are in this repository, so unlike the headline numbers
(which need third-party opponents) this figure can be reproduced from this repository plus the
organiser's package.

The figure shows one round, chosen by a fixed rule: the first round, in seed order, that side A
won by a kill; round 0 if there is none. The title reports the outcome of all rounds. Per-round
CSV/ACMI logs go to --out (git-ignored), the figure to docs/readme_duel.png and the outcome
counts to docs/readme_duel.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "models/selfplay/g3_s0_snap_9M.npz"
BLUE, ORANGE = "#257de0", "#f47230"     # categorical slots 1 and 2
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"
FT = 0.3048


def play(rounds: int, seed: int, out: Path):
    from arena.agent_spec import build_light_agent
    from arena.agents.bfm_v1 import BfmV1Agent
    from arena.config import ArenaConfig
    from arena.match import run_match

    results, _ = run_match(ArenaConfig(), build_light_agent(f"selfplay:model={MODEL}"), BfmV1Agent(),
                           n_rounds=rounds, seed=seed, out_dir=out)
    return results


def load_results(out: Path):
    """Round results of an earlier run, read back from its round_<i>.json files."""
    results = []
    for i in range(len(list(out.glob("round_*.json")))):
        d = json.loads((out / f"round_{i}.json").read_text(encoding="utf-8"))
        results.append(SimpleNamespace(winner=d["winner"], reason=d["reason"], round_time_s=d["round_time_s"]))
    return results


def describe(winner, reason) -> str:
    """Outcome from side A's (the PPO model's) point of view."""
    if winner == "a":
        return {"kill": "won by kill", "timeout": "won on points at timeout",
                "crash": "won because the opponent crashed"}.get(reason, f"won by {reason}")
    if winner == "b":
        return {"kill": "lost by being shot down", "timeout": "lost on points at timeout",
                "crash": "lost by crashing"}.get(reason, f"lost by {reason}")
    return f"no winner ({reason})"


def load_track(path: Path):
    lat0 = lon0 = None
    cols = {k: [] for k in ("t", "ax", "ay", "az", "bx", "by", "bz", "dist")}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if lat0 is None:
                lat0, lon0 = float(row["a_own_lat_deg"]), float(row["a_own_lon_deg"])
            k = 111_320.0
            for side in ("a", "b"):
                lat, lon = float(row[f"{side}_own_lat_deg"]), float(row[f"{side}_own_lon_deg"])
                cols[f"{side}x"].append((lon - lon0) * k * math.cos(math.radians(lat0)))
                cols[f"{side}y"].append((lat - lat0) * k)
                cols[f"{side}z"].append(float(row[f"{side}_own_alt_ft"]) * FT)
            cols["t"].append(float(row["t"]))
            cols["dist"].append(float(row["distance_m"]))
    return cols


def draw(track, outcome_line: str, round_line: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 4.8), dpi=120)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for side, color, name in (("a", BLUE, "self-trained PPO (final model)"), ("b", ORANGE, "rule-based BFM v1")):
        xs, ys, zs = (track[f"{side}{c}"] for c in "xyz")
        ax.plot(xs, ys, zs, color=color, linewidth=1.6, label=name)
        ax.scatter([xs[0]], [ys[0]], [zs[0]], color=color, s=28, marker="o")
        ax.scatter([xs[-1]], [ys[-1]], [zs[-1]], color=color, s=40, marker="X")
    ax.set_xlabel("east (m)", color=INK2, fontsize=8)
    ax.set_ylabel("north (m)", color=INK2, fontsize=8)
    ax.set_zlabel("altitude (m)", color=INK2, fontsize=8)
    ax.tick_params(labelsize=7, colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("flight paths (o start, x end)", color=INK, fontsize=10)

    bx = fig.add_subplot(1, 2, 2)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    bx.axhspan(500 * FT, 3000 * FT, color=GRID, zorder=0, label="gun range 500-3,000 ft")
    bx.plot(track["t"], track["dist"], color=INK, linewidth=1.4, zorder=2)
    bx.set_yscale("log")
    bx.set_yticks([200, 500, 1000, 2000, 5000], ["200", "500", "1,000", "2,000", "5,000"])
    bx.minorticks_off()
    bx.set_xlabel("time (s)", color=INK)
    bx.set_ylabel("separation (m, log scale)", color=INK)
    bx.tick_params(colors=INK2, labelcolor=INK)
    bx.legend(frameon=False, fontsize=8, loc="upper right")
    bx.set_title(round_line, color=INK, fontsize=10)

    fig.suptitle(outcome_line, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "readme_figure")
    ap.add_argument("--replot", action="store_true", help="do not fly; redraw from the logs in --out")
    a = ap.parse_args()

    results = load_results(a.out) if a.replot else play(a.rounds, a.seed, a.out)
    outcome = Counter(describe(r.winner, r.reason) for r in results)
    wins = sum(r.winner == "a" for r in results)
    pick = next((i for i, r in enumerate(results) if r.winner == "a" and r.reason == "kill"), 0)
    r = results[pick]
    summary = {"rounds": len(results), "seed": a.seed, "model": MODEL, "opponent": "bfm_v1",
               "ppo_wins": wins, "outcomes": dict(sorted(outcome.items())), "shown_round": pick,
               "shown_round_result": {"winner": r.winner, "reason": r.reason, "time_s": round(r.round_time_s, 1)}}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "readme_duel.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))

    parts = "; ".join(f"{v} {k}" for k, v in sorted(outcome.items(), key=lambda kv: -kv[1]))
    outcome_line = (f"Final self-trained PPO model vs my rule-based BFM v1, {len(results)} rounds, seed {a.seed}: "
                    f"PPO won {wins}\n({parts})")
    round_line = f"round {pick}: PPO {describe(r.winner, r.reason)} at {r.round_time_s:.0f} s"
    draw(load_track(a.out / f"round_{pick}.csv"), outcome_line, round_line, ROOT / "docs" / "readme_duel.png")
    print("wrote docs/readme_duel.png")


if __name__ == "__main__":
    main()
