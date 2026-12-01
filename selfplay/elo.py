"""Round-robin between our own policy snapshots -> Bradley-Terry / Elo ratings.

Why: self-play can cycle (A beats B beats C beats A) and look like progress
without being transitive. Rating every snapshot from every pairwise result
shows whether later snapshots are really stronger.

    .venv/Scripts/python.exe selfplay/elo.py --out selfplay/out/elo_v234 \
        --snapshots selfplay/out/sp-v2/pool/snap_000100000000.npz selfplay/out/sp-v3/pool/snap_0001*.npz ...

Each unordered pair plays ``--games-per-pair`` seeds from both seats (same
loop / rules / opening / seed derivation as evaluate.py; both sides via
``policy.PolicyAgent``, deterministic). Draws count half. Ratings are the
Bradley-Terry MLE (Zermelo / MM iterations) mapped to Elo with the mean
fixed at 1500. Pairs already present in ``<out>/games.jsonl`` are skipped,
so the tool can be re-run after adding snapshots.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from typing import Any, Dict, List, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402


def play_one(task: Dict[str, Any]) -> Dict[str, Any]:
    from arena.config import ArenaConfig
    from selfplay.policy import NumpyPolicy, PolicyAgent
    from selfplay.rounds import RoundTrace, play_round

    cfg = ArenaConfig(round_seconds=task["round_seconds"], opening_preset=task["opening"])
    agents = {}
    for side, path in (("a", task["a"]), ("b", task["b"])):
        agents[side] = PolicyAgent(NumpyPolicy.load(path), round_seconds=cfg.round_seconds,
                                   action_curve=task["action_curve"], proxy_cone_deg=task["proxy_cone_deg"])
    tr = RoundTrace()
    res = play_round(cfg, agents["a"], agents["b"], seed=task["seed"], trace=tr)
    return {"a": task["a"], "b": task["b"], "seed": task["seed"], "round_seconds": task["round_seconds"],
            "opening": task["opening"], "action_curve": task["action_curve"], "proxy_cone_deg": task["proxy_cone_deg"],
            "winner": res.winner, "reason": res.reason,
            "length_s": res.round_time_s, "t_att_a": res.scores["a"].t_att_s, "t_att_b": res.scores["b"].t_att_s,
            "min_alt_a": tr.min_alt_m["a"], "min_alt_b": tr.min_alt_m["b"]}


def bradley_terry(names: Sequence[str], games: List[Dict[str, Any]], iters: int = 2000) -> Dict[str, float]:
    """MM algorithm for BT strengths (Hunter 2004); draws = half a win each. Returns Elo, mean 1500."""
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    wins = np.zeros((n, n))  # wins[i, j] = wins of i over j
    for g in games:
        i, j = idx[g["a"]], idx[g["b"]]
        if g["winner"] == "a":
            wins[i, j] += 1.0
        elif g["winner"] == "b":
            wins[j, i] += 1.0
        else:
            wins[i, j] += 0.5
            wins[j, i] += 0.5
    wins += 0.01  # tiny prior so unbeaten / winless snapshots stay finite
    played = wins + wins.T
    p = np.ones(n)
    for _ in range(iters):
        denom = (played / (p[:, None] + p[None, :])).sum(axis=1)
        p_new = wins.sum(axis=1) / denom
        p_new /= np.exp(np.log(p_new).mean())
        if np.max(np.abs(np.log(p_new) - np.log(p))) < 1e-9:
            p = p_new
            break
        p = p_new
    elo = 1500.0 + 400.0 * np.log10(p)
    return {names[i]: float(elo[i]) for i in range(n)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshots", nargs="+", required=True, help=".npz actor snapshots (NumpyPolicy)")
    ap.add_argument("--games-per-pair", type=int, default=2, help="seeds per pair; each seed is played both seats")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round-seconds", type=float, default=300.0)
    ap.add_argument("--opening", default="host_1008", choices=["host_1008", "arena"])
    ap.add_argument("--action-curve", type=float, default=1.5)
    ap.add_argument("--proxy-cone-deg", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    snaps = sorted({str(Path(s).resolve()) for s in a.snapshots})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    games_file = out / "games.jsonl"
    done: List[Dict[str, Any]] = []
    if games_file.exists():
        done = [json.loads(line) for line in games_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    setting = {"round_seconds": a.round_seconds, "opening": a.opening, "action_curve": a.action_curve,
               "proxy_cone_deg": a.proxy_cone_deg}
    key = lambda g: (g["a"], g["b"], g["seed"], g.get("round_seconds"), g.get("opening"),  # noqa: E731
                     g.get("action_curve"), g.get("proxy_cone_deg"))
    have = {key(g) for g in done}
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(a.seed).spawn(a.games_per_pair)]
    tasks = []
    for x, y in itertools.combinations(snaps, 2):
        for sd in seeds:
            for sa, sb in ((x, y), (y, x)):
                t = {"a": sa, "b": sb, "seed": sd, **setting}
                if key(t) not in have:
                    tasks.append(t)
    t0 = time.perf_counter()
    if tasks:
        with games_file.open("a", encoding="utf-8") as fh:
            if a.workers > 1:
                with ProcessPoolExecutor(max_workers=a.workers) as ex:
                    for row in ex.map(play_one, tasks, chunksize=4):
                        fh.write(json.dumps(row) + "\n")
                        done.append(row)
            else:
                for t in tasks:
                    row = play_one(t)
                    fh.write(json.dumps(row) + "\n")
                    done.append(row)
    games = [g for g in done if g["a"] in snaps and g["b"] in snaps
             and all(g.get(k) == v for k, v in setting.items())]
    elo = bradley_terry(snaps, games)
    rec: Dict[str, Dict[str, float]] = {s: {"w": 0, "l": 0, "d": 0, "crash": 0} for s in snaps}
    for g in games:
        for side, other in (("a", "b"), ("b", "a")):
            me = g[side]
            if g["winner"] == side:
                rec[me]["w"] += 1
            elif g["winner"] == other:
                rec[me]["l"] += 1
            else:
                rec[me]["d"] += 1
            if g["reason"] == "crash" and g["min_alt_" + side] < 50.0:
                rec[me]["crash"] += 1
    order = sorted(snaps, key=lambda s: -elo[s])
    lines = [f"# Elo round-robin ({len(games)} games, {a.games_per_pair} seeds/pair x 2 seats, {a.opening}, "
             f"{a.round_seconds:.0f} s, new games this run: {len(tasks)}, wall {time.perf_counter() - t0:.0f} s)", "",
             "| rank | snapshot | Elo | W | L | D | own crashes |", "|---|---|---|---|---|---|---|"]
    for k, s in enumerate(order, 1):
        r = rec[s]
        label = f"{Path(s).parent.parent.name}/{Path(s).name}"
        lines.append(f"| {k} | `{label}` | {elo[s]:.0f} | {r['w']} | {r['l']} | {r['d']} | {r['crash']} |")
    md = "\n".join(lines) + "\n"
    (out / "elo.md").write_text(md, encoding="utf-8")
    (out / "elo.json").write_text(json.dumps({"elo": elo, "record": rec, "games": len(games),
                                              "games_per_pair": a.games_per_pair, "seeds": seeds}, indent=2),
                                  encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
