"""Evaluate a checkpoint under arena rules against scripted opponents, both seats.

    .venv/Scripts/python.exe selfplay/evaluate.py --ckpt selfplay/out/smoke/checkpoints/latest.zip --games-per-seat 4

The policy flies through ``policy.PolicyAgent`` -- the deploy path that only
sees the 26-value ICD obs at 60 Hz -- inside ``rounds.play_round`` (arena
DualSim + Referee, full 300 s rounds by default). Writes
``eval_<tag>.json`` (per-game rows + per-opponent summary) and
``eval_<tag>.md`` next to the run (``selfplay/out/<run>/``) unless --out-dir.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402

from selfplay.holdout import HOLDOUT  # noqa: E402  (names only; agents are built lazily in play_one)

SUMMARY_FIELDS = [
    "games", "wins", "losses", "draws", "kills", "killed", "learner_crashes", "enemy_crashes", "collisions",
    "timeouts", "min_alt_m", "mean_min_alt_m", "mean_length_s", "mean_t_att_learner", "mean_t_att_enemy",
]


def play_one(task: Dict[str, Any]) -> Dict[str, Any]:
    from arena.config import ArenaConfig
    from selfplay.opponents import build_scripted
    from selfplay.policy import NumpyPolicy, PolicyAgent
    from selfplay.rounds import RoundTrace, play_round

    cfg = ArenaConfig(round_seconds=task["round_seconds"], opening_preset=task["opening"])
    me = PolicyAgent(NumpyPolicy.load(task["policy"]), round_seconds=task["round_seconds"],
                     action_curve=task["action_curve"], proxy_cone_deg=task["proxy_cone_deg"])
    if task["opponent"] in HOLDOUT:  # held-out test opponents (selfplay/holdout.py), never trained on
        from selfplay.holdout import build_holdout
        opp = build_holdout(task["opponent"], seed=task["seed"])
    else:
        opp = build_scripted(task["opponent"], seed=task["seed"])
    L = task["seat"]
    E = "b" if L == "a" else "a"
    agents = (me, opp) if L == "a" else (opp, me)
    t0 = time.perf_counter()
    tr = RoundTrace()
    res = play_round(cfg, agents[0], agents[1], seed=task["seed"], trace=tr)
    crash_l = res.reason == "crash" and tr.final_alt_m[L] < cfg.crash_alt_m
    crash_e = res.reason == "crash" and tr.final_alt_m[E] < cfg.crash_alt_m
    return {
        "opponent": task["opponent"], "seat": L, "seed": task["seed"],
        "result": 1 if res.winner == L else (-1 if res.winner == E else 0),
        "reason": res.reason,
        "kill": res.reason == "kill" and res.winner == L,
        "killed": res.reason == "kill" and res.winner == E,
        "learner_crashed": bool(crash_l), "enemy_crashed": bool(crash_e),
        "collision": res.reason == "collision",
        "min_alt_learner_m": tr.min_alt_m[L], "min_alt_enemy_m": tr.min_alt_m[E],
        "length_s": res.round_time_s,
        "t_att_learner": res.scores[L].t_att_s, "t_att_enemy": res.scores[E].t_att_s,
        "s_learner": res.scores[L].s_total, "s_enemy": res.scores[E].s_total,
        "wall_s": time.perf_counter() - t0,
    }


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    return {
        "games": n,
        "wins": sum(r["result"] == 1 for r in rows),
        "losses": sum(r["result"] == -1 for r in rows),
        "draws": sum(r["result"] == 0 for r in rows),
        "kills": sum(r["kill"] for r in rows),
        "killed": sum(r["killed"] for r in rows),
        "learner_crashes": sum(r["learner_crashed"] for r in rows),
        "enemy_crashes": sum(r["enemy_crashed"] for r in rows),
        "collisions": sum(r["collision"] for r in rows),
        "timeouts": sum(r["reason"] in ("timeout", "void") for r in rows),
        "min_alt_m": float(min(r["min_alt_learner_m"] for r in rows)),
        "mean_min_alt_m": float(np.mean([r["min_alt_learner_m"] for r in rows])),
        "mean_length_s": float(np.mean([r["length_s"] for r in rows])),
        "mean_t_att_learner": float(np.mean([r["t_att_learner"] for r in rows])),
        "mean_t_att_enemy": float(np.mean([r["t_att_enemy"] for r in rows])),
    }


def to_markdown(meta: Dict[str, Any], summary: Dict[str, Dict[str, Any]]) -> str:
    lines = [f"# Evaluation `{meta['tag']}`", "",
             f"- checkpoint: `{meta['ckpt']}`", f"- opening: {meta['opening']}, round {meta['round_seconds']} s, "
             f"{meta['games_per_seat']} games per seat per opponent, seed {meta['seed']}",
             f"- wall time: {meta['wall_s']:.1f} s", "",
             "| opponent | games | W | L | D | kills | killed | own crash | enemy crash | collision | timeout | "
             "min alt (m) | mean min alt (m) | mean length (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for opp, s in summary.items():
        lines.append(
            f"| {opp} | {s['games']} | {s['wins']} | {s['losses']} | {s['draws']} | {s['kills']} | {s['killed']} | "
            f"{s['learner_crashes']} | {s['enemy_crashes']} | {s['collisions']} | {s['timeouts']} | "
            f"{s['min_alt_m']:.0f} | {s['mean_min_alt_m']:.0f} | {s['mean_length_s']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="SB3 .zip checkpoint or .npz snapshot")
    p.add_argument("--opponents", default="straight,a150,dive_low")
    p.add_argument("--games-per-seat", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--round-seconds", type=float, default=300.0)
    p.add_argument("--opening", default="host_1008", choices=["host_1008", "arena"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", default=None, help="output name suffix (default: checkpoint stem)")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    from selfplay.config import EnvConfig
    from selfplay.policy import load_policy

    ckpt = Path(args.ckpt).resolve()
    run_dir = ckpt.parent.parent if ckpt.parent.name in ("checkpoints", "pool") else ckpt.parent
    out_dir = Path(args.out_dir) if args.out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ckpt.stem
    env_defaults = EnvConfig()
    cfg_path = run_dir / "config.json"
    action_curve, proxy = env_defaults.action_curve, env_defaults.proxy_cone_deg
    if cfg_path.exists():
        env_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))["env"]
        action_curve, proxy = env_cfg["action_curve"], env_cfg["proxy_cone_deg"]
    npz = ckpt if ckpt.suffix == ".npz" else out_dir / f"eval_{tag}_policy.npz"
    if ckpt.suffix != ".npz":
        load_policy(ckpt).save(npz)

    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(args.seed).spawn(args.games_per_seat)]
    tasks = [
        {"policy": str(npz), "opponent": opp, "seat": seat, "seed": sd, "round_seconds": args.round_seconds,
         "opening": args.opening, "action_curve": action_curve, "proxy_cone_deg": proxy}
        for opp in [o for o in args.opponents.split(",") if o] for seat in ("a", "b") for sd in seeds
    ]
    t0 = time.perf_counter()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(play_one, tasks))
    else:
        rows = [play_one(t) for t in tasks]
    wall = time.perf_counter() - t0
    by_opp: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_opp.setdefault(r["opponent"], []).append(r)
    summary = {opp: summarise(rs) for opp, rs in by_opp.items()}
    meta = {"tag": tag, "ckpt": str(ckpt), "opening": args.opening, "round_seconds": args.round_seconds,
            "games_per_seat": args.games_per_seat, "seed": args.seed, "wall_s": wall,
            "action_curve": action_curve, "proxy_cone_deg": proxy}
    (out_dir / f"eval_{tag}.json").write_text(json.dumps({"meta": meta, "summary": summary, "games": rows}, indent=2),
                                             encoding="utf-8")
    md = to_markdown(meta, summary)
    (out_dir / f"eval_{tag}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out_dir / f'eval_{tag}.json'} and .md")


if __name__ == "__main__":
    main()
