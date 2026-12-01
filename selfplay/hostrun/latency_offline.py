"""Offline act() latency of the deployed agent: one arena round, the ``selfplay`` spec agent (through
``arena.agent_spec.build_light_agent``, i.e. the object the HOST player flies) against a scripted
opponent, HOST opening. The agent is wrapped in ``selfplay.deploy.TimedAgent``; the summary (count,
mean, p50, p99, max, count over one 60 Hz frame of 16.67 ms) goes to a JSON file.

    .venv/Scripts/python.exe -B selfplay/hostrun/latency_offline.py
    .venv/Scripts/python.exe -B selfplay/hostrun/latency_offline.py --seat b --opponent a150 --seed 3

What it measures: ``agent.act()`` only, in a process that also steps JSBSim between the calls. The
player adds UDP receive/send and the CSV write on top, so this is a lower bound for the player.
The round ends when the referee ends it (kill, crash, timeout), at most ``--round-seconds``.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

DEFAULT_MODEL = "selfplay/out/sp-v4/pool/snap_000010000000.npz"
DEFAULT_OUT = REPO / "selfplay/out/sp-v6-p0/host/latency_offline.json"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=DEFAULT_MODEL, help="snapshot .npz (relative = from the repo root)")
    p.add_argument("--guard", type=int, default=1, choices=(0, 1))
    p.add_argument("--opponent", default="straight", help="selfplay.opponents scripted name (straight / a150 / dive_low)")
    p.add_argument("--seat", default="a", choices=("a", "b"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--round-seconds", type=float, default=300.0)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)

    from arena.agent_spec import build_light_agent
    from arena.config import ArenaConfig
    from selfplay.opponents import build_scripted
    from selfplay.rounds import RoundTrace, play_round

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    me = build_light_agent(f"selfplay:model={args.model},guard={args.guard},latency_log={out.as_posix()}")
    opp = build_scripted(args.opponent, seed=args.seed)
    cfg = ArenaConfig(round_seconds=args.round_seconds, opening_preset="host_1008")
    agents = (me, opp) if args.seat == "a" else (opp, me)
    t0 = time.perf_counter()
    trace = RoundTrace()
    res = play_round(cfg, agents[0], agents[1], seed=args.seed, trace=trace)
    wall = time.perf_counter() - t0
    me.close()

    s = json.loads(out.read_text(encoding="utf-8"))
    s["run"] = {"model": args.model, "guard": args.guard, "opponent": args.opponent, "seat": args.seat,
                "seed": args.seed, "opening": "host_1008", "result_reason": res.reason, "winner": res.winner,
                "sim_seconds": res.round_time_s, "wall_s": wall, "python": platform.python_version(),
                "machine": platform.processor() or platform.machine()}
    out.write_text(json.dumps(s, indent=1), encoding="utf-8", newline="\n")
    print(f"{s['n']} act() calls over {res.round_time_s:.1f} s of flight ({res.reason}, winner {res.winner}), "
          f"guard ticks {s['guard_ticks']}")
    print(f"mean {s['mean_ms']:.4f} ms  p50 {s['p50_ms']:.4f}  p99 {s['p99_ms']:.4f}  max {s['max_ms']:.4f}  "
          f"over {s['frame_budget_ms']:.2f} ms: {s['n_over_frame']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
