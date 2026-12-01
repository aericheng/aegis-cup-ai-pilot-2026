"""Fixed pass gate: one candidate (a policy snapshot, with or without the ground
guard) against every evaluation opponent group, both seats, HOST opening.

    .venv/Scripts/python.exe selfplay/gate.py --policy selfplay/out/sp-v4/pool/snap_000010000000.npz \
        --guard --label sp4_10M_guard --ref sp2_final=selfplay/out/sp-v2/pool/snap_000100007936.npz
    .venv/Scripts/python.exe selfplay/gate.py --collect selfplay/out/gate

Opponent groups (fixed here, so every candidate meets the same field):

* basic    -- straight / a150 / dive_low, the scripted opponents of every training mix
* holdout  -- selfplay/holdout.py, never trained on
* korea    -- the two Korean public models through arena.agent_spec. ``korea_gylee46k_rg``
  has never been in any training mix and must stay out; ``korea_gylee20k_rg`` was the
  sparring opponent of sp-v3 / sp-v4 (pass ``--trained-on`` to mark it in the report)
* ref      -- reference snapshots given with ``--ref label=path.npz[+guard]``

The thresholds are ``GateSpec``; they were fixed on 2026-11-10 before the 100-game
runs and are not to be tuned per candidate. Writes ``gate_<label>.json`` (meta, verdict,
per-opponent summary, per-game rows) and ``gate_<label>.md`` to --out-dir; ``--collect``
rebuilds ``SUMMARY.md`` from every gate_*.json in a directory.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from selfplay.evaluate import summarise  # noqa: E402
from selfplay.holdout import HOLDOUT  # noqa: E402  (names only; agents are built lazily in play_one)

BASIC = ("straight", "a150", "dive_low")
HELD_OUT = ("deck_bait", "boom_zoom", "evader", "turn_fighter")
KOREA = ("korea_gylee20k_rg", "korea_gylee46k_rg")
assert set(HELD_OUT) == set(HOLDOUT)


@dataclasses.dataclass(frozen=True)
class GateSpec:
    max_own_crash_rate: float = 0.005
    """Own ground crashes over all games of the run (the finals were lost on two of them)."""
    max_collision_rate: float = 0.02
    """Mid-air collisions over all games."""
    min_win_basic: float = 0.95
    min_win_holdout: float = 0.80
    min_win_korea: float = 0.60
    """Per Korean model; additionally kills >= killed, because a win rate alone can be
    earned by sitting under the Korean model's altitude floor for the timeout score."""
    # ref: wins >= losses against every reference snapshot


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95 % Wilson score interval of a proportion k / n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def parse_ref(spec: str) -> Dict[str, Any]:
    """'label=path.npz' or 'label=path.npz+guard' -> opponent dict."""
    label, path = spec.split("=", 1)
    guard = path.endswith("+guard")
    if guard:
        path = path[: -len("+guard")]
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return {"name": label.strip(), "group": "ref", "path": str(Path(path).resolve()), "guard": guard}


def field(refs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    opps = [{"name": n, "group": "basic"} for n in BASIC]
    opps += [{"name": n, "group": "holdout"} for n in HELD_OUT]
    opps += [{"name": n, "group": "korea"} for n in KOREA]
    return opps + refs


def _policy_agent(path: str, task: Dict[str, Any], guard: Optional[Dict[str, float]]):
    from selfplay.guard import GuardConfig, GuardedAgent
    from selfplay.policy import NumpyPolicy, PolicyAgent

    agent = PolicyAgent(NumpyPolicy.load(path), round_seconds=task["round_seconds"],
                        action_curve=task["action_curve"], proxy_cone_deg=task["proxy_cone_deg"])
    return GuardedAgent(agent, GuardConfig(**guard)) if guard is not None else agent


def _opponent(task: Dict[str, Any]):
    opp = task["opponent"]
    if opp["group"] == "ref":
        return _policy_agent(opp["path"], task, dataclasses.asdict(_default_guard()) if opp["guard"] else None)
    if opp["group"] == "korea":
        from arena.agent_spec import build_light_agent
        return build_light_agent(opp["name"])
    if opp["group"] == "holdout":
        from selfplay.holdout import build_holdout
        return build_holdout(opp["name"], seed=task["seed"])
    from selfplay.opponents import build_scripted
    return build_scripted(opp["name"], seed=task["seed"])


def _default_guard():
    from selfplay.guard import GuardConfig
    return GuardConfig()


def play_one(task: Dict[str, Any]) -> Dict[str, Any]:
    from arena.config import ArenaConfig
    from selfplay.rounds import RoundTrace, play_round

    cfg = ArenaConfig(round_seconds=task["round_seconds"], opening_preset="host_1008")
    me, opp = _policy_agent(task["policy"], task, task["guard"]), _opponent(task)
    L = task["seat"]
    E = "b" if L == "a" else "a"
    agents = (me, opp) if L == "a" else (opp, me)
    t0 = time.perf_counter()
    tr = RoundTrace()
    res = play_round(cfg, agents[0], agents[1], seed=task["seed"], trace=tr)
    crash_l = res.reason == "crash" and tr.final_alt_m[L] < cfg.crash_alt_m
    crash_e = res.reason == "crash" and tr.final_alt_m[E] < cfg.crash_alt_m
    return {
        "opponent": task["opponent"]["name"], "group": task["opponent"]["group"], "seat": L, "seed": task["seed"],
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
        "guard_s": getattr(me, "guard_ticks", 0) / cfg.sim_hz,
        "wall_s": time.perf_counter() - t0,
    }


def check_gate(summary: Dict[str, Dict[str, Any]], groups: Dict[str, str],
               spec: GateSpec = GateSpec()) -> List[Dict[str, Any]]:
    """One entry per criterion: {'criterion', 'pass', 'detail'}."""
    out: List[Dict[str, Any]] = []
    games = sum(s["games"] for s in summary.values())
    crashes = sum(s["learner_crashes"] for s in summary.values())
    colls = sum(s["collisions"] for s in summary.values())
    out.append({"criterion": f"own crashes <= {spec.max_own_crash_rate:.1%} of all games",
                "pass": crashes <= spec.max_own_crash_rate * games, "detail": f"{crashes}/{games}"})
    out.append({"criterion": f"collisions <= {spec.max_collision_rate:.0%} of all games",
                "pass": colls <= spec.max_collision_rate * games, "detail": f"{colls}/{games}"})
    floor = {"basic": spec.min_win_basic, "holdout": spec.min_win_holdout, "korea": spec.min_win_korea}
    for opp, s in summary.items():
        g = groups[opp]
        if g in floor:
            out.append({"criterion": f"{g}: win rate vs {opp} >= {floor[g]:.0%}",
                        "pass": s["wins"] >= floor[g] * s["games"], "detail": f"{s['wins']}/{s['games']}"})
        if g == "korea":
            out.append({"criterion": f"korea: kills >= killed vs {opp}", "pass": s["kills"] >= s["killed"],
                        "detail": f"{s['kills']} kills, {s['killed']} killed"})
        if g == "ref":
            out.append({"criterion": f"ref: wins >= losses vs {opp}", "pass": s["wins"] >= s["losses"],
                        "detail": f"{s['wins']}-{s['losses']}-{s['draws']}"})
    return out


def wld(s: Dict[str, Any]) -> str:
    return f"{s['wins']}-{s['losses']}-{s['draws']}"


def to_markdown(meta: Dict[str, Any], summary: Dict[str, Dict[str, Any]], groups: Dict[str, str],
                checks: List[Dict[str, Any]]) -> str:
    guard = "off" if meta["guard"] is None else f"{meta['guard']['floor_m']:.0f} m / {meta['guard']['look_ahead_s']:.0f} s"
    verdict = "PASS" if all(c["pass"] for c in checks) else "FAIL"
    lines = [f"# Gate `{meta['label']}`: {verdict}", "",
             f"- policy: `{meta['policy']}` (sha256 {meta['policy_sha256'][:12]}), ground guard: {guard}",
             f"- opening host_1008, round {meta['round_seconds']:.0f} s, {meta['games_per_seat']} seeds x 2 seats per "
             f"opponent, seed {meta['seed']}, wall {meta['wall_s']:.0f} s",
             f"- opponents this candidate was trained against: {', '.join(meta['trained_on']) or 'not stated'}", "",
             "| opponent | group | W-L-D | win rate (95% CI) | kills | killed | own crash | enemy crash | collision | "
             "timeout | min alt (m) | cone own / enemy (s) | guard (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for opp, s in summary.items():
        lo, hi = wilson(s["wins"], s["games"])
        mark = " *" if opp in meta["trained_on"] else ""
        lines.append(
            f"| {opp}{mark} | {groups[opp]} | {wld(s)} | {s['wins'] / s['games']:.0%} ({lo:.0%}-{hi:.0%}) | {s['kills']} | "
            f"{s['killed']} | {s['learner_crashes']} | {s['enemy_crashes']} | {s['collisions']} | {s['timeouts']} | "
            f"{s['min_alt_m']:.0f} | {s['mean_t_att_learner']:.2f} / {s['mean_t_att_enemy']:.2f} | {s['mean_guard_s']:.1f} |")
    lines += ["", "\\* in this candidate's training mix", "", "| criterion | result | detail |", "|---|---|---|"]
    lines += [f"| {c['criterion']} | {'pass' if c['pass'] else 'FAIL'} | {c['detail']} |" for c in checks]
    return "\n".join(lines) + "\n"


def collect(out_dir: Path) -> str:
    """SUMMARY.md: one row per gate_*.json, W-L-D per opponent, built from the stored summaries."""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("gate_*.json"))]
    if not runs:
        raise FileNotFoundError(f"no gate_*.json in {out_dir}")
    opps: List[str] = []
    for r in runs:
        opps += [o for o in r["summary"] if o not in opps]
    lines = ["# Gate summary", "", "W-L-D per opponent; `*` = opponent was in that candidate's training mix; "
             "`-` = not played.", "",
             "| candidate | guard | verdict | failed | own crash | collision | " + " | ".join(opps) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(opps)]
    for r in runs:
        m, s, checks = r["meta"], r["summary"], r["gate"]
        failed = sum(not c["pass"] for c in checks)
        games = sum(v["games"] for v in s.values())
        cells = [(wld(s[o]) + ("*" if o in m["trained_on"] else "")) if o in s else "-" for o in opps]
        name = m["label"] + (" (partial field)" if m.get("partial") else "")
        lines.append(f"| {name} | {'on' if m['guard'] else 'off'} | {'PASS' if failed == 0 else 'FAIL'} | "
                     f"{failed}/{len(checks)} | {sum(v['learner_crashes'] for v in s.values())}/{games} | "
                     f"{sum(v['collisions'] for v in s.values())}/{games} | " + " | ".join(cells) + " |")
    lines += ["", "## Failed criteria", ""]
    for r in runs:
        bad = [f"{c['criterion']} ({c['detail']})" for c in r["gate"] if not c["pass"]]
        lines.append(f"- {r['meta']['label']}: " + ("; ".join(bad) if bad else "none"))
    md = "\n".join(lines) + "\n"
    (out_dir / "SUMMARY.md").write_text(md, encoding="utf-8", newline="\n")
    return md


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", help=".npz snapshot (selfplay/out/<run>/pool/snap_*.npz)")
    p.add_argument("--label", help="output name: gate_<label>.json / .md")
    p.add_argument("--guard", action="store_true", help="fly the candidate with the ground guard (selfplay/guard.py)")
    p.add_argument("--guard-floor-m", type=float, default=None)
    p.add_argument("--guard-look-s", type=float, default=None)
    p.add_argument("--ref", action="append", default=[], help="label=path.npz or label=path.npz+guard (repeatable)")
    p.add_argument("--trained-on", default="", help="comma list of field opponents in this candidate's training mix")
    p.add_argument("--only", default="", help="comma list of opponent names to play (smoke tests; the verdict "
                                              "then covers only those)")
    p.add_argument("--games-per-seat", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--round-seconds", type=float, default=300.0)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out-dir", default=str(REPO / "selfplay" / "out" / "gate"))
    p.add_argument("--collect", default=None, metavar="DIR", help="only rebuild DIR/SUMMARY.md and exit")
    args = p.parse_args(argv)

    if args.collect:
        print(collect(Path(args.collect)))
        return
    if not args.policy or not args.label:
        p.error("--policy and --label are required")

    from selfplay.config import EnvConfig
    from selfplay.guard import GuardConfig

    policy = Path(args.policy).resolve()
    if policy.suffix != ".npz" or not policy.is_file():
        p.error(f"--policy must be an existing .npz snapshot: {policy}")
    guard = None
    if args.guard:
        g = GuardConfig()
        guard = dataclasses.asdict(dataclasses.replace(
            g, floor_m=g.floor_m if args.guard_floor_m is None else args.guard_floor_m,
            look_ahead_s=g.look_ahead_s if args.guard_look_s is None else args.guard_look_s))
    opps = field([parse_ref(r) for r in args.ref])
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        unknown = keep - {o["name"] for o in opps}
        if unknown:
            p.error(f"--only: unknown opponents {sorted(unknown)}")
        opps = [o for o in opps if o["name"] in keep]
    if len({o["name"] for o in opps}) != len(opps):
        p.error("duplicate opponent names (a --ref label collides with a field name)")
    env = EnvConfig()
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(args.seed).spawn(args.games_per_seat)]
    tasks = [{"policy": str(policy), "guard": guard, "opponent": o, "seat": seat, "seed": sd,
              "round_seconds": args.round_seconds, "action_curve": env.action_curve,
              "proxy_cone_deg": env.proxy_cone_deg}
             for o in opps for seat in ("a", "b") for sd in seeds]
    t0 = time.perf_counter()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(play_one, tasks))
    else:
        rows = [play_one(t) for t in tasks]
    wall = time.perf_counter() - t0

    groups = {o["name"]: o["group"] for o in opps}
    summary: Dict[str, Dict[str, Any]] = {}
    for o in opps:
        rs = [r for r in rows if r["opponent"] == o["name"]]
        summary[o["name"]] = dict(summarise(rs), mean_guard_s=float(np.mean([r["guard_s"] for r in rs])))
    checks = check_gate(summary, groups)
    meta = {"label": args.label, "policy": str(policy), "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
            "guard": guard, "refs": [o for o in opps if o["group"] == "ref"],
            "trained_on": [s.strip() for s in args.trained_on.split(",") if s.strip()],
            "opening": "host_1008", "round_seconds": args.round_seconds, "games_per_seat": args.games_per_seat,
            "seed": args.seed, "wall_s": wall, "action_curve": env.action_curve, "proxy_cone_deg": env.proxy_cone_deg,
            "gate_spec": dataclasses.asdict(GateSpec()), "partial": bool(args.only)}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"gate_{args.label}.json").write_text(
        json.dumps({"meta": meta, "gate": checks, "groups": groups, "summary": summary, "games": rows}, indent=1),
        encoding="utf-8", newline="\n")
    md = to_markdown(meta, summary, groups, checks)
    (out_dir / f"gate_{args.label}.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    print(f"wrote {out_dir / f'gate_{args.label}.json'} and .md")


if __name__ == "__main__":
    main()
