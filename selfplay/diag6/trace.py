"""General diagnostic replay: any agent (L) vs any agent (E), gate-identical rounds
(host_1008, 300 s, argmax actions, gate seeds, both seats), with a 10 Hz trace of both aircraft.

Generalisation of selfplay/out/research/diag/trace.py (same sample columns, same 10 Hz timing,
same game loop; the four gaps listed in selfplay/out/research/p0a_code_map.md section 7.3 are closed):

  1. seeds: SeedSequence(0).spawn(SEED_K)[start:start+n]; SEED_K = 1000 (the old script stopped at 50).
     SeedSequence children depend only on their index, so the first 50 seeds are the old gate seeds.
  2. output: <out-root>/<run name>/ ; refuses to run when that directory exists and is not empty,
     and refuses any out-root under selfplay/out/research/ (the old traces stay read-only).
  3. matchup keys: none. Both sides are given as specs; the run name is free.
  4. throttle decode: nothing is decoded here. The executed throttle (after the ground guard) and the
     agent's own intended throttle (before the guard) are both recorded as numbers; the snapshot's
     action spec (nvec, optional ``throttle_levels`` key of the .npz) goes into results.json.

Side specs (--L and --E):

  label=path/to/snap.npz[+guard]   a NumpyPolicy snapshot (guard = selfplay.guard.GuardConfig() defaults)
  straight | a150 | dive_low       scripted opponents of every training mix (selfplay.opponents)
  deck_bait | boom_zoom | evader | turn_fighter     held-out scripted opponents (selfplay.holdout)
  korea_gylee20k_rg                the Korean 20k model, evaluation opponent only; built through the existing
                                   gate._opponent path (this file never opens the model's code or weights)
  factory=pkg.module:func[+guard]  func(seed) -> arena Agent; also 'factory=path/to/file.py:func'. Lets a new
                                   scripted opponent be measured without editing this file.
  (korea_gylee46k_rg is the sealed final yardstick and is refused.)

    .venv/Scripts/python.exe tools/safe_run.py --mem-gb 4.0 --job-mem-gb 20.0 --timeout 3600 --label diag6-x -- \
        .venv/Scripts/python.exe -B selfplay/diag6/trace.py --run x \
        --L sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard --E korea_gylee20k_rg --n-seeds 200 --workers 8

Imports the existing selfplay / arena code and changes none of it. Depends on neither selfplay/deploy.py nor
any file of the other work streams.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

SEED_ROOT = 0
SEED_K = 1000  # >= 200 required; spawn(1000)[:50] == spawn(50) (children depend only on their index)
DEFAULT_OUT = REPO / "selfplay" / "out" / "sp-v6-p0" / "diag" / "runs"
FORBIDDEN_OUT = REPO / "selfplay" / "out" / "research"
SEALED = ("korea_gylee46k_rg",)
KOREA = ("korea_gylee20k_rg",)
BASIC = ("straight", "a150", "dive_low")
HELD_OUT = ("deck_bait", "boom_zoom", "evader", "turn_fighter")
G_LIMIT_MODES = ("penalty", "instant_loss")  # arena.config.GLimitMode

# column names of S (side L block, then side E block, then geometry, then the two intent columns).
# The first 45 are identical to selfplay/out/research/diag/trace.py; the last two are new.
SIDE_COLS = ["alt", "roll", "pitch", "yaw", "vn", "ve", "vd", "p", "q", "r", "vt", "g", "alpha", "ata", "t_att",
             "guard", "u_ail", "u_elev", "u_rud", "u_thr"]
COLS = (["t"] + [f"L_{c}" for c in SIDE_COLS] + [f"E_{c}" for c in SIDE_COLS] + ["d", "rel_n", "rel_e", "rel_d"]
        + ["L_thr_intent", "E_thr_intent"])


# ---------------------------------------------------------------- side specs
def parse_spec(spec: str) -> dict:
    """Spec string -> plain dict (picklable, goes into results.json)."""
    spec = spec.strip()
    if spec in SEALED:
        raise SystemExit(f"{spec} is the sealed final yardstick: refused")
    if spec in BASIC or spec in HELD_OUT:
        return {"spec": spec, "kind": "scripted", "label": spec, "name": spec,
                "group": "basic" if spec in BASIC else "holdout"}
    if spec in KOREA:
        return {"spec": spec, "kind": "korea", "label": spec, "name": spec, "group": "korea"}
    if "=" not in spec:
        raise SystemExit(f"unknown side spec {spec!r}: expected a scripted name, {KOREA[0]}, "
                         "label=path.npz[+guard] or factory=module:func[+guard]")
    label, rest = spec.split("=", 1)
    label = label.strip()
    guard = rest.endswith("+guard")
    if guard:
        rest = rest[: -len("+guard")]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", label):
        raise SystemExit(f"bad label {label!r} in spec {spec!r}")
    if label == "factory":
        mod, _, func = rest.rpartition(":")  # rpartition: a Windows drive letter in a file path keeps its colon
        if not mod or not func.isidentifier():
            raise SystemExit(f"factory spec needs module:func, got {rest!r}")
        return {"spec": spec, "kind": "factory", "label": f"factory:{func}", "module": mod, "func": func,
                "guard": guard}
    path = Path(rest)
    if not path.is_absolute():
        path = REPO / path
    if path.suffix != ".npz" or not path.is_file():
        raise SystemExit(f"snapshot must be an existing .npz: {path}")
    d = {"spec": spec, "kind": "snapshot", "label": label, "path": str(path.resolve()), "guard": guard}
    with np.load(path, allow_pickle=False) as z:  # action spec of the snapshot (read-only)
        d["nvec"] = [int(n) for n in z["nvec"]]
        d["throttle_levels"] = [float(x) for x in z["throttle_levels"]] if "throttle_levels" in z.files else None
    d["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return d


def _load_factory(side: dict):
    mod = side["module"]
    if mod.endswith(".py") or "/" in mod or "\\" in mod:
        p = Path(mod)
        if not p.is_absolute():
            p = REPO / p
        s = importlib.util.spec_from_file_location(f"diag6_factory_{p.stem}", p)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    else:
        m = importlib.import_module(mod)
    return getattr(m, side["func"])


def build_agent(side: dict, seed: int, task: dict):
    """Build one side's agent through the existing builders only."""
    from selfplay import gate
    from selfplay.guard import GuardConfig, GuardedAgent

    kind = side["kind"]
    if kind == "snapshot":
        guard = dataclasses.asdict(GuardConfig()) if side["guard"] else None
        return gate._policy_agent(side["path"], task, guard)
    if kind in ("scripted", "korea"):
        return gate._opponent({"opponent": {"name": side["name"], "group": side["group"]}, "seed": seed})
    agent = _load_factory(side)(seed)
    return GuardedAgent(agent, GuardConfig()) if side.get("guard") else agent


# ---------------------------------------------------------------- recording wrappers
class RecPolicy:
    """Delegating NumpyPolicy wrapper that records every decision (same as the old trace.py)."""

    def __init__(self, pol):
        self.pol = pol
        self.rows = []  # (feat[44], bins[4], maxp[4], ent[4])

    def logits(self, obs):
        return self.pol.logits(obs)

    def act(self, obs, deterministic=True, rng=None):
        lgs = self.pol.logits(obs)
        maxp, ent = [], []
        for lg in lgs:
            p = np.exp(lg - lg.max())
            p /= p.sum()
            maxp.append(float(p.max()))
            ent.append(float(-(p * np.log(p + 1e-12)).sum()))
        b = self.pol.act(obs, deterministic, rng)
        self.rows.append((np.asarray(obs, np.float32), np.asarray(b, np.int16), maxp, ent))
        return b


class Tap:
    """Remembers the last command of the wrapped agent. Put under a GuardedAgent it records the
    agent's own (pre-guard) command, i.e. the policy intent; on an unguarded agent it records the
    executed command. Everything else is delegated."""

    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def reset(self, side, init):
        self.inner.reset(side, init)

    def act(self, obs):
        c = self.inner.act(obs)
        self.last = np.array(c, dtype=np.float64)
        return c

    def __getattr__(self, name):  # only called for attributes Tap itself lacks
        return getattr(self.inner, name)


def instrument(agent):
    """-> (agent to run, tap, RecPolicy or None). Wraps a PolicyAgent's policy with RecPolicy and taps the
    command stream below the guard."""
    from selfplay.guard import GuardedAgent
    from selfplay.policy import PolicyAgent

    core = agent.inner if isinstance(agent, GuardedAgent) else agent
    rec = None
    if isinstance(core, PolicyAgent):
        rec = RecPolicy(core.policy)
        core.policy = rec
    if isinstance(agent, GuardedAgent):
        agent.inner = Tap(agent.inner)
        return agent, agent.inner, rec
    tap = Tap(agent)
    return tap, tap, rec


# ---------------------------------------------------------------- one traced round
def play_traced(task):
    from arena import geometry as geo
    from arena.config import ArenaConfig
    from arena.referee import Referee
    from arena.sim import DualSim
    from selfplay.env import make_init_infos

    try:
        cfg = ArenaConfig(round_seconds=task["round_seconds"], opening_preset="host_1008",
                          g_limit_mode=task.get("g_limit_mode", "penalty"))
        L = task["seat"]
        E = "b" if L == "a" else "a"
        run = {}
        tap = {}
        rec = {}
        run[L], tap[L], rec[L] = instrument(build_agent(task["L"], task["seed"], task))
        run[E], tap[E], rec[E] = instrument(build_agent(task["E"], task["seed"], task))
        agents = run

        sim = DualSim(cfg)
        plan_a, plan_b = sim.reset(seed=task["seed"])
        ref = Referee(cfg)
        info_a, info_b = make_init_infos(sim, cfg, plan_a, plan_b)
        agents["a"].reset(0, info_a)
        agents["b"].reset(1, info_b)

        S = []  # 10 Hz samples
        gticks = {L: 0, E: 0}
        min_alt = {"a": float("inf"), "b": float("inf")}
        tick, res = 0, None
        t0 = time.perf_counter()
        while res is None:
            obs = {s: sim.icd_obs(s) for s in ("a", "b")}
            g0 = {s: getattr(agents[s], "guard_ticks", 0) for s in ("a", "b")}
            act = {s: np.asarray(agents[s].act(obs[s]), dtype=np.float64) for s in ("a", "b")}
            for s in ("a", "b"):
                gticks[s] = getattr(agents[s], "guard_ticks", 0) - g0[s]
            if tick % 6 == 0:
                st = {s: sim.aircraft_state(s) for s in ("a", "b")}
                row = [ref.t]
                for s in (L, E):
                    o = obs[s]
                    ata = geo.track_angle_deg(st[s].psi_deg, st[s].theta_deg, st[s].pos_ned_m,
                                              st[E if s == L else L].pos_ned_m)
                    row += [o[2] * 0.3048, o[3], o[4], o[5], o[6] * 0.3048, o[7] * 0.3048, o[8] * 0.3048,
                            o[9], o[10], o[11], o[13] * 0.3048, o[14], o[18], ata, ref.attack_time_s(s),
                            float(gticks[s] > 0)]
                    row += list(act[s])
                d = float(np.linalg.norm(st[E].pos_ned_m - st[L].pos_ned_m))
                rel = st[E].pos_ned_m - st[L].pos_ned_m
                row += [d, rel[0], rel[1], rel[2]]
                row += [float(tap[L].last[3]), float(tap[E].last[3])]
                S.append(row)
            sim.step(act["a"], act["b"])
            tick += 1
            sa, sb = sim.aircraft_state("a"), sim.aircraft_state("b")
            min_alt["a"], min_alt["b"] = min(min_alt["a"], sa.alt_m), min(min_alt["b"], sb.alt_m)
            res = ref.step(sa, sb, cfg.dt)
        fin = {"a": sa, "b": sb}
        crash_l = res.reason == "crash" and fin[L].alt_m < cfg.crash_alt_m
        crash_e = res.reason == "crash" and fin[E].alt_m < cfg.crash_alt_m
        out = {
            "opponent": task["E"]["label"], "left": task["L"]["label"], "seat": L, "seed": task["seed"],
            "result": 1 if res.winner == L else (-1 if res.winner == E else 0), "reason": res.reason,
            "kill": res.reason == "kill" and res.winner == L, "killed": res.reason == "kill" and res.winner == E,
            "learner_crashed": bool(crash_l), "enemy_crashed": bool(crash_e), "collision": res.reason == "collision",
            "min_alt_learner_m": min_alt[L], "min_alt_enemy_m": min_alt[E], "length_s": res.round_time_s,
            "t_att_learner": res.scores[L].t_att_s, "t_att_enemy": res.scores[E].t_att_s,
            "s_learner": res.scores[L].s_total, "s_enemy": res.scores[E].s_total,
            "guard_s": getattr(agents[L], "guard_ticks", 0) / cfg.sim_hz,
            "guard_s_enemy": getattr(agents[E], "guard_ticks", 0) / cfg.sim_hz,
            "final_alt_l": fin[L].alt_m, "final_alt_e": fin[E].alt_m, "wall_s": time.perf_counter() - t0,
        }
        arrs = {"S": np.asarray(S, np.float64)}
        if rec[L] is not None and rec[L].rows:
            arrs.update(feat=np.stack([r[0] for r in rec[L].rows]), bins=np.stack([r[1] for r in rec[L].rows]),
                        maxp=np.asarray([r[2] for r in rec[L].rows], np.float32),
                        ent=np.asarray([r[3] for r in rec[L].rows], np.float32))
        if rec[E] is not None and rec[E].rows:
            arrs.update(opp_feat=np.stack([r[0] for r in rec[E].rows]), opp_bins=np.stack([r[1] for r in rec[E].rows]))
        np.savez_compressed(Path(task["run_dir"]) / f"{L}_{task['seed']}.npz", **arrs)
        return out
    except Exception:  # one bad round must not cost the other 399; main() reports and exits non-zero
        return {"error": traceback.format_exc(), "seat": task["seat"], "seed": task["seed"]}


# ---------------------------------------------------------------- seeds / output dir
def gate_seeds(n: int, start: int = 0):
    """SeedSequence(0).spawn(SEED_K)[start:start+n] as ints (first 50 == selfplay/gate.py and the old trace.py)."""
    if start < 0 or start + n > SEED_K:
        raise SystemExit(f"--seed-start + --n-seeds must be <= {SEED_K}")
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(SEED_ROOT).spawn(SEED_K)][start:start + n]


def prepare_run_dir(out_root: Path, run: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", run):
        raise SystemExit(f"bad run name {run!r} (letters, digits, . _ + - only)")
    root = out_root.resolve()
    if root == FORBIDDEN_OUT or FORBIDDEN_OUT in root.parents:
        raise SystemExit(f"refusing to write under {FORBIDDEN_OUT} (the old traces are read-only)")
    run_dir = root / run
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"run directory exists and is not empty, refusing to overwrite: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run name = output subdirectory")
    p.add_argument("--L", required=True, help="left side ('our' side in the metrics), see side specs")
    p.add_argument("--E", required=True, help="enemy side, see side specs")
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--seats", default="a,b", help="seat(s) the L side flies (each seed x seat is one round)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--round-seconds", type=float, default=300.0)
    p.add_argument("--out-root", default=str(DEFAULT_OUT))
    p.add_argument("--g-limit-mode", choices=G_LIMIT_MODES, default="penalty",
                   help="arena referee over-9G rule: penalty (default, scoring only) or instant_loss "
                        "(first tick with |g| > g_limit ends the round, reason 'g_limit', the side over the limit loses)")
    a = p.parse_args(argv)

    from selfplay.config import EnvConfig

    side_L, side_E = parse_spec(a.L), parse_spec(a.E)
    seeds = gate_seeds(a.n_seeds, a.seed_start)
    run_dir = prepare_run_dir(Path(a.out_root), a.run)
    env = EnvConfig()
    tasks = [{"L": side_L, "E": side_E, "seat": seat, "seed": sd, "round_seconds": a.round_seconds,
              "action_curve": env.action_curve, "proxy_cone_deg": env.proxy_cone_deg, "run_dir": str(run_dir)}
             for seat in a.seats.split(",") for sd in seeds]
    if a.g_limit_mode != "penalty":  # default tasks stay key-for-key identical to the pre-switch tool
        for t in tasks:
            t["g_limit_mode"] = a.g_limit_mode
    (run_dir / "run_args.json").write_text(json.dumps({"argv": sys.argv, "L": side_L, "E": side_E}, indent=1),
                                           encoding="utf-8", newline="\n")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(play_traced, tasks))
    wall = time.perf_counter() - t0
    errors = [r for r in rows if "error" in r]
    games = [r for r in rows if "error" not in r]
    name = f"{side_L['label']}__vs__{side_E['label']}"
    meta = {"tool": "selfplay/diag6/trace.py", "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "cols": COLS, "matchup": name, "run": a.run, "wall_s": wall, "opening": "host_1008",
            "round_seconds": a.round_seconds, "deterministic": True, "seed_root": SEED_ROOT, "seed_k": SEED_K,
            "seed_start": a.seed_start, "n_seeds": a.n_seeds, "seeds": seeds, "seats": a.seats.split(","),
            "sides": {"L": side_L, "E": side_E}, "errors": errors, "games": games}
    if a.g_limit_mode != "penalty":  # recorded only for a non-default mode (default results.json keeps its keys)
        meta["g_limit_mode"] = a.g_limit_mode
    (run_dir / "results.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    w = sum(r["result"] == 1 for r in games)
    l = sum(r["result"] == -1 for r in games)
    mode_tag = "" if a.g_limit_mode == "penalty" else f" [g_limit_mode={a.g_limit_mode}]"
    print(f"{name}: {len(games)} games, {len(errors)} errors, W-L {w}-{l}, wall {wall:.0f} s{mode_tag} -> {run_dir}")
    for e in errors[:3]:
        print(e["error"], file=sys.stderr)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
