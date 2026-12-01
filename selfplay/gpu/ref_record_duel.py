"""6c-1: CPU reference recorder for the batched duel (selfplay/gpu/duel_batch.py).

Replays exactly the rounds of ``selfplay/diag6/trace.py`` (same agents built through
``trace.build_agent`` / ``trace.instrument``, same 60 Hz loop, same seeds) and records the
extra per-tick quantities the layer tests need, which trace.py does not save:

  own10  (T+1, 2, 10)  seat a / seat b, ticks 0..T (state the agents see at tick k; row T = final):
                       lat-gc-deg, long-gc-deg, h-sl-ft, phi-deg, theta-deg, psi-deg,
                       v-north-fps, v-east-fps, v-down-fps, n-pilot-z-norm (raw JSBSim sign)
  dec_k  (D,)          decision ticks (0, 6, 12, ...)
  own20  (D, 2, 20)    arena.sim.OWN_ICD_PROPS of both seats at the decision ticks
  trk    (D, 2, 3)     PolicyAgent tracker (t, t_att_own, t_threat_enemy) used at the decision
  intent (D, 2, 4)     the policy command chosen at the decision (below the guard)
  feat/bins (D, 2, 44 / 4)  features (float32) and bins of both seats' policies
  guard  (T, 2) bool   guard took the stick at tick k;  gcmd (n_guard, 4) the guard commands in
                       (tick, seat) order of np.nonzero(guard)
  ref    (D+1, 15)     referee accumulators before the decision tick's step, last row = final
                       (REF_FIELDS)
  S                    the trace.py sample matrix rebuilt here (must equal trace's own S)

Every round is cross-checked against the trace.py output of the same run (S, bins, features,
results row): ``check`` in the returned row; a mismatch is reported, not hidden.

    .venv/Scripts/python.exe tools/safe_run.py --mem-gb 8 --job-mem-gb 30 --timeout 3000 --label 6c1-full -- \
      .venv/Scripts/python.exe -B selfplay/gpu/ref_record_duel.py \
      --trace-dir selfplay/out/gpu/ref/games/sp5_50M_guard__vs__armN_s0_50M_guard \
      --out selfplay/out/gpu/ref/games_full/sp5_50M_guard__vs__armN_s0_50M_guard --workers 12

Imports arena / selfplay code and changes none of it.  CPU only.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

OWN10 = ["position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft", "attitude/phi-deg",
         "attitude/theta-deg", "attitude/psi-deg", "velocities/v-north-fps", "velocities/v-east-fps",
         "velocities/v-down-fps", "accelerations/n-pilot-z-norm"]
REF_FIELDS = ["t", "t_att_a", "t_att_b", "t_g_a", "t_g_b", "sum_p_dt_a", "sum_p_dt_b", "sum_p_raw_a",
              "sum_p_raw_b", "attack_adv_a", "attack_adv_b", "position_adv_a", "position_adv_b",
              "max_g_a", "max_g_b"]
RESULT_KEYS = ["result", "reason", "kill", "killed", "learner_crashed", "enemy_crashed", "collision",
               "min_alt_learner_m", "min_alt_enemy_m", "length_s", "t_att_learner", "t_att_enemy",
               "s_learner", "s_enemy", "guard_s", "guard_s_enemy", "final_alt_l", "final_alt_e"]


def _ref_row(ref):
    return [ref.t, ref._t_att["a"], ref._t_att["b"], ref._t_g["a"], ref._t_g["b"], ref._sum_p_dt["a"],
            ref._sum_p_dt["b"], ref._sum_p_raw["a"], ref._sum_p_raw["b"], ref._attack_adv_sum["a"],
            ref._attack_adv_sum["b"], ref._position_adv_sum["a"], ref._position_adv_sum["b"],
            ref._max_g["a"], ref._max_g["b"]]


def play_full(task):
    """trace.play_traced, line for line, plus the extra recording."""
    from arena import geometry as geo
    from arena.config import ArenaConfig
    from arena.referee import Referee
    from arena.sim import OWN_ICD_PROPS, DualSim
    from selfplay.diag6 import trace as T
    from selfplay.env import make_init_infos

    try:
        cfg = ArenaConfig(round_seconds=task["round_seconds"], opening_preset="host_1008",
                          g_limit_mode=task.get("g_limit_mode", "penalty"))
        L = task["seat"]
        E = "b" if L == "a" else "a"
        run, tap, rec = {}, {}, {}
        run[L], tap[L], rec[L] = T.instrument(T.build_agent(task["L"], task["seed"], task))
        run[E], tap[E], rec[E] = T.instrument(T.build_agent(task["E"], task["seed"], task))
        agents = run
        core = {s: tap[s].inner for s in ("a", "b")}  # the PolicyAgent below the Tap

        sim = DualSim(cfg)
        plan_a, plan_b = sim.reset(seed=task["seed"])
        ref = Referee(cfg)
        info_a, info_b = make_init_infos(sim, cfg, plan_a, plan_b)
        agents["a"].reset(0, info_a)
        agents["b"].reset(1, info_b)

        fdm = {s: sim._fdm(s).fdm for s in ("a", "b")}
        own10, dec_k, own20, trk, intent, guard, gcmd, refrows = [], [], [], [], [], [], [], []
        hm_bad = 0
        S = []
        gticks = {L: 0, E: 0}
        min_alt = {"a": float("inf"), "b": float("inf")}
        tick, res = 0, None
        while res is None:
            own10.append([[fdm[s][p] for p in OWN10] for s in ("a", "b")])
            hm_bad += sum(fdm[s]["position/h-sl-meters"] != fdm[s]["position/h-sl-ft"] * 0.3048 for s in ("a", "b"))
            obs = {s: sim.icd_obs(s) for s in ("a", "b")}
            g0 = {s: getattr(agents[s], "guard_ticks", 0) for s in ("a", "b")}
            act = {s: np.asarray(agents[s].act(obs[s]), dtype=np.float64) for s in ("a", "b")}
            for s in ("a", "b"):
                gticks[s] = getattr(agents[s], "guard_ticks", 0) - g0[s]
            guard.append([gticks["a"] > 0, gticks["b"] > 0])
            for s in ("a", "b"):
                if gticks[s] > 0:
                    gcmd.append(act[s].copy())
            if tick % 6 == 0:
                dec_k.append(tick)
                own20.append([[fdm[s][p] for p in OWN_ICD_PROPS] for s in ("a", "b")])
                trk.append([[core[s].tracker.t, core[s].tracker.t_att_own, core[s].tracker.t_threat_enemy]
                            for s in ("a", "b")])
                intent.append([tap[s].last.copy() for s in ("a", "b")])
                refrows.append(_ref_row(ref))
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
        own10.append([[fdm[s][p] for p in OWN10] for s in ("a", "b")])
        refrows.append(_ref_row(ref))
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
            "final_alt_l": fin[L].alt_m, "final_alt_e": fin[E].alt_m,
            "n_ticks": tick, "hm_mismatch": int(hm_bad),
            "plan_a": [plan_a.lat_deg, plan_a.lon_deg, plan_a.alt_ft, plan_a.psi_deg, plan_a.speed_kts],
            "plan_b": [plan_b.lat_deg, plan_b.lon_deg, plan_b.alt_ft, plan_b.psi_deg, plan_b.speed_kts],
            "scores": {s: {"s_adv": res.scores[s].s_adv, "s_kill": res.scores[s].s_kill,
                           "s_total": res.scores[s].s_total} for s in ("a", "b")},
            "winner": res.winner,
        }
        # both policies' decisions, seat-ordered
        fb = {}
        for s in ("a", "b"):
            fb[s] = (np.stack([r[0] for r in rec[s].rows]), np.stack([r[1] for r in rec[s].rows]))
        arrs = {
            "own10": np.asarray(own10, np.float64), "dec_k": np.asarray(dec_k, np.int64),
            "own20": np.asarray(own20, np.float64), "trk": np.asarray(trk, np.float64),
            "intent": np.asarray(intent, np.float64), "guard": np.asarray(guard, bool),
            "gcmd": np.asarray(gcmd, np.float64).reshape(-1, 4), "ref": np.asarray(refrows, np.float64),
            "feat": np.stack([fb["a"][0], fb["b"][0]], 1), "bins": np.stack([fb["a"][1], fb["b"][1]], 1),
            "S": np.asarray(S, np.float64),
        }
        # cross-check against the trace.py output of the same round
        chk = {}
        tdir = Path(task["trace_dir"])
        z = np.load(tdir / f"{L}_{task['seed']}.npz")
        chk["S"] = bool(z["S"].shape == arrs["S"].shape and np.array_equal(z["S"], arrs["S"]))
        chk["bins"] = bool(np.array_equal(z["bins"], fb[L][1]) and np.array_equal(z["opp_bins"], fb[E][1]))
        chk["feat"] = bool(np.array_equal(z["feat"], fb[L][0]) and np.array_equal(z["opp_feat"], fb[E][0]))
        trow = task["trace_row"]
        chk["result"] = all(trow[k] == out[k] for k in RESULT_KEYS)
        out["check"] = chk
        np.savez_compressed(Path(task["out_dir"]) / f"{L}_{task['seed']}.npz", **arrs)
        return out
    except Exception:
        return {"error": traceback.format_exc(), "seat": task["seat"], "seed": task["seed"]}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace-dir", required=True, help="a selfplay/diag6/trace.py run directory")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="first N rounds only (smoke test)")
    a = p.parse_args(argv)
    tdir = Path(a.trace_dir)
    if not tdir.is_absolute():
        tdir = REPO / tdir
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((tdir / "results.json").read_text(encoding="utf-8"))
    run_args = json.loads((tdir / "run_args.json").read_text(encoding="utf-8"))
    from selfplay.config import EnvConfig
    env = EnvConfig()
    tasks = []
    for g in meta["games"]:
        tasks.append({"L": run_args["L"], "E": run_args["E"], "seat": g["seat"], "seed": g["seed"],
                      "round_seconds": meta["round_seconds"], "action_curve": env.action_curve,
                      "proxy_cone_deg": env.proxy_cone_deg, "out_dir": str(out), "trace_dir": str(tdir),
                      "trace_row": g})
    if a.limit:
        tasks = tasks[:a.limit]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(play_full, tasks))
    errors = [r for r in rows if "error" in r]
    games = [r for r in rows if "error" not in r]
    bad = [(r["seat"], r["seed"], r["check"]) for r in games if not all(r["check"].values())]
    res = {"tool": "selfplay/gpu/ref_record_duel.py", "trace_dir": str(tdir), "own10": OWN10,
           "ref_fields": REF_FIELDS, "wall_s": time.perf_counter() - t0, "errors": errors, "games": games,
           "n_check_fail": len(bad), "check_fail": bad[:20]}
    (out / "results_full.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(f"{len(games)} rounds, {len(errors)} errors, {len(bad)} cross-check failures, "
          f"hm_mismatch={sum(r['hm_mismatch'] for r in games)}, wall {res['wall_s']:.0f} s -> {out}")
    for e in errors[:3]:
        print(e["error"], file=sys.stderr)
    if errors or bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
