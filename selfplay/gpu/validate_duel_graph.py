"""6c-2 (A): end-to-end throughput of the one-graph decision step, and the 2,200-round policy-level
equivalence check (PLAN section 4.4) of fast-CUDA-f64 against the CPU baseline.

    .venv/Scripts/python.exe -B selfplay/gpu/validate_duel_graph.py --part throughput [--tag x]
    .venv/Scripts/python.exe -B selfplay/gpu/validate_duel_graph.py --part equiv-gpu      # GPU side (2,200 rounds)
    .venv/Scripts/python.exe -B selfplay/gpu/validate_duel_graph.py --part equiv          # statistics (needs both)

Writes selfplay/out/gpu/port/duel_graph_parts/<part>.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from typing import Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from selfplay.gpu import validate_duel as V  # noqa: E402
from selfplay.gpu.duel_batch import REASONS, SideSpec  # noqa: E402
from selfplay.gpu.duel_env import POOL_DIR, DuelEnv, OpeningPool  # noqa: E402
from selfplay.gpu.f16_batch import F16Batch  # noqa: E402
from selfplay.gpu.policy_batch import PolicyBatch  # noqa: E402

PARTS = REPO / "selfplay" / "out" / "gpu" / "port" / "duel_graph_parts"
POOL_TRAIN = POOL_DIR / "pool_train_8192.npz"
POOL_GATE = POOL_DIR / "pool_gate_1100.npz"
CPU_RUNS = [REPO / "selfplay" / "out" / "gpu" / "ref" / "games" / V.RUN] + [
    REPO / "selfplay" / "out" / "gpu" / "ref" / "games_1800" / f"{V.RUN}__s{s}" for s in (200, 500, 800)]


def save_part(name: str, data: Dict) -> Path:
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{name}.json"
    p.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    return p


def gpu_snapshot() -> Dict:
    """Other processes on the GPU right now (nvidia-smi), to annotate the measurement."""
    def q(args):
        try:
            return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # pragma: no cover
            return f"nvidia-smi failed: {e}"
    apps = q(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    util = q(["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"])
    import os
    own = str(os.getpid())
    # WDDM lists every desktop app with a GPU context; only other python processes can be compute work
    others = [l for l in apps.splitlines() if "python" in l.lower() and not l.strip().startswith(own + ",")]
    return {"util_mem": util, "compute_apps_other_than_self": others}


def make_env(G, pool, auto_reset=True, policies=True, device="cuda"):
    sL, sE = SideSpec.from_npz(V.SNAP_L, guard=True), SideSpec.from_npz(V.SNAP_E, guard=True)
    return DuelEnv(G, pool, device=device, mode="fast", side_L=sL, side_E=sE,
                   policy_L=PolicyBatch(V.SNAP_L, device, mode="fast") if policies else None,
                   policy_E=PolicyBatch(V.SNAP_E, device, mode="fast") if policies else None,
                   auto_reset=auto_reset)


def _time_replays(fn, n) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


# ------------------------------------------------------------------ throughput
def part_throughput(sizes=(2048, 8192, 16384, 32768), steps: int = 300, warmup: int = 500,
                    breakdown: bool = True) -> Dict:
    pool = OpeningPool.load(POOL_TRAIN)
    rows = []
    for G in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        snap0 = gpu_snapshot()
        time.sleep(2.0)
        snap0["util_after_2s_idle"] = gpu_snapshot()["util_mem"]
        env = make_env(G, pool)
        env.reset()
        env.step()
        t0 = time.perf_counter()
        env.capture()
        cap_s = time.perf_counter() - t0
        for _ in range(warmup):
            env.step()
        fin0 = int(env.n_finished)
        sec = _time_replays(env.step, steps)
        fin = int(env.n_finished) - fin0
        mem = torch.cuda.max_memory_allocated() / 2 ** 20
        row = {"n_games": G, "aircraft": 2 * G, "steps": steps, "ms_per_decision_step": 1000 * sec,
               "game_decision_steps_per_s": G / sec, "aircraft_decision_steps_per_s": 2 * G / sec,
               "gpu_peak_mib": mem, "capture_s": cap_s, "rounds_finished_and_reset_during_timing": fin,
               "n_invalid_total": int(env.n_invalid_total), "gpu_before": snap0}
        if breakdown:
            # (1) the same step with both sides' bins from outside (no policy inference in the graph)
            env.capture(ext_L=True, ext_E=True)
            bL, bE = env.in_bins_L.clone(), env.in_bins_E.clone()
            ms_ext = 1000 * _time_replays(lambda: env.step(bL, bE), 100)
            # (2) physics only: 6 replays of the F16Batch one-step graph for 2G aircraft
            sim = F16Batch(2 * G, device="cuda", dtype=torch.float64, mode="fast")
            init, _ = pool.host_init(np.arange(G) % pool.P)
            sim.reset(init)
            cmd = torch.zeros((2 * G, 4), dtype=torch.float64, device="cuda")
            cmd[:, 3] = 0.5
            sim.step(cmd)
            sim.capture_graph()

            def six():
                for _ in range(6):
                    sim.step(cmd)
            ms_phys = 1000 * _time_replays(six, 100)
            # (3) policy inference only, both sides (one graph)
            pL, pE = env.pol["L"], env.pol["E"]
            fL, fE = env.feat_L.clone(), env.feat_E.clone()
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                pL.act(fL), pE.act(fE)
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                pL.act(fL), pE.act(fE)
            ms_pol = 1000 * _time_replays(g.replay, 100)
            row["breakdown_ms"] = {"full_step": 1000 * sec, "step_without_policy": ms_ext,
                                   "physics_6_ticks": ms_phys, "policy_both_sides": ms_pol,
                                   "duel_layers_reset_features_copyback": ms_ext - ms_phys,
                                   "policy_by_difference": 1000 * sec - ms_ext}
            del sim, g
        row["gpu_after"] = gpu_snapshot()
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if not k.startswith("gpu_")}), flush=True)
        del env
    return {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows,
            "rate_definition": "game x decision steps / s = n_games * steps / seconds (300 replays after warmup, "
                               "torch.cuda.synchronize around); aircraft x decision steps / s = 2x that"}


# ------------------------------------------------------------------ 2,200-round equivalence
def gpu_rounds(device="cuda", max_steps=3100) -> Dict:
    pool = OpeningPool.load(POOL_GATE)
    G = pool.P                                   # 2,200: slot j = (seed j % 1100, seat j // 1100)
    env = make_env(G, pool, auto_reset=False, device=device)
    env.reset(slots=np.arange(G))
    t0 = time.perf_counter()
    env.step()
    env.capture()
    n = 1
    while n < max_steps:
        env.step()
        n += 1
        if n % 100 == 0 and bool(env.done.all()):
            break
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    assert bool(env.done.all())
    res = {k: v.cpu().numpy() for k, v in env.results().items()}
    seeds = pool.seeds[np.arange(G) % pool.S]
    seats = (np.arange(G) // pool.S) % 2
    per = [{"seed": int(seeds[i]), "seat": "ab"[int(seats[i])], "result": int(res["result"][i]),
            "reason": REASONS[int(res["reason"][i])], "length_s": float(res["length_s"][i]),
            "t_att_learner": float(res["t_att_learner"][i]), "t_att_enemy": float(res["t_att_enemy"][i]),
            "s_learner": float(res["s_learner"][i]), "s_enemy": float(res["s_enemy"][i])} for i in range(G)]
    return {"device": torch.cuda.get_device_name(0), "mode": "fast", "dtype": "float64", "graph": True,
            "auto_reset": False, "n_games": G, "decision_steps": n, "wall_s": wall,
            "n_invalid": int((res["reason"] == REASONS.index("invalid")).sum()), "games": per}


def cpu_rounds() -> List[Dict]:
    games = []
    for d in CPU_RUNS:
        meta = json.loads((d / "results.json").read_text(encoding="utf-8"))
        assert not meta["errors"], d
        games += meta["games"]
    return games


def _stats(games: List[Dict]) -> Dict:
    r = np.asarray([g["result"] for g in games])
    reasons = {}
    for g in games:
        k = f"{g['reason']} {g['result']:+d}"
        reasons[k] = reasons.get(k, 0) + 1
    n = len(r)
    return {"n": n, "W": int((r == 1).sum()), "L": int((r == -1).sum()), "D": int((r == 0).sum()),
            "win_rate": float((r == 1).mean()), "mean_length_s": float(np.mean([g["length_s"] for g in games])),
            "mean_t_att_L": float(np.mean([g["t_att_learner"] for g in games])),
            "mean_t_att_E": float(np.mean([g["t_att_enemy"] for g in games])),
            "reasons": dict(sorted(reasons.items()))}


def part_equiv() -> Dict:
    gpu = json.loads((PARTS / "equiv_gpu.json").read_text(encoding="utf-8"))
    cpu = cpu_rounds()
    key = lambda g: (int(g["seed"]), g["seat"])
    cmap = {key(g): g for g in cpu}
    assert len(cmap) == len(cpu) == 2200, len(cpu)
    gg = gpu["games"]
    assert {key(g) for g in gg} == set(cmap)
    pairs = [(cmap[key(g)], g) for g in gg]
    c_st, g_st = _stats([p[0] for p in pairs]), _stats([p[1] for p in pairs])
    wc = np.asarray([p[0]["result"] == 1 for p in pairs], float)
    wg = np.asarray([p[1]["result"] == 1 for p in pairs], float)
    n = len(pairs)
    diff = float(wg.mean() - wc.mean())
    z = 1.6448536269514722                                    # one-sided 5 % (two one-sided tests at 5 %)
    d = wg - wc
    se_paired = float(d.std(ddof=1) / math.sqrt(n))
    se_indep = float(math.sqrt(wg.mean() * (1 - wg.mean()) / n + wc.mean() * (1 - wc.mean()) / n))
    same_res = sum(p[0]["result"] == p[1]["result"] for p in pairs)
    same_rr = sum(p[0]["result"] == p[1]["result"] and p[0]["reason"] == p[1]["reason"] for p in pairs)
    same_all = sum(p[0]["result"] == p[1]["result"] and p[0]["reason"] == p[1]["reason"]
                   and p[0]["length_s"] == p[1]["length_s"] for p in pairs)
    ci_p = [100 * (diff - z * se_paired), 100 * (diff + z * se_paired)]
    ci_i = [100 * (diff - z * se_indep), 100 * (diff + z * se_indep)]
    out = {"n": n, "cpu": c_st, "gpu": g_st, "win_rate_diff_pp": 100 * diff,
           "ci90_paired_pp": ci_p, "ci90_independent_pp": ci_i,
           "tost_5pp_paired_equivalent": bool(-5 < ci_p[0] and ci_p[1] < 5),
           "tost_5pp_independent_equivalent": bool(-5 < ci_i[0] and ci_i[1] < 5),
           "rule_abs_diff_lt_2.52pp": bool(abs(100 * diff) < 2.52),
           "loss_rate_diff_pp": 100 * float(np.mean([p[1]["result"] == -1 for p in pairs])
                                            - np.mean([p[0]["result"] == -1 for p in pairs])),
           "same_result": int(same_res), "same_result_and_reason": int(same_rr),
           "same_result_reason_length": int(same_all),
           "n_invalid_gpu": gpu["n_invalid"], "gpu_wall_s": gpu["wall_s"], "gpu_decision_steps": gpu["decision_steps"],
           "subsets": {}}
    base = set(json.loads((CPU_RUNS[0] / "results.json").read_text(encoding="utf-8"))["seeds"])
    for name, cond in (("first_400 (seed index 0-199)", lambda p: p[0]["seed"] in base),
                       ("new_1800 (seed index 200-1099)", lambda p: p[0]["seed"] not in base)):
        sub = [p for p in pairs if cond(p)]
        out["subsets"][name] = {"n": len(sub), "cpu_W": sum(p[0]["result"] == 1 for p in sub),
                                "gpu_W": sum(p[1]["result"] == 1 for p in sub),
                                "same_result_and_reason": sum(p[0]["result"] == p[1]["result"]
                                                              and p[0]["reason"] == p[1]["reason"] for p in sub)}
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["throughput", "equiv-gpu", "equiv"])
    p.add_argument("--sizes", default="2048,8192,16384,32768")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    if a.part == "throughput":
        r = part_throughput(tuple(int(x) for x in a.sizes.split(",")), steps=a.steps)
        print("->", save_part("throughput" + (f"__{a.tag}" if a.tag else ""), r))
    elif a.part == "equiv-gpu":
        r = gpu_rounds()
        print(json.dumps({k: v for k, v in r.items() if k != "games"}, indent=1))
        print("->", save_part("equiv_gpu", r))
    else:
        r = part_equiv()
        print(json.dumps(r, indent=1))
        print("->", save_part("equiv", r))


if __name__ == "__main__":
    main()
