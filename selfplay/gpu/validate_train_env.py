"""6c-3: end-to-end throughput of TrainEnv (fast, CUDA, float64, one CUDA graph per decision step).

    .venv/Scripts/python.exe -B selfplay/gpu/validate_train_env.py --part throughput

Setting (BRIEF-6c3 point 5): auto reset, the P0-b arm-N opponent mix (selfplay 0.4 / a150 0.25 / dive_low 0.15 /
straight 0.2, latest_frac 0.5, PFSP power 2, stochastic snapshots), 8 snapshots of armN_s0's pool, the learner's
bins random from outside (a bank of 64 pre-drawn tensors on the GPU, cycled), the 32,768-seed training pool.
Per size: reset -> 1 eager step -> capture -> 500 warm-up steps (rounds end and are reset inside the timed window)
-> >= 300 timed decision steps between torch.cuda.synchronize().  Games x decision steps / s = G x steps / s.
GPU memory = torch.cuda.max_memory_allocated minus what was allocated before the env was built (pool, snapshot
pool, graph pools, the part-time graphs).

Part times: each piece of the step recorded as its own CUDA graph on the env's live state (state restored
afterwards) and replayed 50 x: physics (F16Batch.step x 6), scripted opponents (ScriptedBatch.act x 6), snapshot
inference + sampling, observations (both sides), reward, masked reset; "rest" = whole step - the pieces
(decoding, guard x 6, referee x 6, aircraft states x 6, threat proxy x 6, outcome, PFSP, copy-back).
Writes selfplay/out/gpu/port/train_env_parts/throughput.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from selfplay.config import env_config_from_dict  # noqa: E402
from selfplay.gpu import train_env as TE  # noqa: E402
from selfplay.gpu.duel_batch import aircraft_states  # noqa: E402
from selfplay.gpu.duel_env import POOL_DIR, OpeningPool, tree_copy_, tree_map  # noqa: E402
from selfplay.gpu.reward_batch import RewardState, states_from_duel  # noqa: E402

PARTS = REPO / "selfplay" / "out" / "gpu" / "port" / "train_env_parts"
CONFIG_JSON = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/config.json"
SNAP_DIR = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/pool"


def gpu_status() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi failed: {e}"


def time_graph(env, fn, n=50):
    """ms per call of fn recorded as a CUDA graph on the env's current state (state restored afterwards)."""
    saved = tree_map(lambda t: t.clone(), env._refs())
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / n
    tree_copy_(env._refs(), saved)
    del g
    return ms


def parts(env):
    G = env.G
    exe = torch.zeros((2 * G, 4), dtype=env.dtype, device=env.device)
    exe[:, 3] = 0.7
    live = torch.ones(G, dtype=torch.bool, device=env.device)

    def physics():
        for _ in range(6):
            env.sim.step(exe)

    icdE = env.icd().index_select(0, env.E_rows).clone()

    def scripted():
        for _ in range(6):
            env.opp.act(icdE, live)

    def snapshot():
        env.snap_bins = env._snapshot_bins()

    def observe():
        env.feat_L, env.feat_E = env._observe_train()

    def reward():
        st = states_from_duel(aircraft_states(env.ops, env.sim.observe(), G), G)
        acc = {"t_att": env.ref["t_att"], "t_g": env.ref["t_g"], "sum_p_dt": env.ref["sum_p_dt"]}
        rs = RewardState(env.rew_phi, env.rew_t_att0, env.rew_t_g0, env.rew_p0)
        r, p, ns = env.rwd.step(rs, st, acc, env.ticks * 0 + 6, live & False, env.reason, env.winner,
                                env.rb.scores()["s_total"], env.seat_L, env.progress)
        env.reward = r

    fin = torch.rand(G, generator=torch.Generator(device=env.device).manual_seed(1), device=env.device) < 0.01

    def reset():
        env._train_reset(fin)

    return {k: time_graph(env, f) for k, f in (("physics_6ticks", physics), ("scripted_6ticks", scripted),
                                               ("snapshot_inference", snapshot), ("observation", observe),
                                               ("reward", reward), ("masked_reset", reset))}


def run_size(G, cfg, pool, snaps, steps=300, warm=500, capacity=64, tile=128, do_parts=True):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mem0 = torch.cuda.memory_allocated()
    env = TE.TrainEnv(G, cfg, pool, device="cuda", mode="fast", seed=0, snapshot_capacity=capacity, tile=tile)
    for s in snaps:
        env.add_snapshot(s)
    env.reset()
    gen = torch.Generator(device="cuda").manual_seed(2)
    hi = torch.tensor([21, 21, 21, 3], device="cuda")
    bank = [(torch.rand((G, 4), device="cuda", generator=gen) * hi).long() for _ in range(64)]
    env.step(bank[0])
    t0 = time.perf_counter()
    env.capture()
    t_cap = time.perf_counter() - t0
    for i in range(warm):
        env.step(bank[i % 64])
    torch.cuda.synchronize()
    fin0, inv0 = int(env.n_finished), int(env.n_invalid_total)
    kind0 = env.n_reset_kind.clone()
    t0 = time.perf_counter()
    for i in range(steps):
        env.step(bank[i % 64])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    out = {"G": G, "steps": steps, "warmup": warm, "ms_per_step": 1000 * wall / steps,
           "games_x_steps_per_s": G * steps / wall, "aircraft_x_steps_per_s": 2 * G * steps / wall,
           "gpu_peak_MiB": (torch.cuda.max_memory_allocated() - mem0) / 2 ** 20,
           "gpu_allocated_before_MiB": mem0 / 2 ** 20, "capture_s": t_cap,
           "finished_in_window": int(env.n_finished) - fin0, "invalid_in_window": int(env.n_invalid_total) - inv0,
           "resets_by_kind_in_window": (env.n_reset_kind - kind0).tolist(), "snapshot_capacity": capacity,
           "tile": tile, "snapshots": len(env.snaps), "pfsp_games": float(env.pfsp_n.sum())}
    if do_parts:
        p = parts(env)
        p["rest"] = out["ms_per_step"] - sum(p.values())
        out["parts_ms"] = p
    del env
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["throughput"], default="throughput")
    ap.add_argument("--sizes", default="8192,16384,32768")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--extra", action="store_true", help="also: snapshot capacity 16 / 128 at 16,384 games")
    a = ap.parse_args(argv)
    cfg = env_config_from_dict(json.loads(CONFIG_JSON.read_text(encoding="utf-8"))["env"])
    mix = cfg.opponents
    assert (mix.selfplay, mix.a150, mix.dive_low, mix.straight) == (0.4, 0.25, 0.15, 0.2)
    pool = OpeningPool.load(POOL_DIR / "pool_train_32768.npz")
    snaps = sorted(SNAP_DIR.glob("*.npz"))[-8:]
    res = {"gpu_before": gpu_status(), "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "snapshots": [s.name for s in snaps], "pool": "pool_train_32768.npz", "runs": []}
    for G in [int(x) for x in a.sizes.split(",")]:
        r = run_size(G, cfg, pool, snaps, steps=a.steps, warm=a.warm)
        print(json.dumps(r), flush=True)
        res["runs"].append(r)
    if a.extra:
        for cap in (16, 128):
            r = run_size(16384, cfg, pool, snaps, steps=a.steps, warm=a.warm, capacity=cap, do_parts=False)
            print(json.dumps(r), flush=True)
            res["runs"].append(r)
    res["gpu_after"] = gpu_status()
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / "throughput.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
