"""diag6e_gap: the training flow with a FROZEN learner (inference only, no training).

TrainEnv exactly as train_gpu.py builds it (same env config file, training opening pool, population members and
weight, mode fast, CUDA graph, auto reset, natural opponent draws, PFSP on the population's own counts); the
self-play pool holds only the frozen learner snapshot.  The learner samples its bins (Gumbel-max, as
ppo.ActorCritic.sample) from the final Q1_s8 snapshot.  Every round that ends is counted per opponent kind with the
trainer's own EpisodeStats; rounds that started at the full reset (first round of each lane) are counted apart
from rounds started by the masked in-run reset.

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/gpu_flow.py --tag flow_final --steps 6200 --G 4096
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from selfplay.gpu import train_env as TE  # noqa: E402
from selfplay.gpu.duel_env import OpeningPool  # noqa: E402
from selfplay.gpu.train_gpu import EpisodeStats, load_env_config, resolve_member, population_member_name  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "gpu"
LEARNER = REPO / "selfplay/out/gpu/train6e/Q1_s8/pool/snap_000300417024.npz"
ENV_CFG = REPO / "selfplay/out/gpu/train6e/configs/Q1.json"
POOL = REPO / "selfplay/out/gpu/duel/pool_train_32768.npz"
ALLOWED = {"R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--learner", default=str(LEARNER))
    p.add_argument("--steps", type=int, default=6200)
    p.add_argument("--G", type=int, default=4096)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--L", choices=("sample", "argmax"), default="sample")
    a = p.parse_args()
    dev = torch.device("cuda")
    env_cfg, w, members, _ = load_env_config(ENV_CFG)
    names = [population_member_name(m) for m in members]
    assert set(names) <= ALLOWED, names
    pool = OpeningPool.load(POOL)
    env = TE.TrainEnv(a.G, env_cfg, pool, device=dev, mode="fast", seed=a.seed, snapshot_capacity=64,
                      population=[(population_member_name(m), str(resolve_member(m))) for m in members],
                      population_weight=w)
    slot_L = env.add_snapshot(str(a.learner), name="learner")
    G = a.G
    stats = {"first": EpisodeStats(64, dev, pop_names=env.pop_names, pop_base=env.snaps.n_main),
             "later": EpisodeStats(64, dev, pop_names=env.pop_names, pop_base=env.snaps.n_main)}
    env.reset()
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 1)
    snapL = torch.full((G,), slot_L, dtype=torch.long, device=dev)
    useL = torch.ones(G, dtype=torch.bool, device=dev)
    t0 = time.perf_counter()
    for k in range(a.steps):
        with torch.no_grad():
            lg = env.snaps.logits_fast(env.feat_L, snapL, useL)          # (G, 4, 21), -inf outside nvec
            if a.L == "argmax":
                bins = lg.argmax(-1)
            else:
                u = torch.rand(lg.shape, generator=gen, device=dev, dtype=lg.dtype)
                g = -torch.log(-torch.log(u.clamp(min=1e-20, max=1.0 - 1e-7)))
                bins = (lg + g).argmax(-1)
        ep_before = env.ep_id.clone()          # the round that is being played in this step
        _, _, done, info = env.step(bins)
        if k == 0:
            env.capture()
        first = done & (ep_before < G)
        later = done & (ep_before >= G)
        stats["first"].add(first, info["out"], env.snaps.count)
        stats["later"].add(later, info["out"], env.snaps.count)
    wall = time.perf_counter() - t0
    res = {"tag": a.tag, "argv": sys.argv, "learner": a.learner, "steps": a.steps, "G": G, "seed": a.seed,
           "L": a.L, "wall_s": wall, "kind_names": env.kind_names, "kind_p": [float(x) for x in env.kind_p]}
    for nm, st in stats.items():
        s = st.summary()
        res[nm] = {"per_kind": s["per_kind"], "population_members": s.get("population_members"),
                   "episodes": s["episodes"], "low300_frac": s["low300_frac"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"tag": a.tag, "wall_s": round(wall), **{nm: {k: (v["n"], v["win_rate"], v["timeout_win"], v["low300"])
                                                                   for k, v in res[nm]["per_kind"].items()}
                                                              for nm in stats}}))


if __name__ == "__main__":
    main()
