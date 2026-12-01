"""diag6e_gap step 3 (GPU half): inference only, no training.

The final Q1_s8 snapshot (learner) against fixed population members inside the GPU training environment
(selfplay.gpu.train_env.TrainEnv, the class train_gpu.py trains in; built from the run's own env config file),
with every factor of the 2x2 (+ extras) switchable:

  --obs env|deploy      feature source of BOTH sides: "env" = what train_gpu.py trains on (TrainEnv default:
                        referee cone time, env threat proxy, referee clock); "deploy" = IcdTracker, what the CPU
                        PolicyAgent sees in selfplay/diag6/trace.py
  --L argmax|sample     learner action mode (training: sample; CPU eval: argmax)
  --E argmax|sample     opponent action mode (training: sample, snapshot_stochastic=true; CPU eval: argmax)
  --pool gate|train     openings: gate = pool_gate_1100.npz seeds 0..n-1 (= the CPU eval seeds, both seats);
                        train = pool_train_32768.npz, seed index and seat drawn uniformly (= training draw)

Only the first round of every game lane is recorded (the env auto-resets afterwards; those rounds are ignored).

usage (repo root):
  .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/gpu_duel.py --tag envS_S --obs env --L sample --E sample \
      --members R0_s0,R2_s0,R1_s1 --reps 4
writes selfplay/out/gpu/diag6e_gap/gpu/<tag>.json (+ per-game rows).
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
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from selfplay.gpu import train_env as TE  # noqa: E402
from selfplay.gpu.duel_batch import REASONS  # noqa: E402
from selfplay.gpu.duel_env import OpeningPool  # noqa: E402
from selfplay.gpu.train_gpu import load_env_config  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "gpu"
LEARNER = REPO / "selfplay/out/gpu/train6e/Q1_s8/pool/snap_000300417024.npz"
ENV_CFG = REPO / "selfplay/out/gpu/train6e/configs/Q1.json"
POOLS = {"gate": REPO / "selfplay/out/gpu/duel/pool_gate_1100.npz",
         "train": REPO / "selfplay/out/gpu/duel/pool_train_32768.npz"}
ALLOWED = ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]


def member_path(m):
    return REPO / "selfplay" / "out" / "gpu" / "train6d2" / m / "pool" / "snap_000300417024.npz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--obs", choices=("env", "deploy"), required=True)
    p.add_argument("--L", choices=("argmax", "sample"), required=True)
    p.add_argument("--E", choices=("argmax", "sample"), required=True)
    p.add_argument("--pool", choices=("gate", "train"), default="gate")
    p.add_argument("--members", default="R0_s0,R2_s0,R1_s1")
    p.add_argument("--learner", default=str(LEARNER))
    p.add_argument("--n-seeds", type=int, default=50)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--no-graph", action="store_true")
    a = p.parse_args()
    members = [m.strip() for m in a.members.split(",") if m.strip()]
    for m in members:
        if m not in ALLOWED:
            raise SystemExit(f"member {m} not allowed")
    dev = torch.device("cuda")
    env_cfg, _w, _mem, _raw = load_env_config(ENV_CFG)
    pool = OpeningPool.load(POOLS[a.pool])
    nm, ns = len(members), a.n_seeds
    G = nm * ns * 2 * a.reps
    gi = np.arange(G)
    member = gi % nm
    seed_k = (gi // nm) % ns
    seat = (gi // (nm * ns)) % 2
    rep = gi // (nm * ns * 2)
    rng = np.random.default_rng(a.seed)
    if a.pool == "gate":
        seed_i = seed_k
    else:  # training draw: seed index and seat uniform over the pool
        seed_i = rng.integers(0, pool.S, size=G)
        seat = rng.integers(0, 2, size=G)
    env = TE.TrainEnv(G, env_cfg, pool, device=dev, mode="fast", seed=a.seed, snapshot_capacity=2,
                      obs_source=a.obs, population=[(m, str(member_path(m))) for m in members],
                      population_weight=0.3)
    slot_L = env.add_snapshot(str(Path(a.learner)), name="learner")
    env.force_next(gi, kind=TE.KIND_POP, snap=member, seed_i=seed_i, seat=seat,
                   argmax=np.full(G, a.E == "argmax"))
    env.reset()
    assert torch.equal(env.opp_kind.cpu(), torch.full((G,), TE.KIND_POP))
    assert np.array_equal(env.seat_L.cpu().numpy(), seat)
    assert np.array_equal(env.seed_i.cpu().numpy(), seed_i)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 7)
    snapL = torch.full((G,), slot_L, dtype=torch.long, device=dev)
    useL = torch.ones(G, dtype=torch.bool, device=dev)
    naxL = env.snaps.nax.index_select(0, snapL)

    def learner_bins():
        with torch.no_grad():
            lg = env.snaps.logits_fast(env.feat_L, snapL, useL)
            if a.L == "argmax":
                return lg.argmax(-1)
            u = torch.rand((G, 4), generator=gen, device=dev, dtype=torch.float64)
            return TE.sample_fast(lg, u, naxL)

    rec = np.zeros(G, dtype=bool)
    rows = [None] * G
    keys = ["result", "reason", "s_learner", "s_enemy", "t_att_learner", "t_att_enemy", "learner_crashed",
            "enemy_crashed", "length_s", "guard_s_learner", "guard_s_enemy", "min_alt_learner_m", "min_alt_enemy_m",
            "seat_L", "seed_i", "opp_kind", "snap"]
    t0 = time.perf_counter()
    step = 0
    captured = False
    while not rec.all():
        _, _, done, info = env.step(learner_bins())
        step += 1
        if not captured and not a.no_graph:
            env.capture()
            captured = True
        d = done.cpu().numpy()
        new = d & ~rec
        if new.any():
            out = {k: info["out"][k].detach().cpu().numpy() for k in keys}
            for g in np.nonzero(new)[0]:
                r = {k: (v[g].item() if hasattr(v[g], "item") else v[g]) for k, v in out.items()}
                r["reason"] = REASONS[int(r["reason"])]
                r.update(member=members[member[g]], seed_k=int(seed_k[g]), rep=int(rep[g]), lane=int(g))
                assert r["seat_L"] == seat[g] and r["seed_i"] == seed_i[g], (r, seat[g], seed_i[g])
                rows[g] = r
            rec |= new
        if step > 3200:
            raise RuntimeError(f"{(~rec).sum()} games never ended")
    wall = time.perf_counter() - t0

    def kind(r):
        res = r["result"]
        if res == 1:
            return "timeout_win" if r["reason"] == "timeout" else "win_" + r["reason"]
        if res == -1:
            return "timeout_loss" if r["reason"] == "timeout" else "loss_" + r["reason"]
        return "draw_" + r["reason"]

    summ = {"n": G, "win": int(sum(r["result"] == 1 for r in rows)), "kinds": dict(Counter(kind(r) for r in rows))}
    summ["win_rate"] = summ["win"] / G
    summ["by_member"] = {}
    for m in members:
        rm = [r for r in rows if r["member"] == m]
        summ["by_member"][m] = {"n": len(rm), "win": sum(r["result"] == 1 for r in rm),
                                "win_rate": round(sum(r["result"] == 1 for r in rm) / max(1, len(rm)), 3),
                                "kinds": dict(Counter(kind(r) for r in rm))}
    tl = [r["s_enemy"] - r["s_learner"] for r in rows if kind(r) == "timeout_loss"]
    summ["timeout_loss_margin_median"] = float(np.median(tl)) if tl else None
    summ["low300_learner"] = int(sum(r["min_alt_learner_m"] < 300 for r in rows))
    summ["mean_guard_s_learner"] = float(np.mean([r["guard_s_learner"] for r in rows]))
    res = {"tag": a.tag, "argv": sys.argv, "obs": a.obs, "L": a.L, "E": a.E, "pool": a.pool, "members": members,
           "learner": str(a.learner), "n_seeds": ns, "reps": a.reps, "seed": a.seed, "G": G, "steps": step,
           "wall_s": wall, "graph": not a.no_graph, "summary": summ, "games": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=0, default=float), encoding="utf-8", newline="\n")
    print(json.dumps({"tag": a.tag, "G": G, "wall_s": round(wall, 1), "win_rate": round(summ["win_rate"], 3),
                      "kinds": summ["kinds"], "by_member": {m: v["win_rate"] for m, v in summ["by_member"].items()},
                      "tl_margin_med": summ["timeout_loss_margin_median"], "low300_L": summ["low300_learner"]}))


if __name__ == "__main__":
    main()
