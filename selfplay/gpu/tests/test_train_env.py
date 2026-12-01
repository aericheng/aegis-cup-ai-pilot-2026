"""6c-3: TrainEnv (selfplay/gpu/train_env.py) against the CPU training env SelfPlayEnv (exact, CPU, float64).

(a)+(b) test_replay_episodes: all 200 recorded CPU episodes -- straight / a150 / dive_low / argmax snapshot
    (sp-v5 50M) x 40 (selfplay/out/gpu/ref/env, 6c-2 B) and a *stochastic* snapshot (armN_s0 30M) x 40
    (selfplay/out/gpu/ref/env_train) -- in one batch of mixed opponents.  The episodes are packed into lanes
    (first-fit decreasing, <= 3000 decision steps per lane); a lane plays its episodes back to back, each
    later one starting after the in-step masked reset of the previous one (the next opening / opponent /
    seat / dive_low target are fixed with ``force_next``).  The learner's bins and the progress (pursuit
    anneal stage) come from the recording; the opponents are TrainEnv's own (scripted laws; snapshot
    inference -- argmax, or sampled with the recorded uniforms of numpy's Generator.choice).  Every decision
    step: the learner's 44 observations, reward, the nine parts, done, both aircraft's states, the snapshot
    opponent's bins (and its observation for the stochastic one); every episode end: the outcome dict.
    Everything bit for bit.
(c) test_sampling_*: the sampler against NumpyPolicy.act(deterministic=False, rng) with the same uniforms
    (exact and fast-CPU), and frequencies of 4e5 samples against softmax probabilities.
(d) test_draws_*: kind proportions vs OpponentMix, PFSP / latest_frac probabilities vs SelfPlayEnv's own
    functions under the same win statistics, empirical snapshot / seat / seed / dive-target frequencies.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_train_env.py -q -s
Writes selfplay/out/gpu/port/train_env_parts/tests.json.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.config import REWARD_PART_NAMES, OpponentMix, env_config_from_dict  # noqa: E402
from selfplay.gpu import ref_record_env as RR  # noqa: E402
from selfplay.gpu import ref_record_env_train as RT  # noqa: E402
from selfplay.gpu import train_env as TE  # noqa: E402
from selfplay.gpu.duel_batch import REASONS, aircraft_states  # noqa: E402
from selfplay.gpu.duel_env import OpeningPool  # noqa: E402
from selfplay.policy import NumpyPolicy  # noqa: E402

PARTS = REPO / "selfplay" / "out" / "gpu" / "port" / "train_env_parts"
POOL_REF = RT.DEFAULT_OUT / "pool_ref.npz"
RESULTS = {}
CODES = {"straight": TE.KIND_STRAIGHT, "a150": TE.KIND_A150, "dive_low": TE.KIND_DIVE, "snap": TE.KIND_SNAP,
         "snapstoch": TE.KIND_SNAP}
OUT_FLOAT = ("t_att_learner", "t_att_enemy", "s_learner", "s_enemy", "min_alt_learner_m", "min_alt_enemy_m",
             "guard_s_learner", "guard_s_enemy", "length_s", "init_dist_m", "terminal_reward", "return")


def _save():
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / "tests.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(RESULTS)
    p.write_text(json.dumps(old, indent=1), encoding="utf-8", newline="\n")


def env_cfg():
    return env_config_from_dict(json.loads(RR.CONFIG_JSON.read_text(encoding="utf-8"))["env"])


# ------------------------------------------------------------------ the CPU recordings, unified
def load_all():
    """Every recorded episode, with its per-step arrays concatenated into one table."""
    _, arrs, eps = RR.load_ref()
    _, sarr, seps = RT.load_ref()
    arrs = dict(arrs, snapstoch=sarr)
    eps = dict(eps, snapstoch=seps)
    cols = ("obs", "bins", "prog", "reward", "parts", "done")
    tab = {c: [] for c in cols + ("e_bins", "e_u", "e_obs", "st")}
    episodes, off, off1 = [], 0, 0
    for kind in ("straight", "a150", "dive_low", "snap", "snapstoch"):
        A = arrs[kind]
        n = A["obs"].shape[0]
        for c in cols:
            tab[c].append(A[c])
        tab["e_bins"].append(A["e_bins"].astype(np.int64) if "e_bins" in A else np.full((n, 4), -1, np.int64))
        tab["e_u"].append(A["e_u"] if "e_u" in A else np.full((n, 4), np.nan))
        tab["e_obs"].append(A["e_obs"] if "e_obs" in A else np.full((n, 44), np.nan, np.float32))
        tab["st"].append(A["st"])
        for i, e in enumerate(eps[kind]):
            episodes.append({"kind": kind, "i": i, "meta": e, "T": int(A["ep_T"][i]),
                             "start": off + int(A["ep_start"][i]), "start1": off1 + int(A["ep_start1"][i])})
        off += n
        off1 += A["st"].shape[0]
    tab = {c: np.concatenate(v) for c, v in tab.items()}
    return episodes, tab


def ref_pool(episodes) -> OpeningPool:
    seeds = sorted({e["meta"]["sim_seed"] for e in episodes})
    if POOL_REF.exists():
        pool = OpeningPool.load(POOL_REF)
        if list(pool.seeds) == seeds:
            return pool
    pool = OpeningPool.build(seeds, workers=1, meta={"kind": "ref", "rule": "row0_provider.build_row0(verify=True)"})
    pool.save(POOL_REF)
    return pool


def pack_lanes(episodes, cap: int = 3000):
    """First-fit decreasing: lists of episode indices, each lane <= cap decision steps."""
    order = sorted(range(len(episodes)), key=lambda i: -episodes[i]["T"])
    lanes, load = [], []
    for i in order:
        for li in range(len(lanes)):
            if load[li] + episodes[i]["T"] <= cap:
                lanes[li].append(i)
                load[li] += episodes[i]["T"]
                break
        else:
            lanes.append([i])
            load.append(episodes[i]["T"])
    # inside a lane: interleave kinds (shortest first) so that kinds follow each other
    for ln in lanes:
        ln.sort(key=lambda i: (episodes[i]["T"], episodes[i]["kind"]))
    return lanes


def _force(env, pool_pos, lane, ep):
    m = ep["meta"]
    env.force_next([lane], kind=CODES[ep["kind"]],
                   snap={"snap": 0, "snapstoch": 1}.get(ep["kind"], -1),
                   seed_i=pool_pos[m["sim_seed"]], seat=0 if m["learner_seat"] == "a" else 1,
                   dive_alt_m=m["init"].get("target_alt_m", float("nan")),
                   argmax=ep["kind"] != "snapstoch")


def _states_rows(env):
    """(G, 2, 10) referee-frame states, ref_record_env.ST_COLS order."""
    st = aircraft_states(env.ops, env.sim.observe(), env.G)
    G = env.G
    cols = [st["pos"][:, 0], st["pos"][:, 1], st["pos"][:, 2], st["vel"][:, 0], st["vel"][:, 1], st["vel"][:, 2],
            st["psi"], st["theta"], st["alt_m"], st["g"]]
    x = torch.stack(cols, 1)
    return torch.stack([x[:G], x[G:]], 1).numpy()


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind == "f" else (a == b)


def _out_check(out, g, ref, ep, pool) -> list:
    bad = []
    for k in OUT_FLOAT:
        if float(out[k][g]) != ref[k]:
            bad.append((k, float(out[k][g]), ref[k]))
    if int(out["result"][g]) != ref["result"]:
        bad.append(("result",))
    if REASONS[int(out["reason"][g])] != ref["reason"]:
        bad.append(("reason", REASONS[int(out["reason"][g])], ref["reason"]))
    for k in ("learner_crashed", "enemy_crashed"):
        if bool(out[k][g]) != ref[k]:
            bad.append((k,))
    if int(out["steps"][g]) != ref["steps"]:
        bad.append(("steps",))
    rp = out["rp"][g].numpy()
    for i, n in enumerate(REWARD_PART_NAMES):
        if rp[i] != ref["rp_" + n]:
            bad.append(("rp_" + n, rp[i], ref["rp_" + n]))
    if int(pool.seeds[int(out["seed_i"][g])]) != ref["sim_seed"]:
        bad.append(("sim_seed",))
    if "ab"[int(out["seat_L"][g])] != ref["learner_side"]:
        bad.append(("learner_side",))
    if int(out["opp_kind"][g]) != CODES[ep["kind"]] or bool(out["invalid"][g]):
        bad.append(("opp_kind/invalid",))
    return bad


# ------------------------------------------------------------------ (a) + (b)
def test_replay_episodes():
    episodes, tab = load_all()
    pool = ref_pool(episodes)
    pool_pos = {int(s): i for i, s in enumerate(pool.seeds)}
    lanes = pack_lanes(episodes)
    G = len(lanes)
    env = TE.TrainEnv(G, env_cfg(), pool, mode="exact", auto_rand=False)
    assert env.add_snapshot(RR.SNAP_OPP_NPZ) == 0 and env.add_snapshot(RT.SNAP_STOCH_NPZ) == 1
    ptr = np.zeros(G, dtype=np.int64)          # index into lanes[l]
    k = np.zeros(G, dtype=np.int64)            # step inside the lane's current episode
    for l in range(G):
        _force(env, pool_pos, l, episodes[lanes[l][0]])
    gen = torch.Generator().manual_seed(11)
    env.rand.copy_(torch.rand(env.rand.shape, generator=gen, dtype=torch.float64))
    obs = env.reset()
    for l in range(G):
        if len(lanes[l]) > 1:
            _force(env, pool_pos, l, episodes[lanes[l][1]])
    stats = {"steps": 0, "obs_rows": 0, "state_rows": 0, "e_bins_rows": 0, "e_obs_rows": 0, "episodes_done": 0,
             "after_reset": {}, "per_kind_steps": {}}
    bad = {"obs0": [], "obs": [], "reward": [], "parts": [], "done": [], "state": [], "e_bins": [], "e_obs": [],
           "outcome": [], "kind": []}
    first_bad = {}

    def note(field, l, e, kk, detail=None):
        bad[field].append((l, e, int(kk)))
        first_bad.setdefault(e, {"field": field, "step": int(kk), "detail": str(detail)[:300]})

    for l in range(G):
        e = lanes[l][0]
        if not np.array_equal(obs[l].numpy(), tab["obs"][episodes[e]["start"]]):
            note("obs0", l, e, 0)
    t0 = time.perf_counter()
    n_steps = 0
    while True:
        act = ptr < np.asarray([len(x) for x in lanes])
        if not act.any():
            break
        cur = np.asarray([lanes[l][ptr[l]] if act[l] else -1 for l in range(G)])
        j = np.asarray([episodes[cur[l]]["start"] + k[l] if act[l] else 0 for l in range(G)])
        bins = np.where(act[:, None], tab["bins"][j].astype(np.int64), 0)
        prog = np.where(act, tab["prog"][j], 0.0)
        env.set_progress(torch.as_tensor(prog))
        r = torch.rand(env.rand.shape, generator=gen, dtype=torch.float64)
        stoch = act & np.asarray([cur[l] >= 0 and episodes[cur[l]]["kind"] == "snapstoch" for l in range(G)])
        r[torch.as_tensor(stoch), 0:4] = torch.as_tensor(tab["e_u"][j[stoch]])
        env.rand.copy_(r)
        feat_E_before = env.feat_E.clone().numpy()
        obs, rew, done, info = env.step(torch.as_tensor(bins))
        n_steps += 1
        obs, rew, done = obs.numpy(), rew.numpy(), done.numpy()
        parts = info["parts"].numpy()
        snap_bins = env.snap_bins.numpy()
        st = _states_rows(env)
        for l in np.nonzero(act)[0]:
            e, kk, jj = cur[l], k[l], j[l]
            ep = episodes[e]
            stats["steps"] += 1
            stats["per_kind_steps"][ep["kind"]] = stats["per_kind_steps"].get(ep["kind"], 0) + 1
            if rew[l] != tab["reward"][jj]:
                note("reward", l, e, kk, (rew[l], tab["reward"][jj]))
            if not np.array_equal(parts[l], tab["parts"][jj]):
                note("parts", l, e, kk, parts[l] - tab["parts"][jj])
            if bool(done[l]) != bool(tab["done"][jj]):
                note("done", l, e, kk)
            if ep["kind"] in ("snap", "snapstoch"):
                stats["e_bins_rows"] += 1
                if not np.array_equal(snap_bins[l], tab["e_bins"][jj]):
                    note("e_bins", l, e, kk, (snap_bins[l], tab["e_bins"][jj]))
            if ep["kind"] == "snapstoch":
                stats["e_obs_rows"] += 1
                if not np.array_equal(feat_E_before[l], tab["e_obs"][jj]):
                    note("e_obs", l, e, kk)
            if not done[l]:
                stats["obs_rows"] += 1
                if not np.array_equal(obs[l], tab["obs"][jj + 1]):
                    d = np.nonzero(obs[l] != tab["obs"][jj + 1])[0]
                    note("obs", l, e, kk, (d, obs[l][d], tab["obs"][jj + 1][d]))
                stats["state_rows"] += 1
                if not np.array_equal(st[l], tab["st"][ep["start1"] + kk + 1]):
                    note("state", l, e, kk, st[l] - tab["st"][ep["start1"] + kk + 1])
                k[l] += 1
                continue
            # the episode ended in this step: outcome, then the lane's next episode (already reset)
            stats["episodes_done"] += 1
            ob = _out_check(info["out"], l, ep["meta"]["outcome"], ep, pool)
            if ob:
                note("outcome", l, e, kk, ob)
            if kk + 1 != ep["T"]:
                note("done", l, e, kk, "early")
            ptr[l] += 1
            k[l] = 0
            if ptr[l] < len(lanes[l]):
                e2 = lanes[l][ptr[l]]
                stats["after_reset"][episodes[e2]["kind"]] = stats["after_reset"].get(episodes[e2]["kind"], 0) + 1
                if not np.array_equal(obs[l], tab["obs"][episodes[e2]["start"]]):
                    note("obs0", l, e2, 0)
                if int(info["opp_kind"][l]) != CODES[episodes[e2]["kind"]]:
                    note("kind", l, e2, 0)
                if ptr[l] + 1 < len(lanes[l]):
                    _force(env, pool_pos, l, episodes[lanes[l][ptr[l] + 1]])
    wall = time.perf_counter() - t0
    per_kind = {}
    for e, ep in enumerate(episodes):
        d = per_kind.setdefault(ep["kind"], {"episodes": 0, "ok": 0, "stages": {}})
        d["episodes"] += 1
        d["ok"] += e not in first_bad
        d["stages"][ep["meta"]["stage"]] = d["stages"].get(ep["meta"]["stage"], 0) + 1
    RESULTS["replay"] = {
        "lanes": G, "episodes": len(episodes), "decision_steps_batch": n_steps, "wall_s": wall, **stats,
        "mismatch_counts": {f: len(v) for f, v in bad.items()}, "per_kind": per_kind,
        "first_bad": {str(e): v for e, v in list(first_bad.items())[:20]},
        "n_invalid_total": int(env.n_invalid_total),
        "lane_lengths": sorted(int(sum(episodes[i]["T"] for i in ln)) for ln in lanes)[-5:],
        "episodes_per_lane_max": max(len(x) for x in lanes)}
    _save()
    assert stats["episodes_done"] == len(episodes)
    assert not first_bad, list(first_bad.items())[:5]
    assert int(env.n_invalid_total) == 0


# ------------------------------------------------------------------ (c) sampling
def test_sampling_matches_numpy_choice():
    """Fixed uniforms: the batched sampler picks the bins NumpyPolicy.act(deterministic=False) picks."""
    _, arr, _ = RT.load_ref()
    pol = NumpyPolicy.load(RT.SNAP_STOCH_NPZ)
    sp5 = NumpyPolicy.load(RR.SNAP_OPP_NPZ)
    rows = np.random.default_rng(5).choice(arr["e_obs"].shape[0], size=20000, replace=False)
    obs = arr["e_obs"][rows]
    res = {}
    for name, p in (("armN_30M", pol), ("sp5_50M", sp5)):
        cpu, u = [], []
        for i in range(len(rows)):
            rng = np.random.default_rng(1000 + i)
            cpu.append(p.act(obs[i], deterministic=False, rng=rng))
            u.append(np.random.default_rng(1000 + i).random(4))
        cpu, u = np.asarray(cpu), np.asarray(u)
        # exact path (TrainEnv exact mode): NumpyPolicy.logits + sample_exact
        ex = np.asarray([[TE.sample_exact(lg, u[i, a]) for a, lg in enumerate(p.logits(obs[i]))]
                         for i in range(len(rows))])
        # fast path (torch, CPU): SnapshotPool tiles + sample_fast
        sp = TE.SnapshotPool(4, "cpu", torch.float64, "fast", 1.5, tile=128)
        sp.add(p)
        x = torch.as_tensor(obs)
        lg = sp.logits_fast(x, torch.zeros(len(rows), dtype=torch.long), torch.ones(len(rows), dtype=torch.bool))
        fa = TE.sample_fast(lg, torch.as_tensor(u), sp.nax.index_select(0, torch.zeros(len(rows), dtype=torch.long)))
        res[name] = {"rows": len(rows), "exact_mismatch": int((ex != cpu).any(1).sum()),
                     "fast_mismatch": int((fa.numpy() != cpu).any(1).sum()),
                     "nvec": p.nvec}
    RESULTS["sampling_vs_numpy_choice"] = res
    _save()
    assert all(v["exact_mismatch"] == 0 for v in res.values()), res
    assert all(v["fast_mismatch"] == 0 for v in res.values()), res


def test_sampling_frequencies():
    """4e5 samples on fixed logits (both throttle layouts): frequencies vs softmax, |f - p| <= 5 sigma."""
    _, arr, _ = RT.load_ref()
    pol = NumpyPolicy.load(RT.SNAP_STOCH_NPZ)
    sp = TE.SnapshotPool(4, "cpu", torch.float64, "fast", 1.5)
    sp.add(pol, name="armN_30M")
    sp.add(RR.SNAP_OPP_NPZ, name="sp5_50M")
    N = 400_000
    gen = torch.Generator().manual_seed(9)
    out = {}
    worst, chi2_tot, dof_tot, rare_all = 0.0, 0.0, 0, True
    for k, name in enumerate(sp.names):
        x = torch.as_tensor(arr["e_obs"][[123, 4567, 80000]])
        lg = sp.logits_dense(x, k)                                  # (3, 4, 21)
        for r in range(3):
            L = lg[r:r + 1].expand(N, 4, 21)
            u = torch.rand((N, 4), generator=gen, dtype=torch.float64)
            b = TE.sample_fast(L, u, sp.nax[k][None].expand(N, 4))
            for ax in range(4):
                n = int(sp.nax[k, ax])
                p = torch.softmax(lg[r, ax, :n], 0).numpy()
                f = np.bincount(b[:, ax].numpy(), minlength=n)[:n] / N
                big = N * p >= 10.0                       # normal approximation; rare bins: Poisson bound
                z = np.abs(f - p)[big] / np.sqrt(p * (1 - p) / N)[big]
                worst = max(worst, float(z.max()))
                lam = N * p[~big]
                rare_ok = bool((f[~big] * N <= lam + 5.0 * np.sqrt(lam) + 5.0).all())
                rare_all &= rare_ok
                chi2 = float(((f - p) ** 2 / p * N)[big].sum())
                dof = int(big.sum()) - 1
                chi2_tot += chi2
                dof_tot += max(dof, 0)
                out[f"{name}/row{r}/axis{ax}"] = {"bins": n, "max_abs_diff": float(np.abs(f - p).max()),
                                                  "max_z": float(z.max()), "chi2": chi2, "chi2_dof": dof,
                                                  "rare_bins": int((~big).sum()), "rare_ok": rare_ok}
    RESULTS["sampling_frequencies"] = {"N": N, "max_z": worst, "chi2_total": chi2_tot, "dof_total": dof_tot,
                                       "rare_bins_ok": rare_all, "cases": out}
    _save()
    assert worst < 5.0 and rare_all
    assert chi2_tot < dof_tot + 5.0 * np.sqrt(2.0 * dof_tot)


# ------------------------------------------------------------------ (d) opponent draws
def _draw_env(G=4096, mix=None, n_snaps=8, mode="exact", device="cpu"):
    from selfplay.gpu.duel_batch import OpeningTable  # noqa: F401
    episodes, _ = load_all()
    pool = ref_pool(episodes)
    cfg = env_cfg()
    if mix is not None:
        cfg = dataclasses.replace(cfg, opponents=mix)
    env = TE.TrainEnv(G, cfg, pool, mode=mode, device=device)
    for i in range(n_snaps):
        env.add_snapshot(NumpyPolicy.load(RT.SNAP_STOCH_NPZ), name=f"snap_{i:012d}")
    return env


def _cpu_env(cfg, names, stats):
    from selfplay.env import SelfPlayEnv
    cpu = SelfPlayEnv(cfg)
    cpu._pool_files = [Path(f"{n}.npz") for n in names]
    cpu._pfsp_stats = dict(stats)
    return cpu


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_draws_match_cpu_rules(mode):
    env = _draw_env(mode=mode)
    G = env.G
    rng = np.random.default_rng(3)
    stats = {f"snap_{i:012d}": (float(rng.integers(0, 50)), float(rng.integers(50, 120))) for i in range(7)}
    env.set_pfsp_stats(stats)
    cpu = _cpu_env(env.env_cfg, env.snaps.names, stats)
    p_cpu = cpu._pfsp_probs()
    p_gpu = env.pfsp_probs().cpu().numpy()[:len(env.snaps)]
    # kinds / snapshots / seats / seeds / dive targets over many draws
    gen = torch.Generator().manual_seed(21)
    n_rep = 100
    kinds = np.zeros(4)
    snaps = np.zeros(env.snaps.cap)
    seat1 = 0
    seed_hist = np.zeros(env.pool.S)
    dive = []
    fin = torch.ones(G, dtype=torch.bool)
    for _ in range(n_rep):
        r = torch.rand((G, TE.NR), generator=gen, dtype=torch.float64)
        d = env.draw(fin, r)
        kd = d["kind"].numpy()
        kinds += np.bincount(kd, minlength=4)
        sn = d["snap"].numpy()
        snaps += np.bincount(sn[sn >= 0], minlength=env.snaps.cap)
        seat1 += int(d["seat"].sum())
        seed_hist += np.bincount(d["seed_i"].numpy(), minlength=env.pool.S)
        dive.append(d["dive"].numpy()[kd == TE.KIND_DIVE])
    N = G * n_rep
    w = env.env_cfg.opponents.weights()
    p_kind = np.array([w["straight"], w["a150"], w["dive_low"], w["selfplay"]])
    f_kind = kinds / N
    z_kind = np.abs(f_kind - p_kind) / np.sqrt(p_kind * (1 - p_kind) / N)
    q = env.snapshot_probs().cpu().numpy()
    # CPU: P(snapshot k | selfplay) = latest_frac [k = newest] + (1 - latest_frac) PFSP_k   (env.py:152-157)
    lf = env.env_cfg.opponents.latest_frac
    q_cpu = (1 - lf) * p_cpu
    q_cpu[-1] += lf
    n_sp = snaps.sum()
    f_snap = snaps[:len(env.snaps)] / n_sp
    z_snap = np.abs(f_snap - q_cpu) / np.sqrt(q_cpu * (1 - q_cpu) / n_sp)
    dive = np.concatenate(dive)
    exp_seed = N / env.pool.S
    chi2_seed = float(((seed_hist - exp_seed) ** 2 / exp_seed).sum())
    res = {"N": N, "pfsp_probs_cpu": p_cpu.tolist(), "pfsp_probs_gpu": p_gpu.tolist(),
           "pfsp_max_abs_diff": float(np.abs(p_cpu - p_gpu).max()),
           "pfsp_bitwise": bool(np.array_equal(p_cpu, p_gpu)),
           "snapshot_probs_gpu": q[:len(env.snaps)].tolist(), "snapshot_probs_cpu_rule": q_cpu.tolist(),
           "snapshot_probs_max_abs_diff": float(np.abs(q[:len(env.snaps)] - q_cpu).max()),
           "kind_p": dict(zip(("straight", "a150", "dive_low", "selfplay"), p_kind.tolist())),
           "kind_freq": dict(zip(("straight", "a150", "dive_low", "selfplay"), f_kind.tolist())),
           "kind_max_z": float(z_kind.max()), "snap_freq": f_snap.tolist(), "snap_max_z": float(z_snap.max()),
           "seat_b_freq": seat1 / N, "seed_chi2": chi2_seed, "seed_dof": env.pool.S - 1,
           "dive_min": float(dive.min()), "dive_max": float(dive.max()), "dive_mean": float(dive.mean())}
    RESULTS[f"draws_{mode}"] = res
    _save()
    if mode == "exact":
        assert res["pfsp_bitwise"], res
    assert res["pfsp_max_abs_diff"] < 1e-15
    assert res["snapshot_probs_max_abs_diff"] < 1e-15
    assert res["kind_max_z"] < 5 and res["snap_max_z"] < 5
    assert abs(res["seat_b_freq"] - 0.5) < 5 * 0.5 / np.sqrt(N)
    dof = env.pool.S - 1
    assert chi2_seed < dof + 5 * np.sqrt(2 * dof)
    assert 150.0 <= res["dive_min"] and res["dive_max"] < 400.0 and abs(res["dive_mean"] - 275.0) < 2.0


def test_draws_special_cases():
    """pfsp_power 0 -> uniform history pick; empty pool -> 'selfplay' becomes a150 (env.py:149-150)."""
    mix = OpponentMix(selfplay=1.0, straight=0.0, a150=0.0, dive_low=0.0, latest_frac=0.25, pfsp_power=0.0)
    env = _draw_env(G=4096, mix=mix, n_snaps=5)
    gen = torch.Generator().manual_seed(4)
    fin = torch.ones(env.G, dtype=torch.bool)
    cnt = np.zeros(5)
    for _ in range(50):
        d = env.draw(fin, torch.rand((env.G, TE.NR), generator=gen, dtype=torch.float64))
        cnt += np.bincount(d["snap"].numpy(), minlength=5)
    f = cnt / cnt.sum()
    q = np.full(5, 0.75 / 5)
    q[-1] += 0.25
    z = np.abs(f - q) / np.sqrt(q * (1 - q) / cnt.sum())
    env0 = _draw_env(G=1024, mix=mix, n_snaps=0)
    d0 = env0.draw(torch.ones(1024, dtype=torch.bool), torch.rand((1024, TE.NR), generator=gen, dtype=torch.float64))
    RESULTS["draws_special"] = {"uniform_freq": f.tolist(), "expected": q.tolist(), "max_z": float(z.max()),
                                "empty_pool_kinds": np.bincount(d0["kind"].numpy(), minlength=4).tolist()}
    _save()
    assert z.max() < 5
    assert (d0["kind"].numpy() == TE.KIND_A150).all() and (d0["snap"].numpy() == -1).all()


def test_unsupported_kinds_raise():
    episodes, _ = load_all()
    pool = ref_pool(episodes)
    for k in ("korea", "ace", "frozen"):
        cfg = env_cfg()
        cfg = dataclasses.replace(cfg, opponents=dataclasses.replace(cfg.opponents, **{k: 0.1}))
        with pytest.raises(NotImplementedError):
            TE.TrainEnv(4, cfg, pool, mode="exact")
