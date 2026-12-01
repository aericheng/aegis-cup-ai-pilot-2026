"""6e-1: checks of the population opponents (fixed external snapshots) of train_env.py / train_gpu.py.

T1 test_off_equals_r0 (CUDA): selfplay/out/gpu/train6d2/configs/R0.json (no population keys), the C1 setting
   (16,384 games x T32, minibatch 65,536, 4 epochs), --desync-steps 3000, seed 0, 3 updates in a subprocess: every
   field of progress.jsonl except the wall-clock ones (samples, train/*, ep, counters) equal to the first 3 rows of
   the real 6d-2 run selfplay/out/gpu/train6d2/R0_s0/progress.jsonl.
T2 test_kind_proportions (CUDA): the Q1 weights (selfplay .28 / straight .14 / a150 .175 / dive_low .105 /
   population .30), 2 s rounds, >= 20,000 openings (the env's own reset counter by kind): every kind's share within
   3 standard deviations of its weight.
T3 test_population_pfsp (CUDA): population counts set by hand (p ~ 1, p ~ 0, unplayed, others); 100,000 member picks
   through TrainEnv.draw: every member's frequency within 3 sd of the formula, computed here with numpy.  The
   snapshot pool's PFSP counts and the population's do not move each other.
T4 test_member_weights (CUDA): rounds forced to member j (all 10, 3 games each): the env's logits (the
   SnapshotPool forward the step uses) equal a numpy forward written here from the raw npz arrays (tol 1e-5); the
   bins the env plays in its next step (argmax games and sampled games, with the step's own uniforms) equal the
   numpy ones; the slot's name is member j.
T5 + T7 test_frozen_and_counts (CUDA, in-process Trainer, Q1 config with 3 s rounds, a snapshot every update):
   20 updates; every population buffer of the pool (weights, biases, action head, masks, decode tables) bit-identical
   before / after, the npz sha256 equal to config.json's; the self-play pool grew without touching the extra slots.
   Every row: per_kind.population n / w = the sums over population_members; over the run the env's population
   counts = the sum of the rows' population rounds and the snapshot PFSP counts = the sum of the self-play rounds
   (population rounds never enter the snapshot pool's PFSP).
T6 test_resume_population (CUDA): population on, desync 100 still in progress at the resume point: 8 updates in one
   go vs 4 + --resume to 8: every row (train/*, ep, counters, population_cum) and every snapshot identical.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_population.py -q -s
Writes selfplay/out/gpu/train6e/tests_population.json.  Scratch: $PPO_TEST_TMP (default: the system temp dir).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from selfplay.actions import throttle_table  # noqa: E402
from selfplay.config import N_BINS  # noqa: E402
from selfplay.gpu import train_env as TE  # noqa: E402
from selfplay.gpu import train_gpu as TG  # noqa: E402
from selfplay.gpu.duel_env import OpeningPool  # noqa: E402
from selfplay.gpu.ppo import ActorCritic, to_numpy_policy  # noqa: E402
from selfplay.policy import NumpyPolicy  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
OUT = REPO / "selfplay" / "out" / "gpu" / "train6e"
R0 = REPO / "selfplay/out/gpu/train6d2/configs/R0.json"
R0_S0 = REPO / "selfplay/out/gpu/train6d2/R0_s0/progress.jsonl"
Q1 = REPO / "selfplay/out/gpu/train6e/configs/Q1.json"
WALL = {"wall_s", "session_samples_per_s", "update_samples_per_s", "rollout_s", "update_s", "time"}
RESULTS = {}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed")


def _save():
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "tests_population.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(RESULTS)
    p.write_text(json.dumps(old, indent=1, default=float), encoding="utf-8", newline="\n")


def _scratch() -> Path:
    return Path(tempfile.mkdtemp(prefix="pop_test_", dir=os.environ.get("PPO_TEST_TMP")))


def _train(args, timeout=1800):
    r = subprocess.run([PY, "-B", str(REPO / "selfplay/gpu/train_gpu.py")] + args, cwd=str(REPO),
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r


def _rows(run_dir: Path):
    return [json.loads(x) for x in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()]


def _same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _q1():
    cfg, w, members, _ = TG.load_env_config(Q1)
    return cfg, w, members


def _members(members):
    return [(TG.population_member_name(m), str(TG.resolve_member(m))) for m in members]


def _random_snapshot(cfg, seed=0) -> NumpyPolicy:
    torch.manual_seed(seed)
    thr = throttle_table(cfg.throttle_levels)
    nvec = [N_BINS] * 3 + [N_BINS if thr is None else len(thr)]
    return to_numpy_policy(ActorCritic(44, nvec, [256, 256]), thr)


def _env(G, cfg=None, seed=0, n_snaps=1):
    c, w, members = _q1()
    cfg = c if cfg is None else cfg
    pool = OpeningPool.load(TG.DEFAULT_POOL)
    env = TE.TrainEnv(G, cfg, pool, device="cuda", mode="fast", seed=seed, population=_members(members),
                      population_weight=w)
    for i in range(n_snaps):
        env.add_snapshot(_random_snapshot(cfg, i), name=f"snap_{i:012d}")
    return env, members


# ------------------------------------------------------------------ T1
@cuda
def test_off_equals_r0():
    tmp = _scratch()
    _train(["--run", "T1", "--out-root", str(tmp), "--seed", "0", "--total-samples", str(3 * 16384 * 32),
            "--n-games", "16384", "--n-steps", "32", "--batch-size", "65536", "--n-epochs", "4",
            "--snapshot-every", "6000000", "--save-every", "30000000", "--desync-steps", "3000",
            "--max-hours", "3.0", "--env-config", str(R0)])
    mine = _rows(tmp / "T1")
    ref = [json.loads(x) for x in R0_S0.read_text(encoding="utf-8").splitlines()[:3]]
    keys = [k for k in ref[0] if k not in WALL]
    eq = {i + 1: {k: _same(mine[i].get(k), ref[i][k]) for k in keys} for i in range(3)}
    extra = sorted(set(mine[0]) - set(ref[0]))
    cfg = json.loads((tmp / "T1" / "config.json").read_text(encoding="utf-8"))
    RESULTS["T1_off_equals_R0_s0"] = {"fields": keys, "equal": eq, "extra_fields": extra,
                                      "population_in_config": "population" in cfg,
                                      "policy_loss": [[mine[i]["train/policy_loss"], ref[i]["train/policy_loss"]]
                                                      for i in range(3)],
                                      "n_forced_total": [r["n_forced_total"] for r in mine]}
    _save()
    assert len(mine) == 3
    for i in range(3):
        assert all(eq[i + 1].values()), {k: v for k, v in eq[i + 1].items() if not v}
    assert extra == [] and "population" not in cfg
    assert "population" not in mine[0]["ep"]["per_kind"]


# ------------------------------------------------------------------ T2
@cuda
def test_kind_proportions():
    c, _, _ = _q1()
    cfg = dataclasses.replace(c, round_seconds=2.0)
    G = 4096
    env, _ = _env(G, cfg, seed=0)
    env.reset()
    n0 = torch.bincount(env.opp_kind, minlength=5).cpu().numpy()      # the full reset's draws
    bins = torch.zeros((G, 4), dtype=torch.long, device="cuda")
    env.step(bins)
    env.capture()
    for _ in range(120):
        env.step(bins)
    counts = n0 + env.n_reset_kind.cpu().numpy()     # n_reset_kind: every masked reset since reset()
    N = int(counts.sum())
    want = {TE.KIND_SNAP: 0.28, TE.KIND_STRAIGHT: 0.14, TE.KIND_A150: 0.175, TE.KIND_DIVE: 0.105, TE.KIND_POP: 0.30}
    rows = {}
    for k, p in want.items():
        sd = np.sqrt(p * (1 - p) / N)
        rows[TE.KIND_NAMES[k]] = {"n": int(counts[k]), "frac": counts[k] / N, "want": p, "z": (counts[k] / N - p) / sd}
    RESULTS["T2_kind_proportions"] = {"openings": N, "kinds": rows}
    _save()
    assert N >= 20000
    for r in rows.values():
        assert abs(r["z"]) <= 3.0, rows


# ------------------------------------------------------------------ T3
@cuda
def test_population_pfsp():
    G = 10000
    env, _ = _env(G, n_snaps=4)
    n = env.n_pop
    assert n == 10
    big = 1e9
    w = np.array([big, 0.0, 0.0, 3.0, 10.0, 1.0, 50.0, 0.0, 7.0, 2.0])     # learner wins
    g = np.array([big, big, 0.0, 4.0, 40.0, 9.0, 60.0, 2.0, 7.0, 30.0])    # games
    env.set_population_stats({nm: (w[i], g[i]) for i, nm in enumerate(env.pop_names)})
    snap_before = env.pfsp_probs().cpu().numpy().copy()
    # independent formula (numpy)
    p = (w + 1.0) / (g + 2.0)
    q = (1.0 - p) ** 2.0 + 1e-3          # pfsp_power of the Q1 config
    q = q / q.sum()
    assert env.pfsp_power == 2.0
    gen = torch.Generator(device="cuda")
    gen.manual_seed(123)
    picks = []
    fin = torch.ones(G, dtype=torch.bool, device="cuda")
    for _ in range(10):
        r = torch.rand((G, TE.NR), generator=gen, dtype=torch.float64, device="cuda")
        d = env.draw(fin, r)
        picks.append((d["pop_snap"] - env.snaps.n_main).cpu().numpy())
        # population rounds carry the member slot in "snap", self-play rounds a pool index
        k = d["kind"]
        assert bool(((d["snap"] >= env.snaps.n_main) == (k == TE.KIND_POP)).all())
    picks = np.concatenate(picks)
    N = picks.size
    freq = np.bincount(picks, minlength=n) / N
    z = (freq - q) / np.sqrt(q * (1 - q) / N)
    # the two count sets do not move each other
    env.set_pfsp_stats({nm: (float(i), 6.0) for i, nm in enumerate(env.snaps.names)})
    pop_after_snap_change = env.population_probs().cpu().numpy()
    env.set_population_stats({nm: (0.0, 0.0) for nm in env.pop_names})
    snap_after = env.pfsp_probs().cpu().numpy()
    env.set_pfsp_stats({})
    snap_after_reset = env.pfsp_probs().cpu().numpy()
    RESULTS["T3_population_pfsp"] = {"draws": int(N), "want": q.tolist(), "freq": freq.tolist(), "z": z.tolist(),
                                     "pop_probs_unchanged_by_snapshot_counts": bool(np.array_equal(
                                         pop_after_snap_change, q) or np.allclose(pop_after_snap_change, q,
                                                                                  rtol=0, atol=1e-15))}
    _save()
    assert N == 100000
    assert np.all(np.abs(z) <= 3.0), z
    assert np.allclose(pop_after_snap_change, q, rtol=0, atol=1e-15)
    assert np.array_equal(snap_after_reset, snap_before)        # population counts never touched the pool's
    assert not np.array_equal(snap_after, snap_before)          # (sanity: the pool's own counts do move it)


# ------------------------------------------------------------------ T4
def _np_logits(npz_path, x):
    """Independent forward from the raw npz arrays: tanh MLP, action head split by nvec."""
    z = np.load(npz_path, allow_pickle=False)
    nl = int(z["n_layers"])
    assert str(z["activation"]) == "tanh"
    h = x.astype(np.float64)
    for i in range(nl):
        h = np.tanh(h @ z[f"w{i}"].T + z[f"b{i}"])
    out = h @ z["act_w"].T + z["act_b"]
    nvec = [int(v) for v in z["nvec"]]
    return np.split(out, np.cumsum(nvec)[:-1], axis=-1), nvec


def _np_sample(lg, u):
    p = np.exp(lg - lg.max())
    p /= p.sum()
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    return int(np.sum(cdf <= u))


@cuda
def test_member_weights():
    G = 64
    env, members = _env(G, n_snaps=2)
    n = env.n_pop
    games = np.arange(3 * n)
    member = games % n
    argmax = (games // n) == 0          # first 10 games argmax, the others sampled
    env.force_next(games, kind=TE.KIND_POP, snap=member, argmax=argmax)
    env.reset()
    assert torch.equal(env.opp_kind[:3 * n].cpu(), torch.full((3 * n,), TE.KIND_POP))
    assert np.array_equal(env.snap[:3 * n].cpu().numpy(), env.snaps.n_main + member)
    x = env.feat_E.detach().cpu().numpy().copy()
    snap_c = env.snap.clamp(0, env.snaps.cap - 1)
    use = env._snap_like(env.opp_kind)
    lg_env = env.snaps.logits_fast(env.feat_E, snap_c, use).detach().cpu().numpy()
    bins = torch.zeros((G, 4), dtype=torch.long, device="cuda")
    env.step(bins)                      # eager step: plays the opponent bins from x
    played = env.snap_bins.cpu().numpy()
    u = env.rand[:, TE.R_U0:TE.R_U0 + 4].cpu().numpy()
    max_err, bins_ok, names_ok = 0.0, [], []
    for gi in games:
        j = int(member[gi])
        path = TG.resolve_member(members[j])
        names_ok.append(env.snaps.fixed_names[j] == TG.population_member_name(members[j]) == env.pop_names[j])
        lgs, nvec = _np_logits(path, x[gi])
        want_bins = []
        for ax in range(4):
            e = lg_env[gi, ax, :nvec[ax]]
            max_err = max(max_err, float(np.max(np.abs(e - lgs[ax]))))
            assert np.all(np.isneginf(lg_env[gi, ax, nvec[ax]:]))
            want_bins.append(int(np.argmax(lgs[ax])) if argmax[gi] else _np_sample(lgs[ax], float(u[gi, ax])))
        bins_ok.append(want_bins == played[gi].tolist())
    # cross-check: member j's logits differ from every other member's (no swapped slots would pass unnoticed)
    l0 = [np.concatenate(_np_logits(TG.resolve_member(m), x[0])[0]) for m in members]
    distinct = all(not np.allclose(l0[a], l0[b]) for a in range(n) for b in range(a + 1, n))
    RESULTS["T4_member_weights"] = {"games": int(games.size), "members": n, "max_abs_err": max_err,
                                    "bins_equal": int(sum(bins_ok)), "names_ok": all(names_ok),
                                    "members_distinct": distinct}
    _save()
    assert max_err <= 1e-5, max_err
    assert all(bins_ok), bins_ok
    assert all(names_ok) and distinct


# ------------------------------------------------------------------ T5 + T7
POP_BUFS = ("W", "b", "Wa", "ba", "valid", "nax", "sem", "srf")


def _pop_slots(env):
    sp = env.snaps
    sl = slice(sp.n_main, sp.cap)
    out = {}
    for name in POP_BUFS:
        v = getattr(sp, name)
        if isinstance(v, list):
            for i, t in enumerate(v):
                out[f"{name}{i}"] = t[sl].detach().cpu().clone()
        else:
            out[name] = v[sl].detach().cpu().clone()
    return out


@cuda
def test_frozen_and_counts():
    tmp = _scratch()
    cfg = json.loads(Q1.read_text(encoding="utf-8"))
    cfg["env"]["round_seconds"] = 3.0
    (tmp / "q1_3s.json").write_text(json.dumps(cfg), encoding="utf-8")
    G, T, n_upd = 1024, 16, 20
    args = TG.build_parser().parse_args([
        "--run", "t5", "--out-root", str(tmp), "--seed", "0", "--n-games", str(G), "--n-steps", str(T),
        "--batch-size", "4096", "--n-epochs", "1", "--total-samples", str(G * T * n_upd),
        "--snapshot-every", str(G * T), "--save-every", "1000000000", "--env-config", str(tmp / "q1_3s.json")])
    run_dir = tmp / "t5"
    run_dir.mkdir(parents=True)
    tr = TG.Trainer(args, run_dir, None)
    sha0 = {m["name"]: _sha(m["file"]) for m in tr.pop_members}
    before = _pop_slots(tr.env)
    pool0 = len(tr.env.snaps)
    assert tr.train() == "done"
    after = _pop_slots(tr.env)
    pool1 = len(tr.env.snaps)
    same = {k: bool(torch.equal(before[k], after[k])) for k in before}
    sha1 = {m["name"]: _sha(m["file"]) for m in tr.pop_members}
    rec = {m["name"]: m["sha256"] for m in tr.pop_members}
    rows = _rows(run_dir)
    # T7 per row: per_kind.population = the sum over members
    per_row = []
    for r in rows:
        pk = r["ep"]["per_kind"]["population"]
        pm = r["ep"]["population_members"]
        per_row.append((pk["n"], sum(v["n"] for v in pm.values()), pk["w"], sum(v["w"] for v in pm.values())))
    n_pop_rows = sum(r["ep"]["per_kind"]["population"]["n"] for r in rows)
    n_self_rows = sum(r["ep"]["per_kind"]["selfplay"]["n"] for r in rows)
    w_pop_rows = sum(r["ep"]["per_kind"]["population"]["w"] for r in rows)
    w_self_rows = sum(r["ep"]["per_kind"]["selfplay"]["w"] for r in rows)
    pop_n, pop_w = float(tr.env.pop_n.sum()), float(tr.env.pop_w.sum())
    snap_n, snap_w = float(tr.env.pfsp_n.sum()), float(tr.env.pfsp_w.sum())
    cum = rows[-1]["population_cum"]
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    member_rows = {nm: sum(r["ep"]["population_members"][nm]["n"] for r in rows) for nm in rec}
    RESULTS["T5_frozen"] = {"updates": len(rows), "pool_size_before_after": [pool0, pool1],
                            "buffers_identical": same, "sha_start_eq_end": sha0 == sha1, "sha_eq_config": sha0 == rec}
    RESULTS["T7_counts"] = {"per_row_pop_n_vs_member_sum_w_vs_member_sum": per_row,
                            "rows_pop_n": n_pop_rows, "env_pop_n": pop_n, "rows_pop_w": w_pop_rows, "env_pop_w": pop_w,
                            "rows_self_n": n_self_rows, "env_snap_pfsp_n": snap_n, "rows_self_w": w_self_rows,
                            "env_snap_pfsp_w": snap_w, "n_invalid_total": [r["n_invalid_total"] for r in rows],
                            "population_cum_last": cum, "member_rows": member_rows}
    _save()
    prec = tr.population_record()      # (config.json is written by main(); checked in T6)
    assert prec["weight"] == 0.3 and {m["name"]: m["sha256"] for m in prec["members"]} == sha0
    assert len(rows) == n_upd and pool1 == pool0 + n_upd and pool1 <= tr.env.snaps.n_main
    assert all(same.values()), same
    assert sha0 == sha1 == rec
    assert all(r["n_invalid_total"] == 0 for r in rows)
    assert n_pop_rows > 1000 and n_self_rows > 1000          # both kinds actually played
    for a, b, c, d in per_row:
        assert a == b and c == d
    assert pop_n == n_pop_rows and pop_w == w_pop_rows        # population counts = its rounds, nothing else
    assert snap_n == n_self_rows and snap_w == w_self_rows    # snapshot PFSP = self-play rounds only
    assert {nm: v["n"] for nm, v in cum.items()} == member_rows
    assert status["population_cum"] == cum


# ------------------------------------------------------------------ T6
@cuda
def test_resume_population():
    tmp = _scratch()
    cfg = json.loads(Q1.read_text(encoding="utf-8"))
    cfg["env"]["round_seconds"] = 3.0
    (tmp / "q1_3s.json").write_text(json.dumps(cfg), encoding="utf-8")
    common = ["--out-root", str(tmp), "--seed", "0", "--n-games", "2048", "--n-steps", "16", "--batch-size", "8192",
              "--n-epochs", "2", "--snapshot-every", "32768", "--save-every", "100000000",
              "--env-config", str(tmp / "q1_3s.json"), "--desync-steps", "100"]
    per_upd = 2048 * 16
    _train(["--run", "A", "--total-samples", str(8 * per_upd)] + common)
    _train(["--run", "B", "--total-samples", str(4 * per_upd)] + common)
    ck = torch.load(tmp / "B" / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
    _train(["--resume", str(tmp / "B"), "--total-samples", str(8 * per_upd)])
    ra, rb = _rows(tmp / "A"), _rows(tmp / "B")
    keys = [k for k in ra[0] if k not in WALL]
    eq = {i + 1: {k: _same(ra[i][k], rb[i][k]) for k in keys} for i in range(8)}
    pa = sorted(p.name for p in (tmp / "A" / "pool").glob("*.npz"))
    pb = sorted(p.name for p in (tmp / "B" / "pool").glob("*.npz"))
    same_snaps = pa == pb and all(_sha(tmp / "A" / "pool" / n) == _sha(tmp / "B" / "pool" / n) for n in pa)
    res = {"keys": keys, "equal_per_update": eq, "snapshots_identical": same_snaps, "pool": pa,
           "k_step_at_save": ck["desync"]["k_step"], "population_at_save": ck["population"]["stats"],
           "population_cum_A": ra[-1]["population_cum"], "population_cum_B": rb[-1]["population_cum"]}
    RESULTS["T6_resume"] = res
    _save()
    assert [r["n_updates"] for r in rb] == list(range(1, 9))
    for run in ("A", "B"):              # config.json: weight, members, sha256 of the npz files
        pc = json.loads((tmp / run / "config.json").read_text(encoding="utf-8"))["population"]
        assert pc["weight"] == 0.3 and [m["path"] for m in pc["members"]] == cfg["population"]
        assert all(m["sha256"] == _sha(TG.resolve_member(m["path"])) for m in pc["members"])
        assert [m["name"] for m in pc["members"]] == [TG.population_member_name(x) for x in cfg["population"]]
    assert "population_cum" in keys and ck["desync"]["k_step"] == 64
    assert sum(v[1] for v in ck["population"]["stats"].values()) > 0       # counts were non-zero at the save
    for i in range(8):
        assert all(eq[i + 1].values()), {k: v for k, v in eq[i + 1].items() if not v}
    assert same_snaps
