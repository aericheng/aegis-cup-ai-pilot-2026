"""6d-2: checks of the round desynchronisation of selfplay/gpu/train_gpu.py (``--desync-steps``).

B1 test_desync_off_equals_6d1 (CUDA): ``--desync-steps 0`` with the C1 setting, seed 0, 3 updates: every ``train/*``
   field and ``samples`` equal to the first 3 rows of the 6d-1 run selfplay/out/gpu/train/C1_s0/progress.jsonl.
B2+B5 test_each_game_forced_once (CUDA, in process): 512 games, N = 200, 224 decision steps, 3 s rounds (so natural
   ends, timeouts every 30 steps, happen next to the forced ones).  An env.step wrapper
   records every step's done / invalid / reward / finished round's opponent kind (what the env itself reports, not
   the trainer's bookkeeping): every game ends exactly one invalid round, at step off[i] (offsets recomputed
   independently from the seed), reward 0 there; n_forced_total = 512, n_invalid_total = 0 in every row; the
   episode statistics hold exactly the non-forced rounds; PFSP counts exactly the valid finished self-play rounds
   (and the forced self-play rounds exist, i.e. they were left out).
B3 test_other_games_unaffected (CUDA graph): two separate TrainEnv instances, same seed, same externally fed
   learner actions; in run A force_end ends games 3 and 100 at step 5, run B is not touched.  At that step the
   other games' observation, reward and done are bit-identical between the two runs; the forced games end invalid
   with reward 0.  (All steps before are identical too.)
B4 test_resume_mid_desync (CUDA): run A 5 updates vs run B 3 updates + --resume to 5, with the desync still in
   progress at the resume point (decision step 48 < N = 60): every row (train/*, ep, samples, forced / invalid
   counters) and every snapshot identical.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_desync.py -q -s
Writes selfplay/out/gpu/train6d2/tests_desync.json.  Scratch: $PPO_TEST_TMP (default: the system temp dir).
"""
from __future__ import annotations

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
sys.path.insert(0, str(REPO))

from selfplay.actions import throttle_table  # noqa: E402
from selfplay.config import N_BINS, env_config_from_dict  # noqa: E402
from selfplay.gpu import train_gpu as TG  # noqa: E402
from selfplay.gpu.duel_env import OpeningPool  # noqa: E402
from selfplay.gpu.ppo import ActorCritic, to_numpy_policy  # noqa: E402
from selfplay.gpu.train_env import KIND_SNAP, TrainEnv  # noqa: E402
from selfplay.policy import NumpyPolicy  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
OUT = REPO / "selfplay" / "out" / "gpu" / "train6d2"
ARM_N = REPO / "selfplay/out/sp-v6-p0/p0b/armN_s0/config.json"
C1_S0 = REPO / "selfplay/out/gpu/train/C1_s0/progress.jsonl"
RESULTS = {}
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA needed")


def _save():
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "tests_desync.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(RESULTS)
    p.write_text(json.dumps(old, indent=1, default=float), encoding="utf-8", newline="\n")


def _scratch() -> Path:
    return Path(tempfile.mkdtemp(prefix="desync_test_", dir=os.environ.get("PPO_TEST_TMP")))


def _train(args, timeout=1800):
    r = subprocess.run([PY, "-B", str(REPO / "selfplay/gpu/train_gpu.py")] + args, cwd=str(REPO),
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r


def _rows(run_dir: Path):
    return [json.loads(x) for x in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()]


def _same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))


# ------------------------------------------------------------------ B1
@cuda
def test_desync_off_equals_6d1():
    tmp = _scratch()
    _train(["--run", "B1", "--out-root", str(tmp), "--seed", "0", "--total-samples", str(3 * 16384 * 32),
            "--n-games", "16384", "--n-steps", "32", "--batch-size", "65536", "--n-epochs", "4",
            "--snapshot-every", "6000000", "--save-every", "30000000", "--desync-steps", "0"])
    mine = _rows(tmp / "B1")
    ref = [json.loads(x) for x in C1_S0.read_text(encoding="utf-8").splitlines()[:3]]
    keys = sorted(k for k in ref[0] if k.startswith("train/")) + ["samples"]
    eq = {i + 1: {k: _same(mine[i][k], ref[i][k]) for k in keys} for i in range(3)}
    ep_eq = {i + 1: mine[i]["ep"] == ref[i]["ep"] for i in range(3)}
    RESULTS["B1_off_equals_6d1"] = {"fields": keys, "equal": eq, "ep_equal_too": ep_eq,
                                    "n_invalid_total": [r["n_invalid_total"] for r in mine],
                                    "n_forced_total": [r["n_forced_total"] for r in mine],
                                    "policy_loss": [[mine[i]["train/policy_loss"], ref[i]["train/policy_loss"]]
                                                    for i in range(3)]}
    _save()
    assert len(mine) == 3
    for i in range(3):
        assert all(eq[i + 1].values()), eq[i + 1]
    assert all(r["n_forced_total"] == 0 for r in mine)


# ------------------------------------------------------------------ B2 + B5
@cuda
def test_each_game_forced_once():
    tmp = _scratch()
    G, T, N, n_upd, seed = 512, 16, 200, 14, 3
    cfg = json.loads(ARM_N.read_text(encoding="utf-8"))
    cfg["env"]["round_seconds"] = 3.0       # natural ends (timeouts every 30 steps) next to the forced ones
    (tmp / "env3s.json").write_text(json.dumps(cfg), encoding="utf-8")
    args = TG.build_parser().parse_args([
        "--run", "b2", "--out-root", str(tmp), "--seed", str(seed), "--n-games", str(G), "--n-steps", str(T),
        "--batch-size", "2048", "--n-epochs", "1", "--total-samples", str(G * T * n_upd), "--desync-steps", str(N),
        "--snapshot-every", "16384", "--save-every", "1000000000", "--env-config", str(tmp / "env3s.json")])
    run_dir = tmp / "b2"
    run_dir.mkdir(parents=True)
    tr = TG.Trainer(args, run_dir, None)
    rec = []
    inner = tr.env.step

    def step(bins):
        out = inner(bins)
        _, rew, done, info = out
        rec.append({"done": done.cpu().numpy().copy(), "inv": info["invalid"].cpu().numpy().copy(),
                    "rew": rew.cpu().numpy().copy(), "kind": info["out"]["opp_kind"].cpu().numpy().copy()})
        return out
    tr.env.step = step
    assert tr.train() == "done"
    off = TG.desync_offsets(seed, G, N)                       # recomputed, not taken from the trainer
    assert np.array_equal(off, np.load(run_dir / "desync_offsets.npy"))
    assert np.array_equal(off, tr.desync_off.cpu().numpy())
    D = np.stack([r["done"] for r in rec])                    # (steps, G)
    I = np.stack([r["inv"] for r in rec]) & D
    R = np.stack([r["rew"] for r in rec])
    K = np.stack([r["kind"] for r in rec])
    n_inv_per_game = I.sum(0)
    step_of_inv = I.argmax(0)
    rows = _rows(run_dir)
    pfsp_n = float(tr.env.pfsp_n.sum().item())
    valid_snap_ends = int((D & ~I & (K == KIND_SNAP)).sum())
    forced_snap_ends = int((I & (K == KIND_SNAP)).sum())
    ep_total = sum(r["ep"]["episodes"] for r in rows)
    per_kind_total = sum(v["n"] for r in rows for v in r["ep"]["per_kind"].values())
    res = {"steps": len(rec), "G": G, "N": N,
           "games_with_exactly_one_invalid_end": int((n_inv_per_game == 1).sum()),
           "invalid_step_equals_offset": int((step_of_inv == off).sum()),
           "invalid_ends_at_or_after_N": int(I[N:].sum()),
           "max_abs_reward_of_forced_games": float(np.abs(R[I]).max()),
           "n_forced_total_rows": [r["n_forced_total"] for r in rows],
           "n_invalid_total_rows": [r["n_invalid_total"] for r in rows],
           "ep_invalid_rows": [r["ep"]["invalid"] for r in rows],
           "all_ends_seen": int(D.sum()), "ep_episodes_total": ep_total, "ep_per_kind_total": per_kind_total,
           "pfsp_n_total": pfsp_n, "valid_selfplay_ends_seen": valid_snap_ends,
           "forced_selfplay_ends_seen": forced_snap_ends,
           "n_samples_used": [r["train/n_samples_used"] for r in rows]}
    RESULTS["B2_B5_forced_once_and_counts"] = res
    _save()
    # B2
    assert len(rec) == n_upd * T and len(rec) > N
    assert res["games_with_exactly_one_invalid_end"] == G
    assert res["invalid_step_equals_offset"] == G
    assert res["invalid_ends_at_or_after_N"] == 0
    assert res["max_abs_reward_of_forced_games"] == 0.0
    # B5
    assert rows[-1]["n_forced_total"] == G
    assert all(x == 0 for x in res["n_invalid_total_rows"]) and all(x == 0 for x in res["ep_invalid_rows"])
    assert ep_total == D.sum() - G and per_kind_total == ep_total and ep_total > G
    assert pfsp_n == valid_snap_ends and valid_snap_ends > 0 and forced_snap_ends > 0
    assert sum(r["n_forced_update"] for r in rows) == G


# ------------------------------------------------------------------ B3
def _make_env(G, seed, cfg, pool, thr, nvec):
    torch.manual_seed(0)
    m = ActorCritic(44, nvec, [256, 256])
    env = TrainEnv(G, cfg, pool, device="cuda", mode="fast", seed=seed, snapshot_capacity=8)
    env.add_snapshot(to_numpy_policy(m, thr))
    env.reset()
    return env


@cuda
def test_other_games_unaffected():
    # 3 s rounds: every round of the first batch times out in step 29, so the second forcing point is a step in
    # which all the other games end and are reset too (the forced games' resets must not shift theirs)
    G, n_steps = 256, 34
    force = {5: [3, 100], 29: [7, 200]}       # step -> games forced in run A (mid-round / at a mass timeout)
    cfgd = json.loads(ARM_N.read_text(encoding="utf-8"))["env"]
    cfgd["round_seconds"] = 3.0
    cfg = env_config_from_dict(cfgd)
    pool = OpeningPool.load(TG.DEFAULT_POOL)
    thr = throttle_table(cfg.throttle_levels)
    nvec = [N_BINS] * 3 + [len(thr)]
    rng = np.random.default_rng(11)
    acts = [torch.as_tensor(np.stack([rng.integers(0, n, size=G) for n in nvec], 1), device="cuda")
            for _ in range(n_steps)]
    runs = {}
    for name in ("A", "B"):          # two separate executions; only A is forced
        env = _make_env(G, 7, cfg, pool, thr, nvec)
        steps = []
        for k in range(n_steps):
            if name == "A" and k in force:
                mask = torch.zeros(G, dtype=torch.bool, device="cuda")
                mask[force[k]] = True
                TG.force_end(env, mask)
            obs, rew, done, info = env.step(acts[k])
            if k == 0:
                env.capture()
            steps.append({"obs": obs.clone(), "rew": rew.clone(), "done": done.clone(),
                          "inv": info["invalid"].clone()})
        assert (True, False) in env._graphs        # steps 1.. were graph replays
        runs[name] = steps
    A, B = runs["A"], runs["B"]
    k_first = min(force)
    before = all(torch.equal(A[k][f], B[k][f]) for k in range(k_first) for f in ("obs", "rew", "done"))
    res = {"identical_before_first_forcing": before, "points": {}}
    touched = torch.zeros(G, dtype=torch.bool, device="cuda")
    ok = before
    for k in range(k_first, n_steps):
        j = force.get(k, [])
        touched[j] = True
        other = ~touched                        # games never forced so far
        same = {f: bool(torch.equal(A[k][f][other], B[k][f][other])) for f in ("obs", "rew", "done", "inv")}
        if k in force:
            pt = {"others_identical": same, "n_other_games": int(other.sum()),
                  "other_games_ending_here": int(A[k]["done"][other].sum()),
                  "forced_done": A[k]["done"][j].tolist(), "forced_invalid": A[k]["inv"][j].tolist(),
                  "forced_reward": A[k]["rew"][j].tolist(), "control_done": B[k]["done"][j].tolist(),
                  "control_invalid": B[k]["inv"][j].tolist()}
            res["points"][k] = pt
            ok = ok and all(same.values()) and all(pt["forced_done"]) and all(pt["forced_invalid"]) \
                and pt["forced_reward"] == [0.0] * len(j) and not any(pt["control_invalid"])
        else:
            res.setdefault("others_identical_other_steps (info)", []).append(all(same.values()))
    RESULTS["B3_other_games_unaffected"] = res
    _save()
    assert before
    assert res["points"][29]["other_games_ending_here"] == res["points"][29]["n_other_games"]
    assert ok, res["points"]


# ------------------------------------------------------------------ B4
@cuda
def test_resume_mid_desync():
    tmp = _scratch()
    cfg = json.loads(ARM_N.read_text(encoding="utf-8"))
    cfg["env"]["round_seconds"] = 3.0       # rounds end inside the test (as test_ppo's resume test)
    (tmp / "env3s.json").write_text(json.dumps(cfg), encoding="utf-8")
    common = ["--out-root", str(tmp), "--seed", "5", "--n-games", "512", "--n-steps", "16", "--batch-size", "2048",
              "--n-epochs", "2", "--snapshot-every", "4096", "--save-every", "100000000",
              "--env-config", str(tmp / "env3s.json"), "--desync-steps", "60"]
    per_upd = 512 * 16
    _train(["--run", "A", "--total-samples", str(5 * per_upd)] + common)
    _train(["--run", "B", "--total-samples", str(3 * per_upd)] + common)
    ck = torch.load(tmp / "B" / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
    k_at_save, forced_at_save = ck["desync"]["k_step"], ck["desync"]["n_forced_total"]
    _train(["--resume", str(tmp / "B"), "--total-samples", str(5 * per_upd)])
    ra, rb = _rows(tmp / "A"), _rows(tmp / "B")
    keys = [k for k in ra[0] if k.startswith("train/")] + ["samples", "ep", "n_forced_total", "n_forced_update",
                                                           "n_invalid_total", "n_ended_update", "desync_k"]
    eq = {i + 1: {k: _same(ra[i][k], rb[i][k]) for k in keys} for i in range(5)}
    pa = sorted(p.name for p in (tmp / "A" / "pool").glob("*.npz"))
    pb = sorted(p.name for p in (tmp / "B" / "pool").glob("*.npz"))
    same_snaps = pa == pb and all(NumpyPolicy.load(tmp / "A" / "pool" / n).act_w.tobytes()
                                  == NumpyPolicy.load(tmp / "B" / "pool" / n).act_w.tobytes() for n in pa)
    res = {"k_step_at_save": k_at_save, "n_forced_at_save": forced_at_save, "equal_per_update": eq,
           "snapshots_identical": same_snaps, "n_forced_total_A": [r["n_forced_total"] for r in ra],
           "n_forced_update_A": [r["n_forced_update"] for r in ra], "pool_A": pa}
    RESULTS["B4_resume_mid_desync"] = res
    _save()
    assert [r["n_updates"] for r in rb] == [1, 2, 3, 4, 5]
    assert k_at_save == 48 and 0 < forced_at_save < 512
    assert sum(res["n_forced_update_A"][3:]) > 0          # forcing after the resume point
    for i in range(5):
        assert all(eq[i + 1].values()), eq[i + 1]
    assert same_snaps
    assert ra[-1]["n_forced_total"] == 512 and rb[-1]["n_forced_total"] == 512
