"""6d-2: checks of selfplay/gpu/chain_6d2.py (CPU only, nothing is trained or evaluated).

1. stratified_perm_test: two identical levels -> p = 1; complete separation 5+5 vs 5+5 in both strata -> p = 2 /
   C(10,5)^2 (hand count: only the observed labelling and its mirror reach |stat|); small examples against a brute
   force that enumerates every within-stratum relabelling and recomputes the means directly.
2. --dry-run: 20 training commands in the design's order (R0_s0, R1_s0, R2_s0, R3_s0, R0_s1, ...) with the C1
   setting, 3e8 samples, 6e6 snapshots, desync 3000 and the arm's config; 100 evaluation commands (5 clean yardsticks
   x 20, 100 seeds from 0, final snapshot + guard); no forbidden opponent in any token.
3. summary: with 19 of 20 runs complete there is no test / conclusion field; with 20 there is, and it matches a
   direct recomputation; the adoption rule's branches.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_chain6d2.py -q
"""
from __future__ import annotations

import itertools
import json
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.gpu import chain_6d2 as C  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")
FORBIDDEN = ("korea", "gylee", "korea_1st", "gpu_probe", "sp-v4", "sp_v4", "spv4", "sp-v3", "sp_v3", "spv3",
             "ace", "holdout", "deck_bait", "boom_zoom", "evader", "turn_fighter", "holdout_hunter", "20k", "46k")


# ------------------------------------------------------------------ 1. permutation test
def brute(values, treat, strata):
    """Every distinct within-stratum relabelling, statistic recomputed from the means."""
    values, treat = np.asarray(values, float), np.asarray(treat, int)
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    per = []
    for s, idx in groups.items():
        labs = set(itertools.permutations(treat[idx].tolist()))
        per.append([(idx, lab) for lab in labs])
    obs = values[treat == 1].mean() - values[treat == 0].mean()
    n = ext = 0
    for combo in itertools.product(*per):
        t = treat.copy()
        for idx, lab in combo:
            t[idx] = lab
        st = values[t == 1].mean() - values[t == 0].mean()
        n += 1
        ext += abs(st) >= abs(obs) - 1e-9
    return ext / n, n


def test_identical_levels_p1():
    v = [0.1, 0.5, 0.9, 0.3, 0.7] * 2 + [0.2, 0.4, 0.6, 0.8, 1.0] * 2
    t = [1] * 5 + [0] * 5 + [1] * 5 + [0] * 5
    s = [0] * 10 + [1] * 10
    r = C.stratified_perm_test(v, t, s)
    assert r["stat"] == 0.0 and r["p"] == 1.0 and r["n_relabelings"] == comb(10, 5) ** 2


def test_complete_separation_hand_value():
    rng = np.random.default_rng(0)
    v, t, s = [], [], []
    for stratum in (0, 1):
        hi, lo = 0.6 + 0.4 * rng.random(5), 0.4 * rng.random(5)
        v += hi.tolist() + lo.tolist()
        t += [1] * 5 + [0] * 5
        s += [stratum] * 10
    r = C.stratified_perm_test(v, t, s)
    assert r["n_relabelings"] == 63504 and r["n_extreme"] == 2
    assert r["p"] == 2 / comb(10, 5) ** 2          # = 1 / 31752
    t_rev = [1 - x for x in t]                      # the mirror labelling: same two-sided p
    assert C.stratified_perm_test(v, t_rev, s)["p"] == r["p"]


@pytest.mark.parametrize("case", range(4))
def test_against_brute_force(case):
    rng = np.random.default_rng(100 + case)
    sizes = [(4, 2), (4, 2)] if case < 2 else [(5, 2), (3, 1), (4, 3)]
    v, t, s = [], [], []
    for k, (n, n1) in enumerate(sizes):
        x = rng.integers(0, 6, size=n) / 5 if case % 2 else rng.random(n)     # ties in the odd cases
        v += x.tolist()
        lab = [1] * n1 + [0] * (n - n1)
        rng.shuffle(lab)
        t += lab
        s += [f"s{k}"] * n
    r = C.stratified_perm_test(v, t, s)
    p_b, n_b = brute(v, t, s)
    assert r["n_relabelings"] == n_b
    assert abs(r["p"] - p_b) < 1e-12, (r, p_b)


# ------------------------------------------------------------------ 2. dry run
def _dry():
    r = subprocess.run([PY, "-B", str(REPO / "selfplay/gpu/chain_6d2.py"), "--dry-run"], cwd=str(REPO),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return [x for x in r.stdout.splitlines() if x and not x.startswith("#")]


def _arg(tokens, flag):
    return tokens[tokens.index(flag) + 1]


def test_dry_run_commands():
    lines = _dry()
    tr = [x.split() for x in lines if "train_gpu.py" in x]
    ev = [x.split() for x in lines if "trace.py" in x]
    assert len(tr) == 20 and len(ev) == 100 and len(lines) == 120
    order = [f"{a}_s{s}" for s in range(5) for a in ("R0", "R1", "R2", "R3")]
    assert [_arg(t, "--run") for t in tr] == order
    for t, run in zip(tr, order):
        arm, seed = run.split("_s")
        assert _arg(t, "--seed") == seed
        assert (_arg(t, "--n-games"), _arg(t, "--n-steps"), _arg(t, "--batch-size"), _arg(t, "--n-epochs")) == \
            ("16384", "32", "65536", "4")
        assert _arg(t, "--total-samples") == "300000000" and _arg(t, "--snapshot-every") == "6000000"
        assert _arg(t, "--desync-steps") == "3000"
        assert Path(_arg(t, "--env-config")).name == f"{arm}.json"
        assert Path(_arg(t, "--out-root")).resolve() == C.TRAIN_ROOT.resolve()
    want_E = ["straight", "a150", "dive_low", "sp5_50M=selfplay/out/sp-v5/pool/snap_000050000000.npz+guard",
              "sp2_100M=selfplay/out/sp-v2/pool/snap_000100007936.npz+guard"]
    for i, t in enumerate(ev):
        run, g = order[i // 5], want_E[i % 5]
        assert _arg(t, "--E") == g
        assert _arg(t, "--L") == f"{run}=selfplay/out/gpu/train6d2/{run}/pool/snap_000300417024.npz+guard"
        assert _arg(t, "--n-seeds") == "100" and _arg(t, "--seed-start") == "0"
    for x in lines:
        toks = set(re.split(r"[^a-z0-9_\-]+", x.lower()))
        bad = [f for f in FORBIDDEN if f in toks or (len(f) > 4 and f in x.lower())]
        assert not bad, (bad, x)


def test_configs_only_design_fields():
    rep = C.check_configs(verbose=False)
    assert rep["R0_env_equals_base"]
    assert rep["vs_base"]["R0"] == {}
    assert rep["vs_base"]["R1"] == {"reward.w_alt": [0.0, 0.2]}
    assert rep["vs_base"]["R2"] == {"reward.w_kill": [0.0, 5.0], "reward.w_timeout": [5.0, 2.0]}
    assert rep["vs_base"]["R3"] == {"reward.w_alt": [0.0, 0.2], "reward.w_kill": [0.0, 5.0],
                                    "reward.w_timeout": [5.0, 2.0]}


# ------------------------------------------------------------------ 3. summary gating + rule
def _fake_metrics(win, self_crash=0, games=200):
    w = int(round(win * games))
    return {"runs": [{"L": {"outcomes": {"games": games, "wins": w, "losses": games - w, "draws": 0,
                                         "win_rate": w / games, "self_crash": self_crash, "collisions": 0,
                                         "kills": 0, "killed": 0, "timeout_wins": 0},
                            "ata_lt10": {"share": 0.0},
                            "afterburner_share": {"intent": {"share": 0.0}, "executed": {"share": 0.0}},
                            "low_altitude": {"games_below_300m_allticks": 0, "games_below_300m_trace": 0}}}]}


def _fake_root(tmp, runs, S_of, healthy_of):
    for run in runs:
        d = tmp / run
        (d / "checkpoints").mkdir(parents=True)
        (d / "checkpoints" / "final.pt").write_bytes(b"x")
        (d / "status.json").write_text(json.dumps({"state": "done", "final_snapshot": "snap_x.npz"}))
        row = {"n_updates": 1, "samples": 10, "wall_s": 1.0, "n_invalid_total": 0, "n_forced_total": 16384,
               "train/policy_loss": 0.1, "ep": {"episodes": 100, "per_kind": {
                   k: {"n": 1, "w": 1, "timeout_win": 0, "low300": 0} for k in ("straight", "a150", "dive_low",
                                                                                 "selfplay")}}}
        (d / "progress.jsonl").write_text(json.dumps(row) + "\n")
        for g in C.YARDSTICKS:
            ed = tmp / "eval" / f"{run}__vs__{g}"
            ed.mkdir(parents=True)
            win = (1.0 if healthy_of(run) else 0.5) if g in C.HEALTH_YARDSTICKS else S_of(run)
            (ed / "metrics.json").write_text(json.dumps(_fake_metrics(win, self_crash=2)))


def test_summary_gated_and_recomputed(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "TRAIN_ROOT", tmp_path)
    monkeypatch.setattr(C, "EVAL_ROOT", tmp_path / "eval")
    S = {r: (0.9 if r.startswith(("R1", "R3")) else 0.1) + 0.01 * int(r[-1]) for r in C.RUNS}   # alt helps
    _fake_root(tmp_path, C.RUNS[:19], S.get, lambda r: True)
    s19 = C.summarize()
    assert s19["complete_runs"] == 19 and "tests" not in s19 and "conclusion" not in s19
    _fake_root(tmp_path, C.RUNS[19:], S.get, lambda r: True)
    s20 = C.summarize()
    assert s20["complete_runs"] == 20
    alt = s20["tests"]["alt"]
    vals = [s20["runs"][r]["S"] for r in sorted(C.RUNS)]
    treat = [1 if r.startswith(("R1", "R3")) else 0 for r in sorted(C.RUNS)]
    strata = [1 if r.startswith(("R2", "R3")) else 0 for r in sorted(C.RUNS)]
    direct = C.stratified_perm_test(vals, treat, strata)
    assert alt["test"]["p"] == direct["p"] == 2 / comb(10, 5) ** 2
    assert alt["adopt"] and not s20["tests"]["kill"]["adopt"]
    assert s20["conclusion"]["use_arm"] == "R1"
    assert abs(s20["runs"]["R1_s0"]["self_crash_rate"] - 10 / 1000) < 1e-12


def test_conclusion_branches():
    def runs(healthy):
        return {r: {"S": 0.5, "healthy": healthy(r), "self_crash_rate": 0.0} for r in C.RUNS}
    t = lambda a, k: {"alt": {"adopt": a}, "kill": {"adopt": k}}
    assert C.conclusion(runs(lambda r: True), t(False, False))["use_arm"] == "R0"
    assert C.conclusion(runs(lambda r: True), t(False, True))["use_arm"] == "R2"
    assert C.conclusion(runs(lambda r: True), t(True, True))["use_arm"] == "R3"
    c = C.conclusion(runs(lambda r: not r.startswith("R3")), t(True, True))
    assert c["use_arm"] is None and c["interaction_unclear"]


# ------------------------------------------------------------------ 4. training retry (DESIGN 4.4), trainer faked
def _fake_trainer(tmp, outcomes):
    """_train_once stand-in: each call writes a run directory whose final state is the next outcome."""
    calls = []

    def once(run):
        kind = outcomes[len(calls)]
        calls.append(kind)
        d = tmp / run
        (d / "checkpoints").mkdir(parents=True, exist_ok=True)
        good = kind == "ok"
        (d / "status.json").write_text(json.dumps({"state": "done" if kind in ("ok", "invalid") else "error",
                                                   "final_snapshot": "snap_x.npz"}))
        if kind in ("ok", "invalid"):
            (d / "checkpoints" / "final.pt").write_bytes(b"x")
        row = {"n_updates": 1, "samples": 10, "wall_s": 1.0, "n_invalid_total": 0 if good else 50,
               "n_forced_total": 16384, "train/policy_loss": 0.1, "ep": {"episodes": 1000, "per_kind": {}}}
        (d / "progress.jsonl").write_text(json.dumps(row) + "\n")
        return 0 if kind in ("ok", "invalid") else 1
    return once, calls


@pytest.mark.parametrize("outcomes,expect_exit,n_calls", [(["ok"], None, 1), (["error", "ok"], None, 2),
                                                           (["invalid", "ok"], None, 2),
                                                           (["error", "invalid"], 3, 2)])
def test_train_retry(tmp_path, monkeypatch, outcomes, expect_exit, n_calls):
    monkeypatch.setattr(C, "TRAIN_ROOT", tmp_path)
    monkeypatch.setattr(C, "LAUNCH", tmp_path / "_launch")
    monkeypatch.setattr(C, "LOG", tmp_path / "chain.log")
    monkeypatch.setattr(C, "STATUS", tmp_path / "chain_status.json")
    once, calls = _fake_trainer(tmp_path, outcomes)
    monkeypatch.setattr(C, "_train_once", once)
    if expect_exit is None:
        st = C.train("R0_s0")
        assert st["state"] == "done" and len(calls) == n_calls
        assert (tmp_path / "R0_s0__failed1").exists() == (n_calls == 2)
        st2 = C.train("R0_s0")                     # re-entrant: a finished run is not trained again
        assert st2["state"] == "done" and len(calls) == n_calls
    else:
        with pytest.raises(SystemExit) as e:
            C.train("R0_s0")
        assert e.value.code == expect_exit and len(calls) == n_calls
        assert (tmp_path / "R0_s0__failed1").exists() and (tmp_path / "R0_s0").exists()
    for line in (tmp_path / "chain.log").read_text(encoding="utf-8").splitlines():
        if " ALERT " not in line:
            assert not re.search(r"stop|error|fail|nan|invalid|abort|warn|exception", line.lower()), line
