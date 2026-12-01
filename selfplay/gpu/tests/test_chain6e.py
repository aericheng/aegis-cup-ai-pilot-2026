"""6e E1: checks of selfplay/gpu/chain_6e.py (CPU only, nothing is trained or evaluated).

1. exact_perm_test: two identical groups -> p = 1; complete separation 5 vs 5 -> p = 2/252 (hand count: the observed
   split and its mirror); small / tied examples against independent brute forces (permutations of the labels, and a
   numpy mask enumeration); float noise (0.1 + 0.2 vs 0.3) does not break ties.
2. configs: Q0 == R0 (bytes), Q1 differs from Q0 only in the listed fields, 10 member files exist and are exactly
   group T in the listed order; the guard refuses a config that holds a member of H (or a Q0 with a population).
3. commands: 10 trainings in the order Q0_s5, Q1_s5, ... with the C1 setting; 230 evaluations (23 per run) with the
   right opponents / seed counts; no forbidden opponent in any command; no H in a training config.
4. summary on fake results.json files (hand-computed numbers): with 9 of 10 runs complete there is no test /
   conclusion field; with 10 there is, and P, S, PT, health, self-crash rates, the permutation p and the
   conclusion string match the hand calculation; the conclusion branches.

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_chain6e.py -q
"""
from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.gpu import chain_6e as C  # noqa: E402

PY = str(REPO / ".venv" / "Scripts" / "python.exe")


# ------------------------------------------------------------------ 1. permutation test
def brute_labels(x1, x0):
    """Independent: every permutation of the pooled values, first n1 form group 1; p over all of them."""
    pool = list(x1) + list(x0)
    n1 = len(x1)
    obs = np.mean(x1) - np.mean(x0)
    ext = n = 0
    for perm in itertools.permutations(range(len(pool))):
        a = [pool[i] for i in perm[:n1]]
        b = [pool[i] for i in perm[n1:]]
        n += 1
        ext += abs(np.mean(a) - np.mean(b)) >= abs(obs) - 1e-12
    return ext / n


def brute_masks(x1, x0):
    """Independent: all C(n, n1) boolean masks at once with numpy."""
    pool = np.array(list(x1) + list(x0), float)
    n, n1 = len(pool), len(x1)
    masks = np.array([[i in c for i in range(n)] for c in itertools.combinations(range(n), n1)])
    s1 = masks @ pool
    stat = s1 / n1 - (pool.sum() - s1) / (n - n1)
    obs = np.mean(x1) - np.mean(x0)
    return float((np.abs(stat) >= abs(obs) - 1e-12).mean()), len(masks)


def test_identical_groups_p1():
    r = C.exact_perm_test([0.5] * 5, [0.5] * 5)
    assert r["p"] == 1.0 and r["n_relabelings"] == 252 and r["stat"] == 0.0


def test_complete_separation_2_over_252():
    r = C.exact_perm_test([0.6, 0.61, 0.62, 0.63, 0.64], [0.5, 0.51, 0.52, 0.53, 0.54])
    assert r["n_relabelings"] == comb(10, 5) == 252
    assert r["n_extreme"] == 2 and r["p"] == pytest.approx(2 / 252)
    assert r["stat"] == pytest.approx(0.1)
    # direction does not matter (two-sided)
    assert C.exact_perm_test([0.5, 0.51, 0.52, 0.53, 0.54], [0.6, 0.61, 0.62, 0.63, 0.64])["p"] == pytest.approx(2 / 252)


@pytest.mark.parametrize("x1,x0", [([3, 1, 4], [1, 5, 9]), ([1, 2, 3], [4, 5, 6]), ([2, 2, 2], [1, 3, 3]),
                                   ([1.0, 2.0], [1.0, 2.0, 7.0])])
def test_small_against_label_permutations(x1, x0):
    assert C.exact_perm_test(x1, x0)["p"] == pytest.approx(brute_labels(x1, x0))


@pytest.mark.parametrize("x1,x0", [([0.61, 0.52, 0.55, 0.50, 0.58], [0.49, 0.53, 0.47, 0.56, 0.60]),
                                   ([1, 1, 2, 2, 3], [1, 2, 2, 3, 3]),
                                   ([0.5, 0.5, 0.5, 0.7, 0.7], [0.5, 0.5, 0.7, 0.7, 0.7])])
def test_five_five_against_numpy_masks(x1, x0):
    p, n = brute_masks(x1, x0)
    r = C.exact_perm_test(x1, x0)
    assert n == 252 and r["n_relabelings"] == 252
    assert r["p"] == pytest.approx(p) and r["n_extreme"] == round(p * 252)


def test_ties_all_labelings_counted():
    # 3 + 3 with values 1,1,1,2,2,2: observed split {2,2,2} vs {1,1,1} is the extreme one; labelings that give the
    # same statistic are the observed split and its mirror, each reached by exactly one choice of indices -> 2 / 20
    r = C.exact_perm_test([2, 2, 2], [1, 1, 1])
    assert r["n_relabelings"] == 20 and r["n_extreme"] == 2 and r["p"] == pytest.approx(0.1)
    # all equal values: every labeling ties
    assert C.exact_perm_test([1, 1, 1], [1, 1, 1])["p"] == 1.0


def test_float_noise_does_not_break_ties():
    r = C.exact_perm_test([0.1 + 0.2, 0.7, 0.5, 0.9, 0.2], [0.3, 0.7, 0.5, 0.9, 0.2])
    assert r["p"] == 1.0           # the two groups hold the same numbers up to 1e-16
    assert abs(r["stat"]) < 1e-12


# ------------------------------------------------------------------ 2. configs
def test_configs_q0_q1():
    rep = C.check_configs(verbose=False)
    assert rep["Q0_equals_R0_bytes"] and rep["Q0_sha256"] == rep["R0_sha256"] and rep["Q0_vs_R0"] == {}
    assert set(rep["Q1_vs_Q0"]) == {"env.opponents.selfplay", "env.opponents.straight", "env.opponents.a150",
                                    "env.opponents.dive_low", "env.opponents.population", "population"}
    q1 = json.loads(C.config_path("Q1").read_text(encoding="utf-8"))
    o = q1["env"]["opponents"]
    assert (o["selfplay"], o["straight"], o["a150"], o["dive_low"], o["population"], o["korea"]) == \
           (0.28, 0.14, 0.175, 0.105, 0.30, 0.0)
    assert o["latest_frac"] == 0.5 and o["pfsp_power"] == 2.0 and o["snapshot_stochastic"] is True
    assert math.isclose(sum(o[k] for k in ("selfplay", "straight", "a150", "dive_low", "population")), 1.0)
    pop = q1["population"]
    names = [C.run_dir_name(p) for p in pop]
    assert names == ["R0_s0", "R1_s0", "R2_s0", "R3_s0", "R0_s1", "R1_s1", "R2_s1", "R3_s1", "R1_s2", "R3_s2"]
    assert not set(names) & set(C.POP_H)
    assert all((REPO / p).is_file() and p.endswith("pool/snap_000300417024.npz") and "\\" not in p for p in pop)
    q0 = json.loads(C.config_path("Q0").read_text(encoding="utf-8"))
    assert "population" not in q0 and "population" not in q0["env"]["opponents"]


def test_guard_refuses_holdout_and_bad_q0(tmp_path):
    q1 = json.loads(C.config_path("Q1").read_text(encoding="utf-8"))
    bad = dict(q1, population=q1["population"][:9] + [C.pop_path("R0_s3")])
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="hold-out"):
        C.population_guard(f, "Q1")
    empty = json.loads(json.dumps(q1))
    empty["population"] = []
    f.write_text(json.dumps(empty), encoding="utf-8")
    with pytest.raises(SystemExit, match="empty population"):
        C.population_guard(f, "Q1")
    f.write_text(json.dumps(q1), encoding="utf-8")
    with pytest.raises(SystemExit, match="control arm"):
        C.population_guard(f, "Q0")
    assert C.population_guard(f, "Q1") == C.POP_T


# ------------------------------------------------------------------ 3. commands
def opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_commands_and_order():
    snap, tr, ev = C.all_commands(C.RUNS)
    assert snap == "snap_000300417024.npz"
    assert C.RUNS == ["Q0_s5", "Q1_s5", "Q0_s6", "Q1_s6", "Q0_s7", "Q1_s7", "Q0_s8", "Q1_s8", "Q0_s9", "Q1_s9"]
    assert [opt(c, "--run") for c in tr] == C.RUNS and len(tr) == 10 and len(ev) == 230
    for c in tr:
        run = opt(c, "--run")
        arm, seed = run.split("_s")
        assert opt(c, "--seed") == seed and int(seed) in range(5, 10)
        assert opt(c, "--env-config").endswith(f"configs\\{arm}.json") or opt(c, "--env-config").endswith(f"configs/{arm}.json")
        assert Path(opt(c, "--out-root")).name == "train6e"
        assert [opt(c, f) for f in ("--total-samples", "--n-games", "--n-steps", "--batch-size", "--n-epochs",
                                    "--snapshot-every", "--desync-steps")] == \
               ["300000000", "16384", "32", "65536", "4", "6000000", "3000"]
        cfg = json.loads(Path(opt(c, "--env-config")).read_text(encoding="utf-8"))
        assert not {C.run_dir_name(p) for p in cfg.get("population", [])} & set(C.POP_H)
    # evaluations: 23 per run, in the run's order; counts by kind
    for i, run in enumerate(C.RUNS):
        es = ev[23 * i:23 * (i + 1)]
        assert [opt(c, "--run") for c in es] == [f"{run}__vs__{o}" for o in
                                                 ["straight", "a150", "dive_low"] + C.POP_H + ["sp5_50M", "sp2_100M"] + C.POP_T]
        for c in es:
            name = opt(c, "--run").split("__vs__")[1]
            L = opt(c, "--L")
            assert L == f"{run}=selfplay/out/gpu/train6e/{run}/pool/snap_000300417024.npz+guard"
            assert opt(c, "--seed-start") == "0" and opt(c, "--out-root").endswith("eval")
            E = opt(c, "--E")
            if name in C.SCRIPTED:
                assert E == name and opt(c, "--n-seeds") == "100"
            elif name in C.POP_H or name in C.POP_T:
                assert E == f"{name}=selfplay/out/gpu/train6d2/{name}/pool/snap_000300417024.npz+guard"
                assert opt(c, "--n-seeds") == "50"
            else:
                assert E == C.SP_SPECS[name] and opt(c, "--n-seeds") == "100"
            assert c[c.index("--") + 1:][0] == PY and "tools/safe_run.py" in c
    # no H in training commands, no forbidden opponent anywhere
    text = "\n".join(" ".join(c) for c in tr + ev)
    for h in C.POP_H:
        assert all(h not in " ".join(c) for c in tr)
    assert not C.FORBIDDEN.search(text)
    assert C.FORBIDDEN.search("--E korea_gylee20k_rg") and C.FORBIDDEN.search("holdout_hunter") and C.FORBIDDEN.search("ace")


def test_dry_run_cli_counts():
    r = subprocess.run([PY, "-B", "selfplay/gpu/chain_6e.py", "--dry-run"], cwd=str(REPO), capture_output=True,
                       text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert sum("selfplay/gpu/train_gpu.py" in x for x in lines) == 10
    assert sum("selfplay/diag6/trace.py" in x for x in lines) == 230


# ------------------------------------------------------------------ 4. summary on fake results
SNAP = C.SNAP


def fake_games(run, oname, n, wins, losses=None, crash=0, coll=0, tout=0):
    """n games from the left side's view: ``wins`` (tout of them by timeout, the rest kills), ``losses`` (crash of
    them self-crashes, coll of them collisions, the rest killed), the remaining ones draws."""
    losses = n - wins if losses is None else losses
    assert wins + losses <= n and crash + coll <= losses and tout <= wins
    g = []
    for i in range(n):
        q = {"opponent": oname, "left": run, "seat": "a", "seed": i, "result": 0, "reason": "timeout", "kill": False,
             "killed": False, "learner_crashed": False, "enemy_crashed": False, "collision": False}
        if i < wins:
            q.update(result=1, reason="timeout" if i < tout else "kill", kill=i >= tout)
        elif i < wins + losses:
            j = i - wins
            if j < crash:
                q.update(result=-1, reason="crash", learner_crashed=True)
            elif j < crash + coll:
                q.update(result=-1, reason="collision", collision=True)
            else:
                q.update(result=-1, reason="kill", killed=True)
        g.append(q)
    return g


def write_eval(root, run, oname, **kw):
    n = 2 * C.EVAL_NSEEDS[oname]
    d = Path(root) / "eval" / f"{run}__vs__{oname}"
    d.mkdir(parents=True, exist_ok=True)
    res = {"opening": "host_1008", "errors": [], "games": fake_games(run, oname, n, **kw)}
    (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
    (d / "metrics.json").write_text("{}", encoding="utf-8")


def write_train(root, run, population=False):
    d = Path(root) / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "checkpoints" / "final.pt").write_bytes(b"x")
    (d / "status.json").write_text(json.dumps({"state": "done", "final_snapshot": SNAP}), encoding="utf-8")
    rows = []
    for k, s in enumerate((250_000_000, 300_417_024)):
        pk = {"selfplay": {"n": 10, "w": 7, "l": 3, "d": 0}, "straight": {"n": 4, "w": 4, "l": 0, "d": 0}}
        if population:
            pk["population"] = {"n": 30, "w": 12, "l": 18, "d": 0}
        rows.append({"samples": s, "wall_s": 1000.0 * (k + 1), "n_updates": 500 + k, "n_invalid_total": 0,
                     "n_forced_total": 16384, "train/loss": 0.5, "ep": {"episodes": sum(v["n"] for v in pk.values()),
                                                                      "per_kind": pk}})
    (d / "progress.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def build_run(root, run, h_wins, script_wins=(190, 190, 190), sp_wins=(100, 100), t_wins=50, crash_sp5=0, crash_h=0,
              coll_sp2=0, tout_h=0):
    """h_wins: total wins over the 800 H games (8 groups of 100); crash_sp5 self-crashes in the sp5 group, crash_h in
    the first H group, coll_sp2 collisions in the sp2 group."""
    write_train(root, run, population=run.startswith("Q1"))
    for g, w in zip(C.SCRIPTED, script_wins):
        write_eval(root, run, g, wins=w)
    for i, h in enumerate(C.POP_H):
        write_eval(root, run, h, wins=h_wins // 8, crash=crash_h if i == 0 else 0, tout=tout_h if i == 0 else 0)
    write_eval(root, run, "sp5_50M", wins=sp_wins[0], crash=crash_sp5)
    write_eval(root, run, "sp2_100M", wins=sp_wins[1], coll=coll_sp2)
    for m in C.POP_T:
        write_eval(root, run, m, wins=t_wins)


@pytest.fixture
def fake_root(tmp_path):
    saved = (C.TRAIN_ROOT, C.EVAL_ROOT, C.LAUNCH, C.STATUS, C.LOG)
    C.set_root(tmp_path / "train6e")
    yield C.TRAIN_ROOT
    C.TRAIN_ROOT, C.EVAL_ROOT, C.LAUNCH, C.STATUS, C.LOG = saved


Q0_H = [400, 408, 416, 424, 432]
Q1_H = [480, 488, 496, 504, 512]


def build_all(root, q0_h=Q0_H, q1_h=Q1_H, crash0=60, crash1=50, skip=None, q0_unhealthy_first=True):
    for k, s in enumerate(C.SEEDS):
        for arm, hs, cr in (("Q0", q0_h, crash0), ("Q1", q1_h, crash1)):
            run = f"{arm}_s{s}"
            if run == skip:
                continue
            sw = (190, 170, 190) if (arm == "Q0" and s == 5 and q0_unhealthy_first) else (190, 190, 190)
            build_run(root, run, hs[k], script_wins=sw, sp_wins=(100, 80), t_wins=50 + k, crash_sp5=cr,
                      crash_h=4, coll_sp2=1, tout_h=3)


def test_summary_incomplete_has_no_test(fake_root):
    build_all(fake_root, skip="Q1_s9")
    s = C.summarize()
    assert s["complete_runs"] == 9 and "tests" not in s and "conclusion" not in s
    on_disk = json.loads((C.EVAL_ROOT / "summary.json").read_text(encoding="utf-8"))
    assert "tests" not in on_disk and "conclusion" not in on_disk
    # a run with only part of its evaluations is not complete
    (C.EVAL_ROOT / "Q1_s9__vs__R0_s0").mkdir(parents=True)
    assert C.summarize()["complete_runs"] == 9


def test_summary_numbers_by_hand_and_adoption(fake_root):
    build_all(fake_root)
    s = C.summarize()
    assert s["complete_runs"] == 10
    r = s["runs"]["Q0_s5"]
    # hand calculation, Q0_s5: H wins 400/800; sp5 100 + sp2 80 = 180/400; T 50 per model = 500/1000;
    # a150 170/200 = 0.85 < 0.9 -> not healthy; self crashes: 60 (sp5) in the five yardsticks (1000 games),
    # + 4 in the first H group -> 64 / 2800
    assert (r["P"], r["P_games"]) == (0.5, 800)
    assert (r["S"], r["S_games"]) == (180 / 400, 400)
    assert (r["PT"], r["PT_games"]) == (0.5, 1000)
    assert r["healthy"] is False
    assert (r["self_crash_rate"], r["self_crash_games"]) == (0.06, 1000)
    assert (r["self_crash_rate_all"], r["self_crash_games_all"]) == (64 / 2800, 2800)
    e = r["eval"]["sp2_100M"]
    assert (e["wins"], e["losses"], e["draws"], e["collisions"], e["self_crash"], e["games"]) == (80, 120, 0, 1, 0, 200)
    assert e["kills"] == 80 and e["killed"] == 119 and e["timeout_wins"] == 0
    assert r["eval"]["R0_s3"]["timeout_wins"] == 3 and r["eval"]["R0_s3"]["self_crash"] == 4
    assert len(r["eval"]) == 23 and r["eval_complete"]
    assert r["last_segment"]["per_kind"]["selfplay"]["n"] == 10          # only the last row is inside 30 M samples
    assert "population" in s["runs"]["Q1_s5"]["last_segment"]["per_kind"]
    assert "population" not in r["last_segment"]["per_kind"]
    assert s["runs"]["Q1_s7"]["P"] == 496 / 800 and s["runs"]["Q1_s7"]["PT"] == 0.52
    # arm comparison: Q0 P = .50 .51 .52 .53 .54 (mean .52), Q1 P = .60 .61 .62 .63 .64 (mean .62): complete separation
    t = s["tests"]
    assert t["P_mean_Q0"] == pytest.approx(0.52) and t["P_mean_Q1"] == pytest.approx(0.62)
    assert t["P_mean_diff"] == pytest.approx(0.10)
    assert t["perm_test"]["n_relabelings"] == 252 and t["perm_test"]["n_extreme"] == 2
    assert t["perm_test"]["p"] == pytest.approx(2 / 252)
    assert (t["healthy_Q0"], t["healthy_Q1"]) == (4, 5)
    assert t["self_crash_mean_Q0"] == pytest.approx(0.06) and t["self_crash_mean_Q1"] == pytest.approx(0.05)
    assert (t["cond1_P_higher_and_p_lt_alpha"], t["cond2_healthy_not_fewer"], t["cond3_self_crash_ok"]) == (True, True, True)
    assert s["conclusion"] == "採用 Q1" == C.CONCLUSION_ADOPT


def test_conclusion_branches(fake_root):
    # condition 3 fails: Q1 self-crash 7 % > max(5 %, Q0's 6 %)
    build_all(fake_root, crash1=70)
    s = C.summarize()
    t = s["tests"]
    assert t["self_crash_mean_Q1"] == pytest.approx(0.07) and t["cond3_self_crash_ok"] is False
    assert t["cond1_P_higher_and_p_lt_alpha"] and t["adopt"] is False
    assert s["conclusion"] == "族群對手沒有可測到的差異"
    # Q0 crash 3 %, Q1 4.5 %: the floor of 5 % applies -> condition 3 holds
    import shutil
    shutil.rmtree(C.TRAIN_ROOT)
    build_all(fake_root, crash0=30, crash1=45)
    t = C.summarize()["tests"]
    assert t["cond3_self_crash_ok"] is True and t["adopt"] is True
    # condition 2 fails: Q1 has fewer healthy runs than Q0 (Q0 all healthy, Q1_s5 not)
    shutil.rmtree(C.TRAIN_ROOT)
    build_all(fake_root, q0_unhealthy_first=False)
    write_eval(C.TRAIN_ROOT, "Q1_s5", "straight", wins=150)
    s = C.summarize()
    assert (s["tests"]["healthy_Q0"], s["tests"]["healthy_Q1"]) == (5, 4)
    assert s["tests"]["cond2_healthy_not_fewer"] is False and s["conclusion"] == C.CONCLUSION_NONE
    # condition 1 fails: overlapping P (p well above 0.05) although Q1's mean is higher
    shutil.rmtree(C.TRAIN_ROOT)
    q1h = [416, 432, 448, 464, 480]
    q0h = [408, 424, 440, 456, 472]
    build_all(fake_root, q0_h=q0h, q1_h=q1h)
    t = C.summarize()["tests"]
    p_ind, _ = brute_masks([h / 800 for h in q1h], [h / 800 for h in q0h])
    assert t["perm_test"]["p"] == pytest.approx(p_ind) and t["perm_test"]["p"] > 0.05
    assert t["P_mean_Q1"] > t["P_mean_Q0"] and t["cond1_P_higher_and_p_lt_alpha"] is False
    assert C.summarize()["conclusion"] == C.CONCLUSION_NONE


def test_summary_cli_on_fake_root(fake_root):
    build_all(fake_root)
    r = subprocess.run([PY, "-B", "selfplay/gpu/chain_6e.py", "--summary-only", "--root", str(fake_root)],
                       cwd=str(REPO), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    s = json.loads((fake_root / "eval" / "summary.json").read_text(encoding="utf-8"))
    assert s["conclusion"] == "採用 Q1" and s["complete_runs"] == 10
