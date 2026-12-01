"""6c-2 B: batched scripted opponents (straight / a150 / dive_low) vs the CPU agents (exact, CPU, float64).

Baseline: ``selfplay/gpu/ref_record_env.py`` -> ``selfplay/out/gpu/ref/env`` (40 SelfPlayEnv rounds per kind).

1. ``test_step_parity``: teacher forcing on every recorded tick (one physics tick per decision step, tick
   k % 6 of step k): the CPU agent's internal state before that tick + its ICD obs -> the batch command
   and the batch state after the tick must equal the CPU's (bitwise); a150 branch flags must agree.
2. ``test_rollout``: the 120 rounds re-played on ``DuelBatch`` (exact): learner = the recorded bins (+ the
   ground guard), opponent = ``ScriptedBatch`` acting on DuelBatch's own ICD every tick, no opponent guard
   (as SelfPlayEnv).  Every decision step: both aircraft's referee-frame states, the referee accumulators,
   done, the opponent's ICD and command at the recorded tick, a hash of all of the step's opponent commands,
   and the batch reward (reward_batch, fed from DuelBatch's public state) must equal the CPU; the outcome
   (reason, result, length, cone times, scores) too.

DuelBatch is imported from ``selfplay.gpu`` unless ``B6C2_FROZEN_DIR`` names a directory holding a frozen
copy as package ``gpu6c2frozen`` (used while the owner of duel_batch.py was changing it).

    .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_opponents_batch.py -q -s
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.features import FEATURE_NAMES as FN  # noqa: E402
from selfplay.gpu import opponents_batch as OB  # noqa: E402
from selfplay.gpu import reward_batch as RB  # noqa: E402
from selfplay.gpu.ref_record_env import (A150_MODE_BITS, A150_STAT_BITS, DEFAULT_OUT, LEARNER_NPZ,  # noqa: E402
                                         cmd_hash, load_env_config, load_ref)

PARTS_DIR = REPO / "selfplay/out/gpu/port/reward_opponents_parts"
SCRIPTED = ("straight", "a150", "dive_low")
ROW0_CACHE = DEFAULT_OUT / "row0_cache.npz"


def duel_module():
    d = os.environ.get("B6C2_FROZEN_DIR")
    if d:
        if d not in sys.path:
            sys.path.insert(0, d)
        mod = importlib.import_module("gpu6c2frozen.duel_batch")
    else:
        mod = importlib.import_module("selfplay.gpu.duel_batch")
    src = Path(mod.__file__)
    return mod, {"module": mod.__name__, "file": str(src),
                 "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}


@pytest.fixture(scope="module")
def ref():
    if not (DEFAULT_OUT / "meta.json").exists():
        pytest.skip("no CPU baseline; run selfplay/gpu/ref_record_env.py first")
    return load_ref(DEFAULT_OUT, kinds=SCRIPTED)


def _save(name, obj):
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    p = PARTS_DIR / f"{name}.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    old.update(obj)
    p.write_text(json.dumps(old, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 1. per-tick teacher forcing
def test_step_parity(ref):
    meta, arrs, eps = ref
    out = {}
    for kind in SCRIPTED:
        a, E = arrs[kind], eps[kind]
        sel = np.nonzero(a["opp_j"] >= 0)[0]
        ep_of = np.repeat(np.arange(len(E)), a["ep_T"])[sel]
        N = len(sel)
        ob = OB.ScriptedBatch(N, mode="exact")
        ob.kind[:] = OB.KIND_CODE[kind]
        S = ob.state
        if kind == "straight":
            S["target_alt_ft"] = torch.tensor([E[i]["init"]["target_alt_ft"] for i in ep_of], dtype=torch.float64)
            S["target_speed_kts"] = torch.tensor([E[i]["init"]["target_speed_kts"] for i in ep_of], dtype=torch.float64)
            S["dt"] = torch.tensor([E[i]["init"]["dt"] for i in ep_of], dtype=torch.float64)
        if kind == "dive_low":
            S["target_alt_m"] = torch.tensor([E[i]["init"]["target_alt_m"] for i in ep_of], dtype=torch.float64)
        ob.set_state_vector(kind, torch.from_numpy(a["opp_s0"][sel]))
        assert torch.equal(ob.state_vector(kind), torch.from_numpy(a["opp_s0"][sel]))
        cmd, flags = ob.act(torch.from_numpy(a["opp_icd"][sel]), return_flags=True)
        cmd = cmd.numpy()
        ref_cmd = a["opp_cmd"][sel]
        eq_rows = (cmd == ref_cmd).all(1)
        s1 = ob.state_vector(kind).numpy()
        st_eq = (s1 == a["opp_s1"][sel]).all(1) if s1.shape[1] else np.ones(N, dtype=bool)
        r = {"ticks": int(N), "cmd_bitwise": int(eq_rows.sum()), "state_bitwise": int(st_eq.sum()),
             "max_abs_cmd_diff": float(np.abs(cmd - ref_cmd).max())}
        if not eq_rows.all():
            bad = np.nonzero(~eq_rows)[0][:5]
            r["first_bad"] = [{"row": int(b), "cpu": ref_cmd[b].tolist(), "batch": cmd[b].tolist()} for b in bad]
        if kind == "a150":
            fl = a["opp_flags"][sel]
            fcount, fdiff = {}, {}
            for tag, bit in A150_MODE_BITS + A150_STAT_BITS:
                name = {":extend": "extend"}.get(tag, tag)
                cpu = (fl >> bit) & 1 == 1
                bat = flags[name].numpy()
                fcount[name] = int(cpu.sum())
                fdiff[name] = int((cpu != bat).sum())
            r["branch_ticks_cpu"], r["branch_flag_mismatch"] = fcount, fdiff
        if kind == "dive_low":
            r["branch_ticks"] = {k2: int(flags[k2].sum()) for k2 in ("dive_guard", "dive_engage")}
        out[kind] = r
    _save("opponents", {"step_parity": out})
    for kind, r in out.items():
        assert r["cmd_bitwise"] == r["ticks"] and r["state_bitwise"] == r["ticks"], (kind, r)
        if kind == "a150":
            assert not any(r["branch_flag_mismatch"].values()), r


# ------------------------------------------------------------------ 2. whole-round rollout on DuelBatch
def test_rollout(ref):
    meta, arrs, eps = ref
    DB, impl = duel_module()
    t_start = time.time()
    rows = [(k, i, e) for k in SCRIPTED for i, e in enumerate(eps[k])]
    G = len(rows)
    T = max(e["T"] for _, _, e in rows)
    seat_L = np.array(["ab".index(e["learner_seat"]) for _, _, e in rows])
    seeds = [e["sim_seed"] for _, _, e in rows]
    # recorded per-step data, padded to (G, T)
    pad = lambda name, fill, dt, shape=(): np.full((G, T) + shape, fill, dtype=dt)
    bins = pad("bins", 0, np.int64, (4,))
    obs_rec = pad("obs", np.nan, np.float32, (44,))
    rec = {n: pad(n, np.nan, np.float64, s) for n, s in (("reward", ()), ("opp_icd", (26,)), ("opp_cmd", (4,)))}
    opp_j = pad("opp_j", -1, np.int64)
    hsh = pad("cmd_hash", 0, np.uint64)
    done_rec = pad("done", False, bool)
    prog = pad("prog", 0.0, np.float64)
    st_rec = np.full((G, T + 1, 2, 10), np.nan)
    acc_rec = np.full((G, T + 1, 7), np.nan)
    valid = pad("valid", False, bool)
    dive_target = np.zeros(G)
    kind_code = np.array([OB.KIND_CODE[k] for k, _, _ in rows])
    for g, (k, i, e) in enumerate(rows):
        a, n = arrs[k], e["T"]
        s, s1 = int(a["ep_start"][i]), int(a["ep_start1"][i])
        bins[g, :n] = a["bins"][s:s + n]
        obs_rec[g, :n] = a["obs"][s:s + n]
        for nm in rec:
            rec[nm][g, :n] = a[nm][s:s + n]
        opp_j[g, :n] = a["opp_j"][s:s + n]
        hsh[g, :n] = a["cmd_hash"][s:s + n]
        done_rec[g, :n] = a["done"][s:s + n]
        prog[g, :n] = a["prog"][s:s + n]
        st_rec[g, :n + 1] = a["st"][s1:s1 + n + 1]
        acc_rec[g, :n + 1] = a["acc"][s1:s1 + n + 1]
        valid[g, :n] = True
        if k == "dive_low":
            dive_target[g] = e["init"]["target_alt_m"]

    from selfplay.guard import GuardConfig
    cfg = load_env_config("straight")
    gcfg = GuardConfig(floor_m=cfg.guard_floor_m, look_ahead_s=cfg.guard_look_ahead_s)
    assert gcfg == GuardConfig()
    ot = DB.OpeningTable(cache_path=str(ROW0_CACHE), verify=True)
    init = ot.for_seeds(seeds)
    duel = DB.DuelBatch(G, mode="exact", side_L=DB.SideSpec.from_npz(LEARNER_NPZ, guard=True),
                        side_E=DB.SideSpec(guard=None))
    duel.reset(init, seat_L)
    ops = duel.ops
    Lr, Er = duel.L_rows, duel.E_rows
    opp = OB.ScriptedBatch(G, mode="exact")
    opp.reset(torch.from_numpy(kind_code), duel.icd()[Er], dive_target_alt_m=torch.from_numpy(dive_target))
    # straight's reset targets vs the CPU agent's
    stg = [(g, e) for g, (k, _, e) in enumerate(rows) if k == "straight"]
    tgt_ok = all(opp.state["target_alt_ft"][g].item() == e["init"]["target_alt_ft"]
                 and opp.state["target_speed_kts"][g].item() == e["init"]["target_speed_kts"] for g, e in stg)
    rb = RB.RewardBatch(cfg.reward, mode="exact")
    stS = lambda: RB.states_from_duel(DB.aircraft_states(ops, duel.sim.observe(), G), G)

    def st_np():
        s = stS()
        return np.concatenate([s["pos"].numpy(), s["vel"].numpy(), s["psi"].numpy()[..., None],
                               s["theta"].numpy()[..., None], s["alt_m"].numpy()[..., None]], 2)

    def acc_np():
        R = duel.ref
        return np.stack([R["t"].numpy(), R["t_att"][:, 0].numpy(), R["t_att"][:, 1].numpy(), R["t_g"][:, 0].numpy(),
                         R["t_g"][:, 1].numpy(), R["sum_p_dt"][:, 0].numpy(), R["sum_p_dt"][:, 1].numpy()], 1)

    seat_t = torch.from_numpy(seat_L)
    rstate = rb.init_state(stS(), RB.acc_from_duel(duel.ref), seat_t)
    st0_eq = int((st_np() == st_rec[:, 0, :, :9]).all((1, 2)).sum())
    phi0_eq = None
    cnt = {"steps": 0, "state_rows_bitwise": 0, "acc_rows_bitwise": 0, "done_equal": 0, "reward_bitwise": 0,
           "opp_icd_bitwise": 0, "opp_cmd_bitwise": 0, "opp_ticks_checked": 0, "cmd_hash_equal": 0}
    first_bad = {}
    branch_ticks = {}
    obs_cmp = {"rows": 0, "rows_bitwise": 0, "col_mismatch": np.zeros(44, dtype=np.int64)}
    ticks_prev = duel.ticks.clone()
    for k in range(T):
        live0 = ~duel.done
        v = valid[:, k]
        assert np.array_equal(live0.numpy(), v), f"step {k}: live set differs from the recording"
        if not v.any():
            break
        bL = torch.from_numpy(bins[:, k])
        uL, cL = duel.dec["L"](bL)
        live_r = live0.repeat(2)
        u, c = duel.prev_u.clone(), duel.cmd_pol.clone()
        u[Lr], c[Lr] = uL, cL
        duel.prev_u = torch.where(live_r[:, None], u, duel.prev_u)
        duel.cmd_pol = torch.where(live_r[:, None], c, duel.cmd_pol)
        L_mask = torch.zeros(2 * G, dtype=torch.bool)
        L_mask[Lr] = True
        step_cmds = [[] for _ in range(G)]
        for j in range(6):
            live_g = ~duel.done
            live_r = live_g.repeat(2)
            icd = duel.icd()
            cE, fl = opp.act(icd[Er], live=live_g, return_flags=True)
            for name, m in fl.items():
                branch_ticks[name] = branch_ticks.get(name, 0) + int((m & live_g).sum())
            samp = torch.from_numpy(opp_j[:, k] == j) & live_g
            if samp.any():
                si = samp.numpy()
                cnt["opp_ticks_checked"] += int(si.sum())
                ie = (icd[Er].numpy()[si] == rec["opp_icd"][si, k]).all(1)
                ce = (cE.numpy()[si] == rec["opp_cmd"][si, k]).all(1)
                cnt["opp_icd_bitwise"] += int(ie.sum())
                cnt["opp_cmd_bitwise"] += int(ce.sum())
                if not (ie.all() and ce.all()) and "opp" not in first_bad:
                    gi = int(np.nonzero(si)[0][np.nonzero(~(ie & ce))[0][0]])
                    first_bad["opp"] = {"game": gi, "step": k, "tick": j, "kind": rows[gi][0],
                                        "icd_equal": bool(ie.all()), "cpu_cmd": rec["opp_cmd"][gi, k].tolist(),
                                        "batch_cmd": cE[gi].tolist()}
            cEn = cE.numpy()
            for g in np.nonzero(live_g.numpy())[0]:
                step_cmds[g].append(cEn[g].copy())
            g_act, g_cmd = DB.guard_command(ops, icd, gcfg)
            g_act = g_act & L_mask & live_r
            exe = duel.cmd_pol.clone()
            exe[Er] = cE
            exe = torch.where(g_act[:, None], g_cmd, exe)
            duel.guard_ticks = duel.guard_ticks + g_act.long()
            exe = torch.nan_to_num(exe, nan=0.0, posinf=0.0, neginf=0.0)
            exe = torch.cat([exe[:, :3].clamp(-1.0, 1.0), exe[:, 3:].clamp(0.0, 1.0)], 1)
            duel.sim.state["crashed"].logical_or_(~live_r)
            duel.sim.step(exe)
            obs = duel.sim.observe()
            st = DB.aircraft_states(ops, obs, G)
            duel.min_alt = torch.where(live_r, torch.minimum(duel.min_alt, st["alt_m"]), duel.min_alt)
            bad_r = duel.sim.state["bad"]
            fin = duel.rb.step(st, live_g, bad_r[:G] | bad_r[G:])
            duel.ticks = duel.ticks + live_g.long()
            # DuelBatch's own observation tracker (trace.py / PolicyAgent semantics), for the obs comparison
            still = (live_g & ~fin).repeat(2)
            t_, a_, th_ = DB.tracker_update(ops, duel.icd(), duel.trk_t, duel.trk_att, duel.trk_thr, duel.dt, duel.proxy)
            duel.trk_t = torch.where(still, t_, duel.trk_t)
            duel.trk_att = torch.where(still, a_, duel.trk_att)
            duel.trk_thr = torch.where(still, th_, duel.trk_thr)
            if bool(duel.done.all()):
                break
        # ---- compare this step ----
        vi = np.nonzero(v)[0]
        cnt["steps"] += len(vi)
        se = (st_np()[vi] == st_rec[vi, k + 1, :, :9]).all((1, 2))
        ae = (acc_np()[vi] == acc_rec[vi, k + 1]).all(1)
        de = duel.done.numpy()[vi] == done_rec[vi, k]
        he = np.array([cmd_hash(step_cmds[g]) == int(hsh[g, k]) for g in vi])
        n_ticks = duel.ticks - ticks_prev
        ticks_prev = duel.ticks.clone()
        sc = duel.scores()["s_total"]
        r, parts, new = rb.step(rstate, stS(), RB.acc_from_duel(duel.ref), n_ticks, duel.done & live0, duel.reason,
                                duel.winner, sc, seat_t, torch.from_numpy(prog[:, k]))
        rstate = rstate.where(live0, new)
        re_ = r.numpy()[vi] == rec["reward"][vi, k]
        # informative: SelfPlayEnv's learner observation (referee cone time, referee-frame threat proxy,
        # env.py:234-236, 360-366) vs DuelBatch.features (IcdTracker), on the next decision's obs
        nx = vi[k + 1 < np.array([rows[g][2]["T"] for g in vi])]
        if len(nx):
            fL = duel.observe()[0].numpy()[nx]
            diff = fL != obs_rec[nx, k + 1]
            obs_cmp["rows"] += len(nx)
            obs_cmp["rows_bitwise"] += int((~diff).all(1).sum())
            obs_cmp["col_mismatch"] += diff.sum(0)
        for nm, arr in (("state_rows_bitwise", se), ("acc_rows_bitwise", ae), ("done_equal", de),
                        ("reward_bitwise", re_), ("cmd_hash_equal", he)):
            cnt[nm] += int(arr.sum())
            if not arr.all() and nm not in first_bad:
                gi = int(vi[np.nonzero(~arr)[0][0]])
                first_bad[nm] = {"game": gi, "kind": rows[gi][0], "step": k}
    # ---- outcomes ----
    res = duel.results()
    oc_eq = 0
    oc_bad = []
    for g, (kname, _, e) in enumerate(rows):
        o = e["outcome"]
        same = (RB.REASONS[int(res["reason"][g])] == o["reason"] and int(res["result"][g]) == o["result"]
                and float(res["length_s"][g]) == o["length_s"] and float(res["t_att_learner"][g]) == o["t_att_learner"]
                and float(res["t_att_enemy"][g]) == o["t_att_enemy"] and float(res["s_learner"][g]) == o["s_learner"]
                and float(res["s_enemy"][g]) == o["s_enemy"]
                and bool(res["learner_crashed"][g]) == o["learner_crashed"]
                and bool(res["enemy_crashed"][g]) == o["enemy_crashed"]
                # env.py:307 reports guard_ticks * dt; DuelBatch.results() divides by sim_hz (1 ulp apart in
                # 2 of these rounds), so compare the tick count the way the env forms it
                and float(duel.guard_ticks[Lr][g]) * (1.0 / 60.0) == o["guard_s_learner"])
        oc_eq += same
        if not same:
            oc_bad.append({"game": g, "kind": kname, "cpu": [o["reason"], o["result"], o["length_s"]],
                           "batch": [RB.REASONS[int(res["reason"][g])], int(res["result"][g]),
                                     float(res["length_s"][g])]})
    per_kind = {kk: {"rounds": sum(1 for k2, _, _ in rows if k2 == kk)} for kk in SCRIPTED}
    out = {"duel_impl": impl, "rounds": G, "wall_s": round(time.time() - t_start, 1), "opening_rows_bitwise": st0_eq,
           "straight_reset_targets_equal": bool(tgt_ok), "outcomes_equal": int(oc_eq), "outcome_mismatch": oc_bad[:10],
           "n_invalid": int((duel.reason == DB.R_INVALID).sum()), "per_kind": per_kind,
           "branch_ticks_batch": branch_ticks, **cnt, "first_bad": first_bad,
           "env_obs_vs_duel_features": {"rows": obs_cmp["rows"], "rows_bitwise": obs_cmp["rows_bitwise"],
                                        "col_mismatch": {FN[i]: int(c) for i, c in enumerate(obs_cmp["col_mismatch"])
                                                         if c}}}
    _save("opponents", {"rollout": out})
    assert st0_eq == G and tgt_ok
    assert oc_eq == G, oc_bad[:5]
    for nm in ("state_rows_bitwise", "acc_rows_bitwise", "done_equal", "reward_bitwise", "cmd_hash_equal"):
        assert cnt[nm] == cnt["steps"], (nm, out)
    assert cnt["opp_icd_bitwise"] == cnt["opp_ticks_checked"] == cnt["opp_cmd_bitwise"], out


# ------------------------------------------------------------------ 3. fast mode (torch ops) sanity
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_step_fast_close(ref, device):
    """fast mode on the recorded ticks (teacher forcing): not bitwise (torch trig / BLAS differ in the last
    bit, which can flip a threshold), so the share of ticks within 1e-9 of the CPU command is reported and
    must be >= 99.9 %; written to opponents.json."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    meta, arrs, eps = ref
    out = {}
    for kind in SCRIPTED:
        a, E = arrs[kind], eps[kind]
        sel = np.nonzero(a["opp_j"] >= 0)[0]
        ep_of = np.repeat(np.arange(len(E)), a["ep_T"])[sel]
        N = len(sel)
        ob = OB.ScriptedBatch(N, device=device, mode="fast")
        ob.kind[:] = OB.KIND_CODE[kind]
        S = ob.state
        tt = lambda x: torch.tensor(x, dtype=torch.float64, device=device)
        if kind == "straight":
            S["target_alt_ft"] = tt([E[i]["init"]["target_alt_ft"] for i in ep_of])
            S["target_speed_kts"] = tt([E[i]["init"]["target_speed_kts"] for i in ep_of])
        if kind == "dive_low":
            S["target_alt_m"] = tt([E[i]["init"]["target_alt_m"] for i in ep_of])
        ob.set_state_vector(kind, torch.from_numpy(a["opp_s0"][sel]).to(device))
        cmd = ob.act(torch.from_numpy(a["opp_icd"][sel]).to(device)).cpu().numpy()
        d = np.abs(cmd - a["opp_cmd"][sel]).max(1)
        out[kind] = {"ticks": int(N), "within_1e-9": int((d <= 1e-9).sum()), "within_1e-6": int((d <= 1e-6).sum()),
                     "max_abs_diff": float(d.max())}
    _save("opponents", {f"step_fast_{device}": out})
    for kind, r in out.items():
        assert r["within_1e-9"] >= 0.999 * r["ticks"], (kind, r)


# ------------------------------------------------------------------ 4. CUDA graph capture (fast mode)
def test_cuda_graph_act(ref):
    """ScriptedBatch.act captured in a CUDA graph (static ICD / live buffers, in-place state) replays
    bit-identically to eager fast-CUDA calls, rows of all three kinds mixed in one batch, 50 ticks."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    meta, arrs, eps = ref
    dev = "cuda"
    per, T = 700, 50                          # rows per kind; ticks (consecutive recorded steps of a round)
    icds, kinds, s0, init = [], [], {}, {}
    for kind in SCRIPTED:
        a, E = arrs[kind], eps[kind]
        starts = [int(a["ep_start"][i]) for i in range(len(E)) if E[i]["T"] > T + 1]
        idx = [starts[r % len(starts)] + (r // len(starts)) * 2 for r in range(per)]
        icds.append(np.stack([a["opp_icd"][[i + t for i in idx]] for t in range(T)], 1))
        kinds += [OB.KIND_CODE[kind]] * per
        s0[kind] = a["opp_s0"][idx]
    icd = torch.from_numpy(np.concatenate(icds, 0)).to(dev)       # (3 per, T, 26)
    icd = torch.nan_to_num(icd)
    N = icd.shape[0]
    kind_t = torch.tensor(kinds, device=dev)

    def make():
        ob = OB.ScriptedBatch(N, device=dev, mode="fast")
        ob.reset(kind_t, icd[:, 0], dive_target_alt_m=torch.full((N,), 250.0, dtype=torch.float64, device=dev))
        for j, kind in enumerate(SCRIPTED):
            sv = ob.state_vector(kind)
            rows = slice(j * per, (j + 1) * per)
            if sv.shape[1]:
                full = sv.clone()
                full[rows] = torch.from_numpy(s0[kind]).to(dev)
                ob.set_state_vector(kind, full)
        return ob

    eager, graphed = make(), make()
    init_state = {k: v.clone() for k, v in graphed.state.items()}
    s_icd = icd[:, 0].clone()
    s_live = torch.ones(N, dtype=torch.bool, device=dev)
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            graphed.act(s_icd, s_live)
    torch.cuda.current_stream().wait_stream(st)
    for k, v in graphed.state.items():
        v.copy_(init_state[k])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_out = graphed.act(s_icd, s_live)
    n_eq = 0
    for t in range(T):
        live = torch.rand(N, device=dev) > 0.05
        s_icd.copy_(icd[:, t])
        s_live.copy_(live)
        g.replay()
        ref_out = eager.act(icd[:, t], live)
        n_eq += int((s_out == ref_out).all(1).sum())
    torch.cuda.synchronize()
    st_eq = all(torch.equal(graphed.state[k], eager.state[k]) for k in graphed.state)
    _save("opponents", {"cuda_graph_act": {"rows": N, "ticks": T, "rows_x_ticks_bitwise": n_eq, "state_equal": st_eq}})
    assert n_eq == N * T and st_eq
