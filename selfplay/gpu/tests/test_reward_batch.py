"""6c-2 B: batched SelfPlayEnv reward vs the CPU env, every recorded decision step (exact, CPU, float64).

Baseline: ``selfplay/gpu/ref_record_env.py`` -> ``selfplay/out/gpu/ref/env`` (160 rounds: straight / a150 /
dive_low / frozen snapshot, 40 each; four pursuit-curriculum stages).  All 160 rounds run as one batch:
the reward state (shaping potential, accumulators at the start of the step) is carried by the batch
version itself from the opening on (only the per-step inputs come from the recording), and the total
reward, the nine parts, the potential and the episode return / rp_* sums are compared with the CPU.

    .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_reward_batch.py -q
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from selfplay.config import REWARD_PART_NAMES  # noqa: E402
from selfplay.gpu import reward_batch as RB  # noqa: E402
from selfplay.gpu.ref_record_env import DEFAULT_OUT, KINDS, STAGES, load_ref, load_env_config  # noqa: E402

PARTS_DIR = REPO / "selfplay/out/gpu/port/reward_opponents_parts"
REASON_CODE = {r: i for i, r in enumerate(RB.REASONS)}


def relerr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)


# main baseline (P0-b reward) and a reward-only variant with every optional term switched on
# (ref_record_env.py --n-per-kind 12 --reward-override "w_prox=0.5,prox_m=400,w_alt=0.3,w_idle=0.1,w_kill=3.0")
ALLTERMS_OUT = DEFAULT_OUT.parent / "env_allterms"
BASELINES = {"reward": DEFAULT_OUT, "reward_allterms": ALLTERMS_OUT}


@pytest.fixture(scope="module", params=list(BASELINES))
def ref(request):
    d = BASELINES[request.param]
    if not (d / "meta.json").exists():
        pytest.skip(f"no CPU baseline in {d}; run selfplay/gpu/ref_record_env.py first")
    meta, arrs, eps = load_ref(d)
    return request.param, meta, arrs, eps


def test_reason_codes_match_duel_batch():
    from selfplay.gpu import duel_batch as DB
    assert tuple(DB.REASONS) == RB.REASONS


def build_batch(arrs, eps):
    """Pad all rounds into (G, T) / (G, T + 1) arrays."""
    rows = [(k, i, e) for k in KINDS for i, e in enumerate(eps[k])]
    G = len(rows)
    T = max(e["T"] for _, _, e in rows)
    st = np.full((G, T + 1, 2, 10), np.nan)
    acc = np.zeros((G, T + 1, 7))
    phi = np.full((G, T + 1), np.nan)
    rew = np.full((G, T), np.nan)
    parts = np.full((G, T, 9), np.nan)
    prog = np.zeros((G, T))
    nt = np.zeros((G, T), dtype=np.int64)
    done = np.zeros((G, T), dtype=bool)
    valid = np.zeros((G, T), dtype=bool)
    seat_L = np.zeros(G, dtype=np.int64)
    reason = np.zeros(G, dtype=np.int64)
    winner = np.full(G, -1, dtype=np.int64)
    s_tot = np.zeros((G, 2))
    for g, (k, i, e) in enumerate(rows):
        a = arrs[k]
        n = e["T"]
        s, s1 = int(a["ep_start"][i]), int(a["ep_start1"][i])
        st[g, :n + 1] = a["st"][s1:s1 + n + 1]
        acc[g, :n + 1] = a["acc"][s1:s1 + n + 1]
        acc[g, n + 1:] = acc[g, n]
        st[g, n + 1:] = st[g, n]
        phi[g, :n + 1] = a["phi"][s1:s1 + n + 1]
        rew[g, :n] = a["reward"][s:s + n]
        parts[g, :n] = a["parts"][s:s + n]
        prog[g, :n] = a["prog"][s:s + n]
        nt[g, :n] = a["n_ticks"][s:s + n]
        done[g, :n] = a["done"][s:s + n]
        valid[g, :n] = True
        sl = "ab".index(e["learner_seat"])
        seat_L[g] = sl
        o = e["outcome"]
        reason[g] = REASON_CODE[o["reason"]]
        winner[g] = sl if o["result"] == 1 else (1 - sl if o["result"] == -1 else -1)
        s_tot[g, sl], s_tot[g, 1 - sl] = o["s_learner"], o["s_enemy"]
    return dict(rows=rows, G=G, T=T, st=st, acc=acc, phi=phi, rew=rew, parts=parts, prog=prog, nt=nt, done=done,
                valid=valid, seat_L=seat_L, reason=reason, winner=winner, s_tot=s_tot)


def st_dict(x: np.ndarray):
    """(G, 2, 10) ST_COLS -> seat-ordered state dict."""
    t = torch.from_numpy(np.ascontiguousarray(x))
    return {"pos": t[:, :, 0:3].contiguous(), "vel": t[:, :, 3:6].contiguous(), "psi": t[:, :, 6].contiguous(),
            "theta": t[:, :, 7].contiguous(), "alt_m": t[:, :, 8].contiguous()}


def acc_dict(x: np.ndarray):
    t = torch.from_numpy(np.ascontiguousarray(x))
    return {"t_att": t[:, 1:3].contiguous(), "t_g": t[:, 3:5].contiguous(), "sum_p_dt": t[:, 5:7].contiguous()}


def test_reward_parity(ref):
    name, meta, arrs, eps = ref
    B = build_batch(arrs, eps)
    cfg = load_env_config("straight", meta.get("reward_override", ""))
    assert load_env_config("snap", meta.get("reward_override", "")).reward == cfg.reward
    rb = RB.RewardBatch(cfg.reward, mode="exact")
    G, T = B["G"], B["T"]
    seat = torch.from_numpy(B["seat_L"])
    reason, winner = torch.from_numpy(B["reason"]), torch.from_numpy(B["winner"])
    s_tot = torch.from_numpy(B["s_tot"])
    state = rb.init_state(st_dict(B["st"][:, 0]), acc_dict(B["acc"][:, 0]), seat)
    phi0 = state.phi.numpy()
    assert np.array_equal(phi0, B["phi"][:, 0]), "opening potential"
    out_r = np.full((G, T), np.nan)
    out_p = np.full((G, T, 9), np.nan)
    out_phi = np.full((G, T), np.nan)
    crashed = np.zeros(G, dtype=bool)
    for k in range(T):
        v = torch.from_numpy(B["valid"][:, k])
        r, p, new = rb.step(state, st_dict(B["st"][:, k + 1]), acc_dict(B["acc"][:, k + 1]),
                            torch.from_numpy(B["nt"][:, k]), torch.from_numpy(B["done"][:, k]), reason, winner, s_tot,
                            seat, torch.from_numpy(B["prog"][:, k]))
        state = state.where(v, new)
        out_r[:, k], out_p[:, k], out_phi[:, k] = r.numpy(), p.numpy(), new.phi.numpy()
        if B["done"][:, k].any():
            _, cr = rb.terminal_reward(reason, winner, s_tot, seat, st_dict(B["st"][:, k + 1])["alt_m"])
            crashed |= cr.numpy() & B["done"][:, k]
    V = B["valid"]
    n_steps = int(V.sum())
    r_eq = (out_r == B["rew"]) & V
    p_eq = (out_p == B["parts"]).all(2) & V
    phi_eq = (out_phi == B["phi"][:, 1:]) & V
    r_rel = float(relerr(out_r[V], B["rew"][V]).max())
    p_rel = float(relerr(out_p[V], B["parts"][V]).max())
    # episode return and rp_* sums: sequential float sums, as the CPU env keeps them
    ret_eq, rp_eq, cr_eq = 0, 0, 0
    for g, (kind, i, e) in enumerate(B["rows"]):
        o = e["outcome"]
        n = e["T"]
        ret = 0.0
        for x in out_r[g, :n]:
            ret += float(x)
        ret_eq += ret == o["return"]
        sums = [0.0] * 9
        for row in out_p[g, :n]:
            for j in range(9):
                sums[j] += float(row[j])
        rp_eq += all(sums[j] == o["rp_" + nm] for j, nm in enumerate(REWARD_PART_NAMES))
        cr_eq += bool(crashed[g]) == bool(o["learner_crashed"])
    # curriculum coverage: pursuit scale f = progress / anneal (clipped) on running steps
    f = np.clip(B["prog"] / cfg.reward.pursuit_anneal_steps, 0.0, 1.0)
    run = V & ~B["done"]
    stages = {s: sum(1 for _, _, e in B["rows"] if e["stage"] == s) for s in STAGES}
    res = {
        "baseline": str(BASELINES[name].relative_to(REPO)).replace("\\", "/"), "reward_override": meta.get("reward_override", ""),
        "rounds": G, "steps": n_steps,
        "rounds_per_kind": {k: len(eps[k]) for k in KINDS}, "rounds_per_stage": stages,
        "running_steps_by_f": {"f=0": int((run & (f == 0)).sum()), "0<f<1": int((run & (f > 0) & (f < 1)).sum()),
                               "f=1": int((run & (f == 1)).sum())},
        "terminal_steps": int((V & B["done"]).sum()),
        "reward_bitwise_steps": int(r_eq.sum()), "parts_bitwise_steps": int(p_eq.sum()),
        "phi_bitwise_steps": int(phi_eq.sum()), "reward_max_rel_err": r_rel, "parts_max_rel_err": p_rel,
        "return_bitwise_rounds": int(ret_eq), "rp_sums_bitwise_rounds": int(rp_eq),
        "learner_crashed_equal_rounds": int(cr_eq),
        "nonzero_parts_steps": {nm: int(((B["parts"][:, :, j] != 0) & V).sum()) for j, nm in enumerate(REWARD_PART_NAMES)},
        "outcomes": {f"{r}/{res_}": sum(1 for _, _, e in B["rows"] if e["outcome"]["reason"] == r
                                         and e["outcome"]["result"] == res_)
                     for r in ("kill", "crash", "collision", "timeout", "void") for res_ in (1, -1, 0)},
    }
    res["outcomes"] = {k: v for k, v in res["outcomes"].items() if v}
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    (PARTS_DIR / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    assert r_rel <= 1e-9 and p_rel <= 1e-9, res
    assert int(phi_eq.sum()) == n_steps, res
    assert ret_eq == G and rp_eq == G and cr_eq == G, res
    assert all(v > 0 for v in res["running_steps_by_f"].values()) and all(v > 0 for v in stages.values())
    if name == "reward_allterms":
        assert all(res["nonzero_parts_steps"][p] > 0 for p in REWARD_PART_NAMES), res["nonzero_parts_steps"]


def test_reward_fast_cpu_close(ref):
    """fast mode (torch ops) on the same inputs: not bitwise, but close (sanity of the torch path)."""
    name, meta, arrs, eps = ref
    B = build_batch(arrs, eps)
    cfg = load_env_config("straight", meta.get("reward_override", ""))
    rb = RB.RewardBatch(cfg.reward, mode="fast")
    seat = torch.from_numpy(B["seat_L"])
    reason, winner, s_tot = torch.from_numpy(B["reason"]), torch.from_numpy(B["winner"]), torch.from_numpy(B["s_tot"])
    state = rb.init_state(st_dict(B["st"][:, 0]), acc_dict(B["acc"][:, 0]), seat)
    worst = 0.0
    for k in range(0, B["T"]):
        v = torch.from_numpy(B["valid"][:, k])
        r, p, new = rb.step(state, st_dict(B["st"][:, k + 1]), acc_dict(B["acc"][:, k + 1]),
                            torch.from_numpy(B["nt"][:, k]), torch.from_numpy(B["done"][:, k]), reason, winner, s_tot,
                            seat, torch.from_numpy(B["prog"][:, k]))
        state = state.where(v, new)
        m = B["valid"][:, k]
        worst = max(worst, float(np.abs(r.numpy()[m] - B["rew"][m, k]).max(initial=0.0)))
    assert worst < 1e-9, worst


def test_reward_cuda_graph(ref):
    """RewardBatch.step captured in a CUDA graph (static input buffers, RewardState.update_ in place)
    replays bit-identically to eager fast-CUDA steps over whole recorded rounds."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    name, meta, arrs, eps = ref
    if name != "reward":
        pytest.skip("one baseline is enough")
    B = build_batch(arrs, eps)
    cfg = load_env_config("straight")
    dev = "cuda"
    rb = RB.RewardBatch(cfg.reward, mode="fast")
    cu = lambda x: x.to(dev)
    seat = cu(torch.from_numpy(B["seat_L"]))
    reason, winner, s_tot = cu(torch.from_numpy(B["reason"])), cu(torch.from_numpy(B["winner"])), cu(torch.from_numpy(B["s_tot"]))
    st_all = cu(torch.from_numpy(np.nan_to_num(B["st"])))
    acc_all = cu(torch.from_numpy(B["acc"]))
    nt_all, done_all = cu(torch.from_numpy(B["nt"])), cu(torch.from_numpy(B["done"]))
    prog_all, val_all = cu(torch.from_numpy(B["prog"])), cu(torch.from_numpy(B["valid"]))
    sd = lambda x: {"pos": x[:, :, 0:3].contiguous(), "vel": x[:, :, 3:6].contiguous(), "psi": x[:, :, 6].contiguous(),
                    "theta": x[:, :, 7].contiguous(), "alt_m": x[:, :, 8].contiguous()}
    ad = lambda x: {"t_att": x[:, 1:3].contiguous(), "t_g": x[:, 3:5].contiguous(), "sum_p_dt": x[:, 5:7].contiguous()}
    s_st, s_acc = st_all[:, 1].clone(), acc_all[:, 1].clone()
    s_nt, s_done, s_prog, s_val = nt_all[:, 0].clone(), done_all[:, 0].clone(), prog_all[:, 0].clone(), val_all[:, 0].clone()

    def body(state):
        r, p, new = rb.step(state, sd(s_st), ad(s_acc), s_nt, s_done, reason, winner, s_tot, seat, s_prog)
        state.update_(s_val, new)
        return r, p

    eager = rb.init_state(sd(st_all[:, 0]), ad(acc_all[:, 0]), seat)
    gstate = rb.init_state(sd(st_all[:, 0]), ad(acc_all[:, 0]), seat)
    init = [x.clone() for x in (gstate.phi, gstate.t_att0, gstate.t_g0, gstate.p0)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            body(gstate)
    torch.cuda.current_stream().wait_stream(stream)
    for x, y in zip((gstate.phi, gstate.t_att0, gstate.t_g0, gstate.p0), init):
        x.copy_(y)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_r, s_p = body(gstate)
    n_eq = n = 0
    for k in range(B["T"]):
        for dst, src in ((s_st, st_all[:, k + 1]), (s_acc, acc_all[:, k + 1]), (s_nt, nt_all[:, k]),
                         (s_done, done_all[:, k]), (s_prog, prog_all[:, k]), (s_val, val_all[:, k])):
            dst.copy_(src)
        g.replay()
        r, p, new = rb.step(eager, sd(st_all[:, k + 1]), ad(acc_all[:, k + 1]), nt_all[:, k], done_all[:, k], reason,
                            winner, s_tot, seat, prog_all[:, k])
        eager = eager.where(val_all[:, k], new)
        v = val_all[:, k]
        n += int(v.sum())
        n_eq += int(((s_r == r) & (s_p == p).all(1) & v).sum())
    torch.cuda.synchronize()
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    (PARTS_DIR / "reward_cuda_graph.json").write_text(json.dumps({"steps": n, "bitwise_vs_eager": n_eq}), encoding="utf-8")
    assert n_eq == n
