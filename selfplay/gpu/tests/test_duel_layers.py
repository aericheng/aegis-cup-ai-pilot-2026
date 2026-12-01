"""6c-1 layer-by-layer parity of selfplay/gpu/duel_batch.py (+ policy_batch.py) against the CPU rounds.

Inputs are the states recorded on the CPU (selfplay/gpu/ref_record_duel.py replay of the 400 trace.py
rounds, selfplay/out/gpu/ref/games_full/...); each layer is fed those inputs and compared with the CPU's
own outputs.  mode "exact", CPU, float64.  Every layer, every round, every decision step (the 60 Hz layers:
every tick).  Discrete quantities must be equal; continuous ones bit-identical (the report prints max
abs differences anyway).

    layer        input (CPU record)                              compared with (CPU record)
    observation  ICD of both seats, tracker values, prev_u       44 float32 features of both seats
    policy       features                                        bins (both policies)
    decoding     bins                                            policy command; executed command at the
                                                                 decision ticks (guard / no guard)
    guard        ICD at every tick                               takeover flag, takeover command
    tracker      ICD at every tick (60 Hz state machine)         (t, t_att_own, t_threat_enemy) at decisions
    referee      both aircraft's states at every tick            accumulators at every decision tick and at
                                                                 the end, end tick, reason, winner, scores

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_duel_layers.py -q -s
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from arena.sim import OWN_ICD_PROPS  # noqa: E402
from selfplay.guard import GuardConfig  # noqa: E402
from selfplay.gpu import duel_batch as D  # noqa: E402
from selfplay.gpu import validate_duel as V  # noqa: E402
from selfplay.gpu.policy_batch import PolicyBatch  # noqa: E402
from selfplay.gpu.ref_record_duel import OWN10, REF_FIELDS  # noqa: E402

OPS = D.Ops(exact=True)
REPORT = {}


@pytest.fixture(scope="module")
def data():
    meta = json.loads((V.FULL_DIR / "results_full.json").read_text(encoding="utf-8"))
    games = meta["games"]
    rounds = []
    for g in games:
        z = np.load(V.FULL_DIR / f"{g['seat']}_{g['seed']}.npz")
        r = {k: z[k] for k in z.files}
        r["seat_L"] = 0 if g["seat"] == "a" else 1
        r["meta"] = g
        rounds.append(r)
    sides = {"L": D.SideSpec.from_npz(V.SNAP_L), "E": D.SideSpec.from_npz(V.SNAP_E)}
    dec = {k: D.ActionDecoder(s.nvec, s.throttle_levels, 1.5, "cpu", torch.float64) for k, s in sides.items()}
    return {"rounds": rounds, "dec": dec, "trace_cols": json.loads(
        (V.TRACE_DIR / "results.json").read_text(encoding="utf-8"))["cols"]}


def _side_of_seat(r, seat):
    return "L" if seat == r["seat_L"] else "E"


def _icd_from_own20(o20):
    """(N, 2, 20) own props of seats a, b -> (N, 2, 26) ICD of both seats (arena/sim.py icd_obs)."""
    own = o20.copy()
    own[..., 14] = -own[..., 14]
    enemy = o20[:, ::-1][..., [0, 1, 2, 6, 7, 8]]
    return np.concatenate([own, enemy], -1)


def _icd_from_own10(o10):
    """(N, 2, 10) OWN10 -> (N, 2, 26) ICD with the columns the guard / tracker read (others NaN)."""
    n = o10.shape[0]
    icd = np.full((n, 2, 26), np.nan)
    m = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8}
    for i_icd, i10 in m.items():
        icd[..., i_icd] = o10[..., i10]
    icd[..., 14] = -o10[..., 9]
    oth = o10[:, ::-1]
    for i_icd, i10 in zip((20, 21, 22, 23, 24, 25), (0, 1, 2, 6, 7, 8)):
        icd[..., i_icd] = oth[..., i10]
    return icd


def _t(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64)


# ------------------------------------------------------------------ observation
def test_icd_layer(data):
    """icd_from_obs on an F16Batch-style observation dict == arena's icd_obs layout."""
    bad = 0
    for r in data["rounds"][:50]:
        o20 = r["own20"]
        n = o20.shape[0]
        obs = {p: _t(np.concatenate([o20[:, 0, i], o20[:, 1, i]])) for i, p in enumerate(OWN_ICD_PROPS)}
        partner = (torch.arange(2 * n) + n) % (2 * n)
        icd = D.icd_from_obs(obs, partner).numpy()
        ref = _icd_from_own20(o20)
        bad += int((icd != np.concatenate([ref[:, 0], ref[:, 1]])).sum())
    assert bad == 0


def test_observation_layer(data):
    n_rows, n_bad, max_abs = 0, 0, 0.0
    worst = None
    for r in data["rounds"]:
        icd = _icd_from_own20(r["own20"])                        # (D, 2, 26)
        Dn = icd.shape[0]
        prev = np.zeros((Dn, 2, 4))
        prev[0, :, 3] = 0.5
        for s in (0, 1):
            sem, _ = data["dec"][_side_of_seat(r, s)](torch.as_tensor(r["bins"][:, s].astype(np.int64)))
            prev[1:, s] = sem.numpy()[:-1]
        trk = r["trk"]
        x = lambda a: _t(a.reshape(2 * Dn, *a.shape[2:]) if a.ndim > 2 else a.reshape(2 * Dn))
        f = D.features(OPS, x(icd), x(trk[..., 1]), x(trk[..., 2]), x(trk[..., 0]), x(prev), 300.0).numpy()
        ref = r["feat"].reshape(2 * Dn, 44)
        eq = f == ref
        n_rows += 2 * Dn
        n_bad += int((~eq.all(1)).sum())
        if not eq.all():
            d = float(np.abs(f.astype(np.float64) - ref).max())
            if d > max_abs:
                max_abs, worst = d, (r["meta"]["seat"], r["meta"]["seed"], np.nonzero(~eq)[1][:5].tolist())
    REPORT["observation"] = {"rows": n_rows, "rows_not_bit_exact": n_bad, "max_abs": max_abs, "worst": worst}
    assert n_bad == 0, REPORT["observation"]


# ------------------------------------------------------------------ policy
def test_policy_layer(data):
    out = {}
    for side, snap in (("L", V.SNAP_L), ("E", V.SNAP_E)):
        feats, bins = [], []
        for r in data["rounds"]:
            s = r["seat_L"] if side == "L" else 1 - r["seat_L"]
            feats.append(r["feat"][:, s])
            bins.append(r["bins"][:, s])
        F = np.concatenate(feats)
        B = np.concatenate(bins).astype(np.int64)
        pe = PolicyBatch(snap, mode="exact")
        be = pe.act(torch.as_tensor(F)).numpy()
        pf = PolicyBatch(snap, mode="fast")       # plain torch (CPU) for information only
        bf = pf.act(torch.as_tensor(F)).numpy()
        out[side] = {"rows": int(len(F)), "exact_rows_not_equal": int((~(be == B).all(1)).sum()),
                     "exact_fallback_rows": pe.n_fallback,
                     "fast_cpu_rows_not_equal": int((~(bf == B).all(1)).sum())}
    REPORT["policy"] = out
    assert all(v["exact_rows_not_equal"] == 0 for v in out.values()), out


# ------------------------------------------------------------------ decoding
def test_decoding_layer(data):
    cols = data["trace_cols"]
    cu = {s: [cols.index(f"{s}_u_{a}") for a in ("ail", "elev", "rud", "thr")] for s in ("L", "E")}
    ci = {s: cols.index(f"{s}_thr_intent") for s in ("L", "E")}
    gc = GuardConfig()
    n_dec, bad_intent, bad_exec, n_guard_dec, bad_thr_int = 0, 0, 0, 0, 0
    for r in data["rounds"]:
        k = r["dec_k"]
        g_at = r["guard"][k]                                         # (D, 2) guard at the decision tick
        # guard commands at the decision ticks: index into gcmd (np.nonzero(guard) order)
        gi = np.cumsum(r["guard"].reshape(-1)) - 1
        gcmd = np.full((len(k), 2, 4), np.nan)
        for s in (0, 1):
            sel = g_at[:, s]
            gcmd[sel, s] = r["gcmd"][gi[k[sel] * 2 + s]]
        for s in (0, 1):
            side = _side_of_seat(r, s)
            _, srf = data["dec"][side](torch.as_tensor(r["bins"][:, s].astype(np.int64)))
            srf = srf.numpy()
            bad_intent += int((~(srf == r["intent"][:, s]).all(1)).sum())
            exe = np.where(g_at[:, s:s + 1], gcmd[:, s], srf)
            bad_exec += int((~(exe == r["S"][:, cu[side]]).all(1)).sum())
            bad_thr_int += int((srf[:, 3] != r["S"][:, ci[side]]).sum())
            n_guard_dec += int(g_at[:, s].sum())
        n_dec += 2 * len(k)
    REPORT["decoding"] = {"decisions": n_dec, "guard_at_decision": n_guard_dec, "intent_not_equal": bad_intent,
                          "executed_not_equal": bad_exec, "thr_intent_not_equal": bad_thr_int}
    assert bad_intent == 0 and bad_exec == 0 and bad_thr_int == 0, REPORT["decoding"]


# ------------------------------------------------------------------ guard
def test_guard_layer(data):
    gc = GuardConfig()
    n, bad_flag, bad_cmd, n_act = 0, 0, 0, 0
    for r in data["rounds"]:
        T = r["guard"].shape[0]
        icd = _icd_from_own10(r["own10"][:T])                       # ticks 0..T-1
        act, cmd = D.guard_command(OPS, _t(icd.reshape(2 * T, 26)), gc)
        act = act.numpy().reshape(T, 2)
        cmd = cmd.numpy().reshape(T, 2, 4)
        bad_flag += int((act != r["guard"]).sum())
        sel = r["guard"]
        bad_cmd += int((~(cmd[sel] == r["gcmd"]).all(1)).sum())
        n += 2 * T
        n_act += int(sel.sum())
    REPORT["guard"] = {"ticks": n, "takeover_ticks": n_act, "flag_not_equal": bad_flag, "cmd_not_equal": bad_cmd}
    assert bad_flag == 0 and bad_cmd == 0, REPORT["guard"]


# ------------------------------------------------------------------ tracker and referee (time-major)
def _padded_own10(rounds):
    Tmax = max(r["own10"].shape[0] for r in rounds)
    out = np.empty((Tmax, len(rounds), 2, 10))
    for i, r in enumerate(rounds):
        o = r["own10"]
        out[:len(o), i] = o
        out[len(o):, i] = o[-1]
    return out


def test_tracker_layer(data):
    rounds = data["rounds"]
    R = len(rounds)
    T = np.array([r["guard"].shape[0] for r in rounds])            # steps per round
    o10 = _padded_own10(rounds)
    t = torch.zeros(2 * R, dtype=torch.float64)
    att, thr = t.clone(), t.clone()
    dec_ref = [r["trk"] for r in rounds]
    n_cmp, n_bad = 0, 0
    worst = None
    # decision 0: tracker untouched
    for i, r in enumerate(rounds):
        n_bad += int((r["trk"][0] != 0.0).sum())
    for k in range(1, int(T.max())):
        live = torch.as_tensor(np.concatenate([k < T, k < T]))
        icd = _icd_from_own10(o10[k])                                 # (R, 2, 26)
        icd = _t(np.concatenate([icd[:, 0], icd[:, 1]]))
        tn, an, hn = D.tracker_update(OPS, icd, t, att, thr, 1.0 / 60.0, 5.0)
        t, att, thr = torch.where(live, tn, t), torch.where(live, an, att), torch.where(live, hn, thr)
        if k % 6 == 0:
            m = k // 6
            sel = np.nonzero(k < T)[0]
            ours = torch.stack([t, att, thr], 1).numpy()
            ours = np.stack([ours[:R], ours[R:]], 1)                  # (R, 2, 3)
            for i in sel:
                ref = dec_ref[i][m]
                ok = ours[i] == ref
                n_cmp += 1
                if not ok.all():
                    n_bad += 1
                    if worst is None:
                        worst = (rounds[i]["meta"]["seat"], rounds[i]["meta"]["seed"], m, ours[i].tolist(), ref.tolist())
    REPORT["tracker"] = {"decision_rows": n_cmp, "rows_not_bit_exact": n_bad, "first": worst}
    assert n_bad == 0, REPORT["tracker"]


def test_referee_layer(data):
    rounds = data["rounds"]
    R = len(rounds)
    T = np.array([r["guard"].shape[0] for r in rounds])
    o10 = _padded_own10(rounds)
    cfg = V.DuelBatch.__init__.__globals__["ArenaConfig"](round_seconds=300.0, opening_preset="host_1008")
    rb = D.RefereeBatch(OPS, cfg, R, torch.device("cpu"), torch.float64)
    idx = {n: i for i, n in enumerate(OWN10)}
    end_tick = np.full(R, -1)
    n_cmp, n_bad, worst = 0, 0, None

    def ref_matrix():
        f = rb.ref
        cols = [f["t"], f["t_att"][:, 0], f["t_att"][:, 1], f["t_g"][:, 0], f["t_g"][:, 1], f["sum_p_dt"][:, 0],
                f["sum_p_dt"][:, 1], f["sum_p_raw"][:, 0], f["sum_p_raw"][:, 1], f["attack_adv"][:, 0],
                f["attack_adv"][:, 1], f["position_adv"][:, 0], f["position_adv"][:, 1], f["max_g"][:, 0],
                f["max_g"][:, 1]]
        return torch.stack(cols, 1).numpy()

    assert len(REF_FIELDS) == 15
    for k in range(1, int(T.max()) + 1):
        o = o10[k]
        obs = {p: _t(np.concatenate([o[:, 0, idx[p]], o[:, 1, idx[p]]])) for p in OWN10}
        obs["position/h-sl-meters"] = obs["position/h-sl-ft"] * 0.3048   # = JSBSim's (checked by the recorder)
        st = D.aircraft_states(OPS, obs, R)
        live = ~rb.done
        fin = rb.step(st, live, torch.zeros(R, dtype=torch.bool))
        end_tick[fin.numpy()] = k
        if k % 6 == 0 or fin.any():
            M = ref_matrix()
            for i in range(R):
                if k % 6 == 0 and k < T[i]:
                    ref = rounds[i]["ref"][k // 6]
                elif k == T[i]:
                    ref = rounds[i]["ref"][-1]
                else:
                    continue
                n_cmp += 1
                if not np.array_equal(M[i], ref):
                    n_bad += 1
                    if worst is None:
                        j = np.nonzero(M[i] != ref)[0]
                        worst = (rounds[i]["meta"]["seat"], rounds[i]["meta"]["seed"], k,
                                 [REF_FIELDS[x] for x in j], float(np.abs(M[i, j] - ref[j]).max()))
        if bool(rb.done.all()):
            break
    sc = rb.scores()["s_total"].numpy()
    bad_end, bad_reason, bad_winner, bad_score = 0, 0, 0, 0
    for i, r in enumerate(rounds):
        g = r["meta"]
        bad_end += int(end_tick[i] != T[i])
        bad_reason += int(D.REASONS[int(rb.reason[i])] != g["reason"])
        w = {0: "a", 1: "b", -1: None}[int(rb.winner[i])]
        bad_winner += int(w != g["winner"])
        bad_score += int(sc[i, 0] != g["scores"]["a"]["s_total"]) + int(sc[i, 1] != g["scores"]["b"]["s_total"])
    REPORT["referee"] = {"rows": n_cmp, "rows_not_bit_exact": n_bad, "first": worst, "end_tick_not_equal": bad_end,
                         "reason_not_equal": bad_reason, "winner_not_equal": bad_winner,
                         "s_total_not_equal": bad_score}
    assert n_bad == 0 and bad_end == 0 and bad_reason == 0 and bad_winner == 0 and bad_score == 0, REPORT["referee"]


def test_report():
    print()
    print(json.dumps(REPORT, indent=1, default=str))
    out = REPO / "selfplay" / "out" / "gpu" / "port" / "duel_parts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "layers.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8", newline="\n")
