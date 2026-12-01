"""6b-3 closed-loop validation of selfplay/gpu/f16_batch.py against CPU JSBSim (HostPlant).

Parts (each writes selfplay/out/gpu/port/closed_loop_parts/<part>__<config>.json):
    rollout191  BRIEF item 3: all 191 reference runs (selfplay/out/gpu/ref/runs) from row 0,
                commands only; per-quantity errors, bit-exact rows, error growth.  With
                config exact-cpu-f64 it also stores the (a) start-state snapshots.
    a           PLAN 4.3 (a) short-range error per bin (27 bins, 2 unreachable): >= 200 starts
                per bin, 1 s forward from the start state.
    b           PLAN 4.3 (b) envelope: 4 altitudes x 2 throttles x 3 pulls, bank-hold turn, 30 s.
    c           PLAN 4.3 (c) 200 open-loop random manoeuvres x 10 s.
    d           PLAN 4.3 (d) 50 full games x 300 s of recorded policy commands (record only).
    throughput  BRIEF item 5 (fast mode, CUDA).
Configs: exact-cpu-f64 (mode exact), fast-cuda-f64, fast-cuda-f32 (mode fast).
``--report`` assembles closed_loop.md / closed_loop.json from the part files.

Fixed seeds everywhere (start selection SEED_A, scripts in closed_loop_scripts.py); the CPU
references of (b)(c)(d) are recorded by selfplay/gpu/ref_record_closed_loop.py.

Definitions (fixed before looking at any result):
    position error  |ECEF_ours - ECEF_ref| (ft)
    attitude error  rotation angle of R_ours^T R_ref, R = local-to-body DCM from (phi, theta, psi) (deg)
    G error         |n-pilot-z_ours - n-pilot-z_ref| / max(|n-pilot-z_ref|, 1 g)
    (a): per start the maximum over the 60 steps of the 1-s window; per bin the 99th percentile.
    (c): per trajectory the maximum position error over the 10 s; median over the 200;
         "diverged" = any non-finite value, crash-flag mismatch, or position error > 1,000 ft.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from selfplay.gpu import closed_loop_scripts as CS  # noqa: E402
from selfplay.gpu import row0_provider as R0  # noqa: E402
from selfplay.gpu.f16_batch import F16Batch, tree_cat, tree_take, tree_to  # noqa: E402

REF_DIR = REPO / "selfplay/out/gpu/ref/runs"
IC_HIST = REPO / "selfplay/out/gpu/ref/runs_extra/eom/ic_history.npz"
CL_DIR = REPO / "selfplay/out/gpu/ref/runs_extra/closed_loop"
PARTS = REPO / "selfplay/out/gpu/port/closed_loop_parts"
ROW0_CACHE = CL_DIR / "row0_cache.npz"
CONFIGS = {"exact-cpu-f64": ("exact", "cpu", torch.float64),
           "fast-cuda-f64": ("fast", "cuda", torch.float64),
           "fast-cuda-f32": ("fast", "cuda", torch.float32)}
SEED_A = 4301
A_PER_BIN = 250
A_STEPS = 60

MAIN_Q = ["position/lat-gc-rad", "position/long-gc-rad", "position/h-sl-ft",
          "attitude/phi-rad", "attitude/theta-rad", "attitude/psi-rad",
          "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
          "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
          "accelerations/n-pilot-z-norm"]
EXTRA_Q = ["aero/alpha-rad", "aero/beta-rad", "velocities/mach", "velocities/vc-kts",
           "fcs/aileron-pos-rad", "fcs/elevator-pos-rad", "fcs/rudder-pos-rad", "fcs/left-aileron-pos-rad",
           "fcs/flaperon-mix-rad", "fcs/lef-pos-rad",
           "propulsion/engine/n1", "propulsion/engine/n2", "propulsion/engine/thrust-lbs"]
AUX_Q = ["position/ecef-x-ft", "position/ecef-y-ft", "position/ecef-z-ft",
         "velocities/vt-fps", "flight-path/psi-gt-rad", "velocities/v-north-fps", "velocities/v-east-fps",
         "velocities/v-down-fps", "fcs/throttle-pos-norm"]
CMP_Q = MAIN_Q + EXTRA_Q
STORE_Q = CMP_Q + AUX_Q
WRAP_Q = {"attitude/phi-rad", "attitude/psi-rad", "flight-path/psi-gt-rad", "position/long-gc-rad"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ reference data
def load_ref191() -> List[Dict]:
    ich = np.load(IC_HIST)
    names = [str(x) for x in ich["names"]]
    out = []
    for f in sorted(REF_DIR.glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        cols = [str(c) for c in d["cols"]]
        X = d["X"]
        meta = json.loads(str(d["meta"]))
        idx = [cols.index(q) for q in STORE_Q]
        i = names.index(f.stem)
        hid = {"hidden/vi_ic": ich["vi_ic"][i], "hidden/a_ic": ich["uidot_ic"][i],
               "hidden/r_ic": ich["r_ic"][i], "hidden/pqri_ic": ich["pqri_ic"][i]}
        out.append({"name": f.stem, "ref": np.ascontiguousarray(X[:, idx]), "cmd": d["cmd"],
                    "row0": {n: X[0, cols.index(n)] for n in R0.ROW0_NAMES}, "hidden": hid,
                    "init": meta["init"], "bins_src": X[:, [cols.index("aero/alpha-deg"), cols.index("velocities/mach"),
                                                          cols.index("position/h-sl-ft")]]})
        del X
    return out


def provider() -> R0.Row0Provider:
    return R0.Row0Provider(cache_path=str(ROW0_CACHE), verify=True)


def init_for(prov: R0.Row0Provider, ics: Sequence[Dict]) -> Dict[str, np.ndarray]:
    init = prov.batch(ics)
    if prov.n_built:
        prov.save()
    return init


def check_provider_vs_record(refs, init) -> Dict:
    """Row-0 values and hidden values from the provider vs the recorded row 0 and ic_history."""
    bad_rows, bad_hidden = [], []
    for j, r in enumerate(refs):
        if any(not (init[n][j] == r["row0"][n]) for n in R0.ROW0_NAMES):
            bad_rows.append(r["name"])
        if any(not np.array_equal(init[k][j], v) for k, v in r["hidden"].items()):
            bad_hidden.append(r["name"])
    return {"n": len(refs), "row0_bit_exact": len(refs) - len(bad_rows), "hidden_bit_exact": len(refs) - len(bad_hidden),
            "bad_rows": bad_rows, "bad_hidden": bad_hidden}


def load_cl_suite(suite: str) -> List[Dict]:
    out = []
    for f in sorted((CL_DIR / suite).glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        cols = [str(c) for c in d["cols"]]
        meta = json.loads(str(d["meta"]))
        out.append({"name": f.stem, "ref": np.ascontiguousarray(d["X"][:, [cols.index(q) for q in STORE_Q]]),
                    "cmd": d["cmd"], "meta": meta, "init": meta["init"]})
    return out


# ------------------------------------------------------------------ simulation
def make_sim(config: str, n: int) -> F16Batch:
    mode, dev, dt = CONFIGS[config]
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    return F16Batch(n, device=dev, dtype=dt, mode=mode)


def rollout(sim: F16Batch, lengths: Sequence[int], cmd_pad: Optional[np.ndarray] = None,
            cmd_fn: Optional[Callable] = None, snap: Optional[Dict[int, set]] = None,
            store: Sequence[str] = STORE_Q, compact: bool = True):
    """Run the batch (already reset / set_state) for max(lengths)-1 steps.
    cmd_pad (T, B, 4) numpy, or cmd_fn(k, obs, active_idx) -> (b, 4) tensor.
    Returns ours: list of (L_j, len(store)) arrays (row 0 = current obs), crashed (B,), bad (B,),
    snapshots {(j, k): (state, obs)} for snap = {j: {k, ...}}."""
    B = len(lengths)
    lengths = np.asarray(lengths)
    ours = [np.full((int(L), len(store)), np.nan) for L in lengths]
    crashed = np.zeros(B, bool)
    bad = np.zeros(B, bool)
    active = np.arange(B)            # run index of each batch position

    def grab(k):
        ob = sim.observe()
        M = torch.stack([ob[q] for q in store], 1).to("cpu", torch.float64).numpy()
        cr = ob["crashed"].to("cpu").numpy() > 0.5
        bd = ob["bad"].to("cpu").numpy() > 0.5
        for p, j in enumerate(active):
            if k < lengths[j]:
                ours[j][k] = M[p]
                crashed[j] = cr[p]
                bad[j] = bd[p]
        return ob

    snaps = {}

    def take_snaps(k):
        if not snap:
            return
        for p, j in enumerate(active):
            if k in snap.get(int(j), ()):
                idx = torch.tensor([p], device=sim.device)
                snaps[(int(j), k)] = (tree_take(sim.state, idx), {q: v[idx].clone() for q, v in sim.observe().items()})

    grab(0)
    take_snaps(0)
    T = int(lengths.max())
    for k in range(1, T):
        if compact:
            keep = lengths[active] > k
            if keep.sum() < 0.7 * len(active) and keep.any():
                pidx = torch.as_tensor(np.nonzero(keep)[0], device=sim.device)
                st = tree_take(sim.state, pidx)
                ob = {q: v[pidx].clone() for q, v in sim.observe().items()}
                sim.set_state(st, ob)
                active = active[keep]
        if cmd_fn is not None:
            c = cmd_fn(k, sim.observe(), active)
        else:
            c = torch.as_tensor(cmd_pad[k, active])
        c = torch.nan_to_num(torch.as_tensor(c, dtype=torch.float64), nan=0.0)
        sim.step(c)
        grab(k)
        take_snaps(k)
    return ours, crashed, bad, snaps


def pad_cmds(cases) -> np.ndarray:
    T = max(len(c["cmd"]) for c in cases)
    P = np.zeros((T, len(cases), 4))
    for j, c in enumerate(cases):
        P[:len(c["cmd"]), j] = np.nan_to_num(c["cmd"], nan=0.0)
    return P


# ------------------------------------------------------------------ error metrics
def _qi(q):
    return STORE_Q.index(q)


def dcm(phi, th, psi):
    cph, sph, cth, sth, cps, sps = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    R = np.empty(phi.shape + (3, 3))
    R[..., 0, 0] = cth * cps; R[..., 0, 1] = cth * sps; R[..., 0, 2] = -sth
    R[..., 1, 0] = sph * sth * cps - cph * sps; R[..., 1, 1] = sph * sth * sps + cph * cps; R[..., 1, 2] = sph * cth
    R[..., 2, 0] = cph * sth * cps + sph * sps; R[..., 2, 1] = cph * sth * sps - sph * cps; R[..., 2, 2] = cph * cth
    return R


def errors(ours: np.ndarray, ref: np.ndarray) -> Dict[str, np.ndarray]:
    """Row-wise position (ft), attitude (deg), G (relative) errors."""
    ecef = [_qi(f"position/ecef-{a}-ft") for a in "xyz"]
    pos = np.sqrt(((ours[:, ecef] - ref[:, ecef]) ** 2).sum(1))
    e = [_qi(f"attitude/{a}-rad") for a in ("phi", "theta", "psi")]
    Ro = dcm(*(ours[:, i] for i in e))
    Rr = dcm(*(ref[:, i] for i in e))
    # rotation angle of Ro^T Rr: |Ro - Rr|_F = 2*sqrt(2)*sin(angle/2) (accurate for small angles)
    fro = np.sqrt(((Ro - Rr) ** 2).sum((1, 2)))
    att = np.degrees(2.0 * np.arcsin(np.clip(fro / (2.0 * math.sqrt(2.0)), 0.0, 1.0)))
    nz = _qi("accelerations/n-pilot-z-norm")
    g = np.abs(ours[:, nz] - ref[:, nz]) / np.maximum(np.abs(ref[:, nz]), 1.0)
    return {"pos_ft": pos, "att_deg": att, "g_rel": g}


def qdiff(ours, ref):
    d = ours - ref
    for q in WRAP_Q:
        i = _qi(q)
        d[:, i] = (d[:, i] + math.pi) % (2 * math.pi) - math.pi
        d[:, i] = np.where(ours[:, i] == ref[:, i], 0.0, d[:, i])
    return d


# ------------------------------------------------------------------ part: rollout191
def part_rollout191(config: str, with_snapshots: bool) -> Dict:
    refs = load_ref191()
    log(f"loaded {len(refs)} reference runs")
    prov = provider()
    init = init_for(prov, [r["init"] for r in refs])
    pchk = check_provider_vs_record(refs, init)
    log("provider vs record:", {k: v for k, v in pchk.items() if not k.startswith("bad")})
    snap_plan, starts = None, None
    if with_snapshots:
        starts = choose_a_starts(refs)
        snap_plan = {}
        for s in starts:
            snap_plan.setdefault(s["run"], set()).add(s["row"])
    sim = make_sim(config, len(refs))
    if config == "exact-cpu-f64":
        sim.reset(init)
    else:
        sim.reset(init)
    t0 = time.time()
    ours, crashed, bad, snaps = rollout(sim, [len(r["ref"]) for r in refs], cmd_pad=pad_cmds(refs), snap=snap_plan)
    wall = time.time() - t0
    log(f"rollout done in {wall:.1f} s")
    res = rollout_stats(refs, ours)
    res.update({"config": config, "provider_check": pchk, "wall_s": wall,
                "crashed": int(crashed.sum()), "bad": int(bad.sum())})
    if with_snapshots:
        keys = [(s["run"], s["row"]) for s in starts]
        states = [snaps[k][0] for k in keys]
        obs = [snaps[k][1] for k in keys]
        torch.save({"starts": starts, "state": tree_cat(states),
                    "obs": {q: torch.cat([o[q] for o in obs]) for q in obs[0]}},
                   PARTS / "a_start_states.pt")
        res["a_snapshots"] = len(keys)
    return res


def rollout_stats(refs, ours) -> Dict:
    nQ = len(CMP_Q)
    allref = np.concatenate([r["ref"][1:, :nQ] for r in refs])
    scale = np.percentile(np.abs(allref), 95, axis=0)
    scale = np.where(scale > 0, scale, np.abs(allref).max(0))
    scale = np.where(scale > 0, scale, 1.0)
    del allref
    per_q = {q: {"max_abs": 0.0, "max_rel": 0.0, "n_equal": 0, "worst": None} for q in CMP_Q}
    n_rows = 0
    n_bit = 0
    first_any = []
    growth = {}
    marks = {"1s": 60, "10s": 600, "60s": 3600, "300s": 18000}
    for key in marks:
        growth[key] = {"n_runs": 0, "pos_ft_max": 0.0, "pos_ft_median": None, "att_deg_max": 0.0, "g_rel_max": 0.0,
                       "q_abs_max": {q: 0.0 for q in CMP_Q}, "_pos": []}
    curve = np.zeros(max(len(r["ref"]) for r in refs))
    for j, r in enumerate(refs):
        O, X = ours[j][1:], r["ref"][1:]
        d = qdiff(O, X)[:, :nQ]
        eq = (O[:, :nQ] == X[:, :nQ]) | (d == 0.0)
        a = np.abs(d)
        rel = a / (np.abs(X[:, :nQ]) + scale * 1e-9)
        n_rows += len(X)
        rowbit = eq.all(1)
        n_bit += int(rowbit.sum())
        if not rowbit.all():
            k0 = int(np.argmin(rowbit))
            first_any.append({"run": r["name"], "row": k0 + 1,
                              "quantities": [CMP_Q[i] for i in np.nonzero(~eq[k0])[0]][:8]})
        for i, q in enumerate(CMP_Q):
            pq = per_q[q]
            pq["n_equal"] += int(eq[:, i].sum())
            m = int(np.nanargmax(a[:, i])) if np.isfinite(a[:, i]).any() else 0
            if a[m, i] > pq["max_abs"]:
                pq["max_abs"] = float(a[m, i])
                pq["worst"] = f"{r['name']}:{m + 1}"
            pq["max_rel"] = max(pq["max_rel"], float(np.nanmax(rel[:, i])))
        e = errors(O, X)
        curve[1:len(X) + 1] = np.maximum(curve[1:len(X) + 1], e["pos_ft"])
        for key, row in marks.items():
            if len(r["ref"]) > row:
                gk = growth[key]
                gk["n_runs"] += 1
                gk["_pos"].append(float(e["pos_ft"][row - 1]))
                gk["pos_ft_max"] = max(gk["pos_ft_max"], float(e["pos_ft"][row - 1]))
                gk["att_deg_max"] = max(gk["att_deg_max"], float(e["att_deg"][row - 1]))
                gk["g_rel_max"] = max(gk["g_rel_max"], float(e["g_rel"][row - 1]))
                for i, q in enumerate(CMP_Q):
                    gk["q_abs_max"][q] = max(gk["q_abs_max"][q], float(a[row - 1, i]))
    for gk in growth.values():
        gk["pos_ft_median"] = float(np.median(gk["_pos"])) if gk["_pos"] else None
        del gk["_pos"]
    for i, q in enumerate(CMP_Q):
        per_q[q]["bit_frac"] = per_q[q]["n_equal"] / n_rows
        per_q[q]["scale_p95"] = float(scale[i])
    first_any.sort(key=lambda x: x["row"])
    return {"n_runs": len(refs), "n_rows": n_rows, "n_rows_bit_exact": n_bit, "bit_frac": n_bit / n_rows,
            "per_quantity": per_q, "growth": growth, "first_differences": first_any[:20],
            "n_runs_not_bit_exact": len(first_any),
            "pos_err_curve_max_ft": {str(t): float(curve[min(t * 60, len(curve) - 1)]) for t in (1, 5, 10, 30, 60, 120, 300)}}


# ------------------------------------------------------------------ part a
def bin_of(alpha_deg, mach, h_ft):
    ia = np.digitize(alpha_deg, [10.0, 20.0])
    im = np.digitize(mach, [0.4, 0.8])
    ih = np.digitize(h_ft * 0.3048, [1000.0, 5000.0])
    return ia * 9 + im * 3 + ih


def bin_label(b):
    ia, im, ih = b // 9, (b // 3) % 3, b % 3
    return (["a<10", "a10-20", "a>20"][ia], ["M<0.4", "M0.4-0.8", "M>0.8"][im], ["h<1km", "h1-5km", "h>5km"][ih])


def choose_a_starts(refs) -> List[Dict]:
    """A_PER_BIN starts per bin (fewer if the bin has fewer candidate rows), spread
    round-robin over the runs that visit the bin, random rows (seed SEED_A)."""
    rng = np.random.default_rng(SEED_A)
    cand = {b: {} for b in range(27)}
    for j, r in enumerate(refs):
        B = r["bins_src"]
        L = len(B)
        rows = np.arange(1, L - A_STEPS)
        if len(rows) == 0:
            continue
        bb = bin_of(B[rows, 0], B[rows, 1], B[rows, 2])
        for b in np.unique(bb):
            cand[int(b)][j] = rows[bb == b]
    starts = []
    for b in range(27):
        runs = sorted(cand[b])
        if not runs:
            continue
        pools = {j: rng.permutation(cand[b][j]).tolist() for j in runs}
        order = rng.permutation(runs).tolist()
        picked = []
        while len(picked) < A_PER_BIN and any(pools[j] for j in order):
            for j in order:
                if pools[j] and len(picked) < A_PER_BIN:
                    picked.append((j, int(pools[j].pop())))
        for j, row in picked:
            starts.append({"bin": b, "run": j, "row": row, "name": refs[j]["name"]})
    return starts


def part_a(config: str) -> Dict:
    refs = load_ref191()
    snap = torch.load(PARTS / "a_start_states.pt", weights_only=False)
    starts = snap["starts"]
    sim = make_sim(config, len(starts))
    sim.set_state(snap["state"], snap["obs"])
    lengths = [A_STEPS + 1] * len(starts)
    P = np.zeros((A_STEPS + 1, len(starts), 4))
    for p, s in enumerate(starts):
        P[1:, p] = refs[s["run"]]["cmd"][s["row"] + 1:s["row"] + 1 + A_STEPS]
    t0 = time.time()
    ours, crashed, bad, _ = rollout(sim, lengths, cmd_pad=P, compact=False)
    wall = time.time() - t0
    # start-state check: obs of the start row vs the reference row
    start_bit = sum(int(np.array_equal(ours[p][0, :len(CMP_Q)], refs[s["run"]]["ref"][s["row"], :len(CMP_Q)]))
                    for p, s in enumerate(starts))
    per = {"pos_ft": [], "att_deg": [], "g_rel": []}
    for p, s in enumerate(starts):
        X = refs[s["run"]]["ref"][s["row"] + 1:s["row"] + 1 + A_STEPS]
        e = errors(ours[p][1:], X)
        for k in per:
            per[k].append(float(np.max(e[k])))
    per = {k: np.array(v) for k, v in per.items()}
    bins = np.array([s["bin"] for s in starts])
    table = []
    ok_all = True
    for b in range(27):
        m = bins == b
        if not m.any():
            table.append({"bin": b, "label": bin_label(b), "n": 0, "reachable": False})
            continue
        row = {"bin": b, "label": bin_label(b), "n": int(m.sum()),
               "n_runs": len({starts[i]["run"] for i in np.nonzero(m)[0]}),
               "pos_ft_p99": float(np.percentile(per["pos_ft"][m], 99)),
               "att_deg_p99": float(np.percentile(per["att_deg"][m], 99)),
               "g_rel_p99": float(np.percentile(per["g_rel"][m], 99)),
               "pos_ft_max": float(per["pos_ft"][m].max()),
               "att_deg_max": float(per["att_deg"][m].max()), "g_rel_max": float(per["g_rel"][m].max())}
        row["pass"] = bool(row["n"] >= 200 and row["pos_ft_p99"] <= 3.0 and row["att_deg_p99"] <= 0.5
                           and row["g_rel_p99"] <= 0.015)
        ok_all &= row["pass"]
        table.append(row)
    nonfinite = int(sum(not np.isfinite(o).all() for o in ours))
    return {"config": config, "n_starts": len(starts), "start_obs_bit_exact": start_bit, "bins": table,
            "pass": bool(ok_all and nonfinite == 0), "nonfinite_runs": nonfinite, "wall_s": wall,
            "crashed": int(crashed.sum()), "bad": int(bad.sum())}


# ------------------------------------------------------------------ part b
def part_b(config: str) -> Dict:
    cases = load_cl_suite("envelope")
    grid = {CS.envelope_name(p): p for p in CS.envelope_grid()}
    prov = provider()
    init = init_for(prov, [c["init"] for c in cases])
    sim = make_sim(config, len(cases))
    sim.reset(init)
    ps = [grid[c["name"]] for c in cases]
    dev, dt = sim.device, sim.dtype
    thr = torch.tensor([p["throttle"] for p in ps], dtype=dt, device=dev)
    pull = torch.tensor([p["pull"] for p in ps], dtype=dt, device=dev)
    bank = torch.tensor([p["bank_deg"] for p in ps], dtype=dt, device=dev)
    held = {"c": None}

    def cmd_fn(k, obs, active):
        if (k - 1) % CS.DECISION_STEPS == 0:
            t = torch.full_like(thr, (k - 1) * CS.DT)
            held["c"] = CS.turn_command(t, obs["attitude/phi-rad"], thr, pull, bank)
        return held["c"]

    lengths = [len(c["ref"]) for c in cases]
    t0 = time.time()
    ours, crashed, bad, _ = rollout(sim, lengths, cmd_fn=cmd_fn, compact=False)
    wall = time.time() - t0
    rows = []
    ok_all = True
    for j, c in enumerate(cases):
        X, O = c["ref"], ours[j]
        t = np.arange(len(X)) * CS.DT
        get = lambda A, q: A[1:, _qi(q)]
        r_ref, ps_ref = CS.turn_metrics(t[1:], get(X, "flight-path/psi-gt-rad"), get(X, "velocities/vt-fps"),
                                        get(X, "position/h-sl-ft"))
        r_our, ps_our = CS.turn_metrics(t[1:], get(O, "flight-path/psi-gt-rad"), get(O, "velocities/vt-fps"),
                                        get(O, "position/h-sl-ft"))
        tol_ps = max(0.02 * abs(ps_ref), 2.0)
        row = {"case": c["name"], "rows": len(X), "turn_rate_ref": r_ref, "turn_rate_ours": r_our,
               "d_turn_rate": r_our - r_ref, "Ps_ref": ps_ref, "Ps_ours": ps_our, "d_Ps": ps_our - ps_ref,
               "Ps_tol": tol_ps, "full_length": len(X) == int(CS.ENV_SECONDS * 60) + 1,
               "pos_ft_max": float(np.max(errors(O[1:], X[1:])["pos_ft"]))}
        row["pass"] = bool(abs(row["d_turn_rate"]) <= 0.2 and abs(row["d_Ps"]) <= tol_ps and np.isfinite(O).all())
        ok_all &= row["pass"]
        rows.append(row)
    return {"config": config, "cases": rows, "pass": bool(ok_all and len(rows) == 24), "wall_s": wall,
            "crashed": int(crashed.sum()), "bad": int(bad.sum())}


# ------------------------------------------------------------------ part c
def part_c(config: str) -> Dict:
    cases = load_cl_suite("openloop")
    prov = provider()
    init = init_for(prov, [c["init"] for c in cases])
    sim = make_sim(config, len(cases))
    sim.reset(init)
    lengths = [len(c["ref"]) for c in cases]
    T = int(CS.OPEN_SECONDS * 60) + 1
    P = pad_cmds(cases)
    t0 = time.time()
    ours, crashed, bad, _ = rollout(sim, [T] * len(cases), cmd_pad=np.concatenate(
        [P, np.zeros((max(0, T - len(P)), len(cases), 4))])[:T], compact=False)
    wall = time.time() - t0
    rows = []
    for j, c in enumerate(cases):
        X = c["ref"]
        L = len(X)
        O = ours[j]
        e = errors(O[1:L], X[1:L])
        ref_crashed = L < T
        our_crashed = bool(crashed[j])
        fin = bool(np.isfinite(O[:L]).all())
        mx = float(np.max(e["pos_ft"]))
        div = (not fin) or (ref_crashed != our_crashed) or mx > 1000.0 or bool(bad[j])
        rows.append({"case": c["name"], "rows": L, "pos_ft_max": mx, "pos_ft_final": float(e["pos_ft"][-1]),
                     "att_deg_max": float(np.max(e["att_deg"])), "g_rel_max": float(np.max(e["g_rel"])),
                     "ref_crashed": ref_crashed, "ours_crashed": our_crashed, "finite": fin, "diverged": bool(div)})
    pm = np.array([r["pos_ft_max"] for r in rows])
    ndiv = sum(r["diverged"] for r in rows)
    return {"config": config, "n": len(rows), "pos_ft_max_median": float(np.median(pm)),
            "pos_ft_max_p90": float(np.percentile(pm, 90)), "pos_ft_max_max": float(pm.max()),
            "n_diverged": int(ndiv), "n_ref_crashed": int(sum(r["ref_crashed"] for r in rows)),
            "pass": bool(len(rows) == CS.OPEN_N and np.median(pm) <= 30.0 and ndiv == 0),
            "wall_s": wall, "cases": rows}


# ------------------------------------------------------------------ part d
def part_d(config: str) -> Dict:
    cases = load_cl_suite("fullgame")
    # full command lists (the recorded cmd stops where the CPU reference crashed)
    full = CS.fullgame_cases()
    for c in cases:
        i = int(c["name"].split("_")[1])
        cc = full[i]
        assert (cc["dir"], cc["seed"], cc["seat"]) == (c["meta"]["case"]["dir"], c["meta"]["case"]["seed"],
                                                       c["meta"]["case"]["seat"])
        n = len(c["cmd"])
        assert np.array_equal(np.nan_to_num(cc["cmd"][:n]), np.nan_to_num(c["cmd"]))
        c["cmd_full"] = cc["cmd"]
    prov = provider()
    init = init_for(prov, [c["init"] for c in cases])
    sim = make_sim(config, len(cases))
    sim.reset(init)
    lengths = [len(c["cmd_full"]) for c in cases]
    t0 = time.time()
    ours, crashed, bad, _ = rollout(sim, lengths, cmd_pad=pad_cmds([{"cmd": c["cmd_full"]} for c in cases]),
                                    compact=True)
    wall = time.time() - t0
    rows = []
    marks = (10, 60, 120, 300)
    for j, c in enumerate(cases):
        X = c["ref"]
        L = len(X)
        Lc = len(c["cmd_full"])
        O = ours[j]
        e = errors(O[1:L], X[1:L])
        # end row: the reference stops before the step after the first row with h-sl < 50 m;
        # the batch simulator flags that row as crashed and freezes
        h = O[:, _qi("position/h-sl-ft")] * 0.3048
        our_end = int(np.argmax(h < 50.0)) if (h < 50.0).any() else Lc - 1
        ref_end = L - 1
        ref_crashed = c["meta"]["stop_reason"].startswith("h-sl")
        row = {"case": c["name"], "game": f"{c['meta']['case']['dir']}/{c['meta']['case']['seat']}_{c['meta']['case']['seed']}",
               "cmd_rows": Lc, "ref_rows": L, "ref_stop": c["meta"]["stop_reason"],
               "ref_crashed": ref_crashed, "ours_crashed": bool(crashed[j]), "ours_end_row": our_end, "ref_end_row": ref_end,
               "end_agree": ref_crashed == bool(crashed[j]) and our_end == ref_end,
               "pos_ft": {f"{t}s": (float(e["pos_ft"][t * 60 - 1]) if L > t * 60 else None) for t in marks},
               "att_deg": {f"{t}s": (float(e["att_deg"][t * 60 - 1]) if L > t * 60 else None) for t in marks},
               "g_rel": {f"{t}s": (float(e["g_rel"][t * 60 - 1]) if L > t * 60 else None) for t in marks},
               "pos_ft_max": float(np.max(e["pos_ft"])), "finite": bool(np.isfinite(O[:L]).all())}
        rows.append(row)
    summ = {}
    for t in marks:
        k = f"{t}s"
        v = np.array([r["pos_ft"][k] for r in rows if r["pos_ft"][k] is not None])
        a = np.array([r["att_deg"][k] for r in rows if r["att_deg"][k] is not None])
        g = np.array([r["g_rel"][k] for r in rows if r["g_rel"][k] is not None])
        summ[k] = {"n": int(len(v)),
                   "pos_ft": [float(np.percentile(v, p)) for p in (50, 90, 100)] if len(v) else None,
                   "att_deg": [float(np.percentile(a, p)) for p in (50, 90, 100)] if len(a) else None,
                   "g_rel": [float(np.percentile(g, p)) for p in (50, 90, 100)] if len(g) else None}
    return {"config": config, "n": len(rows), "summary_p50_p90_max": summ,
            "n_end_agree": int(sum(r["end_agree"] for r in rows)),
            "n_ref_crashed": int(sum(r["ref_crashed"] for r in rows)),
            "n_ours_crashed": int(sum(r["ours_crashed"] for r in rows)), "wall_s": wall, "cases": rows}


# ------------------------------------------------------------------ throughput
def part_throughput(config_unused: str = "") -> Dict:
    out = []
    prov = provider()
    ics = [{"alt_ft": a, "psi_deg": p} for a in (10000.0, 15000.0, 20000.0, 25000.0) for p in (0.0, 90.0, 180.0, 270.0)]
    base = init_for(prov, ics)
    gen = torch.Generator().manual_seed(7)
    for graph in (False, True):
      for dt in (torch.float64, torch.float32):
        for n in (1024, 4096, 16384, 65536):
            idx = torch.randint(0, len(ics), (n,), generator=gen).numpy()
            init = {k: v[idx] for k, v in base.items()}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sim = F16Batch(n, device="cuda", dtype=dt, mode="fast")
            sim.reset(init)
            cmds = (torch.rand((8, n, 4), generator=gen, dtype=torch.float64) * 2 - 1)
            cmds[..., 3] = cmds[..., 3].abs()
            cmds = cmds.to("cuda", dt)
            sim.step(cmds[0])
            if graph:
                sim.capture_graph()
            for i in range(20):
                sim.step(cmds[i % 8])
            torch.cuda.synchronize()
            steps = 200
            t0 = time.perf_counter()
            for i in range(steps):
                sim.step(cmds[i % 8])
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            mem = torch.cuda.max_memory_allocated() / 2 ** 20
            r = {"dtype": str(dt).replace("torch.", ""), "n": n, "cuda_graph": graph, "steps": steps, "wall_s": wall,
                 "phys_steps_per_s": n * steps / wall, "decision_steps_per_s": n * steps / wall / 6,
                 "ms_per_step": wall / steps * 1e3, "peak_mem_MiB": mem,
                 "finite_frac": float(torch.isfinite(sim.state["eom"]["r_i"]).all(-1).float().mean())}
            log(r)
            out.append(r)
            del sim
    return {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": out}


# ------------------------------------------------------------------ report
MD = REPO / "selfplay/out/gpu/port/closed_loop.md"
JS = REPO / "selfplay/out/gpu/port/closed_loop.json"
AUTO_BEGIN, AUTO_END = "<!-- AUTO:BEGIN (validate_closed_loop.py --part report) -->", "<!-- AUTO:END -->"


def _load_parts():
    out = {}
    for f in sorted(PARTS.glob("*.json")):
        part, cfg = f.stem.split("__")
        out.setdefault(part, {})[cfg] = json.loads(f.read_text(encoding="utf-8"))
    return out


def _f(x, fmt="{:.3g}"):
    return "—" if x is None else fmt.format(x)


def _fl(a):
    return "—" if a is None else "／".join(f"{x:.3g}" for x in a)


def report() -> None:
    P = _load_parts()
    JS.write_text(json.dumps(P, indent=1, default=float), encoding="utf-8")
    cfgs = list(CONFIGS)
    L = [AUTO_BEGIN, "", "### 自動產生的結果表（來源 `selfplay/out/gpu/port/closed_loop_parts/*.json`）", ""]
    # rollout191
    L += ["#### 第 3 點：191 條從第 0 列只餵命令", "",
          "| 組態 | 逐位元列 | 不逐位元的條數 | 位置差 max (ft) 1 s | 10 s | 60 s | 300 s | 300 s 姿態差 max (°) | 耗時 (s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs + ["test"]:
        r = P.get("rollout191", {}).get(c)
        if not r:
            continue
        g = r["growth"]
        L.append(f"| {c} | {r['n_rows_bit_exact']:,}／{r['n_rows']:,} | {r['n_runs_not_bit_exact']} | "
                 + " | ".join(_f(g[k]["pos_ft_max"]) for k in ("1s", "10s", "60s", "300s"))
                 + f" | {_f(g['300s']['att_deg_max'])} | {r['wall_s']:.0f} |")
    L.append("")
    for c in cfgs:
        r = P.get("rollout191", {}).get(c)
        if not r:
            continue
        L += [f"逐量最大誤差（{c}）：", "", "| 量 | 逐位元比例 | 最大絕對誤差 | 最大相對誤差 | 最差處 |", "|---|---|---|---|---|"]
        for q, v in r["per_quantity"].items():
            L.append(f"| {q} | {v['bit_frac']:.6f} | {v['max_abs']:.3e} | {v['max_rel']:.3e} | {v['worst'] or '—'} |")
        L.append("")
    # (a)
    ra = P.get("a", {})
    if ra:
        L += ["#### §4.3 (a) 短程分箱（每箱 p99：位置 ft／姿態 °／G 相對；門檻 3 ft／0.5°／0.015）", "",
              "| 箱（攻角, Mach, 高度） | n | 軌跡數 | " + " | ".join(cfgs) + " |",
              "|---|---|---|" + "---|" * len(cfgs)]
        base = next(iter(ra.values()))
        for i, b in enumerate(base["bins"]):
            cells = []
            for c in cfgs:
                bb = ra[c]["bins"][i] if c in ra else None
                if not bb or not bb["n"]:
                    cells.append("—")
                else:
                    cells.append(f"{_f(bb['pos_ft_p99'])}／{_f(bb['att_deg_p99'])}／{_f(bb['g_rel_p99'])}"
                                 + ("" if bb["pass"] else " **沒過**"))
            lab = ", ".join(b["label"])
            L.append(f"| {lab} | {b['n'] or '到不了（已核可）'} | {b.get('n_runs', '—')} | " + " | ".join(cells) + " |")
        L += ["", "| 組態 | 起點數 | 起點觀測逐位元 | 非有限 | 過關 |", "|---|---|---|---|---|"]
        for c in cfgs:
            if c in ra:
                r = ra[c]
                L.append(f"| {c} | {r['n_starts']} | {r['start_obs_bit_exact']} | {r['nonfinite_runs']} | "
                         f"{'過' if r['pass'] else '沒過'} |")
        L.append("")
    # (b)
    rb = P.get("b", {})
    if rb:
        L += ["#### §4.3 (b) 性能包絡（後 10 s 平均；門檻 迴轉率差 ≤ 0.2°/s，Ps 差 ≤ max(2%|Ps|, 2 ft/s)）", "",
              "| 格點 | 參考迴轉率 (°/s) | 參考 Ps (ft/s) | " + " | ".join(f"{c} Δ迴轉率／ΔPs" for c in cfgs) + " |",
              "|---|---|---|" + "---|" * len(cfgs)]
        base = next(iter(rb.values()))["cases"]
        for i, cc in enumerate(base):
            cells = []
            for c in cfgs:
                if c not in rb:
                    cells.append("—")
                    continue
                x = rb[c]["cases"][i]
                cells.append(f"{x['d_turn_rate']:.2e}／{x['d_Ps']:.2e}" + ("" if x["pass"] else " **沒過**"))
            L.append(f"| {cc['case']} | {cc['turn_rate_ref']:.3f} | {cc['Ps_ref']:.2f} | " + " | ".join(cells) + " |")
        L += ["", "| 組態 | 過關格點 | 過關 |", "|---|---|---|"]
        for c in cfgs:
            if c in rb:
                L.append(f"| {c} | {sum(x['pass'] for x in rb[c]['cases'])}／{len(rb[c]['cases'])} | "
                         f"{'過' if rb[c]['pass'] else '沒過'} |")
        L.append("")
    # (c)
    rc = P.get("c", {})
    if rc:
        L += ["#### §4.3 (c) 開環 200 條 × 10 s（門檻 位置差中位數 ≤ 30 ft、0 條發散）", "",
              "| 組態 | 每條最大位置差 中位數 (ft) | p90 | 最大 | 最大姿態差 (°) | 發散條數 | 參考墜地 | 過關 |",
              "|---|---|---|---|---|---|---|---|"]
        for c in cfgs:
            if c in rc:
                r = rc[c]
                att = max(x["att_deg_max"] for x in r["cases"])
                L.append(f"| {c} | {_f(r['pos_ft_max_median'])} | {_f(r['pos_ft_max_p90'])} | {_f(r['pos_ft_max_max'])} | "
                         f"{_f(att)} | {r['n_diverged']} | {r['n_ref_crashed']} | {'過' if r['pass'] else '沒過'} |")
        L.append("")
    # (d)
    rd = P.get("d", {})
    if rd:
        L += ["#### §4.3 (d) 整局 50 條 × 300 s（只記錄；p50／p90／max）", "",
              "| 組態 | 時間 | n | 位置差 (ft) | 姿態差 (°) | G 相對誤差 |", "|---|---|---|---|---|---|"]
        for c in cfgs:
            if c not in rd:
                continue
            for k, v in rd[c]["summary_p50_p90_max"].items():
                L.append(f"| {c} | {k} | {v['n']} | {_fl(v['pos_ft'])} | {_fl(v['att_deg'])} | {_fl(v['g_rel'])} |")
        L += ["", "| 組態 | 參考墜地／提前結束 | 批次墜地 | 結束方式一致 |", "|---|---|---|---|"]
        for c in cfgs:
            if c in rd:
                r = rd[c]
                L.append(f"| {c} | {r['n_ref_crashed']} | {r['n_ours_crashed']} | {r['n_end_agree']}／{r['n']} |")
        L.append("")
    # throughput
    rt = P.get("throughput", {}).get("fast-cuda")
    if rt:
        L += [f"#### 吞吐（fast、{rt['device']}、torch {rt['torch']}；暖機 20 步後計 200 步）", "",
              "| 執行方式 | dtype | n | ms／物理步 | 物理步／s | 決策步／s（÷6） | GPU 峰值記憶體 (MiB) |",
              "|---|---|---|---|---|---|---|"]
        for x in rt["rows"]:
            how = "CUDA graph 重播" if x.get("cuda_graph") else "eager"
            L.append(f"| {how} | {x['dtype']} | {x['n']:,} | {x['ms_per_step']:.1f} | {x['phys_steps_per_s']:,.0f} | "
                     f"{x['decision_steps_per_s']:,.0f} | {x['peak_mem_MiB']:,.0f} |")
        L.append("")
    L.append(AUTO_END)
    auto = "\n".join(L)
    md = MD.read_text(encoding="utf-8") if MD.exists() else ""
    if AUTO_BEGIN in md:
        pre = md.split(AUTO_BEGIN)[0]
        post = md.split(AUTO_END, 1)[1] if AUTO_END in md else ""
        md = pre + auto + post
    else:
        md = md.rstrip() + "\n\n" + auto + "\n"
    MD.write_text(md, encoding="utf-8")
    log("report ->", MD, JS)


# ------------------------------------------------------------------ main
def save_part(part, config, res):
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{part}__{config}.json"
    p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    log("wrote", p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("rollout191", "a", "b", "c", "d", "throughput", "report"))
    ap.add_argument("--config", default="exact-cpu-f64", choices=tuple(CONFIGS))
    ap.add_argument("--snapshots", action="store_true", help="rollout191: store the (a) start states")
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    np.random.seed(0)
    PARTS.mkdir(parents=True, exist_ok=True)
    if a.part == "report":
        report()
        return 0
    if a.part == "rollout191":
        res = part_rollout191(a.config, a.snapshots)
    elif a.part == "a":
        res = part_a(a.config)
    elif a.part == "b":
        res = part_b(a.config)
    elif a.part == "c":
        res = part_c(a.config)
    elif a.part == "d":
        res = part_d(a.config)
    else:
        res = part_throughput()
        a.config = "fast-cuda"
    save_part(a.part, a.config, res)
    if "pass" in res:
        log("PASS" if res["pass"] else "FAIL", a.part, a.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
