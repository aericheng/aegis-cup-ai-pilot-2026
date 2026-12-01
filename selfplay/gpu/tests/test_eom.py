"""6b-2 eom component test (teacher forcing against selfplay/out/gpu/ref/runs/*.npz).

Run (repo root):
    .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_eom.py -q

Needs selfplay/out/gpu/ref/runs_extra/eom/ (selfplay/gpu/ref_record_eom_ic.py):
ic_history.npz (run_ic values of every run) and tec2b_<run>.npz (JSBSim's
Tec2b on every row of 10 replayed runs).

(h) hidden quaternion: the ECI attitude quaternion (no property) rebuilt from
    the IC (psi write sequence, r_ic, PQRi_ic) and carried with the recorded
    PQRi reproduces JSBSim's Tec2b bit for bit on every row of the 10 replays.
(a) single step: state of row k-1 (recorded values + that quaternion + the AB2
    / AB3 history from rows k-2, k-3, or run_ic values for k = 1, 2) + forces /
    moments / inertia / mass of row k  ->  every EOM output of row k.  All 191
    runs, every row k >= 1.
(b) rollout: from row 0 (+ run_ic history) with only force, moment, inertia,
    mass, eye point / cg taken from the record; all 191 runs batched; error growth.
(c) alignment candidates: the wrong alignments are evaluated too and must miss.

Error (BRIEF-6b2 / PLAN 4.2): |ours - ref| / (|ref| + scale*1e-9), scale =
95th percentile of |ref| over the data set, max over all rows.  Angles: wrapped
angle difference, pass if abs <= 1e-9*scale.  Positions in ft (and lat/lon
converted with the radius): additionally abs <= 1e-6 ft.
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

from selfplay.gpu.f16 import eom  # noqa: E402

RUNS = REPO / "selfplay/out/gpu/ref/runs"
EXTRA = REPO / "selfplay/out/gpu/ref/runs_extra/eom"
TOL = 1e-9
FT_TOL = 1e-6

ANGLE_OUT = {"attitude/phi-rad", "attitude/theta-rad", "attitude/psi-rad", "position/lat-gc-rad",
             "position/long-gc-rad", "position/lat-geod-rad", "position/epa-rad",
             "flight-path/psi-gt-rad", "flight-path/gamma-rad"}
ANGLE_FT = {"position/lat-gc-rad", "position/long-gc-rad", "position/lat-geod-rad"}
FT_OUT = {"position/eci-x-ft", "position/eci-y-ft", "position/eci-z-ft", "position/ecef-x-ft",
          "position/ecef-y-ft", "position/ecef-z-ft", "position/h-sl-ft", "position/geod-alt-ft",
          "position/h-agl-ft", "position/radius-to-vehicle-ft", "inertial/sea-level-radius_ft",
          "position/terrain-elevation-asl-ft"}
INERTIA = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
INPUT_COLS = (["forces/fbx-total-lbs", "forces/fby-total-lbs", "forces/fbz-total-lbs",
               "moments/l-total-lbsft", "moments/m-total-lbsft", "moments/n-total-lbsft",
               "inertia/mass-slugs"] + [f"inertia/{a}-slugs_ft2" for a in INERTIA]
              + [f"metrics/eyepoint-{a}-in" for a in "xyz"] + [f"inertia/cg-{a}-in" for a in "xyz"])
STATE_COLS = ([f"position/eci-{a}-ft" for a in "xyz"] + [f"velocities/eci-{a}-fps" for a in "xyz"]
              + [f"velocities/{a}i-rad_sec" for a in "pqr"] + ["position/epa-rad"]
              + [f"attitude/{a}-rad" for a in ("phi", "theta", "psi")]
              + [f"accelerations/{a}idot-rad_sec2" for a in "pqr"]
              + [f"accelerations/{a}idot-ft_sec2" for a in "uvw"])


def _v3(r, fmt, axes):
    return eom.vec(*(r[fmt.format(a)] for a in axes))


def _inputs(r):
    return {"force": _v3(r, "forces/fb{}-total-lbs", "xyz"),
            "moment": _v3(r, "moments/{}-total-lbsft", "lmn"),
            "mass": r["inertia/mass-slugs"],
            "inertia": torch.stack([r[f"inertia/{a}-slugs_ft2"] for a in INERTIA], -1),
            "to_eye": eom.to_eye_point(_v3(r, "metrics/eyepoint-{}-in", "xyz"), _v3(r, "inertia/cg-{}-in", "xyz"))}


def _out_names():
    z = torch.zeros(1, dtype=torch.float64)
    st = {k: torch.zeros(1, 3, dtype=torch.float64) for k in eom.STATE_KEYS}
    st["q_i"] = torch.tensor([[1.0, 0, 0, 0]], dtype=torch.float64)
    st["epa"] = z
    st["r_i"] = torch.tensor([[2.0e7, 0, 0]], dtype=torch.float64)
    inp = {"force": torch.zeros(1, 3, dtype=torch.float64), "moment": torch.zeros(1, 3, dtype=torch.float64),
           "mass": z + 1.0, "inertia": torch.tensor([[1.0, 1.0, 1.0, 0, 0, 0]], dtype=torch.float64),
           "to_eye": torch.zeros(1, 3, dtype=torch.float64)}
    return list(eom.step(st, inp)[1].keys())


OUT_NAMES = _out_names()


class Data:
    """All runs, only the needed columns (float64 numpy), plus the run_ic
    history, the exact hidden quaternion of every row and the epa table."""

    def __init__(self):
        files = sorted(RUNS.glob("*.npz"))
        assert len(files) == 191, len(files)
        H = np.load(EXTRA / "ic_history.npz")
        hn = list(H["names"])
        assert bool(np.all(H["row0_ok"])), "ic_history row-0 check failed"
        need = sorted(set(INPUT_COLS) | set(STATE_COLS) | set(OUT_NAMES))
        self.names, self.cols, self.ic = [], [], []
        psi = []
        for f in files:
            d = np.load(f, allow_pickle=False)
            cols = list(d["cols"])
            X = d["X"]
            self.cols.append({c: np.ascontiguousarray(X[:, cols.index(c)]) for c in need})
            self.names.append(f.stem)
            j = hn.index(f.stem)
            self.ic.append({k: H[k][j] for k in ("vi_ic", "uidot_ic", "r_ic", "pqri_ic", "tec2b_ic")})
            meta = json.loads(str(d["meta"]))
            psi.append(meta["init"]["psi_deg"])
            assert meta["init"]["theta_deg"] == 0.0 and meta["init"]["phi_deg"] == 0.0
        self.need = need
        self.lens = np.array([len(cd["position/epa-rad"]) for cd in self.cols])
        self.N = int(self.lens.max())
        allv = {c: np.concatenate([np.abs(cd[c][1:]) for cd in self.cols]) for c in OUT_NAMES}
        self.scale = {c: float(np.percentile(v, 95)) for c, v in allv.items()}
        self.n_rows = int((self.lens - 1).sum())
        # exact ECI quaternion of every row (batched over runs, padded)
        B = len(files)
        ql = torch.tensor([eom.ic_local_quaternion(p) for p in psi], dtype=torch.float64)
        r_ic = torch.from_numpy(np.stack([ic["r_ic"] for ic in self.ic]))
        pqri_ic = torch.from_numpy(np.stack([ic["pqri_ic"] for ic in self.ic]))
        self.q_ic = eom.q_eci_at_ic(r_ic, ql)
        q0 = eom.q_eci_row0(r_ic, ql, pqri_ic)
        pq = np.zeros((self.N, B, 3))
        for b, cd in enumerate(self.cols):
            pq[:self.lens[b], b] = np.stack([cd[f"velocities/{a}i-rad_sec"] for a in "pqr"], -1)
        self.Q = eom.q_eci_chain(q0, torch.from_numpy(pq))          # (N, B, 4)
        self.epa = eom.EpaTable(self.N)


@pytest.fixture(scope="module")
def data():
    return Data()


@pytest.fixture(params=["crt", "torch"])
def trig(request):
    """crt = numpy trig (the C runtime JSBSim uses here), bit-exactness proof;
    torch = torch trig, the GPU path (last-bit differences in sin/cos/atan2/asin/atan)."""
    old = eom.TRIG_BACKEND
    eom.TRIG_BACKEND = request.param
    yield request.param
    eom.TRIG_BACKEND = old


# Outputs allowed to miss 1e-9 under torch trig, with the last-bit trig
# difference as the cause: the terrain elevation (FGPropagate::GetTerrainElevation,
# geodetic altitude of the sea-level point below the aircraft) is round-off noise
# of a geodetic round trip, true value 0, |value| ~ 1e-8 ft, so one ulp of
# sin/cos/atan changes it by 100 %; absolute error stays < 2e-8 ft.  Under "crt"
# trig it is bit-exact (test_single_step[crt]).
TRIG_LIMITED = {"position/terrain-elevation-asl-ft"}


def _err(name, ours, ref, scale, radius=None):
    """(metric for the pass test, abs error, abs error in ft or nan)."""
    if name in ANGLE_OUT:
        a = (torch.remainder(ours - ref + math.pi, 2 * math.pi) - math.pi).abs()
        m = a / (scale * 1e-9) * TOL       # pass  <=>  a <= 1e-9*scale  <=>  m <= TOL
        ft = a * radius if (name in ANGLE_FT and radius is not None) else torch.full_like(a, float("nan"))
        return m, a, ft
    a = (ours - ref).abs()
    m = a / (ref.abs() + scale * 1e-9)
    ft = a if name in FT_OUT else torch.full_like(a, float("nan"))
    return m, a, ft


def _single_step_file(data, fi):
    """Predict rows 1..N-1 of run fi from rows 0..N-2."""
    cd, ic = data.cols[fi], data.ic[fi]
    n = data.lens[fi]
    k = np.arange(1, n)
    T = lambda c, rows: torch.from_numpy(np.ascontiguousarray(cd[c][rows]))
    prev = {c: T(c, k - 1) for c in STATE_COLS + INPUT_COLS}
    cur = {c: T(c, k) for c in set(INPUT_COLS) | set(OUT_NAMES)}
    # Vi and UVWidot by row, index 0 = run_ic values, index j+1 = row j
    VI = np.concatenate([ic["vi_ic"][None], np.stack([cd[f"velocities/eci-{a}-fps"] for a in "xyz"], -1)])
    AI = np.concatenate([ic["uidot_ic"][None], np.stack([cd[f"accelerations/{a}idot-ft_sec2"] for a in "uvw"], -1)])
    h1 = np.maximum(k - 2, -1) + 1
    h2 = np.maximum(k - 3, -1) + 1
    st = eom.state_from_rows(prev, prev, prev, q_i=data.Q[k - 1, fi])
    st["uvwidot_h1"] = torch.from_numpy(AI[h1])
    st["vi_h1"] = torch.from_numpy(VI[h1])
    st["vi_h2"] = torch.from_numpy(VI[h2])
    inp = _inputs(cur)
    _, inp["cos_epa"], inp["sin_epa"] = data.epa.get(torch.from_numpy(k))
    _, out = eom.step(st, inp)
    return k, cur, out, st, inp, prev


def _table(rows, header):
    w = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(str(x).ljust(w[i]) for i, x in enumerate(r)) + " |"
    return "\n".join([line(header), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [line(r) for r in rows])


def test_hidden_quaternion(data, capsys):
    """(h) q_ic -> Ti2b(IC) exact for all 191 runs; the chain -> Tec2b exact on
    every row of the 10 replayed runs; the epa table equals the recorded epa."""
    T_ic = eom.quat_T(data.q_ic).numpy()
    ic_exact = sum(np.array_equal(T_ic[b], data.ic[b]["tec2b_ic"]) for b in range(len(data.names)))
    epa_exact = all(np.array_equal(data.epa.epa[:data.lens[b]].numpy(), cd["position/epa-rad"])
                    for b, cd in enumerate(data.cols))
    rows, all_ok = [], ic_exact == len(data.names) and epa_exact
    for f in sorted(EXTRA.glob("tec2b_*.npz")):
        stem = f.stem[len("tec2b_"):]
        b = data.names.index(stem)
        z = np.load(f)
        assert bool(z["replay_ok"])
        ref = z["tec2b"]
        n = data.lens[b]
        Ti2b = eom.quat_T(data.Q[:n, b])
        c, s = data.epa.cos[:n], data.epa.sin[:n]
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        Tec2i = eom.transposed(eom.mat(c, s, zero, -s, c, zero, zero, zero, one))
        ours = eom.mm(Ti2b, Tec2i).numpy()
        d = np.abs(ours - ref).max(axis=(1, 2))
        ok = bool((d == 0).all())
        all_ok &= ok
        rows.append([stem, n, int((d == 0).sum()), f"{d.max():.1e}", "PASS" if ok else "FAIL"])
    with capsys.disabled():
        print(f"\n[eom hidden quaternion] Ti2b at run_ic bit-exact: {ic_exact}/{len(data.names)}; "
              f"epa table == recorded epa on all rows: {epa_exact}")
        print(_table(rows, ["replayed run", "rows", "rows Tec2b bit-exact", "max diff", "result"]))
    assert all_ok


def test_single_step(data, trig, capsys):
    res = {c: [0.0, 0.0, float("nan"), "", -1, 0] for c in OUT_NAMES}   # metric, abs, ft, file, row, n exact
    for fi in range(len(data.cols)):
        k, cur, out, *_ = _single_step_file(data, fi)
        radius = cur["position/radius-to-vehicle-ft"]
        for c in OUT_NAMES:
            m, a, ft = _err(c, out[c], cur[c], data.scale[c], radius)
            i = int(torch.argmax(m))
            if m[i].item() > res[c][0] or res[c][4] < 0:
                res[c][0], res[c][3], res[c][4] = m[i].item(), data.names[fi], int(k[i])
            res[c][1] = max(res[c][1], a.max().item())
            res[c][5] += int((out[c] == cur[c]).sum())
            if not torch.isnan(ft).all():
                f = ft.max().item()
                res[c][2] = f if math.isnan(res[c][2]) else max(res[c][2], f)
    rows, bad = [], []
    for c in OUT_NAMES:
        m, a, ft, fn, r, nex = res[c]
        ok = m <= TOL and (math.isnan(ft) or ft <= FT_TOL)
        if not ok:
            bad.append(c)
        kind = "angle" if c in ANGLE_OUT else ("ft" if c in FT_OUT else "rel")
        rows.append([c, kind, f"{data.scale[c]:.4g}", f"{m:.2e}", f"{a:.2e}",
                     "" if math.isnan(ft) else f"{ft:.2e}", f"{100 * nex / data.n_rows:.1f}%",
                     "PASS" if ok else "FAIL", f"{fn}:{r}"])
    with capsys.disabled():
        print(f"\n[eom single step, trig={trig}] {len(data.cols)} runs, {data.n_rows} rows (k >= 1)")
        print(_table(rows, ["output", "kind", "scale(p95)", "max metric", "max abs", "max ft", "bit-exact",
                            "<=1e-9", "worst at"]))
    if trig == "crt":
        assert not bad, f"failed: {bad}"
    else:
        unexpected = sorted(set(bad) - TRIG_LIMITED)
        assert not unexpected, f"failed beyond the trig-limited list: {unexpected}"
        if bad:
            pytest.xfail(f"torch trig: {sorted(bad)} miss 1e-9 (last-bit trig differences; see report)")


def test_alignment_candidates(data, capsys):
    """Every alternative alignment must miss by far; the chosen one must pass."""
    worst = {}

    def upd(key, m):
        worst[key] = max(worst.get(key, 0.0), float(m))
    rel = lambda o, r, s: ((o - r).abs() / (r.abs() + s * 1e-9)).max()
    for fi in range(len(data.cols)):
        k, cur, out, st, inp, prev = _single_step_file(data, fi)
        sc = data.scale
        ref_r = _v3(cur, "position/eci-{}-ft", "xyz")
        ref_v = _v3(cur, "velocities/eci-{}-fps", "xyz")
        ref_pi = _v3(cur, "velocities/{}i-rad_sec", "pqr")
        ce, se = inp["cos_epa"], inp["sin_epa"]
        upd("propagate: derivatives of row k-1, dt=1/60 [chosen] eci-x", rel(out["position/eci-x-ft"], ref_r[:, 0], sc["position/eci-x-ft"]))
        upd("propagate: derivatives of row k-1, dt=1/60 [chosen] eci-vx", rel(out["velocities/eci-x-fps"], ref_v[:, 0], sc["velocities/eci-x-fps"]))
        upd("propagate: derivatives of row k-1, dt=1/60 [chosen] pi", rel(out["velocities/pi-rad_sec"], ref_pi[:, 0], sc["velocities/pi-rad_sec"]))
        kin = eom.propagate(st, 1.0 / 120.0)
        upd("propagate: dt=1/120 eci-x", rel(kin["r_i"][:, 0], ref_r[:, 0], sc["position/eci-x-ft"]))
        st2 = dict(st)
        st2["pqridot"] = _v3(cur, "accelerations/{}idot-rad_sec2", "pqr")
        st2["uvwidot"] = _v3(cur, "accelerations/{}idot-ft_sec2", "uvw")
        kin = eom.propagate(st2, eom.DT_HOSTPLANT, ce, se)
        upd("propagate: derivatives of row k eci-vx", rel(kin["v_i"][:, 0], ref_v[:, 0], sc["velocities/eci-x-fps"]))
        upd("propagate: derivatives of row k pi", rel(kin["pqri"][:, 0], ref_pi[:, 0], sc["velocities/pi-rad_sec"]))
        st3 = dict(st)
        st3["vi_h1"] = st["v_i"]; st3["vi_h2"] = st["v_i"]; st3["uvwidot_h1"] = st["uvwidot"]
        kin = eom.propagate(st3, eom.DT_HOSTPLANT, ce, se)
        upd("propagate: rect-Euler translational eci-vx", rel(kin["v_i"][:, 0], ref_v[:, 0], sc["velocities/eci-x-fps"]))
        st5 = dict(st)
        st5["q_i"] = eom.q_eci_from_euler(st["r_i"], st["epa"], _v3(prev, "attitude/{}-rad", ("phi", "theta", "psi")))
        _, out5 = eom.step(st5, inp)
        upd("hidden q from the exact chain [chosen] v-fps", rel(out["velocities/v-fps"], cur["velocities/v-fps"], sc["velocities/v-fps"]))
        upd("hidden q rebuilt from recorded Euler angles v-fps", rel(out5["velocities/v-fps"], cur["velocities/v-fps"], sc["velocities/v-fps"]))
        kin = eom.propagate(st, eom.DT_HOSTPLANT, ce, se)
        J, Jinv = eom.inertia_matrices(*(inp["inertia"][:, i] for i in range(6)))
        acc = eom.accelerations(kin, inp["force"], inp["moment"], inp["mass"], J, Jinv)
        aux_k = eom.auxiliary(kin, acc["body_accel"], acc["pqridot"], inp["to_eye"])
        aux_km1 = eom.auxiliary(kin, st["body_accel"], st["pqridot"], inp["to_eye"])
        nz = cur["accelerations/n-pilot-z-norm"]
        upd("auxiliary: body accel / PQRidot of row k-1 [chosen] n-pilot-z", rel(aux_km1["n_pilot"][:, 2], nz, sc["accelerations/n-pilot-z-norm"]))
        upd("auxiliary: body accel / PQRidot of row k n-pilot-z", rel(aux_k["n_pilot"][:, 2], nz, sc["accelerations/n-pilot-z-norm"]))
        Ip = torch.stack([prev[f"inertia/{a}-slugs_ft2"] for a in INERTIA], -1)
        Jp, Jpinv = eom.inertia_matrices(*(Ip[:, i] for i in range(6)))
        accp = eom.accelerations(kin, inp["force"], inp["moment"], inp["mass"], Jp, Jpinv)
        qd = cur["accelerations/qidot-rad_sec2"]
        upd("accelerations: inertia of row k [chosen] qidot (row 1)", rel(acc["pqridot"][:1, 1], qd[:1], sc["accelerations/qidot-rad_sec2"]))
        upd("accelerations: inertia of row k-1 qidot (row 1)", rel(accp["pqridot"][:1, 1], qd[:1], sc["accelerations/qidot-rad_sec2"]))
        kin_old = eom.kinematics(st["r_i"], st["v_i"], st["q_i"], st["pqri"], st["epa"])
        kin_g = dict(kin)
        kin_g["grav"] = kin_old["grav"]
        accg = eom.accelerations(kin_g, inp["force"], inp["moment"], inp["mass"], J, Jinv)
        ud = cur["accelerations/uidot-ft_sec2"]
        upd("accelerations: gravity at row k [chosen] uidot", rel(acc["uvwidot"][:, 0], ud, sc["accelerations/uidot-ft_sec2"]))
        upd("accelerations: gravity at row k-1 uidot", rel(accg["uvwidot"][:, 0], ud, sc["accelerations/uidot-ft_sec2"]))
        st4 = {key: v.clone() for key, v in st.items()}
        st4["uvwidot_h1"][0] = st["uvwidot"][0]
        st4["vi_h1"][0] = st["v_i"][0] - st["uvwidot"][0] * eom.DT_HOSTPLANT
        st4["vi_h2"][0] = st4["vi_h1"][0]
        kin = eom.propagate(st4, eom.DT_HOSTPLANT, ce, se)
        upd("row 1 with run_ic history from ic_history.npz [chosen] eci-vx", rel(out["velocities/eci-x-fps"][:1], ref_v[:1, 0], sc["velocities/eci-x-fps"]))
        upd("row 1 with history guessed from row 0 eci-vx", rel(kin["v_i"][:1, 0], ref_v[:1, 0], sc["velocities/eci-x-fps"]))
    rows = [[key, f"{v:.2e}", "PASS" if v <= TOL else "miss"] for key, v in worst.items()]
    with capsys.disabled():
        print("\n[eom alignment candidates] max relative error over all runs")
        print(_table(rows, ["candidate", "max metric", "<=1e-9"]))
    for key, v in worst.items():
        if "[chosen]" in key:
            assert v <= TOL, key
        else:
            assert v > 1e-6, key


def test_rollout(data, trig, capsys):
    """(b) row 0 -> end, teacher forcing only force/moment/inertia/mass/eye point."""
    B = len(data.cols)
    lens, N = data.lens, data.N

    def padded(c):
        a = np.zeros((N, B))
        for b, cd in enumerate(data.cols):
            a[:lens[b], b] = cd[c]
            a[lens[b]:, b] = cd[c][-1]
        return torch.from_numpy(a)
    P = {c: padded(c) for c in INPUT_COLS + STATE_COLS}
    row0 = {c: P[c][0] for c in P}
    vi_ic = torch.from_numpy(np.stack([ic["vi_ic"] for ic in data.ic]))
    a_ic = torch.from_numpy(np.stack([ic["uidot_ic"] for ic in data.ic]))
    st = eom.state_at_row0(row0, vi_ic, a_ic, q_i=data.Q[0])
    F = torch.stack([P[f"forces/fb{a}-total-lbs"] for a in "xyz"], -1)
    M = torch.stack([P[f"moments/{a}-total-lbsft"] for a in "lmn"], -1)
    I = torch.stack([P[f"inertia/{a}-slugs_ft2"] for a in INERTIA], -1)
    E = eom.to_eye_point(torch.stack([P[f"metrics/eyepoint-{a}-in"] for a in "xyz"], -1),
                         torch.stack([P[f"inertia/cg-{a}-in"] for a in "xyz"], -1))
    mass = P["inertia/mass-slugs"]
    ref_r = torch.stack([P[f"position/eci-{a}-ft"] for a in "xyz"], -1)
    ref_v = torch.stack([P[f"velocities/eci-{a}-fps"] for a in "xyz"], -1)
    ref_e = torch.stack([P[f"attitude/{a}-rad"] for a in ("phi", "theta", "psi")], -1)
    alive_all = torch.from_numpy(np.arange(N)[:, None] < lens[None, :])
    pos_err = torch.zeros(N, B, dtype=torch.float64)
    vel_err = torch.zeros(N, B, dtype=torch.float64)
    att_err = torch.zeros(N, B, dtype=torch.float64)
    q_err = torch.zeros(N, B, dtype=torch.float64)
    n_exact = 0
    for k in range(1, N):
        inp = {"force": F[k], "moment": M[k], "mass": mass[k], "inertia": I[k], "to_eye": E[k],
               "cos_epa": data.epa.cos[k].expand(B), "sin_epa": data.epa.sin[k].expand(B)}
        st, out = eom.step(st, inp)
        alive = alive_all[k]
        pos_err[k] = torch.where(alive, (st["r_i"] - ref_r[k]).norm(dim=-1), 0.0)
        vel_err[k] = torch.where(alive, (st["v_i"] - ref_v[k]).norm(dim=-1), 0.0)
        e = torch.stack([out["attitude/phi-rad"], out["attitude/theta-rad"], out["attitude/psi-rad"]], -1)
        de = (torch.remainder(e - ref_e[k] + math.pi, 2 * math.pi) - math.pi).abs().max(-1).values
        att_err[k] = torch.where(alive, de, 0.0)
        q_err[k] = torch.where(alive, (st["q_i"] - data.Q[k]).abs().max(-1).values, 0.0)
        n_exact += int(((st["r_i"] == ref_r[k]).all(-1) & (st["v_i"] == ref_v[k]).all(-1) & alive).sum())
    rows = []
    for t in (1, 10, 60, 120, 300):
        k = int(round(t * 60))
        if k >= N:
            continue
        sel = alive_all[k]
        rows.append([f"{t} s (row {k})", int(sel.sum()), f"{pos_err[k][sel].max().item():.3e}",
                     f"{pos_err[:k + 1].max().item():.3e}", f"{vel_err[k][sel].max().item():.3e}",
                     f"{att_err[k][sel].max().item():.3e}", f"{q_err[:k + 1].max().item():.1e}"])
    final_worst = max(float(pos_err[l - 1, b]) for b, l in enumerate(lens))
    with capsys.disabled():
        print(f"\n[eom rollout, trig={trig}] {B} runs batched, up to {N - 1} steps; ECI position |dr| ft, velocity |dv| ft/s,"
              " attitude max Euler error rad, hidden-quaternion max component error")
        print(_table(rows, ["time", "runs alive", "max |dr| ft", "max |dr| up to t", "max |dv| ft/s",
                            "max att rad", "max |dq| up to t"]))
        print(f"worst final-row position error over all runs: {final_worst:.3e} ft; "
              f"rows with ECI position and velocity bit-exact: {n_exact}/{data.n_rows}")
    sel = alive_all[300 * 60]
    assert sel.sum() >= 5
    if trig == "crt":
        assert n_exact == data.n_rows, "crt trig rollout is not bit-exact"
    assert pos_err[300 * 60][sel].max().item() <= 0.01, "300 s position error above 0.01 ft"
