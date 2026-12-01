"""Teacher-forcing tests of selfplay/gpu/f16/fcs.py against the 191 HostPlant
reference runs (selfplay/out/gpu/ref/runs/*.npz).

Run:  .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_fcs.py -q -s

(a) single step: state rebuilt from the recorded row k-1 (pid I from the
    recorded pid inputs/triggers, pid_I_history), inputs from the recorded rows
    with fcs.INPUT_TIMING, compare every FCS node at row k, all rows k >= 1.
(b) rollout: state from row 0 only (build-time pid I), then the FCS state is
    our own; inputs recorded; compare every node at every row.
(c) pid I cross-check: algebraic reconstruction from two recorded rows vs the
    history value, where the pid output is not clipped.
Optional (FCS_ALIGN=1): flip each external input's timing and require failure.

Error = |ours - ref| / (|ref| + scale*1e-9), scale = 95th percentile of |ref|
over the whole data set (if that is 0: max |ref|; if that is 0 too: 1).
Threshold 1e-9 for every output.
"""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from selfplay.gpu.f16.fcs import F16FCS, INPUT_TIMING  # noqa: E402

RUNS = sorted(glob.glob(str(ROOT / "selfplay/out/gpu/ref/runs/*.npz")))
THRESH = 1e-9
TAILSLIDE = "e_pull_t0.4_b0_h20000"


@pytest.fixture(scope="module")
def data():
    fcs = F16FCS()
    trajs = []
    cols = None
    for f in RUNS:
        d = np.load(f, allow_pickle=False)
        c = [str(x) for x in d["cols"]]
        if cols is None:
            full = c
            need = sorted(set([x for x in c if x.startswith("fcs/")] + ["gear/gear-pos-norm"]
                              + [n for n in fcs.external_inputs if n in c]))
            cols = need
            sel = [full.index(x) for x in need]
        assert c == full, f"column layout differs in {f}"
        trajs.append((Path(f).stem, np.ascontiguousarray(d["X"][:, sel])))
    ix = {c: i for i, c in enumerate(cols)}
    outcols = [n for n in fcs.output_names if n in ix]
    missing = [n for n in fcs.output_names if n not in ix]
    allref = np.concatenate([X for _, X in trajs])
    scale = {}
    for c in outcols:
        a = np.abs(allref[:, ix[c]])
        s = float(np.percentile(a, 95))
        if s == 0.0:
            s = float(a.max())
        if s == 0.0:
            s = 1.0
        scale[c] = s
    return dict(fcs=fcs, trajs=trajs, cols=cols, ix=ix, outcols=outcols, missing=missing, scale=scale)


def _inputs(fcs, ix, X_this, X_prev, timing):
    n = X_this.shape[0]
    inp = {}
    for e in fcs.external_inputs:
        if e not in ix:  # gear/gear-cmd-norm, gear/unit[1|2]/WOW: 0 under host_up, airborne
            inp[e] = torch.zeros(n, dtype=torch.float64)
            continue
        src = X_prev if timing.get(e, "this") == "prev" else X_this
        inp[e] = src[:, ix[e]]
    return inp


def _err(ours, ref, scale):
    e = (ours - ref).abs() / (ref.abs() + scale * 1e-9)
    both_nan = torch.isnan(ours) & torch.isnan(ref)
    e = torch.where(both_nan, torch.zeros_like(e), e)
    return torch.nan_to_num(e, nan=float("inf"))


def _table(title, worst, where, scale):
    lines = [f"\n{title}", f"{'output':45s} {'max err':>10s} {'scale(p95)':>11s}  pass  worst at"]
    for c in sorted(worst, key=lambda k: -worst[k]):
        w = where.get(c, ("-", -1))
        lines.append(f"{c:45s} {worst[c]:10.3e} {scale[c]:11.4g}  {'ok ' if worst[c] <= THRESH else 'BAD'}  {w[0]}:{w[1]}")
    print("\n".join(lines))


def _single_step(D, timing, files=None):
    fcs, ix, outcols, scale = D["fcs"], D["ix"], D["outcols"], D["scale"]
    worst = {c: 0.0 for c in outcols}
    where = {}
    for name, X in D["trajs"]:
        if files is not None and name not in files:
            continue
        Xt = torch.from_numpy(X)
        H = fcs.pid_I_history(Xt, D["cols"])
        st = fcs.init_state_from_row(Xt[:-1], D["cols"], pid_I={k: v[:-1] for k, v in H.items()})
        _, out = fcs.step(st, _inputs(fcs, ix, Xt[1:], Xt[:-1], timing))
        for c in outcols:
            e = _err(out[c], Xt[1:, ix[c]], scale[c])
            m = float(e.max())
            if m > worst[c] or c not in where:
                if m >= worst[c]:
                    worst[c] = m
                    where[c] = (name, int(e.argmax()) + 1)
    return worst, where


def test_outputs_cover_recorded_fcs_columns(data):
    D = data
    rec = [c for c in D["cols"] if c.startswith("fcs/")] + ["gear/gear-pos-norm"]
    notours = [c for c in rec if c not in D["fcs"].output_names]
    print(f"\nrecorded fcs/ columns: {len([c for c in rec if c.startswith('fcs/')])}; "
          f"our outputs compared: {len(D['outcols'])}; our outputs without a recorded column: {D['missing']}")
    assert notours == []
    comps = D["fcs"].components
    assert len(comps) == 58
    assert all(c.outputs[-1] in D["ix"] for c in comps)


def test_single_step_teacher_forcing(data):
    t0 = time.time()
    worst, where = _single_step(data, INPUT_TIMING)
    _table(f"(a) single step, {sum(X.shape[0] - 1 for _, X in data['trajs'])} rows, "
           f"{time.time() - t0:.1f}s", worst, where, data["scale"])
    bad = {c: v for c, v in worst.items() if v > THRESH}
    assert bad == {}


def test_rollout_from_row0(data):
    D = data
    fcs, ix, outcols, scale = D["fcs"], D["ix"], D["outcols"], D["scale"]
    t0 = time.time()
    trajs = sorted(D["trajs"], key=lambda t: -t[1].shape[0])
    names = [n for n, _ in trajs]
    Xs = [X for _, X in trajs]
    lens = np.array([X.shape[0] for X in Xs])
    N = len(Xs)
    sc = torch.tensor([scale[c] for c in outcols], dtype=torch.float64)
    oi = [ix[c] for c in outcols]
    st = fcs.init_state_from_row(torch.from_numpy(np.stack([X[0] for X in Xs])), D["cols"])
    worst = torch.zeros(len(outcols), dtype=torch.float64)
    wtraj = torch.zeros(len(outcols), dtype=torch.long)
    wrow = torch.zeros(len(outcols), dtype=torch.long)
    prev = torch.from_numpy(np.stack([X[0] for X in Xs]))
    m = N
    for k in range(1, int(lens.max())):
        mm = int((lens > k).sum())
        if mm < m:  # trajectories sorted by length: the active set is a prefix
            m = mm
            st = {g: {n: v[:m] for n, v in d.items()} for g, d in st.items()}
            prev = prev[:m]
        cur = torch.from_numpy(np.stack([Xs[i][k] for i in range(m)]))
        st, out = fcs.step(st, _inputs(fcs, ix, cur, prev, INPUT_TIMING))
        ours = torch.stack([out[c] for c in outcols], dim=1)
        e = _err(ours, cur[:, oi], sc)
        emax, arg = e.max(dim=0)
        upd = emax > worst
        worst = torch.where(upd, emax, worst)
        wtraj = torch.where(upd, arg, wtraj)
        wrow = torch.where(upd, torch.full_like(wrow, k), wrow)
        prev = cur
    W = {c: float(worst[j]) for j, c in enumerate(outcols)}
    WH = {c: (names[int(wtraj[j])], int(wrow[j])) for j, c in enumerate(outcols)}
    _table(f"(b) rollout from row 0 (own FCS state), {int(lens.sum() - N)} rows, "
           f"{time.time() - t0:.1f}s", W, WH, scale)
    bad = {c: v for c, v in W.items() if v > THRESH}
    assert bad == {}


def test_pid_hidden_state(data):
    """Build-time I, history I, and the algebraic reconstruction agree."""
    D = data
    fcs, ix = D["fcs"], D["ix"]
    I0 = fcs.build_time_pid_state(1)
    print("\nbuild-time I_out_total:", {k: float(v[0]) for k, v in I0.items()})
    assert float(I0["fcs/g-load-pid"][0]) == 0.025 * (1.0 / 120.0) * (1.5 * 0.02 - 0.5 * 0.0)
    assert float(I0["fcs/roll-rate-pid"][0]) == 0.0 and float(I0["fcs/yaw-load-pid"][0]) == 0.0
    maxdiff = {c.name: 0.0 for c in fcs.pids}
    nclip = {c.name: 0 for c in fcs.pids}
    changed = {}
    for name, X in D["trajs"]:
        Xt = torch.from_numpy(X)
        H = fcs.pid_I_history(Xt, D["cols"])
        st = fcs.init_state_from_row(Xt[2:], D["cols"], X_prev_row=Xt[1:-1])
        for c in fcs.pids:
            h = H[c.name][2:]
            if float((H[c.name] - H[c.name][0]).abs().max()) > 0:
                changed.setdefault(name, []).append(c.name)
            outv = Xt[2:, ix[c.name]]
            ok = (outv > c.clip[0].value) & (outv < c.clip[1].value) if c.clip else torch.ones_like(outv, dtype=torch.bool)
            nclip[c.name] += int((~ok).sum())
            d = (st["pid_I"][c.name] - h).abs()[ok]
            if d.numel():
                maxdiff[c.name] = max(maxdiff[c.name], float(d.max()))
    print("max |I_algebraic - I_history| (unclipped rows):", maxdiff)
    print("rows with clipped pid output (I not solvable from rows):", nclip)
    print("trajectories where I leaves the build-time value:", changed)
    assert list(changed) == [TAILSLIDE]
    assert all(v < 1e-12 for v in maxdiff.values())


@pytest.mark.skipif(os.environ.get("FCS_ALIGN") != "1", reason="set FCS_ALIGN=1 (about 1 min)")
def test_alignment_identifiable(data):
    rows = []
    for p in INPUT_TIMING:
        t = dict(INPUT_TIMING)
        t[p] = "this" if t[p] == "prev" else "prev"
        w, wh = _single_step(data, t)
        nbad = sum(v > THRESH for v in w.values())
        worst = max(w, key=lambda k: w[k])
        rows.append((p, INPUT_TIMING[p], t[p], nbad, w[worst], worst))
    print("\ninput | measured | flipped to | outputs failing | max err | worst output")
    for r in rows:
        print(f"{r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.3g} | {r[5]}")
    for r in rows:
        if r[0] not in ("velocities/u-fps", "velocities/v-fps"):
            assert r[3] > 0, f"timing of {r[0]} not identifiable"
