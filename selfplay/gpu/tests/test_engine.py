"""Teacher-forcing tests for selfplay/gpu/f16/engine.py against the 191 recorded HostPlant runs.

  (a) single step: state rebuilt from the recorded PREVIOUS row (row 0 -> initial_state), one step
      with the recorded inputs of this row, compared to this row.
  (b) rolling: start from initial_state(row 0 inputs), own state carried, recorded inputs only.

Error = |ours - ref| / (|ref| + scale*1e-9), scale = 95th percentile of |ref| over the dataset,
max over all rows.  Gate 1e-9.

Run: .venv/Scripts/python.exe -B -m pytest selfplay/gpu/tests/test_engine.py -q
"""
import glob
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from f16 import engine as E  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RUNS = sorted(glob.glob(os.path.join(ROOT, "selfplay", "out", "gpu", "ref", "runs", "*.npz")))
GATE = 1e-9

# our output name -> recorded column
REF = {
    "n1": "propulsion/engine/n1",
    "n2": "propulsion/engine/n2",
    "thrust": "propulsion/engine/thrust-lbs",
    "fuel_flow_pps": "propulsion/engine/fuel-flow-rate-pps",
    "fuel_flow_gph": "propulsion/engine/fuel-flow-rate-gph",
    "fuel_used": "propulsion/engine/fuel-used-lbs",
    "idle_thrust_fn": "propulsion/engine/IdleThrust",
    "mil_thrust_fn": "propulsion/engine/MilThrust",
    "aug_thrust_fn": "propulsion/engine/AugThrust",
    "tsfc": "propulsion/engine/tsfc",
    "atsfc": "propulsion/engine/atsfc",
    "max_n1": "propulsion/engine/MaxN1",
    "max_n2": "propulsion/engine/MaxN2",
    "stalled": "propulsion/engine/stalled",
    "seized": "propulsion/engine/seized",
    "aug_cmd": "derived/aug-cmd",
    "aug_active": "derived/aug-active",
    "fbx": "forces/fbx-prop-lbs",
    "fby": "forces/fby-prop-lbs",
    "fbz": "forces/fbz-prop-lbs",
    "mx": "moments/l-prop-lbsft",
    "my": "moments/m-prop-lbsft",
    "mz": "moments/n-prop-lbsft",
}
IN_COLS = {
    "throttle_pos": "fcs/throttle-pos-norm", "mach": "velocities/mach",
    "density_alt": "atmosphere/density-altitude", "density_ratio": "atmosphere/sigma",
    "temperature": "atmosphere/T-R", "qbar": "aero/qbar-psf",
    "cg_x": "inertia/cg-x-in", "cg_y": "inertia/cg-y-in", "cg_z": "inertia/cg-z-in",
}
EXTRA = ["propulsion/engine/set-running", "propulsion/total-fuel-lbs"]


@pytest.fixture(scope="session")
def data():
    names = sorted(set(REF.values()) | set(IN_COLS.values()) | set(EXTRA))
    runs = []
    for f in RUNS:
        d = np.load(f, allow_pickle=False)
        cols = list(d["cols"])
        X = d["X"]
        idx = {c: i for i, c in enumerate(cols)}
        runs.append((os.path.basename(f), {n: np.ascontiguousarray(X[:, idx[n]]) for n in names}))
    return runs


@pytest.fixture(scope="session")
def params():
    return E.load_params("cpu")


@pytest.fixture
def tr(request):
    rep = request.config.pluginmanager.getplugin("terminalreporter")

    def w(s=""):
        rep.write_line(s)
    return w


def _cat(runs, name):
    return np.concatenate([r[1][name] for r in runs])


def _err(ours, ref, scale):
    den = np.abs(ref) + scale * 1e-9
    diff = np.abs(ours - ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(den == 0.0, np.where(diff == 0.0, 0.0, np.inf), diff / den)
    return e


def _scales(runs):
    return {k: float(np.percentile(np.abs(_cat(runs, c)), 95)) for k, c in REF.items()}


def _report(tr, title, errs, where, absmax, scales):
    tr("")
    tr(title)
    tr(f"{'quantity':16s} {'max rel err':>12s} {'max abs err':>12s} {'scale(p95)':>12s}  worst (file,row)   verdict")
    ok = True
    for k in REF:
        m = errs[k]
        v = "PASS" if m <= GATE else "FAIL"
        ok &= m <= GATE
        tr(f"{k:16s} {m:12.3e} {absmax[k]:12.3e} {scales[k]:12.4g}  {where[k]!s:28s} {v}")
    return ok


def _single_step_all(params, runs, shift=(), dt=E.DT_DEFAULT):
    """(a) single-step over every row k>=1 of every run, in one batch. `shift`: names of inputs
    taken from row k-1 instead of row k (alignment experiments)."""
    ins = {n: [] for n in IN_COLS}
    prev = {"n1": [], "n2": [], "pps": [], "tsfc": [], "fuel_used": [], "aug": []}
    refs = {k: [] for k in REF}
    where = []
    for name, r in runs:
        T = len(r["fcs/throttle-pos-norm"])
        for n, c in IN_COLS.items():
            a = r[c]
            ins[n].append(a[:-1] if n in shift else a[1:])
        prev["n1"].append(r["propulsion/engine/n1"][:-1])
        prev["n2"].append(r["propulsion/engine/n2"][:-1])
        prev["pps"].append(r["propulsion/engine/fuel-flow-rate-pps"][:-1])
        prev["tsfc"].append(r["propulsion/engine/tsfc"][:-1])
        prev["fuel_used"].append(r["propulsion/engine/fuel-used-lbs"][:-1])
        prev["aug"].append(r["fcs/throttle-pos-norm"][:-1] > 1.0)
        for k, c in REF.items():
            refs[k].append(r[c][1:])
        where += [(name, i) for i in range(1, T)]
    ins = {n: torch.from_numpy(np.concatenate(v)) for n, v in ins.items()}
    pv = {n: torch.from_numpy(np.concatenate(v)) for n, v in prev.items()}
    refs = {k: np.concatenate(v) for k, v in refs.items()}
    N = len(where)
    # row-0 -> row-1 : previous row is the (hidden-state) initial row; rebuild with initial_state
    first = np.cumsum([0] + [len(r[1]["fcs/throttle-pos-norm"]) - 1 for r in runs])[:-1]
    ff = pv["pps"] * 3600.0
    n2 = pv["n2"]
    st = E.EngineState(
        n1=pv["n1"], n2=n2, n2norm=(n2 - params.idle_n2) / (params.max_n2 - params.idle_n2), ff_pph=ff,
        tsfc_corr=pv["tsfc"], fuel_used=pv["fuel_used"], augmentation=pv["aug"],
        phase=torch.full((N,), E.P_RUN, dtype=torch.int64), running=torch.ones(N, dtype=torch.bool),
        starter=torch.zeros(N, dtype=torch.bool), cutoff=torch.zeros(N, dtype=torch.bool),
        starved=torch.zeros(N, dtype=torch.bool), stalled=torch.zeros(N, dtype=torch.bool),
        seized=torch.zeros(N, dtype=torch.bool))
    # row 1 of each run: hidden FuelFlow_pph of row 0 is not 0 -> use initial_state of row 0 inputs
    row0 = {n: torch.tensor([r[1][c][0] for r in runs]) for n, c in IN_COLS.items()}
    st0, _ = E.initial_state(params, row0)
    fi = torch.from_numpy(first)
    repl = {f: getattr(st, f).clone() for f in st._fields}
    for f in st._fields:
        repl[f][fi] = getattr(st0, f)
    st = E.EngineState(**repl)
    _, out = E.step(params, st, ins, dt=dt)
    return out, refs, where


def _fold(errs_by_q, where):
    e, w = {}, {}
    for k, arr in errs_by_q.items():
        i = int(np.argmax(arr))
        e[k] = float(arr[i])
        w[k] = where[i]
    return e, w


def test_single_step(data, params, tr):
    scales = _scales(data)
    out, refs, where = _single_step_all(params, data)
    errs, absmax = {}, {}
    arrs = {}
    for k in REF:
        ours = out[k].numpy()
        arrs[k] = _err(ours, refs[k], scales[k])
        absmax[k] = float(np.max(np.abs(ours - refs[k])))
    e, w = _fold(arrs, where)
    ok = _report(tr, f"(a) single step, {len(where)} steps from {len(data)} runs", e, w, absmax, scales)
    assert ok


def _rolling(params, runs, dt=E.DT_DEFAULT):
    B = len(runs)
    L = [len(r[1]["fcs/throttle-pos-norm"]) for r in runs]
    Tm = max(L)
    inp = {}
    for n, c in IN_COLS.items():
        a = np.empty((Tm, B))
        for j, (_, r) in enumerate(runs):
            x = r[c]
            a[: len(x), j] = x
            a[len(x):, j] = x[-1]
        inp[n] = torch.from_numpy(a)
    st, out = E.initial_state(params, {n: v[0] for n, v in inp.items()})
    res = {k: np.empty((Tm, B)) for k in REF}
    phases = np.empty((Tm, B), dtype=np.int64)
    for k in res:
        res[k][0] = out[k].numpy()
    phases[0] = st.phase.numpy()
    flags = np.zeros(B, dtype=bool)
    for t in range(1, Tm):
        st, out = E.step(params, st, {n: v[t] for n, v in inp.items()}, dt=dt)
        for k in res:
            res[k][t] = out[k].numpy()
        phases[t] = st.phase.numpy()
        flags |= (st.stalled | st.seized | st.starved | st.cutoff | ~st.running).numpy()
    return res, phases, flags, L


def test_rolling(data, params, tr):
    scales = _scales(data)
    res, phases, flags, L = _rolling(params, data)
    arrs, absmax = {}, {}
    where = []
    for j, (name, _) in enumerate(data):
        where += [(name, i) for i in range(L[j])]
    for k, c in REF.items():
        ours = np.concatenate([res[k][: L[j], j] for j in range(len(data))])
        ref = _cat(data, c)
        arrs[k] = _err(ours, ref, scales[k])
        absmax[k] = float(np.max(np.abs(ours - ref)))
    e, w = _fold(arrs, where)
    ok = _report(tr, f"(b) rolling from row 0, {len(where)} rows from {len(data)} runs", e, w, absmax, scales)
    # phase coverage: engine stays in Run, flags never raised
    in_run = all((phases[: L[j], j] == E.P_RUN).all() for j in range(len(data)))
    tr(f"phase == Run on every row of every run: {in_run}; stalled/seized/starved/cutoff/not-running ever set: {bool(flags.any())}")
    assert ok
    assert in_run and not flags.any()


def test_coverage(data, params, tr):
    """Branch coverage of the recorded data (what the 1e-9 result actually exercised)."""
    tp = _cat(data, "fcs/throttle-pos-norm")
    mach = _cat(data, "velocities/mach")
    dalt = _cat(data, "atmosphere/density-altitude")
    aug_prev = np.concatenate([r[1]["fcs/throttle-pos-norm"][:-1] > 1.0 for r in data])
    aug_now = np.concatenate([r[1]["fcs/throttle-pos-norm"][1:] > 1.0 for r in data])
    n2 = _cat(data, "propulsion/engine/n2")
    ff = _cat(data, "propulsion/engine/fuel-flow-rate-pps") * 3600.0
    tr("")
    tr("data coverage of engine branches")
    tr(f"  rows {len(tp)}; throttle-pos range [{tp.min():.4f}, {tp.max():.4f}]; tp==0 rows {int((tp == 0).sum())}; tp>1 (aug) rows {int((tp > 1).sum())}")
    tr(f"  aug off->on steps {int((~aug_prev & aug_now).sum())}, on->off steps {int((aug_prev & ~aug_now).sum())}, on->on {int((aug_prev & aug_now).sum())}")
    tr(f"  mach range [{mach.min():.4f}, {mach.max():.4f}] (MilThrust table max 1.4, Aug 2.6, Idle 1.0); rows beyond Idle table {int((mach > 1.0).sum())}, beyond Mil table {int((mach > 1.4).sum())}")
    tr(f"  density-altitude range [{dalt.min():.1f}, {dalt.max():.1f}] (table -10000..60000)")
    tr(f"  n2 range [{n2.min():.4f}, {n2.max():.4f}]; fuel flow pph range [{ff[ff > 0].min():.1f}, {ff.max():.1f}] (IdleFF {params.idle_ff:.2f})")
    tr(f"  stalled/seized recorded nonzero rows: {int((_cat(data, 'propulsion/engine/stalled') != 0).sum())}/{int((_cat(data, 'propulsion/engine/seized') != 0).sum())}")
    assert (_cat(data, "propulsion/engine/stalled") == 0).all() and (_cat(data, "propulsion/engine/seized") == 0).all()


def test_alignment_and_dt(data, params, tr):
    """Which inputs belong to 'this row' and which dt the engine uses (single-step, all rows)."""
    scales = _scales(data)
    tr("")
    tr("alignment / dt experiment: worst relative error of (n2, thrust, fuel_flow_pps) in single step")
    rows = [("same row for all inputs (baseline)", (), E.DT_DEFAULT)]
    for n in ("throttle_pos", "mach", "density_alt", "density_ratio", "temperature", "qbar"):
        rows.append((f"{n} from previous row", (n,), E.DT_DEFAULT))
    rows.append(("dt = 1/120 instead of 1/60", (), 1.0 / 120.0))
    base = None
    for label, shift, dt in rows:
        out, refs, where = _single_step_all(params, data, shift=shift, dt=dt)
        m = {}
        for k in ("n2", "thrust", "fuel_flow_pps"):
            m[k] = float(np.max(_err(out[k].numpy(), refs[k], scales[k])))
        tr(f"  {label:42s} n2 {m['n2']:9.2e}  thrust {m['thrust']:9.2e}  ff {m['fuel_flow_pps']:9.2e}")
        if base is None:
            base = m
            assert max(m.values()) <= GATE
        elif shift == ("qbar",):
            assert max(m.values()) <= GATE  # qbar is read only outside the Run phase (Off/Stall/Seize/Start)
        else:
            assert max(m.values()) > GATE, label  # the alternatives must be distinguishable


# --------------------------------------------------------------------------- init sequence emulation
def _tb(B, v):
    return torch.full((B,), v, dtype=torch.bool)


def _reset_state(p, B):
    z = torch.zeros(B, dtype=torch.float64)
    return E.EngineState(n1=z.clone(), n2=z.clone(), n2norm=z.clone(), ff_pph=z.clone(), tsfc_corr=z.clone(),
                         fuel_used=z.clone(), augmentation=_tb(B, False),
                         phase=torch.full((B,), E.P_OFF, dtype=torch.int64), running=_tb(B, False),
                         starter=_tb(B, False), cutoff=_tb(B, True), starved=_tb(B, False),
                         stalled=_tb(B, False), seized=_tb(B, False))


def test_init_sequence_matches_initial_state(data, params, tr):
    """Replays the HostPlant build sequence through step() (RunIC with dT=0, starter_cmd=1, first run(),
    set-running -> InitRunning + GetSteadyState loop at TotalDeltaT=0.5) from the ResetToIC state and checks
    that it converges to initial_state() (the closed form used for row 0) in every field."""
    B = len(data)
    inp0 = {n: torch.tensor([r[c][0] for _, r in data]) for n, c in IN_COLS.items()}
    zero_tp = dict(inp0, throttle_pos=torch.zeros(B, dtype=torch.float64))
    one_tp = dict(inp0, throttle_pos=torch.ones(B, dtype=torch.float64))
    st = _reset_state(params, B)
    st, _ = E.step(params, st, zero_tp, dt=0.0)                       # run_ic(): dT = 0 -> Trim
    assert (st.phase == E.P_TRIM).all()
    st = st._replace(starter=_tb(B, True))                              # propulsion/starter_cmd = 1
    st, _ = E.step(params, st, zero_tp)                                 # first run()
    assert (st.phase == E.P_SPINUP).all()
    # FGTurbine::InitRunning(): Cutoff=false, Running=true, N2=Idle+ThrottlePos(member=0)*factor, then Calculate()
    st = st._replace(cutoff=_tb(B, False), running=_tb(B, True),
                     n2=torch.full((B,), params.idle_n2, dtype=torch.float64),
                     n1=torch.full((B,), params.idle_n1, dtype=torch.float64))
    st, _ = E.step(params, st, one_tp)
    st = st._replace(phase=torch.full((B,), E.P_RUN, dtype=torch.int64))  # return phase = tpRun
    seen = set()
    last_thrust = None
    for it in range(600):                                               # GetSteadyState(): dt = 0.5
        st, out = E.step(params, st, one_tp, dt=0.5)
        seen.update(st.phase.unique().tolist())
        if it >= 300:
            assert last_thrust is None or torch.equal(last_thrust, out["thrust"])
            last_thrust = out["thrust"]
    ref_st, ref_out = E.initial_state(params, inp0)
    tr("")
    tr(f"init-sequence emulation (RunIC dT=0, starter, first run, InitRunning, steady loop dt=0.5): phases visited after InitRunning {sorted(seen)} (1=Run, 3=Start)")
    for f in ("n1", "n2", "n2norm", "ff_pph", "tsfc_corr", "augmentation", "phase", "running", "starter", "cutoff", "stalled", "seized"):
        a, b = getattr(st, f), getattr(ref_st, f)
        d = (a.to(torch.float64) - b.to(torch.float64)).abs().max().item()
        tr(f"  {f:14s} max |emulated - closed form| = {d:.3e}")
        assert d <= 1e-12 * max(1.0, b.to(torch.float64).abs().max().item()), f
    assert torch.allclose(out["thrust"], ref_out["thrust"], rtol=0, atol=1e-9)
    # row 0 of the record
    for k, c in (("thrust", "propulsion/engine/thrust-lbs"), ("tsfc", "propulsion/engine/tsfc"), ("n1", "propulsion/engine/n1")):
        ref = np.array([r[c][0] for _, r in data])
        assert np.max(np.abs(ref_out[k].numpy() - ref)) <= 1e-9 * np.max(np.abs(ref))


# --------------------------------------------------------------------------- other phases vs live JSBSim
def _live_scenario(params, schedule, n_steps, alt_ft=20000.0):
    jsbsim = pytest.importorskip("jsbsim")
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    assert fdm.load_model("f16")
    fdm.set_dt(1.0 / 60.0)
    for k, v in (("ic/lat-gc-deg", 25.328), ("ic/long-gc-deg", 121.217), ("ic/h-sl-ft", alt_ft),
                 ("ic/psi-true-deg", 90.0), ("ic/theta-deg", 0.0), ("ic/phi-deg", 0.0), ("ic/vc-kts", 340.0)):
        fdm[k] = v
    assert fdm.run_ic()
    fdm["propulsion/starter_cmd"] = 1
    fdm["propulsion/refuel"] = 1
    full = (("propulsion/tank[0]/contents-lbs", 3486.0), ("propulsion/tank[1]/contents-lbs", 3486.0),
            ("propulsion/tank[2]/contents-lbs", 2991.0), ("propulsion/tank[3]/contents-lbs", 2991.0))
    for k, v in full:
        fdm[k] = v
    names = {"throttle_pos": "fcs/throttle-pos-norm", "mach": "velocities/mach",
             "density_alt": "atmosphere/density-altitude", "density_ratio": "atmosphere/sigma",
             "temperature": "atmosphere/T-R", "qbar": "aero/qbar-psf", "cg_x": "inertia/cg-x-in",
             "cg_y": "inertia/cg-y-in", "cg_z": "inertia/cg-z-in"}
    rd = lambda: {n: torch.tensor([fdm[c]], dtype=torch.float64) for n, c in names.items()}
    st = _reset_state(params, 1)
    st, _ = E.step(params, st, rd(), dt=0.0)  # run_ic() already ran inside fdm with dT = 0
    st = st._replace(starter=_tb(1, True))
    refs = {k: [] for k in ("n1", "n2", "thrust", "fuel_flow_pps")}
    ours = {k: [] for k in refs}
    phases = []
    sched = dict(schedule)
    for i in range(n_steps):
        for kind, val in sched.get(i, []):
            if kind == "throttle":
                fdm["fcs/throttle-cmd-norm"] = val
            elif kind == "cutoff":
                fdm["propulsion/cutoff_cmd"] = int(val)
                st = st._replace(cutoff=_tb(1, bool(val)))
            elif kind == "starter":
                fdm["propulsion/starter_cmd"] = int(val)
                st = st._replace(starter=_tb(1, bool(val)))
            elif kind == "stalled":
                fdm["propulsion/engine/stalled"] = int(val)
                st = st._replace(stalled=_tb(1, bool(val)))
            elif kind == "seized":
                fdm["propulsion/engine/seized"] = int(val)
                st = st._replace(seized=_tb(1, bool(val)))
        for k, v in full:
            fdm[k] = v
        fdm.run()
        st, out = E.step(params, st, rd())
        phases.append(int(st.phase[0]))
        for k, c in (("n1", "propulsion/engine/n1"), ("n2", "propulsion/engine/n2"),
                     ("thrust", "propulsion/engine/thrust-lbs"), ("fuel_flow_pps", "propulsion/engine/fuel-flow-rate-pps")):
            refs[k].append(fdm[c])
            ours[k].append(float(out[k][0]))
    return {k: np.array(v) for k, v in refs.items()}, {k: np.array(v) for k, v in ours.items()}, phases


SCENARIOS = {
    # cold start: SpinUp (cutoff on, starter on) -> Start (from N2 > 15) -> Run (~step 1440) -> aug -> Off (cutoff) -> SpinUp again
    "cold_start_run_off": ([(0, [("throttle", 0.6)]), (120, [("cutoff", False)]), (1700, [("throttle", 1.0)]),
                            (2000, [("cutoff", True)]), (2300, [("starter", False)])], 2600),
    # Start aborted: starter dropped during Start
    "start_aborted": ([(0, [("throttle", 0.3)]), (120, [("cutoff", False)]), (400, [("starter", False)])], 900),
    # Stall: set during Run, cleared by throttle to idle (< 0.01)
    "stall_clear": ([(0, [("throttle", 0.6)]), (120, [("cutoff", False)]), (1600, [("stalled", True)]),
                     (1900, [("throttle", 0.0)]), (2000, [("throttle", 0.6)])], 2300),
    # Seize during Run
    "seize": ([(0, [("throttle", 0.6)]), (120, [("cutoff", False)]), (1600, [("seized", True)])], 2100),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_other_phases_vs_live_jsbsim(params, tr, name):
    """Off/SpinUp/Start/Stall/Seize branches against a live JSBSim 1.3.1 run (not in the 191 recorded runs)."""
    sched, n = SCENARIOS[name]
    refs, ours, phases = _live_scenario(params, sched, n)
    tr("")
    seen = sorted(set(phases))
    worst = {}
    for k in refs:
        scale = max(np.percentile(np.abs(refs[k]), 95), 1e-300)
        worst[k] = float(np.max(np.abs(ours[k] - refs[k]) / (np.abs(refs[k]) + scale * 1e-9)))
    tr(f"live scenario {name}: phases visited {seen} (0 Off,1 Run,2 SpinUp,3 Start,4 Stall,5 Seize)  max rel err "
       + "  ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    assert max(worst.values()) <= GATE
