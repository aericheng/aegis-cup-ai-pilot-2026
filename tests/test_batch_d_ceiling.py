"""tools/batch_d_highq.py, the ceiling's runner (D3 C3, 2026-10-12; docs/batch-d-ceiling-c3-2026-10-12.md).

- the CLI's refusals: off Windows without --smoke, --settle fixed (or left at its default), --doublets, more than
  120 cells (one segment a cell: 120 pass the count); each exits 2 before the output folder is made (the plant
  builder is replaced by one that fails the test, so nothing is flown);
- CeilingMonitor, the stops decided row by row, on synthetic signals: seeded random ones and edge cases (window
  boundaries, a broken run of windows, several stops on one row, no Ps start, a Ps start at its threshold, S2 on its
  first evaluation and every evaluation after a late Ps start, non-finite values, also on an S1 window's last row
  and on an S2 evaluation), each checked against the C0 scans (s1_oscillation, ps_start_index, s2_thrust_limit,
  s4_abort) over the same rows and against the stop those scans give; ceiling_mismatches on a doctored record;
- ceiling_nz_ref_dev (S1's descriptive quantity) on synthetic signals, by hand and against a brute-force rewrite;
  ceiling_settings' values against the C0 constants written out again; the smoke guard's band;
- ceiling() on a stand-in flight that steps no plant: the commands it sends (the loop's own before tick 210, -0.0
  kept; the doublet from tick 210), the stops, the record (the S1 onset's and S2's points, the path after 10 s),
  a stop in the settle and on its last row, a non-finite CAS, a scan mismatch;
- the evidence scripts in runs/batch-d-ceiling-2026-10-12-windows: compare_rerun.py on synthetic run folders (every
  check it makes reports a difference) and c0_identity.py's checks on synthetic sources (every rule it has trips);
- 350 kt smoke runs (the tool's only off-Windows mode; every test that flies one is named test_smoke_*, which
  pytest_generate_tests below enforces, so -k "not smoke" flies nothing): the ceiling's 60 Hz CSV starts with the
  settle smoke's 211 lines byte for byte (also with --perturb-elevator 1e-6), a control-law replay written again
  from the definitions recomputes every tick's loop command, gamma term and the elevator sent (the doublet and the
  tick-0 perturbation included) bit for bit, the results and settings keys, and the C0 scans (and the descriptive
  quantity written again) on the CSV agree with the record.
No run at a ceiling cell here: the ceiling's runs are pre-registered (C4) before anyone sees one."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from tools import batch_b_handling as bb
from tools import batch_d_highq as bd

ROOT = Path(__file__).resolve().parent.parent
D3A_SETTLE = ROOT / "runs" / "batch-d-d3a-settle-2026-10-11-windows" / "settle-main"
EVIDENCE = ROOT / "runs" / "batch-d-ceiling-2026-10-12-windows"
COMPARE_RERUN = EVIDENCE / "compare_rerun.py"
C0_IDENTITY = EVIDENCE / "c0_identity.py"
PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]
GUARD = ("nz_g", "h_m", "cas_kt", "gamma_deg", "qbar_pa", "tas_mps")  # the runner's guard, written out again
ORDER = ("non-finite", "S4", "S1", "S2", "S3")
ENGAGE = 210


def pytest_generate_tests(metafunc):
    """A collection guard (pytest calls this for every test of the module before any fixture runs): a test that needs
    the smoke fixture, which flies the plant, must be named test_smoke_*, so that -k "not smoke" leaves out every test
    that steps the plant (the ones run outside safe_run)."""
    if "smoke" in metafunc.fixturenames and not metafunc.function.__name__.startswith("test_smoke_"):
        raise AssertionError(f"{metafunc.function.__name__} flies the plant (the smoke fixture): name it test_smoke_*")


def _r(x):
    """Exact comparison by repr: floats round-trip, NaN reads 'nan', -0.0 is not 0.0."""
    return repr(x)


# --------------------------------------------------------------------------
# The CLI's refusals (no plant)
# --------------------------------------------------------------------------
def _no_plant(*args, **kwargs):
    raise AssertionError("a refused run built a plant")


REFUSALS = {
    "formal-linux": (["--settle", "qsched"], "linux"),
    "formal-darwin": (["--settle", "qsched"], "darwin"),
    "settle-fixed": (["--smoke", "--settle", "fixed"], "linux"),
    "settle-left-at-its-default": (["--smoke"], "linux"),
    "settle-fixed-on-windows": (["--smoke", "--settle", "fixed"], "win32"),
    "doublets": (["--smoke", "--settle", "qsched", "--doublets", "0.05"], "linux"),
    "doublets-zero": (["--smoke", "--settle", "qsched", "--doublets", "0"], "linux"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_ceiling_refusals(tmp_path, monkeypatch, case):
    extra, platform = REFUSALS[case]
    monkeypatch.setattr(bd, "_build", _no_plant)
    out = tmp_path / "o"
    with pytest.raises(SystemExit) as exc:
        bd.main(PLANT_ARGS + ["--out", str(out), "--experiment", "ceiling"] + extra, platform=platform)
    assert exc.value.code == 2 and not out.exists()


class _Reached(Exception):
    pass


def test_ceiling_counts_one_run_per_cell(tmp_path, monkeypatch):
    # cells far from every D3 and ceiling cell (1,000-2,000 m, 200-310 kt), formal (win32); no plant is built
    monkeypatch.setattr(bd, "_build", _no_plant)
    monkeypatch.setattr(bd, "SETTLE_MODE", bd.SETTLE_MODE)  # main() sets both: restored after the test
    monkeypatch.setattr(bd, "PERTURB_ELEVATOR", bd.PERTURB_ELEVATOR)
    out = tmp_path / "o"

    def run(n_alt, n_cas):
        bd.main(PLANT_ARGS + ["--out", str(out), "--experiment", "ceiling", "--settle", "qsched", "--altitudes-m"]
                + [str(1000 + 100 * i) for i in range(n_alt)] + ["--cas-kt"] + [str(200 + 10 * i) for i in range(n_cas)],
                platform="win32")
    with pytest.raises(SystemExit) as exc:
        run(11, 11)  # 121 cells, one run each: over the 120 limit
    assert exc.value.code == 2 and not out.exists()
    # 120 cells (10 x 12) pass the count: main goes on to build the plant spec, stopped there

    def reached(args):
        raise _Reached()
    monkeypatch.setattr(bd, "spec_from_args", reached)
    with pytest.raises(_Reached):
        run(10, 12)
    assert not out.exists()


def test_ceiling_is_implemented_with_its_constants():
    assert "ceiling" in bd.IMPLEMENTED and bd.IMPLEMENTED == bd.EXPERIMENTS
    assert bd.SMOKE_CEILING_S == 60.0 and bd.SMOKE_CEILING_S >= 30.0 and bd.CEILING_MAX_S == 600.0
    assert bd.CEILING_STOP_ORDER == ORDER and bd.CEILING_GUARD_FIELDS == GUARD
    assert bd.CEILING_DESCRIPTIVE_G == (0.05, 0.15)
    assert bd.QSCHED_CEILING == bd.QSCHED_D3._replace(k_gamma=0.15)  # C0's, unchanged


def test_ceiling_settings_values():
    # every ceiling key against its value written out again (C0: docs/batch-d-d3-c0-2026-10-11.md section 5; the C3
    # runner's own: docs/batch-d-ceiling-c3-2026-10-12.md section 4), not against the tool's constants
    s = bd.ceiling_settings(600.0)
    want = {"max_s": 600.0, "max_ticks": 36000, "smoke_ceiling_s": 60.0, "ceiling_k_gamma": 0.15,
            "ceiling_engage_tick": 210, "ceiling_s1_window_ticks": 60, "ceiling_s1_p2p_g": 0.05, "ceiling_s1_windows": 3,
            "ceiling_doublet": 1e-4, "ceiling_doublet_period_s": 2.0, "ceiling_doublet_side_s": 0.2,
            "ceiling_aeq_window_s": 10.0, "ceiling_dvdt": 0.01, "ceiling_dvdt_note": 0.05, "ceiling_dvdt_unit": "m/s^2",
            "ceiling_ps_bin_kt": 10.0, "ceiling_ps_start_g": 0.15, "ceiling_max_s": 600.0, "ceiling_abort_after_s": 10.0,
            "ceiling_dh_abort_m": 150.0, "ceiling_gamma_abort_deg": 1.0, "crash_alt_m": 50.0,
            "ceiling_stop_order": list(ORDER), "ceiling_guard_fields": list(GUARD) + ["u"],
            "ceiling_descriptive_g": [0.05, 0.15]}
    assert {k: _r(s[k]) for k in want} == {k: _r(v) for k, v in want.items()}
    assert s["qsched_ceiling"] == dict(bd.QSCHED_D3._replace(k_gamma=0.15)._asdict())
    assert set(s) == CEILING_SETTINGS and bd.ceiling_settings(60.0)["max_ticks"] == 3600


def test_low_q_guard_of_the_ceiling():
    # _smoke_guard_ceiling, the --smoke ceiling run's band, on made-up results (no plant)
    def guard(q_kpa, cas_kt):
        bd._smoke_guard_ceiling({"path": {"qbar_max_kpa": q_kpa, "cas_max_kt": cas_kt}})
    guard(30.0, 420.0)  # on the band's edges: 30 kPa and 400 + 20 kt
    for q, c in ((30.001, 400.0), (20.0, 420.1), (float("nan"), 400.0), (20.0, float("nan"))):
        with pytest.raises(RuntimeError, match="left the low-q band"):
            guard(q, c)


# --------------------------------------------------------------------------
# CeilingMonitor on synthetic signals, against the C0 scans
# --------------------------------------------------------------------------
def _rows(n, nz=None, tas=None, h=None, gamma=None, qbar=None, cas=None, h0=6000.0):
    """n synthetic 60 Hz rows, row k the one after tick k (t = (k + 1) / 60), with every field the stops read."""
    rows = []
    for k in range(n):
        v = tas[k] if tas is not None else 250.0 + 0.5 * (k + 1) / 60.0
        rows.append({"t_s": (k + 1) / 60.0, "nz_g": nz[k] if nz is not None else 1.0,
                     "h_m": h[k] if h is not None else h0, "tas_mps": v,
                     "cas_kt": cas[k] if cas is not None else 1.2 * v, "mach": v / 300.0,
                     "qbar_pa": qbar[k] if qbar is not None else 40000.0,
                     "gamma_deg": gamma[k] if gamma is not None else 0.0, "thrust_lbf": 20000.0, "alpha_deg": 1.0,
                     "weight_lb": 25000.0})
    return rows


def _osc(pattern, n=None, start=ENGAGE):
    """nz of a 10 Hz oscillation (sin(pi k / 3) at 60 Hz) whose amplitude is set per 1 s window from ``start``: "h"
    0.035 (peak to peak about 0.0606 g, over S1's 0.05), "l" 0.01 (0.0173 g); 0.01 elsewhere."""
    amp = {"h": 0.035, "l": 0.01}
    n = n if n is not None else start + 60 * len(pattern)
    return [1.0 + (amp[pattern[(k - start) // 60]] if start <= k < start + 60 * len(pattern) else 0.01)
            * math.sin(math.pi * k / 3.0) for k in range(n)]


def _not_finite(row, u):
    return [k for k in GUARD if not math.isfinite(row[k])] + ([] if math.isfinite(u) else ["u"])


def _first_trips(rows, nz_ref, us, h0, max_ticks):
    """The first row each stop trips on, from the C0 scans over all the rows (each scan ends at its first trip, so
    that row is the same on any prefix that holds it) and the guard written out again; None: never."""
    nz = [r["nz_g"] for r in rows]
    p = bd.ps_start_index(nz, nz_ref, ENGAGE)
    s2 = bd.s2_thrust_limit(rows, p) if p is not None else None
    return {"non-finite": next((i for i, (r, u) in enumerate(zip(rows, us)) if _not_finite(r, u)), None),
            "S4": next((i for i, (r, u) in enumerate(zip(rows, us)) if bd.s4_abort(r, u, h0)), None),
            "S1": bd.s1_oscillation(nz, ENGAGE)["stop_index"],
            "S2": s2["stop_index"] if s2 else None,
            "S3": max_ticks - 1 if max_ticks <= len(rows) else None}


def _scans_agree(mon, rows, nz_ref):
    """The monitor's record equals the C0 scans over ``rows`` (the rows it saw), item by item."""
    nz = [r["nz_g"] for r in rows]
    s1 = bd.s1_oscillation(nz, ENGAGE)
    assert _r(mon.s1_p2p) == _r(s1["p2p"]) and mon.s1_onset == s1["onset"] and mon.s1_stop_index == s1["stop_index"]
    p = bd.ps_start_index(nz, nz_ref, ENGAGE)
    assert mon.ps_start == p
    if p is None:
        assert mon.s2_a_eq == [] and mon.s2_note_index is None and mon.s2_stop_index is None
    else:
        s2 = bd.s2_thrust_limit(rows, p)
        assert _r(mon.s2_a_eq) == _r(s2["a_eq"])
        assert mon.s2_note_index == s2["note_index"] and mon.s2_stop_index == s2["stop_index"]


def _check(rows, nz_ref=None, us=None, h0=6000.0, max_ticks=None):
    """Flies the monitor over the rows until it stops; checks its stop against _first_trips and its record against
    the C0 scans (and ceiling_mismatches) over the rows it saw. Returns the monitor."""
    n = len(rows)
    nz_ref = nz_ref if nz_ref is not None else [1.0] * n
    us = us if us is not None else [0.0] * n
    max_ticks = max_ticks if max_ticks is not None else n
    mon = bd.CeilingMonitor(h0, max_ticks)
    for r, x, u in zip(rows, nz_ref, us):
        if mon.push(r, x, u) is not None:
            break
    first = _first_trips(rows, nz_ref, us, h0, max_ticks)
    hit = [i for i in first.values() if i is not None]
    if not hit:
        assert mon.stop_index is None and mon.reason is None and len(mon.rows) == n
        seen = n
    else:
        stop = min(hit)
        conds = [c for c in ORDER if first[c] == stop]
        assert mon.stop_index == stop and [c for c, _ in mon.triggered] == conds and mon.reason == conds[0]
        seen = stop + 1
        assert len(mon.rows) == seen
        assert bd.ceiling_mismatches(mon, bd.ceiling_rescan(rows[:seen], nz_ref[:seen], us[:seen], h0)) == []
    _scans_agree(mon, rows[:seen], nz_ref[:seen])
    return mon


def test_monitor_s1_on_window_boundaries():
    # three high windows from the engagement: S1 stops on the third one's last row, 210 + 3 * 60 - 1
    mon = _check(_rows(600, nz=_osc("hhh", n=600)))
    assert mon.reason == "S1" and mon.stop_index == 389 and mon.s1_onset == 210 and len(mon.s1_p2p) == 3
    # one row short of it: the third window is not complete, nothing stops
    mon = _check(_rows(389, nz=_osc("hhh", n=389)), max_ticks=10_000)
    assert mon.stop_index is None and len(mon.s1_p2p) == 2
    # the windows stay aligned to the engagement whatever the signal does: an oscillation from row 233 on (inside
    # the first window) still stops on a window's last row
    nz = [1.0 + (0.035 if k >= 233 else 0.0) * math.sin(math.pi * k / 3.0) for k in range(800)]
    mon = _check(_rows(800, nz=nz))
    assert mon.reason == "S1" and (mon.s1_onset - 210) % 60 == 0 and (mon.stop_index - 209) % 60 == 0


def test_monitor_s1_needs_an_unbroken_run():
    mon = _check(_rows(800, nz=_osc("hhlhhh", n=800)))
    assert mon.reason == "S1" and mon.s1_onset == 390 and mon.stop_index == 569  # C0's hand values
    assert [p >= 0.05 for p in mon.s1_p2p] == [True, True, False, True, True, True]
    mon = _check(_rows(650, nz=_osc("hhlhlhh", n=650)))  # never three in a row: S3 on the last row
    assert mon.reason == "S3" and mon.triggered == [("S3", mon.triggered[0][1])] and mon.stop_index == 649
    assert [p >= 0.05 for p in mon.s1_p2p] == [True, True, False, True, False, True, True]


def _all_on_row_809(drop=()):
    """S1, S2 and S3 on row 809, plus S4 (|gamma| > 1 deg after 10 s) and the guard (a NaN qbar) there unless
    dropped: windows 7-9 from 210 high (onset 630, the third ends on 809), the Ps start 210 (nz on its reference),
    a constant TAS so a_eq is 0 on S2's first evaluation (210 + 599 = 809), max_ticks 810."""
    pattern = "lllllll" + "hhh"
    rows = _rows(900, nz=_osc(pattern, n=900), tas=[250.0] * 900)
    if "S4" not in drop:
        rows[809]["gamma_deg"] = 1.5
    if "non-finite" not in drop:
        rows[809]["qbar_pa"] = float("nan")
    return rows


@pytest.mark.parametrize("drop, want", [
    ((), ["non-finite", "S4", "S1", "S2", "S3"]),
    (("non-finite",), ["S4", "S1", "S2", "S3"]),
    (("non-finite", "S4"), ["S1", "S2", "S3"])])
def test_monitor_several_stops_on_one_row(drop, want):
    mon = _check(_all_on_row_809(drop), max_ticks=810)
    assert mon.stop_index == 809 and [c for c, _ in mon.triggered] == want and mon.reason == want[0]
    assert mon.s1_onset == 630 and mon.ps_start == 210 and mon.s2_a_eq[0][0] == 809 and mon.s2_note_index == 809
    # and with a later time limit, S3 drops out of the same row
    mon = _check(_all_on_row_809(drop), max_ticks=5000)
    assert [c for c, _ in mon.triggered] == [c for c in want if c != "S3"]


def test_monitor_without_a_ps_start():
    # nz 0.2 g off its reference throughout: no 36-row window within 0.15 g, so S2 is never evaluated
    mon = _check(_rows(1500, nz=[1.2] * 1500))
    assert mon.ps_start is None and mon.s2_a_eq == [] and mon.reason == "S3" and mon.stop_index == 1499
    assert bd.ceiling_nz_ref_dev(mon.rows, [1.0] * 1500, None) is None


def test_monitor_s2_on_its_first_evaluation():
    mon = _check(_rows(2000, tas=[250.0] * 2000))  # a constant TAS: a_eq 0 < 0.01 at once
    assert mon.reason == "S2" and mon.ps_start == 210 and mon.stop_index == 809
    assert mon.s2_a_eq == [(809, mon.s2_a_eq[0][1])] and mon.s2_note_index == 809 and abs(mon.s2_a_eq[0][1]) < 1e-9
    nz = [1.0] * 2000
    for k in range(200, 230):
        nz[k] = 1.3  # a bump around the engagement delays the Ps start to 265 (C0's test), S2 to 265 + 599
    mon = _check(_rows(2000, nz=nz, tas=[250.0] * 2000))
    assert mon.ps_start == 265 and mon.reason == "S2" and mon.stop_index == 864
    # accelerating at 0.02 m/s^2: the note (< 0.05) on the first evaluation, no stop until S3
    mon = _check(_rows(1500, tas=[250.0 + 0.02 * (k + 1) / 60.0 for k in range(1500)]))
    assert mon.s2_note_index == 809 and mon.s2_stop_index is None and mon.reason == "S3"
    assert [i for i, _ in mon.s2_a_eq] == list(range(809, 1500, 60))


@pytest.mark.parametrize("field", GUARD + ("u",))
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"])
def test_monitor_non_finite(field, bad):
    rows, us = _rows(1500), [0.01] * 1500
    if field == "u":
        us[700] = bad
    else:
        rows[700][field] = bad
    mon = _check(rows, us=us)
    assert mon.stop_index == 700 and mon.reason == "non-finite" and mon.triggered[0] == (
        "non-finite", "not finite: " + field)
    if bad != bad:  # a NaN: s4_abort alone does not see it (abs(NaN) > 15 is False)
        assert bd.s4_abort(rows[700], us[700], 6000.0) is None


def test_monitor_non_finite_nz_on_an_s1_window_end():
    # windows 6-8 from 210 high: S1 completes on 749 (690 + 59), where nz is NaN too: the guard and S1 on one row
    # (s1_window_p2p's max() and min() skip a NaN on the window's last row, in the monitor and in the C0 scan alike)
    nz = _osc("llllllhhh", n=900)
    nz[749] = float("nan")
    mon = _check(_rows(900, nz=nz))
    assert mon.stop_index == 749 and [c for c, _ in mon.triggered] == ["non-finite", "S1"] and mon.s1_onset == 570
    assert mon.triggered[0][1] == "not finite: nz_g" and len(mon.s1_p2p) == 9 and math.isfinite(mon.s1_p2p[-1])


def test_monitor_non_finite_tas_on_an_s2_evaluation():
    # a constant TAS (a_eq 0 from S2's first evaluation, 809) but NaN on row 809: that evaluation's a_eq is NaN, not
    # below 0.01, so the guard alone stops there; the monitor and the C0 scan record the NaN a_eq alike
    tas = [250.0] * 1500
    tas[809] = float("nan")
    mon = _check(_rows(1500, tas=tas))
    assert mon.stop_index == 809 and mon.triggered == [("non-finite", "not finite: cas_kt, tas_mps")]
    assert [i for i, _ in mon.s2_a_eq] == [809] and math.isnan(mon.s2_a_eq[0][1]) and mon.s2_note_index is None


def test_monitor_late_ps_start_then_every_s2_evaluation():
    # the bump of test_monitor_s2_on_its_first_evaluation delays the Ps start to 265; at 0.02 m/s^2 the note comes on
    # S2's first evaluation (265 + 599) and S2 is evaluated every 60 rows after it until S3
    nz = [1.0] * 1500
    for k in range(200, 230):
        nz[k] = 1.3
    mon = _check(_rows(1500, nz=nz, tas=[250.0 + 0.02 * (k + 1) / 60.0 for k in range(1500)]))
    assert mon.ps_start == 265 and mon.s2_note_index == 864 and mon.s2_stop_index is None and mon.reason == "S3"
    assert [i for i, _ in mon.s2_a_eq] == list(range(864, 1500, 60))


def test_monitor_ps_start_at_its_threshold():
    # nz 0.15 g on a reference of 0 g: |nz - nz_ref| is 0.15 exactly, on the threshold (<=): the Ps start is the
    # engagement; one float above it, never
    mon = _check(_rows(900, nz=[0.15] * 900), nz_ref=[0.0] * 900)
    assert mon.ps_start == 210 and abs(0.15 - 0.0) == bd.CEILING_PS_START_G
    mon = _check(_rows(900, nz=[math.nextafter(0.15, 1.0)] * 900), nz_ref=[0.0] * 900)
    assert mon.ps_start is None and mon.s2_a_eq == []


def _random_case(seed):
    """Synthetic rows from a seeded generator: noise and 10 Hz bursts on nz, a wandering nz_ref, sometimes nz held
    off it (a late or missing Ps start), piecewise accelerations (some below 0.01 m/s^2), a u random walk that can
    reach 0.2, sometimes a height or gamma excursion, sometimes a non-finite value; max_ticks below, at or above the
    row count."""
    rng = random.Random(seed)
    n = rng.randint(700, 2400)
    noise = rng.choice([0.0005, 0.003, 0.008])
    amp = [0.0] * n
    for _ in range(rng.randint(0, 3)):
        a0, ln, a = rng.randint(150, n - 1), rng.randint(40, 500), rng.choice([0.008, 0.02, 0.035, 0.06])
        for k in range(a0, min(n, a0 + ln)):
            amp[k] = max(amp[k], a)
    ref, nz_ref = 1.0, []
    for k in range(n):
        if k >= ENGAGE:
            ref = min(1.05, max(0.95, ref + rng.gauss(0.0, 0.0008)))
        nz_ref.append(ref)
    off = [0.0] * n
    if rng.random() < 0.35:
        a0, ln, o = rng.randint(150, 500), rng.choice([30, 120, n]), rng.choice([0.2, -0.25])
        for k in range(a0, min(n, a0 + ln)):
            off[k] = o
    nz = [nz_ref[k] + off[k] + amp[k] * math.sin(math.pi * k / 3.0) + rng.gauss(0.0, noise) for k in range(n)]
    tas, v, acc = [], 250.0, rng.choice([0.3, 0.06, 0.02])
    for k in range(n):
        if rng.random() < 1.0 / 400.0:
            acc = rng.choice([0.3, 0.06, 0.02, 0.008, -0.01])
        v += acc / 60.0
        tas.append(v)
    h = [6000.0 + 0.002 * k + rng.gauss(0.0, 0.05) for k in range(n)]
    gamma = [rng.gauss(0.0, 0.05) for _ in range(n)]
    us, u, du = [], 0.0, rng.choice([0.0005, 0.002, 0.006])
    for k in range(n):
        u = max(-0.25, min(0.25, u + rng.gauss(0.0, du)))
        us.append(u)
    if rng.random() < 0.3:
        k = rng.randint(0, n - 1)
        if rng.random() < 0.5:
            h[k] += rng.choice([160.0, -170.0])
        else:
            gamma[k] = rng.choice([1.2, -1.5])
    rows = _rows(n, nz=nz, tas=tas, h=h, gamma=gamma)
    if rng.random() < 0.3:
        k, field = rng.randint(0, n - 1), rng.choice(GUARD + ("u",))
        bad = rng.choice([float("nan"), float("inf"), -float("inf")])
        if field == "u":
            us[k] = bad
        else:
            rows[k][field] = bad
    max_ticks = rng.choice([n, n - rng.randint(1, 300), n + 50])
    return rows, nz_ref, us, max_ticks


SEEDS = list(range(1, 25))


def test_monitor_random_signals():
    reasons = []
    for seed in SEEDS:
        rows, nz_ref, us, max_ticks = _random_case(seed)
        mon = _check(rows, nz_ref, us, 6000.0, max_ticks)
        reasons.append(mon.reason)
    # the seeds reach every kind of stop, and a run the data ends before any stop
    assert set(reasons) >= {"non-finite", "S4", "S1", "S2", "S3", None}, reasons


def test_mismatches_catch_a_doctored_record():
    # S1 windows high, low, high, high, then low (no stop); 0.5 m/s^2 until row 900, then a constant TAS: the
    # trailing 10 s a_eq falls below 0.05 (the note) and then 0.01 (S2) before the data ends
    rows = _rows(1500, nz=_osc("hlhh" + "l" * 10, n=1500), tas=[250.0 + 0.5 * min(k, 900) / 60.0 for k in range(1500)])
    nz_ref, us = [1.0] * 1500, [0.0] * 1500
    mon = _check(rows, nz_ref, us)
    assert mon.reason == "S2" and len(mon.s1_p2p) > 3 and len(mon.s2_a_eq) > 3
    n = mon.stop_index + 1
    scans = bd.ceiling_rescan(rows[:n], nz_ref[:n], us[:n], 6000.0)
    assert bd.ceiling_mismatches(mon, scans) == []
    doctor = {
        "Ps start": lambda m: setattr(m, "ps_start", m.ps_start + 1),
        "S1 p2p": lambda m: m.s1_p2p.__setitem__(1, math.nextafter(m.s1_p2p[1], 1.0)),
        "S1 onset": lambda m: setattr(m, "s1_onset", 210),
        "S2 a_eq": lambda m: m.s2_a_eq.pop(0),
        "S2 note row": lambda m: setattr(m, "s2_note_index", None),
        "S2 stop row": lambda m: setattr(m, "s2_stop_index", m.s2_stop_index - 60),
        "triggered": lambda m: m.triggered.append(("S3", "a made-up time limit")),
        "reason": lambda m: setattr(m, "reason", "S3"),
        "stop row": lambda m: setattr(m, "stop_index", m.stop_index - 1),
    }
    for what, change in doctor.items():
        m = copy.deepcopy(mon)
        change(m)
        out = bd.ceiling_mismatches(m, scans)
        assert out and any(x.startswith(what + ":") for x in out), (what, out)
    # and a scan that saw an S4 row the monitor did not stop on
    out = bd.ceiling_mismatches(mon, dict(scans, first_s4=5))
    assert any(x.startswith("first S4 row:") for x in out) and any(x.startswith("triggered:") for x in out)
    with pytest.raises(RuntimeError):
        mon.push(rows[-1], 1.0, 0.0)  # nothing after the stop


def test_monitor_signed_zero_and_nan_count_in_the_check():
    assert bd._same([0.0, float("nan")], [0.0, float("nan")]) and not bd._same([0.0], [-0.0])
    assert not bd._same((1, 0.5), [1, 0.5]) and not bd._same(1, 1.0) and bd._same({"a": [1.5]}, {"a": [1.5]})
    assert bd.ceiling_nonfinite({k: 1.0 for k in GUARD}, 0.0) == []
    assert bd.ceiling_nonfinite(dict({k: 1.0 for k in GUARD}, cas_kt=float("nan"), h_m=None), float("inf")) == [
        "h_m", "cas_kt", "u"]


# --------------------------------------------------------------------------
# ceiling_nz_ref_dev, S1's descriptive quantity (no plant)
# --------------------------------------------------------------------------
def _w_again(d, k):
    """w(k) written again: max |nz - nz_ref| over rows k - 35 .. k, NaN when one of them is."""
    win = d[k - 35:k + 1]
    return float("nan") if any(v != v for v in win) else max(win)


def _nz_ref_dev_again(rows, nz_ref, start):
    """ceiling_nz_ref_dev's readings by brute force over every k: (w(start), [(g, w(start) > g, first, upcross)])."""
    d = [abs(r["nz_g"] - x) for r, x in zip(rows, nz_ref)]
    w = {k: _w_again(d, k) for k in range(start, len(rows))}
    return w[start], [(g, w[start] > g, next((k for k in w if w[k] > g), None),
                       next((k for k in w if k > start and w[k - 1] <= g < w[k]), None)) for g in (0.05, 0.15)]


def _nz_ref_dev_read(r):
    return r["at_ps_start_g"], [(o["g"], o["at_ps_start_over"], (o["first"] or {}).get("index"),
                                 (o["first_upcross"] or {}).get("index")) for o in r["over"]]


def test_nz_ref_dev_by_hand():
    nz_ref = [1.0] * 600
    nz = [1.0] * 600
    for k in range(300, 310):
        nz[k] = 1.1  # 0.1 g off: over 0.05 from row 300
    nz[400] = 1.2  # 0.2 g off: over 0.15 on row 400
    rows = _rows(600, nz=nz)
    r = bd.ceiling_nz_ref_dev(rows, nz_ref, 210)
    assert r["window_rows"] == 36 and r["at_ps_start_g"] == 0.0
    assert _nz_ref_dev_read(r)[1] == [(0.05, False, 300, 300), (0.15, False, 400, 400)]
    assert r["over"][0]["first"] == r["over"][0]["first_upcross"] == {
        "index": 300, "t_s": rows[300]["t_s"], "cas_kt": rows[300]["cas_kt"], "qbar_kpa": 40.0, "mach": rows[300]["mach"]}
    # the Ps start's own window 0.1 g off (rows 180-211: within 0.15, over 0.05): "first" over 0.05 is the start
    # itself, the first rise over 0.05 from at or below it is row 300
    nz2 = list(nz)
    for k in range(180, 212):
        nz2[k] = 1.1
    assert bd.ps_start_index(nz2, nz_ref, 210) == 210
    r = bd.ceiling_nz_ref_dev(_rows(600, nz=nz2), nz_ref, 210)
    assert r["at_ps_start_g"] == abs(1.1 - 1.0)
    assert _nz_ref_dev_read(r)[1] == [(0.05, True, 210, 300), (0.15, False, 400, 400)]
    # a Ps start on a NaN row (ps_start_index's max() skips the NaN on its window's last row): w(start) is NaN
    nz3 = [1.3 if k < 264 else 1.0 for k in range(300)]
    nz3[299] = float("nan")
    assert bd.ps_start_index(nz3, [1.0] * 300, 210) == 299
    r = bd.ceiling_nz_ref_dev(_rows(300, nz=nz3), [1.0] * 300, 299)
    assert math.isnan(r["at_ps_start_g"]) and _nz_ref_dev_read(r)[1] == [(0.05, False, None, None),
                                                                        (0.15, False, None, None)]
    assert bd.ceiling_nz_ref_dev(rows, nz_ref, None) is None


def test_nz_ref_dev_against_brute_force():
    for seed in range(1, 13):
        rng = random.Random(seed)
        n = rng.randint(400, 1500)
        nz_ref = [1.0 + rng.gauss(0.0, 0.01) for _ in range(n)]
        nz = [x + rng.gauss(0.0, rng.choice([0.005, 0.02, 0.04])) for x in nz_ref]
        for _ in range(rng.randint(0, 4)):
            a0, ln, off = rng.randint(150, n - 1), rng.randint(1, 80), rng.choice([0.07, 0.12, 0.2, -0.3])
            for k in range(a0, min(n, a0 + ln)):
                nz[k] += off
        rows = _rows(n, nz=nz)
        start = bd.ps_start_index(nz, nz_ref, ENGAGE)
        if start is None:
            assert bd.ceiling_nz_ref_dev(rows, nz_ref, start) is None
            continue
        assert _r(_nz_ref_dev_read(bd.ceiling_nz_ref_dev(rows, nz_ref, start))) == _r(
            _nz_ref_dev_again(rows, nz_ref, start)), seed


# --------------------------------------------------------------------------
# ceiling() on a stand-in flight (no plant is stepped)
# --------------------------------------------------------------------------
class _StandIn:
    """Flight as ceiling() uses it, with no plant (as test_batch_d_qsched's _FakeFlight for _settle_qsched): state()
    is the last row (before the first tick the ic), raw() records the four commands and appends the made-up row
    ``make(k)`` (k: the ticks flown after it) with t_s and the commands, as HFlight.raw writes them."""

    def __init__(self, make):
        self.make, self.rows, self.calls, self.t, self.tick, self.closed = make, [], [], 0.0, 0, False
        self.ic = make(0)

    def state(self):
        return self.rows[-1] if self.rows else self.ic

    def raw(self, aileron, elevator, rudder, throttle):
        self.calls.append((aileron, elevator, rudder, throttle))
        self.t += bd.DT
        self.tick += 1
        row = dict(self.make(self.tick), t_s=self.t, aileron_cmd=aileron, elevator_cmd=elevator, rudder_cmd=rudder,
                   throttle_cmd=throttle)
        self.rows.append(row)
        return row

    def close(self):
        self.closed = True


def _level(k, nz=1.0, gamma=0.0, h=6000.0, cas=None, accel=0.5):
    v = 250.0 + accel * k / 60.0
    return {"nz_g": nz, "qbar_pa": 40000.0, "gamma_deg": gamma, "phi_deg": 0.4 * math.sin(0.1 * k),
            "p_radps": 0.001 * math.cos(0.2 * k), "h_m": h, "tas_mps": v, "cas_kt": 1.2 * v if cas is None else cas,
            "mach": v / 300.0, "thrust_lbf": 20000.0, "alpha_deg": 1.0, "weight_lb": 25000.0, "q_degps": 0.0}


def _fly_stand_in(tmp_path, monkeypatch, make, max_s=20.0):
    fl, written = _StandIn(make), {}
    monkeypatch.setattr(bd, "_build", lambda spec, alt, cas, out_dir, name: (fl, {"measured_cas_kt": cas - 0.5}))
    monkeypatch.setattr(bd, "write_settle_csv",
                        lambda path, rows, log: written.update(path=path, rows=list(rows), log=list(log)))
    return fl, written, (lambda: bd.ceiling(None, 6000.0, 500.0, 0.9, max_s, tmp_path))


def test_ceiling_runner_sends_the_command_and_the_doublet(tmp_path, monkeypatch):
    # nz exactly 1 g and gamma 0: u stays 0, so the loop's command is -0.0 (-1.0 * 0.0) on every tick
    fl, written, run = _fly_stand_in(tmp_path, monkeypatch, _level)
    r = run()
    assert fl.closed and len(fl.calls) == r["ticks"] == 1200 and r["stop"]["reason"] == "S3"
    sent = [c[1] for c in fl.calls]
    assert all(_r(x) == "-0.0" for x in sent[:ENGAGE])  # nothing added before tick 210 (x + 0.0 is +0.0)
    for k in range(ENGAGE, 1200):
        phase = (k - ENGAGE) % 120
        assert _r(sent[k]) == ("-0.0001" if phase < 12 else ("0.0001" if phase < 24 else "-0.0")), k
    assert {c[2] for c in fl.calls} == {0.0} and {c[3] for c in fl.calls} == {0.9}
    before = [fl.ic] + fl.rows[:-1]
    assert [c[0] for c in fl.calls] == [bb._wings_level_aileron(x) for x in before]
    assert written["path"] == tmp_path / "csv60" / "d_ceil_6000m_500kt_th0.90.csv"
    assert written["rows"] == fl.rows and [e["ctl_tick"] for e in written["log"]] == list(range(1200))
    assert [tuple(e) for e in written["log"]] == [bd.SETTLE_CSV_CONTROLLER_COLUMNS] * 1200
    assert r["segment"] == "d_ceil_6000m_500kt_th0.90" and r["csv60"] == "csv60/d_ceil_6000m_500kt_th0.90.csv"
    assert r["measured_cas0_kt"] == 499.5 and r["max_s"] == 20.0 and r["max_ticks"] == 1200
    assert r["stop"]["index"] == 1199 and r["stop"]["triggered"][0]["condition"] == "S3"
    assert r["ps_start"]["index"] == ENGAGE and r["s1"]["stop"] is False and len(r["s1"]["p2p"]) == 16
    assert [i for i, _ in r["s2"]["a_eq"]] == list(range(809, 1200, 60))
    assert all(a == pytest.approx(0.5, rel=1e-6) for _, a in r["s2"]["a_eq"]) and r["s2"]["note"] is None
    assert r["path"]["u_abs_max"] == 0.0 and r["path"]["u_clamp_ticks"] == 0 and r["path"]["slew_limited_ticks"] == 0
    assert r["settle_gate_pass"] is True and r["settle"]["ticks"] == ENGAGE and r["ps_bins_rows"] == [ENGAGE, 1199]
    assert r["nz_ref_dev"]["at_ps_start_g"] == 0.0 and [o["first"] for o in r["nz_ref_dev"]["over"]] == [None, None]
    assert [(o["g"], o["at_ps_start_over"], o["first_upcross"]) for o in r["nz_ref_dev"]["over"]] == [
        (0.05, False, None), (0.15, False, None)]


def test_ceiling_runner_is_the_loop_on_the_last_row(tmp_path, monkeypatch):
    def make(k):
        return _level(k, nz=1.0 + 0.01 * math.sin(0.3 * k) - 0.004, gamma=0.2 * math.sin(0.05 * k))
    fl, written, run = _fly_stand_in(tmp_path, monkeypatch, make)
    r = run()
    state, want = bd.qsched_init(), []
    for k, row in enumerate([fl.ic] + fl.rows[:-1]):  # tick k reads the row tick k - 1 left (tick 0: the ic)
        state = bd.qsched_step(state, row, bd.QSCHED_CEILING)
        e = written["log"][k]
        assert (e["ctl_in_nz_g"], e["ctl_in_gamma_deg"], e["ctl_nz_ref_g"], e["ctl_u"], e["ctl_elevator_cmd"]) == (
            row["nz_g"], row["gamma_deg"], state["nz_ref"], state["u"], state["elev"])
        want.append(state["elev"] if k < ENGAGE else state["elev"] + bd.ELEVATOR_PULL_SIGN * bd.ceiling_doublet(
            k - ENGAGE))
    assert _r([c[1] for c in fl.calls]) == _r(want)
    refs = [e["ctl_nz_ref_g"] for e in written["log"]]
    assert set(refs[:ENGAGE]) == {1.0} and len(set(refs[ENGAGE:])) > 100  # the gamma term from tick 210 only
    assert r["stop"]["reason"] == "S3" and r["path"]["u_abs_max"] > 0.0


def test_ceiling_runner_stop_in_the_settle(tmp_path, monkeypatch):
    fl, _, run = _fly_stand_in(tmp_path, monkeypatch, lambda k: _level(k, h=40.0 if k >= 100 else 6000.0))
    r = run()
    assert r["ticks"] == 100 and r["stop"]["index"] == 99 and r["stop"]["reason"] == "S4"
    assert r["stop"]["triggered"] == [{"condition": "S4", "detail": "below 50 m"}] and r["settle_gate_pass"] is False
    assert r["ps_start"] is None and r["ps_bins"] is None and r["ps_bins_rows"] is None and r["nz_ref_dev"] is None
    assert r["s1"]["p2p"] == [] and r["s2"] == {"note": None, "stop": None, "a_eq": []}
    p = r["path"]
    assert p["h_dev_abs_max_after_m"] is None and p["gamma_abs_max_after_deg"] is None
    assert p["nz_ref_dev_abs_max_from_ps_g"] is None and p["dh_m"] == 40.0 - 6000.0


def test_ceiling_runner_non_finite_cas_reaches_no_ps_bin(tmp_path, monkeypatch):
    # an infinite CAS on row 400: the guard and S4 (CAS > 1000 kt) stop there; ps_bins reads the rows before it
    # (C0's ps_bins takes its bin edges from the CAS range and would never end on an inf)
    fl, _, run = _fly_stand_in(tmp_path, monkeypatch, lambda k: _level(k, cas=float("inf") if k == 401 else None))
    r = run()
    assert r["stop"]["index"] == 400 and [t["condition"] for t in r["stop"]["triggered"]] == ["non-finite", "S4"]
    assert r["ps_bins_rows"] == [ENGAGE, 399] and r["ps_bins"] == bd.ps_bins(fl.rows[:400], ENGAGE)
    assert math.isinf(r["path"]["cas_max_kt"])


def test_ceiling_runner_raises_when_the_scans_disagree(tmp_path, monkeypatch):
    fl, written, run = _fly_stand_in(tmp_path, monkeypatch, _level, max_s=12.0)
    real = bd.ceiling_rescan
    monkeypatch.setattr(bd, "ceiling_rescan", lambda *a: dict(real(*a), ps_start=ENGAGE + 1))
    with pytest.raises(bd.CeilingScanMismatch) as exc:
        run()
    assert "Ps start: monitor 210, scan 211" in str(exc.value) and fl.closed
    assert len(written["rows"]) == 720  # the CSV is written before the check


@pytest.mark.parametrize("stop_row, gate", [(209, False), (210, True)], ids=["on-the-settle-s-last-row", "after-it"])
def test_ceiling_runner_settle_gate_at_the_settle_end(tmp_path, monkeypatch, stop_row, gate):
    # S4 (below 50 m) on row 209, the settle's last: 210 rows flown, but the settle stopped on one of them, so its
    # gate_pass is False (as an _abort on tick 209 of _settle_qsched); on row 210, the first after it, the settle's
    # full 210 rows decide (nz 1 g: True)
    fl, _, run = _fly_stand_in(tmp_path, monkeypatch, lambda k: _level(k, h=40.0 if k == stop_row + 1 else 6000.0))
    r = run()
    assert r["stop"]["index"] == stop_row and r["stop"]["reason"] == "S4" and r["settle"]["ticks"] == ENGAGE
    assert r["settle_gate_pass"] is gate and bd.qsched_gate_pass(fl.rows[:ENGAGE], None) is True


def test_ceiling_runner_points_of_s1_and_s2(tmp_path, monkeypatch):
    # S1: a 10 Hz nz oscillation from row 210 on (zero mean over the loop's 6-tick average, so u stays near 0):
    # three windows over 0.05 g from 210, the stop on 389; the onset is row 210's point
    fl, _, run = _fly_stand_in(tmp_path, monkeypatch, lambda k: _level(
        k, nz=1.0 + (0.035 * math.sin(math.pi * k / 3.0) if k >= ENGAGE + 1 else 0.0)))
    r = run()
    x = fl.rows[ENGAGE]
    assert r["stop"]["reason"] == "S1" and r["stop"]["index"] == 389 and r["s1"]["stop"] is True
    assert r["s1"]["onset"] == {"index": ENGAGE, "t_s": x["t_s"], "cas_kt": x["cas_kt"], "qbar_kpa": 40.0,
                                "mach": x["mach"]}
    assert r["s1"]["stop_index"] == 389 and len(r["s1"]["p2p"]) == 3 and min(r["s1"]["p2p"]) >= 0.05
    y = fl.rows[389]
    assert r["stop"] == {"reason": "S1", "triggered": [{"condition": "S1", "detail": r["stop"]["triggered"][0][
        "detail"]}], "index": 389, "t_s": y["t_s"], "cas_kt": y["cas_kt"], "qbar_kpa": 40.0, "mach": y["mach"],
        "h_m": 6000.0, "tas_mps": y["tas_mps"]}
    # S2's note: 0.02 m/s^2, below 0.05 on its first evaluation (809), never below 0.01: S3 on 1199
    fl, _, run = _fly_stand_in(tmp_path / "note", monkeypatch, lambda k: _level(k, accel=0.02))
    r = run()
    x = fl.rows[809]
    assert r["s2"]["note"] == {"index": 809, "t_s": x["t_s"], "cas_kt": x["cas_kt"]} and r["s2"]["stop"] is None
    assert r["stop"]["reason"] == "S3" and r["ps_start"] == {"index": ENGAGE, "t_s": fl.rows[ENGAGE]["t_s"],
                                                             "cas_kt": fl.rows[ENGAGE]["cas_kt"]}
    # S2's stop: a constant TAS, a_eq 0 on its first evaluation: the note and the stop on 809
    fl, _, run = _fly_stand_in(tmp_path / "stop", monkeypatch, lambda k: _level(k, accel=0.0))
    r = run()
    x = fl.rows[809]
    assert r["s2"]["note"] == r["s2"]["stop"] == {"index": 809, "t_s": x["t_s"], "cas_kt": x["cas_kt"]}
    assert r["stop"]["reason"] == "S2" and r["stop"]["index"] == 809 and r["ticks"] == 810


def test_ceiling_runner_path_after_10_s(tmp_path, monkeypatch):
    # h 100 m and gamma 0.9 deg off before 10 s (S4 reads them after 10 s only), 20 m and 0.3 deg after; nz on the
    # loop's own reference (gamma enters it from tick 210), 0.02 g over it on rows 699-758
    def ref(gamma):
        return max(0.0, min(3.0, 1.0 + 0.15 * (0.0 - gamma)))

    def make(k):  # the row tick k reads (rows[k - 1])
        gamma = 0.9 if k < ENGAGE else 0.3
        nz = 1.0 if k < ENGAGE else ref(gamma) + (0.02 if 700 <= k < 760 else 0.0)
        return _level(k, nz=nz, gamma=gamma, h=6100.0 if k <= 580 else 6020.0)
    fl, written, run = _fly_stand_in(tmp_path, monkeypatch, make)
    r = run()
    p, log = r["path"], written["log"]
    assert r["stop"]["reason"] == "S3" and r["ticks"] == 1200 and r["ps_start"]["index"] == ENGAGE
    assert p["h_dev_abs_max_after_m"] == 20.0 and p["gamma_abs_max_after_deg"] == 0.3
    want = max(abs(x["nz_g"] - e["ctl_nz_ref_g"]) for x, e in zip(fl.rows[ENGAGE:], log[ENGAGE:]))
    assert p["nz_ref_dev_abs_max_from_ps_g"] == want == pytest.approx(0.02, abs=1e-12)
    assert p["dh_m"] == 6020.0 - 6100.0 and p["h_end_m"] == 6020.0 and p["cas_end_kt"] == fl.rows[-1]["cas_kt"]
    assert 0.0 < p["u_abs_max"] < 0.01 and p["u_clamp_ticks"] == 0 and p["slew_limited_ticks"] == 0
    assert p["qbar_max_kpa"] == 40.0 and p["cas_max_kt"] == max(x["cas_kt"] for x in fl.rows)


# --------------------------------------------------------------------------
# compare_rerun.py on synthetic run folders (no plant)
# --------------------------------------------------------------------------
CR_SETTINGS = {"experiment": "settle", "smoke": False, "settle_mode": "qsched", "perturb_elevator": 0.0,
               "qsched_ki0": 0.4, "batch_a_module_sha256": "a" * 64}
CR_SUMMARY = "settle (--settle qsched, D3 C0): ...\nonly the settle is flown\n\nalt_m | CAS\n1450 | 500\n"
CR_ARGV = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up", "--out", "<out>",
           "--experiment", "settle", "--settle", "qsched", "--cas-kt", "500", "650"]


def _cr_seg(cas, x):
    return {"segment": f"d_settle_1450m_{cas}kt_th1.00", "alt_m": 1450.0, "cas_kt": float(cas), "throttle": 1.0,
            "stopped": None, "settle": {"ticks": 210, "nz_dev_tail_g": x, "dh_m": 0.0}, "gate_nan": float("nan")}


def _cr_runs(change=None):
    runs = [_cr_seg(500, 0.01), _cr_seg(650, 0.02), _cr_seg(700, 0.03)]
    if change:
        change(runs)
    return runs


def _cr_dir(root, name, runs=None, settings=None, summary=None, files=None, manifest=None, argv=None, indent=1,
            date="2026-10-11", extra=None):
    """A run folder as the tool writes one: results.json ({"label", "runs"} as main() dumps it), summary.txt (line 0
    with its date), csv/ and csv60/ (one CSV per segment, or ``files``), ``extra`` files, and run_manifest.json last
    (status complete, git clean, its own tool hash, out, times and head, which compare_rerun leaves alone, and the
    outputs as RunManifest lists them: every file but the manifest, sorted, with bytes and sha256); ``manifest``
    updates its fields at the end."""
    runs = _cr_runs() if runs is None else runs
    d = root / name
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"label": "Windows", "runs": runs}, indent=indent, default=float)
                                    + "\n", encoding="utf-8")
    (d / "summary.txt").write_bytes(f"batch_d_highq.py settle summary -- {date} -- Windows\n"
                                    f"{CR_SUMMARY if summary is None else summary}".encode("utf-8"))
    if files is None:
        files = {f"{sub}/{r['segment']}.csv": f"t_s,nz_g\n0.1,{i}.0\n" for sub in ("csv", "csv60")
                 for i, r in enumerate(runs)}
    for rel, text in dict(files, **(extra or {})).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(text.encode("utf-8"))
    out = sorted((p for p in d.rglob("*") if p.is_file()), key=lambda p: p.relative_to(d).as_posix())
    m = {"status": "complete", "tool": "tools/batch_d_highq.py", "tool_sha256": name, "argv": [
        name if a == "<out>" else a for a in (CR_ARGV if argv is None else argv)], "python_executable": "py",
         "cwd": "C:/repo", "out": name, "versions": {"python": "3.10.20", "jsbsim": "1.3.1"}, "plant": "host_exact",
         "git": {"head": name, "dirty_repo": False}, "sim_hz": 60, "started_at": name, "finished_at": name,
         "wall_clock_s": len(name), "outputs": [{"path": p.relative_to(d).as_posix(), "bytes": p.stat().st_size,
                                                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in out],
         "settings": CR_SETTINGS if settings is None else settings}
    m.update(manifest or {})
    (d / "run_manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return d


def _compare_rerun(ref, new):
    p = subprocess.run([sys.executable, "-I", "-B", str(COMPARE_RERUN), str(ref), str(new)], capture_output=True,
                       text=True, encoding="utf-8")
    return p.returncode, p.stdout


def test_compare_rerun_same(tmp_path):
    # the manifests' tool hash, out, times and head, the argv's --out value and summary line 0's date differ: not
    # compared; a NaN field on both sides is equal
    code, out = _compare_rerun(_cr_dir(tmp_path, "ref"), _cr_dir(tmp_path, "same", date="2026-10-13"))
    assert code == 0 and out.rstrip().endswith("problems: none"), out
    assert "csv/ files 3 / 3, sha256 compared 3; csv60/ files 3 / 3, sha256 compared 3; other files 0 / 0" in out
    assert "outputs 8 / 8; argv with --out masked: equal;" in out
    # the reference's --settle fixed, when the new run's argv has no --settle: ARGV_EXCEPTION
    fixed = [a for a in CR_ARGV if a not in ("--settle", "qsched")]
    code, out = _compare_rerun(_cr_dir(tmp_path, "ref-fixed", argv=fixed[:10] + ["--settle", "fixed"] + fixed[10:]),
                               _cr_dir(tmp_path, "new-fixed", argv=fixed))
    assert code == 0 and "argv with --out masked: equal but for the reference's --settle fixed (ARGV_EXCEPTION)" in out


def _cr_order(runs):
    runs[0], runs[1] = runs[1], runs[0]


CR_CASES = {
    # case: (the new run folder's arguments to _cr_dir, a line of the report)
    "field": (lambda: dict(runs=_cr_runs(lambda r: r[1]["settle"].update(nz_dev_tail_g=0.020000000000000004))),
              "d_settle_1450m_650kt_th1.00.settle.nz_dev_tail_g: 0.02 vs 0.020000000000000004"),
    "-0.0 field": (lambda: dict(runs=_cr_runs(lambda r: r[0]["settle"].update(dh_m=-0.0))),
                   "d_settle_1450m_500kt_th1.00.settle.dh_m: 0.0 vs -0.0"),
    "NaN vs a number": (lambda: dict(runs=_cr_runs(lambda r: r[2].update(gate_nan=0.0))),
                        "d_settle_1450m_700kt_th1.00.gate_nan: nan vs 0.0"),
    "key order": (lambda: dict(runs=_cr_runs(lambda r: r[0].update(settle={"nz_dev_tail_g": 0.01, "ticks": 210,
                                                                             "dh_m": 0.0}))),
                  "d_settle_1450m_500kt_th1.00.settle: the same keys in another order"),
    "extra key": (lambda: dict(runs=_cr_runs(lambda r: r[1].update(settle_qsched={}))),
                  "d_settle_1450m_650kt_th1.00: keys only in the reference [], only in the new run ['settle_qsched']"),
    "missing segment": (lambda: dict(runs=_cr_runs(lambda r: r.pop())),
                        "segments only in the reference (missing in the new run): ['d_settle_1450m_700kt_th1.00']"),
    "extra segment": (lambda: dict(runs=_cr_runs(lambda r: r.append(_cr_seg(750, 0.04)))),
                      "segments only in the new run (extra): ['d_settle_1450m_750kt_th1.00']"),
    "duplicate segment": (lambda: dict(runs=_cr_runs(lambda r: r.append(_cr_seg(500, 0.01)))),
                          "new run: a segment name twice: ['d_settle_1450m_500kt_th1.00']"),
    "segment order": (lambda: dict(runs=_cr_runs(_cr_order)), "the segments come in another order"),
    "results.json bytes": (lambda: dict(indent=2), "results.json bytes differ (sha256)"),  # the same values
    "csv bytes": (lambda: dict(files={f"{s}/{r['segment']}.csv": f"t_s,nz_g\n0.1,{i}.0\n" + ("x\n" if s == "csv" and
                                      i == 0 else "") for s in ("csv", "csv60") for i, r in enumerate(_cr_runs())}),
                  "csv/d_settle_1450m_500kt_th1.00.csv differs (sha256)"),
    "csv60 file missing": (lambda: dict(files={f"{s}/{r['segment']}.csv": "t_s\n" for s in ("csv", "csv60")
                                               for r in _cr_runs() if not (s == "csv60" and r["cas_kt"] == 700.0)}),
                           "csv60/ files only in the reference ['d_settle_1450m_700kt_th1.00.csv']"),
    "csv60 on one side": (lambda: dict(files={f"csv/{r['segment']}.csv": f"t_s,nz_g\n0.1,{i}.0\n"
                                              for i, r in enumerate(_cr_runs())}), "csv60/ only in the reference"),
    "another file": (lambda: dict(extra={"notes.txt": "x\n"}),
                     "new run: files the tool does not write: ['notes.txt']"),
    "summary line": (lambda: dict(summary=CR_SUMMARY.replace("only the settle", "only the settle,")),
                     "summary.txt line 2 differs: 'only the settle is flown\\n' vs 'only the settle, is flown\\n'"),
    "summary line end": (lambda: dict(summary=CR_SUMMARY.replace("\n", "\r\n")), "summary.txt line 1 differs"),
    "summary length": (lambda: dict(summary=CR_SUMMARY + "extra\n"),
                       "summary.txt has 6 lines in the reference, 7 in the new run"),
    "summary line 0 beyond the date": (lambda: dict(summary=None, date="2026-10-11 "),
                                       "summary.txt line 0 differs"),
    "settings value": (lambda: dict(settings=dict(CR_SETTINGS, perturb_elevator=1e-12)),
                       "settings.perturb_elevator: 0.0 vs 1e-12"),
    "settings -0.0": (lambda: dict(settings=dict(CR_SETTINGS, perturb_elevator=-0.0)),
                      "settings.perturb_elevator: 0.0 vs -0.0"),
    "settings extra key": (lambda: dict(settings=dict(CR_SETTINGS, max_s=600.0)),
                           "settings: keys only in the reference [], only in the new run ['max_s']"),
    "settings key order": (lambda: dict(settings=dict(reversed(list(CR_SETTINGS.items())))),
                           "settings: the same keys in another order"),
    "settings module hash": (lambda: dict(settings=dict(CR_SETTINGS, batch_a_module_sha256="b" * 64)),
                             "settings.batch_a_module_sha256: "),
    "manifest field": (lambda: dict(manifest={"plant": "official_fdm"}),
                       "manifest.plant: 'host_exact' vs 'official_fdm'"),
    "manifest nested field": (lambda: dict(manifest={"versions": {"python": "3.12.13", "jsbsim": "1.3.1"}}),
                              "manifest.versions.python: '3.10.20' vs '3.12.13'"),
    "manifest cwd": (lambda: dict(manifest={"cwd": "D:/elsewhere"}), "manifest.cwd: 'C:/repo' vs 'D:/elsewhere'"),
    "manifest field missing": (lambda: dict(manifest={"sim_hz": None}), "manifest.sim_hz: 60 vs None"),
    "status": (lambda: dict(manifest={"status": "failed"}), "new run run_manifest.json status 'failed', not 'complete'"),
    "dirty": (lambda: dict(manifest={"git": {"head": "x", "dirty_repo": True}}),
              "new run run_manifest.json git.dirty_repo True, not False"),
    "outputs not the files": (lambda: dict(manifest={"outputs": [{"path": "results.json", "bytes": 1, "sha256": "x"}]}),
                              "new run outputs: only listed [], only on disk ['csv/d_settle_1450m_500kt_th1.00.csv'"),
    "argv": (lambda: dict(argv=CR_ARGV[:-1] + ["700"]), "argv with --out masked differs: reference"),
}


@pytest.mark.parametrize("case", list(CR_CASES))
def test_compare_rerun_reports(tmp_path, case):
    make, line = CR_CASES[case]
    code, out = _compare_rerun(_cr_dir(tmp_path, "ref"), _cr_dir(tmp_path, "new", **make()))
    assert code == 1 and "problems: none" not in out and line in out, out


def test_compare_rerun_missing_file(tmp_path):
    ref, new = _cr_dir(tmp_path, "ref"), _cr_dir(tmp_path, "new")
    (new / "summary.txt").unlink()
    code, out = _compare_rerun(ref, new)
    assert code == 2 and out.startswith("missing: ") and "summary.txt" in out


# --------------------------------------------------------------------------
# c0_identity.py's checks on synthetic sources (no plant; nothing of the sources is run)
# --------------------------------------------------------------------------
def _c0_identity():
    spec = importlib.util.spec_from_file_location("c0_identity_under_test", C0_IDENTITY)
    mod = importlib.util.module_from_spec(spec)
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the evidence folder
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = saved
    return mod


C0_SRC = '''"""C0."""
from __future__ import annotations

import argparse
from typing import Tuple

X = 1
IMPLEMENTED: Tuple[str, ...] = ("a",)
_LOG = []


def f(x=X):
    return x + X


class K:
    """k."""
    n = 2

    def g(self):
        return self.n


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", help="the experiment")
    return ap


def main(argv=None):
    global X
    args = build_arg_parser().parse_args(argv)
    pulls = args.experiment == "p"
    settle_exp = args.experiment == "s"
    if (pulls or settle_exp) and argv is None:
        raise SystemExit(2)
    if not pulls and not settle_exp:
        X = 2
    n = 1 if pulls or settle_exp else 2
    settings = {"experiment": args.experiment}
    if pulls:
        settings.update(a=1)
    elif settle_exp:
        settings.update(s=1)
    else:
        settings.update(o=1)
    print(n, settings)


if __name__ == "__main__":
    main()
'''
# C3's way: a new docstring, IMPLEMENTED, a help text, main's ceiling branch, and new names only
C3_SRC = (C0_SRC.replace('"""C0."""', '"""C0, then C3."""').replace('("a",)', '("a", "c")')
          .replace('help="the experiment"', 'help="the experiment (c: the ceiling)"')
          .replace('    settle_exp = args.experiment == "s"\n',
                   '    settle_exp = args.experiment == "s"\n    ceiling_exp = args.experiment == "c"\n'
                   '    if ceiling_exp and argv is None:\n        raise SystemExit(2)\n')
          .replace("(pulls or settle_exp) and", "(pulls or settle_exp or ceiling_exp) and")
          .replace("if not pulls and not settle_exp:", "if not pulls and not settle_exp and not ceiling_exp:")
          .replace("    n = 1 if pulls or settle_exp else 2\n",
                   "    max_s = 6.0 if argv else 60.0\n    n = 1 if pulls or settle_exp or ceiling_exp else 2\n")
          .replace("    elif settle_exp:\n        settings.update(s=1)\n",
                   "    elif settle_exp:\n        settings.update(s=1)\n    elif ceiling_exp:\n"
                   "        settings.update(c=max_s)\n")
          .replace("    print(n, settings)\n", "    if ceiling_exp:\n        print(max_s)\n    print(n, settings)\n")
          .replace('\n\nif __name__', '\n\nY: Tuple[str, ...] = ("y",)\n\n\ndef h(rows, k=Y):\n    out = {}\n'
                   '    out[k] = rows\n    return out\n\n\nclass M(RuntimeError):\n    """m."""\n\n'
                   '    def __init__(self, v=X):\n        self.v = v\n\n\nif __name__'))


def _with(*pairs, append=""):
    src = C3_SRC
    for old, new in pairs:
        assert old in src, old
        src = src.replace(old, new, 1)
    return src.replace('\n\nif __name__', f"\n\n{append}\n\nif __name__") if append else src


def test_c0_identity_allows_c3s_way():
    mod = _c0_identity()
    report, problems = mod.check(C0_SRC, C3_SRC)
    assert problems == [], problems
    assert "changed (4): docstring, assign:IMPLEMENTED, def:build_arg_parser, def:main" in report
    assert "added (3): assign:Y, def:h, class:M" in report and "5b main with ceiling_exp False: equal to C0" in report
    assert mod.check(C0_SRC, C0_SRC)[1] == []


C0ID_CASES = {
    # case: (the working tree's source, a problem's text)
    "a C0 def changed": (lambda: _with(("return x + X", "return x - X")), "def:f is changed"),
    "a C0 class changed": (lambda: _with(("    n = 2\n", "    n = 3\n")), "class:K is changed"),
    "a comment on a C0 line": (lambda: _with(("X = 1\n", "X = 1  # one\n")), "assign:X is changed"),
    "a C0 statement removed": (lambda: _with(("_LOG = []\n", "")), "assign:_LOG is removed"),
    "C0's order": (lambda: _with(("X = 1\n", ""), ("_LOG = []\n", "_LOG = []\nX = 1\n")),
                   "the C0 statements come in another order"),
    "a C0 def bound again": (lambda: _with(append="def f():\n    return 0"), "binds f, which C0 binds"),
    "a C0 key with #n": (lambda: _with(append="def f():\n    return 0"), "added def:f#2: a C0 key with #n"),
    "a C0 assignment bound again": (lambda: _with(append="X = 2"), "added assign:X#2 binds X, which C0 binds"),
    "an import binding a C0 name": (lambda: _with(append="from math import pi as X"),
                                    "not a def, a class or an assignment to plain names"),
    "an attribute of a C0 object": (lambda: _with(append="K.n = 3"),
                                    "not a def, a class or an assignment to plain names"),
    "an augmented assignment": (lambda: _with(append="Y += ('z',)"),
                                "a AugAssign statement: not a def, a class or an assignment to plain names"),
    "an expression": (lambda: _with(append="_LOG.append(1)"), "a Expr statement: not a def"),
    "a name bound twice by C3": (lambda: _with(append="def h():\n    return 1"), "which the added def:h binds too"),
    "a call in a value": (lambda: _with(append="Z = len(_LOG)"), "evaluates Call 'len(_LOG)' when the module loads"),
    "a call in a default": (lambda: _with(append="def h2(x=len(_LOG)):\n    return x"),
                            "evaluates Call 'len(_LOG)' when the module loads"),
    "a decorator": (lambda: _with(append="@staticmethod\ndef h3():\n    return 0"), "(a decorator is a call)"),
    "a call in a class body": (lambda: _with(append="class M2:\n    z = len(_LOG)"), "evaluates Call 'len(_LOG)'"),
    "another statement in a class body": (lambda: _with(append="class M3:\n    _LOG.append(1)"),
                                          "class M3's body holds a Expr statement"),
    "global in an added def": (lambda: _with(append="def h4():\n    global X\n    X = 5"), "h4 declares global X"),
    "an attribute of a module-level object in an added def": (lambda: _with(append="def h5():\n    K.n = 4"),
                                                              "h5 assigns to 'K.n'"),
    "an item of a module-level object in a method": (lambda: _with(("        self.v = v\n",
                                                                    "        self.v = v\n        _LOG[0] = v\n")),
                                                     "__init__ assigns to '_LOG[0]'"),
    "build_arg_parser beyond its help": (lambda: _with(('"--experiment", help', '"--experiments", help')),
                                         "def:build_arg_parser changed beyond its help texts"),
    "main's global names": (lambda: _with(("    global X\n", "    global X, _LOG\n")),
                            "main declares global ['X', '_LOG'], C0's main ['X']"),
    "a global in main's ceiling branch": (lambda: _with(("    if ceiling_exp:\n        print(max_s)\n",
                                                         "    if ceiling_exp:\n        global _LOG\n"
                                                         "        print(max_s)\n")),
                                          "main declares global ['X', '_LOG'], C0's main ['X']"),
    "main's other branches": (lambda: _with(("    print(n, settings)\n", "    print(settings, n)\n")),
                              "main with ceiling_exp False differs from C0's main"),
    "main's settings": (lambda: _with(("settings.update(s=1)", "settings.update(s=1, t=2)")),
                        "main with ceiling_exp False differs from C0's main"),
    "ceiling_exp where it cannot be dropped": (lambda: _with(("    print(n, settings)\n",
                                                              "    print(n, settings, ceiling_exp)\n")),
                                               "main with ceiling_exp False still mentions ceiling_exp"),
}


@pytest.mark.parametrize("case", list(C0ID_CASES))
def test_c0_identity_reports(case):
    make, text = C0ID_CASES[case]
    _, problems = _c0_identity().check(C0_SRC, make())
    assert any(text in p for p in problems), problems


# --------------------------------------------------------------------------
# 350 kt smoke runs: the plant is flown (every test here is named test_smoke_*)
# --------------------------------------------------------------------------
SMOKES = {"ceiling": ["--experiment", "ceiling"], "settle": ["--experiment", "settle"],
          "ceiling-1e-6": ["--experiment", "ceiling", "--perturb-elevator", "1e-6"],
          "settle-1e-6": ["--experiment", "settle", "--perturb-elevator", "1e-6"]}
PAIRS = [("ceiling", "settle"), ("ceiling-1e-6", "settle-1e-6")]


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """The ceiling and the settle experiment at the 350 kt smoke cell, both --settle qsched, each also with
    --perturb-elevator 1e-6: one run each for the module."""
    root = tmp_path_factory.mktemp("ceiling")
    saved = bd.SETTLE_MODE, bd.PERTURB_ELEVATOR
    try:
        for name, extra in SMOKES.items():
            bd.main(PLANT_ARGS + ["--out", str(root / name)] + extra + ["--settle", "qsched", "--smoke"],
                    platform="linux")
    finally:
        bd.SETTLE_MODE, bd.PERTURB_ELEVATOR = saved
    return root


def _manifest(d):
    return json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))


def _seg(root, name):
    (r,) = json.loads((root / name / "results.json").read_text(encoding="utf-8"))["runs"]
    return r


def _csv60_path(root, name):
    r = _seg(root, name)
    return root / name / (r["csv60"] if "csv60" in r else r["settle_qsched"]["csv60"])


def _rows60(root, name):
    with _csv60_path(root, name).open(newline="", encoding="utf-8") as fh:
        return [{k: (int(v) if k == "ctl_tick" else float(v)) for k, v in x.items()} for x in csv.DictReader(fh)]


RESULT_KEYS = {"segment", "alt_m", "cas_kt", "measured_cas0_kt", "throttle", "max_s", "max_ticks", "ticks", "flown_s",
               "stop", "s1", "ps_start", "s2", "ps_bins", "ps_bins_rows", "nz_ref_dev", "settle", "settle_path",
               "settle_gate_pass", "path", "csv60"}
PATH_KEYS = {"u_abs_max", "u_clamp_ticks", "slew_limited_ticks", "h_dev_abs_max_after_m", "gamma_abs_max_after_deg",
             "nz_ref_dev_abs_max_from_ps_g", "cas_end_kt", "h_end_m", "dh_m", "qbar_max_kpa", "cas_max_kt"}
CEILING_SETTINGS = {
    "ceiling_loop", "qsched_ceiling", "max_s", "max_ticks", "smoke_ceiling_s", "ceiling_k_gamma", "ceiling_engage_tick",
    "ceiling_s1_window_ticks", "ceiling_s1_p2p_g", "ceiling_s1_windows", "ceiling_doublet", "ceiling_doublet_period_s",
    "ceiling_doublet_side_s", "ceiling_aeq_window_s", "ceiling_dvdt", "ceiling_dvdt_note", "ceiling_dvdt_unit",
    "ceiling_ps_bin_kt", "ceiling_ps_start_g", "ceiling_max_s", "ceiling_abort_after_s", "ceiling_dh_abort_m",
    "ceiling_gamma_abort_deg", "crash_alt_m", "ceiling_stop_order", "ceiling_guard_fields", "ceiling_descriptive_g",
    "ceiling_doublet_where", "ceiling_nonfinite_guard", "ceiling_stops", "ceiling_descriptive", "ceiling_ps_bins_rows",
    "ceiling_csv60"}
BASE_SETTINGS = {"experiment", "smoke", "label", "platform", "altitudes_m", "cas_kt", "throttles", "settle_tail_s",
                 "overg_g", "nz_abort_g", "cas_hard_cap_kt", "perturb_elevator", "batch_a_module_sha256",
                 "batch_b_module_sha256"}


def test_smoke_ceiling_record(smoke):
    m = _manifest(smoke / "ceiling")
    s = m["settings"]
    assert m["status"] == "complete" and s["experiment"] == "ceiling" and "non-canonical" in s["label"]
    assert set(s) == BASE_SETTINGS | set(bd.qsched_settings()) | CEILING_SETTINGS
    assert {k: s[k] for k in bd.qsched_settings()} == json.loads(json.dumps(bd.qsched_settings()))  # as they are
    want = json.loads(json.dumps(bd.ceiling_settings(60.0)))
    assert _r({k: s[k] for k in want}) == _r(want)  # every ceiling value, exactly
    assert s["max_s"] == 60.0 and s["max_ticks"] == 3600 and s["ceiling_max_s"] == 600.0 and s["ceiling_k_gamma"] == 0.15
    assert s["qsched_ceiling"] == json.loads(json.dumps(bd.QSCHED_CEILING._asdict())) and s["qsched_k_gamma"] == 0.0
    assert s["ceiling_stop_order"] == list(ORDER) and s["ceiling_guard_fields"] == list(GUARD) + ["u"]
    assert (s["ceiling_engage_tick"], s["ceiling_doublet"], s["ceiling_dvdt"], s["ceiling_dvdt_note"]) == (
        210, 1e-4, 0.01, 0.05)
    r = _seg(smoke, "ceiling")
    assert set(r) == RESULT_KEYS and set(r["path"]) == PATH_KEYS
    assert r["segment"] == "d_ceil_4500m_350kt_th0.30" and r["csv60"] == "csv60/d_ceil_4500m_350kt_th0.30.csv"
    rows = _rows60(smoke, "ceiling")
    assert len(rows) == r["ticks"] and [x["ctl_tick"] for x in rows] == list(range(len(rows)))
    assert r["stop"]["index"] == len(rows) - 1 and r["stop"]["t_s"] == rows[-1]["t_s"] and r["ticks"] <= 3600
    assert set(r["stop"]) == {"reason", "triggered", "index", "t_s", "cas_kt", "qbar_kpa", "mach", "h_m", "tas_mps"}
    assert r["stop"]["reason"] == r["stop"]["triggered"][0]["condition"] and r["stop"]["reason"] in ORDER
    assert set(r["s1"]) == {"stop", "onset", "stop_index", "p2p"} and set(r["s2"]) == {"note", "stop", "a_eq"}
    assert r["ps_start"] is None or set(r["ps_start"]) == {"index", "t_s", "cas_kt"}
    assert set(r["nz_ref_dev"] or {"window_rows": 0, "at_ps_start_g": 0, "over": 0}) == {
        "window_rows", "at_ps_start_g", "over"}
    assert r["nz_ref_dev"] is None or all(set(o) == {"g", "at_ps_start_over", "first", "first_upcross"}
                                          for o in r["nz_ref_dev"]["over"])
    assert r["s1"]["onset"] is None or set(r["s1"]["onset"]) == {"index", "t_s", "cas_kt", "qbar_kpa", "mach"}
    assert r["path"]["qbar_max_kpa"] <= 30.0 and r["path"]["cas_max_kt"] <= 420.0  # the smoke guard's band
    assert r["path"]["cas_end_kt"] == rows[-1]["cas_kt"] and r["path"]["dh_m"] == rows[-1]["h_m"] - rows[0]["h_m"]
    outputs = {o["path"]: o["sha256"] for o in m["outputs"]}
    assert outputs[r["csv60"]] == hashlib.sha256(_csv60_path(smoke, "ceiling").read_bytes()).hexdigest()
    summary = (smoke / "ceiling" / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert summary[0].startswith("batch_d_highq.py ceiling summary -- ")
    assert summary[1] == bd.qsched_settle_text() and summary[2] == bd.ceiling_text()
    assert summary[6].startswith(f"4500 | 350 | 0.30 | 60 | {r['ticks']} | {r['stop']['reason']} | ")
    # the 10 Hz CSV is every 6th line of the 60 Hz one, as in the settle
    with (smoke / "ceiling" / "csv" / "d_ceil_4500m_350kt_th0.30.csv").open(newline="", encoding="utf-8") as fh:
        rows10 = list(csv.DictReader(fh))
    with _csv60_path(smoke, "ceiling").open(newline="", encoding="utf-8") as fh:
        raw60 = list(csv.DictReader(fh))
    assert [[x[c] for c in bb.CSV_COLUMNS] for x in raw60[5::6]] == [[x[c] for c in bb.CSV_COLUMNS] for x in rows10]


def test_smoke_settle_part_is_the_settle_smoke(smoke):
    for c, st in PAIRS:
        r, q = _seg(smoke, c), _seg(smoke, st)
        assert _r(r["settle"]) == _r(q["settle"]) and _r(r["settle_path"]) == _r(q["settle_path"])  # bit for bit
        assert r["settle_gate_pass"] is q["settle_qsched"]["gate_pass"]
    # the settle experiment's settings gain no key: the D3a record's, exactly
    rec = _manifest(D3A_SETTLE)["settings"]
    assert set(_manifest(smoke / "settle")["settings"]) == set(rec)
    assert not {k for k in _manifest(smoke / "settle")["settings"] if k.startswith("ceiling_")} - {"ceiling_k_gamma"}


@pytest.mark.parametrize("pair", PAIRS, ids=["main", "perturb-1e-6"])
def test_smoke_csv60_starts_with_the_settle_byte_for_byte(smoke, pair):
    c, s = (_csv60_path(smoke, x).read_bytes().splitlines(keepends=True) for x in pair)
    assert len(s) == 211 and len(c) > 211 and c[:211] == s  # the header and the 210 settle ticks
    assert c[0].endswith(b"\r\n")


def test_smoke_perturbation_moves_tick_0(smoke):
    a, b = _rows60(smoke, "ceiling"), _rows60(smoke, "ceiling-1e-6")
    assert a[0]["ctl_elevator_cmd"] == b[0]["ctl_elevator_cmd"] and b[0]["elevator_cmd"] != a[0]["elevator_cmd"]
    assert _manifest(smoke / "ceiling-1e-6")["settings"]["perturb_elevator"] == 1e-6


def _doublet(k):
    """The ceiling's doublet written again from its definition: k ticks after tick 210, +1e-4 for 12 ticks, -1e-4
    for 12, then 0 for 96, every 120 ticks; 0 before tick 210."""
    if k < 0:
        return 0.0
    phase = k % 120
    return 1e-4 if phase < 12 else (-1e-4 if phase < 24 else 0.0)


def _replay(rows60, perturb):
    """The ceiling's law written again from its definitions (qsched_step's docstring, docs/batch-d-d3-c0-2026-10-11.md
    section 5.1 point 9, the C3 runner), fed only with the 60 Hz CSV: tick 0 reads the ic (the ctl_in_* columns),
    tick k >= 1 the plant row of tick k - 1. Per tick (nz_ma, ki, nz_ref, u, the loop's command, the elevator sent:
    the command, plus -1 * the doublet from tick 210, plus on tick 0 Flight.raw's (perturb - 0.0) and HFlight.raw's
    0.0)."""
    out, buf, u, cmd = [], None, 0.0, 0.0
    for k, r in enumerate(rows60):
        src = r if k == 0 else rows60[k - 1]
        nz = src["ctl_in_nz_g"] if k == 0 else src["nz_g"]
        qbar = src["ctl_in_qbar_pa"] if k == 0 else src["qbar_pa"]
        gamma = src["ctl_in_gamma_deg"] if k == 0 else src["gamma_deg"]
        buf = [nz] * 6 if buf is None else buf[1:] + [nz]
        total = buf[0]
        for v in buf[1:]:
            total += v
        ma = total / 6
        ki = 0.4 if qbar <= 65000.0 else 0.4 * (65000.0 / qbar) ** 3
        ref = 1.0 if k < 210 else max(0.0, min(3.0, 1.0 + 0.15 * (0.0 - gamma)))
        u = max(-0.2, min(0.2, u + ki * (ref - ma) * (1.0 / 60)))
        cmd = max(cmd - 0.04, min(cmd + 0.04, max(-1.0, min(1.0, -1.0 * u))))
        sent = cmd if k < 210 else cmd + -1.0 * _doublet(k - 210)
        if k == 0:
            sent = (sent + (perturb - 0.0)) + 0.0
        out.append((ma, ki, ref, u, cmd, sent))
    return out


@pytest.mark.parametrize("name, perturb", [("ceiling", 0.0), ("ceiling-1e-6", 1e-6)], ids=["main", "perturb-1e-6"])
def test_smoke_control_law_replay_is_bit_exact(smoke, name, perturb):
    assert bb.PERTURB_ELEVATOR == 0.0  # HFlight.raw's own tick-0 term
    rows = _rows60(smoke, name)
    for k in range(1, len(rows)):  # the inputs are the CSV's values one line up
        assert (rows[k]["ctl_in_nz_g"], rows[k]["ctl_in_qbar_pa"], rows[k]["ctl_in_gamma_deg"]) == (
            rows[k - 1]["nz_g"], rows[k - 1]["qbar_pa"], rows[k - 1]["gamma_deg"])
    rep = _replay(rows, perturb)
    assert _r([x[5] for x in rep]) == _r([r["elevator_cmd"] for r in rows])  # the elevator sent, bit for bit
    assert _r([x[4] for x in rep]) == _r([r["ctl_elevator_cmd"] for r in rows])
    assert _r([x[:4] for x in rep]) == _r([(r["ctl_nz_ma_g"], r["ctl_ki"], r["ctl_nz_ref_g"], r["ctl_u"])
                                           for r in rows])
    assert len(rows) > 300 and len({x[2] for x in rep[210:]}) > 50  # the gamma term moved nz_ref
    assert any(x[5] != x[4] for x in rep[210:222])  # the doublet is on the elevator sent, not on the command


@pytest.mark.parametrize("name", ["ceiling", "ceiling-1e-6"], ids=["main", "perturb-1e-6"])
def test_smoke_record_agrees_with_the_c0_scans(smoke, name):
    r, rows = _seg(smoke, name), _rows60(smoke, name)
    nz, nz_ref, us = [x["nz_g"] for x in rows], [x["ctl_nz_ref_g"] for x in rows], [x["ctl_u"] for x in rows]
    s1 = bd.s1_oscillation(nz, ENGAGE)
    assert _r(r["s1"]["p2p"]) == _r(s1["p2p"]) and r["s1"]["stop_index"] == s1["stop_index"]
    assert (r["s1"]["onset"] or {}).get("index") == s1["onset"]
    p = bd.ps_start_index(nz, nz_ref, ENGAGE)
    assert (r["ps_start"] or {}).get("index") == p
    if p is None:
        assert r["s2"] == {"note": None, "stop": None, "a_eq": []} and r["ps_bins"] is None
    else:
        s2 = bd.s2_thrust_limit(rows, p)
        assert _r([tuple(x) for x in r["s2"]["a_eq"]]) == _r(s2["a_eq"])
        assert (r["s2"]["note"] or {}).get("index") == s2["note_index"]
        assert (r["s2"]["stop"] or {}).get("index") == s2["stop_index"]
        assert _r(r["ps_bins"]) == _r(json.loads(json.dumps(bd.ps_bins(rows, p))))
        assert r["ps_bins_rows"] == [p, len(rows) - 1]
        # the descriptive quantity written again (brute force over every k) on the CSV
        assert _r(_nz_ref_dev_read(r["nz_ref_dev"])) == _r(_nz_ref_dev_again(rows, nz_ref, p))
    first = _first_trips(rows, nz_ref, us, 4500.0, r["max_ticks"])
    stop = min(i for i in first.values() if i is not None)
    assert r["stop"]["index"] == stop == len(rows) - 1
    assert [t["condition"] for t in r["stop"]["triggered"]] == [c for c in ORDER if first[c] == stop]
