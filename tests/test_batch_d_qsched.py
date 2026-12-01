"""tools/batch_d_highq.py, D3 C0 (2026-10-11; docs/batch-d-d3-c0-2026-10-11.md): the q-scheduled settle
(--settle qsched), the settle experiment, the ceiling's stop conditions, and compare_pull.py.

- qsched_step: golden vectors with hand values (buffer filled with the first reading, the 6-tick average as a plain
  float sum, the +-0.2 integral clamp, the slew, both on one tick, the schedule at several qbar, the cap at tiny
  qbar, the gamma term: nz_ref 1 when k_gamma is 0); the gate (qsched_gate_pass) on synthetic rows, NaN included;
- _settle_qsched on a stand-in Flight that steps no plant: the commands it sends, the full length, an abort;
- the default path (--settle fixed): settings and segment keys, summary headers and the 120-tick settle as in the
  D2 Windows records (made by the tool before C0), and main() resetting the mode on every call;
- 350 kt smoke runs (the tool's only off-Windows mode) in qsched mode: the settle experiment's 210 ticks and 60 Hz
  CSV, the new keys only there, and a control-law replay that recomputes every tick's command from the CSV's nz
  and qbar, bit for bit (a synthetic high-q loop replays the schedule and pins the average's adding order);
- the ceiling's detectors on synthetic signals, with hand-computed indices;
- compare_pull.py on synthetic run folders: every check it makes, each shown to fail.
No run at a D3 cell here: D3a is pre-registered before anyone sees one."""
from __future__ import annotations

import csv
import hashlib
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
D2 = ROOT / "runs" / "batch-d-envelope-overg-2026-10-10-windows"
COMPARE_PULL = D2 / "compare_pull.py"
PRE_C0_TOOL_SHA256 = "ea907a3cacdb7f51e417fa0676705a91a9ab44937b2c97ae06d791f8923369e4"
PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]
QSCHED_SETTINGS = {
    "settle_mode": "qsched", "settle_s": 3.5, "settle_ticks": 210, "qsched_ki0": 0.4, "qsched_q_ref_pa": 65000.0,
    "qsched_exponent": 3, "qsched_kp": 0.0, "qsched_ma_ticks": 6, "qsched_u_max": 0.2, "qsched_slew_per_tick": 0.04,
    "qsched_out_max": 1.0, "qsched_k_gamma": 0.0, "qsched_gamma_from_tick": 210, "qsched_nz_ref_clip_g": [0.0, 3.0],
    "ceiling_k_gamma": 0.15, "settle_rudder": 0.0, "gate_nz_dev_g": 0.15, "gate_tail_ticks": 36,
    "gate_settle_ticks": 210}
QSCHED_ONLY_KEYS = set(bd.qsched_settings()) - {"settle_s"}  # settle_s is in every pull / open_loop run


# --------------------------------------------------------------------------
# qsched_step: golden vectors
# --------------------------------------------------------------------------
def _row(nz, qbar=50000.0, gamma=0.0):
    return {"nz_g": nz, "qbar_pa": qbar, "gamma_deg": gamma}


def _state(tick=20, buf=(1.0,) * 6, u=0.0, elev=0.0):
    return {"tick": tick, "buf": tuple(buf), "u": u, "elev": elev}


def test_qsched_constants_are_the_decided_ones():
    c = bd.QSCHED_D3
    assert (c.ki0, c.q_ref_pa, c.exponent, c.ma_ticks, c.u_max, c.slew, c.out_max) == (0.4, 65000.0, 3, 6, 0.2, 0.04,
                                                                                         1.0)
    assert (c.k_gamma, c.gamma_from_tick, c.nz_ref_min_g, c.nz_ref_max_g, c.dt) == (0.0, 210, 0.0, 3.0, 1.0 / 60)
    assert bd.QSCHED_CEILING == c._replace(k_gamma=0.15)
    assert c.ki0 == bb.NZ_KI and c.slew == bb.NZ_SLEW  # Batch B's ki and slew, the fixed settle's
    assert bd.QSCHED_SETTLE_S == 3.5 and bd.QSCHED_SETTLE_TICKS == 210 and bd.SETTLE_S == 2.0
    assert bd.GATE_NZ_DEV_G == 0.15 and bd.GATE_TAIL_TICKS == 36 and bd.ELEVATOR_PULL_SIGN == -1.0
    assert bd.SETTLE_MODES == ("fixed", "qsched") and bd.SETTLE_CSV_DIR == "csv60"


def test_qsched_first_tick_fills_the_buffer_with_the_first_reading():
    s0 = bd.qsched_init()
    assert s0 == {"tick": 0, "buf": (), "u": 0.0, "elev": 0.0}
    s1 = bd.qsched_step(s0, _row(1.5), bd.QSCHED_D3)
    assert s1["tick"] == 1 and s1["buf"] == (1.5,) * 6 and s1["nz_ma"] == 1.5
    assert s1["ki"] == 0.4 and s1["nz_ref"] == 1.0
    # u = 0.4 * (1 - 1.5) * (1/60) = -1/300 (push); the command is its mirror, inside the 0.04 slew
    assert s1["u"] == pytest.approx(-1.0 / 300.0, rel=1e-12) and s1["elev"] == -s1["u"]
    assert s0 == {"tick": 0, "buf": (), "u": 0.0, "elev": 0.0}  # pure: the state passed in is unchanged


def test_qsched_moving_average_of_six_readings():
    s, bufs, mas = bd.qsched_init(), [], []
    for v in (1.5, 0.75, 1.25, 1.0, 0.5, 2.0, 1.125, 0.875):
        s = bd.qsched_step(s, _row(v), bd.QSCHED_D3)
        bufs.append(s["buf"])
        mas.append(s["nz_ma"])
    assert bufs[0] == (1.5,) * 6 and bufs[1] == (1.5, 1.5, 1.5, 1.5, 1.5, 0.75)
    assert bufs[6] == (0.75, 1.25, 1.0, 0.5, 2.0, 1.125) and bufs[7] == (1.25, 1.0, 0.5, 2.0, 1.125, 0.875)
    # hand sums (every partial sum exact in binary), then / 6
    assert mas[1] == 8.25 / 6 and mas[5] == 7.0 / 6 and mas[6] == 6.625 / 6 and mas[7] == 6.75 / 6


def test_qsched_average_is_a_plain_float_sum_not_fsum():
    # the average is the plain float sum, not math.fsum: 1 + -1e16 + 1 adds to -1e16 (each 1 is lost), a correctly
    # rounded sum is -1e16 + 2. These numbers give -1e16 in either direction, so this does not pin the order (oldest
    # first): test_control_law_replay_on_a_synthetic_high_q_loop does, its replay adds oldest first, bit for bit
    s = bd.qsched_step(_state(buf=(7.0, 1.0, -1e16, 1.0, 0.0, 0.0)), _row(0.0), bd.QSCHED_D3)
    assert s["buf"] == (1.0, -1e16, 1.0, 0.0, 0.0, 0.0)
    assert s["nz_ma"] == -1e16 / 6 and s["nz_ma"] != math.fsum(s["buf"]) / 6


def test_qsched_integral_clamped_at_u_max():
    c = bd.QSCHED_D3
    # nz far below 1 g: 0.199 + 0.4 * 1 / 60 = 0.2057 -> 0.2 (pull); the command follows inside the slew
    s = bd.qsched_step(_state(buf=(0.0,) * 6, u=0.199, elev=-0.199), _row(0.0, qbar=30000.0), c)
    assert s["u"] == 0.2 and s["elev"] == -0.2
    s = bd.qsched_step(s, _row(0.0, qbar=30000.0), c)
    assert s["u"] == 0.2 and s["elev"] == -0.2
    # and -0.2 on the push side: -0.199 + 0.4 * (1 - 2.5) / 60 = -0.209 -> -0.2
    s = bd.qsched_step(_state(buf=(2.5,) * 6, u=-0.199, elev=0.199), _row(2.5, qbar=30000.0), c)
    assert s["u"] == -0.2 and s["elev"] == 0.2


def test_qsched_u_clamp_and_slew_act_on_the_same_tick():
    # u 0.199, the previous command 0, nz 0 (buffer full of 0): u = 0.199 + 0.4 * (1 - 0) / 60 = 0.20567 -> 0.2;
    # the command wants -0.2 (elevator_pull_sign * u) but moves at most 0.04 from 0: -0.04
    s = bd.qsched_step(_state(buf=(0.0,) * 6, u=0.199, elev=0.0), _row(0.0, qbar=30000.0), bd.QSCHED_D3)
    assert (s["nz_ma"], s["ki"], s["u"], s["elev"]) == (0.0, 0.4, 0.2, -0.04)
    # the push side: nz 2.5, u = -0.199 + 0.4 * (1 - 2.5) / 60 = -0.209 -> -0.2; the command wants +0.2: +0.04
    s = bd.qsched_step(_state(buf=(2.5,) * 6, u=-0.199, elev=0.0), _row(2.5, qbar=30000.0), bd.QSCHED_D3)
    assert (s["nz_ma"], s["ki"], s["u"], s["elev"]) == (2.5, 0.4, -0.2, 0.04)


def test_qsched_command_slew_and_output_clamp():
    # an integral far from the command (a state made for the test; nz on the reference keeps u): 0.04 per tick
    s, elevs = _state(u=0.15, elev=0.0), []
    for _ in range(5):
        s = bd.qsched_step(s, _row(1.0), bd.QSCHED_D3)
        elevs.append(s["elev"])
    assert s["u"] == 0.15
    assert elevs[:3] == pytest.approx([-0.04, -0.08, -0.12], abs=1e-15) and elevs[3:] == [-0.15, -0.15]
    # the +-1 output clamp (u_max widened for the test only)
    wide = bd.QSCHED_D3._replace(u_max=2.0)
    s = bd.qsched_step(_state(u=1.5, elev=-0.99), _row(1.0), wide)
    assert s["u"] == 1.5 and s["elev"] == -1.0
    s = bd.qsched_step(s, _row(1.0), wide)
    assert s["elev"] == -1.0


@pytest.mark.parametrize("qbar, ki", [
    (65000.0, 0.4), (30000.0, 0.4), (130000.0, 0.05), (97500.0, 0.4 * 8.0 / 27.0),
    (101000.0, 0.4 * (65.0 / 101.0) ** 3), (1e-300, 0.4), (0.0, 0.4), (-5.0, 0.4)])
def test_qsched_schedule(qbar, ki):
    s = bd.qsched_step(bd.qsched_init(), _row(1.25, qbar=qbar), bd.QSCHED_D3)
    assert s["ki"] == pytest.approx(ki, rel=1e-12) and s["ki"] <= 0.4
    assert s["u"] == pytest.approx(ki * (1.0 - 1.25) / 60.0, rel=1e-12)  # the qbar of the same row


def test_qsched_schedule_multiplies_the_integrand():
    # nz on the reference: the integral does not move whatever qbar does, so a qbar change makes no output jump
    s = _state(u=0.03, elev=-0.03)
    for q in (40000.0, 120000.0, 65000.0, 100000.0):
        s = bd.qsched_step(s, _row(1.0, qbar=q), bd.QSCHED_D3)
        assert s["u"] == 0.03 and s["elev"] == -0.03


def test_qsched_gamma_term():
    # D3: k_gamma 0, so nz_ref is 1 on every tick, also from tick 210 on and whatever gamma is
    for tick in (0, 209, 210, 500):
        s = bd.qsched_step(_state(tick=tick), _row(1.0, gamma=5.0), bd.QSCHED_D3)
        assert s["nz_ref"] == 1.0 and s["u"] == 0.0

    def ref(tick, gamma):  # the ceiling's: 0.15 g per deg from tick 210 (the settle's end), within [0, 3] g
        return bd.qsched_step(_state(tick=tick), _row(1.0, gamma=gamma), bd.QSCHED_CEILING)["nz_ref"]
    assert ref(209, 2.0) == 1.0 and ref(0, -30.0) == 1.0
    assert ref(210, 2.0) == pytest.approx(0.7) and ref(210, -2.0) == pytest.approx(1.3)
    assert ref(300, -20.0) == 3.0 and ref(300, 10.0) == 0.0 and ref(300, 0.0) == 1.0


def _gate_rows(tail, n=210):
    """n settle rows for the gate (it reads nz only): nz 1.0, the last len(tail) set to ``tail``."""
    return [{"nz_g": 1.0, "elevator_cmd": 0.0, "q_degps": 0.0} for _ in range(n - len(tail))] + [
        {"nz_g": v, "elevator_cmd": 0.0, "q_degps": 0.0} for v in tail]


def test_qsched_gate_pass_reads_r1():
    # all 210 ticks flown, no stop, max |nz - 1| over the last 36 at or below 0.15 g
    edge = 1.15  # 1.15 - 1.0 is 0.1499999999999999 in floats: at the limit, it passes; the next float up does not
    assert bd.qsched_gate_pass(_gate_rows([edge] + [1.0] * 35), None) is True
    assert bd.qsched_gate_pass(_gate_rows([math.nextafter(edge, 2.0)] + [1.0] * 35), None) is False
    assert bd.qsched_gate_pass(_gate_rows([1.0] * 35 + [0.8]), None) is False  # the tail's last tick counts
    assert bd.qsched_gate_pass(_gate_rows([1.3] + [1.0] * 36), None) is True  # 37 ticks from the end: not the tail
    assert bd.qsched_gate_pass(_gate_rows([1.0] * 36, n=120), None) is False  # the fixed settle's length
    assert bd.qsched_gate_pass(_gate_rows([1.0] * 36, n=211), None) is False
    assert bd.qsched_gate_pass(_gate_rows([1.0] * 36), "below 50 m") is False
    assert bd.qsched_gate_pass([], None) is False
    rows = _gate_rows([1.0] * 30 + [1.12] + [1.0] * 5)  # the same reading as settle_metrics' nz_dev_tail_g
    assert bd.settle_metrics(rows)["nz_dev_tail_g"] == pytest.approx(0.12) and bd.qsched_gate_pass(rows, None)


def test_qsched_gate_pass_refuses_a_non_finite_tail():
    # a NaN inside the tail, not its first tick: max() skips it, so settle_metrics' nz_dev_tail_g reads finite (0)
    rows = _gate_rows([1.0] * 26 + [float("nan")] + [1.0] * 9)
    assert bd.settle_metrics(rows)["nz_dev_tail_g"] == 0.0
    assert bd.qsched_gate_pass(rows, None) is False  # the gate checks every tail value
    for k, bad in ((0, float("nan")), (35, float("nan")), (12, float("inf")), (12, -float("inf"))):
        tail = [1.0] * 36
        tail[k] = bad
        assert bd.qsched_gate_pass(_gate_rows(tail), None) is False, (k, bad)
    assert bd.qsched_gate_pass(_gate_rows([1.0] * 36), None) is True


def test_settle_path_metrics():
    rows = [{"cas_kt": 500.0 + i, "qbar_pa": 40000.0 + 10.0 * i, "mach": 0.9, "gamma_deg": 0.25 * i,
             "nz_g": 1.0 - 0.25 * (i % 3), "h_m": 3000.0 + 0.5 * i} for i in range(10)]
    p = bd.settle_path_metrics(rows, 499.5)
    assert p == {"cas_end_kt": 509.0, "cas_drift_kt": 9.5, "qbar_end_kpa": 40.09, "mach_end": 0.9,
                 "gamma_end_deg": 2.25, "nz_min_g": 0.5, "dh_m": 4.5}
    assert bd.settle_path_metrics([], 500.0) == {"ticks": 0}


# --------------------------------------------------------------------------
# _settle_qsched on a stand-in Flight (no plant is stepped)
# --------------------------------------------------------------------------
class _FakeFlight:
    """Flight as _settle_qsched uses it, with no plant: state() is the last row (before the first tick the ic, as
    bb.HFlight.state), raw() records the four commands and appends a made-up next row. Its nz is a decaying
    oscillation around 1 g (inside the gate's 0.15 g by the tail), its qbar climbs through 65 kPa, and bank, roll
    rate and gamma change every tick, so every tick's inputs differ. ``abort_at``: the tick whose row is below
    CRASH_ALT_M, where _abort stops the settle."""

    def __init__(self, abort_at=None):
        self.ic, self.rows, self.calls, self.abort_at = self.row(0), [], [], abort_at

    @staticmethod
    def row(k):
        return {"nz_g": 1.0 + 0.3 * 0.97 ** k * math.cos(0.9 * k), "qbar_pa": 50000.0 + 400.0 * k,
                "gamma_deg": 0.05 * math.sin(0.2 * k), "phi_deg": 2.0 * 0.98 ** k * math.sin(0.4 * k),
                "p_radps": 0.01 * math.cos(0.6 * k), "h_m": 6000.0, "cas_kt": 600.0}

    def state(self):
        return self.rows[-1] if self.rows else self.ic

    def raw(self, aileron, elevator, rudder, throttle):
        self.calls.append((aileron, elevator, rudder, throttle))
        k = len(self.rows) + 1
        row = dict(self.row(k), elevator_cmd=elevator, h_m=10.0 if k == self.abort_at else 6000.0)
        self.rows.append(row)
        return row


def _record_without_csv(monkeypatch, fl, stop, out):
    """_qsched_settle_record with write_settle_csv replaced by a recorder: (the record, what it would write)."""
    written = {}
    monkeypatch.setattr(bd, "write_settle_csv", lambda path, rows, log: written.update(path=path, rows=rows, log=log))
    return bd._qsched_settle_record(fl, stop, out, "seg"), written


def test_settle_qsched_drives_the_flight(tmp_path, monkeypatch):
    fl = _FakeFlight()
    elev, stop = bd._settle_qsched(fl, 0.73)
    assert stop is None and len(fl.calls) == len(fl.rows) == len(fl.qsched_log) == bd.QSCHED_SETTLE_TICKS == 210
    assert {c[2] for c in fl.calls} == {0.0}  # rudder 0 on every tick
    assert {c[3] for c in fl.calls} == {0.73}  # the run's throttle, passed through
    assert fl.calls[0][0] == bb._wings_level_aileron(fl.ic)  # tick 0: the wings-level loop on the ic
    before = [fl.ic] + fl.rows[:-1]  # tick k reads the row tick k - 1 left (tick 0: the ic)
    assert [c[0] for c in fl.calls] == [bb._wings_level_aileron(r) for r in before]
    s, cmds = bd.qsched_init(), []
    for r in before:
        s = bd.qsched_step(s, r, bd.QSCHED_D3)
        cmds.append(s["elev"])
    assert [c[1] for c in fl.calls] == cmds and elev == cmds[-1] == fl.qsched_log[-1]["ctl_elevator_cmd"]
    assert [e["ctl_tick"] for e in fl.qsched_log] == list(range(210))
    assert [e["ctl_in_nz_g"] for e in fl.qsched_log] == [r["nz_g"] for r in before]
    assert min(e["ctl_ki"] for e in fl.qsched_log) < 0.4  # the made-up qbar went past 65 kPa
    rec, written = _record_without_csv(monkeypatch, fl, stop, tmp_path)
    assert len(written["rows"]) == len(written["log"]) == 210 and rec["gate_pass"] is True


def test_settle_qsched_abort_keeps_rows_and_log_together(tmp_path, monkeypatch):
    fl = _FakeFlight(abort_at=50)
    elev, stop = bd._settle_qsched(fl, 1.0)
    assert stop == "below 50 m" and len(fl.calls) == len(fl.rows) == len(fl.qsched_log) == 50
    assert elev == fl.qsched_log[-1]["ctl_elevator_cmd"] == fl.calls[-1][1]
    rec, written = _record_without_csv(monkeypatch, fl, stop, tmp_path)
    assert len(written["rows"]) == len(written["log"]) == 50 and written["path"] == tmp_path / "csv60" / "seg.csv"
    assert rec["gate_pass"] is False and rec["csv60"] == "csv60/seg.csv"


# --------------------------------------------------------------------------
# The default path (--settle fixed) against the D2 Windows records
# --------------------------------------------------------------------------
def _main(out, *extra):
    bd.main(PLANT_ARGS + ["--out", str(out)] + list(extra) + ["--smoke"], platform="linux")


def _manifest(d):
    return json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))


def _runs(d):
    return json.loads((d / "results.json").read_text(encoding="utf-8"))["runs"]


def _csv(p):
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _record(sub):
    d = D2 / sub
    return _manifest(d), _runs(d), (d / "summary.txt").read_text(encoding="utf-8").splitlines()


RECORDS = {"open_loop": "precheck-open-loop-d1grid", "envelope": "envelope-main", "overg": "overg-main"}


def test_settle_flag_defaults_to_fixed():
    args = bd.build_arg_parser().parse_args(PLANT_ARGS + ["--out", "x", "--experiment", "open_loop"])
    assert args.settle == "fixed"
    with pytest.raises(SystemExit) as exc:
        bd.build_arg_parser().parse_args(PLANT_ARGS + ["--out", "x", "--experiment", "open_loop", "--settle", "q"])
    assert exc.value.code == 2


@pytest.mark.parametrize("exp", ["open_loop", "envelope", "overg"])
def test_default_path_keeps_the_d2_record_format(tmp_path, monkeypatch, exp):
    rm, rruns, rsum = _record(RECORDS[exp])
    assert rm["tool_sha256"] == PRE_C0_TOOL_SHA256  # the records were made by the tool before C0
    monkeypatch.setattr(bd, "SETTLE_MODE", "qsched")  # left over from an earlier call: main() resets it
    out = tmp_path / exp
    _main(out, "--experiment", exp)
    assert bd.SETTLE_MODE == "fixed"
    m = _manifest(out)
    assert m["status"] == "complete" and set(m["settings"]) == set(rm["settings"])
    assert not set(m["settings"]) & QSCHED_ONLY_KEYS and m["settings"]["settle_s"] == 2.0
    runs = _runs(out)
    if exp == "overg":
        (cell,) = runs
        assert set(cell) == set(rruns[0]) and cell["settle"]["ticks"] == 120
        segs, ref_seg = cell["coarse"] + cell["refine"], rruns[0]["coarse"][0]
    else:
        segs, ref_seg = runs, rruns[0]
    assert segs and all(set(s) == set(ref_seg) for s in segs)
    assert all(s["settle"]["ticks"] == int(round(bd.SETTLE_S * bd.SIM_HZ)) == 120 for s in segs)
    assert not (out / bd.SETTLE_CSV_DIR).exists()
    head = 4 if exp == "open_loop" else 5  # the summary's lines after the title, up to the table header
    assert (out / "summary.txt").read_text(encoding="utf-8").splitlines()[1:head] == rsum[1:head]


def test_settle_experiment_fixed(tmp_path):
    out = tmp_path / "settle"
    _main(out, "--experiment", "settle")
    m = _manifest(out)
    s = m["settings"]
    assert m["status"] == "complete" and s["settle_s"] == 2.0 and s["settle_tail_s"] == 0.6
    assert not set(s) & QSCHED_ONLY_KEYS and "doublets" not in s
    (r,) = _runs(out)
    assert set(r) == {"segment", "alt_m", "cas_kt", "measured_cas0_kt", "throttle", "stopped", "settled_elevator_cmd",
                      "settle", "settle_path"}
    assert r["segment"] == "d_settle_4500m_350kt_th0.30" and r["stopped"] is None and r["settle"]["ticks"] == 120
    assert not (out / bd.SETTLE_CSV_DIR).exists() and len(list((out / "csv").glob("*.csv"))) == 1
    # the same settle open_loop's fixed path flies
    _main(tmp_path / "open", "--experiment", "open_loop", "--doublets", "0")
    (o,) = _runs(tmp_path / "open")
    assert o["settle"] == r["settle"] and o["frozen_elevator_cmd"] == r["settled_elevator_cmd"]


def test_settle_experiment_refusals(tmp_path):
    with pytest.raises(SystemExit) as exc:
        bd.main(PLANT_ARGS + ["--out", str(tmp_path / "a"), "--experiment", "settle", "--smoke", "--doublets", "0.05"],
                platform="linux")
    assert exc.value.code == 2 and not (tmp_path / "a").exists()
    for settle in bd.SETTLE_MODES:
        with pytest.raises(SystemExit) as exc:
            bd.main(PLANT_ARGS + ["--out", str(tmp_path / "b"), "--experiment", "settle", "--settle", settle],
                    platform="linux")
        assert exc.value.code == 2 and not (tmp_path / "b").exists()
    with pytest.raises(SystemExit) as exc:  # the ceiling (its runner: D3 C3) refuses the fixed settle
        bd.main(PLANT_ARGS + ["--out", str(tmp_path / "c"), "--experiment", "ceiling", "--smoke", "--settle", "fixed"])
    assert exc.value.code == 2 and not (tmp_path / "c").exists()


# --------------------------------------------------------------------------
# qsched smoke runs (350 kt) and the control-law replay
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qsched(tmp_path_factory):
    """The qsched settle at the 350 kt smoke cell, flown by the settle experiment, envelope and open_loop (one
    doublet, 0), and by the settle experiment with --perturb-elevator 1e-12: one run each for the module."""
    root = tmp_path_factory.mktemp("qsched")
    saved = bd.SETTLE_MODE, bd.PERTURB_ELEVATOR
    try:
        _main(root / "settle", "--experiment", "settle", "--settle", "qsched")
        _main(root / "env", "--experiment", "envelope", "--settle", "qsched")
        _main(root / "open", "--experiment", "open_loop", "--settle", "qsched", "--doublets", "0")
        _main(root / "settle-1e-12", "--experiment", "settle", "--settle", "qsched", "--perturb-elevator", "1e-12")
    finally:
        bd.SETTLE_MODE, bd.PERTURB_ELEVATOR = saved
    return root


def _seg(root, exp):
    (r,) = _runs(root / exp)
    return r


def _rows60(root, exp):
    seg = _seg(root, exp)
    return [{k: float(v) for k, v in x.items()} for x in _csv(root / exp / seg["settle_qsched"]["csv60"])]


def test_qsched_settle_smoke(qsched):
    d = qsched / "settle"
    m = _manifest(d)
    s = m["settings"]
    assert m["status"] == "complete" and "non-canonical" in s["label"] and s["experiment"] == "settle"
    assert {k: s[k] for k in QSCHED_SETTINGS} == QSCHED_SETTINGS and set(bd.qsched_settings()) <= set(s)
    assert s["cas_kt"] == [bd.SMOKE_CAS_KT] == [350.0] and "doublets" not in s
    r = _seg(qsched, "settle")
    assert set(r) == {"segment", "alt_m", "cas_kt", "measured_cas0_kt", "throttle", "stopped", "settled_elevator_cmd",
                      "settle", "settle_path", "settle_qsched"}
    assert r["segment"] == "d_settle_4500m_350kt_th0.30" and r["stopped"] is None and r["settle"]["ticks"] == 210
    q = r["settle_qsched"]
    assert set(q) == {"csv60", "gate_pass", "u_abs_max", "u_clamp_ticks", "slew_limited_ticks"}
    assert q["csv60"] == "csv60/d_settle_4500m_350kt_th0.30.csv"
    assert q["gate_pass"] is bd.qsched_gate_pass(_rows60(qsched, "settle"), r["stopped"])
    assert q["gate_pass"] is (r["settle"]["nz_dev_tail_g"] <= bd.GATE_NZ_DEV_G)  # 210 ticks, a finite tail
    rows = _csv(d / q["csv60"])
    assert len(rows) == 210 and list(rows[0]) == list(bb.CSV_COLUMNS) + list(bd.SETTLE_CSV_CONTROLLER_COLUMNS)
    assert [int(x["ctl_tick"]) for x in rows] == list(range(210))
    assert float(rows[-1]["ctl_elevator_cmd"]) == r["settled_elevator_cmd"]
    us = [float(x["ctl_u"]) for x in rows]
    assert q["u_abs_max"] == max(abs(u) for u in us) < 0.2 and q["u_clamp_ticks"] == 0
    assert q["slew_limited_ticks"] == sum(1 for x in rows if float(x["ctl_elevator_cmd"]) != max(
        -1.0, min(1.0, -float(x["ctl_u"]))))
    p = r["settle_path"]
    assert p["cas_end_kt"] == float(rows[-1]["cas_kt"]) and p["nz_min_g"] == min(float(x["nz_g"]) for x in rows)
    assert p["gamma_end_deg"] == float(rows[-1]["gamma_deg"])
    assert p["cas_drift_kt"] == p["cas_end_kt"] - r["measured_cas0_kt"] and p["qbar_end_kpa"] < 30.0
    assert len(list((d / "csv").glob("*.csv"))) == 1 and len(list((d / "csv60").glob("*.csv"))) == 1
    outputs = {o["path"]: o["sha256"] for o in m["outputs"]}
    assert outputs[q["csv60"]] == _sha(d / q["csv60"])  # the manifest lists the 60 Hz CSV with its sha256
    summary = (d / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert summary[1] == bd.qsched_settle_text() and "gate_pass (reference only)" in summary[4]
    assert summary[5].startswith("4500 | 350 | 0.30 | 210 | ")


def test_settle_csv_every_sixth_line_is_the_10hz_csv(qsched):
    r = _seg(qsched, "settle")
    rows60 = _csv(qsched / "settle" / r["settle_qsched"]["csv60"])
    rows10 = _csv(qsched / "settle" / "csv" / f"{r['segment']}.csv")
    assert len(rows10) == 35
    assert [[x[c] for c in bb.CSV_COLUMNS] for x in rows60[5::6]] == [[x[c] for c in bb.CSV_COLUMNS] for x in rows10]


def _replay(rows60):
    """The settle's law written again from its definition (docs/batch-d-d3-c0-2026-10-11.md section 1), fed with
    nothing but the 60 Hz CSV: tick 0 reads the ic (the ctl_in_* columns), tick k >= 1 the plant row of tick k - 1
    (the CSV's nz_g and qbar_pa one line up). Returns (nz_ma, ki, u, command) per tick."""
    out, buf, u, elev = [], None, 0.0, 0.0
    for k, r in enumerate(rows60):
        nz = r["ctl_in_nz_g"] if k == 0 else rows60[k - 1]["nz_g"]
        qbar = r["ctl_in_qbar_pa"] if k == 0 else rows60[k - 1]["qbar_pa"]
        buf = [nz] * 6 if buf is None else buf[1:] + [nz]
        total = buf[0]
        for v in buf[1:]:
            total += v
        ma = total / 6
        ki = 0.4 if qbar <= 65000.0 else 0.4 * (65000.0 / qbar) ** 3
        u = max(-0.2, min(0.2, u + ki * (1.0 - ma) * (1.0 / 60)))
        elev = max(elev - 0.04, min(elev + 0.04, max(-1.0, min(1.0, -1.0 * u))))
        out.append((ma, ki, u, elev))
    return out


@pytest.mark.parametrize("exp", ["settle", "env", "open"])
def test_control_law_replay_is_bit_exact(qsched, exp):
    rows = _rows60(qsched, exp)
    assert len(rows) == 210
    # the controller read the previous tick's row: its inputs are the CSV's values one line up
    for k in range(1, len(rows)):
        assert (rows[k]["ctl_in_nz_g"], rows[k]["ctl_in_qbar_pa"], rows[k]["ctl_in_gamma_deg"]) == (
            rows[k - 1]["nz_g"], rows[k - 1]["qbar_pa"], rows[k - 1]["gamma_deg"])
    rep = _replay(rows)
    assert [x[3] for x in rep] == [r["elevator_cmd"] for r in rows]  # the commands sent, bit for bit
    assert [x[3] for x in rep] == [r["ctl_elevator_cmd"] for r in rows]
    assert [x[:3] for x in rep] == [(r["ctl_nz_ma_g"], r["ctl_ki"], r["ctl_u"]) for r in rows]
    assert all(r["ctl_nz_ref_g"] == 1.0 for r in rows)


def test_control_law_replay_on_a_synthetic_high_q_loop():
    # the 350 kt smoke stays below 65 kPa (ki 0.4 throughout), so the schedule is replayed here: qsched_step drives
    # a first-order synthetic plant whose qbar ramps 60 -> 102 kPa, logged as the 60 Hz CSV would be
    state, nz, q, rows = bd.qsched_init(), 0.4, 60000.0, []
    for k in range(210):
        row = {"nz_g": nz, "qbar_pa": q, "gamma_deg": 0.3}
        state = bd.qsched_step(state, row, bd.QSCHED_D3)
        nz += 0.25 * (1.0 + 20.0 * (-state["elev"] - 0.02) - nz)  # pull (a negative command) raises nz
        q += 200.0
        rec = {"nz_g": nz, "qbar_pa": q, "elevator_cmd": state["elev"], "ctl_ki": state["ki"], "ctl_u": state["u"]}
        if k == 0:
            rec.update(ctl_in_nz_g=row["nz_g"], ctl_in_qbar_pa=row["qbar_pa"])
        rows.append(rec)
    rep = _replay(rows)
    assert [x[3] for x in rep] == [r["elevator_cmd"] for r in rows]
    assert [(x[1], x[2]) for x in rep] == [(r["ctl_ki"], r["ctl_u"]) for r in rows]
    kis = [r["ctl_ki"] for r in rows]
    assert kis[:26] == [0.4] * 26 and kis[26] < 0.4 and min(kis) < 0.11  # 65 kPa is crossed after tick 25


def test_perturbation_enters_on_tick_0_only(qsched):
    rows = _rows60(qsched, "settle-1e-12")
    assert rows[0]["elevator_cmd"] == rows[0]["ctl_elevator_cmd"] + 1e-12
    assert all(r["elevator_cmd"] == r["ctl_elevator_cmd"] for r in rows[1:])
    rep = _replay(rows)  # the loop itself is the same law on the perturbed plant's rows
    assert [x[3] for x in rep] == [r["ctl_elevator_cmd"] for r in rows]
    assert _manifest(qsched / "settle-1e-12")["settings"]["perturb_elevator"] == 1e-12


def test_qsched_settle_is_the_same_in_every_experiment(qsched):
    segs = {exp: _seg(qsched, exp) for exp in ("settle", "env", "open")}
    shas = {exp: _sha(qsched / exp / s["settle_qsched"]["csv60"]) for exp, s in segs.items()}
    assert len(set(shas.values())) == 1  # the same 60 Hz settle, byte for byte
    assert segs["settle"]["settle"] == segs["env"]["settle"] == segs["open"]["settle"]
    assert segs["settle"]["settle_path"] == segs["env"]["settle_path"] == segs["open"]["settle_path"]
    assert (segs["settle"]["settled_elevator_cmd"] == segs["env"]["settled_elevator_cmd"]
            == segs["open"]["frozen_elevator_cmd"])
    same = [{k: v for k, v in s["settle_qsched"].items() if k != "csv60"} for s in segs.values()]
    assert same[0] == same[1] == same[2]


def test_qsched_envelope_and_open_loop_smoke(qsched):
    _, env_rec, _ = _record(RECORDS["envelope"])
    _, open_rec, _ = _record(RECORDS["open_loop"])
    s = _manifest(qsched / "env")["settings"]
    assert {k: s[k] for k in QSCHED_SETTINGS} == QSCHED_SETTINGS and s["pull_hold_s"] == bd.PULL_HOLD_S
    r = _seg(qsched, "env")
    assert set(r) == set(env_rec[0]) | {"settle_path", "settle_qsched"}  # the new keys come with qsched only
    assert r["segment"] == "d_env_4500m_350kt_th0.30" and r["settle_qsched"]["csv60"] == f"csv60/{r['segment']}.csv"
    assert r["settle"]["ticks"] == 210 and r["stopped"] is None and r["full_aft"] is True and r["reached"] is False
    assert r["flown_s"] == pytest.approx(bd.PULL_HOLD_S)
    assert (qsched / "env" / "summary.txt").read_text(encoding="utf-8").splitlines()[1] == bd.qsched_settle_text()
    o = _seg(qsched, "open")
    assert set(o) == set(open_rec[0]) | {"settle_path", "settle_qsched"}
    assert o["settle"]["ticks"] == 210 and o["stopped"] is None and o["flown_s"] == pytest.approx(bd.SMOKE_OPEN_LOOP_S)
    osum = (qsched / "open" / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert osum[1].startswith("fixed stick after the 3.5 s q-scheduled settle") and osum[2] == bd.qsched_settle_text()


# --------------------------------------------------------------------------
# The ceiling's stop conditions on synthetic signals
# --------------------------------------------------------------------------
def test_ceiling_constants():
    assert bd.CEILING_K_GAMMA == 0.15 and bd.CEILING_ENGAGE_TICK == 210
    assert (bd.CEILING_S1_WINDOW_TICKS, bd.CEILING_S1_P2P_G, bd.CEILING_S1_WINDOWS) == (60, 0.05, 3)
    assert (bd.CEILING_DOUBLET, bd.CEILING_DOUBLET_PERIOD_S, bd.DOUBLET_S) == (1e-4, 2.0, 0.2)
    assert (bd.CEILING_DVDT, bd.CEILING_DVDT_NOTE, bd.CEILING_AEQ_WINDOW_S) == (0.01, 0.05, 10.0)
    assert (bd.CEILING_PS_BIN_KT, bd.CEILING_PS_START_G, bd.CEILING_MAX_S) == (10.0, 0.15, 600.0)
    assert (bd.CEILING_ABORT_AFTER_S, bd.CEILING_DH_ABORT_M, bd.CEILING_GAMMA_ABORT_DEG) == (10.0, 150.0, 1.0)
    assert "ceiling" in bd.IMPLEMENTED  # the runner: D3 C3 (docs/batch-d-ceiling-c3-2026-10-12.md)


def test_ceiling_doublet_shape():
    d = [bd.ceiling_doublet(k) for k in range(-5, 245)]
    assert d[:5] == [0.0] * 5
    assert d[5:125] == [1e-4] * 12 + [-1e-4] * 12 + [0.0] * 96 and d[125:245] == d[5:125]  # every 2 s


def _osc(n, amp, f=10.0):
    return [1.0 + amp(k) * math.sin(2.0 * math.pi * f * k / 60.0) for k in range(n)]


def test_s1_stops_on_a_growing_10hz_oscillation():
    start = 210
    nz = _osc(start + 60 * 30, lambda k: 0.002 * math.exp(0.3 * max(0, k - start) / 60.0))
    out = bd.s1_oscillation(nz, start)
    # the same windows read independently: nz minus its trailing 1 s mean, peak to peak per 1 s window
    p2p = []
    for w0 in range(start, start + 60 * len(out["p2p"]), 60):
        d = [nz[k] - sum(nz[k - 60:k]) / 60 for k in range(w0, w0 + 60)]
        p2p.append(max(d) - min(d))
    assert out["p2p"] == pytest.approx(p2p, abs=1e-15)
    first = next(i for i in range(len(p2p) - 2) if min(p2p[i:i + 3]) >= 0.05)
    assert out["stop"] and len(p2p) == first + 3 and p2p[first - 1] < 0.05
    assert out["onset"] == start + 60 * first and out["stop_index"] == start + 60 * (first + 3) - 1


def test_s1_onset_on_an_amplitude_step():
    # 10 Hz at 60 Hz samples sin(pi k / 3): peak to peak sqrt(3) * A; A 0.01 (0.0173 g), from index 510 on 0.035
    # (0.0606 g): windows 0-4 read 0.0173, 5-7 >= 0.05, so the onset is 510 and S1 stops at the end of window 7
    nz = _osc(210 + 60 * 20, lambda k: 0.01 if k < 510 else 0.035)
    out = bd.s1_oscillation(nz, 210)
    assert out["stop"] and out["onset"] == 510 and out["stop_index"] == 689 and len(out["p2p"]) == 8
    assert out["p2p"][:5] == pytest.approx([math.sqrt(3) * 0.01] * 5, rel=1e-9)
    assert out["p2p"][6:] == pytest.approx([math.sqrt(3) * 0.035] * 2, rel=1e-9) and out["p2p"][5] >= 0.05


def _s1_windows(pattern, start=210):
    """10 Hz nz whose amplitude is set per 1 s S1 window from ``start``: "h" 0.035 (peak to peak sqrt(3) * 0.035,
    0.0606 g), "l" 0.01 (0.0173 g); before ``start`` "l". Where the amplitude steps by dA, the trailing 1 s mean
    moves by at most dA * sqrt(3) / 60 (0.0007 g): an "h" window reads >= 0.059 g, an "l" window <= 0.019 g."""
    amp = {"h": 0.035, "l": 0.01}
    return _osc(start + 60 * len(pattern), lambda k: amp[pattern[(k - start) // 60]] if k >= start else amp["l"])


def test_s1_needs_three_consecutive_windows():
    # windows from 210: h h l h h h, then h h. The l breaks the first run; the run of three is windows 3-5, so the
    # onset is window 3's first tick, 210 + 3 * 60 = 390, and S1 stops at window 5's last, 210 + 6 * 60 - 1 = 569;
    # the windows after it are not read
    out = bd.s1_oscillation(_s1_windows("hhlhhhhh"), 210)
    assert [p >= 0.05 for p in out["p2p"]] == [True, True, False, True, True, True]
    assert out["stop"] and out["onset"] == 390 and out["stop_index"] == 569
    exp = [math.sqrt(3) * (0.035 if c == "h" else 0.01) for c in "hhlhhh"]
    assert out["p2p"] == pytest.approx(exp, abs=2 * 0.025 * math.sqrt(3) / 60 + 1e-12)  # max and min each move
    # h h l h l h h: never three in a row, no stop; all 7 windows read
    out = bd.s1_oscillation(_s1_windows("hhlhlhh"), 210)
    assert [p >= 0.05 for p in out["p2p"]] == [True, True, False, True, False, True, True]
    assert not out["stop"] and out["onset"] is None and out["stop_index"] is None


def test_s1_white_noise_and_the_doublet_alone_do_not_stop():
    rng = random.Random(20261011)
    nz = [1.0 + rng.gauss(0.0, 0.004) for _ in range(210 + 60 * 300)]  # 0.004 g rms, 300 s
    out = bd.s1_oscillation(nz, 210)
    assert not out["stop"] and out["onset"] is None and len(out["p2p"]) == 300 and max(out["p2p"]) < 0.05
    # the 1e-4 doublet alone: the model's response is about 0.005 g peak to peak (proposal section 5); here a static
    # 25 g per stick unit, +-0.0025 g, every 2 s for 60 s
    dbl = [1.0 + 25.0 * bd.ceiling_doublet(k - 210) for k in range(210 + 60 * 60)]
    out = bd.s1_oscillation(dbl, 210)
    assert not out["stop"] and len(out["p2p"]) == 60 and max(out["p2p"]) < 0.01
    with pytest.raises(ValueError):
        bd.s1_window_p2p(nz, 30)  # needs 60 ticks before the window


def _flight_rows(accel, n, v0=250.0, h0=6000.0, climb=0.0):
    """60 Hz rows of level (or steadily climbing) flight with dV/dt = accel(t)."""
    rows, v, h = [], v0, h0
    for k in range(n):
        t = (k + 1) / 60.0
        v += accel(t) / 60.0
        h += climb / 60.0
        rows.append({"t_s": t, "h_m": h, "tas_mps": v, "cas_kt": 1.2 * v, "mach": v / 300.0, "gamma_deg": 0.0,
                     "thrust_lbf": 20000.0, "alpha_deg": 1.0, "nz_g": 1.0, "weight_lb": 25000.0})
    return rows


def test_s2_thrust_limit():
    rows = _flight_rows(lambda t: 0.1 if t <= 50.0 else (0.02 if t <= 100.0 else 0.005), 60 * 200)
    out = bd.s2_thrust_limit(rows, 0)
    ev = dict(out["a_eq"])
    assert [e for e, _ in out["a_eq"]][:3] == [599, 659, 719]  # every whole second from the first 10 s window
    # level flight: a_eq = g * (V dV/dt / g) / V = dV/dt
    assert ev[599] == pytest.approx(0.1, rel=1e-6) and ev[60 * 80 - 1] == pytest.approx(0.02, rel=1e-6)
    # Hand values. The acceleration steps at row 3000 (t > 50 s) and row 6000 (t > 100 s); a window ends every
    # whole second (599 + 60 m). The least-squares slope weighs dV/dt by 6 x (1 - x) over the window (x from 0 to
    # 1), so with its last fraction s past a step from a0 to a1, a_eq ~ a0 - (a0 - a1) (1 - 3 (1 - s)^2 + 2 (1 - s)^3):
    #   note (first a_eq < 0.05): 3299 (s 0.5) 0.0600, 3359 (s 0.6) 0.0482 -> 3359;
    #   stop (first a_eq < 0.01): 6359 (s 0.6) 0.01028, 6419 (s 0.7) 0.00824 -> 6419.
    # (numpy.polyfit on the same rows, outside the tool: 0.059888, 0.048055, 0.010262, 0.008224.)
    assert out["note_index"] == 3359 and out["stop_index"] == 6419
    assert ev[3299] == pytest.approx(0.0600, abs=2e-4) and ev[3359] == pytest.approx(0.0482, abs=2e-4)
    assert ev[6359] == pytest.approx(0.01028, abs=5e-5) and ev[6419] == pytest.approx(0.00824, abs=5e-5)
    assert all(a >= 0.01 for _, a in out["a_eq"][:-1])
    # a steady climb at constant speed is excess power too: a_eq = g * 0.5 / 250 = 0.0196 m/s^2, no stop
    out = bd.s2_thrust_limit(_flight_rows(lambda t: 0.0, 60 * 30, climb=0.5), 0)
    assert out["a_eq"][0][1] == pytest.approx(9.80665 * 0.5 / 250.0, rel=1e-9)
    assert out["note_index"] == 599 and out["stop_index"] is None


def test_ps_start_index_and_bins():
    nz = [1.0] * 300
    for k in range(200, 230):
        nz[k] = 1.3  # a bump around the engagement
    assert bd.ps_start_index(nz, [1.0] * 300, 210) == 265  # the first 36-tick window (k-35..k) clear of it
    assert bd.ps_start_index([1.0] * 300, [1.0] * 300, 210) == 210
    assert bd.ps_start_index([1.5] * 300, [1.0] * 300, 210) is None
    rows = _flight_rows(lambda t: 1.0, 60 * 30, v0=200.0)  # CAS 240 -> 276 kt
    bins = bd.ps_bins(rows, 0)
    assert [b["bin_kt"] for b in bins] == [[240.0, 250.0], [250.0, 260.0], [260.0, 270.0], [270.0, 280.0]]
    assert all(b["a_eq_mps2"] == pytest.approx(1.0, rel=1e-6) for b in bins)
    assert bins[0]["ps_mps"] == pytest.approx(bins[0]["tas_mps_mean"] / 9.80665, rel=1e-6)
    # only the first contiguous pass through a bin counts
    back = rows[:600] + [dict(r, t_s=r["t_s"] + 10.0, cas_kt=241.0) for r in rows[:30]]
    assert bd.ps_bins(back, 0)[0]["n"] == sum(1 for r in rows[:600] if 240.0 <= r["cas_kt"] < 250.0)


def test_s4_abort():
    base = {"t_s": 12.0, "h_m": 6000.0, "gamma_deg": 0.2, "nz_g": 1.0, "cas_kt": 700.0}

    def s4(u=0.05, **kw):
        return bd.s4_abort(dict(base, **kw), u, 6000.0)
    assert s4() is None
    assert s4(nz_g=15.2).startswith("|nz|") and s4(h_m=40.0) == "below 50 m" and s4(cas_kt=1000.5).startswith("CAS")
    assert s4(u=0.2).startswith("|u|") and s4(u=-0.2).startswith("|u|") and s4(u=0.1999) is None
    assert s4(u=0.2, t_s=1.0).startswith("|u|")  # at any time
    assert s4(h_m=6150.5).startswith("|h - h0|") and s4(h_m=5849.0).startswith("|h - h0|") and s4(h_m=6150.0) is None
    assert s4(gamma_deg=1.01).startswith("|gamma|") and s4(gamma_deg=-1.2).startswith("|gamma|")
    assert s4(gamma_deg=1.0) is None
    assert s4(t_s=10.0, h_m=6400.0, gamma_deg=3.0) is None  # the height and gamma limits apply after 10 s
    assert s4(t_s=10.0 + 1.0 / 60, h_m=6400.0).startswith("|h - h0|")


# --------------------------------------------------------------------------
# compare_pull.py (the D3 pre-comparison against the D2 envelope / overg records)
# --------------------------------------------------------------------------
PULL_SETTINGS = {"experiment": "overg", "smoke": False, "label": "Windows", "perturb_elevator": 0.0,
                 "batch_a_module_sha256": "a" * 64}
PULL_SUMMARY = "settle: the 2 s nz loop\npull: full aft\n\nalt_m | CAS\n3249 | 650\n"  # the lines after line 0
SEG = "d_overg_3249m_650kt_th1.00_"


def _pull_seg(tag, nz):
    return {"segment": SEG + tag, "alt_m": 3249.0, "cas_kt": 650.0, "throttle": 1.0,
            "settle": {"ticks": 120, "nz_dev_tail_g": 0.01, "elevator_p2p_tail": 0.0}, "settled_elevator_cmd": -0.01,
            "nz_peak_g": nz, "reached": nz > 9.0, "stopped": None, "first_over9_t_s": float("nan"), "dh_m": 0.0}


def _pull_runs(change=None):
    """One overg cell (three segments: c01, c02, r01), after ``change(cell)``."""
    cell = {"alt_m": 3249.0, "cas_kt": 650.0, "throttle": 1.0, "coarse": [_pull_seg("c01", 5.0), _pull_seg("c02", 9.5)],
            "refine": [_pull_seg("r01", 9.1)], "status": "reached", "lo": 0.125, "hi": 0.1875, "settle": {"ticks": 120}}
    if change:
        change(cell)
    return [cell]


def _pull_csvs(runs):
    """One CSV per segment, <segment>.csv, as the tool writes them."""
    names = [s["segment"] for r in runs for s in (r["coarse"] + r["refine"] if "coarse" in r else [r])]
    return {f"{n}.csv": f"t_s,nz_g\n0.1,{i}\n" for i, n in enumerate(names)}


def _pull_dir(root, name, runs=None, csvs=None, settings=None, summary=None, indent=1):
    """A run folder as the tool writes one: results.json ({"label", "runs"}, dumped as main() does), run_manifest.json
    (its own tool hash and start time, which compare_pull leaves alone, and ``settings``), summary.txt (line 0 names
    the folder, as a date would differ; written byte for byte) and csv/ (default: one CSV per segment)."""
    runs = _pull_runs() if runs is None else runs
    d = root / name
    (d / "csv").mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"label": "Windows", "runs": runs}, indent=indent, default=float)
                                    + "\n", encoding="utf-8")
    (d / "run_manifest.json").write_text(json.dumps({"tool_sha256": name, "started_at": name, "settings": (
        PULL_SETTINGS if settings is None else settings)}), encoding="utf-8")
    (d / "summary.txt").write_bytes(f"compare_pull test -- {name}\n{PULL_SUMMARY if summary is None else summary}"
                                    .encode("utf-8"))
    for fn, text in (_pull_csvs(runs) if csvs is None else csvs).items():
        (d / "csv" / fn).write_text(text, encoding="utf-8")
    return d


def _compare(rec, new):
    p = subprocess.run([sys.executable, str(COMPARE_PULL), str(rec), str(new)], capture_output=True, text=True,
                       encoding="utf-8")
    return p.returncode, p.stdout


def test_compare_pull_same(tmp_path):
    # the manifests' tool hash and start time, and summary line 0, differ: not compared
    code, out = _compare(_pull_dir(tmp_path, "rec"), _pull_dir(tmp_path, "same"))
    assert code == 0 and out.rstrip().endswith("problems: none")
    assert "cells 1 / 1; segments 3 / 3; record fields compared 40; csv files compared 3" in out  # 3 x 11 + 7
    assert ("results.json sha256 equal True; settings keys compared 5 (excluded: none); summary.txt lines compared "
            "from line 1 5") in out


PULL_CASES = {
    # case: (the new run folder's arguments to _pull_dir, a line of the report)
    "field": (lambda: dict(runs=_pull_runs(lambda c: c["refine"][0].update(nz_peak_g=9.1000000001))),
              SEG + "r01: field 'nz_peak_g' differs"),
    "-0.0 field": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"][0].update(dh_m=-0.0))),
                   SEG + "c01: field 'dh_m' differs: 0.0 vs -0.0"),
    "-0.0 nested": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"][1]["settle"].update(elevator_p2p_tail=-0.0))),
                    SEG + "c02: field 'settle' differs"),
    "extra key": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"][1].update(settle_qsched={}))),
                  SEG + "c02: keys ['settle_qsched'] differ"),
    "missing key": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"][1].pop("stopped"))),
                    SEG + "c02: keys ['stopped'] differ"),
    "missing segment": (lambda: dict(runs=_pull_runs(lambda c: c["refine"].pop())),
                        f"segments differ: only in record ['{SEG}r01'], only in new []"),
    "extra segment": (lambda: dict(runs=_pull_runs(lambda c: c["refine"].append(_pull_seg("r02", 9.3)))),
                      f"segments differ: only in record [], only in new ['{SEG}r02']"),
    "duplicate segment": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"].append(_pull_seg("c02", 9.5)))),
                          "duplicate segment names"),
    "segment order": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"].reverse())), "segment order differs"),
    "cell field": (lambda: dict(runs=_pull_runs(lambda c: c.update(hi=0.1875000001))),
                   "d_overg_3249m_650kt_th1.00: field 'hi' differs"),
    "run kind": (lambda: dict(runs=[dict(_pull_seg("c01", 5.0), segment="d_env_3249m_650kt_th1.00")]),
                 "run kinds differ"),
    "results.json bytes": (lambda: dict(indent=2), "results.json differs (sha256)"),  # the same values, other bytes
    "csv bytes": (lambda: dict(csvs={k: v + "0.2,1.0\n" if k == SEG + "c01.csv" else v
                                     for k, v in _pull_csvs(_pull_runs()).items()}), f"csv {SEG}c01.csv differs"),
    "csv missing": (lambda: dict(csvs={k: v for k, v in _pull_csvs(_pull_runs()).items() if "r01" not in k}),
                    f"new csv/ names are not its segments' <segment>.csv: missing ['{SEG}r01.csv'], extra []"),
    "csv stray": (lambda: dict(csvs=dict(_pull_csvs(_pull_runs()), **{"stray.csv": "x\n"})),
                  "new csv/ names are not its segments' <segment>.csv: missing [], extra ['stray.csv']"),
    "csv count": (lambda: dict(runs=_pull_runs(lambda c: c["coarse"].append(_pull_seg("c02", 9.5)))),
                  "new csv/ has 3 files for 4 segments"),
    "settings value": (lambda: dict(settings=dict(PULL_SETTINGS, perturb_elevator=1e-12)),
                       "settings key 'perturb_elevator' differs: 0.0 vs 1e-12"),
    "settings -0.0": (lambda: dict(settings=dict(PULL_SETTINGS, perturb_elevator=-0.0)),
                      "settings key 'perturb_elevator' differs: 0.0 vs -0.0"),
    "settings extra key": (lambda: dict(settings=dict(PULL_SETTINGS, settle_mode="qsched")),
                           "settings keys differ: only in record [], only in new ['settle_mode']"),
    "settings module hash": (lambda: dict(settings=dict(PULL_SETTINGS, batch_a_module_sha256="b" * 64)),
                             "settings key 'batch_a_module_sha256' differs"),
    "summary line": (lambda: dict(summary=PULL_SUMMARY.replace("full aft", "full aft stick")),
                     "summary.txt line 2 differs: 'pull: full aft\\n' vs 'pull: full aft stick\\n'"),
    "summary line end": (lambda: dict(summary=PULL_SUMMARY.replace("\n", "\r\n")), "summary.txt line 1 differs"),
    "summary length": (lambda: dict(summary=PULL_SUMMARY + "extra\n"),
                       "summary.txt has 6 lines in the record, 7 in the new run"),
}


@pytest.mark.parametrize("case", list(PULL_CASES))
def test_compare_pull_reports(tmp_path, case):
    make, line = PULL_CASES[case]
    code, out = _compare(_pull_dir(tmp_path, "rec"), _pull_dir(tmp_path, "new", **make()))
    assert code == 1 and "problems: none" not in out and line in out, out
