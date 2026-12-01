"""tools/batch_d_highq.py (Batch D tooling, 2026-10-09; envelope / overg
2026-10-10): formal runs refused off Windows, the low-q smoke runs, the
experiment scaffolded for later, the oscillation classifier on synthetic
signals, the settle residual on synthetic rows and the overg search on
synthetic nz-vs-step curves. No high-q run here."""
from __future__ import annotations

import json
import math

import pytest

from tools import batch_d_highq as bd

PLANT_ARGS = ["--plant", "host_exact", "--fuel-mode", "host_full", "--gear-mode", "host_up"]


def _sig(zeta_sign, n=1200, f=1.5):
    t = [i / 60.0 for i in range(n)]
    sigma = zeta_sign * 0.15
    return t, [math.exp(sigma * ti) * math.sin(2 * math.pi * f * ti) for ti in t]


def test_oscillation_classes():
    t, x = _sig(-1)
    d = bd.oscillation(t, x)
    assert d["class"] == "damped" and d["freq_hz"] == pytest.approx(1.5, rel=0.02)
    # sigma 0.15 1/s at 1.5 Hz: log decrement 0.1 per cycle, zeta = 0.1 / sqrt(4 pi^2 + 0.01)
    assert d["damping_ratio"] == pytest.approx(0.1 / math.sqrt(4 * math.pi ** 2 + 0.01), rel=0.02)
    t, x = _sig(+1)
    g = bd.oscillation(t, x)
    assert g["class"] == "growing" and g["damping_ratio"] < 0
    t, x = _sig(0)
    s = bd.oscillation(t, x)
    assert s["class"] == "sustained" and abs(s["damping_ratio"]) < 1e-3
    assert bd.oscillation([0.0, 0.1, 0.2], [1.0, 1.0, 1.0])["class"] == "no oscillation"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_formal_refused_off_windows(tmp_path, platform):
    with pytest.raises(SystemExit) as exc:
        bd.main(PLANT_ARGS + ["--out", str(tmp_path / "o"), "--experiment", "open_loop"], platform=platform)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("exp", ["envelope", "overg"])
def test_pull_formal_refused_off_windows(tmp_path, platform, exp):
    with pytest.raises(SystemExit) as exc:
        bd.main(PLANT_ARGS + ["--out", str(tmp_path / "o"), "--experiment", exp], platform=platform)
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_no_experiment_left_scaffolded(tmp_path):  # ceiling, the last one, has its runner (D3 C3)
    assert bd.IMPLEMENTED == bd.EXPERIMENTS
    with pytest.raises(SystemExit) as exc:  # it flies the q-scheduled loop: the default --settle fixed is refused
        bd.main(PLANT_ARGS + ["--out", str(tmp_path / "o"), "--experiment", "ceiling", "--smoke"], platform="linux")
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("exp", ["envelope", "overg"])
def test_pull_experiments_take_no_doublets(tmp_path, exp):
    with pytest.raises(SystemExit) as exc:
        bd.main(PLANT_ARGS + ["--out", str(tmp_path / "o"), "--experiment", exp, "--smoke", "--doublets", "0.05"],
                platform="linux")
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def _rows(nz, elevator=None, q=None):
    return [{"nz_g": v, "elevator_cmd": (elevator or [0.0] * len(nz))[i], "q_degps": (q or [0.0] * len(nz))[i]}
            for i, v in enumerate(nz)]


def test_settle_metrics_tail_spans_the_d1_window_at_60_hz():
    n_tail = int(round(bd.SETTLE_TAIL_S * bd.SIM_HZ))
    assert n_tail == 36  # ticks 85..120: the D1 analysis' (1.4, 2.0] s, every 60 Hz tick
    n_head = int(round(bd.SETTLE_S * bd.SIM_HZ)) - n_tail
    nz = [1.3] * n_head + [1.0 + (0.05 if i % 2 else -0.04) for i in range(n_tail)]
    elev = [-0.2] * n_head + [-0.05 + (0.01 if i % 2 else 0.0) for i in range(n_tail)]
    q = [9.0] * n_head + [(-0.5 if i % 3 else 0.25) for i in range(n_tail)]
    m = bd.settle_metrics(_rows(nz, elev, q))
    assert m["ticks"] == 120 and m["nz_end_g"] == nz[-1]
    assert m["nz_dev_max_g"] == pytest.approx(0.3) and m["nz_dev_tail_g"] == pytest.approx(0.05)
    assert m["elevator_p2p_tail"] == pytest.approx(0.01) and m["q_abs_max_tail_degps"] == pytest.approx(0.5)
    # the 10 Hz value takes the CSV ticks 90, 96, ..., 120 only (row index tick - 1), as the D1 analysis did
    marked = [1.0] * 120
    for tick, v in ((84, 1.9), (89, 1.8), (90, 1.07), (114, 0.95), (119, 1.6)):
        marked[tick - 1] = v
    m10 = bd.settle_metrics(_rows(marked))
    assert m10["nz_dev_tail_10hz_g"] == pytest.approx(0.07) and m10["nz_dev_tail_g"] == pytest.approx(0.8)
    short = bd.settle_metrics(_rows([1.2, 1.1]))  # a settle that stopped early: the tail is what there is
    assert short["ticks"] == 2 and short["nz_dev_tail_g"] == pytest.approx(0.2) and short["nz_dev_tail_10hz_g"] is None
    assert bd.settle_metrics([]) == {"ticks": 0}


def _hold_rows(nz, t0=2.0):
    return [{"t_s": t0 + (i + 1) / 60.0, "nz_g": v, "qbar_pa": 50000.0 - i, "mach": 1.1, "cas_kt": 600.0 - 0.1 * i,
             "q_degps": 0.5 * v, "alpha_deg": v, "elevator_pos_deg": -20.0, "h_m": 3000.0 + i, "phi_deg": 0.0}
            for i, v in enumerate(nz)]


def test_hold_metrics_counts_the_9g_line_by_the_organizer_rule():
    m = bd.hold_metrics(_hold_rows([1.0, 5.0, 9.0, 8.0]), 2.0)
    assert m["reached"] is False and m["over9_ticks"] == 0 and m["first_over9_t_s"] is None  # exactly 9.0 is not over
    assert m["first_over9_nz_g"] is None
    m = bd.hold_metrics(_hold_rows([1.0, 9.0001, 9.5, 8.0, 9.2]), 2.0)
    assert m["reached"] is True and m["over9_ticks"] == 3 and m["first_over9_t_s"] == pytest.approx(2 / 60.0)
    assert m["first_over9_nz_g"] == 9.0001
    assert m["nz_peak_g"] == 9.5 and m["nz_peak_t_s"] == pytest.approx(3 / 60.0) and m["peak_at_hold_end"] is False
    m = bd.hold_metrics(_hold_rows([1.0, -9.5, 2.0]), 2.0)  # the push side counts too
    assert m["reached"] is True and m["over9_ticks"] == 1 and m["nz_min_g"] == -9.5 and m["first_over9_nz_g"] == -9.5
    m = bd.hold_metrics(_hold_rows([1.0, -9.2, 3.0, 9.6]), 2.0)  # both sides: the first crossing is the push side's
    assert m["over9_ticks"] == 2 and m["first_over9_nz_g"] == -9.2 and m["first_over9_t_s"] == pytest.approx(2 / 60.0)
    assert m["nz_peak_g"] == 9.6 and m["nz_min_g"] == -9.2
    m = bd.hold_metrics(_hold_rows([1.0, 9.3, -9.8, 2.0]), 2.0)  # both sides: the pull side first
    assert m["over9_ticks"] == 2 and m["first_over9_nz_g"] == 9.3
    m = bd.hold_metrics(_hold_rows([1.0, 4.0, 15.5]), 2.0)  # the |nz| > 15 g abort tick is the hold's last row
    assert m["reached"] is True and m["nz_peak_g"] == 15.5 and m["peak_at_hold_end"] is True
    rows = _hold_rows([2.0] * 89 + [6.0] + [4.0] * 90)  # 180 ticks; the late window: rows with t - t0 >= 1.5 s
    m = bd.hold_metrics(rows, 2.0)
    assert m["nz_1p5_3s_g"] == pytest.approx((6.0 + 4.0 * 90) / 91) and m["dh_m"] == 179.0
    assert m["qbar0_kpa"] == 50.0 and m["cas_end_kt"] == pytest.approx(600.0 - 17.9)


def _measure(peak_of, log, settle=None):
    def measure(delta, tag):
        log.append((delta, tag))
        nz = peak_of(delta)
        return {"segment": tag, "delta": delta, "settle": settle or {"ticks": 120}, "settled_elevator_cmd": -0.01,
                "stopped": None, "nz_peak_g": nz, "reached": abs(nz) > bd.OVERG_G}
    return measure


def test_overg_search_brackets_a_monotone_threshold():
    log = []
    out = bd.overg_search(_measure(lambda d: 1.0 + 20.0 * d, log))  # 9 g at delta 0.4
    assert out["status"] == "reached" and out["first_coarse_k"] == 4 and out["reached_monotone"] is True
    assert out["coarse_peak_drop_g"] == 0.0
    assert [d for d, _ in log[:8]] == [k / 8 for k in range(1, 9)]
    assert len(log) == 8 + bd.OVERG_REFINE and len({t for _, t in log}) == len(log)
    assert out["lo"] < 0.4 <= out["hi"]
    assert out["hi"] - out["lo"] == 1.0 / (bd.OVERG_COARSE * 2 ** bd.OVERG_REFINE) == 1.0 / 128
    assert [s["reached"] for s in out["refine"]] == [True, True, False, False]


def test_overg_search_threshold_on_a_coarse_step():
    # exactly 9.0 g is not over the line (|G| > 9): it is reached from delta 0.25 on, by 1e-9 g
    out = bd.overg_search(_measure(lambda d: 9.0 + 1e-9 if d >= 0.25 else 9.0, []))
    assert out["first_coarse_k"] == 2 and out["hi"] == 0.25 and out["lo"] == 0.25 - 1.0 / 128
    assert not any(s["reached"] for s in out["refine"])
    assert bd.overg_search(_measure(lambda d: 9.0, []))["status"] == "not reached"


def test_overg_search_reached_at_the_first_coarse_step():
    out = bd.overg_search(_measure(lambda d: 1.0 + 100.0 * d, []))  # 9 g at delta 0.08: inside (0, 1/8]
    assert out["first_coarse_k"] == 1 and out["lo"] < 0.08 <= out["hi"] and out["hi"] <= 0.125


def test_overg_search_not_reached():
    log = []
    out = bd.overg_search(_measure(lambda d: 1.0 + 5.0 * d, log))
    assert out["status"] == "not reached" and len(log) == 8 and out["refine"] == []
    assert out["first_coarse_k"] is None and out["lo"] is None and out["hi"] is None
    assert out["reached_monotone"] is None and out["coarse_peak_drop_g"] == 0.0


def test_overg_search_flags_non_monotone():
    peaks = {k / 8: v for k, v in zip(range(1, 9), [3.0, 6.0, 9.5, 10.0, 8.5, 9.2, 8.0, 8.0])}
    out = bd.overg_search(_measure(lambda d: peaks.get(d, 7.0 if d < 0.375 else 9.1), []))
    assert out["status"] == "reached" and out["first_coarse_k"] == 3 and out["reached_monotone"] is False
    assert out["coarse_peak_drop_g"] == pytest.approx(1.5)
    assert 0.25 <= out["lo"] < out["hi"] <= 0.375


def test_overg_search_stops_when_the_settle_stopped():
    log = []

    def measure(delta, tag):
        log.append(tag)
        return {"segment": tag, "delta": delta, "settle": {"ticks": 30}, "stopped": "settle: below 50 m"}
    out = bd.overg_search(measure)
    assert out["status"] == "settle stopped" and log == ["c01"] and out["lo"] is None and out["hi"] is None


def test_overg_search_keeps_the_coarse_answer_when_a_bisection_settle_stops():
    inner = _measure(lambda d: 1.0 + 20.0 * d, [])

    def measure(delta, tag):
        if tag == "r02":
            return {"segment": tag, "delta": delta, "settle": {"ticks": 30}, "stopped": "settle: below 50 m"}
        return inner(delta, tag)
    out = bd.overg_search(measure)
    assert out["status"] == "settle stopped in the bisection" and len(out["refine"]) == 2
    assert out["first_coarse_k"] == 4 and out["reached_monotone"] is True
    assert (out["lo"], out["hi"]) == (0.375, 0.4375)  # the bracket after r01 (0.4375 reached)


def test_overg_search_peak_drop_skips_holds_stopped_at_the_nz_abort():
    peaks = [4.0, 7.0, 10.5, 13.8, 15.9, 15.3, 15.7, 15.1]  # from k = 5 the holds stop at |nz| > 15 g

    def measure(delta, tag):
        k = int(round(delta * 8))
        nz = peaks[k - 1] if tag.startswith("c") else 1.0 + 26.0 * delta
        stop = f"|nz| {nz:.2f} g > 15 g" if nz > bd.NZ_ABORT_G else None
        return {"segment": tag, "delta": delta, "settle": {"ticks": 120}, "stopped": stop, "nz_peak_g": nz,
                "reached": abs(nz) > bd.OVERG_G}
    out = bd.overg_search(measure)
    assert out["status"] == "reached" and out["first_coarse_k"] == 3 and out["reached_monotone"] is True
    assert out["coarse_peak_drop_g"] == 0.0  # 15.9 -> 15.3 is two cut-off ticks, not a fall of the curve


@pytest.mark.parametrize("where", ["c03", "r02"])
def test_overg_search_a_hold_stopped_short_of_9g_is_undetermined(where):
    inner = _measure(lambda d: 1.0 + 20.0 * d, [])

    def measure(delta, tag):
        seg = inner(delta, tag)
        if tag == where:
            seg.update(stopped="CAS 1000.4 kt > 1000 kt", nz_peak_g=3.0, reached=False)
        return seg
    out = bd.overg_search(measure)
    if where == "c03":
        assert out["status"] == "hold stopped" and len(out["coarse"]) == 3 and out["refine"] == []
        assert out["first_coarse_k"] is None and out["lo"] is None and out["hi"] is None
    else:
        assert out["status"] == "hold stopped in the bisection" and (out["lo"], out["hi"]) == (0.375, 0.4375)
    # a hold that went over the line before it stopped still counts as reached
    seg = {"stopped": "CAS 1000.4 kt > 1000 kt", "reached": True}
    assert bd._undetermined(seg) is None and bd._undetermined({"stopped": "|nz| 15.20 g > 15 g"}) is None


def _fake_pull(settles):
    calls = []

    def pull(spec, alt, cas, throttle, delta, out_dir, name):
        calls.append(name)
        nz = 1.0 + 20.0 * delta
        return {"segment": name, "delta": delta, "settle": settles(len(calls)), "settled_elevator_cmd": -0.02,
                "stopped": None, "nz_peak_g": nz, "reached": abs(nz) > bd.OVERG_G, "measured_cas0_kt": cas,
                "qbar0_kpa": 50.0, "mach0": 1.1, "full_aft": delta >= 1.0, "peak_at_hold_end": False}
    return pull, calls


def test_overg_cell_names_segments_and_checks_the_settle(monkeypatch):
    pull, calls = _fake_pull(lambda n: {"ticks": 120, "nz_dev_tail_g": 0.01})
    monkeypatch.setattr(bd, "pull", pull)
    r = bd.overg(None, 1450.0, 650.0, 1.0, None)
    assert calls[:2] == ["d_overg_1450m_650kt_th1.00_c01", "d_overg_1450m_650kt_th1.00_c02"]
    assert calls[-1] == "d_overg_1450m_650kt_th1.00_r04" and len(calls) == 12
    assert r["settle_reproduced"] is True and r["settle"] == {"ticks": 120, "nz_dev_tail_g": 0.01}
    assert r["settled_elevator_cmd"] == -0.02 and r["qbar0_kpa"] == 50.0 and r["measured_cas0_kt"] == 650.0
    pull, _ = _fake_pull(lambda n: {"ticks": 120, "nz_dev_tail_g": 0.01 if n != 5 else 0.02})
    monkeypatch.setattr(bd, "pull", pull)
    assert bd.overg(None, 3249.0, 600.0, 1.0, None)["settle_reproduced"] is False


def test_pull_summary_lines_cover_stops_and_missing_values(monkeypatch):
    class M:
        data = {"started_at": "2026-10-10T00:00:00"}
    monkeypatch.setattr(bd, "physics_summary_lines", lambda spec, model, hz: [])
    seg = {"segment": "d_env_3249m_500kt_th1.00", "alt_m": 3249.0, "cas_kt": 500.0, "throttle": 1.0,
           "settle": {"ticks": 120, "nz_dev_tail_g": 0.03, "nz_dev_max_g": 0.37}, "settled_elevator_cmd": -0.04,
           "qbar0_kpa": 41.1, "mach0": 0.93, "nz_peak_g": 15.2, "nz_peak_t_s": 0.9, "nz_1p5_3s_g": None,
           "over9_ticks": 20, "q_peak_degps": 40.0, "alpha_max_deg": 12.0, "elevator_pos_min_deg": -25.0,
           "elevator_pos_max_deg": -1.0, "cas_end_kt": 490.0, "dh_m": 30.0, "stopped": "|nz| 15.20 g > 15 g",
           "peak_at_hold_end": True, "first_over9_nz_g": 9.3}
    stopped = {"alt_m": 1450.0, "cas_kt": 650.0, "throttle": 1.0, "settle": {"ticks": 40},
               "stopped": "settle: below 50 m"}
    push = dict(seg, alt_m=6000.0, stopped=None, peak_at_hold_end=False, first_over9_nz_g=-9.37)
    env = bd.pull_summary_lines(None, None, M, "Windows", "envelope", [seg, stopped, push])
    assert any("|nz| 15.20 g > 15 g; peak on the last hold tick" in x for x in env)
    assert not any("first over-9g tick" in x for x in env if x.startswith("3249 |"))
    assert any(x.startswith("1450 | 650 | 1.00 | - | - |") and "settle: below 50 m" in x for x in env)
    assert any(x.startswith("6000 |") and x.endswith(" | 30 | first over-9g tick at nz -9.37") for x in env)
    cell = {"alt_m": 1450.0, "cas_kt": 650.0, "throttle": 1.0, "settle": {"ticks": 40}, "status": "settle stopped",
            "coarse": [stopped], "refine": [], "first_coarse_k": None, "lo": None, "hi": None,
            "reached_monotone": None, "coarse_peak_drop_g": None, "settle_reproduced": None}
    ov = bd.pull_summary_lines(None, None, M, "Windows", "overg", [cell])
    assert any("settle stopped | - | (-, -] | - | - | - | - | - | - | -" in x for x in ov)
    coarse = [dict(seg, segment=f"d_overg_3249m_650kt_th1.00_c{k:02d}", delta=k / 8, nz_peak_g=min(1.0 + 3.0 * k, 15.2),
                   reached=k >= 3, full_aft=k == 8, peak_at_hold_end=k == 2,
                   first_over9_nz_g=None if k < 3 else (-9.1 if k == 4 else 9.3),
                   stopped="|nz| 15.20 g > 15 g" if k >= 5 else None) for k in range(1, 9)]
    cell = {"alt_m": 3249.0, "cas_kt": 650.0, "throttle": 1.0, "settle": seg["settle"], "qbar0_kpa": 65.0,
            "mach0": 1.17, "settled_elevator_cmd": -0.012, "status": "reached", "coarse": coarse, "refine": [],
            "first_coarse_k": 3, "lo": 0.25, "hi": 0.2578125, "reached_monotone": True, "coarse_peak_drop_g": 0.0,
            "settle_reproduced": True}
    (row,) = [x for x in bd.pull_summary_lines(None, None, M, "Windows", "overg", [cell]) if x.startswith("3249 |")]
    cols = row.split(" | ")
    assert len(cols) == 18 and cols[9] == "3" and cols[10] == "(0.2500000, 0.2578125]"
    assert cols[-6:] == ["0.000", "True", "c02", "c04", "c05 (|nz| 15.20 g > 15 g) c06 (|nz| 15.20 g > 15 g) "
                         "c07 (|nz| 15.20 g > 15 g) c08 (|nz| 15.20 g > 15 g)", "True"]
    held = dict(cell, status="hold stopped", first_coarse_k=None, lo=None, hi=None, reached_monotone=None,
                coarse_peak_drop_g=None, coarse=coarse[:2] + [dict(coarse[2], stopped="CAS 1000.4 kt > 1000 kt",
                                                                    reached=False, first_over9_nz_g=None)])
    (row,) = [x for x in bd.pull_summary_lines(None, None, M, "Windows", "overg", [held]) if x.startswith("3249 |")]
    assert " | hold stopped | - | (-, -] | - | - | - | c02 | - | c03 (CAS 1000.4 kt > 1000 kt) | True" in row


@pytest.mark.parametrize("drop", ["--plant", "--fuel-mode", "--gear-mode", "--out"])
def test_required_flags(tmp_path, drop):
    argv = PLANT_ARGS + ["--out", str(tmp_path / "o")]
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        bd.main(argv + ["--experiment", "open_loop", "--smoke"])
    assert exc.value.code == 2


def test_formal_grid_reaches_the_oscillation_band_on_windows_only():
    assert max(bd.FORMAL_CAS_KT) == 970.0 and 650.0 in bd.FORMAL_CAS_KT
    assert bd.SMOKE_CAS_KT <= bd.SMOKE_CAS_LIMIT_KT and bd.SMOKE_QBAR_LIMIT_PA <= 30000.0


def test_smoke_run(tmp_path):
    out = tmp_path / "smoke"
    bd.main(PLANT_ARGS + ["--out", str(out), "--experiment", "open_loop", "--smoke"], platform="linux")
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and "non-canonical" in m["settings"]["label"]
    assert m["settings"]["doublets"] == list(bd.DEFAULT_DOUBLETS)
    # open_loop's settings: the keys of the D1 / D4 records (tool af96137) plus settle_tail_s, nothing else
    assert set(m["settings"]) == {
        "experiment", "smoke", "label", "platform", "altitudes_m", "cas_kt", "throttles", "doublets", "settle_s",
        "open_loop_s", "doublet_s", "windows_s", "growing_ratio", "damped_ratio", "overg_g", "nz_abort_g",
        "cas_hard_cap_kt", "perturb_elevator", "batch_a_module_sha256", "batch_b_module_sha256", "settle_tail_s"}
    runs = json.loads((out / "results.json").read_text(encoding="utf-8"))["runs"]
    assert len(runs) == len(bd.DEFAULT_DOUBLETS)
    for r in runs:
        assert r["stopped"] is None and r["qbar0_kpa"] < 30.0 and r["cas_end_kt"] <= 420.0
        assert r["over_g_ticks"] == 0
        assert r["settle"]["ticks"] == int(round(bd.SETTLE_S * bd.SIM_HZ))
    assert runs[0]["settle"] == runs[1]["settle"]  # the doublet comes after the settle


def test_envelope_smoke_run(tmp_path):
    out = tmp_path / "env"
    bd.main(PLANT_ARGS + ["--out", str(out), "--experiment", "envelope", "--smoke"], platform="linux")
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and "non-canonical" in m["settings"]["label"]
    assert "doublets" not in m["settings"] and m["settings"]["pull_hold_s"] == bd.PULL_HOLD_S
    assert not {"overg_coarse", "overg_refine", "overg_step_resolution"} & set(m["settings"])
    (r,) = json.loads((out / "results.json").read_text(encoding="utf-8"))["runs"]
    assert r["stopped"] is None and r["delta"] is None and r["full_aft"] is True
    assert r["elevator_cmd"] == bd.ELEVATOR_PULL_SIGN * 1.0
    assert r["qbar0_kpa"] < 30.0 and r["flown_s"] == pytest.approx(bd.PULL_HOLD_S)
    assert 1.5 < r["nz_peak_g"] < bd.OVERG_G and r["reached"] is False and r["over9_ticks"] == 0
    assert r["first_over9_t_s"] is None and r["first_over9_nz_g"] is None and r["nz_min_g"] > -bd.OVERG_G
    assert "|nz| > overg_g" in m["settings"]["over9_rule"]
    assert r["settle"]["ticks"] == int(round(bd.SETTLE_S * bd.SIM_HZ))
    assert len(list((out / "csv").glob("*.csv"))) == 1


def test_overg_smoke_run(tmp_path):
    out = tmp_path / "overg"
    bd.main(PLANT_ARGS + ["--out", str(out), "--experiment", "overg", "--smoke"], platform="linux")
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "complete" and m["settings"]["overg_step_resolution"] == 1.0 / 128
    (r,) = json.loads((out / "results.json").read_text(encoding="utf-8"))["runs"]
    # 350 kt does not reach 9 g even at full aft: the 8 coarse steps, no bisection
    assert r["status"] == "not reached" and r["refine"] == [] and len(r["coarse"]) == bd.OVERG_COARSE
    assert r["settle_reproduced"] is True and r["reached_monotone"] is None and r["coarse_peak_drop_g"] == 0.0
    assert r["coarse"][-1]["full_aft"] is True and not any(c["full_aft"] for c in r["coarse"][:-1])
    peaks = [c["nz_peak_g"] for c in r["coarse"]]
    assert all(b >= a for a, b in zip(peaks, peaks[1:])) and peaks[-1] < bd.OVERG_G
    assert [c["delta"] for c in r["coarse"]] == [k / 8 for k in range(1, 9)]
    assert len(list((out / "csv").glob("*.csv"))) == bd.OVERG_COARSE
