"""Wiring tests for BfmV1Config.gated_gi_v33 (V3.3 threat-aware gated GI2; the control law is the user's design of
2026-10-16, these tests check the wiring against the written spec, not whether the law is any good)."""
from __future__ import annotations

import ast
import inspect
import math
import sys
import textwrap
import types

import numpy as np
import pytest

from arena import geometry as geo
from arena.agent_spec import build_light_agent
from arena.agents import bfm_v1
from arena.agents.base import InitInfo
from arena.agents.bfm_v1 import (
    GI_V33_ADV_RAMP_DEG,
    GI_V33_TA_FULL_DEG,
    GI_V33_TA_ZERO_DEG,
    BfmV1Config,
    _BfmV1Core,
    compute_geometry,
    gi_v33_adv_gate,
    gi_v33_own_gate,
    gi_v33_smoothstep,
    gi_v33_ta_opp_vel_deg,
)

INIT = InitInfo(25.0, 121.0, 15000.0, 0.0, 340.0, 60)
LAT0, LON0 = 25.0, 121.0
R_EARTH = 6378137.0


# ---------------------------------------------------------------- independent reference formulas
def ref_s(x):
    x = min(1.0, max(0.0, x))
    return 3 * x * x - 2 * x ** 3


def ref_own(ta):
    if ta <= 45.0:
        return 1.0
    if ta >= 60.0:
        return 0.0
    return 1.0 - ref_s((ta - 45.0) / 15.0)


def ref_adv(adv, m):
    if adv <= m:
        return 0.0
    if adv >= m + 20.0:
        return 1.0
    return ref_s((adv - m) / 20.0)


# ---------------------------------------------------------------- synthetic obs
def make_obs(*, enemy_ned_m, enemy_vel_ned_mps, own_alt_ft=15000.0, own_psi=0.0, own_speed_mps=250.0,
             own_nz=1.2, enemy_alt_ft=None):
    """26-value ICD obs: own at (LAT0, LON0), level, heading own_psi; enemy at the NED offset (north, east) metres."""
    o = np.zeros(26)
    o[0], o[1], o[2] = LAT0, LON0, own_alt_ft
    o[5] = own_psi
    psi = math.radians(own_psi)
    o[6], o[7] = own_speed_mps * math.cos(psi) / geo.FT2M, own_speed_mps * math.sin(psi) / geo.FT2M
    o[14] = own_nz
    dn, de = enemy_ned_m
    o[20] = LAT0 + math.degrees(dn / R_EARTH)
    o[21] = LON0 + math.degrees(de / (R_EARTH * math.cos(math.radians(LAT0))))
    o[22] = own_alt_ft if enemy_alt_ft is None else enemy_alt_ft
    v = np.asarray(enemy_vel_ned_mps, dtype=float) / geo.FT2M
    o[23], o[24], o[25] = v
    return o


def geometry_obs(beta_deg, enemy_heading_deg, dist_m=2000.0, speed=250.0):
    """Own north-heading level; enemy at relative bearing beta (so ta_own == |beta|) flying heading enemy_heading_deg."""
    b, h = math.radians(beta_deg), math.radians(enemy_heading_deg)
    return make_obs(enemy_ned_m=(dist_m * math.cos(b), dist_m * math.sin(b)),
                    enemy_vel_ned_mps=(speed * math.cos(h), speed * math.sin(h), 0.0))


def angdiff(a, b):
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def fresh_core(**cfg_kw):
    core = _BfmV1Core(BfmV1Config(geometric_intercept=True, dynamic_horizon=True, **cfg_kw))
    core.reset(0, INIT)
    return core


def weight_of(core, obs):
    g = compute_geometry(obs, core.cfg, core=core)
    return core._gated_gi_weight(g, obs), g


# ---------------------------------------------------------------- smoothstep / gates
def test_smoothstep_endpoints_midpoint_and_clamp():
    assert gi_v33_smoothstep(0.0) == 0.0
    assert gi_v33_smoothstep(1.0) == 1.0
    assert gi_v33_smoothstep(0.5) == 0.5
    assert gi_v33_smoothstep(-3.0) == 0.0 and gi_v33_smoothstep(7.0) == 1.0
    assert gi_v33_smoothstep(0.25) == pytest.approx(3 * 0.0625 - 2 * 0.015625)
    # nonlinear: not the identity
    assert gi_v33_smoothstep(0.25) != 0.25 and gi_v33_smoothstep(0.75) != 0.75
    assert (GI_V33_TA_FULL_DEG, GI_V33_TA_ZERO_DEG, GI_V33_ADV_RAMP_DEG) == (45.0, 60.0, 20.0)


@pytest.mark.parametrize("ta,want", [(0.0, 1.0), (44.999, None), (45.0, 1.0), (52.5, 0.5), (59.999, None), (60.0, 0.0),
                                     (60.001, 0.0), (120.0, 0.0), (180.0, 0.0)])
def test_own_ta_gate_boundaries(ta, want):
    got = gi_v33_own_gate(ta)
    assert got == pytest.approx(ref_own(ta), abs=1e-15)
    if want is not None:
        assert got == want
    assert 0.0 <= got <= 1.0


def test_own_ta_gate_is_monotone_non_increasing():
    vals = [gi_v33_own_gate(t) for t in np.linspace(0, 90, 901)]
    assert all(a >= b - 1e-15 for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("m", [0.0, 30.0, 60.0])
def test_adv_gate_boundaries(m):
    assert gi_v33_adv_gate(m, m) == 0.0
    assert gi_v33_adv_gate(m - 50.0, m) == 0.0
    assert gi_v33_adv_gate(m + 20.0, m) == 1.0
    assert gi_v33_adv_gate(m + 200.0, m) == 1.0
    assert gi_v33_adv_gate(m + 10.0, m) == 0.5
    for a in np.linspace(m - 30, m + 50, 81):
        assert gi_v33_adv_gate(float(a), m) == pytest.approx(ref_adv(float(a), m), abs=1e-15)
    vals = [gi_v33_adv_gate(a, m) for a in np.linspace(m - 30, m + 50, 801)]
    assert all(a <= b + 1e-15 for a, b in zip(vals, vals[1:]))


# ---------------------------------------------------------------- ta_opp_vel
def test_ta_opp_vel_zero_and_180_degrees():
    los = np.array([2000.0, 0.0, 0.0])  # own -> enemy: enemy is north of me
    assert gi_v33_ta_opp_vel_deg(np.array([-250.0, 0.0, 0.0]), los) == 0.0      # enemy flies at me
    assert gi_v33_ta_opp_vel_deg(np.array([250.0, 0.0, 0.0]), los) == 180.0     # enemy flies away
    assert gi_v33_ta_opp_vel_deg(np.array([0.0, 250.0, 0.0]), los) == 90.0
    assert gi_v33_ta_opp_vel_deg(np.array([0.0, 0.0, 250.0]), los) == 90.0
    assert gi_v33_ta_opp_vel_deg(np.array([-250.0, 250.0, 0.0]), los) == pytest.approx(45.0, abs=1e-12)
    # the LOS is enemy -> own: flipping the LOS sign flips the answer
    assert gi_v33_ta_opp_vel_deg(np.array([-250.0, 0.0, 0.0]), -los) == 180.0
    assert math.isnan(gi_v33_ta_opp_vel_deg(np.zeros(3), los))
    assert math.isnan(gi_v33_ta_opp_vel_deg(np.array([1.0, 0.0, 0.0]), np.zeros(3)))


def test_ta_opp_vel_from_obs_in_the_geometry_frame():
    core = fresh_core(gated_gi_v33=True)
    # enemy 2000 m north of me; flying south (at me) -> 0 deg; flying north (away) -> 180 deg
    for heading, want in ((180.0, 0.0), (0.0, 180.0), (90.0, 90.0), (270.0, 90.0)):
        obs = geometry_obs(0.0, heading)
        weight_of(core, obs)
        assert core._state["gv33_ta_opp_vel"] == pytest.approx(want, abs=1e-6)
    # enemy east of me flying west (at me) -> 0 deg
    obs = geometry_obs(90.0, 270.0)
    weight_of(core, obs)
    assert core._state["gv33_ta_opp_vel"] == pytest.approx(0.0, abs=1e-6)
    # vertical: enemy above me flying down at me -> 0
    obs = make_obs(enemy_ned_m=(0.0, 0.0), enemy_vel_ned_mps=(0.0, 0.0, 250.0), enemy_alt_ft=15000.0 + 6000.0)
    weight_of(core, obs)
    assert core._state["gv33_ta_opp_vel"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- w = own gate x adv gate
@pytest.mark.parametrize("m", [0.0, 30.0, 60.0])
def test_weight_is_product_of_the_two_gates(m):
    core = fresh_core(gated_gi_v33=True, gated_gi_margin_deg=m)
    n_partial = 0
    for beta in (0.0, 10.0, 30.0, 44.0, 47.0, 52.5, 58.0, 62.0, 100.0, 170.0):
        for opp in (0.0, 5.0, 25.0, 40.0, 70.0, 90.0, 120.0, 179.0):
            for sign in (1.0, -1.0):
                # enemy heading such that the angle between its velocity and the LOS enemy->me is `opp`
                heading = (beta + 180.0 + sign * opp) % 360.0
                obs = geometry_obs(beta, heading)
                w, g = weight_of(core, obs)
                ta_own = g.off_boresight_actual_deg
                assert ta_own == pytest.approx(beta, abs=1e-6)
                ta_opp = core._state["gv33_ta_opp_vel"]
                assert ta_opp == pytest.approx(opp, abs=1e-6)
                adv = ta_opp - ta_own
                assert core._state["gv33_adv"] == adv and core._state["gv33_ta_own"] == ta_own
                assert w == pytest.approx(ref_own(ta_own) * ref_adv(adv, m), abs=1e-12)
                assert core._state["gv33_w"] == w
                n_partial += 0.0 < w < 1.0
    assert n_partial > 10


def test_weight_extremes():
    core = fresh_core(gated_gi_v33=True, gated_gi_margin_deg=0.0)
    # threatless: enemy ahead (TA 0) flying away (180): adv 180 -> w 1
    assert weight_of(core, geometry_obs(0.0, 0.0))[0] == 1.0
    # enemy already has the angle: TA 90 -> w 0 whatever adv is
    assert weight_of(core, geometry_obs(90.0, 90.0))[0] == 0.0
    # TA 20, enemy pointing at me (ta_opp 0): adv -20 -> w 0
    assert weight_of(core, geometry_obs(20.0, (20.0 + 180.0) % 360.0))[0] == 0.0


def test_undefined_enemy_velocity_gives_w_zero_not_an_exception():
    core = fresh_core(gated_gi_v33=True)
    obs = geometry_obs(0.0, 0.0, speed=0.0)
    w, _ = weight_of(core, obs)
    assert w == 0.0 and math.isnan(core._state["gv33_ta_opp_vel"])


# ---------------------------------------------------------------- flag combinations
def test_gated_without_geometric_intercept_is_rejected():
    with pytest.raises(RuntimeError, match="geometric_intercept"):
        _BfmV1Core(BfmV1Config(gated_gi_v33=True))
    with pytest.raises(RuntimeError, match="geometric_intercept"):
        build_light_agent("V1_BASE_0929b:gated_gi_v33=True")
    with pytest.raises(RuntimeError, match="geometric_intercept"):
        build_light_agent("V1_BASE_0929b:geometric_intercept=False,gated_gi_v33=True,gated_gi_margin_deg=30.0")
    # cfg mutated after construction is caught at act() too
    core = fresh_core()
    core.cfg.gated_gi_v33 = True
    core.cfg.geometric_intercept = False
    with pytest.raises(RuntimeError, match="geometric_intercept"):
        core.act(geometry_obs(0.0, 0.0))
    # the valid combination builds and carries the values
    ag = build_light_agent("V1_BASE_0929b:geometric_intercept=True,dynamic_horizon=True,gated_gi_v33=True,gated_gi_margin_deg=30.0")
    cfg = ag._wrapper.inner.cfg
    assert cfg.gated_gi_v33 is True and cfg.gated_gi_margin_deg == 30.0
    # defaults: off and 0.0
    d = BfmV1Config()
    assert d.gated_gi_v33 is False and d.gated_gi_margin_deg == 0.0


# ---------------------------------------------------------------- mixing: w = 0 -> base, w = 1 -> GI2, in between -> the formula
def scenario(n=240):
    """A deterministic obs sequence: enemy ahead-right at about 1.5-2.5 km, both manoeuvring a little."""
    rows = []
    for i in range(n):
        t = i / 60.0
        beta = 25.0 + 10.0 * math.sin(0.7 * t)
        dist = 2300.0 - 30.0 * t
        heading = 200.0 + 40.0 * math.sin(0.4 * t)
        o = geometry_obs(beta, heading, dist_m=dist)
        o[3] = 12.0 * math.sin(0.9 * t)          # roll
        o[4] = 2.0 * math.sin(0.5 * t)           # pitch
        o[5] = 5.0 * math.sin(0.3 * t)           # yaw
        o[9] = 0.05 * math.cos(0.9 * t)          # p
        rows.append(o)
    return rows


def run_core(core, rows):
    return np.array([core.act(o) for o in rows])


def force_w(monkeypatch, value):
    monkeypatch.setattr(_BfmV1Core, "_gated_gi_weight", lambda self, g, obs: value)


def test_forced_w0_is_bitwise_base_and_forced_w1_is_bitwise_gi2(monkeypatch):
    rows = scenario()
    c_base = _BfmV1Core(BfmV1Config())
    c_base.reset(0, INIT)
    c_gi2 = fresh_core()
    c_g0 = fresh_core(gated_gi_v33=True)
    c_g1 = fresh_core(gated_gi_v33=True)
    a_base, a_gi2 = run_core(c_base, rows), run_core(c_gi2, rows)
    assert not np.array_equal(a_base, a_gi2)       # GI2 really differs from base on this scenario
    force_w(monkeypatch, 0.0)
    a_g0 = run_core(c_g0, rows)
    force_w(monkeypatch, 1.0)
    a_g1 = run_core(c_g1, rows)
    assert a_g0.tobytes() == a_base.tobytes()
    assert a_g1.tobytes() == a_gi2.tobytes()


def test_forced_w_half_is_the_stated_mix_on_aileron_and_elevator_only(monkeypatch):
    rows = scenario(120)
    c_base = _BfmV1Core(BfmV1Config())
    c_base.reset(0, INIT)
    c_gi2 = fresh_core()
    c_mix = fresh_core(gated_gi_v33=True)
    a_base, a_gi2 = run_core(c_base, rows), run_core(c_gi2, rows)
    force_w(monkeypatch, 0.5)
    a_mix = run_core(c_mix, rows)
    for i in (0, 1):  # aileron, elevator
        want = a_base[:, i] + 0.5 * (a_gi2[:, i] - a_base[:, i])
        np.testing.assert_allclose(a_mix[:, i], want, rtol=0, atol=1e-15)
    # rudder (2) and throttle (3) are base's, bitwise
    assert a_mix[:, 2:].tobytes() == a_base[:, 2:].tobytes()
    assert a_gi2[:, 3].tobytes() == a_base[:, 3].tobytes()


def test_real_gate_runs_and_blends_between_base_and_gi2():
    rows = scenario(240)
    c_base = _BfmV1Core(BfmV1Config())
    c_base.reset(0, INIT)
    c_gi2 = fresh_core()
    c_gate = fresh_core(gated_gi_v33=True, gated_gi_margin_deg=0.0)
    a_base, a_gi2 = run_core(c_base, rows), run_core(c_gi2, rows)
    ws = []
    a_gate = []
    for o in rows:
        a_gate.append(c_gate.act(o))
        ws.append(c_gate._state["gv33_w"])
    a_gate, ws = np.array(a_gate), np.array(ws)
    for i in (0, 1):
        want = a_base[:, i] + ws * (a_gi2[:, i] - a_base[:, i])
        np.testing.assert_allclose(a_gate[:, i], want, rtol=0, atol=1e-12)
    assert (ws > 0).any() and (ws < 1).any()


def test_gi_still_overrides_the_altitude_guards_when_w_is_one(monkeypatch):
    # own altitude inside the no-dive band (alt_no_dive 1800 m = 5906 ft) -> the guard clips elevator to <= 0 in base
    o = geometry_obs(0.0, 0.0, dist_m=2500.0)
    o[2] = 5500.0
    o[22] = 5500.0
    o2 = o.copy()
    o2[22] = 5500.0 - 3000.0  # enemy far below: base wants to dive, the guard stops it; GI2 overrides the guard
    cfg_kw = dict(alt_no_dive_m=1800.0, alt_hard_climb_m=1500.0)
    rows = [o2.copy() for _ in range(5)]
    c_base = _BfmV1Core(BfmV1Config(**cfg_kw))
    c_base.reset(0, INIT)
    c_gi2 = _BfmV1Core(BfmV1Config(geometric_intercept=True, **cfg_kw))
    c_gi2.reset(0, INIT)
    c_g1 = _BfmV1Core(BfmV1Config(geometric_intercept=True, gated_gi_v33=True, **cfg_kw))
    c_g1.reset(0, INIT)
    c_g0 = _BfmV1Core(BfmV1Config(geometric_intercept=True, gated_gi_v33=True, **cfg_kw))
    c_g0.reset(0, INIT)
    a_base, a_gi2 = run_core(c_base, rows), run_core(c_gi2, rows)
    assert (a_base[:, 1] <= 0.0).all()                       # guard in force (elevator <= 0)
    assert not np.array_equal(a_base[:, :2], a_gi2[:, :2])
    force_w(monkeypatch, 1.0)
    assert run_core(c_g1, rows).tobytes() == a_gi2.tobytes()  # w = 1: exactly GI2, the guard is overridden (user ruling a)
    force_w(monkeypatch, 0.0)
    assert run_core(c_g0, rows).tobytes() == a_base.tobytes()  # w = 0: the guarded base value


def test_range_gate_and_merge_break_are_untouched(monkeypatch):
    rows_close = [geometry_obs(0.0, 0.0, dist_m=900.0)] * 5      # range <= intercept_min_dist_m (1000 m)
    c_base = _BfmV1Core(BfmV1Config())
    c_base.reset(0, INIT)
    c_g = fresh_core(gated_gi_v33=True)
    force_w(monkeypatch, 1.0)
    assert run_core(c_g, rows_close).tobytes() == run_core(c_base, rows_close).tobytes()
    assert c_g._state["gv33_active"] is False and c_g._state["gv33_w"] == 0.0
    # head-on, range 1500 m, closure 600 m/s -> time_to_cpa 2.5 s, zero miss -> merge_break (returns before the GI block)
    o = make_obs(enemy_ned_m=(1500.0, 0.0), enemy_vel_ned_mps=(-350.0, 0.0, 0.0))
    c_g2 = fresh_core(gated_gi_v33=True)
    c_b2 = _BfmV1Core(BfmV1Config())
    c_b2.reset(0, INIT)
    a_g = c_g2.act(o)
    assert c_g2.mode.startswith("merge_break")
    assert a_g.tobytes() == c_b2.act(o).tobytes()
    assert c_g2._state["gv33_active"] is False


def test_recording_keys_are_written_and_do_not_feed_back():
    rows = scenario(100)
    c1 = fresh_core(gated_gi_v33=True)
    c2 = fresh_core(gated_gi_v33=True)
    out1 = run_core(c1, rows)
    out2 = []
    for o in rows:
        out2.append(c2.act(o))
        c2._state["gv33_w"] = 0.123456            # scribbling on the record must not change anything
        c2._state["gv33_adv"] = -999.0
    assert out1.tobytes() == np.array(out2).tobytes()
    assert c1._state["gv33_active"] is True
    for k in ("gv33_w", "gv33_adv", "gv33_ta_opp_vel", "gv33_ta_own"):
        assert k in c1._state
    off = fresh_core()
    off.act(rows[0])
    assert not any(k.startswith("gv33_") for k in off._state)     # flag off: no new state at all


# ---------------------------------------------------------------- I-obs: the gate reads obs and compute_geometry's output only
GATE_FUNCS = ("_gated_gi_weight", "gi_v33_smoothstep", "gi_v33_own_gate", "gi_v33_adv_gate", "gi_v33_ta_opp_vel_deg")
ALLOWED_NAMES = {"self", "g", "obs", "cfg", "np", "math", "geo", "float", "min", "max", "st", "w", "adv", "ta_own", "ta_opp_vel",
                 "enemy_vel_ned", "x", "v", "los", "ta_own_deg", "margin_deg", "adv_deg", "enemy_vel_ned", "los_own_to_enemy_ned",
                 "GI_V33_TA_FULL_DEG", "GI_V33_TA_ZERO_DEG", "GI_V33_ADV_RAMP_DEG", "gi_v33_smoothstep", "gi_v33_own_gate",
                 "gi_v33_adv_gate", "gi_v33_ta_opp_vel_deg", "float", "_Geometry", "np"}
ALLOWED_ATTRS = {"cfg", "_state", "off_boresight_actual_deg", "los_actual_ned", "gated_gi_margin_deg", "FT2M", "isnan",
                 "degrees", "atan2", "linalg", "norm", "cross", "dot", "asarray", "array", "float64", "ndarray"}


def _source_tree(fn):
    return ast.parse(textwrap.dedent(inspect.getsource(fn)))


def test_i_obs_static_gate_code_names_only_obs_and_geometry():
    fns = [getattr(_BfmV1Core, "_gated_gi_weight")] + [getattr(bfm_v1, n) for n in GATE_FUNCS[1:]]
    for fn in fns:
        tree = _source_tree(fn)
        assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))], fn.__name__
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        arg_names = {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
        extra = names - ALLOWED_NAMES - arg_names
        assert not extra, (fn.__name__, extra)
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert attrs <= ALLOWED_ATTRS, (fn.__name__, attrs - ALLOWED_ATTRS)
        body = tree.body[0].body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body.pop(0)  # the docstring may talk about the referee; the code may not touch it
        text = ast.unparse(tree)
        for banned in ("referee", "Referee", "sim.", "state_a", "state_b", "ta_b", "jsbsim", "match"):
            assert banned not in text, (fn.__name__, banned)


class _SpyObs(np.ndarray):
    """ndarray that records every index read through __getitem__."""

    def __new__(cls, arr):
        o = np.asarray(arr, dtype=float).view(cls)
        o.reads = []
        return o

    def __array_finalize__(self, obj):
        self.reads = getattr(obj, "reads", []) if obj is not None else []

    def __getitem__(self, i):
        self.reads.append(i)
        return np.ndarray.__getitem__(self, i)


class _SpyGeometry:
    """Wraps a _Geometry and records every attribute read."""

    def __init__(self, g):
        object.__setattr__(self, "_g", g)
        object.__setattr__(self, "reads", [])

    def __getattr__(self, name):
        self.reads.append(name)
        return getattr(self._g, name)


def test_i_obs_gate_reads_only_enemy_velocity_obs_and_two_geometry_fields():
    core = fresh_core(gated_gi_v33=True)
    obs = geometry_obs(30.0, 250.0)
    g = compute_geometry(obs, core.cfg, core=core)
    spy_o, spy_g = _SpyObs(obs), _SpyGeometry(g)
    w = core._gated_gi_weight(spy_g, spy_o)
    assert sorted(spy_o.reads) == [23, 24, 25]
    assert sorted(set(spy_g.reads)) == ["los_actual_ned", "off_boresight_actual_deg"]
    assert w == core._gated_gi_weight(g, obs)


class _Poison(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f"the gate touched a referee/simulator object: {self.__name__}.{name}")


def test_i_obs_gate_survives_poisoned_referee_and_simulator_modules(monkeypatch):
    rows = scenario(120)
    ref = fresh_core(gated_gi_v33=True)
    want = run_core(ref, rows)
    for name in ("arena.referee", "arena.sim", "arena.match", "jsbsim", "arena.host_plant"):
        monkeypatch.setitem(sys.modules, name, _Poison(name))
    import arena

    for name in ("referee", "sim", "match", "host_plant"):
        if hasattr(arena, name):
            monkeypatch.setattr(arena, name, _Poison("arena." + name))
    # nothing in the agent module's namespace may reference the referee / simulator either
    for k, v in vars(bfm_v1).items():
        assert not (isinstance(v, types.ModuleType) and v.__name__ in ("arena.referee", "arena.sim", "arena.match", "jsbsim")), k
    core = fresh_core(gated_gi_v33=True)
    got = run_core(core, rows)
    assert got.tobytes() == want.tobytes()
