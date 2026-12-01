# -*- coding: utf-8 -*-
"""Unit tests for tools/eval_predictor.py (docs/eval-predictor.md).

What each test proves, mapped to the task's acceptance criteria:

- ``test_hold_last_error_equals_speed_times_horizon_on_linear_track``:
  on a synthetic constant-velocity enemy track, hold-last's position error
  at horizon h equals exactly ``|v| * h`` (closed-form), with no delay/drop.
  Also checks the along/perp decomposition reconstructs the total.
- ``test_hold_last_error_excludes_own_motion_moving_frame``: same idea but
  with OWN also moving -- proves the coordinate frame is anchored
  correctly (own's own motion cancels out of the enemy-prediction error
  rather than leaking in), with a closed-form check tight enough to
  distinguish it from the frame-mismatch-bug formula it would become under
  a wrong origin.
- ``test_no_leakage_update_never_sees_future_tick`` /
  ``test_no_leakage_with_zero_delay_sees_each_tick_exactly_once_in_order``:
  a dummy predictor (``RecordingPredictor``) records every ``(t_s, obs)``
  pair given to ``update()``. ``obs`` is built by ``_fingerprinted_obs`` so
  each row's CONTENT independently encodes its own row index -- this is
  what lets the test catch a "right t_s, but obs from the wrong row" bug,
  which a ``t_s``-only recording (this test's previous form) cannot.
- ``test_drop_rate_one_means_zero_updates`` /
  ``test_drop_rate_reduces_delivered_packet_count_statistically``: drop_rate
  actually changes how many packets get delivered (the latter also checks
  every delivered obs's fingerprint matches its t_s).
- ``test_delay_ticks_increases_error_by_exact_amount``: delay_ticks actually
  changes the scored error, by exactly ``|v| * delay_ticks * dt`` (closed
  form, because the horizon target is anchored to the TRUE current tick
  while the predictor's basis is anchored to its last delivered packet --
  see tools/eval_predictor.py's module docstring).
- ``test_phase_label_merge_boundary_one_tick_offset``: the obs/metric 1-tick
  offset (docs/diagnosis-0929b-energy.md section 0) is handled with the
  documented ``+1`` row shift, exactly at the boundary row.
- ``test_target_row_for_horizon_exact_tick_count``: horizon-to-row-offset
  tick alignment.
- ``test_extract_obs_matrix_matches_written_csv_exactly``: the CSV-loading
  glue reconstructs the exact 26-vector a real match would hand the
  predictor, built via arena/logging.py's own CsvWriter (not a hand-rolled
  CSV), and touches no other column.
- ``test_update_receives_exact_per_tick_obs_values``: tick-by-tick (not
  just the aggregate matrix check above) exact comparison of every
  delivered obs against the known written value, side a and side b both
  filled with distinct nonzero "decorative" columns (``_DECORATIVE_OWN_IDX``)
  so a side-a/side-b swap bug is actually detectable instead of silently
  comparing 0 == 0.
- ``test_cli_end_to_end_on_tiny_synthetic_run``: the actual CLI, invoked the
  same way the real smoke test is, produces the expected output files on a
  tiny synthetic run directory.
"""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

from arena import geometry as geo
from arena.logging import CsvWriter

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_eval_predictor():
    module_path = _PROJECT_ROOT / "tools" / "eval_predictor.py"
    spec = importlib.util.spec_from_file_location("eval_predictor", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ep = _load_eval_predictor()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class RecordingPredictor:
    """Dummy predictor for the anti-leakage / drop-rate tests: records every
    ``(t_s, obs)`` pair it is given via ``update()``. Recording ``obs`` too
    (not just ``t_s``) matters: a leakage bug that hands back the *right*
    ``t_s`` but the *wrong* row's ``obs`` (e.g. always the current tick
    instead of the delayed source tick) would be invisible to a ``t_s``-only
    recorder -- see ``_fingerprinted_obs`` below, whose whole point is to
    make each row's ``obs`` content independently identify its own row, so
    that kind of mismatch is actually detectable. ``predict()`` returns a
    fixed zero vector so ``evaluate_round`` never crashes while we inspect
    the recording."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.seen_t_s: List[float] = []
        self.seen_obs: List[np.ndarray] = []

    def update(self, obs: np.ndarray, t_s: float) -> None:
        self.seen_t_s.append(float(t_s))
        self.seen_obs.append(np.array(obs, dtype=np.float64, copy=True))

    def predict(self, horizon_s: float) -> dict:
        return {"enemy_pos_ned_m": np.zeros(3), "enemy_vel_ned_mps": np.zeros(3)}


def _fingerprinted_obs(n: int) -> np.ndarray:
    """(n, 26) obs matrix where row i's content is ``i * 1000.0 +
    arange(26)`` -- every row is a distinct, self-identifying pattern
    (unlike an all-zeros array, where every row is indistinguishable from
    every other, so a bug that hands ``update()`` the wrong row's obs would
    silently compare 0 == 0 and pass). Row index can be recovered from any
    delivered obs via ``round(obs[0] / 1000.0)``, which is exactly what the
    no-leakage tests below do to independently check obs content against
    the ``t_s`` that was supposedly delivered alongside it."""
    obs = np.zeros((n, 26), dtype=np.float64)
    fingerprint = np.arange(26, dtype=np.float64)
    for i in range(n):
        obs[i, :] = i * 1000.0 + fingerprint
    return obs


def _row_index_from_fingerprint(obs_row: np.ndarray) -> int:
    return int(round(float(obs_row[0]) / 1000.0))


def _build_linear_track_obs(
    n: int, dt: float,
    own_lat0: float, own_lon0: float, own_alt_ft0: float,
    enemy_d0_ned: np.ndarray, enemy_v_ned: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic (n, 26) obs matrix for ONE side: own is stationary at
    (own_lat0, own_lon0, own_alt_ft0); enemy moves at the constant NED
    velocity ``enemy_v_ned`` (m/s) from NED offset ``enemy_d0_ned`` (m) at
    t=0. Enemy lat/lon are built with ``geo.offset_latlon_deg``, the exact
    forward counterpart of ``geo.latlon_alt_to_ned_m`` (same flat-earth
    formula, same earth radius constant) that tools/eval_predictor.py uses
    to score -- so converting back through ``latlon_alt_to_ned_m`` recovers
    ``enemy_d0_ned + enemy_v_ned * t`` to float precision, giving an exact
    (not approximate) analytic ground truth for the tests below."""
    t = np.arange(n, dtype=np.float64) * dt
    obs = np.zeros((n, 26), dtype=np.float64)
    obs[:, ep.IDX_OWN_LAT] = own_lat0
    obs[:, ep.IDX_OWN_LON] = own_lon0
    obs[:, ep.IDX_OWN_ALT_FT] = own_alt_ft0
    obs[:, ep.IDX_ENEMY_VN] = enemy_v_ned[0] / geo.FT2M
    obs[:, ep.IDX_ENEMY_VE] = enemy_v_ned[1] / geo.FT2M
    obs[:, ep.IDX_ENEMY_VD] = enemy_v_ned[2] / geo.FT2M
    for i, ti in enumerate(t):
        dn = enemy_d0_ned[0] + enemy_v_ned[0] * ti
        de = enemy_d0_ned[1] + enemy_v_ned[1] * ti
        dd = enemy_d0_ned[2] + enemy_v_ned[2] * ti
        dist = math.hypot(dn, de)
        brg_deg = math.degrees(math.atan2(de, dn)) if dist > 1e-9 else 0.0
        lat, lon = geo.offset_latlon_deg(own_lat0, own_lon0, brg_deg, dist)
        obs[i, ep.IDX_ENEMY_LAT] = lat
        obs[i, ep.IDX_ENEMY_LON] = lon
        obs[i, ep.IDX_ENEMY_ALT_FT] = (-dd) / geo.FT2M
    return obs, t


# ---------------------------------------------------------------------------
# 1. hold-last analytic closed form
# ---------------------------------------------------------------------------

def test_hold_last_error_equals_speed_times_horizon_on_linear_track():
    Hold = ep.load_hold_last_class()
    dt = 1.0 / 60.0
    n = 400
    v_ned = np.array([-30.0, 50.0, 2.0])
    d0_ned = np.array([1500.0, -800.0, -200.0])
    obs, t_s = _build_linear_track_obs(n, dt, 24.5, 121.5, 8000.0, d0_ned, v_ned)
    horizons = [0.5, 1.0, 2.0, 3.0]
    cand, ref = Hold(), Hold()
    rng = np.random.default_rng(0)
    samples = ep.evaluate_round(cand, ref, obs, t_s, dt, horizons, 0.0, 0, rng, None)

    speed = float(np.linalg.norm(v_ned))
    by_h = {}
    for s in samples:
        by_h.setdefault(s["horizon_s"], []).append(s)
    for h in horizons:
        s = by_h[h][100]  # clear of both edges
        expected = speed * h
        assert abs(s["cand_err_total_m"] - expected) < 1e-6, (h, s)
        assert abs(s["ref_err_total_m"] - expected) < 1e-6
        recon = math.hypot(s["cand_err_along_m"], s["cand_err_perp_m"])
        assert abs(recon - s["cand_err_total_m"]) < 1e-6


def _build_linear_track_obs_both_moving(
    n: int, dt: float,
    own_lat0: float, own_lon0: float,
    own_d0_ned: np.ndarray, own_v_ned: np.ndarray,
    enemy_d0_ned: np.ndarray, enemy_v_ned: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Like ``_build_linear_track_obs``, but OWN also moves at a constant
    NED velocity ``own_v_ned`` (from ``own_d0_ned``) instead of sitting
    fixed -- both tracks are offsets from the SAME fixed reference point
    (``own_lat0``, ``own_lon0``) via ``geo.offset_latlon_deg``, so this is
    two independent straight-line tracks in one shared flat-earth frame."""
    t = np.arange(n, dtype=np.float64) * dt
    obs = np.zeros((n, 26), dtype=np.float64)
    obs[:, ep.IDX_ENEMY_VN] = enemy_v_ned[0] / geo.FT2M
    obs[:, ep.IDX_ENEMY_VE] = enemy_v_ned[1] / geo.FT2M
    obs[:, ep.IDX_ENEMY_VD] = enemy_v_ned[2] / geo.FT2M
    for i, ti in enumerate(t):
        for d0, v, lat_idx, lon_idx, alt_idx in (
            (own_d0_ned, own_v_ned, ep.IDX_OWN_LAT, ep.IDX_OWN_LON, ep.IDX_OWN_ALT_FT),
            (enemy_d0_ned, enemy_v_ned, ep.IDX_ENEMY_LAT, ep.IDX_ENEMY_LON, ep.IDX_ENEMY_ALT_FT),
        ):
            dn = d0[0] + v[0] * ti
            de = d0[1] + v[1] * ti
            dd = d0[2] + v[2] * ti
            dist = math.hypot(dn, de)
            brg_deg = math.degrees(math.atan2(de, dn)) if dist > 1e-9 else 0.0
            lat, lon = geo.offset_latlon_deg(own_lat0, own_lon0, brg_deg, dist)
            obs[i, lat_idx] = lat
            obs[i, lon_idx] = lon
            obs[i, alt_idx] = (-dd) / geo.FT2M
    return obs, t


def test_hold_last_error_excludes_own_motion_moving_frame():
    """Coordinate-frame correctness when OWN is also moving (not just the
    own-stationary case already covered above): hold-last's enemy-position
    error must depend ONLY on the enemy's own displacement over the
    horizon, never on own's -- because both the predicted position and the
    ground truth are converted to NED using the SAME origin (own's position
    at the predictor's last-update tick ``L``; see
    docs/eval-predictor.md section 3), own's position at L cancels out of
    (predicted - true) exactly, regardless of where own goes afterwards.

    ``own_v_ned`` and ``enemy_v_ned`` are chosen so ``|enemy_v_ned|`` and
    ``|enemy_v_ned - own_v_ned|`` differ by tens of m/s: if the
    implementation instead re-anchored the ground truth at the TARGET
    tick's own position (a frame-mismatch bug that leaks own's motion into
    the "enemy" error), the scored error would match the SECOND formula,
    not the first -- the two are different enough that this is impossible
    to confuse with floating-point noise. Mutation-tested (see handoff
    notes): a hand-patched ``evaluate_round`` using the target-tick origin
    for ground truth makes this assertion fail with exactly that second
    formula's value."""
    Hold = ep.load_hold_last_class()
    dt = 1.0 / 60.0
    n = 400
    own_v_ned = np.array([60.0, 25.0, -4.0])
    own_d0_ned = np.array([0.0, 0.0, -3000.0])
    enemy_v_ned = np.array([-30.0, 50.0, 2.0])
    enemy_d0_ned = np.array([1500.0, -800.0, -2800.0])
    obs, t_s = _build_linear_track_obs_both_moving(
        n, dt, 24.5, 121.5, own_d0_ned, own_v_ned, enemy_d0_ned, enemy_v_ned,
    )
    horizons = [1.0, 2.0]
    cand, ref = Hold(), Hold()
    rng = np.random.default_rng(0)
    samples = ep.evaluate_round(cand, ref, obs, t_s, dt, horizons, 0.0, 0, rng, None)

    speed_enemy_only = float(np.linalg.norm(enemy_v_ned))
    speed_if_own_leaks_in = float(np.linalg.norm(enemy_v_ned - own_v_ned))
    assert abs(speed_enemy_only - speed_if_own_leaks_in) > 20.0  # must be unambiguously distinguishable

    by_h: dict = {}
    for s in samples:
        by_h.setdefault(s["horizon_s"], []).append(s)
    for h in horizons:
        s = by_h[h][150]
        assert abs(s["cand_err_total_m"] - speed_enemy_only * h) < 0.1
        assert abs(s["cand_err_total_m"] - speed_if_own_leaks_in * h) > 5.0


# ---------------------------------------------------------------------------
# 2. anti-leakage
# ---------------------------------------------------------------------------

def test_no_leakage_update_never_sees_future_tick():
    n = 40
    delay_ticks = 7
    obs = _fingerprinted_obs(n)  # each row self-identifies its own index -- see docstring
    t_s = np.arange(n, dtype=np.float64)  # t_s[i] == i, makes the check unambiguous
    cand, ref = RecordingPredictor(), RecordingPredictor()
    rng = np.random.default_rng(0)
    ep.evaluate_round(cand, ref, obs, t_s, 1.0, [1.0], 0.0, delay_ticks, rng, None)

    expected_rows = list(range(n - delay_ticks))
    assert cand.seen_t_s == [float(i) for i in expected_rows]
    assert ref.seen_t_s == [float(i) for i in expected_rows]
    assert len(cand.seen_obs) == len(expected_rows)
    # the strongest possible leakage check: every delivered t_s must be
    # strictly less than the number of update() calls made so far plus the
    # delay -- i.e. nothing ever arrives before its own wall-clock tick.
    for k, seen in enumerate(cand.seen_t_s):
        wall_clock_tick_of_this_delivery = k + delay_ticks
        assert seen <= wall_clock_tick_of_this_delivery
    # the actual "t_s says old, but obs is actually fresh/future" check: the
    # row-index baked into the obs CONTENT must agree with the t_s it was
    # delivered alongside, independently of t_s. A t_s-only check (as this
    # test previously was) cannot catch a bug that hands back the right
    # t_s but the wrong (e.g. current instead of delayed) obs row.
    for k, (seen_t, seen_obs_row) in enumerate(zip(cand.seen_t_s, cand.seen_obs)):
        assert _row_index_from_fingerprint(seen_obs_row) == expected_rows[k]
        assert _row_index_from_fingerprint(seen_obs_row) == int(seen_t)
        np.testing.assert_array_equal(seen_obs_row, obs[expected_rows[k]])


def test_no_leakage_with_zero_delay_sees_each_tick_exactly_once_in_order():
    n = 25
    obs = _fingerprinted_obs(n)
    t_s = np.arange(n, dtype=np.float64)
    cand, ref = RecordingPredictor(), RecordingPredictor()
    rng = np.random.default_rng(0)
    ep.evaluate_round(cand, ref, obs, t_s, 1.0, [1.0], 0.0, 0, rng, None)
    assert cand.seen_t_s == [float(i) for i in range(n)]
    for k, seen_obs_row in enumerate(cand.seen_obs):
        np.testing.assert_array_equal(seen_obs_row, obs[k])


# ---------------------------------------------------------------------------
# 3. drop-rate has an effect
# ---------------------------------------------------------------------------

def test_drop_rate_one_means_zero_updates_and_zero_samples():
    Hold = ep.load_hold_last_class()
    cand, ref = Hold(), Hold()
    n = 50
    obs = np.zeros((n, 26), dtype=np.float64)
    t_s = np.arange(n, dtype=np.float64)
    rng = np.random.default_rng(0)
    samples = ep.evaluate_round(cand, ref, obs, t_s, 1.0, [1.0], 1.0, 0, rng, None)
    assert samples == []


def test_drop_rate_reduces_delivered_packet_count_statistically():
    n = 5000
    obs = _fingerprinted_obs(n)
    t_s = np.arange(n, dtype=np.float64)
    cand, ref = RecordingPredictor(), RecordingPredictor()
    rng = np.random.default_rng(42)
    ep.evaluate_round(cand, ref, obs, t_s, 1.0, [1.0], 0.5, 0, rng, None)
    delivered = len(cand.seen_t_s)
    assert delivered < n
    assert abs(delivered / n - 0.5) < 0.05  # ~7 sigma band for n=5000, p=0.5 -- not flaky
    # every delivered obs row's own fingerprint must match the t_s it came
    # with (delay_ticks=0 here, so source row == t_s exactly).
    for seen_t, seen_obs_row in zip(cand.seen_t_s, cand.seen_obs):
        assert _row_index_from_fingerprint(seen_obs_row) == int(seen_t)


# ---------------------------------------------------------------------------
# 4. delay-ticks has an exact, closed-form effect
# ---------------------------------------------------------------------------

def test_delay_ticks_increases_error_by_exact_amount():
    Hold = ep.load_hold_last_class()
    dt = 1.0 / 60.0
    n = 300
    v_ned = np.array([40.0, -20.0, 5.0])
    d0_ned = np.array([2000.0, 500.0, -300.0])
    obs, t_s = _build_linear_track_obs(n, dt, 25.0, 121.0, 10000.0, d0_ned, v_ned)
    h = 1.0
    speed = float(np.linalg.norm(v_ned))

    cand0, ref0 = Hold(), Hold()
    samples0 = ep.evaluate_round(cand0, ref0, obs, t_s, dt, [h], 0.0, 0, np.random.default_rng(0), None)
    by_tick0 = {s["tick"]: s for s in samples0}

    delay_ticks = 5
    cand1, ref1 = Hold(), Hold()
    samples1 = ep.evaluate_round(cand1, ref1, obs, t_s, dt, [h], 0.0, delay_ticks, np.random.default_rng(0), None)
    by_tick1 = {s["tick"]: s for s in samples1}

    j = 150  # present in both (well past warm-up, well before round end)
    s0, s1 = by_tick0[j], by_tick1[j]
    assert abs(s0["cand_err_total_m"] - speed * h) < 1e-6
    assert abs(s1["cand_err_total_m"] - speed * (h + delay_ticks * dt)) < 1e-6
    assert abs((s1["cand_err_total_m"] - s0["cand_err_total_m"]) - speed * delay_ticks * dt) < 1e-6


# ---------------------------------------------------------------------------
# 5. 1-tick obs/metric alignment
# ---------------------------------------------------------------------------

def test_phase_label_merge_boundary_one_tick_offset():
    n = 200
    i = np.arange(n, dtype=np.float64)
    # smoothed V-shape: trough near i=50, swings of ~4500m each way --
    # comfortably above find_first_merge_idx's 1000m prominence threshold.
    d = np.where(i <= 50, 5000.0 - 90.0 * i, 500.0 + 90.0 * (i - 50.0))
    merge_idx = ep._kill_funnel().find_first_merge_idx(d)
    assert merge_idx is not None

    boundary = merge_idx + 1
    assert ep.phase_label(boundary - 1, merge_idx) == "before_first_merge"
    assert ep.phase_label(boundary, merge_idx) == "after_first_merge"
    assert ep.phase_label(5, None) == "no_merge_detected"


def test_target_row_for_horizon_exact_tick_count():
    dt = 1.0 / 60.0
    assert ep.horizon_to_ticks(1.0, dt) == 60
    assert ep.horizon_to_ticks(3.0, dt) == 180
    assert ep.target_row_for_horizon(100, 1.0, dt) == 160
    assert ep.target_row_for_horizon(0, 0.5, dt) == 30


# ---------------------------------------------------------------------------
# 6. CSV loading glue: exact fidelity, no leakage of other columns
# ---------------------------------------------------------------------------

# Own-state fields tools/eval_predictor.py never reads (own roll/pitch/yaw,
# p/q/r, vc/vt/g_acc, u/v/w, alpha/beta -- arena/sim.py OBS_ICD_KEY_NAMES
# indices 3-5 and 9-19). The fixture below used to leave ALL of these at 0
# on BOTH sides, so a side-a/side-b swap bug (or any wrong-column bug
# touching these 14 fields) silently compared 0 == 0 and passed. Filled
# here with distinct, nonzero, few-significant-digit values -- few enough
# digits that they round-trip bit-exactly through CsvWriter's ``.10g``
# formatting (verified empirically for this exact formula; unlike the
# lat/lon/alt columns, which are transcendental-function outputs and do NOT
# round-trip exactly through 10 significant digits, hence the tolerance-
# based comparisons used for those elsewhere in this file).
_DECORATIVE_OWN_IDX: Tuple[int, ...] = (3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)


def _fill_decorative_own_fields(obs: np.ndarray, base: float) -> None:
    tick = np.arange(obs.shape[0], dtype=np.float64)
    for k, col in enumerate(_DECORATIVE_OWN_IDX):
        obs[:, col] = base + 10.0 * (k + 1) + 0.01 * tick


def _write_tiny_round_csv(path: Path, n: int, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Writes a round CSV via arena/logging.py's real CsvWriter (not a
    hand-rolled file) so the format is byte-for-byte what a real run
    produces. Returns the (obs_a, obs_b) matrices that were written, for
    the test to compare the loader's output against."""
    own_lat0, own_lon0, own_alt_ft0 = 25.0, 121.0, 9000.0
    v_ned = np.array([15.0, -5.0, 1.0])
    d0_ned = np.array([900.0, 100.0, -50.0])
    obs_a, t_s = _build_linear_track_obs(n, dt, own_lat0, own_lon0, own_alt_ft0, d0_ned, v_ned)

    # obs_b: B is the moving "enemy" as seen by A, so B's OWN state is that
    # same track; A (stationary) is B's "enemy" field. No sensor noise, same
    # as arena/sim.py's icd_obs() -- see tools/eval_predictor.py docstring.
    obs_b = np.zeros_like(obs_a)
    obs_b[:, 0] = obs_a[:, ep.IDX_ENEMY_LAT]
    obs_b[:, 1] = obs_a[:, ep.IDX_ENEMY_LON]
    obs_b[:, 2] = obs_a[:, ep.IDX_ENEMY_ALT_FT]
    obs_b[:, 6] = obs_a[:, ep.IDX_ENEMY_VN]
    obs_b[:, 7] = obs_a[:, ep.IDX_ENEMY_VE]
    obs_b[:, 8] = obs_a[:, ep.IDX_ENEMY_VD]
    obs_b[:, ep.IDX_ENEMY_LAT] = own_lat0
    obs_b[:, ep.IDX_ENEMY_LON] = own_lon0
    obs_b[:, ep.IDX_ENEMY_ALT_FT] = own_alt_ft0
    # A is kinematically stationary in this fixture's position track, but
    # its velocity *field* (as seen by B) is still given a nonzero,
    # distinct-from-a's-track value purely so no one of the 26 columns
    # happens to be 0 == 0 on both sides (point 1 above).
    obs_b[:, ep.IDX_ENEMY_VN] = 5.0
    obs_b[:, ep.IDX_ENEMY_VE] = -3.0
    obs_b[:, ep.IDX_ENEMY_VD] = 1.0

    _fill_decorative_own_fields(obs_a, base=1000.0)
    _fill_decorative_own_fields(obs_b, base=-2000.0)
    assert not np.any(obs_a[:, list(_DECORATIVE_OWN_IDX)] == obs_b[:, list(_DECORATIVE_OWN_IDX)])

    writer = CsvWriter(path)
    metrics = {k: 0.0 for k in ("distance_m", "ta_a_deg", "aa_a_deg", "ta_b_deg", "aa_b_deg", "df",
                                 "p_a", "p_b", "t_att_a_s", "t_att_b_s", "t_g_a_s", "t_g_b_s")}
    for i in range(n):
        metrics["distance_m"] = float(np.linalg.norm(
            geo.latlon_alt_to_ned_m(obs_a[i, ep.IDX_ENEMY_LAT], obs_a[i, ep.IDX_ENEMY_LON],
                                     obs_a[i, ep.IDX_ENEMY_ALT_FT] * geo.FT2M, own_lat0, own_lon0)
        ))
        writer.write_tick(i + 1, i * dt, obs_a[i], obs_b[i], [0.0] * 4, [0.0] * 4, metrics)
    writer.close()
    return obs_a, obs_b


def test_extract_obs_matrix_matches_written_csv_exactly(tmp_path):
    n = 250
    dt = 1.0 / 60.0
    csv_path = tmp_path / "round_0.csv"
    obs_a, obs_b = _write_tiny_round_csv(csv_path, n, dt)

    df = ep.load_round_csv(csv_path)
    loaded_a = ep.extract_obs_matrix(df, "a")
    loaded_b = ep.extract_obs_matrix(df, "b")
    assert loaded_a.shape == (n, 26)
    np.testing.assert_allclose(loaded_a, obs_a, rtol=1e-8, atol=1e-6)
    np.testing.assert_allclose(loaded_b, obs_b, rtol=1e-8, atol=1e-6)

    merge_idx = ep.compute_merge_idx_metric(df)
    assert merge_idx is None or isinstance(merge_idx, (int, np.integer))

    dt_measured = ep.measure_dt_s(df["t"].to_numpy())
    assert abs(dt_measured - dt) < 1e-9


def test_update_receives_exact_per_tick_obs_values(tmp_path):
    """Drives ``evaluate_round`` with a ``RecordingPredictor`` over a real
    (CsvWriter-written, then reloaded) round, and checks every single
    delivered tick's obs against the known written value for THAT side --
    not just in aggregate (the matrix-level test above), but tick by tick,
    with an exact (not tolerance) comparison on the 14 decorative columns
    that distinguish side a from side b (point 1). This is the direct
    regression test for a side-a/side-b swap: before the fixture fix, both
    sides were all-zero on these columns and a swap was undetectable."""
    n = 120
    dt = 1.0 / 60.0
    csv_path = tmp_path / "round_0.csv"
    obs_a, obs_b = _write_tiny_round_csv(csv_path, n, dt)
    df = ep.load_round_csv(csv_path)
    t_s_full = df["t"].to_numpy(dtype=np.float64)

    decorative = list(_DECORATIVE_OWN_IDX)
    for side, expected in (("a", obs_a), ("b", obs_b)):
        obs = ep.extract_obs_matrix(df, side)
        cand, ref = RecordingPredictor(), RecordingPredictor()
        rng = np.random.default_rng(0)
        ep.evaluate_round(cand, ref, obs, t_s_full, dt, [1.0], 0.0, 0, rng, None)
        assert len(cand.seen_obs) == n
        for i in range(n):
            got = cand.seen_obs[i]
            want = expected[i]
            # decorative columns: exact (bit-for-bit) equality -- these are
            # "nice" few-significant-digit numbers chosen to round-trip
            # exactly through CsvWriter's ".10g" text format.
            np.testing.assert_array_equal(got[decorative], want[decorative])
            # whole vector: tolerance-based (lat/lon/alt/velocity columns
            # are transcendental-function outputs and lose precision in the
            # CSV's 10-significant-digit text format -- a property of the
            # production file format itself, not a test gap).
            np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-6)

    # sanity on the fixture itself: side a's and side b's decorative columns
    # must actually differ at every tick, otherwise the exact-equality
    # check above would pass vacuously even under a side-swap bug.
    assert not np.any(obs_a[:, decorative] == obs_b[:, decorative])


# ---------------------------------------------------------------------------
# 7. CLI end-to-end on a tiny synthetic run directory
# ---------------------------------------------------------------------------

def test_cli_end_to_end_on_tiny_synthetic_run(tmp_path):
    n = 250
    dt = 1.0 / 60.0
    run_dir = tmp_path / "runs" / "scenario_x"
    run_dir.mkdir(parents=True)
    _write_tiny_round_csv(run_dir / "round_0.csv", n, dt)
    _write_tiny_round_csv(run_dir / "round_1.csv", n, dt)

    out_dir = tmp_path / "out"
    cmd = [
        sys.executable, str(_PROJECT_ROOT / "tools" / "eval_predictor.py"),
        "--predictor", str(_PROJECT_ROOT / "tools" / "predictors" / "hold_last.py"),
        "--run", "test-run", str(run_dir.parent),
        "--side", "both",
        "--horizons", "0.5,1.0",
        "--out", str(out_dir),
    ]
    result = subprocess.run(cmd, cwd=str(_PROJECT_ROOT), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr

    for name in ("by_group.csv", "by_run.csv", "overall.csv", "report.md"):
        assert (out_dir / name).exists(), name

    overall = pd.read_csv(out_dir / "overall.csv")
    assert set(overall["horizon_s"]) == {0.5, 1.0}
    assert (overall["n"] > 0).all()
    # hold-last vs hold-last: candidate == reference exactly, improvement ~ 0%
    assert np.allclose(overall["cand_median_total_m"], overall["ref_median_total_m"], atol=1e-6)
