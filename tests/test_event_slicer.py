# -*- coding: utf-8 -*-
"""Unit tests for tools/event_slicer.py (docs/event-slicer.md).

Covers: every built-in predicate's trigger timing on a synthetic CSV,
overshoot detection (an explicit overshoot case and an explicit non-overshoot
case), window truncation near round end, and the end-to-end event-column
pipeline (arena/match.py -> arena/logging.py CsvWriter -> a_event/b_event
columns), including SafetyWrapper pass-through.

``tools/`` has no ``__init__.py`` (same situation as tools/compare_agents.py
/ tools/eval_gate.py, see tests/test_bfm_v1.py's ``_load_eval_gate``), so the
module is loaded via ``importlib.util.spec_from_file_location`` -- it must
also be registered in ``sys.modules`` before ``exec_module`` runs, or
``@dataclass`` on ``EventWindowMetrics`` fails while resolving annotations
in CPython 3.10 (``_is_type`` looks up ``sys.modules[cls.__module__]``).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "tools" / "event_slicer.py"


def _load_event_slicer():
    spec = importlib.util.spec_from_file_location("event_slicer", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["event_slicer"] = module
    spec.loader.exec_module(module)
    return module


es = _load_event_slicer()

DT = 1.0 / 60.0


def _make_csv(
    path: Path,
    n: int,
    *,
    distance_m: Optional[List[float]] = None,
    ta_a_deg: Optional[List[float]] = None,
    ta_b_deg: Optional[List[float]] = None,
    aa_a_deg: Optional[List[float]] = None,
    aa_b_deg: Optional[List[float]] = None,
    mode_a: Optional[List[str]] = None,
    mode_b: Optional[List[str]] = None,
    a_event: Optional[List[str]] = None,
    b_event: Optional[List[str]] = None,
    a_own_alt_ft: Optional[List[float]] = None,
    a_own_g_acc: Optional[List[float]] = None,
    b_own_alt_ft: Optional[List[float]] = None,
    b_own_g_acc: Optional[List[float]] = None,
) -> Path:
    """Build a minimal synthetic round CSV with exactly the columns
    tools/event_slicer.py reads. Benign defaults (far apart, nose-on-nose,
    no mode/event, level flight) everywhere a test doesn't override a
    column, so each test only has to specify the column(s) it cares about."""
    tick = list(range(1, n + 1))
    t = [i * DT for i in tick]
    df = pd.DataFrame(
        {
            "tick": tick,
            "t": t,
            "distance_m": distance_m if distance_m is not None else [5000.0] * n,
            "ta_a_deg": ta_a_deg if ta_a_deg is not None else [90.0] * n,
            "ta_b_deg": ta_b_deg if ta_b_deg is not None else [90.0] * n,
            "aa_a_deg": aa_a_deg if aa_a_deg is not None else [90.0] * n,
            "aa_b_deg": aa_b_deg if aa_b_deg is not None else [90.0] * n,
            "mode_a": mode_a if mode_a is not None else [""] * n,
            "mode_b": mode_b if mode_b is not None else [""] * n,
            "a_event": a_event if a_event is not None else [""] * n,
            "b_event": b_event if b_event is not None else [""] * n,
            "a_own_alt_ft": a_own_alt_ft if a_own_alt_ft is not None else [10000.0] * n,
            "a_own_g_acc": a_own_g_acc if a_own_g_acc is not None else [1.0] * n,
            "b_own_alt_ft": b_own_alt_ft if b_own_alt_ft is not None else [10000.0] * n,
            "b_own_g_acc": b_own_g_acc if b_own_g_acc is not None else [1.0] * n,
        }
    )
    df.to_csv(path, index=False)
    return path


def _load(path: Path, side: str, event_spec: str) -> pd.DataFrame:
    return es.load_round_csv(path, side, event_spec)


CFG = es.ArenaConfig()  # cone_half_angle_deg=1.0, attack range 500-3000 ft


# --------------------------------------------------------------------------
# rising_edges / falling_edges primitives
# --------------------------------------------------------------------------


def test_rising_and_falling_edges_basic():
    mask = pd.Series([False, False, True, True, False, True])
    assert es.rising_edges(mask) == [2, 5]
    assert es.falling_edges(mask) == [4]


def test_rising_edge_at_index_zero_counts():
    mask = pd.Series([True, True, False])
    assert es.rising_edges(mask) == [0]


# --------------------------------------------------------------------------
# cone_entry / cone_exit
# --------------------------------------------------------------------------


def test_cone_entry_and_exit_timing(tmp_path):
    # attack_min/max_range_ft = 500/3000 ft -> 152.4/914.4 m. In-cone on
    # ticks 4-6 (1-indexed) = positional indices 3-5: TA within +/-1 deg and
    # distance inside the band; everywhere else well outside one condition.
    n = 10
    ta = [45.0] * n
    dist = [5000.0] * n
    for i in (3, 4, 5):
        ta[i] = 0.5
        dist[i] = 500.0
    path = _make_csv(tmp_path / "r.csv", n, ta_a_deg=ta, distance_m=dist)
    df = _load(path, "a", "cone_entry")

    entries = es.detect_events(df, "a", "cone_entry", CFG)
    exits = es.detect_events(df, "a", "cone_exit", CFG)
    assert entries == [3]
    assert exits == [6]


# --------------------------------------------------------------------------
# range_lt
# --------------------------------------------------------------------------


def test_range_lt_predicate_fires_on_first_crossing(tmp_path):
    n = 8
    dist = [2000.0, 1800.0, 1600.0, 1400.0, 1200.0, 1300.0, 900.0, 800.0]
    path = _make_csv(tmp_path / "r.csv", n, distance_m=dist)
    df = _load(path, "a", "range_lt:1500")

    idxs = es.detect_events(df, "a", "range_lt:1500", CFG)
    # distance crosses below 1500 at index 3 (1400 m); it rises back above
    # at index 5 (1300 -> wait 1300 is still <1500) -- construct precisely:
    # index0=2000 idx1=1800 idx2=1600 idx3=1400(<1500, first crossing)
    # idx4=1200 idx5=1300 idx6=900 idx7=800 all stay <1500 after idx3, so
    # only one rising edge expected.
    assert idxs == [3]


# --------------------------------------------------------------------------
# closure_gt & range_lt (compound predicate)
# --------------------------------------------------------------------------


def test_closure_gt_and_range_lt_compound(tmp_path):
    # distance_m chosen so closure_mps = (d[i-1]-d[i])/DT; want closure to
    # exceed 30 m/s only from index 2 onward, AND range_lt:1000 only holds
    # from index 3 onward -- so the AND should first become true at index 3.
    dist = [2000.0, 1999.0, 1998.0, 900.0, 800.0, 700.0]
    path = _make_csv(tmp_path / "r.csv", len(dist), distance_m=dist)
    df = _load(path, "a", "closure_gt:30&range_lt:1000")

    closure = df["closure_mps"].tolist()
    assert closure[3] > 30.0  # (1998-900)/DT is huge -- sanity check the fixture
    idxs = es.detect_events(df, "a", "closure_gt:30&range_lt:1000", CFG)
    assert idxs == [3]


# --------------------------------------------------------------------------
# ta_lt & range_lt
# --------------------------------------------------------------------------


def test_ta_lt_and_range_lt_compound(tmp_path):
    n = 6
    ta = [10.0, 10.0, 3.0, 3.0, 3.0, 3.0]
    dist = [2000.0, 2000.0, 2000.0, 1200.0, 1200.0, 1200.0]
    path = _make_csv(tmp_path / "r.csv", n, ta_a_deg=ta, distance_m=dist)
    df = _load(path, "a", "ta_lt:5&range_lt:1500")

    idxs = es.detect_events(df, "a", "ta_lt:5&range_lt:1500", CFG)
    # TA<5 holds from index 2; range<1500 holds from index 3 -> AND first
    # true at index 3.
    assert idxs == [3]


# --------------------------------------------------------------------------
# merge (first closest point of approach)
# --------------------------------------------------------------------------


def test_merge_detects_local_minimum_of_distance(tmp_path):
    dist = [3000.0, 2000.0, 1000.0, 200.0, 1500.0, 3000.0]
    path = _make_csv(tmp_path / "r.csv", len(dist), distance_m=dist)
    df = _load(path, "a", "merge")

    idxs = es.detect_events(df, "a", "merge", CFG)
    assert idxs == [3]  # index 3 (200 m) is the single local minimum


# --------------------------------------------------------------------------
# CSV event-column source (col / col=value)
# --------------------------------------------------------------------------


def test_csv_event_column_rising_edge_on_nonempty(tmp_path):
    ev = ["", "", "break_turn", "break_turn", "", "break_turn"]
    path = _make_csv(tmp_path / "r.csv", len(ev), b_event=ev)
    df = _load(path, "a", "b_event")

    idxs = es.detect_events(df, "a", "b_event", CFG)
    assert idxs == [2, 5]


def test_csv_event_column_equals_value(tmp_path):
    ev = ["", "idle", "break_turn", "idle", "break_turn"]
    path = _make_csv(tmp_path / "r.csv", len(ev), b_event=ev)
    df = _load(path, "a", "b_event=break_turn")

    idxs = es.detect_events(df, "a", "b_event=break_turn", CFG)
    assert idxs == [2, 4]


# --------------------------------------------------------------------------
# overshoot
# --------------------------------------------------------------------------


def test_overshoot_detected_when_aa_crosses_90_inside_1500m(tmp_path):
    n = 6
    aa = [60.0, 70.0, 80.0, 95.0, 100.0, 110.0]  # crosses 90 at index 3
    dist = [1000.0] * n  # well under 1500 m throughout
    path = _make_csv(tmp_path / "r.csv", n, aa_a_deg=aa, distance_m=dist)
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(df, "a", 0, 5.0, CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry")
    assert m.overshoot is True
    assert m.overshoot_time_s == pytest.approx(3 * DT, abs=1e-9)


def test_overshoot_not_detected_when_crossing_happens_beyond_1500m(tmp_path):
    n = 6
    aa = [60.0, 70.0, 80.0, 95.0, 100.0, 110.0]  # same crossing at index 3
    dist = [2000.0] * n  # outside the 1500 m overshoot range throughout
    path = _make_csv(tmp_path / "r.csv", n, aa_a_deg=aa, distance_m=dist)
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(df, "a", 0, 5.0, CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry")
    assert m.overshoot is False
    assert math.isnan(m.overshoot_time_s)


def test_overshoot_not_detected_without_an_upward_crossing(tmp_path):
    """AA already >=90 the whole time (no transition from <90) must not
    count, even though distance is inside the overshoot range -- overshoot
    is specifically about *flying past* the 3-9 line, not merely being
    ahead of it."""
    n = 5
    aa = [95.0, 96.0, 97.0, 95.0, 96.0]
    dist = [1000.0] * n
    path = _make_csv(tmp_path / "r.csv", n, aa_a_deg=aa, distance_m=dist)
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(df, "a", 0, 5.0, CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry")
    assert m.overshoot is False


# --------------------------------------------------------------------------
# window truncation near round end
# --------------------------------------------------------------------------


def test_window_truncated_when_event_near_round_end(tmp_path):
    n = 10  # round is only 10 ticks ~= 0.167 s long
    path = _make_csv(tmp_path / "r.csv", n)
    df = _load(path, "a", "cone_entry")

    event_index = n - 3  # 2 ticks remain after the event
    m = es.compute_window_metrics(
        df, "a", event_index, window_s=5.0, cfg=CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry"
    )
    assert m.window_truncated is True
    assert m.window_actual_s == pytest.approx(2 * DT, abs=1e-9)
    assert m.window_actual_s < 5.0


def test_window_not_truncated_when_round_has_enough_ticks_left(tmp_path):
    n = 600  # 10 s round
    path = _make_csv(tmp_path / "r.csv", n)
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(
        df, "a", 10, window_s=3.0, cfg=CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry"
    )
    assert m.window_truncated is False
    assert m.window_actual_s == pytest.approx(3.0, abs=DT + 1e-9)


# --------------------------------------------------------------------------
# mode-fraction metric
# --------------------------------------------------------------------------


def test_mode_fraction_counts_substring_matches(tmp_path):
    n = 4
    mode_a = ["coarse", "safety:ground", "coarse+alt_no_dive", "safety:g_limit"]
    path = _make_csv(tmp_path / "r.csv", n, mode_a=mode_a)
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(df, "a", 0, 5.0, CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry")
    assert m.mode_ground_frac == pytest.approx(0.25)
    assert m.mode_alt_no_dive_frac == pytest.approx(0.25)
    assert m.mode_g_limit_frac == pytest.approx(0.25)
    assert m.mode_speed_floor_frac == pytest.approx(0.0)


# --------------------------------------------------------------------------
# countered (opponent enters their own attack cone on us)
# --------------------------------------------------------------------------


def test_countered_true_when_opponent_gets_us_in_their_cone(tmp_path):
    n = 5
    ta_b = [45.0, 45.0, 0.3, 45.0, 45.0]
    dist = [5000.0, 5000.0, 500.0, 5000.0, 5000.0]
    path = _make_csv(tmp_path / "r.csv", n, ta_b_deg=ta_b, distance_m=dist)
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(df, "a", 0, 5.0, CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry")
    assert m.countered is True
    assert m.countered_time_s == pytest.approx(2 * DT, abs=1e-9)


def test_countered_false_when_opponent_never_gets_a_shot(tmp_path):
    n = 5
    path = _make_csv(tmp_path / "r.csv", n)  # ta_b_deg stays at the 90 deg default
    df = _load(path, "a", "cone_entry")

    m = es.compute_window_metrics(df, "a", 0, 5.0, CFG, run="r", opponent="o", round_idx=0, event_source="cone_entry")
    assert m.countered is False
    assert math.isnan(m.countered_time_s)


# --------------------------------------------------------------------------
# run/opponent/round discovery
# --------------------------------------------------------------------------


def test_iter_round_csvs_infers_run_opponent_round(tmp_path):
    run_dir = tmp_path / "candidate"
    (run_dir / "opp_3000ft").mkdir(parents=True)
    (run_dir / "opp_6000ft").mkdir(parents=True)
    _make_csv(run_dir / "opp_3000ft" / "round_0.csv", 3)
    _make_csv(run_dir / "opp_3000ft" / "round_1.csv", 3)
    _make_csv(run_dir / "opp_6000ft" / "round_0.csv", 3)

    found = es.iter_round_csvs([str(run_dir)])
    found_sorted = sorted(found, key=lambda x: (x[1], x[2]))
    assert [(opp, r) for _run, opp, r, _p in found_sorted] == [
        ("opp_3000ft", 0),
        ("opp_3000ft", 1),
        ("opp_6000ft", 0),
    ]
    assert all(run == str(run_dir) for run, _o, _r, _p in found)


def test_build_event_table_end_to_end(tmp_path):
    run_dir = tmp_path / "candidate" / "opp_3000ft"
    run_dir.mkdir(parents=True)
    n = 10
    ta = [45.0] * n
    dist = [5000.0] * n
    for i in (3, 4):
        ta[i] = 0.5
        dist[i] = 500.0
    _make_csv(run_dir / "round_0.csv", n, ta_a_deg=ta, distance_m=dist)

    table = es.build_event_table([str(tmp_path / "candidate")], "a", "cone_entry", [3.0, 5.0], CFG)
    assert set(table["window_s"]) == {3.0, 5.0}
    assert len(table) == 2  # one event x two windows
    assert (table["opponent"] == "opp_3000ft").all()
    assert (table["round"] == 0).all()


# --------------------------------------------------------------------------
# event-column pipeline: arena/match.py -> CsvWriter -> a_event/b_event,
# including SafetyWrapper pass-through (reaches .inner.event).
# --------------------------------------------------------------------------


def test_event_attribute_pipeline_reaches_csv_and_passes_through_safety_wrapper(tmp_path):
    from arena.agents.base import Agent, InitInfo
    from arena.agents.safety import SafetyConfig, SafetyWrapper
    from arena.agents.straight import StraightAgent
    from arena.config import ArenaConfig as RealArenaConfig
    from arena.match import run_round

    class _EventAgent(Agent):
        """Sets ``self.event`` to a fixed label on tick 3 only (1-indexed,
        matching the CSV's own ``tick`` column), else ``None``."""

        def __init__(self) -> None:
            self.event: Optional[str] = None
            self._tick = 0

        def reset(self, side: int, init: InitInfo) -> None:
            self.event = None
            self._tick = 0

        def act(self, obs: np.ndarray) -> np.ndarray:
            self._tick += 1
            self.event = "break_turn" if self._tick == 3 else None
            return np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float64)

    cfg = RealArenaConfig(round_seconds=1.0, init_dist_ft=3000.0)

    # Bare agent, no wrapper.
    csv_bare = tmp_path / "bare.csv"
    run_round(cfg, StraightAgent(), _EventAgent(), seed=0, csv_path=csv_bare)
    df_bare = pd.read_csv(csv_bare, usecols=["tick", "a_event", "b_event"], keep_default_na=False)
    assert df_bare.loc[df_bare["tick"] == 3, "b_event"].iloc[0] == "break_turn"
    assert (df_bare.loc[df_bare["tick"] != 3, "b_event"] == "").all()
    assert (df_bare["a_event"] == "").all()  # StraightAgent never sets .event

    # Same agent wrapped in SafetyWrapper -- event must still reach the CSV
    # by reaching through SafetyWrapper's `.inner` (it does not forward
    # `.event` itself, same as it never forwards `.mode`).
    csv_wrapped = tmp_path / "wrapped.csv"
    wrapped = SafetyWrapper(_EventAgent(), SafetyConfig())
    run_round(cfg, StraightAgent(), wrapped, seed=0, csv_path=csv_wrapped)
    df_wrapped = pd.read_csv(csv_wrapped, usecols=["tick", "b_event"], keep_default_na=False)
    assert df_wrapped.loc[df_wrapped["tick"] == 3, "b_event"].iloc[0] == "break_turn"
    assert (df_wrapped.loc[df_wrapped["tick"] != 3, "b_event"] == "").all()


def test_first_merge_matches_kill_funnel_and_offset_shifts_window():
    t = np.arange(0, 60, 1 / 60)
    # approach 6000 m -> 200 m at t=20 s, then open to 5000 m.
    d = np.where(t < 20, 6000 - 290 * t, 200 + 240 * (t - 20))
    df = pd.DataFrame({"t": t, "distance_m": d})
    idx = es.detect_events(df, "a", "first_merge", None)
    assert len(idx) == 1 and abs(t[idx[0]] - 20.0) < 0.6
    j = es.shift_event_index(t, idx[0], 10.0)
    assert abs(t[j] - t[idx[0]] - 10.0) < 1 / 60 + 1e-9
    assert es.shift_event_index(t, idx[0], 100.0) is None
    assert es.shift_event_index(t, idx[0], 0.0) == idx[0]
