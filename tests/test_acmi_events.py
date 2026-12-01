"""Tacview kill/cone events in arena .acmi output (arena/logging.py
ConeEventTracker/acmi_destroyed, arena/match.py, tools/annotate_acmi.py)."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

from arena.agents.bfm_v0 import BfmV0Agent
from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.logging import ConeEventTracker, acmi_bookmark, acmi_destroyed, write_round_json
from arena.match import run_round

_ROOT = Path(__file__).resolve().parents[1]


def _load_annotate():
    spec = importlib.util.spec_from_file_location("annotate_acmi", _ROOT / "tools" / "annotate_acmi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_event(line: str) -> bool:
    return line.startswith("0,Event=") or line.startswith("-")


def test_tracker_entry_exit_and_milestones():
    dt = 1.0 / 60.0
    tr = ConeEventTracker()
    # out 2 ticks, in 70 ticks (crosses 1 s), out 3 ticks, in 60 ticks (crosses 2 s)
    series = [0.0, 0.0] + [dt * k for k in range(1, 71)]
    series += [series[-1]] * 3
    base = series[-1]
    series += [base + dt * k for k in range(1, 61)]
    out = [tr.step({"a": v, "b": 0.0}) for v in series]
    flat = [(i, e) for i, evs in enumerate(out) for e in evs]
    texts = [e for _, e in flat]
    assert texts[0] == acmi_bookmark("a", "A cone in (T_att 0.00s)")
    assert flat[0][0] == 2
    assert any(e.endswith("|A T_att 1s") for e in texts)
    assert any(e.endswith("|A T_att 2s") for e in texts)
    assert not any("T_att 3s" in e for e in texts)
    # 1 s is crossed on the tick where T_att first reaches 60*dt (tick index 2+59)
    assert [i for i, e in flat if e.endswith("T_att 1s")] == [61]
    assert sum("cone out" in e for e in texts) == 1
    assert sum("cone in" in e for e in texts) == 2
    assert all("B0001" not in e for e in texts)


def test_destroyed_lines():
    assert acmi_destroyed("b") == ["0,Event=Destroyed|B0001|", "-B0001"]
    assert acmi_destroyed("a") == ["0,Event=Destroyed|A0001|", "-A0001"]


@pytest.fixture(scope="module")
def kill_round(tmp_path_factory):
    d = tmp_path_factory.mktemp("acmi")
    cfg = ArenaConfig(init_dist_ft=3000.0)
    paths = {k: d / f"round_0.{k}" for k in ("csv", "acmi", "json")}
    result = run_round(cfg, BfmV0Agent(), StraightAgent(), seed=0, csv_path=paths["csv"], acmi_path=paths["acmi"])
    write_round_json(paths["json"], result)
    if result.reason != "kill":
        pytest.skip(f"fixture round ended by {result.reason}, not kill")
    return result, paths


def test_live_round_destroyed_on_last_frame_and_bookmarks_match_referee(kill_round):
    result, paths = kill_round
    lines = paths["acmi"].read_text(encoding="utf-8-sig").splitlines()
    last_frame = max(i for i, ln in enumerate(lines) if ln.startswith("#"))
    loser = "B0001" if result.winner == "a" else "A0001"
    assert lines[-2:] == [f"0,Event=Destroyed|{loser}|", f"-{loser}"]
    assert all(not ln.startswith("0,Event=Destroyed") for ln in lines[:last_frame])
    assert float(lines[last_frame][1:]) == pytest.approx(result.t_kill_s, abs=0.006)

    # recompute cone entry frames straight from the referee's CSV T_att column
    rows = list(csv.DictReader(open(paths["csv"], newline="", encoding="utf-8")))
    frame_of = {}
    k = -1
    for ln in lines:
        if ln.startswith("#"):
            k += 1
        elif ln.startswith("0,Event=Bookmark|A0001|A cone in"):
            frame_of.setdefault("in", []).append(k)
    t_att = [0.0] + [float(r["t_att_a_s"]) for r in rows]
    in_env = [t_att[i + 1] > t_att[i] for i in range(len(rows))]
    expected_in = [i for i in range(len(rows)) if in_env[i] and (i == 0 or not in_env[i - 1])]
    assert frame_of["in"] == expected_in
    assert any(ln.endswith("|A T_att 3s") for ln in lines)


def test_annotate_tool_reproduces_live_events(kill_round, tmp_path):
    _, paths = kill_round
    live = paths["acmi"].read_text(encoding="utf-8-sig").splitlines()
    raw = tmp_path / "round_0.acmi"
    raw.write_text("\n".join(ln for ln in live if not _is_event(ln)) + "\n", encoding="utf-8-sig")
    for ext in ("csv", "json"):
        (tmp_path / f"round_0.{ext}").write_bytes(paths[ext].read_bytes())
    ann = _load_annotate()
    out = tmp_path / "round_0.annotated.acmi"
    ann.annotate(raw, tmp_path / "round_0.csv", tmp_path / "round_0.json", out)
    assert out.read_text(encoding="utf-8-sig").splitlines() == live
    with pytest.raises(ValueError):
        ann.annotate(raw, tmp_path / "round_0.csv", tmp_path / "round_0.json", raw)
