"""Per-tick CSV, Tacview .acmi, and JSON round/batch summary writers."""
from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, TextIO, Tuple, Union

from .referee import RoundResult
from .sim import OBS_ICD_KEY_NAMES

_METRIC_KEYS = (
    "distance_m", "ta_a_deg", "aa_a_deg", "ta_b_deg", "aa_b_deg", "df",
    "p_a", "p_b", "t_att_a_s", "t_att_b_s", "t_g_a_s", "t_g_b_s",
)

PathLike = Union[str, "Path"]


class CsvWriter:
    """One row per tick: both sides' 26-field ICD obs, both actions, derived metrics."""

    def __init__(self, path: PathLike) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._f: TextIO = open(self._path, "w", newline="", encoding="utf-8")
        header = (
            ["tick", "t"]
            + [f"a_{k}" for k in OBS_ICD_KEY_NAMES]
            + [f"b_{k}" for k in OBS_ICD_KEY_NAMES]
            + ["a_aileron", "a_elevator", "a_rudder", "a_throttle"]
            + ["b_aileron", "b_elevator", "b_rudder", "b_throttle"]
            + list(_METRIC_KEYS)
            + ["mode_a", "mode_b"]
            + ["a_event", "b_event"]
        )
        self._writer = csv.writer(self._f)
        self._writer.writerow(header)

    def write_tick(
        self,
        tick: int,
        t: float,
        obs_a: Sequence[float],
        obs_b: Sequence[float],
        action_a: Sequence[float],
        action_b: Sequence[float],
        metrics: Dict[str, float],
        mode_a: str = "",
        mode_b: str = "",
        event_a: str = "",
        event_b: str = "",
    ) -> None:
        """``mode_a``/``mode_b`` (arena/match.py's per-tick agent diagnostics
        label, see its ``_tick_mode`` helper): appended as the last two
        columns so existing column order/indices never shift. Empty string
        for an agent that exposes neither ``.stats`` nor ``.mode`` (e.g.
        straight, official_sac).

        ``event_a``/``event_b`` (arena/match.py's ``_tick_event`` helper,
        docs/event-slicer.md): an opt-in free-text label any agent can
        expose via a plain ``self.event`` attribute (e.g. a reactive target
        agent marking the tick it decided to break). Appended after
        ``mode_a``/``mode_b`` for the same reason those were appended after
        everything else -- existing column order/indices never shift.
        Empty string for any agent that never sets ``.event``."""
        row = (
            [tick, f"{t:.6f}"]
            + [f"{v:.10g}" for v in obs_a]
            + [f"{v:.10g}" for v in obs_b]
            + [f"{v:.10g}" for v in action_a]
            + [f"{v:.10g}" for v in action_b]
            + [f"{metrics[k]:.10g}" for k in _METRIC_KEYS]
            + [mode_a, mode_b]
            + [event_a, event_b]
        )
        self._writer.writerow(row)

    def close(self) -> None:
        self._f.close()


class AcmiWriter:
    """Same on-disk layout as the official ``jsbsimEnv.py`` ``render()``:
    ``FileType``/``FileVersion`` header, then per-tick ``#time`` blocks with
    ``A0001``/``B0001`` ``T=`` records. Uses geocentric lat/lon for both
    fields; the official renderer mixes geodetic latitude with geocentric
    longitude (its own ``pose`` index 7 vs 1) — not reproduced here, see
    docs/arena-progress.md.
    """

    def __init__(self, path: PathLike) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self._path, "w", encoding="utf-8-sig")
        self._f.write("FileType=text/acmi/tacview\n")
        self._f.write("FileVersion=2.1\n")
        self._f.write("0,ReferenceTime=2020-04-01T00:00:00Z\n")

    def write_tick(
        self,
        t: float,
        pose_a: Tuple[float, float, float, float, float, float],
        pose_b: Tuple[float, float, float, float, float, float],
        events: Sequence[str] = (),
    ) -> None:
        """``events``: extra ACMI lines (see ``acmi_bookmark``/``acmi_destroyed``)
        written after both object records, inside this tick's ``#t`` frame."""
        lon_a, lat_a, alt_a, roll_a, pitch_a, yaw_a = pose_a
        lon_b, lat_b, alt_b, roll_b, pitch_b, yaw_b = pose_b
        self._f.write(f"#{t:.2f}\n")
        self._f.write(f"A0001,T={lon_a}|{lat_a}|{alt_a}|{roll_a}|{pitch_a}|{yaw_a},Name=F16,Color=Blue\n")
        self._f.write(f"B0001,T={lon_b}|{lat_b}|{alt_b}|{roll_b}|{pitch_b}|{yaw_b},Name=F16,Color=Red\n")
        for line in events:
            self._f.write(line + "\n")

    def close(self) -> None:
        self._f.close()


ACMI_OBJECT_ID = {"a": "A0001", "b": "B0001"}


def acmi_bookmark(side: str, text: str) -> str:
    """Tacview timeline bookmark attached to ``side``'s aircraft. ``text``
    must not contain commas (ACMI field separator)."""
    return f"0,Event=Bookmark|{ACMI_OBJECT_ID[side]}|{text}"


def acmi_destroyed(side: str) -> List[str]:
    """Mark ``side``'s aircraft destroyed and remove it from the scene."""
    obj = ACMI_OBJECT_ID[side]
    return [f"0,Event=Destroyed|{obj}|", f"-{obj}"]


class ConeEventTracker:
    """Turns each side's cumulative attack-envelope time (referee ``T_att``,
    i.e. ``Referee.attack_time_s`` / the CSV ``t_att_{a,b}_s`` column) into
    Tacview bookmarks: cone entry/exit and cumulative 1/2/3 s crossings.

    A tick counts as in-envelope when T_att grew on that tick, which is the
    referee's own accumulation rule, so no cone geometry is re-derived here.
    Milestones use the referee's ``kill_seconds - 1e-9`` tolerance.
    """

    def __init__(self, milestones_s: Sequence[float] = (1.0, 2.0, 3.0)) -> None:
        self._milestones = tuple(milestones_s)
        self._prev = {"a": 0.0, "b": 0.0}
        self._in = {"a": False, "b": False}

    def step(self, t_att: Dict[str, float]) -> List[str]:
        lines: List[str] = []
        for side in ("a", "b"):
            now = float(t_att[side])
            prev = self._prev[side]
            in_now = now > prev + 1e-12
            tag = side.upper()
            if in_now and not self._in[side]:
                lines.append(acmi_bookmark(side, f"{tag} cone in (T_att {prev:.2f}s)"))
            elif not in_now and self._in[side]:
                lines.append(acmi_bookmark(side, f"{tag} cone out (T_att {now:.2f}s)"))
            for m in self._milestones:
                if prev < m - 1e-9 <= now:
                    lines.append(acmi_bookmark(side, f"{tag} T_att {m:g}s"))
            self._prev[side] = now
            self._in[side] = in_now
        return lines


def round_result_to_dict(result: RoundResult) -> Dict[str, Any]:
    return dataclasses.asdict(result)


def write_round_json(path: PathLike, result: RoundResult) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(round_result_to_dict(result), f, ensure_ascii=False, indent=2)


def write_summary_json(path: PathLike, summary: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
