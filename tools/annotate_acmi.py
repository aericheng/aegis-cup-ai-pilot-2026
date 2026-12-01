"""Add Tacview kill/cone events to an existing arena round .acmi, read-only.

Reads ``round_N.csv`` (per-tick ``t_att_a_s``/``t_att_b_s``, the referee's
cumulative attack-envelope time) and ``round_N.json`` (winner/reason) next to
``round_N.acmi`` and writes a new file (never overwrites the input) with the
same events ``arena/match.py`` now writes for new rounds:

  - bookmarks on each cone entry/exit and at cumulative T_att 1/2/3 s
    (``arena.logging.ConeEventTracker``);
  - on a kill, the loser marked ``Destroyed`` and removed on the last frame.

ACMI frame k (the k-th ``#t`` block) is CSV row k (tick k+1); the tool refuses
to run if the counts differ.

Usage:
  python tools/annotate_acmi.py --acmi runs/.../round_6.acmi [--out <path>]
  (default out: round_6.annotated.acmi next to the input)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena.logging import ConeEventTracker, acmi_destroyed  # noqa: E402


def annotate(acmi_path: Path, csv_path: Path, json_path: Path, out_path: Path) -> dict:
    if out_path.resolve() == acmi_path.resolve():
        raise ValueError("refusing to overwrite the input .acmi")
    with open(acmi_path, encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = json.load(open(json_path, encoding="utf-8"))

    frame_starts = [i for i, ln in enumerate(lines) if ln.startswith("#")]
    if len(frame_starts) != len(rows):
        raise ValueError(f"ACMI has {len(frame_starts)} frames but CSV has {len(rows)} rows")

    tracker = ConeEventTracker()
    events_per_frame: List[List[str]] = []
    for row in rows:
        events_per_frame.append(tracker.step({"a": float(row["t_att_a_s"]), "b": float(row["t_att_b_s"])}))
    destroyed = None
    if result.get("reason") == "kill" and result.get("winner") in ("a", "b"):
        destroyed = "b" if result["winner"] == "a" else "a"
        events_per_frame[-1] += acmi_destroyed(destroyed)

    out: List[str] = lines[: frame_starts[0]]
    bounds = frame_starts + [len(lines)]
    n_bookmarks = 0
    for k in range(len(frame_starts)):
        out.extend(lines[bounds[k]: bounds[k + 1]])
        out.extend(events_per_frame[k])
        n_bookmarks += sum("Event=Bookmark" in e for e in events_per_frame[k])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(out) + "\n")
    return {"frames": len(frame_starts), "bookmarks": n_bookmarks, "destroyed": destroyed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acmi", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    acmi = Path(args.acmi)
    out = Path(args.out) if args.out else acmi.with_name(acmi.stem + ".annotated.acmi")
    info = annotate(acmi, acmi.with_suffix(".csv"), acmi.with_suffix(".json"), out)
    print(f"wrote {out}  frames={info['frames']} bookmarks={info['bookmarks']} destroyed={info['destroyed']}")


if __name__ == "__main__":
    main()
