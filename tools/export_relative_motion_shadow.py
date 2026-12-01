"""Export the bfm_v1 relative-motion shadow diagnostics to sidecar files.

The controller never writes files: with ``BfmV1Config.relative_motion_shadow``
on, ``arena/agents/relative_motion.py`` only appends one record per tick to
the in-memory ``_state["rms_buffer"]`` of side A's ``_BfmV1Core``. This tool is
the only place those records leave memory. It runs normal rounds through
``arena.match.run_round`` (nothing under arena/ is changed, the arena per-tick
CSV keeps its exact format), then writes, per round ``i``:

  DIR/round_<i>.csv          arena CSV, written by run_round itself (unmodified)
  DIR/round_<i>.json         arena.logging.write_round_json, as run_match does
  DIR/shadow_round_<i>.csv   the sidecar: one row per shadow record, same order
                             as the buffer. Deliberately NOT named round_*.csv
                             because other tools glob that pattern.
and once
  DIR/shadow_summary.json    specs, seeds, per-round counts and alignment flags.

Join the sidecar with the arena CSV by tick: sidecar ``tick`` (1-based) is the
arena CSV row number (``tick`` column) and ``t_s`` equals its ``t`` column. The
shadow record of tick k is computed in the same act() call whose obs and
action make up arena CSV row k. The arena's own metric columns on that row are
evaluated after the simulation step, so ``distance_m`` of row k corresponds to
the sidecar ``range_m`` of tick k+1, not of tick k.

Round seeds replicate ``arena.match.run_match`` exactly
(``SeedSequence(seed).spawn(n)``, void re-roll attempt offset 100_000), so
round i here equals round i of ``run_match`` with the same seed and config
(agents are also reused across rounds, as run_match does).

Sidecar columns follow ``relative_motion.RECORD_KEYS``; each 3-vector is
flattened: NED vectors to ``<key>_n, _e, _d``, ``blended_direction_body`` to
``<key>_x, _y, _z``. Floats are written with ``repr`` (exact round trip), None
is an empty cell, ``shadow_ok`` is ``True``/``False``. A failure record (all
None except tick, t_s, shadow_ok, shadow_error) serialises the same way. A
failure caught only by the guard in ``_BfmV1Core.act()`` (an exception that
escapes ``shadow_step``) leaves just ``rms_ok`` / ``rms_error`` (reported in
shadow_summary.json) and no failure row in the sidecar.

Exit code: 0 when every round has rms_ok and records == arena CSV rows ==
rms_tick_count; 1 when the rounds ran but at least one of them fails that
check (files are still written); 2 when the export could not be carried out
(bad arguments or spec, a file or directory that cannot be read or created,
any unexpected error): the cause goes to stderr and output files may be
missing or incomplete.

Files are overwritten by name and nothing is ever deleted, so use a fresh
--out directory: leftovers of an earlier run with more rounds would stay next
to the new files (shadow_summary.json names the files of the current run).

Example:
  python tools/export_relative_motion_shadow.py --agent V1_BASE_0929b \
      --opponent host_p2 --rounds 3 --seed 0 --init-dist 6000 \
      --out runs/rms-export-2026-10-05
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_PROJECT_ROOT), str(_PROJECT_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import compare_agents  # noqa: E402  (tools/compare_agents.py: build_agent)
from arena.agent_spec import expand_named_spec, parse_agent_spec  # noqa: E402
from arena.agents.base import Agent  # noqa: E402
from arena.agents.bfm_v1 import _BfmV1Core  # noqa: E402
from arena.agents.relative_motion import RECORD_KEYS, STATE_KEYS  # noqa: E402
from arena.cli import build_config  # noqa: E402
from arena.logging import write_round_json  # noqa: E402
from arena.match import run_round  # noqa: E402

SHADOW_FIELD = "relative_motion_shadow"
VOID_ATTEMPT_OFFSET = 100_000  # arena/match.py run_match

_NED_SUFFIXES = ("_n", "_e", "_d")
_BODY_SUFFIXES = ("_x", "_y", "_z")


# --------------------------------------------------------------------------
# Spec handling
# --------------------------------------------------------------------------


def shadow_spec(spec: str) -> str:
    """Side-A spec with ``relative_motion_shadow=True`` appended, unless the
    spec (after named-preset expansion) already sets that field. Named
    presets are expanded first so the flag lands after the preset's own
    overrides and after any trailing overrides."""
    expanded = expand_named_spec(spec)
    _name, overrides = parse_agent_spec(expanded)
    if SHADOW_FIELD in overrides:
        return expanded
    if ":" not in expanded:
        sep = ":"
    elif expanded.endswith((":", ",")):
        sep = ""
    else:
        sep = ","
    return f"{expanded}{sep}{SHADOW_FIELD}=True"


# --------------------------------------------------------------------------
# Core resolution
# --------------------------------------------------------------------------


def resolve_core(agent: Agent) -> _BfmV1Core:
    """The bfm_v1 core of an agent: ``agent._core`` for a BfmV1Agent,
    ``agent._agent._core`` for an RLTrackingBfmV1Agent. ValueError for
    anything else (e.g. the straight agent, a bare SafetyWrapper)."""
    core = getattr(agent, "_core", None)
    if core is None:
        core = getattr(getattr(agent, "_agent", None), "_core", None)
    if core is None:
        raise ValueError(
            f"cannot find a bfm_v1 core in {type(agent).__name__}: the shadow export needs a "
            f"BfmV1Agent (agent._core) or an RLTrackingBfmV1Agent (agent._agent._core)"
        )
    if not isinstance(core, _BfmV1Core):
        raise ValueError(f"{type(agent).__name__}'s core is a {type(core).__name__}, expected _BfmV1Core")
    return core


def read_shadow_state(core: _BfmV1Core) -> Tuple[List[Dict[str, Any]], bool, Optional[str], int]:
    """(buffer, rms_ok, rms_error, rms_tick_count) of a core after a round.
    RuntimeError with a clear message when the rms_ keys are missing."""
    state = core._state
    missing = [k for k in STATE_KEYS if k not in state]
    if missing:
        raise RuntimeError(
            f"the core's _state has no {missing} -- the shadow was not active in the round "
            f"(BfmV1Config.relative_motion_shadow must be True when the agent is reset)"
        )
    return state["rms_buffer"], bool(state["rms_ok"]), state["rms_error"], int(state["rms_tick_count"])


# --------------------------------------------------------------------------
# Sidecar serialisation
# --------------------------------------------------------------------------


def _vector_suffixes(key: str) -> Optional[Tuple[str, str, str]]:
    if key.endswith("_body"):
        return _BODY_SUFFIXES
    if "_ned" in key:
        return _NED_SUFFIXES
    return None


def sidecar_columns() -> List[str]:
    """Flattened sidecar header, in RECORD_KEYS order."""
    cols: List[str] = []
    for key in RECORD_KEYS:
        suffixes = _vector_suffixes(key)
        if suffixes is None:
            cols.append(key)
        else:
            cols.extend(f"{key}{s}" for s in suffixes)
    return cols


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, str):
        return value
    raise TypeError(f"cannot serialise {type(value).__name__} value {value!r}")


def record_to_row(record: Dict[str, Any]) -> List[str]:
    """One buffer record -> flattened row of strings (see module docstring)."""
    row: List[str] = []
    for key in RECORD_KEYS:
        value = record.get(key)
        if _vector_suffixes(key) is None:
            row.append(_cell(value))
        elif value is None:
            row.extend(["", "", ""])
        else:
            if len(value) != 3:
                raise ValueError(f"{key} must be a 3-vector, got {value!r}")
            row.extend(_cell(v) for v in value)
    return row


def write_sidecar(path: Path, buffer: Sequence[Dict[str, Any]]) -> int:
    """Write one row per record, in buffer order. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(sidecar_columns())
        for record in buffer:
            writer.writerow(record_to_row(record))
    return len(buffer)


def count_csv_rows(path: Path) -> int:
    """Data rows (header excluded) of an arena round CSV."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        return sum(1 for _ in reader)


# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------


def round_seeds(seed: int, n_rounds: int) -> List[int]:
    """Base seed per round, identical to arena.match.run_match."""
    if n_rounds < 0:
        # numpy 1.26 does not reject a negative count: SeedSequence.spawn(-1) allocates without bound.
        raise ValueError(f"n_rounds must be >= 0, got {n_rounds}")
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_rounds)]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_relative_motion_shadow",
        description=(
            "Run rounds with the bfm_v1 relative-motion shadow diagnostics on (side A) and export "
            "the per-tick diagnostics to sidecar CSVs next to the unmodified arena round CSVs."
        ),
    )
    parser.add_argument(
        "--agent", required=True,
        help="side-A agent spec (bfm_v1 based: name, name:field=value,... or a named spec such as "
             "V1_BASE_0929b / rl_v1); relative_motion_shadow=True is appended unless the spec sets it",
    )
    parser.add_argument("--opponent", required=True, help="side-B agent spec, built unchanged")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="top-level seed, same derivation as run_match (default 0)")
    parser.add_argument("--out", type=str, required=True, help="output directory")
    # Same ArenaConfig passthrough flags as tools/compare_agents.py (arena.cli.build_config).
    parser.add_argument("--init-dist", type=float, default=None, help="initial distance, feet; omit to draw 3000/6000/9000 per round")
    parser.add_argument(
        "--geometry",
        choices=["head_on", "abeam_neutral", "diverging", "beam_passing", "tail_to_tail"],
        default=None,
    )
    parser.add_argument("--round-seconds", type=float, default=None)
    parser.add_argument("--score-preset", choices=["host_exe_0919", "announced_ref"], default=None)
    return parser


def _run_one_round(cfg, agent_a: Agent, agent_b: Agent, base_seed: int, out_dir: Path, i: int):
    """run_match's void re-roll loop for one round. Returns (result, seed used, attempts)."""
    result = None
    round_seed = base_seed
    attempts = 0
    for attempt in range(cfg.void_reround_max_attempts + 1):
        round_seed = base_seed + attempt * VOID_ATTEMPT_OFFSET
        attempts = attempt + 1
        result = run_round(cfg, agent_a, agent_b, seed=round_seed, csv_path=out_dir / f"round_{i}.csv")
        if result.reason != "void":
            break
    assert result is not None
    write_round_json(out_dir / f"round_{i}.json", result)
    return result, round_seed, attempts


def run_export(args: argparse.Namespace) -> Tuple[Dict[str, Any], bool]:
    """Run the rounds and write all files. Returns (summary dict, all_ok)."""
    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    cfg = build_config(args)
    out_dir = Path(args.out)

    agent_spec = shadow_spec(args.agent)
    agent_a = compare_agents.build_agent(agent_spec)
    agent_b = compare_agents.build_agent(args.opponent)
    core = resolve_core(agent_a)  # fail before any round is simulated
    if not core.cfg.relative_motion_shadow:
        raise ValueError(f"agent spec {agent_spec!r} leaves {SHADOW_FIELD} off; nothing to export")

    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = round_seeds(args.seed, args.rounds)
    rounds: List[Dict[str, Any]] = []
    for i in range(args.rounds):
        result, used_seed, attempts = _run_one_round(cfg, agent_a, agent_b, seeds[i], out_dir, i)
        core = resolve_core(agent_a)
        buffer, rms_ok, rms_error, tick_count = read_shadow_state(core)
        sidecar_path = out_dir / f"shadow_round_{i}.csv"
        n_records = write_sidecar(sidecar_path, buffer)
        n_rows = count_csv_rows(out_dir / f"round_{i}.csv")
        aligned = bool(rms_ok and n_records == n_rows == tick_count)
        rounds.append({
            "round": i,
            "round_seed_base": seeds[i],
            "round_seed": used_seed,
            "attempts": attempts,
            "winner": result.winner,
            "reason": result.reason,
            "records": n_records,
            "csv_rows": n_rows,
            "rms_ok": rms_ok,
            "rms_error": rms_error,
            "rms_tick_count": tick_count,
            "aligned": aligned,
            "arena_csv": f"round_{i}.csv",
            "sidecar_csv": sidecar_path.name,
        })
        print(
            f"[export_rms] round {i}: seed={used_seed} reason={result.reason} records={n_records} "
            f"csv_rows={n_rows} rms_tick_count={tick_count} rms_ok={rms_ok} aligned={aligned}"
            + (f" rms_error={rms_error!r}" if rms_error else "")
        )

    all_ok = all(r["aligned"] and r["rms_ok"] for r in rounds)
    summary = {
        "agent_spec_given": args.agent,
        "agent_spec": agent_spec,
        "opponent_spec": args.opponent,
        "seed": args.seed,
        "n_rounds": args.rounds,
        "round_seeds_base": seeds,
        "round_seeds_used": [r["round_seed"] for r in rounds],
        "sidecar_columns": sidecar_columns(),
        "rounds": rounds,
        "all_aligned": all_ok,
    }
    with open(out_dir / "shadow_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, all_ok


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        _summary, all_ok = run_export(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[export_rms] error: {exc}", file=sys.stderr)
        return 2
    except Exception:  # unexpected: keep the traceback, but exit 1 is reserved for shadow problems
        traceback.print_exc()
        return 2
    print(f"[export_rms] {'OK' if all_ok else 'PROBLEM'}: files in {args.out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
