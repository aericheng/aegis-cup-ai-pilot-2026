"""One-shot pre-/post-weight-swap regression gate.

``.venv/Scripts/python.exe tools/regress.py [--score-preset NAME] [--seed 0]
[--rounds 5]``

Runs, in order:

1. ``pytest -q tests/`` (includes ``tests/test_host_parity.py``) in a
   subprocess. A failure here aborts immediately (non-zero exit) before any
   simulated rounds run.
2. Two small batches via ``arena.match.run_match`` (not the ``arena.cli``
   argparse entrypoint, so an ``ArenaConfig(score_preset=...)`` added by
   ``tools/apply_official_weights.py`` works even though ``arena/cli.py``'s
   own ``--score-preset`` choices are not updated for it):
   ``bfm_v0`` vs ``straight`` and ``bfm_v0`` vs ``safe_official_sac``, same
   seed for both, under the given ``--score-preset``.

Output goes to ``runs/regress-<preset>-<YYYY-MM-DD>/<matchup>/`` (per-round
CSV/ACMI/JSON via the normal ``run_match(out_dir=...)`` path) plus a
``regress_summary.txt`` at the run root with the printed table.

Regression gate (non-zero exit if violated, checked across both matchups):
crashes == 0, collisions == 0, max|G| seen <= 9.0.
"""
from __future__ import annotations

import argparse
import datetime
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arena.cli import build_agent  # noqa: E402  (path insert must run first)
from arena.config import ArenaConfig  # noqa: E402
from arena.match import run_match  # noqa: E402
from arena.paths import PROJECT_ROOT, VENV_PYTHON  # noqa: E402

G_LIMIT_GATE = 9.0
MATCHUPS: Tuple[Tuple[str, str], ...] = (("bfm_v0", "straight"), ("bfm_v0", "safe_official_sac"))


def _run_pytest() -> int:
    print("[regress] running pytest -q tests/ ...")
    proc = subprocess.run(
        [str(VENV_PYTHON), "-m", "pytest", "-q", "tests/"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print(f"[regress] pytest FAILED (exit {proc.returncode}) -- aborting before running any regression rounds")
    else:
        print("[regress] pytest OK")
    return proc.returncode


def _min_alt_ft(match_dir: Path, n_rounds: int) -> float:
    import pandas as pd  # local import: only needed for this stat

    min_ft = float("inf")
    for i in range(n_rounds):
        csv_path = match_dir / f"round_{i}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        for col in ("a_own_alt_ft", "b_own_alt_ft"):
            if col in df.columns and len(df):
                min_ft = min(min_ft, float(df[col].min()))
    return min_ft if min_ft != float("inf") else float("nan")


def _cone_any_rounds(results) -> int:
    """Rounds where side a spent any time in the cone (NOT the 3 s kill condition)."""
    return sum(1 for r in results if r.scores["a"].t_att_s > 0.0)


def _kill_rounds(results, kill_seconds: float) -> int:
    """Rounds where side a accumulated the full kill_seconds in the cone."""
    return sum(1 for r in results if r.scores["a"].t_att_s >= kill_seconds - 1e-9)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--score-preset", default=None, help="ArenaConfig score_preset name; omit to use ArenaConfig's current default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--skip-tests", action="store_true", help="skip the pytest gate (debugging only; still runs the battles + threshold gate)")
    args = p.parse_args(argv)

    if not args.skip_tests:
        rc = _run_pytest()
        if rc != 0:
            return rc
    else:
        print("[regress] --skip-tests: pytest gate skipped")

    cfg0 = ArenaConfig() if args.score_preset is None else ArenaConfig(score_preset=args.score_preset)
    preset_name = cfg0.score_preset
    print(f"[regress] score_preset={preset_name} w_time={cfg0.w_time} w_g={cfg0.w_g} w_pos={cfg0.w_pos} w_base={cfg0.w_base}")

    date_str = datetime.date.today().isoformat()
    run_root = PROJECT_ROOT / "runs" / f"regress-{preset_name}-{date_str}"
    run_root.mkdir(parents=True, exist_ok=True)

    rows = []
    gate_ok = True
    for name_a, name_b in MATCHUPS:
        cfg = ArenaConfig() if args.score_preset is None else ArenaConfig(score_preset=args.score_preset)
        agent_a = build_agent(name_a)
        agent_b = build_agent(name_b)
        match_dir = run_root / f"{name_a}_vs_{name_b}"
        print(f"[regress] running {name_a} vs {name_b}: rounds={args.rounds} seed={args.seed} -> {match_dir}")
        results, summary = run_match(cfg, agent_a, agent_b, n_rounds=args.rounds, seed=args.seed, out_dir=match_dir)

        cone = _cone_any_rounds(results)
        kills = _kill_rounds(results, cfg.kill_seconds)
        min_alt = _min_alt_ft(match_dir, args.rounds)
        crashes = summary.crashes
        collisions = summary.collisions
        max_g = summary.max_g_seen

        if crashes != 0 or collisions != 0:
            gate_ok = False
        if max_g > G_LIMIT_GATE:
            gate_ok = False

        rows.append(
            dict(
                matchup=f"{name_a} vs {name_b}",
                win_rate_a=summary.win_rate_a,
                win_rate_b=summary.win_rate_b,
                cone_any_rounds=cone,
                kill_rounds=kills,
                rounds=summary.rounds,
                max_g=max_g,
                min_alt_ft=min_alt,
                crashes=crashes,
                collisions=collisions,
            )
        )

    header = f"{'matchup':<28}{'win_a':>7}{'win_b':>7}{'cone_any':>10}{'kill':>8}{'max|G|':>9}{'min_alt_ft':>12}{'crash':>7}{'collide':>9}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row['matchup']:<28}{row['win_rate_a']:>7.2f}{row['win_rate_b']:>7.2f}"
            f"{row['cone_any_rounds']:>6d}/{row['rounds']:<3d}{row['kill_rounds']:>4d}/{row['rounds']:<3d}{row['max_g']:>9.2f}{row['min_alt_ft']:>12.1f}"
            f"{row['crashes']:>7d}{row['collisions']:>9d}"
        )
    table = "\n".join(lines)
    print()
    print(table)

    gate_line = (
        f"[regress] gate: crashes==0 and collisions==0 and max|G|<={G_LIMIT_GATE} -> "
        + ("PASS" if gate_ok else "FAIL")
    )
    print(gate_line)

    summary_path = run_root / "regress_summary.txt"
    summary_path.write_text(
        f"score_preset={preset_name} w_time={cfg0.w_time} w_g={cfg0.w_g} w_pos={cfg0.w_pos} w_base={cfg0.w_base}\n"
        f"seed={args.seed} rounds={args.rounds}\n\n{table}\n\n{gate_line}\n",
        encoding="utf-8",
    )
    print(f"[regress] summary written to {summary_path}")

    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
