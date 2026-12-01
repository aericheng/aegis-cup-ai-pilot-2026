"""A negative round count is refused before ``SeedSequence.spawn`` is reached.

numpy 1.26 does not reject a negative count: ``SeedSequence(seed).spawn(-1)``
allocates without bound (the 2026-10-05 memory-exhaustion incident, see
TASK-STATE.md). Covered here: the three places that derive round seeds from a
caller's count -- ``arena.match.run_match``, ``tools/compare_agents.py``
``_round_seeds``, ``tools/audit_safety.py`` ``_round_seed`` -- and the three
command lines in front of them.

Every test installs a stand-in for ``np.random.SeedSequence`` that records each
``spawn()`` count and raises instead of passing a negative one on to numpy, so
a missing guard shows up as a failed assertion, never as an allocation.

The two tools are loaded via importlib.util (same technique as
tests/test_compare_agents.py) since tools/ is not a package.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from arena import cli as arena_cli
from arena.config import ArenaConfig
from arena.match import run_match

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, _PROJECT_ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


compare_agents = _load_tool("compare_agents")
audit_safety = _load_tool("audit_safety")


@pytest.fixture
def spawn_counts(monkeypatch):
    """Install the stand-in; the returned list collects every count passed to spawn()."""
    real_seed_sequence = np.random.SeedSequence
    counts = []

    class GuardedSeedSequence:
        """Records every spawn() count and never lets a negative one through to numpy."""

        def __init__(self, seed):
            self._real = real_seed_sequence(seed)

        def spawn(self, n):
            counts.append(n)
            if n < 0:
                raise AssertionError(f"SeedSequence.spawn({n}) was reached")
            return self._real.spawn(n)

    monkeypatch.setattr(np.random, "SeedSequence", GuardedSeedSequence)
    return counts


# --------------------------------------------------------------------------
# The three places that call SeedSequence(seed).spawn(n_rounds)
# --------------------------------------------------------------------------


def test_run_match_refuses_a_negative_count_without_reaching_numpy(spawn_counts):
    cfg = ArenaConfig(round_seconds=1.0)
    agent_a = arena_cli.build_agent("straight")
    agent_b = arena_cli.build_agent("straight")
    # A positive count first: unless the stand-in sees it, the negative calls below would not be safe to make.
    results, summary = run_match(cfg, agent_a, agent_b, n_rounds=1, seed=0)
    assert len(results) == 1 and summary.rounds == 1
    assert spawn_counts == [1]
    for seed in (0, None):
        with pytest.raises(ValueError, match="n_rounds must be >= 0"):
            run_match(cfg, agent_a, agent_b, n_rounds=-1, seed=seed)
    assert spawn_counts == [1]  # the negative count never reached spawn()
    results, summary = run_match(cfg, agent_a, agent_b, n_rounds=0, seed=0)
    assert results == [] and summary.rounds == 0  # zero rounds stays a valid, empty match
    assert spawn_counts == [1, 0]


@pytest.mark.parametrize("seed", [0, None])
@pytest.mark.parametrize("n_rounds", [-1, -5])
def test_compare_agents_round_seeds_refuses_a_negative_count(spawn_counts, seed, n_rounds):
    assert len(compare_agents._round_seeds(7, 3)) == 3
    assert spawn_counts == [3]  # the stand-in is what the tool calls
    with pytest.raises(ValueError, match="n_rounds must be >= 0"):
        compare_agents._round_seeds(seed, n_rounds)
    assert spawn_counts == [3]
    assert compare_agents._round_seeds(None, 2) == [None, None]


@pytest.mark.parametrize("n_rounds", [-1, -5])
def test_audit_safety_round_seed_refuses_a_negative_count(spawn_counts, n_rounds):
    assert isinstance(audit_safety._round_seed(0, 3, 1), int)
    assert spawn_counts == [3]  # the stand-in is what the tool calls
    with pytest.raises(ValueError, match="n_rounds must be >= 0"):
        audit_safety._round_seed(0, n_rounds, 0)
    assert spawn_counts == [3]


# --------------------------------------------------------------------------
# The three command lines: exit 2 before any agent is built or round is run
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rounds", ["0", "-1", "-5"])
def test_arena_cli_rejects_rounds_below_one(spawn_counts, tmp_path, capsys, rounds):
    out = tmp_path / "never"
    with pytest.raises(SystemExit) as excinfo:
        arena_cli.main(["--a", "straight", "--b", "straight", "--rounds", rounds, "--seed", "0", "--out", str(out)])
    assert excinfo.value.code == 2
    assert "--rounds must be >= 1" in capsys.readouterr().err
    assert not out.exists()
    assert spawn_counts == []


def test_arena_cli_still_runs_one_round(spawn_counts, tmp_path):
    out = tmp_path / "one"
    rc = arena_cli.main(
        ["--a", "straight", "--b", "straight", "--rounds", "1", "--seed", "0", "--round-seconds", "1", "--out", str(out)]
    )
    assert rc == 0
    assert (out / "summary.json").is_file()
    assert spawn_counts == [1]


@pytest.mark.parametrize("rounds", ["0", "-1", "-5"])
def test_compare_agents_cli_rejects_rounds_below_one(spawn_counts, tmp_path, capsys, rounds):
    out = tmp_path / "never"
    with pytest.raises(SystemExit) as excinfo:
        compare_agents.main(
            ["--x", "straight", "--y", "straight", "--opponent", "straight", "--rounds", rounds, "--out", str(out)]
        )
    assert excinfo.value.code == 2
    assert "--rounds must be >= 1" in capsys.readouterr().err
    assert not out.exists()
    assert spawn_counts == []


@pytest.mark.parametrize("n_rounds", ["0", "-1", "-5"])
def test_audit_safety_validate_rejects_n_rounds_below_one(spawn_counts, monkeypatch, tmp_path, capsys, n_rounds):
    out = tmp_path / "never"
    monkeypatch.setattr(sys, "argv", ["audit_safety.py", "validate", "--n-rounds", n_rounds, "--out", str(out)])
    with pytest.raises(SystemExit) as excinfo:
        audit_safety.main()
    assert excinfo.value.code == 2
    assert "--n-rounds must be >= 1" in capsys.readouterr().err
    assert not out.exists()
    assert spawn_counts == []
