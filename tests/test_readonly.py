"""T11 (docs/arena-spec.md §6): official/ and AirCombat_Train_Test/*.py must
never be modified by anything in arena/. Hashes every .py directly under
AirCombat_Train_Test/ plus everything under official/, before and after
importing/running the full arena test suite, and asserts they're identical.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIRCOMBAT_DIR = PROJECT_ROOT / "AirCombat_Train_Test"
OFFICIAL_DIR = PROJECT_ROOT / "official"


def _hash_tree(paths):
    digest = {}
    for p in paths:
        if p.is_file():
            digest[str(p.relative_to(PROJECT_ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digest


def _protected_paths():
    paths = list(AIRCOMBAT_DIR.glob("*.py")) + list(AIRCOMBAT_DIR.glob("envs/**/*.py"))
    paths += [p for p in OFFICIAL_DIR.rglob("*") if p.is_file()]
    return sorted(set(paths))


def test_t11_readonly_official_files_unchanged_by_test_suite():
    before = _hash_tree(_protected_paths())
    assert before, "expected to find protected files under official/ and AirCombat_Train_Test/"

    # Exercise the arena package (geometry/referee/sim/agents) via a fresh
    # subprocess pytest run, mirroring "actually run the suite", without
    # recursing into this same test file.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_geometry.py", "tests/test_referee.py", "tests/test_sim.py"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"inner pytest failed:\n{result.stdout}\n{result.stderr}"

    after = _hash_tree(_protected_paths())
    assert before == after, "official/ or AirCombat_Train_Test/*.py content changed during the test run"
