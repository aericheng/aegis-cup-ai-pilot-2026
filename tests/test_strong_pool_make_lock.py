"""Regression tests for runs/strong-pool-2026-10-25/make_lock.py (2026-10-26 CLI fix, RELOCK_NOTE.md).

The old CLI rewrote prereg_lock.sha256.txt on any call without a recognised flag, `--help` included; that happened twice. Every
non-write call must leave every file untouched (content and mtime). Calls run against a sandbox copy of the script, so a regression
cannot overwrite the real lock; one extra test runs the real `--verify` read-only.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REL_DIR = Path("runs/strong-pool-2026-10-25")
SCRIPT = ROOT / REL_DIR / "make_lock.py"


def snapshot(top):
    return {p.relative_to(top).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(top.rglob("*")) if p.is_file()}


@pytest.fixture()
def sandbox(tmp_path):
    d = tmp_path / REL_DIR
    (d / "smoke").mkdir(parents=True)
    shutil.copy2(SCRIPT, d / "make_lock.py")
    (d / "prereg_lock.sha256.txt").write_text("0" * 64 + "  runs/strong-pool-2026-10-25/make_lock.py\n", encoding="utf-8")
    (d / "smoke" / "code_lock_used.txt").write_text("0" * 64 + "  runs/strong-pool-2026-10-25/make_lock.py\n", encoding="utf-8")
    (d / "smoke" / "modules_dump.json").write_text('{"all": []}', encoding="utf-8")
    (tmp_path / "extra_target.txt").write_text("keep me\n", encoding="utf-8")
    return tmp_path


def run(top, *args):
    return subprocess.run([sys.executable, str(top / REL_DIR / "make_lock.py"), *args], cwd=str(top),
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("args, rc", [
    (["--help"], 0),
    (["-h"], 0),
    ([], 2),
    (["--bogus"], 2),
    (["--writ"], 2),                      # no prefix abbreviation of --write-*
    (["--code"], 2),                      # removed old write flags
    (["--extra", "extra_target.txt", "runs/strong-pool-2026-10-25/make_lock.py"], 2),
    (["--verify", "--write-code"], 2),    # modes are mutually exclusive
    (["positional"], 2),
])
def test_non_write_calls_touch_nothing(sandbox, args, rc):
    before = snapshot(sandbox)
    r = run(sandbox, *args)
    assert r.returncode == rc, (r.stdout, r.stderr)
    assert "writing" not in r.stdout and "wrote" not in r.stdout
    assert snapshot(sandbox) == before


def test_help_prints_usage(sandbox):
    r = run(sandbox, "--help")
    assert "usage: make_lock.py" in r.stdout and "--write-final" in r.stdout


@pytest.mark.parametrize("args", [["--verify"], ["--verify-extra", "runs/strong-pool-2026-10-25/prereg_lock.sha256.txt"], ["--check"]])
def test_read_only_modes_touch_nothing(sandbox, args):
    before = snapshot(sandbox)
    r = run(sandbox, *args)
    assert r.returncode in (0, 1), (r.stdout, r.stderr)        # the sandbox hashes are dummies: a MISMATCH / refusal is expected
    assert snapshot(sandbox) == before


@pytest.mark.parametrize("flag", ["--write-code", "--write-final"])
def test_refused_write_touches_nothing(sandbox, flag):
    # the sandbox lacks the CODE_FILES, so lines_for() refuses; the refusal must come before any write
    before = snapshot(sandbox)
    r = run(sandbox, flag)
    assert r.returncode != 0 and "missing:" in (r.stdout + r.stderr)
    assert snapshot(sandbox) == before


def test_write_extra_writes_only_out(sandbox):
    before = snapshot(sandbox)
    r = run(sandbox, "--write-extra", "extra_target.txt", "runs/strong-pool-2026-10-25/make_lock.py")
    assert r.returncode == 0, (r.stdout, r.stderr)
    after = snapshot(sandbox)
    changed = {k for k in after if after[k] != before.get(k)}
    assert changed == {"extra_target.txt"}
    assert after["extra_target.txt"][0].decode().endswith("  runs/strong-pool-2026-10-25/make_lock.py\n")


def test_real_verify_is_read_only():
    d = ROOT / REL_DIR
    targets = [d / "prereg_lock.sha256.txt", d / "smoke" / "code_lock_used.txt"]
    if not all(p.exists() for p in targets):
        pytest.skip("strong-pool lock files are untracked and absent in this checkout (e.g. a git worktree)")
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in targets]
    r = subprocess.run([sys.executable, str(SCRIPT), "--verify"], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in targets] == before
