"""Start-gate tests (announcement-0918.txt PAGE13 "六、參賽者注意事項" item 2):
player/player_bfm.py must not expose obs to its inner agent, or accumulate
any round-internal state (agent reset/act), until it has received lat/lon
that differs from the round's own init packet -- see player_bfm.py module
docstring "Start gate" bullet and docs/player-client.md.

Uses tools/mock_host.py's ``--hold-init-s`` to simulate the host's real
INIT behavior of holding position steady before the aircraft actually
starts moving (the mock's own default trajectory moves every tick from
t=0, so without ``--hold-init-s`` there is nothing to gate against).

Same subprocess/UDP harness style as tests/test_player_client.py (own
helper copies here, not shared, to keep this file self-contained); see
that file's ``_wait_for_player_boot`` docstring for why an event-based wait
replaces a fixed startup sleep.
"""
from __future__ import annotations

import csv
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

_SUMMARY_RE = re.compile(r"\[SUMMARY\]\s*([\w \-()]+?)\s*:\s*(.+)$")
# player/player_bfm.py SAFE_DEFAULT_ACTION as formatted by
# PlayerClient._log_tick's "{v:.6f}" CSV column formatting.
SAFE_DEFAULT_CSV = ("0.000000", "0.000000", "0.000000", "0.800000")


def _parse_summary(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        m = _SUMMARY_RE.search(line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        subprocess.run(["taskkill", "//PID", str(proc.pid), "//T", "//F"], capture_output=True)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def _find_one(log_dir: Path, pattern: str) -> Path:
    matches = sorted(log_dir.glob(pattern))
    assert matches, f"no file matching {pattern!r} written to {log_dir}"
    return matches[-1]


def _wait_for_player_boot(log_dir: Path, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        matches = sorted(log_dir.glob("player_bfm_*.log"))
        if matches:
            text = matches[-1].read_text(encoding="utf-8", errors="replace")
            if "[BOOT]" in text:
                return
        time.sleep(0.02)
    raise TimeoutError(f"player_bfm.py did not report [BOOT] within {timeout_s}s (log_dir={log_dir})")


def _start_player(log_dir: Path, duration: float, extra_args=None) -> subprocess.Popen:
    args = [
        str(VENV_PYTHON), "-u", "-m", "player",
        "--duration", str(duration), "--log-dir", str(log_dir),
        "--agent", "straight",  # cheap, deterministic, and its BASE_THROTTLE=0.5
        # differs from SAFE_DEFAULT_ACTION's throttle=0.8, so a non-safe-default
        # CSV row is solid evidence act() actually ran.
    ]
    if extra_args:
        args += extra_args
    return subprocess.Popen(
        args, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def _start_mock_host(extra_args) -> subprocess.Popen:
    args = [str(VENV_PYTHON), "-u", "tools/mock_host.py"] + extra_args
    return subprocess.Popen(
        args, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


pytestmark = pytest.mark.skipif(not VENV_PYTHON.exists(), reason=".venv python not found")


def test_gate_holds_neutral_until_position_changes(tmp_path):
    """Held-INIT period (mock_host --hold-init-s 1.5): every logged action
    during the hold is exactly the safe/hold default (agent never invoked,
    no round-internal state accumulated); once lat/lon starts moving the
    gate opens (exactly once) and the agent starts producing its own,
    different actions."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    player_proc = _start_player(log_dir, duration=6)
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "4", "--hold-init-s", "1.5"])
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=30)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out
    host_summary = _parse_summary(host_out)
    # Sanity check host actually sent meaningful traffic (mock_host.py is our
    # own lightweight test harness, not real-time scheduled, and can itself
    # be starved under machine load -- see test_player_client.py test_a1's
    # loss-ratio comment); a near-zero send count here means "environment
    # too starved to test anything", not a player_bfm.py bug.
    assert int(host_summary.get("OBS sent", "0")) >= 30, host_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    log_text = log_path.read_text(encoding="utf-8")
    summary = _parse_summary(log_text)
    assert summary["bad-size OBS"] == "0", player_out
    assert summary["unpack errors"] == "0", player_out

    assert "[GATE] round 1 closed:" in log_text, log_text
    opened_lines = [ln for ln in log_text.splitlines() if "[GATE] round 1 opened at tick=" in ln]
    assert len(opened_lines) == 1, f"expected exactly one gate-open line, got:\n{opened_lines}"
    m = re.search(r"tick=(\d+) t=([\d.]+)s", opened_lines[0])
    assert m, opened_lines[0]
    gate_open_tick = int(m.group(1))
    # The very first packet of a round can never open the gate (its lat/lon
    # IS the init snapshot by construction), so tick>=2 is a structural
    # guarantee, not a timing-sensitive one; the upper bound is a generous
    # multiple of the ~240 packets the whole 4s round can contain at 60Hz
    # (mock_host never bursts to catch up under load, only falls behind --
    # see tools/mock_host.py send_loop's resync comment), so this is not a
    # tight wall-clock race even under CPU load.
    assert 2 <= gate_open_tick <= 400, opened_lines[0]

    reset_lines = [ln for ln in log_text.splitlines() if "reset: lat=" in ln]
    assert len(reset_lines) == 1, reset_lines

    csv_path = _find_one(log_dir, "player_bfm_*.csv")
    rows = _read_csv_rows(csv_path)
    # Real OBS-driven rows only (round-relative packet_count order); hold-tick
    # rows (network/scheduling gaps) are interspersed and would break the
    # direct index<->tick correspondence used below.
    round1_obs_rows = [r for r in rows if r["round"] == "1" and r["hold"] == "0"]
    assert round1_obs_rows, "no round-1 OBS-driven rows logged"

    pre_gate = round1_obs_rows[: gate_open_tick - 1]
    assert pre_gate, "expected at least one pre-gate row"
    for r in pre_gate:
        action = (r["aileron"], r["elevator"], r["rudder"], r["throttle"])
        assert action == SAFE_DEFAULT_CSV, f"row before gate open was not the neutral/safe action: {r}"

    post_gate = round1_obs_rows[gate_open_tick - 1:]
    assert post_gate, "expected at least one post-gate row"
    assert any(
        (r["aileron"], r["elevator"], r["rudder"], r["throttle"]) != SAFE_DEFAULT_CSV
        for r in post_gate
    ), "expected at least one post-gate row where the agent's own action differs from the safe default"


def test_gate_disabled_flag_starts_immediately(tmp_path):
    """--no-start-gate: agent is reset/driven from the round's very first
    packet even while mock_host is still in its --hold-init-s period, and
    no [GATE] log lines appear at all."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    # --duration 4 (not a tighter 2s): under heavy machine load mock_host.py's
    # own send_loop can be starved enough that a too-short window ends up
    # with near-zero real traffic ever leaving the host (repro'd empirically
    # running the full test suite back to back, see test_player_client.py
    # test_a1's loss-ratio comment) -- more real wall-clock time gives the OS
    # scheduler more chances to actually run the host process at all.
    player_proc = _start_player(log_dir, duration=6, extra_args=["--no-start-gate"])
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "4", "--hold-init-s", "1.0"])
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=30)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out
    host_summary = _parse_summary(host_out)
    assert int(host_summary.get("OBS sent", "0")) >= 30, host_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    log_text = log_path.read_text(encoding="utf-8")
    assert "start-gate=off" in log_text, log_text
    assert "[GATE]" not in log_text, log_text
    reset_lines = [ln for ln in log_text.splitlines() if "reset: lat=" in ln]
    assert len(reset_lines) == 1, reset_lines

    csv_path = _find_one(log_dir, "player_bfm_*.csv")
    rows = _read_csv_rows(csv_path)
    round1_obs_rows = [r for r in rows if r["round"] == "1" and r["hold"] == "0"]
    assert round1_obs_rows, "no round-1 OBS-driven rows logged"
    first = round1_obs_rows[0]
    action = (first["aileron"], first["elevator"], first["rudder"], first["throttle"])
    # straight agent's BASE_THROTTLE=0.5 differs from the safe default's 0.8;
    # confirms act() ran on tick 1 itself, not a withheld safe default.
    assert action != SAFE_DEFAULT_CSV, first


def test_gate_resets_each_round(tmp_path):
    """STOP->INIT round boundary (mock_host --rounds 2): the gate re-arms
    every round -- two independent closed/opened pairs and two agent
    resets, each keyed off that round's own init lat/lon."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    player_proc = _start_player(log_dir, duration=14)
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(
            ["--rounds", "2", "--duration", "2.0", "--pause", "4.0", "--hold-init-s", "0.5"]
        )
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=30)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out
    host_summary = _parse_summary(host_out)
    assert int(host_summary.get("OBS sent", "0")) >= 30, host_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    log_text = log_path.read_text(encoding="utf-8")
    summary = _parse_summary(log_text)
    assert summary["rounds started"] == "2", player_out

    closed_lines = [ln for ln in log_text.splitlines() if "[GATE]" in ln and "closed:" in ln]
    opened_lines = [ln for ln in log_text.splitlines() if "[GATE]" in ln and "opened at tick=" in ln]
    reset_lines = [ln for ln in log_text.splitlines() if "reset: lat=" in ln]
    assert len(closed_lines) == 2, closed_lines
    assert len(opened_lines) == 2, opened_lines
    assert len(reset_lines) == 2, reset_lines
    assert "round 1" in closed_lines[0] and "round 2" in closed_lines[1], closed_lines
    assert "round 1" in opened_lines[0] and "round 2" in opened_lines[1], opened_lines
