"""tools/mock_host.py: which CMDs count as applied, by player_state
(docs/host-parity-runtime-2026-10-08.md §4, §8).

Default: as measured on the 10/08 HOST, every CMD is applied whatever its
player_state. --strict-player-state: the organizer's Q26 text -- after
START (the end of --hold-init-s) only player_state == 2 is applied and the
last applied CMD stays in effect. The mock does not fly; it only counts and
prints the counts in [SUMMARY].
"""
from __future__ import annotations

import importlib.util
import re
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
_SUMMARY_RE = re.compile(r"\[SUMMARY\]\s*([\w \-()]+?)\s*:\s*(.+)$")


def _load_mock():
    spec = importlib.util.spec_from_file_location("mock_host_state_under_test", PROJECT_ROOT / "tools" / "mock_host.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mock = _load_mock()


@pytest.mark.parametrize(
    "state, started, strict, applied",
    [
        (1.0, True, True, False),
        (0.0, True, True, False),
        (2.0, True, True, True),
        (1.0, False, True, True),  # before START the CMD only feeds the handshake
        (2.0, False, True, True),
        (1.0, False, False, True),
        (1.0, True, False, True),  # default: as measured on the 10/08 HOST
        (0.0, True, False, True),
    ],
)
def test_cmd_applied_truth_table(state, started, strict, applied):
    assert mock.cmd_applied(state, started, strict) is applied


def _cmd(roll: float, state: float) -> bytes:
    return struct.pack("<fffff10s", roll, 0.0, 0.0, 0.8, state, b"PLAYER_CMD")


def _run_recv_loop(strict: bool):
    """Feed recv_loop real UDP CMDs: states 0, 1, 2 before START, then
    1, 0, 2, 2, 1 after it (roll = sequence number, to tell them apart)."""
    stats = mock.Stats()
    stop_evt = threading.Event()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    th = threading.Thread(target=mock.recv_loop, args=(sock, stats, stop_evt, strict), daemon=True)
    th.start()

    def send_and_wait(packets, total):
        for p in packets:
            sender.sendto(p, sock.getsockname())
        deadline = time.monotonic() + 5.0
        while True:
            with stats.lock:
                if stats.recv >= total:
                    return
            assert time.monotonic() < deadline, "recv_loop did not see every CMD"
            time.sleep(0.01)

    try:
        send_and_wait([_cmd(1, 0.0), _cmd(2, 1.0), _cmd(3, 2.0)], 3)
        with stats.lock:
            stats.started = True
        send_and_wait([_cmd(4, 1.0), _cmd(5, 0.0), _cmd(6, 2.0), _cmd(7, 2.0), _cmd(8, 1.0)], 8)
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        sock.close()
        sender.close()
    return stats


def test_strict_mode_ignores_state_not_2_after_start_only():
    stats = _run_recv_loop(strict=True)
    assert stats.cmd_after_start == 5
    assert stats.ignored_after_start == 3
    assert stats.ignored_by_state == {0: 1, 1: 2}
    assert stats.applied_cmd[0] == 7.0  # the last state-2 CMD stays in effect


def test_default_mode_applies_every_state_like_the_10_08_host():
    stats = _run_recv_loop(strict=False)
    assert stats.cmd_after_start == 5
    assert stats.ignored_after_start == 0
    assert stats.ignored_by_state == {}
    assert stats.applied_cmd[0] == 8.0  # the last CMD, state 1


def _parse_summary(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = _SUMMARY_RE.search(line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _wait_for_player_boot(log_dir: Path, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for p in sorted(log_dir.glob("player_bfm_*.log")):
            if "[BOOT]" in p.read_text(encoding="utf-8", errors="replace"):
                return
        time.sleep(0.02)
    raise TimeoutError(f"player_bfm.py did not report [BOOT] within {timeout_s}s (log_dir={log_dir})")


@pytest.mark.skipif(not VENV_PYTHON.exists(), reason=".venv python not found")
def test_strict_mock_ignores_the_handshake_cmds_a_player_sends_after_start(tmp_path):
    """End to end through the command line: with --hold-init-s 0 the round
    STARTs at once, so the about one second of state-1 CMDs a normal player
    sends before its handshake reaches 2 is ignored, and nothing after it."""
    log_dir = tmp_path / "logs"
    player = subprocess.Popen(
        [str(VENV_PYTHON), "-u", "-m", "player", "--agent", "straight", "--duration", "6",
         "--log-dir", str(log_dir), "--stop-file", str(tmp_path / "STOP")],
        cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _wait_for_player_boot(log_dir)
        host = subprocess.run(
            [str(VENV_PYTHON), "-u", "tools/mock_host.py", "--duration", "3", "--strict-player-state"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=30,
        )
        player.communicate(timeout=30)
    finally:
        if player.poll() is None:
            player.kill()
            player.wait(timeout=10)

    summary = _parse_summary(host.stdout)
    assert host.returncode == 0, host.stdout
    assert summary["player-state mode"].startswith("strict"), host.stdout
    ignored_field = summary["CMD ignored after START"]
    ignored = int(ignored_field.split()[0])
    by_state = ignored_field.split("by state:", 1)[1]
    assert ignored >= 50, host.stdout
    assert "2:" not in by_state, host.stdout
    assert int(summary["CMD after START"]) > ignored, host.stdout
    assert "state=2" in summary["last applied CMD"], host.stdout
