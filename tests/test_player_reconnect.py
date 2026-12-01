"""Mid-round reconnect test (2026-10-04 task): the 2026-09-30 LINE reply from
the organizers (docs/line-questions.md 3rd 2026-09-30 item) says a player-side
disconnect does not pause the round -- "參賽端斷線時比賽不暫停，可在該回合結束
前自行重連、接續比賽，不得要求暫停或重賽". This scenario (player_bfm.py's
process dying mid-round, e.g. a crash, and being restarted while the host
keeps sending OBS for the same round) had never been exercised before this
file: every existing test either runs the player for its whole --duration
uninterrupted (test_player_client.py A1/A3/A4), or kills it once and checks
only that *data survived the kill* without ever restarting a second process
against the same still-running mock_host.py (test_kill_flushes_...).

What this actually exercises in player/player_bfm.py:
- PlayerClient.__init__ socket bind with SO_REUSEADDR (:260-270) -- can a
  brand new process rebind the same --recv-port immediately after the old
  process was hard-killed?
- _maybe_start_new_round (:340-356) -- a fresh process always starts with
  self.connected=False, so its very first received OBS packet unconditionally
  looks like "round boundary" to it, regardless of how far into the host's
  real round that packet actually is. This restarts round_idx/player_state/
  packet_count from 0 and re-arms the start gate using *that* packet's own
  lat/lon as the new gate_init -- not the host's true round-start lat/lon.
- The start gate (:529-547) then needs the very next packet's lat/lon to
  differ from that just-recorded gate_init for it to open. tools/mock_host.py's
  default trajectory (no --hold-init-s) has own_lat strictly monotonic in t
  (build_obs: own_lat = 25.330959 + 0.0000005 * t), so this is expected to
  hold even when "t" at reconnect time is some arbitrary mid-round value, not
  near zero.
- player_state 0->1->2 handshake (_update_player_state, :358-363) also
  restarts from scratch and needs >60 fresh packets (~1s at 60Hz) post-
  reconnect to reach state 2 again.

test_restart_under_a_strict_q26_host (2026-10-08) runs the same restart
against tools/mock_host.py --strict-player-state, once as a normal restart
and once with player_bfm.py --resume, and compares how many of the
restarted player's CMDs the strict host ignores.

Only a Popen this test itself started is ever killed (via .kill(), i.e.
TerminateProcess -- never taskkill by name/pattern, see
docs/udp-selftest.md known pitfall #3); the PID killed is logged via
print() so it shows up in pytest -s output / the task report.

Same subprocess/UDP harness style as tests/test_player_client.py and
tests/test_start_gate.py (own small helper copies here, not shared, to keep
this file self-contained, matching test_start_gate.py's own stated
convention).
"""
from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

_SUMMARY_RE = re.compile(r"\[SUMMARY\]\s*([\w \-()]+?)\s*:\s*(.+)$")
_RX_LINE_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})\s+\[HOST\]\[RX #(\d+)\]")

# Scenario timing: single mock_host round long enough that killing player1
# partway through and restarting it still leaves a solid margin of real
# traffic afterward for player2 to prove it reconnected (see module
# docstring). Values chosen the same scale as test_player_client.py's own
# kill test (run_seconds=6.0 there).
HOST_DURATION_S = 18.0
KILL_AFTER_S = 6.0          # player1 is killed this far into the host's round
RECONNECT_DELAY_S = 1.5     # simulated human/script reaction time before restart
PLAYER2_DURATION_S = 14.0   # >= remaining host traffic (~18-6-1.5=10.5s) + margin


def _parse_summary(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        m = _SUMMARY_RE.search(line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _rx_timestamps_after(host_out: str, after_dt: datetime) -> List[int]:
    """RX-line sequence numbers (#N, cumulative across the whole host
    process) whose log timestamp is at/after ``after_dt`` (1s buffer for the
    log's second-resolution timestamp vs. datetime.now() rounding)."""
    today = after_dt.date()
    cutoff = after_dt - timedelta(seconds=1)
    out: List[int] = []
    for line in host_out.splitlines():
        m = _RX_LINE_RE.match(line)
        if not m:
            continue
        ts = datetime.combine(today, datetime.strptime(m.group(1), "%H:%M:%S").time())
        if ts >= cutoff:
            out.append(int(m.group(2)))
    return out


def _kill(proc: Optional[subprocess.Popen]) -> None:
    """Force-stop exactly this one Popen's PID -- never by name/pattern (this
    machine runs other, unrelated python eval processes concurrently)."""
    if proc is not None and proc.poll() is None:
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
    raise TimeoutError(
        f"player_bfm.py did not report [BOOT] within {timeout_s}s (log_dir={log_dir}) "
        "-- if this fires for the *second* (reconnected) player, the recv-port bind "
        "after a hard kill is the suspect (no [BOOT] line is ever written if "
        "PlayerClient.__init__'s socket.bind() raises -- see player_bfm.py:269)"
    )


def _start_player(log_dir: Path, duration: float, extra_args=None) -> subprocess.Popen:
    args = [
        str(VENV_PYTHON), "-u", "-m", "player",
        "--agent", "bfm_v0", "--duration", str(duration), "--log-dir", str(log_dir),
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


pytestmark = pytest.mark.skipif(not VENV_PYTHON.exists(), reason=".venv python not found")


@dataclass
class _ReconnectResult:
    log_dir2: Path
    host_proc: subprocess.Popen
    host_out: str
    player2_proc: subprocess.Popen
    player2_out: str
    t_player2_ready: datetime


def _run_reconnect_scenario(tmp_path: Path, host_extra=(), player2_extra=()) -> _ReconnectResult:
    """``host_extra``/``player2_extra``: extra mock_host.py / restarted-player
    arguments (test_restart_under_a_strict_q26_host)."""
    log_dir1 = tmp_path / "player1_logs"
    log_dir2 = tmp_path / "player2_logs"
    log_dir1.mkdir()
    log_dir2.mkdir()

    player1: Optional[subprocess.Popen] = None
    player2: Optional[subprocess.Popen] = None
    host_proc: Optional[subprocess.Popen] = None
    try:
        # Step 1 (official SOP order): Player1 up first, reach a real round
        # (state 2, sending CMD) before anything kills it.
        player1 = _start_player(log_dir1, duration=30)
        _wait_for_player_boot(log_dir1)

        host_proc = _start_mock_host(["--duration", str(HOST_DURATION_S)] + list(host_extra))

        time.sleep(KILL_AFTER_S)
        assert player1.poll() is None, "player1 exited on its own before the kill -- test setup is broken"
        print(f"[TEST] hard-killing player1 PID {player1.pid} (this test's own subprocess) via .kill()")
        player1.kill()  # TerminateProcess -- simulates a crash, not a clean stop
        player1.wait(timeout=10)

        time.sleep(RECONNECT_DELAY_S)

        # Step 2: restart on the SAME recv-port while mock_host.py is still
        # mid-round and never stopped sending OBS.
        player2 = _start_player(log_dir2, duration=PLAYER2_DURATION_S, extra_args=list(player2_extra))
        _wait_for_player_boot(log_dir2)
        t_player2_ready = datetime.now()

        host_out, _ = host_proc.communicate(timeout=40)
        player2_out, _ = player2.communicate(timeout=30)
    finally:
        _kill(player1)
        _kill(player2)
        _kill(host_proc)

    assert host_proc is not None and player2 is not None
    return _ReconnectResult(
        log_dir2=log_dir2,
        host_proc=host_proc,
        host_out=host_out,
        player2_proc=player2,
        player2_out=player2_out,
        t_player2_ready=t_player2_ready,
    )


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_player_survives_hard_kill_and_reconnects_mid_round(tmp_path, attempt):
    """Hard-kill player_bfm.py partway through a single mock_host.py round,
    wait briefly (simulated human/script reaction), restart it on the same
    --recv-port, and check it: (1) rebinds successfully, (2) re-reaches
    player_state==2, (3) the start gate re-arms AND opens mid-round (not just
    re-arms and stays stuck), (4) mock_host.py keeps receiving CMD packets
    well after the restart. Parametrized x3 per the task's "connect 3 times
    stably" requirement."""
    result = _run_reconnect_scenario(tmp_path)

    assert result.host_proc.returncode == 0, result.host_out
    assert result.player2_proc.returncode == 0, result.player2_out

    log_path2 = _find_one(result.log_dir2, "player_bfm_*.log")
    log_text2 = log_path2.read_text(encoding="utf-8")
    summary2 = _parse_summary(log_text2)

    # (1) bind succeeded: implied by _wait_for_player_boot not raising above,
    # plus a clean [SUMMARY]/returncode==0 confirms the *whole* run (not just
    # startup) went through player's own normal shutdown, not a crash.
    assert summary2.get("bad-size OBS") == "0", result.player2_out
    assert summary2.get("unpack errors") == "0", result.player2_out

    # (2) handshake re-reaches state 2 after reconnect.
    assert summary2.get("last player_state") == "2.0", (
        "reconnected player never re-reached player_state==2 -- handshake stuck "
        f"after restart\n{result.player2_out}"
    )
    assert int(summary2.get("CMD sent", "0")) > 0, result.player2_out

    # (3) start gate: re-arms (closed) then actually opens mid-round, not
    # just stuck at closed forever.
    assert "[ROUND] starting round 1" in log_text2, log_text2
    assert "[GATE] round 1 closed:" in log_text2, (
        "reconnect did not re-arm the start gate (no '[GATE] round 1 closed:' line) "
        f"-- see player_bfm.py _maybe_start_new_round/_handle_obs_packet\n{log_text2}"
    )
    opened_lines = [ln for ln in log_text2.splitlines() if "[GATE] round 1 opened at tick=" in ln]
    assert len(opened_lines) == 1, (
        "start gate never opened after a mid-round reconnect (player would be stuck "
        "sending only the safe/neutral action for the rest of the round) -- this is "
        f"exactly the scenario the task flagged as previously untested\n{log_text2}"
    )
    reset_lines = [ln for ln in log_text2.splitlines() if "reset: lat=" in ln]
    assert len(reset_lines) == 1, reset_lines

    # (4) mock_host.py keeps receiving CMD well after the reconnect point
    # (player1 is confirmed dead by then -- .wait() was called before
    # t_player2_ready -- so any RX line timestamped at/after it can only be
    # from player2).
    host_summary = _parse_summary(result.host_out)
    assert int(host_summary.get("OBS sent", "0")) >= 50, result.host_out

    rx_after = _rx_timestamps_after(result.host_out, result.t_player2_ready)
    assert len(rx_after) >= 3, (
        "mock_host.py did not keep receiving CMD packets well after the reconnect "
        f"(found {len(rx_after)} RX log lines timestamped at/after reconnect-ready "
        f"{result.t_player2_ready.time()})\n{result.host_out}"
    )


@pytest.mark.parametrize("resume", [False, True], ids=["normal-restart", "resume"])
def test_restart_under_a_strict_q26_host(tmp_path, resume):
    """Same hard kill and restart, against mock_host.py --strict-player-state
    (the organizer's Q26 text: after START only player_state 2 is applied;
    the 10/08 HOST itself applies every state, docs/host-parity-runtime-
    2026-10-08.md §4). Player1 finishes its handshake inside the 2.5 s hold,
    like a normal start. A normal restart then spends about 1 s at state 1,
    about 60 CMDs the strict host ignores; ``--resume`` (organizer Q28) sends
    2 from its first CMD, so none are ignored."""
    result = _run_reconnect_scenario(
        tmp_path,
        host_extra=["--strict-player-state", "--hold-init-s", "2.5"],
        player2_extra=["--resume"] if resume else [],
    )
    assert result.host_proc.returncode == 0, result.host_out
    assert result.player2_proc.returncode == 0, result.player2_out
    host_summary = _parse_summary(result.host_out)
    assert host_summary["player-state mode"].startswith("strict"), result.host_out
    ignored_field = host_summary["CMD ignored after START"]
    ignored = int(ignored_field.split()[0])
    log_text2 = _find_one(result.log_dir2, "player_bfm_*.log").read_text(encoding="utf-8")
    if resume:
        assert ignored == 0, result.host_out
        assert "resume=on" in log_text2 and "[RESUME] round 1" in log_text2, log_text2
    else:
        assert ignored >= 50, result.host_out
        assert "2:" not in ignored_field.split("by state:", 1)[1], result.host_out
        assert "resume=off" in log_text2, log_text2
    assert "state=2" in host_summary["last applied CMD"], result.host_out
