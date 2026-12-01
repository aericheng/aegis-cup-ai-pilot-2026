"""A1/A3/A4 (see task brief / docs/player-progress.md): player/player_bfm.py
end-to-end UDP client tests against tools/mock_host.py (our own test
harness). The official JSB_host_GUI_publish.exe requires human clicks and is
covered separately by docs/e2e-official-host.md, not by pytest.

Each test spawns two real subprocesses (player_bfm.py, mock_host.py) talking
over real UDP sockets on 127.0.0.1:8099/8199, mirroring the official SOP
order ("Step 1: start Player1 program" before the host starts sending).
Both processes are given a ``--duration`` so they exit on their own; the
``finally`` block still force-kills by PID (never anything found by name --
see docs/udp-selftest.md known-pitfall #3) in case a test fails before that.
"""
from __future__ import annotations

import csv
import importlib.util
import re
import signal
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

_SUMMARY_RE = re.compile(r"\[SUMMARY\]\s*([\w \-()]+?)\s*:\s*(.+)$")


def _load_read_raw_dump():
    """tools/read_raw_dump.py is a standalone script, not a package member
    (tools/ has no __init__.py -- see tests/test_compare_agents.py's own
    module docstring for why importlib.util is used here instead of
    ``import tools.read_raw_dump``)."""
    module_path = PROJECT_ROOT / "tools" / "read_raw_dump.py"
    spec = importlib.util.spec_from_file_location("read_raw_dump", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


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
    """Event-based replacement for a fixed startup sleep: block until
    player_bfm.py's own log shows its ``[BOOT]`` line, which is only written
    after ``PlayerClient.__init__`` has already bound the recv socket (see
    player/player_bfm.py ``PlayerClient.__init__`` then ``run()``). A fixed
    ``time.sleep(0.5)`` here races the player subprocess's own startup
    (interpreter + numpy import + socket bind); under CPU load that startup
    can exceed 0.5s, so the host's first OBS packets (or, worse, its whole
    first round) get sent to a socket nobody is listening on yet and are
    silently dropped -- this was the root cause of the flaky
    ``OBS recv``/``rounds started`` undercounts under load (see
    tests/test_player_client.py module docstring update / task report)."""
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
    args = [str(VENV_PYTHON), "-u", "-m", "player", "--agent", "bfm_v0", "--duration", str(duration), "--log-dir", str(log_dir)]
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


def test_a1_handshake_reaches_running_consistent_accounting_no_exceptions(tmp_path):
    """A1: 10s single round -- handshake reaches player_state==2 (running),
    send/recv accounting is internally consistent (every real obs produces
    exactly one non-hold CMD), 0 protocol exceptions."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    player_proc = _start_player(log_dir, duration=11)
    host_proc = None
    try:
        # Event-based, not a fixed sleep: block until the player's own log
        # shows its recv socket is bound (official SOP order: "Step 1: start
        # Player1 program" before the host starts sending) -- see
        # _wait_for_player_boot docstring for why a fixed sleep here is the
        # flaky-under-load root cause this replaces.
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "10"])
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=25)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    summary = _parse_summary(log_path.read_text(encoding="utf-8"))
    host_summary = _parse_summary(host_out)

    assert summary["bad-size OBS"] == "0", player_out
    assert summary["unpack errors"] == "0", player_out
    assert summary["last player_state"] == "2.0", player_out
    assert summary["rounds started"] == "1", player_out

    n_recv = int(summary["OBS recv"])
    n_sent = int(summary["CMD sent"])
    n_hold = int(summary["hold ticks"])
    # Checked against what mock_host.py *actually* managed to send, not a
    # fixed count assuming an ideal, uncontended 60Hz (repro'd on this box:
    # even with no synthetic stress, just running the full test suite back
    # to back can starve mock_host.py's own send_loop thread enough that it
    # falls well short of 60Hz -- see tools/mock_host.py send_loop's resync
    # comment, it paces conservatively rather than bursting to catch up).
    # mock_host is our own test harness, not the real competition host
    # (dedicated hardware, not fighting a pytest run for CPU), so player-side
    # correctness is "did it receive (nearly) everything the host actually
    # sent", not "did the host hit a specific rate". >=95% delivery still
    # tightly catches real player-side drops (e.g. an undersized recv
    # buffer -- see player/player_bfm.py RECV_SOCKET_BUFFER_BYTES).
    host_sent = int(host_summary.get("OBS sent", "0"))
    assert host_sent >= 50, f"mock_host.py itself sent almost nothing ({host_sent}) -- environment/host issue, not a player_bfm.py bug\n{host_out}"
    loss_ratio = 1.0 - (n_recv / host_sent)
    assert loss_ratio <= 0.05, (
        f"player only received {n_recv}/{host_sent} OBS packets mock_host.py actually sent "
        f"({loss_ratio:.1%} loss)\n{player_out}\n{host_out}"
    )
    # every successfully-received obs triggers exactly one non-hold CMD send
    assert abs((n_sent - n_hold) - n_recv) <= 2, player_out


def test_a3_two_rounds_survive_stop_init_without_restart(tmp_path):
    """A3: mock_host --rounds 2 (send pause between rounds longer than the
    client's ROUND_GAP_TIMEOUT_S, simulating host STOP -> INIT) -- one
    player_bfm.py process completes both rounds without being restarted,
    logging two agent resets."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    # --pause 4.0s vs. the player's ROUND_GAP_TIMEOUT_S=2.0s gives a 2x
    # margin (was 2.5s, only 25% margin) so that scheduler jitter under CPU
    # load can't shrink the real observed silence below the round-boundary
    # threshold -- this was the "rounds started 1 vs 2" flake's mechanism:
    # if the player process itself is starved off-CPU across the pause, it
    # can end up draining round1's tail and round2's head packets back to
    # back on the same wake-up burst, making the wall-clock gap it measures
    # between them look artificially small. --duration bumped 8->12 to keep
    # slack against the wider pause.
    player_proc = _start_player(log_dir, duration=12)
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--rounds", "2", "--duration", "1.5", "--pause", "4.0"])
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=25)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    log_text = log_path.read_text(encoding="utf-8")
    summary = _parse_summary(log_text)

    assert summary["bad-size OBS"] == "0", player_out
    assert summary["unpack errors"] == "0", player_out
    assert summary["rounds started"] == "2", player_out
    assert summary["last player_state"] == "2.0", player_out

    reset_lines = [line for line in log_text.splitlines() if "reset: lat=" in line]
    assert len(reset_lines) == 2, f"expected 2 round resets, got:\n{reset_lines}\n{player_out}"


def test_a4_packet_loss_counts_holds_and_does_not_crash(tmp_path):
    """A4: mock_host --drop 0.05 (5% simulated host->player OBS loss) --
    client keeps running, counts hold ticks (>0), still reaches
    player_state==2, 0 protocol exceptions, accounting stays consistent."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    player_proc = _start_player(log_dir, duration=11)
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "10", "--drop", "0.05"])
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=25)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out

    host_summary = _parse_summary(host_out)
    assert int(host_summary["OBS dropped (sim)"]) > 0, host_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    summary = _parse_summary(log_path.read_text(encoding="utf-8"))

    assert summary["bad-size OBS"] == "0", player_out
    assert summary["unpack errors"] == "0", player_out
    assert summary["last player_state"] == "2.0", player_out
    assert int(summary["hold ticks"]) > 0, player_out

    n_recv = int(summary["OBS recv"])
    n_sent = int(summary["CMD sent"])
    n_hold = int(summary["hold ticks"])
    assert abs((n_sent - n_hold) - n_recv) <= 2, player_out


def test_dump_raw_records_match_obs_recv_and_replay_csv_lat_lon(tmp_path):
    """--dump-raw: record count matches the player's own OBS recv counter
    exactly (player_bfm.py writes one record per packet that increments that
    counter, see PlayerClient._handle_obs_packet), every record round-trips
    through tools/read_raw_dump.py as a well-formed 208-byte OBS payload, and
    the raw lat/lon replayed from those bytes agrees with the CSV's own
    (lower-precision, docs/e2e-official-host.md known limitation) obs0/obs1
    columns row for row -- an independent, byte-level check that the dump
    file is a faithful, undropped, unreordered capture of the wire traffic."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()
    dump_path = tmp_path / "raw_obs.bin"

    player_proc = _start_player(log_dir, duration=11, extra_args=["--dump-raw", str(dump_path)])
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "10"])
        host_out, _ = host_proc.communicate(timeout=30)
        player_out, _ = player_proc.communicate(timeout=25)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert host_proc.returncode == 0, host_out
    assert player_proc.returncode == 0, player_out

    log_path = _find_one(log_dir, "player_bfm_*.log")
    summary = _parse_summary(log_path.read_text(encoding="utf-8"))
    assert summary["bad-size OBS"] == "0", player_out
    assert summary["unpack errors"] == "0", player_out
    n_recv = int(summary["OBS recv"])
    assert n_recv > 0, player_out

    assert dump_path.exists(), "--dump-raw did not create the dump file"
    read_raw_dump = _load_read_raw_dump()
    records: List = list(read_raw_dump.iter_records(dump_path))
    assert len(records) == n_recv, (
        f"raw dump has {len(records)} records but [SUMMARY] OBS recv={n_recv}"
    )

    csv_path = _find_one(log_dir, "player_bfm_*.csv")
    with open(csv_path, newline="", encoding="utf-8") as f:
        obs_rows = [r for r in csv.DictReader(f) if r["round"] == "1" and r["hold"] == "0"]
    assert len(obs_rows) == n_recv, (
        f"CSV has {len(obs_rows)} round-1 non-hold rows but [SUMMARY] OBS recv={n_recv}"
    )

    for rec, csv_row in zip(records, obs_rows):
        assert len(rec.payload) == read_raw_dump.OBS_PACKET_BYTES, rec
        lat, lon = read_raw_dump.unpack_obs(rec.payload)[0], read_raw_dump.unpack_obs(rec.payload)[1]
        # CSV column formatting is "{:.9g}" (player_bfm.py _log_tick); round
        # the raw bit-level value the same way before comparing so this
        # checks "same underlying packet, not corrupted/reordered", not
        # float-formatting noise.
        assert f"{lat:.9g}" == csv_row["obs0"], (rec.recv_wall_time, lat, csv_row["obs0"])
        assert f"{lon:.9g}" == csv_row["obs1"], (rec.recv_wall_time, lon, csv_row["obs1"])

    # recv timestamps are monotonically non-decreasing wall-clock time and
    # span roughly the run's real duration (loose bounds -- this is a sanity
    # check on the timestamp field, not a timing precision test).
    times = [r.recv_wall_time for r in records]
    assert times == sorted(times), "raw dump recv_wall_time is not monotonically non-decreasing"
    assert 0.0 < (times[-1] - times[0]) < 30.0, times


# ---------------------------------------------------------------------------
# Durability / clean-stop (finals-day 2026-09-25 0-byte CSV/raw-dump bug --
# see docs/e2e-official-host.md §6.5 and player/player_bfm.py module
# docstring "Durability"/"Clean shutdown"). Three independent stop paths:
# (a) hard kill -- must still leave most data on disk (periodic flush/fsync);
# (b) --stop-file -- clean exit with no signal delivery available;
# (c) Windows SIGBREAK/CTRL_BREAK_EVENT -- clean exit from a real signal.
# ---------------------------------------------------------------------------


def test_read_raw_dump_tolerates_truncated_trailing_record(tmp_path):
    """Reader-side half of the durability fix: a --dump-raw file left behind
    by a hard kill can have its last record's header or payload only
    partially written (tools/read_raw_dump.py module docstring "Truncated
    trailing record"). Default iter_records() must still yield every
    complete record and just stop there, not raise; strict=True must still
    raise for callers that want the old fail-loud behavior; a well-formed
    (non-truncated) file must behave identically either way."""
    read_raw_dump = _load_read_raw_dump()
    header_fmt = struct.Struct("<dI")

    def _record(wall_time: float, payload: bytes) -> bytes:
        return header_fmt.pack(wall_time, len(payload)) + payload

    payload_a = b"A" * read_raw_dump.OBS_PACKET_BYTES
    payload_b = b"B" * read_raw_dump.OBS_PACKET_BYTES

    # Case 1: truncated payload -- header complete (declares 208 bytes), but
    # only 100 of them actually made it to disk before the kill.
    truncated_payload_path = tmp_path / "truncated_payload.bin"
    truncated_payload_path.write_bytes(
        _record(1.0, payload_a) + _record(2.0, payload_b)
        + header_fmt.pack(3.0, len(payload_a)) + payload_a[:100]
    )
    records = list(read_raw_dump.iter_records(truncated_payload_path))
    assert [r.payload for r in records] == [payload_a, payload_b]
    with pytest.raises(ValueError):
        list(read_raw_dump.iter_records(truncated_payload_path, strict=True))

    # Case 2: truncated header -- killed mid-write() of the 12-byte header
    # itself, only 5 bytes landed.
    truncated_header_path = tmp_path / "truncated_header.bin"
    truncated_header_path.write_bytes(_record(1.0, payload_a) + header_fmt.pack(2.0, len(payload_b))[:5])
    records = list(read_raw_dump.iter_records(truncated_header_path))
    assert [r.payload for r in records] == [payload_a]
    with pytest.raises(ValueError):
        list(read_raw_dump.iter_records(truncated_header_path, strict=True))

    # Case 3: no truncation at all -- purely an EOF-handling change, not a
    # relaxation of validation for otherwise-malformed records.
    clean_path = tmp_path / "clean.bin"
    clean_path.write_bytes(_record(1.0, payload_a) + _record(2.0, payload_b))
    assert [r.payload for r in read_raw_dump.iter_records(clean_path)] == [payload_a, payload_b]
    assert [r.payload for r in read_raw_dump.iter_records(clean_path, strict=True)] == [payload_a, payload_b]


def test_kill_flushes_most_of_the_run_csv_and_raw_dump_survive(tmp_path):
    """(a) Regression test for the finals-day 0-byte CSV/raw-dump bug: a
    hard `.kill()` (TerminateProcess -- no Python cleanup code runs at all,
    not even `finally`) must still leave most of the run's data durably on
    disk thanks to the periodic flush/fsync (player/player_bfm.py module
    docstring "Durability"), not just whatever happened to land the one time
    close() used to run. Only this test's own subprocess is ever killed."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()
    dump_path = tmp_path / "raw_obs.bin"
    run_seconds = 6.0

    player_proc = _start_player(log_dir, duration=30, extra_args=["--dump-raw", str(dump_path)])
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "30"])
        time.sleep(run_seconds)
        assert player_proc.poll() is None, "player exited on its own before the kill -- test setup is broken"
        print(f"[TEST] killing player_bfm.py PID {player_proc.pid} (this test's own subprocess) via .kill()")
        player_proc.kill()  # TerminateProcess
        player_proc.wait(timeout=10)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    csv_path = _find_one(log_dir, "player_bfm_*.csv")
    with open(csv_path, newline="", encoding="utf-8") as f:
        n_csv_rows = sum(1 for _ in f) - 1  # minus header row
    min_expected = int((run_seconds - 2) * 50)
    assert n_csv_rows >= min_expected, (
        f"only {n_csv_rows} CSV data rows survived the kill (expected >= {min_expected} for a "
        f"{run_seconds:.0f}s run) -- periodic flush is not keeping up"
    )

    assert dump_path.exists() and dump_path.stat().st_size > 0, "--dump-raw file is empty after kill"
    read_raw_dump = _load_read_raw_dump()
    records = list(read_raw_dump.iter_records(dump_path))  # tolerant of a truncated tail record
    assert len(records) >= min_expected, (
        f"only {len(records)} raw-dump records survived the kill (expected >= {min_expected})"
    )
    for rec in records:
        assert len(rec.payload) == read_raw_dump.OBS_PACKET_BYTES, rec


def test_stop_file_triggers_clean_exit_and_deletes_itself(tmp_path):
    """(b): creating --stop-file makes the process print [SUMMARY], flush/
    close its files, delete the flag file, and exit -- the documented way to
    stop a process with no attached console to send Ctrl+C to."""
    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()
    stop_file = tmp_path / "STOP"

    player_proc = _start_player(log_dir, duration=30, extra_args=["--stop-file", str(stop_file)])
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "30"])
        time.sleep(1.0)
        assert not stop_file.exists()
        stop_file.touch()
        t_signal = time.time()
        rc = player_proc.wait(timeout=10)
        elapsed = time.time() - t_signal
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert rc == 0, f"player exited with rc={rc} after stop-file"
    # Detection cadence is ~1s (player_bfm.py _maybe_periodic_flush) plus
    # shutdown work; generous margin over the ~2s spec target for test-
    # machine scheduling jitter.
    assert elapsed <= 5.0, f"player took {elapsed:.1f}s to exit after the stop-file was created"

    log_path = _find_one(log_dir, "player_bfm_*.log")
    log_text = log_path.read_text(encoding="utf-8")
    assert "[SUMMARY]" in log_text, log_text
    assert "stop-file detected" in log_text, log_text
    assert not stop_file.exists(), "stop-file was not deleted after triggering shutdown"


def test_sigbreak_ctrl_break_event_triggers_clean_exit(tmp_path):
    """(c): a process launched with CREATE_NEW_PROCESS_GROUP and sent
    CTRL_BREAK_EVENT must go through the same [SUMMARY]/close() cleanup path
    as Ctrl+C (player/player_bfm.py PlayerClient._on_sigbreak /
    _install_signal_handlers)."""
    if not hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP") or not hasattr(signal, "CTRL_BREAK_EVENT"):
        pytest.skip("CTRL_BREAK_EVENT/CREATE_NEW_PROCESS_GROUP is Windows-only")

    log_dir = tmp_path / "player_logs"
    log_dir.mkdir()

    args = [str(VENV_PYTHON), "-u", "-m", "player", "--agent", "bfm_v0", "--duration", "30", "--log-dir", str(log_dir)]
    player_proc = subprocess.Popen(
        args, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    host_proc = None
    try:
        _wait_for_player_boot(log_dir)
        host_proc = _start_mock_host(["--duration", "10"])
        time.sleep(1.0)
        player_proc.send_signal(signal.CTRL_BREAK_EVENT)
        rc = player_proc.wait(timeout=10)
    finally:
        _kill(player_proc)
        if host_proc is not None:
            _kill(host_proc)

    assert rc == 0, f"player exited with rc={rc} after CTRL_BREAK_EVENT"
    log_path = _find_one(log_dir, "player_bfm_*.log")
    log_text = log_path.read_text(encoding="utf-8")
    assert "[SUMMARY]" in log_text, log_text
    assert "SIGBREAK" in log_text, log_text
