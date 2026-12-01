"""player_bfm.py --resume (organizer Q28; docs/host-parity-runtime-2026-10-08.md
§4, §8).

After a referee-approved mid-round restart, ``--resume`` sends
player_state=2 from the first valid CMD of the round in progress, instead
of the normal 0 -> 1 -> 2 handshake (60 CMDs at state 1, about 1 s). It
covers only that round: after the next STOP -> INIT gap the normal
handshake is back. It is never used at a normal round start.
tests/test_player_reconnect.py runs the same restart against
tools/mock_host.py --strict-player-state.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from player import player_bfm as player


def _client(tmp_path: Path, *extra: str):
    """A PlayerClient on an ephemeral loopback port with its own log dir;
    the player_state of every CMD is captured in ``client.states``."""
    log_dir = tmp_path / f"logs{len(list(tmp_path.glob('logs*')))}"
    args = player.parse_args(
        ["--agent", "straight", "--bind-ip", "127.0.0.1", "--recv-port", "0",
         "--log-dir", str(log_dir), "--stop-file", str(tmp_path / "STOP"), *extra]
    )
    client = player.PlayerClient(args)
    client.states = []
    client._send_cmd = lambda action, state: client.states.append(float(state))
    return client


def _packet(k: int, lat0: float = 25.33) -> bytes:
    """A moving aircraft: lat/lon change on every packet (k = packet index)."""
    obs = np.zeros(26)
    obs[0], obs[1], obs[2] = lat0 + 1e-6 * k, 121.2 + 1e-6 * k, 15000.0
    obs[12] = obs[13] = 573.7
    obs[14] = -1.0
    return struct.pack("<26d", *obs)


def _feed(client, n: int, start: float, first_k: int = 0, lat0: float = 25.33) -> float:
    """Feed n packets at 60 Hz from ``start``; returns the time of the last one."""
    now = start
    for i in range(n):
        now = start + i / 60.0
        client._handle_obs_packet(now, now, _packet(first_k + i, lat0), 1.8e9 + now)
    return now


def _log_lines(client) -> list:
    return next(Path(client.args.log_dir).glob("player_bfm_*.log")).read_text(encoding="utf-8").splitlines()


def test_resume_is_off_by_default():
    assert player.parse_args(["--agent", "straight"]).resume is False
    assert player.parse_args(["--agent", "straight", "--resume"]).resume is True


def test_normal_start_sends_state_1_for_60_cmds_then_2(tmp_path):
    client = _client(tmp_path)
    try:
        _feed(client, 70, 1000.0)
    finally:
        client.close()
    assert client.states == [1.0] * 60 + [2.0] * 10
    assert not any("[RESUME]" in ln for ln in _log_lines(client))


def test_resume_sends_state_2_from_the_first_cmd(tmp_path):
    client = _client(tmp_path, "--resume")
    try:
        _feed(client, 70, 1000.0)
    finally:
        client.close()
    assert client.states == [2.0] * 70
    assert len([ln for ln in _log_lines(client) if "[RESUME] round 1" in ln]) == 1


def test_resume_covers_only_the_round_in_progress(tmp_path):
    client = _client(tmp_path, "--resume")
    try:
        last = _feed(client, 5, 1000.0)
        # a STOP -> INIT gap longer than ROUND_GAP_TIMEOUT_S starts round 2
        _feed(client, 62, last + player.ROUND_GAP_TIMEOUT_S + 1.0, first_k=1000, lat0=25.40)
    finally:
        client.close()
    assert client.states == [2.0] * 5 + [1.0] * 60 + [2.0] * 2
    lines = _log_lines(client)
    assert any("[ROUND] starting round 2" in ln for ln in lines)
    assert [ln for ln in lines if "[RESUME]" in ln and "round 1" in ln]
    assert not [ln for ln in lines if "[RESUME]" in ln and "round 2" in ln]


def test_resume_still_waits_for_a_valid_position(tmp_path):
    client = _client(tmp_path, "--resume")
    try:
        bad = np.zeros(26)
        bad[0], bad[1] = 999.0, 999.0  # lat/lon out of range: no valid position yet
        client._handle_obs_packet(1000.0, 1000.0, struct.pack("<26d", *bad), 1.8e9)
        _feed(client, 3, 1000.0 + 1 / 60.0)
    finally:
        client.close()
    assert client.states == [0.0, 2.0, 2.0, 2.0]
