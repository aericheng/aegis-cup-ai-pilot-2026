"""UDPBridgeAgent ``tick_min_interval_s`` (opt-in OBS send throttle).

Uses an in-test loopback fake player (plain UDP socket + thread, no
subprocess): it receives the 208-byte OBS on the bridge's send port and
answers each one with a 30-byte CMD on the bridge's receive port, i.e. the
same wire protocol as docs/udp-selftest.md. Ports are ephemeral so the test
never collides with a real player on 8099/8199.
"""
import socket
import struct
import threading
import time

import numpy as np

from arena.agents.udp_bridge import CMD_PACKET_BYTES, OBS_VALUE_COUNT, UDPBridgeAgent

N_TICKS = 50


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakePlayer:
    """Replies to every OBS with CMD(roll=.1, pitch=.2, yaw=.3, thr=.4, state=2)."""

    def __init__(self, listen_port: int, reply_port: int) -> None:
        self._reply_port = reply_port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", listen_port))
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self.obs_sizes = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cmd = struct.pack("<fffff10s", 0.1, 0.2, 0.3, 0.4, 2.0, b"PLAYER_CMD")
        assert len(cmd) == CMD_PACKET_BYTES
        try:
            while not self._stop.is_set():
                try:
                    data, _ = self._sock.recvfrom(4096)
                except socket.timeout:
                    continue
                self.obs_sizes.append(len(data))
                out.sendto(cmd, ("127.0.0.1", self._reply_port))
        finally:
            out.close()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()


def _run_ticks(tick_min_interval_s=None):
    recv_port, send_port = _free_udp_port(), _free_udp_port()
    player = _FakePlayer(listen_port=send_port, reply_port=recv_port)
    player.start()
    kwargs = dict(recv_port=recv_port, send_port=send_port, timeout_s=5.0)
    if tick_min_interval_s is not None:
        kwargs["tick_min_interval_s"] = tick_min_interval_s
    bridge = UDPBridgeAgent(**kwargs)
    obs = np.zeros(OBS_VALUE_COUNT, dtype=np.float64)
    obs[2] = 15000.0  # any finite values; bridge only converts G sign and packs
    try:
        t0 = time.perf_counter()
        actions = [bridge.act(obs) for _ in range(N_TICKS)]
        elapsed = time.perf_counter() - t0
        state = bridge.last_player_state
    finally:
        bridge.close()
        player.stop()
    return elapsed, actions, state, player.obs_sizes, bridge


def test_throttle_enforces_min_interval_over_50_ticks():
    elapsed, actions, state, obs_sizes, _ = _run_ticks(tick_min_interval_s=0.02)
    # 50 ticks = 49 gaps >= 20 ms each.
    assert elapsed >= 0.98, f"50 ticks took only {elapsed:.4f}s with tick_min_interval_s=0.02"
    assert len(actions) == N_TICKS
    assert obs_sizes == [OBS_VALUE_COUNT * 8] * N_TICKS
    assert state == 2.0


def test_default_is_unthrottled_and_behaves_like_before():
    elapsed, actions, state, obs_sizes, bridge = _run_ticks()  # kwarg omitted -> default
    assert bridge._tick_min_interval_s == 0.0
    # Same observable behaviour as the existing bridge: 1 CMD per OBS, action = 4 passthrough floats.
    assert len(actions) == N_TICKS
    assert obs_sizes == [OBS_VALUE_COUNT * 8] * N_TICKS
    np.testing.assert_allclose(actions[0], [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    assert actions[0].dtype == np.float64
    assert state == 2.0
    # No pacing: far below what the throttled run needs (0.98 s).
    assert elapsed < 0.98, f"default (0) bridge looked throttled: {elapsed:.4f}s for {N_TICKS} ticks"


def test_explicit_zero_equals_default():
    elapsed, _, state, _, bridge = _run_ticks(tick_min_interval_s=0.0)
    assert bridge._tick_min_interval_s == 0.0
    assert elapsed < 0.98
    assert state == 2.0
