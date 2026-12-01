"""UDPBridgeAgent: arena plays the "host" role of the competition protocol
so an unmodified participant program (e.g. player1_Loadmodel.py) can be
plugged in as-is. Same packet formats/ports as tools/mock_host.py and
docs/udp-selftest.md: host sends 208-byte OBS (26 little-endian doubles,
ICD order) to the player's listen port, and receives 30-byte CMD
(5 little-endian floats + 10-byte "PLAYER_CMD" tail) back on its own
receive port. Unlike mock_host.py's independent send/recv threads (built
for a raw throughput stress test), this agent is lockstep request/response
so it fits arena's synchronous Agent.act() interface: send this tick's obs,
then block for the matching CMD reply.

(env-analysis.md §2 confirms roll/pitch/yaw/throttle in the CMD packet are
direct aileron/elevator/rudder/throttle passthrough values, not rate
commands, so they're returned as-is as the arena action vector.)

Like the HOST of the 10/08 package, the OBS this sends carries obs[14] in
the raw JSBSim sign (level about -1): arena's canonical pull-positive obs
goes through ``agent_obs_to_host_obs`` first (``arena/host_obs.py``), and
``player/player_bfm.py`` converts it back on receipt.
"""
from __future__ import annotations

import socket
import struct
import time

import numpy as np

from ..host_obs import agent_obs_to_host_obs
from .base import Agent, InitInfo

CMD_PACKET_BYTES = 30
OBS_VALUE_COUNT = 26


class UDPBridgeAgent(Agent):
    def __init__(
        self,
        recv_ip: str = "127.0.0.1",
        recv_port: int = 8099,
        send_ip: str = "127.0.0.1",
        send_port: int = 8199,
        timeout_s: float = 5.0,
        tick_min_interval_s: float = 0.0,
    ) -> None:
        self._recv_ip = recv_ip
        self._recv_port = recv_port
        self._send_ip = send_ip
        self._send_port = send_port
        self._timeout_s = timeout_s
        # Minimum wall-clock gap between two consecutive OBS sends (0 = off,
        # the original unthrottled lockstep). Needed for players that
        # silently drop replies above a rate cap (e.g. 60 Hz).
        self._tick_min_interval_s = float(tick_min_interval_s)
        self._last_send_t: float | None = None
        self._recv_sock: socket.socket | None = None
        self._send_sock: socket.socket | None = None
        self._last_player_state = 0.0

    def _ensure_sockets(self) -> None:
        if self._recv_sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self._recv_ip, self._recv_port))
            sock.settimeout(self._timeout_s)
            self._recv_sock = sock
        if self._send_sock is None:
            self._send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    @property
    def last_player_state(self) -> float:
        return self._last_player_state

    def reset(self, side: int, init: InitInfo) -> None:
        self._ensure_sockets()
        self._last_player_state = 0.0

    def _throttle(self) -> None:
        if self._tick_min_interval_s > 0.0 and self._last_send_t is not None:
            deadline = self._last_send_t + self._tick_min_interval_s
            # Windows sleep() granularity is ~15 ms: only sleep for the part
            # that is clearly longer than that, spin the rest for ms accuracy.
            remaining = deadline - time.perf_counter()
            if remaining > 0.0165:
                time.sleep(remaining - 0.0165)
            while time.perf_counter() < deadline:
                pass
        self._last_send_t = time.perf_counter()

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._ensure_sockets()
        assert self._send_sock is not None and self._recv_sock is not None
        self._throttle()
        payload = struct.pack(f"<{OBS_VALUE_COUNT}d", *[float(v) for v in agent_obs_to_host_obs(obs)])
        self._send_sock.sendto(payload, (self._send_ip, self._send_port))

        data, _addr = self._recv_sock.recvfrom(4096)
        if len(data) != CMD_PACKET_BYTES:
            raise ValueError(f"unexpected CMD packet size from player: {len(data)} bytes")
        roll, pitch, yaw, throttle, state, _tail = struct.unpack("<fffff10s", data)
        self._last_player_state = float(state)
        return np.array([roll, pitch, yaw, throttle], dtype=np.float64)

    def close(self) -> None:
        if self._recv_sock is not None:
            self._recv_sock.close()
            self._recv_sock = None
        if self._send_sock is not None:
            self._send_sock.close()
            self._send_sock = None
