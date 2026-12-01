"""obs[14] sign at the HOST boundary (docs/host-parity-runtime-2026-10-08.md
§2, §7.4, §8).

The 10/08 official HOST sends obs[14] as the raw JSBSim
``accelerations/n-pilot-z-norm``: about -1 in level flight, more negative
while pulling (runs/host-parity-2026-10-08/r01-gsign). Everything behind the
boundary -- arena (``arena/sim.py`` ``icd_obs``), bfm_v0/bfm_v1,
SafetyWrapper, the other tests and the RL weights -- uses one canonical
convention: pull-positive (level about +1). ``player/player_bfm.py``
converts once, on the copy it hands to the agent (``arena/host_obs.py``);
its CSV and ``--dump-raw`` keep the HOST's wire values; the two HOST
emulators (``tools/mock_host.py``, ``arena/agents/udp_bridge.py``) send raw
like the real HOST.

The controller regression compares against
``tests/data/gsign_controller_golden.json``, written by
``tests/data/make_gsign_controller_golden.py`` at the pre-patch commit
2fb8b33: the same canonical obs must give bit-identical actions, both
directly and through player_bfm.py fed the HOST-format packets.
"""
from __future__ import annotations

import base64
import csv
import importlib.util
import json
import socket
import struct
import threading
import time
from pathlib import Path

import jsbsim
import numpy as np
import pytest

from arena.agents.base import Agent, InitInfo
from arena.agents.safety import SafetyWrapper
from arena.agents.straight import StraightAgent
from arena.agents.udp_bridge import UDPBridgeAgent
from player import player_bfm as player

_ROOT = Path(__file__).resolve().parent.parent
_GOLDEN = json.loads((_ROOT / "tests" / "data" / "gsign_controller_golden.json").read_text(encoding="utf-8"))
_SEQ_OBS = np.frombuffer(base64.b64decode(_GOLDEN["sequence"]["obs_b64"]), dtype="<f8").reshape(-1, 26)
# how player_bfm.py is told to build each golden agent
_AGENT_ARGS = {
    "V1_BASE_0929b": ["--agent-spec", "V1_BASE_0929b"],
    "bfm_v0": ["--agent", "bfm_v0"],
    "straight": ["--agent", "straight"],
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_gen = _load("make_gsign_controller_golden_under_test", _ROOT / "tests" / "data" / "make_gsign_controller_golden.py")


def _as_host(canonical: np.ndarray) -> np.ndarray:
    """What the 10/08 HOST sends for this canonical obs: the same 26 values
    with obs[14] in the raw JSBSim sign. Written out here on purpose, not
    via arena/host_obs.py, so the tests do not check the helper against
    itself."""
    host = np.array(canonical, dtype=np.float64, copy=True)
    host[14] = -host[14]
    return host


def _packet(values) -> bytes:
    return struct.pack("<26d", *[float(v) for v in values])


class _Spy(Agent):
    """Records every obs it is handed and every action it returns; acts like
    a StraightAgent."""

    def __init__(self) -> None:
        self.inner = StraightAgent()
        self.seen: list = []
        self.out: list = []

    def reset(self, side: int, init: InitInfo) -> None:
        self.inner.reset(side, init)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.seen.append(np.array(obs, dtype=np.float64, copy=True))
        action = np.asarray(self.inner.act(obs), dtype=np.float64)
        self.out.append(action.copy())
        return action


class _FixedElevator(Agent):
    """Inner agent that always commands the same elevator (negative = pull)."""

    def __init__(self, elevator: float) -> None:
        self.elevator = elevator

    def reset(self, side: int, init: InitInfo) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.array([0.0, self.elevator, 0.0, 1.0], dtype=np.float64)


def _client(tmp_path: Path, agent_args, *extra: str, capture_cmd: bool = True):
    """A PlayerClient on an ephemeral loopback port with a log dir of its
    own (log names are per-second timestamps). CMD sends are captured in
    ``client.sent`` as (action, player_state) instead of sent, unless
    ``capture_cmd`` is False."""
    log_dir = tmp_path / f"logs{len(list(tmp_path.glob('logs*')))}"
    args = player.parse_args(
        list(agent_args)
        + ["--bind-ip", "127.0.0.1", "--recv-port", "0", "--log-dir", str(log_dir),
           "--stop-file", str(tmp_path / "STOP"), *extra]
    )
    client = player.PlayerClient(args)
    client.sent = []
    if capture_cmd:
        client._send_cmd = lambda action, state: client.sent.append((np.array(action, dtype=np.float64), float(state)))
    return client


def _feed(client, packets, start: float = 1000.0) -> None:
    for i, data in enumerate(packets):
        now = start + i / 60.0
        client._handle_obs_packet(now, now - start, data, 1.8e9 + i / 60.0)


def _host_obs(raw_g: float) -> np.ndarray:
    host = _as_host(_SEQ_OBS[0])
    host[14] = raw_g
    return host


# ---- the boundary helper ------------------------------------------------


@pytest.mark.parametrize("raw, agent_g", [(-1.0, 1.0), (-3.4, 3.4), (-9.5, 9.5), (0.25, -0.25)])
def test_host_obs_to_agent_obs_negates_only_obs14_on_a_copy(raw, agent_g):
    from arena.host_obs import agent_obs_to_host_obs, host_obs_to_agent_obs

    host = _host_obs(raw)
    wire = host.tobytes()
    agent = host_obs_to_agent_obs(host)
    assert agent[14] == agent_g
    assert np.delete(agent, 14).tobytes() == np.delete(host, 14).tobytes()
    assert host.tobytes() == wire, "the HOST values must stay untouched (they go to the CSV and --dump-raw)"
    assert agent.dtype == np.float64 and agent is not host
    assert agent_obs_to_host_obs(agent).tobytes() == wire


# ---- player_bfm.py: agent sees pull-positive, logs keep the HOST value --


@pytest.mark.parametrize("raw, agent_g", [(-1.0, 1.0), (-3.4, 3.4)])
def test_player_hands_the_agent_pull_positive_g(tmp_path, raw, agent_g):
    client = _client(tmp_path, ["--agent", "straight"], "--no-start-gate")
    spy = client.agent = _Spy()
    host = _host_obs(raw)
    try:
        _feed(client, [_packet(host)])
    finally:
        client.close()
    assert len(spy.seen) == 1
    assert spy.seen[0][14] == agent_g
    assert np.delete(spy.seen[0], 14).tobytes() == np.delete(host, 14).tobytes()


def test_player_csv_and_raw_dump_keep_the_host_value(tmp_path):
    dump = tmp_path / "raw.bin"
    client = _client(tmp_path, ["--agent", "straight"], "--no-start-gate", "--dump-raw", str(dump))
    spy = client.agent = _Spy()
    packets = [_packet(_host_obs(raw)) for raw in (-1.0, -3.4)]
    try:
        _feed(client, packets)
        client._handle_hold_tick(1000.5, 1000.5)  # a lost tick logs last_obs again
        assert client.last_obs[14] == -3.4
    finally:
        client.close()
    assert [o[14] for o in spy.seen] == [1.0, 3.4]

    with open(client.csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["hold"] for r in rows] == ["0", "0", "1"]
    assert [r["obs14"] for r in rows] == ["-1", "-3.4", "-3.4"]

    blob = dump.read_bytes()
    records, off = [], 0
    while off < len(blob):
        _t, n = player.RAW_DUMP_HEADER.unpack_from(blob, off)
        off += player.RAW_DUMP_HEADER.size
        records.append(blob[off:off + n])
        off += n
    assert records == packets
    assert [struct.unpack("<26d", r)[14] for r in records] == [-1.0, -3.4]


def test_player_logs_the_agent_facing_g_at_reset_and_warns_if_not_positive(tmp_path):
    # 10/08 HOST: raw about -0.46 at INIT and -0.89..-0.28 in the first 2 s
    # (runs/host-parity-2026-10-08, 21 HOST CSVs). +0.46 is what a HOST
    # still using the old pull-positive sign would send.
    logs = {}
    for raw in (-0.46, 0.46):
        client = _client(tmp_path, ["--agent", "straight"], "--no-start-gate")
        try:
            _feed(client, [_packet(_host_obs(raw))])
        finally:
            client.close()
        logs[raw] = next(Path(client.args.log_dir).glob("player_bfm_*.log")).read_text(encoding="utf-8").splitlines()

    def gsign(lines):
        return [ln for ln in lines if "[GSIGN]" in ln]

    def sign_warn(lines):
        return [ln for ln in lines if "[WARN]" in ln and "obs[14]" in ln]

    assert len(gsign(logs[-0.46])) == 1 and "+0.460" in gsign(logs[-0.46])[0]
    assert sign_warn(logs[-0.46]) == []
    assert len(gsign(logs[0.46])) == 1 and "-0.460" in gsign(logs[0.46])[0]
    assert len(sign_warn(logs[0.46])) == 1


# ---- SafetyWrapper behind the player ------------------------------------

_ELEV_CHECKS = {
    "zero": lambda e: e == 0.0,
    "scaled": lambda e: -1.0 < e < 0.0,
    "unchanged_push": lambda e: e == 0.5,
    "unchanged_pull": lambda e: e == -1.0,
}


@pytest.mark.parametrize(
    "raw, inner_elev, expect",
    [
        (-9.0, -1.0, "zero"),  # pull above the 8.5 G hard cap: scaled to zero
        (-7.5, -1.0, "scaled"),  # pull between the 7 G soft cap and the hard cap: scaled down
        (-7.5, 0.5, "unchanged_push"),  # an unloading push is never limited
        (-3.4, -1.0, "unchanged_pull"),  # below the soft cap: untouched
    ],
)
def test_safety_wrapper_behind_the_player_limits_pulls_not_pushes(tmp_path, raw, inner_elev, expect):
    client = _client(tmp_path, ["--agent", "straight"], "--no-start-gate")
    client.agent = SafetyWrapper(_FixedElevator(inner_elev))
    host = _as_host(_gen.g_case_obs(1.0))
    host[14] = raw
    try:
        _feed(client, [_packet(host)])
    finally:
        client.close()
    elev = client.sent[0][0][1]
    assert _ELEV_CHECKS[expect](elev), f"HOST raw obs[14]={raw}, inner elevator {inner_elev} -> {elev}"


# ---- the HOST emulators send raw ----------------------------------------


def test_mock_host_sends_the_raw_host_sign():
    mock = _load("mock_host_under_test", _ROOT / "tools" / "mock_host.py")
    for t in (0.0, 1.3, 2.7, 10.0, 31.4):
        g = struct.unpack("<26d", mock.build_obs(t))[14]
        assert -1.06 < g < -0.94, f"t={t}: obs[14]={g} (the 10/08 HOST sends level flight as about -1)"


def test_udp_bridge_sends_the_raw_host_sign_and_leaves_its_input_alone():
    player_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    player_sock.bind(("127.0.0.1", 0))
    player_sock.settimeout(5.0)
    bridge = UDPBridgeAgent(recv_ip="127.0.0.1", recv_port=0, send_ip="127.0.0.1",
                            send_port=player_sock.getsockname()[1], timeout_s=5.0)
    canonical = _SEQ_OBS[0].copy()
    canonical[14] = 3.4
    before = canonical.tobytes()
    try:
        bridge.reset(0, player.make_init_info(canonical))
        # queue the player's CMD first: act() sends the OBS, then reads it
        player_sock.sendto(struct.pack("<fffff10s", 0.0, -0.5, 0.0, 0.8, 2.0, b"PLAYER_CMD"),
                           ("127.0.0.1", bridge._recv_sock.getsockname()[1]))
        action = bridge.act(canonical)
        data, _addr = player_sock.recvfrom(4096)
    finally:
        bridge.close()
        player_sock.close()
    wire = np.frombuffer(data, dtype="<f8")
    assert wire[14] == -3.4
    assert np.delete(wire, 14).tobytes() == np.delete(canonical, 14).tobytes()
    assert canonical.tobytes() == before
    assert action[1] == -0.5


def test_bridge_to_player_round_trip_gives_the_agent_the_arena_obs(tmp_path):
    """arena obs -> udp_bridge (sends raw) -> player_bfm (normalizes) ->
    agent: one sign flip on each side, so the agent sees exactly the obs
    arena handed the bridge. Guards against flipping only one side (the
    double-negation case)."""
    client = _client(tmp_path, ["--agent", "straight"], "--no-start-gate", capture_cmd=False)
    spy = client.agent = _Spy()
    bridge = UDPBridgeAgent(recv_ip="127.0.0.1", recv_port=0, send_ip="127.0.0.1",
                            send_port=client.recv_sock.getsockname()[1], timeout_s=5.0)
    canonical = _SEQ_OBS[:3].copy()
    returned = []
    try:
        bridge.reset(0, player.make_init_info(canonical[0]))
        client.args.send_port = bridge._recv_sock.getsockname()[1]
        for i, obs in enumerate(canonical):
            out = {}
            th = threading.Thread(target=lambda o=obs: out.setdefault("action", bridge.act(o)))
            th.start()
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    data, _addr = client.recv_sock.recvfrom(4096)
                    break
                except socket.timeout:
                    assert time.monotonic() < deadline, "the bridge's OBS never reached the player"
            client._handle_obs_packet(1000.0 + i / 60.0, i / 60.0, data, time.time())
            th.join(5.0)
            assert not th.is_alive(), "the player's CMD never reached the bridge"
            returned.append(out["action"])
    finally:
        bridge.close()
        client.close()
    assert [o.tobytes() for o in spy.seen] == [o.tobytes() for o in canonical]
    for got, want in zip(returned, spy.out):  # CMD values travel as float32
        assert np.array_equal(got, want.astype(np.float32).astype(np.float64))


# ---- controller regression against the pre-patch golden -----------------


def _golden_actions(name: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(_GOLDEN["sequence"]["actions_b64"][name]), dtype="<f8").reshape(-1, 4)


@pytest.mark.parametrize("name", list(_AGENT_ARGS))
def test_controller_on_canonical_obs_matches_the_pre_patch_golden(name):
    """The control law did not change: the same canonical obs give
    bit-identical actions to the ones recorded before the patch."""
    assert _gen.replay(name, _SEQ_OBS).tobytes() == _golden_actions(name).tobytes()
    assert _gen.g_case_actions(name) == _GOLDEN["g_cases"]["actions_hex"][name]


@pytest.mark.parametrize("name", list(_AGENT_ARGS))
def test_player_on_host_packets_matches_the_pre_patch_golden(tmp_path, name):
    """player_bfm.py fed the HOST-format packets (obs[14] raw) drives the
    agent exactly like arena's canonical obs: the pre-patch golden actions,
    bit for bit, over the recorded sequence and every g_case."""
    client = _client(tmp_path, _AGENT_ARGS[name], "--no-start-gate")
    try:
        _feed(client, [_packet(_as_host(o)) for o in _SEQ_OBS])
    finally:
        client.close()
    got = np.array([action for action, _state in client.sent])
    assert got.tobytes() == _golden_actions(name).tobytes()

    for g, want in zip(_GOLDEN["g_cases"]["g_values"], _GOLDEN["g_cases"]["actions_hex"][name]):
        client = _client(tmp_path, _AGENT_ARGS[name], "--no-start-gate")
        try:
            _feed(client, [_packet(_as_host(_gen.g_case_obs(g)))])
        finally:
            client.close()
        assert [float(v).hex() for v in client.sent[0][0]] == want, f"g_case canonical obs[14]={g}"


def test_straight_ignores_obs14():
    acts = _GOLDEN["g_cases"]["actions_hex"]["straight"]
    assert all(a == acts[0] for a in acts)


def test_arena_closed_loop_is_unchanged():
    """arena's own loop (sim.icd_obs -> agent -> sim.step) is the same as
    before the patch: same obs sequence, same sha256 over obs/actions."""
    ref = _GOLDEN["arena_closed_loop"]
    if (jsbsim.__version__, np.__version__) != (ref["jsbsim"], ref["numpy"]):
        pytest.skip(f"golden computed under jsbsim {ref['jsbsim']} / numpy {ref['numpy']}")
    obs_seq, sha = _gen.arena_round()
    assert obs_seq.tobytes() == _SEQ_OBS.tobytes()
    assert sha == ref["sha256"], "arena's own loop changed; if that is intended, regenerate the golden and say why"
