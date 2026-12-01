"""The HOST path of a self-play snapshot: ``python -m player --agent-spec selfplay:...``.

Nothing here needs the HOST exe. What is pinned:

* the ``selfplay`` spec builds, both seats reset and act, outputs in range, unknown fields fail;
* the obs[14] sign: the HOST sends raw JSBSim (pull = more negative), ``player_bfm.py`` negates once
  through ``arena/host_obs.py``, and ``PolicyAgent`` / the ground guard read pull-positive. The
  guard's G loop is unsaturated at g = +7.8, so a missing or doubled negation changes its elevator
  command (and the test below fails when the player's conversion is removed);
* the spec-built agent is bit-identical to the one ``selfplay/gate.py`` flies, directly and through
  the player fed HOST-format packets;
* ``TimedAgent`` (act() wall time + guard state) does not change the output.
"""
from __future__ import annotations

import dataclasses
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arena.agent_spec import build_light_agent
from arena.agents.base import Agent, InitInfo
from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.sim import DualSim
from player import player_bfm as player
from selfplay import gate
from selfplay.config import EnvConfig
from selfplay.deploy import FRAME_BUDGET_MS, GUARD_MODE, TimedAgent, build_deploy_agent
from selfplay.env import make_init_infos
from selfplay.guard import GuardConfig, pull_up_command

REPO = Path(__file__).resolve().parents[2]
SNAP_REL = "selfplay/out/sp-v4/pool/snap_000010000000.npz"
SNAP = REPO / SNAP_REL
pytestmark = pytest.mark.skipif(not SNAP.is_file(), reason=f"snapshot {SNAP_REL} not present")

FT = 0.3048
INIT = InitInfo(lat_deg=25.0, lon_deg=121.0, alt_ft=15000.0, psi_deg=90.0, speed_kts=300.0, sim_hz=60)


def _spec(guard: int = 1, extra: str = "") -> str:
    return f"selfplay:model={SNAP_REL},guard={guard}{extra}"


def _gate_agent(guard: bool):
    env = EnvConfig()
    task = {"round_seconds": 300.0, "action_curve": env.action_curve, "proxy_cone_deg": env.proxy_cone_deg}
    return gate._policy_agent(str(SNAP), task, dataclasses.asdict(GuardConfig()) if guard else None)


@pytest.fixture(scope="module")
def obs_seq() -> np.ndarray:
    """Canonical (pull-positive) obs stream of side a: 40 s of the guarded snapshot against a straight
    flyer in the HOST opening, then 150 ticks of a made-up low, fast descent (the guard takes over),
    then level flight again (it gives the stick back)."""
    cfg = ArenaConfig(round_seconds=300.0, opening_preset="host_1008")
    sim = DualSim(cfg)
    pa, pb = sim.reset(seed=11)
    ia, ib = make_init_infos(sim, cfg, pa, pb)
    me, opp = _gate_agent(True), StraightAgent()
    me.reset(0, ia)
    opp.reset(1, ib)
    rows = []
    for _ in range(40 * cfg.sim_hz):
        o = np.array(sim.icd_obs("a"), dtype=np.float64)
        rows.append(o)
        sim.step(np.asarray(me.act(o), dtype=np.float64), np.asarray(opp.act(sim.icd_obs("b")), dtype=np.float64))
    last = rows[-1].copy()
    for i in range(150):
        o = last.copy()
        o[2], o[8], o[14] = 60.0 / FT, 150.0 / FT, 3.0 + 0.01 * i  # 60 m up, 150 m/s down, 3 G
        rows.append(o)
    for _ in range(120):
        o = last.copy()
        o[2], o[8], o[14] = 3000.0 / FT, 0.0, 1.0
        rows.append(o)
    return np.asarray(rows)


def _as_host(canonical: np.ndarray) -> np.ndarray:
    """What the 10/08 HOST sends for this canonical obs: obs[14] in the raw JSBSim sign. Written out
    here on purpose, not via arena/host_obs.py (same rule as tests/test_host_gsign.py)."""
    host = np.array(canonical, dtype=np.float64, copy=True)
    host[14] = -host[14]
    return host


def _packet(values) -> bytes:
    return struct.pack("<26d", *[float(v) for v in values])


def _player(tmp_path: Path, spec: str):
    """A PlayerClient on loopback with the real spec path (build_light_agent). CMDs are captured in
    ``client.sent`` instead of sent; no start gate, so the first packet resets the agent."""
    log_dir = tmp_path / f"logs{len(list(tmp_path.glob('logs*')))}"
    args = player.parse_args(["--agent-spec", spec, "--bind-ip", "127.0.0.1", "--recv-port", "0",
                              "--log-dir", str(log_dir), "--stop-file", str(tmp_path / "STOP"), "--no-start-gate"])
    client = player.PlayerClient(args)
    client.sent = []
    client._send_cmd = lambda action, state: client.sent.append(np.array(action, dtype=np.float64))
    return client


def _feed(client, packets, start: float = 1000.0) -> None:
    for i, data in enumerate(packets):
        now = start + i / 60.0
        client._handle_obs_packet(now, now - start, data, 1.8e9 + i / 60.0)


class _ObsSpy(Agent):
    """Hands everything to ``inner`` and keeps the obs it was given."""

    def __init__(self, inner: Agent) -> None:
        self.inner, self.seen = inner, []

    def reset(self, side: int, init: InitInfo) -> None:
        self.inner.reset(side, init)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.seen.append(np.array(obs, dtype=np.float64, copy=True))
        return self.inner.act(obs)

    @property
    def mode(self) -> str:
        return self.inner.mode


# ---- the spec ------------------------------------------------------------


@pytest.mark.parametrize("side", [0, 1])
def test_spec_builds_and_both_seats_reset_and_act(side, obs_seq):
    agent = build_light_agent(_spec())
    agent.reset(side, INIT)
    for obs in obs_seq[:200]:
        cmd = np.asarray(agent.act(obs))
        assert cmd.shape == (4,) and np.all(np.isfinite(cmd))
        assert np.all(np.abs(cmd[:3]) <= 1.0) and 0.0 <= cmd[3] <= 1.0


def test_spec_fields_and_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a relative model is resolved from the repo root, not from the cwd
    assert type(build_light_agent(_spec(guard=0)).inner).__name__ == "PolicyAgent"
    assert type(build_light_agent(_spec(guard=1)).inner).__name__ == "GuardedAgent"
    assert type(build_light_agent(f"selfplay:model={SNAP}").inner).__name__ == "GuardedAgent"  # absolute path, guard defaults to 1
    with pytest.raises(ValueError, match="unknown config field"):
        build_light_agent(_spec(extra=",gaurd=1"))
    with pytest.raises(ValueError, match="model=<snapshot.npz> is required"):
        build_light_agent("selfplay:guard=1")
    with pytest.raises(ValueError, match="required"):
        build_light_agent("selfplay")
    with pytest.raises(FileNotFoundError):
        build_light_agent("selfplay:model=selfplay/out/nope.npz")


def test_spec_latency_log_is_written(tmp_path, obs_seq):
    out = tmp_path / "sub" / "lat.json"
    agent = build_light_agent(_spec(extra=f",latency_log={out.as_posix()}"))
    agent.reset(0, INIT)
    for obs in obs_seq[:30]:
        agent.act(obs)
    agent.reset(0, INIT)  # a round boundary rewrites the JSON
    assert json.loads(out.read_text(encoding="utf-8"))["n"] == 30


def test_deploy_path_imports_no_torch_sb3_or_gymnasium():
    code = ("import sys; from arena.agent_spec import build_light_agent; "
            f"a = build_light_agent({_spec()!r}); "
            "bad = [m for m in ('torch', 'stable_baselines3', 'gymnasium') if m in sys.modules]; "
            "print('BAD', bad)")
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("BAD []"), out.stdout


# ---- obs[14] sign through the real player path -----------------------------

LOW_G = 7.8  # canonical (agent-facing) G: unsaturated pull command, so the sign shows in the elevator


def _low_obs(canonical_g: float, obs_seq: np.ndarray) -> np.ndarray:
    """Canonical obs of a level, low aircraft (guard active), the given pull-positive G."""
    o = obs_seq[0].copy()
    o[2], o[3], o[8], o[14] = 50.0 / FT, 0.0, 0.0, canonical_g
    return o


def _check_guard_sign_through_player(tmp_path: Path, obs_seq: np.ndarray) -> None:
    """HOST packet with raw obs[14] = -7.8 (pulling 7.8 G), through PlayerClient -> selfplay agent:
    the policy/guard must see +7.8 and command the unsaturated pull of g = +7.8."""
    canonical = _low_obs(LOW_G, obs_seq)
    host = _as_host(canonical)
    assert host[14] == -LOW_G
    client = _player(tmp_path, _spec(guard=1))
    spy = client.agent = _ObsSpy(client.agent)
    try:
        _feed(client, [_packet(host)])
    finally:
        client.close()
    assert spy.seen[0][14] == LOW_G, f"agent saw obs[14]={spy.seen[0][14]}, HOST sent {host[14]}"
    want = pull_up_command(canonical, GuardConfig())
    assert -1.0 < want[1] < 0.0, "test setup: the guard's pull must be unsaturated for the sign to show"
    assert client.sent[0].tobytes() == want.tobytes(), f"elevator {client.sent[0][1]} != guard law {want[1]}"
    assert spy.mode == GUARD_MODE


def test_player_gives_policy_and_guard_pull_positive_g(tmp_path, obs_seq):
    _check_guard_sign_through_player(tmp_path, obs_seq)


def test_the_sign_test_catches_a_missing_negation(tmp_path, obs_seq, monkeypatch):
    """Counter-example: player without the host_obs conversion (the 10/08 bug) must fail the same check."""
    monkeypatch.setattr(player, "host_obs_to_agent_obs", lambda o: np.array(o, dtype=np.float64, copy=True))
    with pytest.raises(AssertionError, match=r"agent saw obs\[14\]=-7\.8, HOST sent -7\.8"):
        _check_guard_sign_through_player(tmp_path, obs_seq)


def test_policy_input_g_is_pull_positive_in_level_flight(tmp_path, obs_seq):
    """Level flight: raw -1 from the HOST, +1 for the agent (and the player CSV keeps the raw value)."""
    client = _player(tmp_path, _spec(guard=1))
    spy = client.agent = _ObsSpy(client.agent)
    level = _as_host(obs_seq[0])
    assert level[14] < 0.0, "test setup: arena level flight is about +1, so the HOST value is negative"
    try:
        _feed(client, [_packet(level)])
    finally:
        client.close()
    assert spy.seen[0][14] == obs_seq[0][14] > 0.0
    assert client.last_obs[14] == level[14] < 0.0
    assert spy.mode == ""


def test_player_mode_column_shows_the_guard(tmp_path, obs_seq):
    import csv

    client = _player(tmp_path, _spec(guard=1))
    packets = [_packet(_as_host(o)) for o in obs_seq[40 * 60 : 40 * 60 + 150]] + [_packet(_as_host(obs_seq[-1]))]
    try:
        _feed(client, packets)
    finally:
        client.close()
    with open(client.csv_path, newline="", encoding="utf-8") as f:
        modes = [r["mode"] for r in csv.DictReader(f)]
    assert modes[:150] == [GUARD_MODE] * 150 and modes[150] == ""


# ---- equivalence with the gate's agent --------------------------------------


@pytest.mark.parametrize("guard", [0, 1])
def test_spec_agent_is_bit_identical_to_the_gate_agent(guard, obs_seq):
    mine, ref = build_light_agent(_spec(guard=guard)), _gate_agent(bool(guard))
    mine.reset(0, INIT)
    ref.reset(0, INIT)
    a = np.array([mine.act(o) for o in obs_seq])
    b = np.array([ref.act(o) for o in obs_seq])
    assert a.tobytes() == b.tobytes()
    assert len({tuple(r) for r in a}) > 3, "the sequence must move the controls, or the check proves nothing"
    if guard:
        assert mine.guard_ticks == ref.guard_ticks >= 150


@pytest.mark.parametrize("guard", [0, 1])
def test_player_on_host_packets_is_bit_identical_to_the_gate_agent_on_arena_obs(guard, tmp_path, obs_seq):
    """HOST-format packets (raw G) -> player (negates) -> spec agent  ==  canonical obs -> gate agent."""
    client = _player(tmp_path, _spec(guard=guard))
    try:
        _feed(client, [_packet(_as_host(o)) for o in obs_seq])
    finally:
        client.close()
    ref = _gate_agent(bool(guard))
    ref.reset(0, player.make_init_info(obs_seq[0]))
    want = np.array([ref.act(o) for o in obs_seq])
    assert np.array(client.sent).tobytes() == want.tobytes()


# ---- TimedAgent ---------------------------------------------------------------


class _Count(Agent):
    """Returns a different command every call; ``guard_ticks`` grows on the calls in ``guard_on``."""

    def __init__(self, guard_on=()) -> None:
        self.n, self.guard_ticks, self.guard_on, self.resets = 0, 0, set(guard_on), 0

    def reset(self, side: int, init: InitInfo) -> None:
        self.n, self.guard_ticks, self.resets = 0, 0, self.resets + 1

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.n += 1
        if self.n in self.guard_on:
            self.guard_ticks += 1
        return np.array([0.1 * self.n, -0.1, 0.0, 0.5])


def test_timed_agent_counts_writes_json_and_keeps_the_output(tmp_path):
    out = tmp_path / "lat.json"
    timed, bare = TimedAgent(_Count(guard_on={2, 3}), str(out), label="x"), _Count(guard_on={2, 3})
    obs = np.zeros(26)
    obs[14] = 1.25
    timed.reset(0, INIT)
    bare.reset(0, INIT)
    modes = []
    for _ in range(5):
        assert timed.act(obs).tobytes() == bare.act(obs).tobytes()
        modes.append(timed.mode)
    assert modes == ["", GUARD_MODE, GUARD_MODE, "", ""] and timed.guard_ticks == 2
    timed.reset(1, INIT)  # a second round
    for _ in range(3):
        timed.act(obs)
    timed.close()
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["n"] == 8 and [r["n"] for r in s["rounds"]] == [5, 3]
    # _Count restarts its call counter on reset, so its guard calls 2 and 3 recur in round 2
    assert [r["guard_ticks"] for r in s["rounds"]] == [2, 2] and s["guard_ticks"] == 4
    assert s["rounds"][0]["first_obs14_agent_facing"] == 1.25
    for k in ("mean_ms", "p50_ms", "p99_ms", "max_ms"):
        assert 0.0 <= s[k] < 100.0
    assert s["p50_ms"] <= s["p99_ms"] <= s["max_ms"] and s["n_over_frame"] == 0
    assert s["frame_budget_ms"] == FRAME_BUDGET_MS


def test_timed_agent_counts_slow_acts_over_one_frame(tmp_path):
    import time

    class Slow(_Count):
        def act(self, obs):
            if self.n == 1:
                time.sleep(0.03)
            return super().act(obs)

    timed = TimedAgent(Slow(), str(tmp_path / "s.json"))
    timed.reset(0, INIT)
    for _ in range(4):
        timed.act(np.zeros(26))
    s = timed.summary()
    assert s["n"] == 4 and s["n_over_frame"] == 1 and s["max_ms"] >= 30.0


def test_timed_agent_without_log_path_writes_nothing_and_reset_reaches_inner(tmp_path):
    inner = _Count()
    timed = TimedAgent(inner)
    timed.reset(0, INIT)
    timed.act(np.zeros(26))
    timed.close()
    assert inner.resets == 1 and timed.mode == "" and list(tmp_path.iterdir()) == []
    assert TimedAgent(StraightAgent()).guard_ticks == 0


def test_build_deploy_agent_matches_the_gate_agent_through_the_wrapper(obs_seq):
    mine = build_deploy_agent(SNAP, guard=True)
    ref = _gate_agent(True)
    mine.reset(0, INIT)
    ref.reset(0, INIT)
    assert np.array([mine.act(o) for o in obs_seq]).tobytes() == np.array([ref.act(o) for o in obs_seq]).tobytes()
