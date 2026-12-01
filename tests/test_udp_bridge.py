"""T10 (docs/arena-spec.md §6): UDPBridgeAgent drives the unmodified
player1_Loadmodel.py through one short round against StraightAgent, and the
handshake reaches player_state == 2 (docs/udp-selftest.md player_state
0->1->2 rule: state=1 on first valid lat/lon, state=2 once packet_count>60).

Spawns player1_Loadmodel.py as a real subprocess (cwd=AirCombat_Train_Test,
required for its relative model path) since this exercises the real UDP
protocol end to end, not a mock. Round length is shortened via ArenaConfig
to keep the test fast; the protocol/handshake behavior does not depend on
round length.
"""
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arena.agents.straight import StraightAgent
from arena.agents.udp_bridge import UDPBridgeAgent
from arena.config import ArenaConfig
from arena.match import run_round
from arena.paths import AIRCOMBAT_DIR, PLAYER1_LOADMODEL_PATH, VENV_PYTHON


def _wait_for_boot(log_path: Path, timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if "Model loaded successfully" in text:
                return
        time.sleep(0.2)
    raise TimeoutError(f"player1_Loadmodel.py did not report boot within {timeout_s}s")


def _kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


@pytest.mark.skipif(not PLAYER1_LOADMODEL_PATH.exists(), reason="player1_Loadmodel.py not found")
@pytest.mark.skipif(not VENV_PYTHON.exists(), reason=".venv python not found")
def test_t10_udp_bridge_drives_unmodified_player1(tmp_path):
    log_path = tmp_path / "player1.log"
    proc = None
    # timeout_s raised from the default 5.0s (test-only override, arena/ source
    # untouched): under heavy CPU contention player1_Loadmodel.py's per-tick
    # response can lag well past 5s (model inference competing for CPU with
    # the load), which would otherwise raise a spurious socket.timeout in
    # this lockstep bridge and fail the test for a reason unrelated to actual
    # protocol correctness.
    bridge = UDPBridgeAgent(timeout_s=20.0)
    try:
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                [str(VENV_PYTHON), "-u", str(PLAYER1_LOADMODEL_PATH.name)],
                cwd=str(AIRCOMBAT_DIR),
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
        _wait_for_boot(log_path, timeout_s=60.0)

        cfg = ArenaConfig(round_seconds=2.0)  # short: handshake only needs >60 packets (~1s @ 60Hz)
        csv_path = tmp_path / "round.csv"
        result = run_round(cfg, bridge, StraightAgent(), seed=0, csv_path=csv_path)

        assert result.reason in ("timeout", "crash", "collision", "kill", "void")
        assert bridge.last_player_state == 2.0

        rows = csv_path.read_text(encoding="utf-8").splitlines()
        expected_ticks = int(cfg.round_seconds * cfg.sim_hz)
        assert len(rows) - 1 >= expected_ticks - 2  # header + one row/tick, 1:1 send/recv per tick
    finally:
        bridge.close()
        if proc is not None:
            _kill_tree(proc.pid)
