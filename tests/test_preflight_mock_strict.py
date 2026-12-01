"""tools/preflight.py check 5, the strict dry run: the pure verdict on
mock_host.py's [SUMMARY] block (evaluate_mock_strict_summary).

The dry run now simulates the official match version's rule (organizer Q26,
confirmed by Q29 on 2026-10-10): after START only player_state == 2 CMDs
are applied (mock_host.py --strict-player-state --hold-init-s 1.5). The
check passes only if the mock ran in strict mode and rejected 0 CMDs after
START; a missing or repeated line, an unparseable value, another mode or a
nonzero count is FAIL (fail closed).

Pure function and static source checks only: no socket, no subprocess.
The test data is real mock_host.py stdout captured on 2026-10-10 (each
run: player ``--agent bfm_v0`` started first, mock_host started after the
player's [BOOT] line, same order as preflight):

- ``STRICT_HOLD15_STDOUT``: ``--duration 10 --hold-init-s 1.5
  --strict-player-state`` (the preflight's own arguments), complete stdout.
- ``STRICT_NO_HOLD_STDOUT``: ``--duration 3 --strict-player-state`` (START
  at once, so the player's state-1 handshake CMDs come after START);
  excerpt: the [BOOT]/[ROUND] lines and the whole [SUMMARY] block, verbatim.
- ``DEFAULT_HOLD15_STDOUT``: ``--duration 4 --hold-init-s 1.5`` (default
  mode, the 10/08 test version); same kind of excerpt.

Other cases are those texts with one line changed, built in the format
tools/mock_host.py main() prints its [SUMMARY] lines in.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import textwrap
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_preflight():
    """tools/ has no __init__.py, so load the script by path (same as
    tests/test_mock_host_player_state.py does for mock_host.py)."""
    spec = importlib.util.spec_from_file_location("preflight_under_test", PROJECT_ROOT / "tools" / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


preflight = _load_preflight()
evaluate = preflight.evaluate_mock_strict_summary

STRICT_HOLD15_STDOUT = """\
23:32:31 [BOOT] mock_host.py started, rounds=1, duration/round=10.0s, pause=2.5s, drop=0.0, hold_init_s=1.5, RUN_FPS=60, player_state=strict (Q26)
23:32:31 [BOOT] recv CMD on 127.0.0.1:8099 (30 bytes, expect tail=b'PLAYER_CMD')
23:32:31 [BOOT] send OBS to 127.0.0.1:8199 (208 bytes @ 60Hz)
23:32:31 [ROUND] ==== round 1/1 start ====
23:32:31 [HOST][TX #1] sent OBS to 127.0.0.1:8199 t=0.00s
23:32:31 [HOST][RX #1] from ('127.0.0.1', 50083) roll=+0.000 pitch=+0.000 yaw=+0.000 throttle=0.800 state=1 tail='PLAYER_CMD'
23:32:31 [HOST][TX #2] sent OBS to 127.0.0.1:8199 t=0.02s
23:32:31 [HOST][RX #2] from ('127.0.0.1', 50083) roll=+0.000 pitch=+0.000 yaw=+0.000 throttle=0.800 state=1 tail='PLAYER_CMD'
23:32:31 [HOST][TX #3] sent OBS to 127.0.0.1:8199 t=0.04s
23:32:31 [HOST][RX #3] from ('127.0.0.1', 50083) roll=+0.000 pitch=+0.000 yaw=+0.000 throttle=0.800 state=1 tail='PLAYER_CMD'
23:32:31 [HOST][TX #4] sent OBS to 127.0.0.1:8199 t=0.06s
23:32:31 [HOST][RX #4] from ('127.0.0.1', 50083) roll=+0.000 pitch=+0.000 yaw=+0.000 throttle=0.800 state=1 tail='PLAYER_CMD'
23:32:31 [HOST][TX #5] sent OBS to 127.0.0.1:8199 t=0.07s
23:32:31 [HOST][RX #5] from ('127.0.0.1', 50083) roll=+0.000 pitch=+0.000 yaw=+0.000 throttle=0.800 state=1 tail='PLAYER_CMD'
23:32:32 [HOST][RX #60] from ('127.0.0.1', 50083) roll=+0.000 pitch=+0.000 yaw=+0.000 throttle=0.800 state=1 tail='PLAYER_CMD'
23:32:32 [HOST][TX #60] sent OBS to 127.0.0.1:8199 t=1.00s
23:32:32 [ROUND] START at t=1.51s (hold-init over, aircraft moving)
23:32:33 [HOST][RX #120] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.162 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:33 [HOST][TX #120] sent OBS to 127.0.0.1:8199 t=2.01s
23:32:34 [HOST][RX #180] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.165 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:34 [HOST][TX #180] sent OBS to 127.0.0.1:8199 t=3.01s
23:32:35 [HOST][RX #240] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.168 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:35 [HOST][TX #240] sent OBS to 127.0.0.1:8199 t=4.02s
23:32:36 [HOST][RX #300] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.168 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:36 [HOST][TX #300] sent OBS to 127.0.0.1:8199 t=5.02s
23:32:37 [HOST][RX #360] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.166 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:37 [HOST][TX #360] sent OBS to 127.0.0.1:8199 t=6.04s
23:32:38 [HOST][RX #420] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.163 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:38 [HOST][TX #420] sent OBS to 127.0.0.1:8199 t=7.04s
23:32:39 [HOST][RX #480] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.159 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:39 [HOST][TX #480] sent OBS to 127.0.0.1:8199 t=8.06s
23:32:40 [HOST][RX #540] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.155 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:40 [HOST][TX #540] sent OBS to 127.0.0.1:8199 t=9.10s
23:32:41 [HOST][RX #600] from ('127.0.0.1', 50083) roll=-1.000 pitch=+0.153 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD'
23:32:41 ==================== SUMMARY ====================
23:32:41 [SUMMARY] rounds requested    : 1
23:32:41 [SUMMARY] OBS sent            : 594
23:32:41 [SUMMARY] OBS dropped (sim)   : 0
23:32:41 [SUMMARY] CMD recv            : 601
23:32:41 [SUMMARY] states seen (player_state values observed): [1, 2]
23:32:41 [SUMMARY] bad-size CMD packets: 0
23:32:41 [SUMMARY] unpack errors       : 0
23:32:41 [SUMMARY] bad-tail CMD packets: 0
23:32:41 [SUMMARY] player-state mode   : strict (Q26 text: after START only state 2 is applied)
23:32:41 [SUMMARY] CMD after START     : 508
23:32:41 [SUMMARY] CMD ignored after START: 0 (by state: {})
23:32:41 [SUMMARY] last applied CMD: roll=-1.000 pitch=+0.153 yaw=+0.000 throttle=1.000 state=2
23:32:41 [SUMMARY] last CMD: roll=-1.000 pitch=+0.153 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD' from=('127.0.0.1', 50083)
23:32:41 ==================================================
"""

STRICT_NO_HOLD_STDOUT = """\
23:32:56 [BOOT] mock_host.py started, rounds=1, duration/round=3.0s, pause=2.5s, drop=0.0, hold_init_s=0.0, RUN_FPS=60, player_state=strict (Q26)
23:32:56 [BOOT] recv CMD on 127.0.0.1:8099 (30 bytes, expect tail=b'PLAYER_CMD')
23:32:56 [BOOT] send OBS to 127.0.0.1:8199 (208 bytes @ 60Hz)
23:32:56 [ROUND] ==== round 1/1 start ====
23:32:56 [ROUND] START at t=0.00s (hold-init over, aircraft moving)
23:32:59 ==================== SUMMARY ====================
23:32:59 [SUMMARY] rounds requested    : 1
23:32:59 [SUMMARY] OBS sent            : 179
23:32:59 [SUMMARY] OBS dropped (sim)   : 0
23:32:59 [SUMMARY] CMD recv            : 182
23:32:59 [SUMMARY] states seen (player_state values observed): [1, 2]
23:32:59 [SUMMARY] bad-size CMD packets: 0
23:32:59 [SUMMARY] unpack errors       : 0
23:32:59 [SUMMARY] bad-tail CMD packets: 0
23:32:59 [SUMMARY] player-state mode   : strict (Q26 text: after START only state 2 is applied)
23:32:59 [SUMMARY] CMD after START     : 181
23:32:59 [SUMMARY] CMD ignored after START: 62 (by state: {1: 62})
23:32:59 [SUMMARY] last applied CMD: roll=-1.000 pitch=+0.168 yaw=+0.000 throttle=1.000 state=2
23:32:59 [SUMMARY] last CMD: roll=-1.000 pitch=+0.168 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD' from=('127.0.0.1', 61184)
23:32:59 ==================================================
"""

DEFAULT_HOLD15_STDOUT = """\
23:33:11 [BOOT] mock_host.py started, rounds=1, duration/round=4.0s, pause=2.5s, drop=0.0, hold_init_s=1.5, RUN_FPS=60, player_state=as measured 10/08 (any state applied)
23:33:11 [BOOT] recv CMD on 127.0.0.1:8099 (30 bytes, expect tail=b'PLAYER_CMD')
23:33:11 [BOOT] send OBS to 127.0.0.1:8199 (208 bytes @ 60Hz)
23:33:11 [ROUND] ==== round 1/1 start ====
23:33:13 [ROUND] START at t=1.51s (hold-init over, aircraft moving)
23:33:15 ==================== SUMMARY ====================
23:33:15 [SUMMARY] rounds requested    : 1
23:33:15 [SUMMARY] OBS sent            : 240
23:33:15 [SUMMARY] OBS dropped (sim)   : 0
23:33:15 [SUMMARY] CMD recv            : 241
23:33:15 [SUMMARY] states seen (player_state values observed): [1, 2]
23:33:15 [SUMMARY] bad-size CMD packets: 0
23:33:15 [SUMMARY] unpack errors       : 0
23:33:15 [SUMMARY] bad-tail CMD packets: 0
23:33:15 [SUMMARY] player-state mode   : as measured on the 10/08 HOST (every state is applied)
23:33:15 [SUMMARY] CMD after START     : 150
23:33:15 [SUMMARY] CMD ignored after START: 0 (by state: {})
23:33:15 [SUMMARY] last applied CMD: roll=-1.000 pitch=+0.168 yaw=+0.000 throttle=1.000 state=2
23:33:15 [SUMMARY] last CMD: roll=-1.000 pitch=+0.168 yaw=+0.000 throttle=1.000 state=2 tail='PLAYER_CMD' from=('127.0.0.1', 54345)
23:33:15 ==================================================
"""

# [SUMMARY] line prefixes (key plus mock_host.py's padding) of the three lines the check reads
MODE_LINE = "[SUMMARY] player-state mode   : "
AFTER_START_LINE = "[SUMMARY] CMD after START     : "
IGNORED_LINE = "[SUMMARY] CMD ignored after START: "


def _lines_with(text: str, prefix: str):
    return [line for line in text.splitlines() if prefix in line]


def _replace(text: str, prefix: str, new_value: str) -> str:
    """Swap the value of the one line containing ``prefix``, keeping the
    timestamp and the key exactly as mock_host.py printed them."""
    assert len(_lines_with(text, prefix)) == 1, prefix
    out = []
    for line in text.splitlines():
        if prefix in line:
            line = line[: line.index(prefix) + len(prefix)] + new_value
        out.append(line)
    return "\n".join(out) + "\n"


def _drop(text: str, prefix: str) -> str:
    assert len(_lines_with(text, prefix)) == 1, prefix
    return "\n".join(line for line in text.splitlines() if prefix not in line) + "\n"


# ---- the four required cases ------------------------------------------------

def test_strict_mode_with_zero_ignored_passes():
    ok, detail = evaluate(STRICT_HOLD15_STDOUT)
    assert ok, detail
    assert "strict" in detail
    assert "ignored=0" in detail
    assert "CMD after START=508" in detail


def test_strict_mode_with_60_state_1_cmds_ignored_fails():
    # the line mock_host.py prints when 60 state-1 CMDs came after START
    text = _replace(STRICT_HOLD15_STDOUT, IGNORED_LINE, "60 (by state: {1: 60})")
    assert _lines_with(text, IGNORED_LINE)[0].endswith("[SUMMARY] CMD ignored after START: 60 (by state: {1: 60})")
    ok, detail = evaluate(text)
    assert not ok
    assert "CMD ignored after START=60 (by state: {1: 60})" in detail
    assert "expected 0" in detail


def test_default_mode_fails_even_with_zero_ignored():
    """The 10/08 test version's rule applies every CMD, so its ignored=0
    says nothing about the official match HOST."""
    ok, detail = evaluate(DEFAULT_HOLD15_STDOUT)
    assert not ok
    assert "player-state mode='as measured on the 10/08 HOST (every state is applied)'" in detail
    assert "expected strict" in detail
    assert "CMD ignored after START" not in detail  # the count itself was fine; only the mode failed


@pytest.mark.parametrize(
    "prefix, key",
    [
        (MODE_LINE, "player-state mode"),
        (IGNORED_LINE, "CMD ignored after START"),
        (AFTER_START_LINE, "CMD after START"),
    ],
)
def test_a_missing_summary_line_fails(prefix, key):
    """The [BOOT] line still says ``player_state=strict (Q26)``; only a
    [SUMMARY] line counts."""
    text = _drop(STRICT_HOLD15_STDOUT, prefix)
    assert "player_state=strict (Q26)" in text
    ok, detail = evaluate(text)
    assert not ok
    assert detail == f"mock_host [SUMMARY] line {key!r} missing"


# ---- more fail-closed cases ---------------------------------------------------

def test_real_strict_run_without_hold_fails():
    """Real run: START at once, so the about one second of state-1
    handshake CMDs came after START and were rejected."""
    ok, detail = evaluate(STRICT_NO_HOLD_STDOUT)
    assert not ok
    assert "CMD ignored after START=62 (by state: {1: 62})" in detail


def test_a_single_ignored_cmd_fails():
    """The threshold is 0, not "fewer than a whole handshake's 60": one
    rejected state-1 CMD after START is already a FAIL."""
    text = _replace(STRICT_HOLD15_STDOUT, IGNORED_LINE, "1 (by state: {1: 1})")
    assert _lines_with(text, IGNORED_LINE)[0].endswith("[SUMMARY] CMD ignored after START: 1 (by state: {1: 1})")
    ok, detail = evaluate(text)
    assert not ok
    assert "CMD ignored after START=1 (by state: {1: 1})" in detail
    assert "expected 0" in detail


@pytest.mark.parametrize("host_out", ["", "(timeout waiting for subprocess)", None])
def test_no_summary_at_all_fails_naming_every_line(host_out):
    ok, detail = evaluate(host_out)
    assert not ok
    for key in ("player-state mode", "CMD after START", "CMD ignored after START"):
        assert f"line {key!r} missing" in detail


@pytest.mark.parametrize(
    "prefix, bad_value",
    [
        (IGNORED_LINE, "zero (by state: {})"),
        (IGNORED_LINE, "-1 (by state: {})"),
        (AFTER_START_LINE, "many"),
        (AFTER_START_LINE, "508 CMDs"),
    ],
)
def test_an_unparseable_count_fails(prefix, bad_value):
    ok, detail = evaluate(_replace(STRICT_HOLD15_STDOUT, prefix, bad_value))
    assert not ok
    assert "could not be parsed as a count" in detail
    assert repr(bad_value) in detail


def test_a_repeated_summary_block_fails():
    ok, detail = evaluate(STRICT_HOLD15_STDOUT + STRICT_HOLD15_STDOUT)
    assert not ok
    for key in ("player-state mode", "CMD after START", "CMD ignored after START"):
        assert f"line {key!r} appears 2 times" in detail


def test_zero_cmd_after_start_fails():
    """No CMD reached the mock after START: "0 ignored" proves nothing."""
    text = _replace(STRICT_HOLD15_STDOUT, AFTER_START_LINE, "0")
    ok, detail = evaluate(text)
    assert not ok
    assert "CMD after START=0" in detail


def test_mode_must_be_the_word_strict():
    text = _replace(STRICT_HOLD15_STDOUT, MODE_LINE, "strictly as measured on the 10/08 HOST")
    ok, detail = evaluate(text)
    assert not ok
    assert "expected strict" in detail


def test_a_third_unknown_mode_fails():
    """An allow-list ("must be strict"), not a block-list of the default
    mode: a mode string unlike both of mock_host.py's modes fails too."""
    text = _replace(STRICT_HOLD15_STDOUT, MODE_LINE, "lenient (custom)")
    ok, detail = evaluate(text)
    assert not ok
    assert "player-state mode='lenient (custom)'" in detail
    assert "expected strict" in detail
    assert "CMD ignored after START" not in detail  # the count was 0; only the mode failed


# ---- wiring (static source check, nothing is run) ----------------------------

def test_check_5_runs_the_strict_mock_and_uses_the_verdict():
    """Check 5 must start mock_host with --strict-player-state and
    --hold-init-s 1.5, and must call evaluate_mock_strict_summary: the
    tests above only judge the verdict function itself."""
    args = preflight.MOCK_HOST_ARGS
    assert "--strict-player-state" in args
    assert args.count("--hold-init-s") == 1
    i = args.index("--hold-init-s")
    assert args[i + 1 : i + 2] == ["1.5"]

    tree = ast.parse(textwrap.dedent(inspect.getsource(preflight.check_mock_host_handshake)))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "evaluate_mock_strict_summary" in called
    # and the mock_host command it builds uses the MOCK_HOST_ARGS checked above
    assert "MOCK_HOST_ARGS" in {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
