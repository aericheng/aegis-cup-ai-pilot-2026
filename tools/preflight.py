"""preflight.py -- Competition-day self-check for player/player_bfm.py.

Run before leaving for the venue and again on-site, *without* needing the
official host present or reachable (item 5 below simulates the host locally
with tools/mock_host.py -- see docs/finals-day-sop.md §1 "前一晚 checklist").
Every check prints one line, ``[PASS]``/``[FAIL]``/``[WARN]``, plus a
short detail. Exit code is non-zero iff at least one check is FAIL (WARN
never fails the run -- used only for the powercfg check, which cannot always
be resolved and is explicitly allowed to degrade to WARN per the task brief).

Usage (run from the project root; must use the project's own venv so the
package-version checks reflect what will actually run on match day):

    .venv/Scripts/python.exe tools/preflight.py

Checks, in order:
  1. Python interpreter version (expect 3.10.x -- docs/env-setup.md).
  2. Key package versions (jsbsim 1.3.1 / gymnasium 1.0.0 /
     stable-baselines3 2.4.0 / torch, pinned versions per docs/env-setup.md
     "實際安裝結果"). NOTE: none of these are actually imported by
     ``player.player_bfm`` at runtime for any of the rule-based agents
     (bfm_v0/bfm_v1/straight only touch numpy -- verified by grepping
     arena/agents/{bfm_v0,bfm_v1,base,safety,straight,directions}.py and
     arena/geometry.py, 2026-09-24, bfm_v1 rechecked 2026-09-29);
     they're checked anyway as a whole-venv integrity signal in case the
     machine/venv was rebuilt or touched between now and match day.
  3. ``player.player_bfm`` importable with the expected public surface.
  4. UDP port 8199 (the OBS listen port, ``player_bfm.DEFAULT_RECV_PORT``)
     is free to bind.
  5. End-to-end handshake, the standard dry run (docs/player-client.md §2
     "先跑一次乾跑"): spawn `python -m player` for 11s, wait for its
     [BOOT] log line (recv socket bound), then run tools/mock_host.py
     --duration 10 --hold-init-s 1.5 --strict-player-state against it on
     loopback (the official match version's rule, organizer Q26 confirmed
     by Q29 on 2026-10-10: after START only player_state=2 CMDs are
     applied), same pattern as tests/test_player_client.py::test_a1_*.
     Require last player_state==2.0, 0 unpack errors, 0 bad-size OBS and
     OBS recv>=400 from the player's log, plus, from mock_host's [SUMMARY]
     (evaluate_mock_strict_summary, fail closed): player-state mode strict,
     CMD after START > 0 and 0 CMD ignored after START.
  6. Free disk space on the project's drive (for per-round .log/.csv
     files under player/logs/).
  7. Active Windows power plan, read-only via ``powercfg /getactivescheme``
     (never changes settings; WARN, not FAIL, if it can't be determined --
     e.g. non-Windows, powercfg missing, or a locale/encoding surprise).
  8. Named agent preset ``V1_BASE_0929b`` (arena/agent_spec.py NAMED_SPECS,
     the current finals control law, docs/finals-day-sop.md): builds via
     ``build_light_agent``, checks every overridden BfmV1Config field has
     the expected value, every other v1 scaffold switch is still False, and
     one synthetic ``act()`` call returns 4 finite values.
  9. Finals candidate spec (``korea_gylee20k_rg`` = the Korean 1st-place PPO actor gylee_20k
     inside RamGuardWrapper, NO SafetyWrapper, all defaults; 2026-11-02, before that
     ``safe_korea_gylee20k_rg``): builds the exact match-day ``--agent-spec`` string
     (``FINALS_CANDIDATE_SPEC``) and requires the wrapper chain RamGuardWrapper -> KoreaPPOAgent
     (an outer SafetyWrapper is a FAIL that names it), KoreaPPOConfig model gylee20k with
     throttle_history_scale "unit" (origin_mode default), the gylee20k weights file, and
     RamGuardConfig equal to its defaults (exact values and types); then 13 act() calls on a
     slowly changing synthetic obs (3 policy decisions, so the action history is pushed and
     advanced twice) must return 4 finite values in [-1, 1] with throttle in [0, 1].
     ``FALLBACK_SAFE_KOREA_SPEC`` (the 2026-11-01 candidate, first fallback), ``FALLBACK_A150_SPEC``
     (second fallback) and ``FALLBACK_B150_SPEC`` (third fallback) are not checked here;
     tests/test_preflight_finals_candidate.py and tests/test_launchers.py pin them.
 10. Korean weights of the candidate (models/opponents/korea/gylee_20k.npz, the path
     arena.agents.korea_weights.KOREA_MODELS["gylee20k"]): file present, sha256 equal to its
     SHA256SUMS line and to ``KOREA_CANDIDATE_NPZ_SHA256``, loads with ``KoreaPolicyWeights``
     (np.load allow_pickle=False, no torch); then a fresh interpreter times the cold
     import of arena.agent_spec plus building the candidate and the detail prints the seconds.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RECV_PORT = 8199  # must match player.player_bfm.DEFAULT_RECV_PORT

# (import name, pip/dist name, expected version or None to skip the pin)
EXPECTED_PACKAGES: List[Tuple[str, str, Optional[str]]] = [
    ("jsbsim", "jsbsim", "1.3.1"),
    ("gymnasium", "gymnasium", "1.0.0"),
    ("stable_baselines3", "stable-baselines3", "2.4.0"),
    ("torch", "torch", None),  # presence/importability only, no version pin
]

MIN_FREE_BYTES_FAIL = 1 * 1024 ** 3  # 1 GiB -- below this, refuse to say "ready"
MIN_FREE_BYTES_WARN = 5 * 1024 ** 3  # 5 GiB -- comfortable headroom for a full day of logs

_SUMMARY_RE = re.compile(r"\[SUMMARY\]\s*([\w \-()]+?)\s*:\s*(.+)$")

# Check 5, the standard dry run (docs/player-client.md §2 "先跑一次乾跑").
# --strict-player-state: the official match version's rule (organizer Q26,
# confirmed by Q29 on 2026-10-10): after START only player_state == 2 CMDs
# are applied. --hold-init-s 1.5: START comes 1.5 s into the round, after the
# player's normal 0->1->2 handshake (state 2 from its 61st packet, about
# 1.0 s), like a real INIT -> START. mock_host's --duration counts from the
# round's first packet and includes the hold (tools/mock_host.py send_loop),
# so the round is still 10 s / about 600 OBS, and the player's 11 s (counted
# from just before its [BOOT] line) still covers it.
MOCK_HOST_ARGS = ["--duration", "10", "--hold-init-s", "1.5", "--strict-player-state"]
PLAYER_DURATION_S = "11"
PLAYER_BOOT_TIMEOUT_S = 20.0

Results: List[Tuple[str, str, str]] = []  # (name, status, detail)


def record(name: str, status: str, detail: str = "") -> None:
    Results.append((name, status, detail))
    line = f"[{status}] {name}"
    if detail:
        line += f" -- {detail}"
    print(line, flush=True)


# ---------------------------------------------------------------------------
# 1. Python version
# ---------------------------------------------------------------------------
def check_python_version() -> None:
    v = sys.version_info
    detail = f"running {v.major}.{v.minor}.{v.micro} ({sys.executable})"
    if (v.major, v.minor) == (3, 10):
        record("python version", "PASS", detail)
    else:
        record("python version", "FAIL", detail + " -- expected 3.10.x per docs/env-setup.md")


# ---------------------------------------------------------------------------
# 2. Key package versions
# ---------------------------------------------------------------------------
def _package_version(import_name: str) -> Optional[str]:
    try:
        mod = __import__(import_name)
    except Exception as e:  # noqa: BLE001 -- want any import failure, not just ImportError
        raise RuntimeError(f"import failed: {e!r}") from e
    v = getattr(mod, "__version__", None)
    if v is not None:
        return str(v)
    try:
        from importlib.metadata import version as _dist_version

        return _dist_version(import_name)
    except Exception:
        return None


def check_packages() -> None:
    for import_name, dist_name, expected in EXPECTED_PACKAGES:
        try:
            got = _package_version(import_name)
        except RuntimeError as e:
            record(f"package {dist_name}", "FAIL", str(e))
            continue

        if got is None:
            record(f"package {dist_name}", "WARN", "imported OK but version could not be determined")
            continue

        if expected is None:
            extra = ""
            if import_name == "torch":
                try:
                    import torch  # noqa: PLC0415

                    extra = f", cuda available={torch.cuda.is_available()}"
                except Exception:
                    pass
            record(f"package {dist_name}", "PASS", f"{got}{extra}")
        elif got == expected:
            record(f"package {dist_name}", "PASS", got)
        else:
            record(f"package {dist_name}", "FAIL", f"got {got}, expected {expected} (docs/env-setup.md)")


# ---------------------------------------------------------------------------
# 3. player.player_bfm importable
# ---------------------------------------------------------------------------
def check_player_module() -> None:
    try:
        from player import player_bfm  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        record("player_bfm import", "FAIL", f"import failed: {e!r}")
        return

    missing = [
        attr
        for attr in ("PlayerClient", "parse_args", "main", "AGENT_FACTORIES", "DEFAULT_RECV_PORT")
        if not hasattr(player_bfm, attr)
    ]
    if missing:
        record("player_bfm import", "FAIL", f"module missing expected attrs: {missing}")
        return

    agents = sorted(player_bfm.AGENT_FACTORIES)
    required = {"bfm_v0", "straight"}  # match baseline + fallback; newer agents may be added
    if not required <= set(agents):
        record("player_bfm import", "FAIL", f"--agent choices missing {sorted(required - set(agents))}: {agents}")
        return

    if player_bfm.DEFAULT_RECV_PORT != RECV_PORT:
        record(
            "player_bfm import", "FAIL",
            f"DEFAULT_RECV_PORT={player_bfm.DEFAULT_RECV_PORT} != preflight's RECV_PORT={RECV_PORT} "
            "(this script's constant is stale, fix tools/preflight.py)",
        )
        return

    record("player_bfm import", "PASS", f"agents={agents}, recv-port default={player_bfm.DEFAULT_RECV_PORT}")


# ---------------------------------------------------------------------------
# 4. UDP port 8199 bindable
# ---------------------------------------------------------------------------
def check_udp_port_bind() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Deliberately no SO_REUSEADDR: we want to know if the port is
        # genuinely free, not merely "free enough to share".
        sock.bind(("0.0.0.0", RECV_PORT))
        record("UDP port bind", "PASS", f"0.0.0.0:{RECV_PORT} bound and released OK")
    except OSError as e:
        record(
            "UDP port bind", "FAIL",
            f"cannot bind 0.0.0.0:{RECV_PORT}: {e!r} -- another player_bfm.py/mock_host.py already "
            "running? check with: netstat -ano | findstr {}".format(RECV_PORT),
        )
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# 5. Standard dry run: mock_host.py --strict-player-state --hold-init-s 1.5
#    for 10s; player reaches player_state==2 with 0 unpack errors, and the
#    mock rejects 0 of its CMDs after START
# ---------------------------------------------------------------------------
def _parse_summary(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = _SUMMARY_RE.search(line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _summary_values(text: str) -> Dict[str, List[str]]:
    """Every ``[SUMMARY] key : value`` line in ``text``, keeping all values
    of a key in order (``_parse_summary`` keeps only the last one)."""
    out: Dict[str, List[str]] = {}
    for line in text.splitlines():
        m = _SUMMARY_RE.search(line)
        if m:
            out.setdefault(m.group(1).strip(), []).append(m.group(2).strip())
    return out


_MOCK_MODE_KEY = "player-state mode"
_MOCK_AFTER_START_KEY = "CMD after START"
_MOCK_IGNORED_KEY = "CMD ignored after START"


def evaluate_mock_strict_summary(host_out: str) -> Tuple[bool, str]:
    """Judge mock_host.py's stdout ([SUMMARY] block) for the strict dry run.

    Pure: text in, verdict out -- no socket, no subprocess. The lines it
    reads are printed by tools/mock_host.py main()'s summary:
      ``[SUMMARY] player-state mode   : strict (Q26 text: ...)`` (the
      default mode prints ``as measured on the 10/08 HOST ...`` instead),
      ``[SUMMARY] CMD after START     : <n>``,
      ``[SUMMARY] CMD ignored after START: <n> (by state: {...})``.

    PASS only if every one of these holds:
      - the ``player-state mode`` line appears exactly once and its first
        word is ``strict`` (mock_host.py --strict-player-state);
      - the ``CMD ignored after START`` line appears exactly once and its
        leading count is 0;
      - the ``CMD after START`` line appears exactly once and its count is
        above 0 (with no CMD after START, "0 ignored" proves nothing).
    Anything else -- a missing or repeated line, a value that does not
    parse, another mode, a nonzero ignored count -- is FAIL (fail closed).

    Returns ``(ok, detail)``: on PASS a one-line summary that says strict
    and ignored=0; on FAIL every failed item, joined by "; ".
    """
    values = _summary_values(host_out if isinstance(host_out, str) else "")
    problems: List[str] = []

    def _single(key: str) -> Optional[str]:
        got = values.get(key, [])
        if not got:
            problems.append(f"mock_host [SUMMARY] line {key!r} missing")
            return None
        if len(got) > 1:
            problems.append(f"mock_host [SUMMARY] line {key!r} appears {len(got)} times (expected once): {got!r}")
            return None
        return got[0]

    mode = _single(_MOCK_MODE_KEY)
    if mode is not None and mode.split()[:1] != ["strict"]:
        problems.append(f"player-state mode={mode!r} (expected strict: mock_host.py --strict-player-state)")

    after_start: Optional[int] = None
    raw_after = _single(_MOCK_AFTER_START_KEY)
    if raw_after is not None:
        if re.fullmatch(r"\d+", raw_after):
            after_start = int(raw_after)
            if after_start == 0:
                problems.append("CMD after START=0 (expected > 0: no CMD reached mock_host after START)")
        else:
            problems.append(f"CMD after START={raw_after!r} could not be parsed as a count")

    raw_ignored = _single(_MOCK_IGNORED_KEY)
    if raw_ignored is not None:
        m = re.match(r"(\d+)(?:\s|$)", raw_ignored)
        if m is None:
            problems.append(f"CMD ignored after START={raw_ignored!r} could not be parsed as a count")
        elif int(m.group(1)) != 0:
            problems.append(
                f"CMD ignored after START={raw_ignored} (expected 0: the official match HOST rejects these "
                "CMDs; state 1 means the 0->1->2 handshake had not finished at START)"
            )

    if problems:
        return False, "; ".join(problems)
    return True, f"mock_host mode=strict, CMD after START={after_start}, ignored=0"


def _wait_for_player_boot(log_dir: Path, proc: subprocess.Popen, timeout_s: float) -> Optional[str]:
    """Block until the player's own log shows its ``[BOOT]`` line, written
    only after ``PlayerClient.__init__`` has bound the recv socket. Returns
    None once it is there, otherwise why not (the player exited first, or
    the timeout passed). Replaces a fixed 0.5 s sleep for the same reason as
    tests/test_player_client.py ``_wait_for_player_boot``: under load the
    player's startup can take longer, and with --hold-init-s 1.5 a player
    that misses the first half second of the hold finishes its handshake
    after START, so the strict mock would reject its state-1 CMDs."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for path in sorted(log_dir.glob("player_bfm_*.log")):
            try:
                if "[BOOT]" in path.read_text(encoding="utf-8", errors="replace"):
                    return None
            except OSError:
                pass
        if proc.poll() is not None:
            return f"player exited (rc={proc.returncode}) before writing [BOOT] to {log_dir}"
        time.sleep(0.02)
    return f"player did not write [BOOT] to {log_dir} within {timeout_s:.0f}s"


def _kill_by_pid(proc: subprocess.Popen, label: str) -> None:
    """Force-kill strictly by the PID we ourselves recorded -- never by name
    (see docs/udp-selftest.md known-pitfall #3 / CLAUDE.md 誤殺 process
    lesson). Only called on processes this function spawned."""
    if proc.poll() is None:
        print(f"[INFO] {label} still alive after wait, killing PID {proc.pid} (exact PID only)", flush=True)
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def check_mock_host_handshake() -> None:
    with tempfile.TemporaryDirectory(prefix="preflight_player_logs_") as tmp:
        log_dir = Path(tmp)
        player_cmd = [
            sys.executable, "-u", "-m", "player", "--agent", "bfm_v0", "--duration", PLAYER_DURATION_S,
            "--log-dir", str(log_dir),
        ]
        player_proc = subprocess.Popen(
            player_cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print(f"[INFO] spawned player PID {player_proc.pid}: {' '.join(player_cmd)}", flush=True)

        host_proc = None
        host_out = player_out = ""
        boot_problem: Optional[str] = None
        try:
            # Official SOP order: the player is up (recv socket bound) before
            # the host sends its first packet -- see _wait_for_player_boot.
            boot_problem = _wait_for_player_boot(log_dir, player_proc, PLAYER_BOOT_TIMEOUT_S)
            if boot_problem is None:
                host_cmd = [sys.executable, "-u", "tools/mock_host.py"] + MOCK_HOST_ARGS
                host_proc = subprocess.Popen(
                    host_cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                print(f"[INFO] spawned mock_host PID {host_proc.pid}: {' '.join(host_cmd)}", flush=True)

                host_out, _ = host_proc.communicate(timeout=20)
                print(f"[INFO] mock_host PID {host_proc.pid} exited on its own (--duration elapsed), rc={host_proc.returncode}", flush=True)
                player_out, _ = player_proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            host_out = player_out = "(timeout waiting for subprocess)"
        finally:
            _kill_by_pid(player_proc, "player")
            if host_proc is not None:
                _kill_by_pid(host_proc, "mock_host")

        if boot_problem is not None:
            try:
                player_out, _ = player_proc.communicate(timeout=5)
            except Exception:  # noqa: BLE001 -- best effort, only for the FAIL detail
                player_out = "(could not read player output)"
            record("mock_host handshake", "FAIL", f"{boot_problem}; player output: {player_out!r}")
            return
        if host_proc is None or host_proc.returncode != 0:
            record("mock_host handshake", "FAIL", f"mock_host.py exit code != 0: {host_out!r}")
            return
        if player_proc.returncode != 0:
            record("mock_host handshake", "FAIL", f"player exit code != 0: {player_out!r}")
            return

        log_matches = sorted(log_dir.glob("player_bfm_*.log"))
        if not log_matches:
            record("mock_host handshake", "FAIL", f"no player_bfm_*.log written to {log_dir}")
            return
        summary = _parse_summary(log_matches[-1].read_text(encoding="utf-8"))

        problems = []
        if summary.get("last player_state") != "2.0":
            problems.append(f"last player_state={summary.get('last player_state')!r} (expected 2.0)")
        if summary.get("unpack errors") != "0":
            problems.append(f"unpack errors={summary.get('unpack errors')!r} (expected 0)")
        if summary.get("bad-size OBS") != "0":
            problems.append(f"bad-size OBS={summary.get('bad-size OBS')!r} (expected 0)")
        try:
            n_recv = int(summary.get("OBS recv", "0"))
        except ValueError:
            n_recv = 0
        if n_recv < 400:
            problems.append(f"OBS recv={n_recv} (expected close to 600 over 10s @60Hz)")
        strict_ok, strict_detail = evaluate_mock_strict_summary(host_out)
        if not strict_ok:
            problems.append(strict_detail)

        if problems:
            record("mock_host handshake", "FAIL", "; ".join(problems))
        else:
            record(
                "mock_host handshake", "PASS",
                f"OBS recv={summary.get('OBS recv')}, CMD sent={summary.get('CMD sent')}, "
                f"hold={summary.get('hold ticks')}, state reached 2.0, 0 unpack/bad-size errors; {strict_detail}",
            )


# ---------------------------------------------------------------------------
# 6. Disk space
# ---------------------------------------------------------------------------
def check_disk_space() -> None:
    try:
        usage = shutil.disk_usage(str(PROJECT_ROOT))
    except OSError as e:
        record("disk space", "WARN", f"could not stat {PROJECT_ROOT}: {e!r}")
        return

    free_gib = usage.free / 1024 ** 3
    detail = f"{free_gib:.1f} GiB free on {PROJECT_ROOT.drive or PROJECT_ROOT}"
    if usage.free < MIN_FREE_BYTES_FAIL:
        record("disk space", "FAIL", detail + f" (below {MIN_FREE_BYTES_FAIL / 1024**3:.0f} GiB floor)")
    elif usage.free < MIN_FREE_BYTES_WARN:
        record("disk space", "WARN", detail + f" (below {MIN_FREE_BYTES_WARN / 1024**3:.0f} GiB comfort margin)")
    else:
        record("disk space", "PASS", detail)


# ---------------------------------------------------------------------------
# 7. Power plan (read-only)
# ---------------------------------------------------------------------------
def check_power_plan() -> None:
    try:
        proc = subprocess.run(
            ["powercfg", "/getactivescheme"], capture_output=True, timeout=10,
        )
    except Exception as e:  # noqa: BLE001 -- FileNotFoundError, TimeoutExpired, etc.
        record("power plan", "WARN", f"could not run powercfg: {e!r} (check manually: Settings > Power & sleep)")
        return

    if proc.returncode != 0:
        record("power plan", "WARN", f"powercfg exited {proc.returncode}, could not determine active scheme")
        return

    text = None
    for enc in ("utf-8", "cp950", "cp1252"):
        try:
            text = proc.stdout.decode(enc).strip()
            break
        except UnicodeDecodeError:
            continue
    if not text:
        text = proc.stdout.decode("ascii", errors="replace").strip()

    record(
        "power plan", "PASS",
        f"{text} -- confirm manually this is NOT a sleep/hibernate-on-timeout plan before the match; "
        "on the ASUS finals laptop also check Armoury Crate is on Turbo (not visible here) "
        "(read-only check, did not change anything)",
    )


# ---------------------------------------------------------------------------
# 8. V1_BASE_0929b named preset (arena/agent_spec.py NAMED_SPECS) resolves to
#    the finalized control law and produces a usable agent
# ---------------------------------------------------------------------------
_V1_BASE_0929B_EXPECT: Dict[str, object] = {
    "merge_break_v1": True,
    "merge_lag_v1": True,
    "elev_g_kp": 0.3,
    "alt_no_dive_m": 1800.0,
    "alt_hard_climb_m": 1500.0,
    "merge_break_warning_s": 6.0,
    "merge_break_safety_radius_m": 150.0,
    "g_loop_v3": True,
}
_V1_BASE_0929B_EXPECT_OFF = ("g_loop_v1", "g_loop_v2", "far_throttle_v1", "coarse_lead_v1", "use_rudder")


def check_v1_base_0929b_preset() -> None:
    try:
        from arena.agent_spec import build_light_agent  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        record("V1_BASE_0929b preset", "FAIL", f"import arena.agent_spec failed: {e!r}")
        return

    try:
        agent = build_light_agent("V1_BASE_0929b")
    except Exception as e:  # noqa: BLE001
        record("V1_BASE_0929b preset", "FAIL", f"build_light_agent('V1_BASE_0929b') failed: {e!r}")
        return

    cfg = agent._core.cfg
    problems = []
    for field, expected in _V1_BASE_0929B_EXPECT.items():
        got = getattr(cfg, field, None)
        if got != expected:
            problems.append(f"{field}={got!r} (expected {expected!r})")
    for field in _V1_BASE_0929B_EXPECT_OFF:
        got = getattr(cfg, field, None)
        if got is not False:
            problems.append(f"{field}={got!r} (expected False)")
    if problems:
        record("V1_BASE_0929b preset", "FAIL", "; ".join(problems))
        return

    # Synthetic OBS packet, same shape/values as tests/test_agent_spec.py's
    # equivalence test -- just needs to be a plausible mid-flight state so
    # act() runs its full control law without dividing by zero etc.
    obs = np.zeros(26)
    obs[0], obs[1], obs[2] = 23.0, 121.0, 15000.0
    obs[6], obs[12], obs[13], obs[14] = 570.0, 570.0, 570.0, 1.0
    obs[20], obs[21], obs[22] = 23.01, 121.01, 15500.0
    try:
        agent.reset(0, None)
        action = np.asarray(agent.act(obs), dtype=np.float64)
    except Exception as e:  # noqa: BLE001
        record("V1_BASE_0929b preset", "FAIL", f"reset()/act() raised: {e!r}")
        return

    if action.shape != (4,) or not np.all(np.isfinite(action)):
        record("V1_BASE_0929b preset", "FAIL", f"act() returned {action.tolist()!r} (expected 4 finite values)")
        return

    record("V1_BASE_0929b preset", "PASS", f"cfg matches NAMED_SPECS, act()={action.tolist()}")


# ---------------------------------------------------------------------------
# 9. Finals candidate spec. History: M60 adopted 2026-10-16, look_ahead_s=8 added 2026-10-20 (M60L8), 2026-10-21
#    B150 (evidence runs/b150-validation-2026-10-21/, runs/b150-host-player-2026-10-21/,
#    runs/b150-r6g-confirm-2026-10-21/; PREREG runs/v3-3-gated-gi-2026-10-16-windows/PREREG.md section 6 item 5),
#    2026-10-25 A150 (decision runs/g2-confirm-2026-10-25/REPORT.md, equivalence runs/a150-switch-2026-10-25/).
#    2026-11-01 changed to safe_korea_gylee20k_rg = SafetyWrapper(RamGuardWrapper(KoreaPPOAgent(gylee_20k.npz))),
#    every config at its default (the arm as verified: runs/korea-host-2026-11-01/spec_korea_rg.txt, PREREG.md there;
#    arena evidence runs/public-opponents-2026-11-01/KOREA-DECISION.md; switch record runs/korea-switch-2026-11-01/).
#    2026-11-02 changed to korea_gylee20k_rg = RamGuardWrapper(KoreaPPOAgent(gylee_20k.npz)), NO SafetyWrapper, every
#    config at its default (user decision 2026-11-02: the SafetyWrapper ground-rule latch costs the same Korean model
#    11-19 -> 1-29 against the bare model, runs/public-opponents-2026-11-01/eval-korea-mirror-diag/; HOST replica
#    bit-exact replay runs/korea-host-2026-11-02/data/KA/g5_recompute.txt; spec runs/korea-host-2026-11-02/spec_korea_ka.txt;
#    switch record runs/korea-switch-2026-11-02/CHANGES.md). safe_korea_gylee20k_rg is now the first fallback.
#    The match-day ``--agent-spec`` string itself is built (the exact string passed on match day) and every link of
#    the wrapper chain and every config value below is required; anything missing or different is a FAIL.
# ---------------------------------------------------------------------------
FINALS_CANDIDATE_SPEC = "korea_gylee20k_rg"
# First fallback (the finals candidate 2026-11-01 .. 2026-11-02): SafetyWrapper(RamGuardWrapper(KoreaPPOAgent(gylee_20k.npz))),
# every config at its default (runs/korea-host-2026-11-01/spec_korea_rg.txt, runs/korea-switch-2026-11-01/CHANGES.md).
FALLBACK_SAFE_KOREA_SPEC = "safe_korea_gylee20k_rg"
# Second fallback (the finals candidate 2026-10-25 .. 2026-11-01): A150 = M60L8 + the 17 values of
# runs/redteam-pool-search-2026-10-20/state3_A/best.json (sha256 40eec5e4aee86f6d845cacb9fbd125528fdad6fd8389f6472f5d2b75633149e0)
# with merge_break_safety_radius_m=150.0.  De-duplicated: the string the g2-confirm batch played
# (runs/g2-confirm-2026-10-25, pc3_core.candidate_spec, 560 chars) lists safe_decel_mps2 and gated_gi_margin_deg twice
# (M60L8 values 3.5 / 60 first, searched values last; last wins); here the first occurrence of each is dropped, everything
# else is verbatim and in the original order (equivalence runs/a150-switch-2026-10-25/equiv_report.txt).
FALLBACK_A150_SPEC = (
    "V1_BASE_0929b:ground_pull_g=8.0,"
    "geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,look_ahead_s=8,"
    "lead_time_s=0.0,fine_track_deg=1.5,roll_kp=0.022222222222222227,roll_kd=0.11452492143951748,"
    "g_target_fine_max=4.0,g_target_max=8.5,elev_g_kp=0.6,"
    "standoff_m=401.6805395057774,max_closure_mps=200.0,"
    "station_base_throttle=0.9000000000000001,safe_decel_mps2=6.0,"
    "merge_break_warning_s=5.017851076562811,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=2000.0,k_roll=0.8,k_pitch=1.0,"
    "gated_gi_margin_deg=20.0"
)
# Third fallback (the finals candidate 2026-10-21 .. 2026-10-25): B150 = M60L8 + the 17 values of
# runs/redteam-pool-search-2026-10-20/state3_B/best.json with merge_break_safety_radius_m=150.0.  De-duplicated exactly as above
# (equal to the verified 617-char runs/b150-host-player-2026-10-21/spec_b150.txt, proof runs/b150-adoption-2026-10-21/spec_equiv.txt).
# No fallback is checked by check 9 (that one pins the candidate); tools/make_launchers.py generates launch/*_safekorea*.cmd,
# launch/*_a150*.cmd and launch/*_b150*.cmd from them and tests/test_preflight_finals_candidate.py / tests/test_launchers.py
# pin them.
FALLBACK_B150_SPEC = (
    "V1_BASE_0929b:ground_pull_g=8.0,"
    "geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,look_ahead_s=8,"
    "lead_time_s=0.0,fine_track_deg=1.5,roll_kp=0.022222222222222227,roll_kd=0.05,"
    "g_target_fine_max=3.8879085288018564,g_target_max=8.5,elev_g_kp=0.6,"
    "standoff_m=192.93745579150308,max_closure_mps=200.0,"
    "station_base_throttle=0.6105783145729854,safe_decel_mps2=3.8337577456036307,"
    "merge_break_warning_s=6.110466146639952,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=1679.1697156691778,k_roll=1.5392057882698031,k_pitch=1.0,"
    "gated_gi_margin_deg=22.996989261307167"
)
# KoreaPPOConfig of the candidate. throttle_history_scale is resolved by KoreaPPOAgent.__init__ ("" -> the per-model
# default, "unit" for gylee20k); the verified arm ran with exactly these values.
KOREA_CANDIDATE_MODEL = "gylee20k"
_KOREA_CANDIDATE_EXPECT: Dict[str, object] = {
    "model": KOREA_CANDIDATE_MODEL,
    "throttle_history_scale": "unit",
    "origin_mode": "own",
}
# sha256 of models/opponents/korea/gylee_20k.npz (= its SHA256SUMS line and tests/test_korea_ppo.py NPZ_SHA256["gylee20k"])
KOREA_CANDIDATE_NPZ_SHA256 = "753847fe56f0578400bffeae3e971e100a88692f23813252e8220497b93a9a73"
# act() calls in the smoke test: decisions at ticks 0, 6, 12, so the second and third decision push and advance the
# action history (arena/agents/korea_obs.py KoreaObsAdapter.observe)
_KOREA_SMOKE_TICKS = 13
_KOREA_DECISION_EVERY_TICKS = 6


def _dataclass_problems(prefix: str, got_cfg: object, expected: Dict[str, object]) -> List[str]:
    """Every field of ``expected`` that differs on ``got_cfg`` in value or type (a missing attribute is a mismatch)."""
    problems = []
    for field, want in expected.items():
        got = getattr(got_cfg, field, None)
        if got != want or type(got) is not type(want):
            problems.append(f"{prefix}{field}={got!r} (expected {want!r})")
    return problems


def finals_candidate_problems(agent: object) -> List[str]:
    """Pure verdict on a built agent: every way it differs from the finals candidate (empty list = matches).
    The chain must be RamGuardWrapper -> KoreaPPOAgent (``.inner`` link) with no SafetyWrapper anywhere (2026-11-02:
    the candidate runs without the safety layer; an outer SafetyWrapper -- e.g. the first fallback
    ``safe_korea_gylee20k_rg`` -- is a FAIL that names it); a wrong or missing link stops the walk there. A missing
    attribute counts as a mismatch, never as a pass."""
    import dataclasses  # noqa: PLC0415

    from arena.agents.korea_ppo import KoreaPPOAgent  # noqa: PLC0415
    from arena.agents.korea_weights import KOREA_MODELS  # noqa: PLC0415
    from arena.agents.ram_guard import RamGuardConfig, RamGuardWrapper  # noqa: PLC0415
    from arena.agents.safety import SafetyWrapper  # noqa: PLC0415

    if isinstance(agent, SafetyWrapper):
        return [
            "outer agent is SafetyWrapper (expected RamGuardWrapper; the finals candidate korea_gylee20k_rg has no "
            "SafetyWrapper -- safe_korea_* is the first fallback, not the candidate)"
        ]
    if not isinstance(agent, RamGuardWrapper):
        return [f"outer agent is {type(agent).__name__} (expected RamGuardWrapper)"]
    korea = getattr(agent, "inner", None)
    if isinstance(korea, SafetyWrapper):
        return ["RamGuardWrapper.inner is SafetyWrapper (expected KoreaPPOAgent; the candidate has no SafetyWrapper)"]
    if not isinstance(korea, KoreaPPOAgent):
        return [f"RamGuardWrapper.inner is {type(korea).__name__} (expected KoreaPPOAgent)"]

    problems = _dataclass_problems("korea.", getattr(korea, "cfg", None), _KOREA_CANDIDATE_EXPECT)
    weights_path = getattr(getattr(korea, "weights", None), "path", None)
    want_path = KOREA_MODELS[KOREA_CANDIDATE_MODEL].resolve()
    if weights_path is None or Path(weights_path).resolve() != want_path:
        problems.append(f"korea.weights.path={weights_path!r} (expected {str(want_path)!r})")
    default = RamGuardConfig()
    expected = {f.name: getattr(default, f.name) for f in dataclasses.fields(default)}
    problems += _dataclass_problems("ram_guard.", getattr(agent, "cfg", None), expected)
    return problems


def _korea_smoke_obs(i: int) -> np.ndarray:
    """Plausible mid-flight OBS (same base values as check 8), drifting a little every tick (own and enemy move
    north, altitudes change) so each policy decision sees a different state."""
    obs = np.zeros(26)
    obs[0], obs[1], obs[2] = 23.0 + 1e-5 * i, 121.0, 15000.0 + 2.0 * i
    obs[6], obs[12], obs[13], obs[14] = 570.0, 570.0, 570.0, 1.0
    obs[20], obs[21], obs[22] = 23.01 + 1.2e-5 * i, 121.01, 15500.0 - 1.0 * i
    obs[23] = 600.0
    return obs


def finals_candidate_act_problems(agent: object, ticks: int = _KOREA_SMOKE_TICKS) -> Tuple[List[str], List[float]]:
    """Smoke test on an agent that passed ``finals_candidate_problems``: reset(), then ``ticks`` act() calls on
    ``_korea_smoke_obs``. Every action must be 4 finite values, the first three in [-1, 1], throttle in [0, 1], and the
    Korean policy must have decided once per 6 ticks. Returns (problems, last action)."""
    try:
        agent.reset(0, None)
        actions = [np.asarray(agent.act(_korea_smoke_obs(i)), dtype=np.float64) for i in range(ticks)]
    except Exception as e:  # noqa: BLE001
        return [f"reset()/act() raised: {e!r}"], []
    problems = []
    for i, a in enumerate(actions):
        if a.shape != (4,) or not np.all(np.isfinite(a)):
            problems.append(f"tick {i}: act() returned {a.tolist()!r} (expected 4 finite values)")
        elif not (np.all(np.abs(a[:3]) <= 1.0) and 0.0 <= a[3] <= 1.0):
            problems.append(f"tick {i}: act() returned {a.tolist()!r} (expected [-1,1] x3, throttle [0,1])")
    want_decisions = -(-ticks // _KOREA_DECISION_EVERY_TICKS)
    decisions = getattr(getattr(agent, "inner", None), "n_decisions", None)  # RamGuardWrapper.inner = KoreaPPOAgent
    if decisions != want_decisions:
        problems.append(f"korea n_decisions={decisions!r} after {ticks} act() calls (expected {want_decisions})")
    return problems, (actions[-1].tolist() if actions else [])


def check_finals_candidate_spec(spec: str = FINALS_CANDIDATE_SPEC) -> None:
    name = "finals candidate spec (korea_gylee20k_rg)"
    try:
        from arena.agent_spec import build_light_agent  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        record(name, "FAIL", f"import arena.agent_spec failed: {e!r}")
        return

    try:
        agent = build_light_agent(spec)
    except Exception as e:  # noqa: BLE001
        record(name, "FAIL", f"build_light_agent({spec!r}) failed: {e!r}")
        return

    problems = finals_candidate_problems(agent)
    if problems:
        record(name, "FAIL", "; ".join(problems))
        return
    problems, action = finals_candidate_act_problems(agent)
    if problems:
        record(name, "FAIL", "; ".join(problems))
        return

    record(
        name, "PASS",
        "RamGuardWrapper -> KoreaPPOAgent (no SafetyWrapper), model gylee20k, throttle_history_scale unit, "
        f"RamGuardConfig defaults; {_KOREA_SMOKE_TICKS} act() calls in range, last={action}; "
        f"match-day --agent-spec {spec}",
    )


# ---------------------------------------------------------------------------
# 10. The candidate's Korean weights file (arena.agents.korea_weights.KOREA_MODELS["gylee20k"]) and the cold start
# ---------------------------------------------------------------------------
# Run in a fresh interpreter (cwd = project root): this process has already imported arena and cached the weights.
_COLD_START_CODE = (
    "import time; t0 = time.perf_counter(); "
    "from arena.agent_spec import build_light_agent; t1 = time.perf_counter(); "
    "build_light_agent({spec!r}); t2 = time.perf_counter(); "
    "print(f'COLD {{t1 - t0:.3f}} {{t2 - t1:.3f}}')"
)
COLD_START_TIMEOUT_S = 120.0


def _sha256_file(path: Path) -> str:
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def korea_weights_problems(npz_path: Path, sums_path: Path, pinned_sha256: str = KOREA_CANDIDATE_NPZ_SHA256) -> List[str]:
    """Pure verdict on one weights file: present, sha256 equal to its line in ``sums_path`` (``<hex> *<name>``) and
    to ``pinned_sha256``, and loadable by ``KoreaPolicyWeights`` (a fresh load, not the shared cache)."""
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        return [f"{npz_path} missing"]
    problems = []
    digest = _sha256_file(npz_path)
    sums: Dict[str, str] = {}
    try:
        for line in Path(sums_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                hexdigest, fname = line.split()
                sums[fname.lstrip("*")] = hexdigest
    except (OSError, ValueError) as e:
        problems.append(f"cannot read {sums_path}: {e!r}")
    if npz_path.name not in sums:
        problems.append(f"{npz_path.name} has no line in {sums_path}")
    elif sums[npz_path.name] != digest:
        problems.append(f"sha256 {digest} != SHA256SUMS {sums[npz_path.name]}")
    if digest != pinned_sha256:
        problems.append(f"sha256 {digest} != pinned {pinned_sha256}")
    try:
        from arena.agents.korea_weights import KoreaPolicyWeights  # noqa: PLC0415

        KoreaPolicyWeights(npz_path)
    except Exception as e:  # noqa: BLE001
        problems.append(f"KoreaPolicyWeights load failed: {e!r}")
    return problems


def check_korea_weights() -> None:
    name = "Korean weights gylee_20k.npz"
    try:
        from arena.agents.korea_weights import KOREA_MODELS  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        record(name, "FAIL", f"import arena.agents.korea_weights failed: {e!r}")
        return
    npz_path = KOREA_MODELS[KOREA_CANDIDATE_MODEL]
    problems = korea_weights_problems(npz_path, npz_path.parent / "SHA256SUMS")
    if problems:
        record(name, "FAIL", "; ".join(problems))
        return

    cmd = [sys.executable, "-c", _COLD_START_CODE.format(spec=FINALS_CANDIDATE_SPEC)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=COLD_START_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        record(name, "FAIL", f"cold start did not finish within {COLD_START_TIMEOUT_S:.0f} s")
        return
    wall = time.perf_counter() - t0
    m = re.search(r"COLD (\S+) (\S+)", proc.stdout)
    if proc.returncode != 0 or not m:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        record(name, "FAIL", f"cold start rc={proc.returncode}: {tail[0]}")
        return
    record(
        name, "PASS",
        f"{npz_path.name} sha256 {KOREA_CANDIDATE_NPZ_SHA256[:16]}... = SHA256SUMS = pinned, KoreaPolicyWeights loads; "
        f"cold start (fresh interpreter): import arena.agent_spec {float(m.group(1)):.2f} s + "
        f"build {FINALS_CANDIDATE_SPEC} {float(m.group(2)):.2f} s, process wall {wall:.2f} s",
    )


# ---------------------------------------------------------------------------
def main() -> int:
    print(f"==== preflight self-check for {PROJECT_ROOT} ====")
    check_python_version()
    check_packages()
    check_player_module()
    check_udp_port_bind()
    check_mock_host_handshake()
    check_disk_space()
    check_power_plan()
    check_v1_base_0929b_preset()
    check_finals_candidate_spec()
    check_korea_weights()

    print()
    print("==== SUMMARY ====")
    fails = [r for r in Results if r[1] == "FAIL"]
    warns = [r for r in Results if r[1] == "WARN"]
    for name, status, detail in Results:
        print(f"[{status}] {name}")
    print(f"{len(Results)} checks: {len(Results) - len(fails) - len(warns)} PASS, {len(warns)} WARN, {len(fails)} FAIL")

    if fails:
        print("RESULT: NOT READY -- fix the FAIL items above before competition day.")
        return 1
    print("RESULT: READY (WARN items are informational only).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
