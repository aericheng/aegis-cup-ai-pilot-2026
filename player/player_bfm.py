"""player_bfm.py -- Player1 UDP connection program for competition day.

Speaks the same wire protocol as the official reference implementation
(``AirCombat_Train_Test/player1_Loadmodel.py``, read-only reference, never
imported/modified here) and ``tools/mock_host.py``/``arena/agents/udp_bridge.py``:

- Host -> Player1 (OBS): 208 bytes = 26 little-endian doubles, ICD order
  (``arena/sim.py`` ``OBS_ICD_KEY_NAMES`` / ``player1_Loadmodel.py:59-86``).
  Unlike ``player1_Loadmodel.py`` (which narrows to float32 at
  ``player1_Loadmodel.py:291``), this program keeps obs as float64 end to
  end, matching arena's own convention (``arena/sim.py:196``).
- obs[14] sign (``arena/host_obs.py``): the HOST of the 10/08 package sends
  the raw JSBSim ``accelerations/n-pilot-z-norm`` (about -1 in level
  flight, more negative while pulling). The agent only ever gets the copy
  made by ``host_obs_to_agent_obs`` (obs[14] negated: the canonical
  pull-positive convention arena, bfm_v0/bfm_v1 and SafetyWrapper use).
  Everything else here keeps the HOST's values: the CSV, ``--dump-raw``,
  the handshake and the start gate. Each agent reset logs a ``[GSIGN]``
  line with both values and a ``[WARN]`` if the agent-facing value is not
  positive (docs/player-client.md); nothing is auto-detected or corrected.
- Player1 -> Host (CMD): 30 bytes = 5 little-endian floats (aileron/roll,
  elevator/pitch, rudder/yaw, throttle, player_state) + 10-byte tail
  ``b"PLAYER_CMD"``.
- ``player_state`` handshake: 0 before any valid position, 1 on the first
  valid lat/lon, 2 once more than 60 packets have been seen in the current
  round (docs/udp-selftest.md, mirrors player1_Loadmodel.py:436-445).
  ``--resume`` (only after a referee-approved mid-round restart; organizer
  Q28 allows sending 2 at once on reconnect) skips 1 for the round in
  progress: 2 from its first valid packet. The next round after a
  STOP -> INIT gap uses the normal handshake again.

Design notes (see docs/player-client.md for the on-site operating manual):

- Fully receive-driven: the program never runs its own 60 Hz clock. The recv
  socket uses a short poll timeout (``RECV_POLL_TIMEOUT_S``) purely so the
  loop can (a) notice packet loss/staleness promptly and (b) stay
  Ctrl+C-responsive; it is not a send clock.
- Round detection/reset: the host protocol has no explicit "new round"
  field, so a round boundary is inferred from a gap in incoming OBS packets
  longer than ``ROUND_GAP_TIMEOUT_S``. On the first packet after such a gap
  (which includes the very first packet of the whole session), the local
  ``player_state``/packet-count handshake restarts from 0 and the start
  gate (below) re-arms -- this is what lets one long-running process
  survive host STOP -> INIT without a restart (A3/A5).
- Start gate (announcement-0918.txt PAGE13 "六、參賽者注意事項" item 2, see
  docs/player-client.md): this program accumulates round-internal state
  (agent ``reset``/``act``), so per that rule it must not start "counting"
  a round until it has actually received lat/lon that differs from the
  round's own init packet. Each round, the very first packet's lat/lon is
  recorded and a neutral/safe CMD is sent while the gate stays closed; the
  inner agent is only reset (with an ``InitInfo`` built from the
  gate-opening packet's own lat/lon/alt/psi/speed, not the withheld init
  packet) and driven with ``act()`` once the gate opens. Disable with
  ``--no-start-gate``. The ``player_state`` handshake itself is unaffected
  by the gate either way (item 2 only concerns internal accumulation, not
  the wire handshake).
- Packet loss / staleness: every recv-poll timeout after the first packet
  counts as a "hold" tick and resends a CMD packet immediately (using the
  last computed action for a short gap, or the safe default action for a
  gap longer than ``STALE_TIMEOUT_S``) so the host keeps getting CMD
  packets at roughly the wire rate even through drops (A4). No exception
  from agent/network code is allowed to kill the main loop.
- Raw packet capture (``--dump-raw PATH``, off by default, diagnostic only):
  appends every OBS packet that counts toward the "OBS recv" summary stat
  to a binary file, unmodified, for byte-level analysis independent of the
  CSV's ``{:.9g}``-formatted columns (docs/e2e-official-host.md; see
  ``tools/read_raw_dump.py`` for the record format and a reader). Does not
  change any protocol/agent behavior.
- Durability (2026-09-25 finals-day rehearsal found the CSV/``--dump-raw``
  file at 0 bytes after a ``taskkill /F``, with no ``[SUMMARY]`` in the log
  -- see docs/e2e-official-host.md §6.5 "已知限制"): the CSV, the
  ``--dump-raw`` file, and the log are ``flush()``'d (and, on the same
  cadence, ``os.fsync()``'d) at least once a second or every
  ``FLUSH_TICK_COUNT`` ticks, whichever comes first (``_maybe_periodic_flush``),
  plus an extra flush on every round-boundary/gate event
  (``_maybe_start_new_round`` / gate-open in ``_handle_obs_packet``) and a
  final one in ``close()``. Only the last <1s of ticks can be lost to a hard
  process kill now, not the whole run. fsync is intentionally *not* called
  per packet (60 Hz) -- see docs/player-client.md "如何停止 player" for the
  measured per-tick cost of the periodic fsync.
- Clean shutdown, three paths, all converging on the same
  ``_print_summary()``/``close()`` cleanup in ``run()``'s ``finally`` block:
  (a) Ctrl+C / ``KeyboardInterrupt``; (b) Windows ``SIGBREAK``
  (``CTRL_BREAK_EVENT``, e.g. from a controlling script that started this
  process with ``CREATE_NEW_PROCESS_GROUP``); (c) a stop-file
  (``--stop-file PATH``, default ``player/STOP``) checked once a second --
  create it (e.g. ``New-Item player/STOP``) for a clean remote stop when
  nothing can deliver a signal (e.g. a background-started process with no
  attached console). Any other exception in the main loop still exits
  through the same ``finally`` block (never bypasses it).
"""
from __future__ import annotations

import argparse
import csv
import os
import signal
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Type

import numpy as np

# Make ``arena`` importable both as `python -m player` and as a direct
# script invocation (`python player/player_bfm.py`) regardless of cwd.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena.agents.base import Agent, InitInfo  # noqa: E402
from arena.agents.bfm_v0 import BfmV0Agent  # noqa: E402
from arena.agents.bfm_v1 import BfmV1Agent  # noqa: E402
from arena.agents.straight import StraightAgent  # noqa: E402
from arena.agent_spec import build_light_agent, expand_named_spec  # noqa: E402
from arena.host_obs import OBS_OWN_G_INDEX, host_obs_to_agent_obs  # noqa: E402
from arena.mode_label import _tick_mode  # noqa: E402

OBS_VALUE_COUNT = 26
OBS_PACKET_BYTES = OBS_VALUE_COUNT * 8
CMD_PACKET_BYTES = 30
CMD_TAIL = b"PLAYER_CMD"
FPS_PER_KT = 1.68781  # 1 knot = 1.68781 ft/s (same constant as arena/agents/straight.py)
SIM_HZ = 60  # RUN_FPS, Setting.txt:16 / ArenaConfig.sim_hz default

DEFAULT_HOST_IP = "127.0.0.1"
DEFAULT_SEND_PORT = 8099
DEFAULT_RECV_PORT = 8199
DEFAULT_BIND_IP = "0.0.0.0"
DEFAULT_LOG_DIR = "player/logs"

# Recv-socket poll timeout: short enough to reliably catch a single dropped
# 60 Hz tick (16.7ms) as one timeout (needs to be well under 2 tick periods,
# 33.4ms) without busy-spinning. Measured 2026-09-19 (see docs/player-client.md
# "已知坑"): even with mock_host.py's send loop paced to <25ms p99 jitter via
# perf_counter, Windows' own socket-timeout/select() granularity plus this
# program's per-tick work (struct pack/unpack, numpy, CSV write, sendto) still
# produces an irreducible background "hold" rate in the 5-20% range on a
# *clean* connection with zero real packet loss -- this is expected noise
# from polling at 60Hz-scale intervals on Windows, not evidence of dropped
# obs; those extra CMD sends are harmless repeats/safe-defaults, never a
# missing response. Real health is "OBS recv" keeping pace with the host's
# reported send count, not a zero hold counter.
RECV_POLL_TIMEOUT_S = 0.030
# ">0.5s no packet" per spec: escalate from "repeat last action" to the safe
# default action.
STALE_TIMEOUT_S = 0.5
# A gap this long is treated as "host did STOP, will INIT again" rather than
# a mere drop; the next packet received starts a new round (agent reset,
# player_state/packet_count back to 0). Must be well above STALE_TIMEOUT_S
# and above tools/mock_host.py's own inter-round send gap so real packet
# loss never gets misread as a round boundary.
ROUND_GAP_TIMEOUT_S = 2.0
# Kernel receive-buffer size for the OBS socket. OS default (Windows default
# SO_RCVBUF is a low tens-of-KB) can queue only a couple hundred ms of 208
# byte/tick OBS traffic; under heavy CPU contention this process can be
# starved off-CPU long enough for the OS-level queue to overflow and silently
# drop real packets before this program ever sees them (test flake root
# cause, see tests/test_player_client.py test_a1's OBS-recv floor). 1 MiB
# holds several seconds of 60 Hz OBS traffic as headroom.
RECV_SOCKET_BUFFER_BYTES = 1 << 20

# aileron=0, elevator=0, rudder=0, throttle=0.8 -- wings level, partial
# power, matches the task's specified safe default.
SAFE_DEFAULT_ACTION = np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float64)

# Durability (see module docstring): CSV/--dump-raw are flush()+fsync()'d at
# least this often, whichever threshold is crossed first, so at most this
# much of the tail is at risk from a hard process kill (taskkill /F, no
# Python cleanup code runs at all).
FLUSH_INTERVAL_S = 1.0
FLUSH_TICK_COUNT = 60

# --stop-file default (module docstring "Clean shutdown"): relative to the
# cwd the program is launched from (competition-day SOP always runs from the
# project root, same convention as DEFAULT_LOG_DIR above).
DEFAULT_STOP_FILE = "player/STOP"

AGENT_FACTORIES: Dict[str, Type[Agent]] = {
    "bfm_v0": BfmV0Agent,
    "bfm_v1": BfmV1Agent,
    "straight": StraightAgent,
}


def build_agent(name: str) -> Agent:
    if name not in AGENT_FACTORIES:
        raise ValueError(f"unknown agent {name!r} (choices: {sorted(AGENT_FACTORIES)})")
    return AGENT_FACTORIES[name]()


def _position_valid(obs: np.ndarray) -> bool:
    lat = float(obs[0])
    lon = float(obs[1])
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def _position_changed(obs: np.ndarray, init_lat: float, init_lon: float) -> bool:
    """Announcement §6.2 start-gate condition: lat/lon has "started to
    change" and differs from the value received at initialization. Uses
    exact float inequality per the announcement's literal wording ("該數值
    不等於初始化時收到的經緯度初始位置") -- real host telemetry moves every
    tick once flight begins, so this does not need a noise tolerance."""
    return float(obs[0]) != init_lat or float(obs[1]) != init_lon


def make_init_info(obs: np.ndarray, sim_hz: int = SIM_HZ) -> InitInfo:
    """Build InitInfo from a live OBS packet (own lat/lon/alt/yaw/speed).

    obs[13] is own_vt_fps (arena/sim.py OBS_ICD_KEY_NAMES index 13); dividing
    by FPS_PER_KT matches arena/agents/straight.py's own obs[12]->kts
    conversion (obs[12] is vc_fps; vt is used here since it is true airspeed,
    the more natural "how fast am I going" InitInfo field).
    """
    return InitInfo(
        lat_deg=float(obs[0]),
        lon_deg=float(obs[1]),
        alt_ft=float(obs[2]),
        psi_deg=float(obs[5]),
        speed_kts=float(obs[13]) / FPS_PER_KT,
        sim_hz=sim_hz,
    )


def _ts() -> str:
    return time.strftime("%H:%M:%S")


class TeeLog:
    """Prints every line to stdout and appends it to a plain-text log file.

    Every line is flush()'d *and* fsync()'d immediately: log lines are
    low-frequency events (BOOT/ROUND/GATE/WARN/ERROR/STOP/SUMMARY, never
    per-60Hz-tick), so unlike the CSV/--dump-raw files this costs nothing
    worth measuring and guarantees the final ``[SUMMARY]`` line survives a
    kill the instant it is written (see module docstring "Durability")."""

    def __init__(self, path: Path) -> None:
        self._f = open(path, "a", encoding="utf-8", newline="\n")

    def write(self, msg: str) -> None:
        line = f"{_ts()} {msg}"
        print(line, flush=True)
        self._f.write(line + "\n")
        self._f.flush()
        try:
            os.fsync(self._f.fileno())
        except OSError:
            pass  # best-effort: some filesystems/handles don't support fsync

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


RAW_DUMP_HEADER = struct.Struct("<dI")  # recv_wall_time (float64), payload length (uint32)


class PlayerClient:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        agent_spec = getattr(args, "agent_spec", None)
        # agent_desc shows the *expanded* spec (named presets like
        # "V1_BASE_0929b" resolve to their full field=value,... string) so
        # the [BOOT] log line is something a human can eyeball on match day
        # without needing to look up the preset definition.
        self.agent_desc: str = expand_named_spec(agent_spec) if agent_spec else args.agent
        self.agent: Agent = build_light_agent(agent_spec) if agent_spec else build_agent(args.agent)

        self.recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RECV_SOCKET_BUFFER_BYTES)
        except OSError:
            # Best-effort: some platforms cap/reject this; the program still
            # works correctly with a smaller OS default buffer, just with
            # less headroom against CPU-starvation-induced OS-level drops.
            pass
        self.recv_sock.bind((args.bind_ip, args.recv_port))
        self.recv_sock.settimeout(RECV_POLL_TIMEOUT_S)

        self.send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        run_tag = time.strftime("%Y%m%d-%H%M%S")
        self.log = TeeLog(log_dir / f"player_bfm_{run_tag}.log")
        self.csv_path = log_dir / f"player_bfm_{run_tag}.csv"
        self.csv_f = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.csv_w = csv.writer(self.csv_f)
        self.csv_w.writerow(
            ["t", "round", "hold", "player_state"]
            + [f"obs{i}" for i in range(OBS_VALUE_COUNT)]
            + ["aileron", "elevator", "rudder", "throttle", "mode"]
        )

        # --dump-raw (diagnostic, off by default): raw OBS bytes, unmodified,
        # for byte-level analysis independent of the CSV's formatted columns.
        self.dump_raw_f = None
        if args.dump_raw:
            dump_path = Path(args.dump_raw)
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            self.dump_raw_f = open(dump_path, "ab")

        # protocol/session state
        # --resume: send player_state=2 from the first valid packet, for the
        # round in progress only (cleared at the next round boundary)
        self.resume_pending = bool(getattr(args, "resume", False))
        self.player_state = 0.0
        self.packet_count = 0
        self.round_idx = 0
        self.connected = False
        self.last_valid_recv_mono: Optional[float] = None
        self.last_obs: Optional[np.ndarray] = None
        self.last_action = SAFE_DEFAULT_ACTION.copy()

        # start-gate state (announcement-0918.txt §6.2, docs/player-client.md):
        # withhold obs from the agent (and any internal accumulation) until
        # lat/lon differs from this round's init packet. gate_open starts
        # True when the gate is disabled via --no-start-gate.
        self.gate_enabled = not args.no_start_gate
        self.gate_open = not self.gate_enabled
        self.gate_init_lat: Optional[float] = None
        self.gate_init_lon: Optional[float] = None
        self.agent_started = False

        # stats
        self.n_recv = 0
        self.n_sent = 0
        self.n_hold = 0
        self.n_bad_size = 0
        self.n_unpack_err = 0
        self.t0 = time.perf_counter()

        # durability: periodic flush/fsync bookkeeping (module docstring
        # "Durability" / _maybe_periodic_flush)
        self._last_flush_mono = self.t0
        self._ticks_since_flush = 0

        # clean-stop bookkeeping (module docstring "Clean shutdown"):
        # _stop_requested is checked once per main-loop iteration (every
        # RECV_POLL_TIMEOUT_S at worst) so both the SIGBREAK handler and the
        # stop-file check can request a graceful exit without raising
        # through arbitrary code (the socket recv call is never in a state
        # that can't tolerate waiting one more poll timeout).
        self._stop_requested = False
        self._stop_reason = ""
        self._stop_file_triggered = False
        self.stop_file = Path(args.stop_file)
        self._last_stopfile_check_mono = self.t0

    # ---- protocol helpers -----------------------------------------------
    def _maybe_start_new_round(self, now: float) -> None:
        gap = None if self.last_valid_recv_mono is None else now - self.last_valid_recv_mono
        if not self.connected or (gap is not None and gap > ROUND_GAP_TIMEOUT_S):
            if self.round_idx > 0:
                # a STOP -> INIT gap: a fresh round, normal handshake
                self.resume_pending = False
            self.round_idx += 1
            self.player_state = 0.0
            self.packet_count = 0
            self.connected = True
            self.gate_open = not self.gate_enabled
            self.gate_init_lat = None
            self.gate_init_lon = None
            self.agent_started = False
            self.log.write(f"[ROUND] starting round {self.round_idx} (prev gap={gap})")
            if self.resume_pending:
                self.log.write(
                    f"[RESUME] round {self.round_idx}: player_state=2 from the first valid packet "
                    "(--resume, organizer Q28)"
                )
            # Round boundaries are rare (a handful of times per session), so
            # an extra unconditional flush here is free and bounds data loss
            # tighter than the periodic 1s/60-tick cadence right at the
            # moment operators most care about (module docstring "Durability").
            self._flush_files(fsync=True)

    def _update_player_state(self, obs: np.ndarray) -> None:
        self.packet_count += 1
        if _position_valid(obs) and self.player_state not in (1.0, 2.0):
            self.player_state = 2.0 if self.resume_pending else 1.0
        elif self.player_state == 1.0 and self.packet_count > 60:
            self.player_state = 2.0

    def _send_cmd(self, action: np.ndarray, player_state: float) -> None:
        try:
            packet = struct.pack(
                "<fffff10s",
                float(action[0]), float(action[1]), float(action[2]), float(action[3]),
                float(player_state), CMD_TAIL,
            )
            self.send_sock.sendto(packet, (self.args.host_ip, self.args.send_port))
            self.n_sent += 1
        except OSError as e:
            self.log.write(f"[ERROR] CMD send failed: {e!r}")

    def _dump_raw(self, recv_wall_time: float, data: bytes) -> None:
        """Append one raw OBS packet to --dump-raw's binary file, unmodified.
        Record = RAW_DUMP_HEADER.pack(recv_wall_time, len(data)) + data (see
        tools/read_raw_dump.py). No-op when --dump-raw was not passed.

        Not flushed here -- durability is handled uniformly for this file
        and the CSV by ``_maybe_periodic_flush``/``_flush_files`` (module
        docstring "Durability"), so a hot 60Hz path isn't doing a flush()
        syscall on every single packet."""
        if self.dump_raw_f is None:
            return
        try:
            self.dump_raw_f.write(RAW_DUMP_HEADER.pack(recv_wall_time, len(data)))
            self.dump_raw_f.write(data)
        except OSError as e:
            self.log.write(f"[ERROR] --dump-raw write failed: {e!r}")

    def _log_g_sign(self, host_obs: np.ndarray, agent_obs: np.ndarray) -> None:
        """One line per agent reset with obs[14] as received and as handed to
        the agent. The 10/08 HOST starts a round at raw -0.89..-0.28 (INIT
        about -0.46; 21 HOST CSVs in runs/host-parity-2026-10-08), i.e.
        +0.28..+0.89 for the agent, so a value that is not positive means
        this HOST does not send the raw sign -- or, after a mid-round
        restart, that the aircraft happened to be pushing. Logged only;
        nothing is auto-detected or corrected."""
        g = float(agent_obs[OBS_OWN_G_INDEX])
        self.log.write(
            f"[GSIGN] round {self.round_idx}: agent obs[14]={g:+.3f} "
            f"(HOST raw {float(host_obs[OBS_OWN_G_INDEX]):+.3f})"
        )
        if not g > 0.0:
            self.log.write(
                f"[WARN] obs[14] sign check: agent-facing G is {g:+.3f} at reset, expected > 0 at a round "
                "start (10/08 HOST: raw about -0.46 at INIT). If this HOST sends the old pull-positive "
                "sign, every G rule in the agent runs inverted -- check the HOST version before flying "
                "(docs/player-client.md)"
            )

    def _log_tick(self, t: float, hold: bool, obs: np.ndarray, action: np.ndarray, mode: str = "") -> None:
        # mode: same label as the arena CSV mode_a/mode_b (arena/mode_label.py),
        # plus player-only states "gate_closed", "hold", "error_fallback".
        self.csv_w.writerow(
            [f"{t:.4f}", self.round_idx, int(hold), self.player_state]
            + [f"{v:.9g}" for v in obs]
            + [f"{v:.6f}" for v in action]
            + [mode]
        )
        self._ticks_since_flush += 1

    def _flush_files(self, fsync: bool) -> None:
        """flush() (and, if ``fsync``, os.fsync()) the CSV and --dump-raw
        files. Called on a 1s/60-tick cadence from ``_maybe_periodic_flush``,
        on every round boundary/gate event, and once more in ``close()`` --
        never per-packet (module docstring "Durability")."""
        try:
            self.csv_f.flush()
            if fsync:
                os.fsync(self.csv_f.fileno())
        except OSError as e:
            self.log.write(f"[ERROR] CSV flush/fsync failed: {e!r}")
        if self.dump_raw_f is not None:
            try:
                self.dump_raw_f.flush()
                if fsync:
                    os.fsync(self.dump_raw_f.fileno())
            except OSError as e:
                self.log.write(f"[ERROR] --dump-raw flush/fsync failed: {e!r}")

    def _maybe_periodic_flush(self, now: float) -> None:
        """Called once per main-loop iteration (module docstring
        "Durability"). Flushes/fsyncs the CSV+--dump-raw files at least once
        a second or every FLUSH_TICK_COUNT ticks (whichever first), and
        separately checks --stop-file at a strict ~1s cadence regardless of
        packet traffic (so it still works while disconnected/idle)."""
        flush_elapsed = now - self._last_flush_mono
        if flush_elapsed >= FLUSH_INTERVAL_S or self._ticks_since_flush >= FLUSH_TICK_COUNT:
            self._flush_files(fsync=True)
            self._last_flush_mono = now
            self._ticks_since_flush = 0

        if now - self._last_stopfile_check_mono >= 1.0:
            self._last_stopfile_check_mono = now
            try:
                stop_file_exists = self.stop_file.exists()
            except OSError:
                stop_file_exists = False
            if stop_file_exists:
                self._stop_requested = True
                self._stop_reason = f"stop-file detected: {self.stop_file}"
                self._stop_file_triggered = True

    def _on_sigbreak(self, signum, frame) -> None:  # pragma: no cover -- exercised via subprocess signal test
        """Windows CTRL_BREAK_EVENT handler (module docstring "Clean
        shutdown" (b)). Only sets a flag -- checked once per main-loop
        iteration in run() -- rather than raising from arbitrary signal-
        delivery context, which is simpler and, given RECV_POLL_TIMEOUT_S is
        only 30ms, still exits well within the required latency."""
        self._stop_requested = True
        self._stop_reason = "SIGBREAK (CTRL_BREAK_EVENT)"

    def _install_signal_handlers(self) -> None:
        sigbreak = getattr(signal, "SIGBREAK", None)
        if sigbreak is not None:
            try:
                signal.signal(sigbreak, self._on_sigbreak)
            except (ValueError, OSError) as e:
                # ValueError: not the main thread. Best-effort only -- Ctrl+C
                # and --stop-file remain available either way.
                self.log.write(f"[WARN] could not install SIGBREAK handler: {e!r}")

    def _print_summary(self) -> None:
        elapsed = time.perf_counter() - self.t0
        self.log.write("==================== SUMMARY ====================")
        self.log.write(f"[SUMMARY] elapsed         : {elapsed:.1f}s")
        self.log.write(f"[SUMMARY] rounds started  : {self.round_idx}")
        self.log.write(f"[SUMMARY] OBS recv        : {self.n_recv}")
        self.log.write(f"[SUMMARY] CMD sent        : {self.n_sent}")
        self.log.write(f"[SUMMARY] hold ticks      : {self.n_hold}")
        self.log.write(f"[SUMMARY] bad-size OBS    : {self.n_bad_size}")
        self.log.write(f"[SUMMARY] unpack errors   : {self.n_unpack_err}")
        self.log.write(f"[SUMMARY] last player_state: {self.player_state}")
        self.log.write(f"[SUMMARY] csv             : {self.csv_path}")
        self.log.write("==================================================")

    def close(self) -> None:
        # Final durability flush before anything is torn down (module
        # docstring "Durability") -- covers the tail since the last periodic/
        # event flush on every *clean* exit path (this method is only
        # reached from run()'s finally block; a hard kill bypasses it
        # entirely, which is exactly what the periodic flush protects against).
        self._flush_files(fsync=True)
        for sock in (self.recv_sock, self.send_sock):
            try:
                sock.close()
            except OSError:
                pass
        try:
            self.csv_f.close()
        except Exception:
            pass
        if self.dump_raw_f is not None:
            try:
                self.dump_raw_f.close()
            except Exception:
                pass
        self.log.close()

    # ---- main loop --------------------------------------------------------
    def _handle_obs_packet(self, now: float, t: float, data: bytes, recv_wall_time: float) -> None:
        if len(data) != OBS_PACKET_BYTES:
            self.n_bad_size += 1
            self.log.write(f"[WARN] invalid OBS packet size: {len(data)} bytes (expected {OBS_PACKET_BYTES})")
            return
        try:
            values = struct.unpack("<26d", data)
        except struct.error as e:
            self.n_unpack_err += 1
            self.log.write(f"[ERROR] OBS unpack failed: {e!r}")
            return

        obs = np.array(values, dtype=np.float64)  # the HOST's values: CSV, --dump-raw, handshake, gate
        # The only obs the agent ever sees: obs[14] in the canonical
        # pull-positive sign (arena/host_obs.py, module docstring).
        agent_obs = host_obs_to_agent_obs(obs)
        self.n_recv += 1
        # Raw dump happens for exactly the packets that count as "OBS recv"
        # (post size/unpack validation), so a --dump-raw record count always
        # matches the [SUMMARY] OBS recv counter arithmetically -- data is
        # the untouched wire bytes, not a re-encoding of `values`/`obs`.
        self._dump_raw(recv_wall_time, data)

        try:
            self._maybe_start_new_round(now)
            is_round_start = self.packet_count == 0
            self._update_player_state(obs)  # player_state 0->1->2 handshake: unaffected by the start gate

            if is_round_start and self.gate_enabled:
                self.gate_init_lat = float(obs[0])
                self.gate_init_lon = float(obs[1])
                self.log.write(
                    f"[GATE] round {self.round_idx} closed: waiting for lat/lon to change from "
                    f"init (lat={self.gate_init_lat:.6f}, lon={self.gate_init_lon:.6f})"
                )

            if self.gate_enabled and not self.gate_open:
                if _position_changed(obs, self.gate_init_lat, self.gate_init_lon):
                    self.gate_open = True
                    self.log.write(
                        f"[GATE] round {self.round_idx} opened at tick={self.packet_count} "
                        f"t={t:.3f}s (lat={obs[0]:.6f} lon={obs[1]:.6f})"
                    )
                    # Gate-open is exactly the moment the agent starts really
                    # flying/scoring -- worth an extra unconditional flush
                    # for the same reason as the round-boundary one above.
                    self._flush_files(fsync=True)

            if self.gate_open:
                if not self.agent_started:
                    # Reset here (at gate-open), not at round-init: announcement-0918.txt
                    # PAGE13 §6.2 says internal accumulation/scoring must not start until
                    # lat/lon has moved off the init snapshot, so the agent's InitInfo
                    # (its assumed starting lat/lon/alt/psi/speed) should describe the
                    # packet where it is actually first exposed to obs, not the raw INIT
                    # telemetry the gate itself withheld from it. This mirrors the
                    # pre-gate design, which always called reset() on the very same
                    # packet as the agent's first act() call -- only the trigger moved
                    # from "round start" to "gate open".
                    init = make_init_info(agent_obs)
                    self.agent.reset(0, init)
                    self.agent_started = True
                    self.log.write(
                        f"[ROUND] round {self.round_idx} reset: lat={init.lat_deg:.6f} "
                        f"lon={init.lon_deg:.6f} alt_ft={init.alt_ft:.1f} psi_deg={init.psi_deg:.1f} "
                        f"speed_kts={init.speed_kts:.1f}"
                    )
                    self._log_g_sign(obs, agent_obs)
                stats = getattr(self.agent, "stats", None)
                stats_before = dict(stats) if stats is not None else None
                action = np.asarray(self.agent.act(agent_obs), dtype=np.float64)
                mode = _tick_mode(self.agent, stats_before)
            else:
                mode = "gate_closed"
                # gate closed: no obs reaches the agent, no round-internal state
                # (agent reset/act) accumulates -- send the neutral/safe action.
                action = SAFE_DEFAULT_ACTION.copy()
        except Exception as e:  # never let agent/geometry bugs kill the connection
            self.log.write(f"[ERROR] agent processing failed: {e!r}; using fallback action")
            action = self.last_action if self.last_obs is not None else SAFE_DEFAULT_ACTION
            mode = "error_fallback"

        self.last_action = action
        self.last_obs = obs
        self.last_valid_recv_mono = now

        self._send_cmd(action, self.player_state)
        self._log_tick(t, False, obs, action, mode)

    def _handle_hold_tick(self, t: float, now: float) -> None:
        if self.last_valid_recv_mono is None:
            return  # nothing received yet -- no connection to hold onto
        gap = now - self.last_valid_recv_mono
        action = SAFE_DEFAULT_ACTION if gap > STALE_TIMEOUT_S else self.last_action
        self.n_hold += 1
        self._send_cmd(action, self.player_state)
        assert self.last_obs is not None
        self._log_tick(t, True, self.last_obs, action, "hold")

    def run(self, duration: Optional[float]) -> int:
        self._install_signal_handlers()
        self.log.write(
            f"[BOOT] player_bfm.py agent={self.agent_desc} "
            f"recv={self.args.bind_ip}:{self.args.recv_port} "
            f"send-to={self.args.host_ip}:{self.args.send_port} "
            f"log_dir={self.args.log_dir} "
            f"start-gate={'on' if self.gate_enabled else 'off (--no-start-gate)'} "
            f"stop-file={self.stop_file} "
            f"resume={'on' if self.resume_pending else 'off'} "
            f"obs14=HOST raw -> agent pull-positive (arena/host_obs.py)"
        )
        try:
            while True:
                if self._stop_requested:
                    self.log.write(f"[STOP] {self._stop_reason}")
                    break

                now = time.perf_counter()
                if duration is not None and (now - self.t0) >= duration:
                    self.log.write("[STOP] --duration elapsed")
                    break

                t = now - self.t0
                recv_wall_time = None
                try:
                    data, _addr = self.recv_sock.recvfrom(4096)
                    recv_wall_time = time.time()
                except socket.timeout:
                    data = None
                except OSError as e:
                    self.log.write(f"[ERROR] recv socket error: {e!r}")
                    break

                if data is not None:
                    self._handle_obs_packet(now, t, data, recv_wall_time)
                else:
                    self._handle_hold_tick(t, now)

                self._maybe_periodic_flush(time.perf_counter())
        except KeyboardInterrupt:
            self.log.write("[STOP] interrupted by user (Ctrl+C)")
        finally:
            self._print_summary()
            self.close()  # closes self.log too -- nothing below may use self.log.write()
            if self._stop_file_triggered:
                try:
                    self.stop_file.unlink()
                except OSError as e:
                    print(f"{_ts()} [WARN] could not remove stop-file {self.stop_file}: {e!r}", flush=True)
        return 0


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="player_bfm",
        description="Player1 UDP connection program (agent must be chosen explicitly: on match day "
        "pass the finals candidate --agent-spec string from docs/finals-day-sop.md, which equals "
        "tools/preflight.py FINALS_CANDIDATE_SPEC)",
    )
    ap.add_argument("--host-ip", default=DEFAULT_HOST_IP, help="destination IP for CMD packets (host's listen address)")
    ap.add_argument("--send-port", type=int, default=DEFAULT_SEND_PORT, help="destination port for CMD packets (host's listen port)")
    ap.add_argument("--recv-port", type=int, default=DEFAULT_RECV_PORT, help="local port to listen for OBS packets on")
    ap.add_argument("--bind-ip", default=DEFAULT_BIND_IP, help="local bind IP to listen for OBS packets on")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help="directory for per-run .log/.csv files")
    ap.add_argument(
        "--agent", choices=sorted(AGENT_FACTORIES), default=None,
        help="inner agent to drive (no default: one of --agent/--agent-spec is required)",
    )
    ap.add_argument(
        "--agent-spec", default=None,
        help="agent with config overrides, same syntax as tools/compare_agents.py, e.g. "
        "'bfm_v1:merge_break_v1=True,elev_g_kp=0.3', or a named preset such as "
        "'V1_BASE_0929b' (see arena.agent_spec.NAMED_SPECS); overrides --agent (arena/agent_spec.py). "
        "Match day uses the finals candidate string (tools/preflight.py FINALS_CANDIDATE_SPEC), quoted, from docs/finals-day-sop.md",
    )
    ap.add_argument(
        "--duration", type=float, default=None,
        help="[testing/demo only] stop automatically after N seconds; default runs until Ctrl+C "
        "(competition-day mode -- one process survives host STOP/INIT across rounds)",
    )
    ap.add_argument(
        "--no-start-gate", action="store_true",
        help="disable the announcement-0918.txt PAGE13 §6.2 start gate (protocol compliance for "
        "internal scoring/accumulation): by default, each round withholds obs from the agent and "
        "sends the neutral/safe action until lat/lon differs from the round's init packet",
    )
    ap.add_argument(
        "--dump-raw", default=None, metavar="PATH",
        help="[diagnostic, off by default] append every OBS packet's raw wire bytes plus a "
        "recv-time timestamp to this binary file, for byte-level analysis independent of the "
        "CSV's formatted columns (see tools/read_raw_dump.py); does not affect protocol/agent "
        "behavior",
    )
    ap.add_argument(
        "--stop-file", default=DEFAULT_STOP_FILE, metavar="PATH",
        help="clean-stop flag file, checked once a second (default %(default)s): create it "
        "(e.g. `New-Item player/STOP`) to make this process print [SUMMARY], flush/close its "
        "files, delete the flag file, and exit -- the preferred way to stop a process that was "
        "started in the background with no attached console to send Ctrl+C to (see "
        "docs/player-client.md '如何停止 player')",
    )
    ap.add_argument(
        "--resume", action="store_true",
        help="[only after a referee-approved mid-round restart] send player_state=2 from the first "
        "valid CMD of the round in progress (organizer Q28), instead of the normal 0->1->2 "
        "handshake that spends about 1 s at state 1; the next round after a STOP->INIT gap uses "
        "the normal handshake again. Not for a normal round start (docs/finals-day-sop.md §5)",
    )
    args = ap.parse_args(argv)
    # No silent default agent: a match-day command that forgot --agent-spec used
    # to fall back to bfm_v0 without any warning (review 2026-10-03 P0-2).
    if args.agent is None and args.agent_spec is None:
        ap.error("no agent selected: pass --agent-spec \"<finals candidate spec>\" (match day: copy the full quoted "
                 "string from docs/finals-day-sop.md) or --agent <name>")
    return args


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    client = PlayerClient(args)
    return client.run(args.duration)


if __name__ == "__main__":
    sys.exit(main())
