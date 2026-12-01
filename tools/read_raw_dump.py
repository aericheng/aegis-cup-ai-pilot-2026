"""Read back --dump-raw binary dumps written by player/player_bfm.py.

Wire format: a sequence of records, each

    struct.pack("<dI", recv_wall_time, len(payload)) + payload

``recv_wall_time`` is a Unix epoch float64 (``time.time()``) captured
immediately after ``PlayerClient``'s recv socket returned the packet, before
any parsing (see ``player/player_bfm.py`` ``PlayerClient._dump_raw`` /
``RAW_DUMP_HEADER``). ``payload`` is the OBS packet's raw bytes exactly as
received off the wire -- 208 bytes = 26 little-endian float64 on a healthy
connection (``player_bfm.py`` ``OBS_PACKET_BYTES``/``OBS_VALUE_COUNT``),
never re-encoded, rounded, or re-formatted. Only packets that pass the
size/unpack checks (i.e. count toward the player's own "OBS recv" summary
stat) are ever written, so a dump's record count always matches that
counter exactly -- see docs/e2e-official-host.md for how this is used to
byte-level-verify the start-gate opening tick against real host telemetry
(the CSV only keeps 9 significant digits, per docs/player-progress.md /
TASK-STATE.md §2h's known limitation).

Loaded via importlib.util in tests (same technique as
tools/compare_agents.py / tests/test_compare_agents.py) since tools/ is not
a package; usable directly as a library import when the caller already has
tools/ on sys.path, or run as a script:

    python tools/read_raw_dump.py <path> [--summary] [--lat-lon]

Truncated trailing record: a hard kill of player_bfm.py (taskkill /F,
Popen.kill(), etc.) can leave the last record's header or payload only
partially written (see player/player_bfm.py module docstring "Durability").
``iter_records`` tolerates this by default -- a partial header/payload at
EOF just ends iteration one record early, the same as if the file had been
closed cleanly right before that write started -- since this is the
expected shape of a post-kill dump, not evidence of a corrupted file. Pass
``strict=True`` to get the old behavior (raise ``ValueError``) for contexts
that must fail loudly on any truncation.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Iterator, NamedTuple, Tuple

# Mirrors player/player_bfm.py RAW_DUMP_HEADER / OBS_PACKET_BYTES exactly;
# duplicated (not imported) so this stays a standalone script per the
# tools/ convention above.
_HEADER = struct.Struct("<dI")
OBS_VALUE_COUNT = 26
OBS_PACKET_BYTES = OBS_VALUE_COUNT * 8


class RawRecord(NamedTuple):
    recv_wall_time: float
    payload: bytes


def iter_records(path: Path, *, strict: bool = False) -> Iterator[RawRecord]:
    """Yield every record in a --dump-raw file, in write order.

    ``strict=False`` (default): a truncated trailing record -- a partial
    header, or a header whose declared payload length runs past EOF -- ends
    iteration silently instead of raising, since this is the expected shape
    of a file left behind by a hard kill (module docstring "Truncated
    trailing record"), not a sign of a corrupted file; every fully-written
    record before it is still yielded normally.

    ``strict=True``: raise ``ValueError`` on the same condition instead, for
    callers that need to fail loudly on any truncation (e.g. an integrity
    check over a dump that is expected to have been closed cleanly)."""
    with open(path, "rb") as f:
        while True:
            header = f.read(_HEADER.size)
            if not header:
                return
            if len(header) < _HEADER.size:
                if strict:
                    raise ValueError(f"truncated record header at EOF ({len(header)} of {_HEADER.size} bytes)")
                return
            recv_wall_time, length = _HEADER.unpack(header)
            payload = f.read(length)
            if len(payload) != length:
                if strict:
                    raise ValueError(
                        f"truncated record payload: header declared {length} bytes, got {len(payload)}"
                    )
                return
            yield RawRecord(recv_wall_time, payload)


def unpack_obs(payload: bytes) -> Tuple[float, ...]:
    """Unpack a 208-byte OBS payload into its 26 float64 fields (index 0 =
    lat_deg, index 1 = lon_deg -- arena/sim.py OBS_ICD_KEY_NAMES /
    player_bfm.py module docstring). Raises struct.error if payload is not
    exactly OBS_PACKET_BYTES long (real dumps should never contain a
    mis-sized payload -- see module docstring)."""
    return struct.unpack("<26d", payload)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--summary", action="store_true", help="print record count and first/last recv_wall_time")
    ap.add_argument("--lat-lon", action="store_true", help="print index, recv_wall_time, lat, lon for every record")
    args = ap.parse_args(argv)

    path = Path(args.path)
    n = 0
    first_t = last_t = None
    for i, rec in enumerate(iter_records(path)):
        if first_t is None:
            first_t = rec.recv_wall_time
        last_t = rec.recv_wall_time
        n += 1
        if args.lat_lon:
            if len(rec.payload) == OBS_PACKET_BYTES:
                obs = unpack_obs(rec.payload)
                print(f"{i}\t{rec.recv_wall_time!r}\t{obs[0]!r}\t{obs[1]!r}")
            else:
                print(f"{i}\t{rec.recv_wall_time!r}\t<bad size {len(rec.payload)}>")
    if args.summary:
        print(f"records={n} first_t={first_t!r} last_t={last_t!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
