"""Physics replay regression for the HOST-exact plant (Freeze Gate B,
TASK-STATE.md: r01-gsign and r10 try3, 13 columns bit for bit, JSBSim
version pinned).

Two committed HOST Record CSVs (runs/host-parity-2026-10-08, committed as
.gz) are replayed through ``arena.host_plant.HostPlant``: for every row,
the four P1 commands the HOST logged as applied (``player1_*_cmd``) go
through ``plant.step()``, and the 13 state columns in ``FIELDS`` must then
equal the JSBSim properties with ``==``. ``player1_g_acc`` is compared with
the raw ``accelerations/n-pilot-z-norm``: the HOST's convention, not
arena's pull-positive obs[14]. Before any step, the plant must also equal
the HOST's INIT packet (lat, lon, alt, psi, CAS, g) bit for bit.

- r01-gsign: 2570 rows; ic = the HOST's P1 lat/lon, 14146 ft, 232 deg.
- r10-overg try3: 1719 rows; ic = the same lat/lon, 17544 ft, 281 deg; a
  -60 deg dive to 660 kt and a 4 s full pull (raw g down to -10.04, CAS up
  to 686.9 kt; docs/host-parity-runtime-2026-10-08.md §5.4).

The opening of every committed HOST round (added 2026-10-09; the inputs of
runs/opening-parity-2026-10-09/identify_p2_placement.py, read and paired
the way that script reads and pairs them):

- 27 INIT packets (the first OBS a client received: the HOST's state after
  its first run()): HostPlant at the HOST's P1 ic lat/lon, with the
  packet's altitude and heading rounded to integers, must equal the 20
  own-aircraft fields obs[0..19] with ``==``.
- 25 Record CSVs (the rounds above but r10 try1/try2, which have none):
  that plant, stepped once with row 0's applied P1 commands, must equal
  row 0's 13 columns with ``==``.

The two full replays alone cannot pin the order of the ic writes:
r01-gsign and r10 try3 are two of the 7 openings on which the order
HostPlant had until 2026-10-09 (vc second) is exact as well
(runs/opening-parity-2026-10-09/step0/p2_placement_table.txt:104). The 27
openings narrow it to a rule -- vc last, psi before theta and phi -- that
8 of the 120 orders satisfy, all 8 exact on the 20 own fields of every
packet (:94-103). They cannot tell those 8 apart; HostPlant writes one of
them.

Nothing here skips. A different jsbsim, a different f16.xml, a missing CSV,
a CSV whose decompressed size or sha256 differs from the values pinned in
``RUNS``, or a runs/host-parity-2026-10-08/EVIDENCE_MANIFEST.txt line that
no longer records those values (a double pin, as in
tests/test_host_kill_parity.py) FAILS -- deliberately unlike
tests/test_host_gsign.py, which skips on a version mismatch. Every
compared CSV value is the shortest repr of its float64 and no state value
is zero or non-finite (both asserted), so ``float()`` recovers the HOST's
values exactly and ``==`` is a bit-for-bit comparison. The same holds for
the inputs of the openings (``INIT_INPUTS``, ``CSV_FIRST_ROW_INPUTS``),
double-pinned against the EVIDENCE_MANIFEST.txt of
runs/host-parity-2026-10-08 or runs/host-kill-2026-10-09 -- except the 23
probe dumps of 10/08, which are committed as is and not listed in their
folder's manifest, so the values written here are their only pin. An INIT
packet's own fields are compared as the raw float64 they were sent as,
none of them zero or non-finite (asserted).

Negative controls show the comparison separates plants. On r01 each of
these misses from the opening (row 0) by at least 100 ft of altitude:
fuel_mode="legacy_fdm", gear_mode="legacy_fdm", both, and the official
jsbsimFdm.py order that writes ic/vc-kts before the position/altitude
(restated in this file; deliberately not a builder option). Stepping the
HOST plant without the per-step tank lock misses too (0.26 ft). The gear,
both-legacy and no-lock misses match what replay_host.py reported for the
same plants (r01-gsign/replay_out.txt: 395 ft, 1600 ft, 0.256 ft). On the
27 openings, HostPlant's order until 2026-10-09 (lat, lon, h, vc, psi,
theta, phi; restated the same way) reproduces only 7 INIT packets and 7
first rows (step0:104, step0:280), while the same restatement in the HOST
order reproduces all of them.

runs/host-parity-2026-10-08/replay_host.py stays the validated reference
(the committed replay_out.txt files came from it; it writes the ic in the
order HostPlant had until 2026-10-09, which replays r01-gsign and r10 try3
bit for bit as well); this file proves the repo builder reproduces the
same evidence.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import inspect
import io
import math
import os
import struct
import typing
import warnings
import zlib
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional, Tuple

import jsbsim
import numpy as np
import pytest

from arena import config as arena_config
from arena import host_plant as hp
from arena.paths import PROJECT_ROOT

EVIDENCE_DIR = PROJECT_ROOT / "runs" / "host-parity-2026-10-08"
MANIFEST = EVIDENCE_DIR / "EVIDENCE_MANIFEST.txt"
KILL_DIR = PROJECT_ROOT / "runs" / "host-kill-2026-10-09"  # the 10/09 kill rounds, on the same 10/08 HOST

# Written out here too, so that editing the constants in arena/host_plant.py
# alone cannot re-pin the plant (docs/package-diff-2026-10-08.md:144-147).
PINNED_JSBSIM_VERSION = "1.3.1"
PINNED_F16_XML_SHA256 = "78edd90534338204913c35ed50d7c222eecac1b83c454c73ad70bf6d4907ea2f"

# HOST Record CSV column -> JSBSim property (replay_host.py FIELDS).
FIELDS: Tuple[Tuple[str, str], ...] = (
    ("player1_lat_deg", "position/lat-gc-deg"),
    ("player1_lon_deg", "position/long-gc-deg"),
    ("player1_alt_ft", "position/h-sl-ft"),
    ("player1_roll_deg", "attitude/phi-deg"),
    ("player1_pitch_deg", "attitude/theta-deg"),
    ("player1_yaw_deg", "attitude/psi-deg"),
    ("player1_vn_fps", "velocities/v-north-fps"),
    ("player1_ve_fps", "velocities/v-east-fps"),
    ("player1_vd_fps", "velocities/v-down-fps"),
    ("player1_p_radps", "velocities/p-rad_sec"),
    ("player1_q_radps", "velocities/q-rad_sec"),
    ("player1_r_radps", "velocities/r-rad_sec"),
    ("player1_g_acc", "accelerations/n-pilot-z-norm"),  # raw, as the HOST logs and sends it
)
# The commands the HOST applied on each row, in plant.step() order.
COMMAND_COLUMNS = ("player1_aileron_cmd", "player1_elevator_cmd", "player1_rudder_cmd", "player1_throttle_cmd")

# INIT packet field -> JSBSim property (OBS indices 0, 1, 2, 5, 12, 14).
INIT_PROPS: Tuple[Tuple[str, str], ...] = (
    ("lat", "position/lat-gc-deg"),
    ("lon", "position/long-gc-deg"),
    ("alt", "position/h-sl-ft"),
    ("psi", "attitude/psi-deg"),
    ("vc_fps", "velocities/vc-fps"),
    ("g", "accelerations/n-pilot-z-norm"),
)

# The HOST's OBS packet, obs[0..19]: the 20 own-aircraft fields, in order. A copy of
# arena/sim.py:54-62 OWN_ICD_PROPS (in the order of player1_Loadmodel.py:59-86 OBS_ICD_KEYS,
# arena/sim.py:41), written out because importing arena.sim loads the gitignored official
# jsbsimFdm.py, and this file uses committed files only. obs[14] is the raw n-pilot-z-norm, as
# the 10/08 HOST sends it (docs/host-parity-runtime-2026-10-08.md §5.1, obs row).
OBS_OWN_PROPS: Tuple[str, ...] = (
    "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft",
    "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
    "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
    "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
    "velocities/vc-fps", "velocities/vt-fps", "accelerations/n-pilot-z-norm",
    "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
    "aero/alpha-deg", "aero/beta-deg",
)


class Run(NamedTuple):
    entry: str  # EVIDENCE_MANIFEST.txt path of the original CSV; committed as <entry>.gz
    nbytes: int  # decompressed size; the manifest line must record the same
    sha256: str  # sha256 of the decompressed bytes; the manifest line must record the same
    rows: int  # data rows = replayed steps
    alt_ft: float  # the HOST's integer ic altitude
    psi_deg: float  # the HOST's integer ic heading
    init_packet: Dict[str, float]  # the HOST's INIT packet: its state after its first run()


# Per run: nbytes and sha256 as EVIDENCE_MANIFEST.txt records them (lines 6
# and 64), written out here too so that editing the manifest alone cannot
# re-pin the data (the double pin of tests/test_host_kill_parity.py). The
# rest from runs/host-parity-2026-10-08/<run>/replay_out.txt: line 1 is the
# INIT packet (the probe's first OBS, printed with repr); the "[new pre=0]"
# lines give the integer ic altitude/heading and "bit-exact rows N/N".
RUNS: Dict[str, Run] = {
    "r01-gsign": Run(
        entry="r01-gsign/飛行競賽Host端Record_20261008_1914.csv",
        nbytes=2527154,
        sha256="9f8a0e2f7304844c2dd3d905dadf50954c3be8e6816f8900e7f78675dc2b3517",
        rows=2570,
        alt_ft=14146.0,
        psi_deg=232.0,
        init_packet={"lat": 25.328263796087967, "lon": 121.21687476503614, "alt": 14146.000005733222,
                     "psi": 231.9999880443421, "vc_fps": 573.7080664075129, "g": -0.4637808150101655},
    ),
    "r10-overg-try3": Run(
        entry="r10-overg/try3_host_record.csv",
        nbytes=1660634,
        sha256="988b6ecd9c440ab391c63dffef4d4d6a30497cba1f51072aff59c259b6240e3d",
        rows=1719,
        alt_ft=17544.0,
        psi_deg=281.0,
        init_packet={"lat": 25.328289809462987, "lon": 121.2168662125073, "alt": 17544.00000302866,
                     "psi": 280.9999843654344, "vc_fps": 573.7131097836298, "g": -0.45757381342282244},
    ),
}


class Committed(NamedTuple):
    folder: Path  # EVIDENCE_DIR or KILL_DIR
    path: str  # the committed file under folder; a .gz is decompressed before the pins apply
    entry: Optional[str]  # the folder's EVIDENCE_MANIFEST.txt line of the original, or None: not listed
    nbytes: int  # size of the original; the manifest line, if any, must record the same
    sha256: str  # sha256 of the original; the manifest line, if any, must record the same


def _packed(folder: Path, entry: str, nbytes: int, sha256: str) -> Committed:
    """A file pack_evidence.py committed as ``<entry>.gz``, listed in the folder's manifest."""
    return Committed(folder, entry + ".gz", entry, nbytes, sha256)


# The 27 committed INIT packets: the first 208-byte OBS of each raw dump, the HOST's state after
# its first run(). Labels, files, sizes and sha256 as identify_p2_placement.py PARITY_INPUTS and
# KILL_INPUTS (runs/opening-parity-2026-10-09; the "# input" lines of step0/p2_placement_table.txt):
# 23 probe dumps of 10/08, committed as is and absent from that folder's EVIDENCE_MANIFEST.txt (so
# pinned here only), and the player's --dump-raw of the four 10/09 kill rounds that have one (r03
# never left standby; its dump is empty), pinned here and by that folder's manifest.
INIT_INPUTS: Dict[str, Committed] = {
    "r01-gsign/probe": Committed(EVIDENCE_DIR, "r01-gsign/probe_obs.bin", None, 787160,
                                 "f405c7943cddb7ab0284f0f07d15e036ead0a35b0ae669949a09c74124aea2a3"),
    "r02-statesw/probe": Committed(EVIDENCE_DIR, "r02-statesw/probe_obs.bin", None, 441760,
                                   "4b7c30f156a71783a8617a8dced5f30e759e47b2cfa43862f8535adab70888a1"),
    "r03-init-stay0/probe": Committed(EVIDENCE_DIR, "r03-init-stay0/probe_obs.bin", None, 189860,
                                      "b207f4a8f8b8f6a1c9b8e908f70f031cd1a63351ff3265ab6bf62ebd32201846"),
    "r04-init-stay1/probe": Committed(EVIDENCE_DIR, "r04-init-stay1/probe_obs.bin", None, 192280,
                                      "f7b07695eb8b8558fcaaa046fd789c5a287eb531c574841e3feb8d09fab3d44a"),
    "r05-init-direct2/probe": Committed(EVIDENCE_DIR, "r05-init-direct2/probe_obs.bin", None, 190740,
                                        "d1062b5430062953b7e1137ac53de657a4ae44a05b03f247efa29768817bc69e"),
    "r06-reconnect/A": Committed(EVIDENCE_DIR, "r06-reconnect/A_obs.bin", None, 301400,
                                 "a7f8945cbf8aed3652171f6e2b017d3cfce377b33e890f80836876615bed6cd4"),
    "r07-geometry/g01": Committed(EVIDENCE_DIR, "r07-geometry/g01_obs.bin", None, 72160,
                                  "f84151eed69ec6a44fc739f5a5bf4f82616d67d9423e9e60fc0e79f8442bb1d2"),
    "r07-geometry/g02": Committed(EVIDENCE_DIR, "r07-geometry/g02_obs.bin", None, 72600,
                                  "3991bbf751e943f62d3eef798c6a509be08b53cda36d3cae0e30f46ca1da58a7"),
    "r07-geometry/g03": Committed(EVIDENCE_DIR, "r07-geometry/g03_obs.bin", None, 72380,
                                  "e0ba2da327f4f9b2e4b3e8676a77baff2a990763df6dea5ea52c362d359d060d"),
    "r07-geometry/g04": Committed(EVIDENCE_DIR, "r07-geometry/g04_obs.bin", None, 71720,
                                  "e745277ed4fa8ffa3b7113d5061c4ee20325abd8597fd48ca24f9c187f942850"),
    "r07-geometry/g05": Committed(EVIDENCE_DIR, "r07-geometry/g05_obs.bin", None, 71940,
                                  "dc2ea71bb68b47d3b180e78c9ac0449d95d2e1332ef220b743d257e9ef07bdc9"),
    "r07-geometry/g06": Committed(EVIDENCE_DIR, "r07-geometry/g06_obs.bin", None, 72160,
                                  "1bca4f32f17ed56df2b239f35eb0cf3087768c2bd969ff8aede8dbdb7e680870"),
    "r07-geometry/g07": Committed(EVIDENCE_DIR, "r07-geometry/g07_obs.bin", None, 72160,
                                  "fb7ee30db0953fa662dbabf3512d89d67dea6db20a0c58b73a255fbdf315e0c4"),
    "r07-geometry/g08": Committed(EVIDENCE_DIR, "r07-geometry/g08_obs.bin", None, 72380,
                                  "799313d236b5480af92aa4cc99d14e8ca971018aee2555c2273de6f7a15abbc0"),
    "r07-geometry/g09": Committed(EVIDENCE_DIR, "r07-geometry/g09_obs.bin", None, 71940,
                                  "83dc35225d6ac2985d0ecc70834b7468e065aa11ca030e5800fa8207f1d07eed"),
    "r07-geometry/g10": Committed(EVIDENCE_DIR, "r07-geometry/g10_obs.bin", None, 72160,
                                  "6060fc3f357eb0a11f60eb8b1e6a617c2f9aa8db8b5a0551aa2bdf09cd532882"),
    "r07-geometry/g11": Committed(EVIDENCE_DIR, "r07-geometry/g11_obs.bin", None, 72160,
                                  "1c1462d366e3553f0425048ccef1eb578ebccfb9abdbe316d53740ad1aeecfaf"),
    "r07-geometry/g12": Committed(EVIDENCE_DIR, "r07-geometry/g12_obs.bin", None, 72380,
                                  "0d9786a28d00e2de4b6051ba35f207e35856af78dcf4d0cfa0d687c218ee9dd2"),
    "r08-crash/probe": Committed(EVIDENCE_DIR, "r08-crash/probe_obs.bin", None, 594880,
                                 "16b6d11570efbec982aec817adaa26383acf5fb19d28625b864ef4774e75edd4"),
    "r09-ig/probe": Committed(EVIDENCE_DIR, "r09-ig/probe_obs.bin", None, 322960,
                              "3c3f72ba3dbc4d99116a073a8acad058b6bf471b04265e2b5bee8ec02dfee022"),
    "r10-overg/try1": Committed(EVIDENCE_DIR, "r10-overg/try1_obs.bin", None, 52800,
                                "aaae5b9d8de7d7a0ea8cfda882ebfe72016931ce9ab40741875e0b22752f1081"),
    "r10-overg/try2": Committed(EVIDENCE_DIR, "r10-overg/try2_obs.bin", None, 51700,
                                "086298ce59e3730100398f0587d9393e4e128a3811a64aed067ca5cc2fd5e1b0"),
    "r10-overg/try3": Committed(EVIDENCE_DIR, "r10-overg/try3_obs.bin", None, 412720,
                                "ec55b6f606f1906b1743cb958968d0910e812c2f096c0e6398fc39951a8d03bf"),
    "host-kill/r01": _packed(KILL_DIR, "r01/p1_raw_obs.bin", 1342660,
                             "3b73751fd3f738265900b496d9793e612fa3b71470630a1008599196897a0f6a"),
    "host-kill/r02": _packed(KILL_DIR, "r02/p1_raw_obs.bin", 2443100,
                             "99b944358fbaacb537a0cf26ccb88d4b3b3a288b6345b0a61fd29f1f89374dc2"),
    "host-kill/r04": _packed(KILL_DIR, "r04/p1_raw_obs.bin", 1647580,
                             "f8a6705fe0b1303b92b75b11a72ef5136a4e049dce1037d6e4ba32a9c9090f76"),
    "host-kill/r05": _packed(KILL_DIR, "r05/p1_raw_obs.bin", 2824800,
                             "734e91774506f9eaba18585f6944a75cf139b8ccc99a6d2bb1b055d560372771"),
}

# The Record CSV of each INIT_INPUTS round that has one (r10 try1/try2 have none), under the same
# label: identify_p2_placement.py CSV_INPUTS, which pairs CSV and INIT packet by that label. Row 0
# is the first step after START. Pinned here and by the folder's EVIDENCE_MANIFEST.txt line.
CSV_FIRST_ROW_INPUTS: Dict[str, Committed] = {
    "r01-gsign/probe": _packed(EVIDENCE_DIR, "r01-gsign/飛行競賽Host端Record_20261008_1914.csv", 2527154,
                               "9f8a0e2f7304844c2dd3d905dadf50954c3be8e6816f8900e7f78675dc2b3517"),
    "r02-statesw/probe": _packed(EVIDENCE_DIR, "r02-statesw/飛行競賽Host端Record_20261008_1926.csv", 1769171,
                                 "df8f987fd6841a7de0480723d602b0f7a1965b35411d3cfd3f2dc65396fcdd2d"),
    "r03-init-stay0/probe": _packed(EVIDENCE_DIR, "r03-init-stay0/飛行競賽Host端Record_20261008_1927.csv", 609434,
                                    "adcda9cfdb5c0374518c668ab7d39355249fcef54a571956b43db2ade8b9864a"),
    "r04-init-stay1/probe": _packed(EVIDENCE_DIR, "r04-init-stay1/飛行競賽Host端Record_20261008_1928.csv", 604036,
                                    "2cecdb08144ded83b06f7b4ba8341e9bccf86ad87be8b95d5f75f913bc2c79d3"),
    "r05-init-direct2/probe": _packed(EVIDENCE_DIR, "r05-init-direct2/飛行競賽Host端Record_20261008_1929.csv",
                                      608807, "6422a32e86bc2ce9ad647009f0d3608895603cab8a1e84abda484579c2f209cc"),
    "r06-reconnect/A": _packed(EVIDENCE_DIR, "r06-reconnect/飛行競賽Host端Record_20261008_1930.csv", 5714052,
                               "9b256a51209c865dc1c9fca5f250f949962d9377829319ce7a856c3badd1e050"),
    "r07-geometry/g01": _packed(EVIDENCE_DIR, "r07-geometry/g01_host_record.csv", 198491,
                                "a7542d956eb397e896f2003603525c01047ff909c4ba7d65bf21c6b056ff8136"),
    "r07-geometry/g02": _packed(EVIDENCE_DIR, "r07-geometry/g02_host_record.csv", 196677,
                                "76064479cde26a74134ba23fdb92f8fb1930772c5b2a00f135de0c6fac7693f6"),
    "r07-geometry/g03": _packed(EVIDENCE_DIR, "r07-geometry/g03_host_record.csv", 195741,
                                "f3a5b9ea214b9c3db2739838573ad92649c5411da57d6387198cc5eba8633d14"),
    "r07-geometry/g04": _packed(EVIDENCE_DIR, "r07-geometry/g04_host_record.csv", 194292,
                                "02c6df1b40c04c38aaffb368388c44db016774d55f15809e65bbca4c8c0fc132"),
    "r07-geometry/g05": _packed(EVIDENCE_DIR, "r07-geometry/g05_host_record.csv", 197377,
                                "ba3ac894d7a488075d25f714fe843dbd01262358b0215802e181aeb61e95ccaf"),
    "r07-geometry/g06": _packed(EVIDENCE_DIR, "r07-geometry/g06_host_record.csv", 197254,
                                "9a4d2a23e371e017a76f397b7d6a735ff6d5b1ebe8deb7b3fcf9ea080005c35d"),
    "r07-geometry/g07": _packed(EVIDENCE_DIR, "r07-geometry/g07_host_record.csv", 198231,
                                "73af8b9bd46bc9c1e5145724346c107a38853de3b8c52b58a113b59ebb1ffcad"),
    "r07-geometry/g08": _packed(EVIDENCE_DIR, "r07-geometry/g08_host_record.csv", 196083,
                                "636be2c3073a931b1edaabd1dc9a5c48e2e90c68e8f01a0006fa5477d0596744"),
    "r07-geometry/g09": _packed(EVIDENCE_DIR, "r07-geometry/g09_host_record.csv", 196021,
                                "d4750d5db962aa8a22e4ca72e6d05afde394bc006a1510d5d811420b14d6594e"),
    "r07-geometry/g10": _packed(EVIDENCE_DIR, "r07-geometry/g10_host_record.csv", 196641,
                                "0b683c5ecf79c18fd35d74909a4b5c7a983cdeebec084f19a64259cb1844fb8d"),
    "r07-geometry/g11": _packed(EVIDENCE_DIR, "r07-geometry/g11_host_record.csv", 194677,
                                "c18f9c04e86daa748442fabebd74182a88213af919bef401cc1ceab4d90c6c88"),
    "r07-geometry/g12": _packed(EVIDENCE_DIR, "r07-geometry/g12_host_record.csv", 199771,
                                "81da11a2985f1acda07a2d946eda8f6c475cb28df31720f5ce9f82a8c78fdea4"),
    "r08-crash/probe": _packed(EVIDENCE_DIR, "r08-crash/飛行競賽Host端Record_20261008_1939.csv", 2436091,
                               "eb3a9c88d6d86936ece9dfbad54d556f964b2c8a4745c63bc4288721e7799fd3"),
    "r09-ig/probe": _packed(EVIDENCE_DIR, "r09-ig/飛行競賽Host端Record_20261008_1944.csv", 1192808,
                            "aa5f59ba121b5d1a27d1e46588cf83fe83cbfbfc2d7761a814219468b0f3382c"),
    "r10-overg/try3": _packed(EVIDENCE_DIR, "r10-overg/try3_host_record.csv", 1660634,
                              "988b6ecd9c440ab391c63dffef4d4d6a30497cba1f51072aff59c259b6240e3d"),
    "host-kill/r01": _packed(KILL_DIR, "r01/飛行競賽Host端Record_20261009_0101.csv", 5586059,
                             "17a2640c5ee196f0313a4db73b226392a3e6d921e340a79459a256885d5f3e6f"),
    "host-kill/r02": _packed(KILL_DIR, "r02/飛行競賽Host端Record_20261009_0104.csv", 9993826,
                             "2f908e960d597133dac9377169377fca3e6f61e1b69c496988bdf023bb4392d7"),
    "host-kill/r04": _packed(KILL_DIR, "r04/飛行競賽Host端Record_20261009_0355.csv", 6531225,
                             "777a80f6763de975afbaba1dba8a7461c3bfd46a9663497af86281b64f384000"),
    "host-kill/r05": _packed(KILL_DIR, "r05/飛行競賽Host端Record_20261009_0400.csv", 12024893,
                             "734a0ca3123319d1c4b383144be4b2b8a387d17f7db5a04f983381b11c69caba"),
}

# The opening sample of each RUNS run: replay_out.txt line 1 printed this dump's first OBS.
RUN_SAMPLES: Dict[str, str] = {"r01-gsign": "r01-gsign/probe", "r10-overg-try3": "r10-overg/try3"}

# A negative control has to miss by at least this much altitude somewhere in
# the r01 replay (measured: 394.5 to 6054 ft); float rounding is ~1e-9 ft.
UNAMBIGUOUS_ALT_FT = 100.0

# label -> (fuel_mode, gear_mode, the max altitude error replay_host.py
# reported for the same plant on r01, or None). r01-gsign/replay_out.txt,
# pre=0: variant gear_down alt_ft=3.95e+02; variant legacy alt_ft=1.60e+03.
LEGACY_CONTROLS: Dict[str, Tuple[str, str, Optional[float]]] = {
    # replay_host.py has no matching variant (its VARIANTS, :59-63, are new,
    # nolock, gear_down and legacy; none has the gear up with the model's
    # default fuel), so this control is a new measurement, not a reproduction:
    # max altitude error 2306.33 ft on r01 (this file's replay, 2026-10-09).
    "fuel_legacy": ("legacy_fdm", "host_up", None),
    "gear_legacy": ("host_full", "legacy_fdm", 395.0),
    "both_legacy": ("legacy_fdm", "legacy_fdm", 1600.0),
}
# r01-gsign/replay_out.txt, variant nolock pre=0: alt_ft=2.56e-01.
NOLOCK_ALT_FT = 0.256
# replay_out.txt prints three significant digits.
REPLAY_OUT_REL_TOL = 0.01

# The HOST build sequence restated for the IC-order controls, independently of
# arena.host_plant (replay_host.py P1_ORIGIN, TANKS, GEAR, CMD_PROPS).
_P1_IC_LAT_LON = (25.32828342360086, 121.21690255898146)
_TANKS_FULL = (
    ("propulsion/tank[0]/contents-lbs", 3486.0),
    ("propulsion/tank[1]/contents-lbs", 3486.0),
    ("propulsion/tank[2]/contents-lbs", 2991.0),
    ("propulsion/tank[3]/contents-lbs", 2991.0),
)
_GEAR_PROPS = ("gear/gear-cmd-norm", "gear/gear-pos-norm", "gear/unit[0]/pos-norm", "gear/unit[1]/pos-norm",
               "gear/unit[2]/pos-norm")
_COMMAND_PROPS = ("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm")

# The seven ic writes as five order items, the position block keeping its order lat, lon, h
# (runs/opening-parity-2026-10-09/opening_lib.py IC_ITEMS); _restated_plant() writes them.
# arena/host_plant.py since 2026-10-09: one of the 8 orders exact on all 27 INIT packets
# (step0:96-103), which the data cannot tell apart.
HOSTPLANT_IC_ORDER = ("POS", "PSI", "TH", "PHI", "VC")
OLD_HOSTPLANT_IC_ORDER = ("POS", "VC", "PSI", "TH", "PHI")  # arena/host_plant.py until then; replay_host.py
OFFICIAL_IC_ORDER = ("VC", "POS", "PSI", "TH", "PHI")  # jsbsimFdm.py: :67 vc, :70-72 position, :75-77 attitude

# What step 0 measured for OLD_HOSTPLANT_IC_ORDER (runs/opening-parity-2026-10-09/step0/
# p2_placement_table.txt, built by HostPlant as committed in 8ea17ab): exact on 7/27 INIT
# packets (:104) -- these 7, the rows of section 1 that say 20/20 (:46-72) -- and on 7/25
# one-step replays of a Record CSV's first row (:280). Step 0 printed only that count; which 7
# first rows they are was measured with this test on 2026-10-09 (``pytest -rP``): the same 7
# openings.
OLD_ORDER_EXACT_INIT_SAMPLES = ("r01-gsign/probe", "r03-init-stay0/probe", "r07-geometry/g03", "r08-crash/probe",
                                "r10-overg/try3", "host-kill/r01", "host-kill/r02")
OLD_ORDER_EXACT_FIRST_ROWS = ("r01-gsign/probe", "r03-init-stay0/probe", "r07-geometry/g03", "r08-crash/probe",
                              "r10-overg/try3", "host-kill/r01", "host-kill/r02")


class HostCsv(NamedTuple):
    problems: Tuple[str, ...]  # why this is not the committed evidence; empty when it is
    rows: Tuple[Dict[str, float], ...]
    not_repr: int  # compared values whose text is not repr(float(text))
    zero_or_nonfinite: int  # state values that are +-0.0, inf or nan


def _load(run: Run) -> HostCsv:
    """Check that the manifest line for ``entry`` records the size and
    sha256 pinned in ``run``, decompress ``<entry>.gz`` and check it against
    them, then parse the compared columns with ``float()``. Problems are
    recorded, not raised, so the tests FAIL on them (a raising fixture would
    only ERROR)."""
    gz_path = EVIDENCE_DIR / (run.entry + ".gz")
    missing = [p for p in (MANIFEST, gz_path) if not p.is_file()]
    if missing:
        return HostCsv(tuple(f"missing committed evidence: {p}" for p in missing), (), 0, 0)
    lines = MANIFEST.read_text(encoding="utf-8").splitlines()
    hits = [cols for cols in (line.split("\t") for line in lines) if cols[0] == run.entry]
    if len(hits) != 1 or len(hits[0]) < 3:
        return HostCsv((f"{MANIFEST}: expected one '<path>\\t<bytes>\\t<sha256>' line for {run.entry}, got {hits}",),
                       (), 0, 0)
    recorded, pinned = tuple(hits[0][1:3]), (str(run.nbytes), run.sha256)
    if recorded != pinned:
        return HostCsv((f"{MANIFEST.name} now records {recorded} for {run.entry}; this test pins {pinned}",), (), 0, 0)
    try:
        raw = gzip.decompress(gz_path.read_bytes())
    except (OSError, EOFError, zlib.error) as exc:
        return HostCsv((f"{gz_path} does not decompress: {exc!r}",), (), 0, 0)
    got_sha = hashlib.sha256(raw).hexdigest()
    if (len(raw), got_sha) != (run.nbytes, run.sha256):
        return HostCsv((f"{gz_path} decompresses to {len(raw)} B, sha256 {got_sha}; "
                        f"pinned here and in {MANIFEST.name}: {run.nbytes} B, sha256 {run.sha256}",), (), 0, 0)
    state_columns = {col for col, _ in FIELDS}
    columns = COMMAND_COLUMNS + tuple(col for col, _ in FIELDS)
    rows = []
    not_repr = zero_or_nonfinite = 0
    for record in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        row = {}
        for col in columns:
            text = record[col]
            value = float(text)
            not_repr += repr(value) != text
            if col in state_columns and (value == 0.0 or not math.isfinite(value)):
                zero_or_nonfinite += 1
            row[col] = value
        rows.append(row)
    return HostCsv((), tuple(rows), not_repr, zero_or_nonfinite)


@pytest.fixture(scope="module")
def evidence() -> Dict[str, HostCsv]:
    """Both committed HOST CSVs, read and checked once per module."""
    return {name: _load(run) for name, run in RUNS.items()}


@pytest.fixture(scope="module")
def pins() -> Tuple[str, ...]:
    """Why this JSBSim is not the HOST's; empty when both pins hold."""
    problems = []
    if jsbsim.__version__ != PINNED_JSBSIM_VERSION:
        problems.append(f"jsbsim {jsbsim.__version__} is not the HOST's {PINNED_JSBSIM_VERSION}")
    path = hp.f16_xml_path()
    if not path.is_file():
        problems.append(f"missing {path}")
    elif hp.f16_xml_sha256() != PINNED_F16_XML_SHA256:
        problems.append(f"{path} sha256 {hp.f16_xml_sha256()} is not the HOST payload's {PINNED_F16_XML_SHA256}")
    return tuple(problems)


def _checked_rows(pins: Tuple[str, ...], evidence: Dict[str, HostCsv], name: str) -> Tuple[Dict[str, float], ...]:
    """The rows of one CSV, after asserting the JSBSim pins and the data
    pins; either failing FAILS the calling test with the reason."""
    assert not pins, "JSBSim is not the HOST's: " + "; ".join(pins)
    host = evidence[name]
    assert not host.problems, "\n".join(host.problems)
    return host.rows


def _host_plant(run: Run, *, fuel_mode: str, gear_mode: str) -> hp.HostPlant:
    return hp.HostPlant(lat_deg=hp.HOST_P1_IC_LAT_DEG, lon_deg=hp.HOST_P1_IC_LON_DEG, alt_ft=run.alt_ft,
                        psi_deg=run.psi_deg, fuel_mode=fuel_mode, gear_mode=gear_mode)


class Replay(NamedTuple):
    rows: int
    exact_rows: int  # rows on which all 13 columns are equal
    first_mismatch: Optional[Tuple[int, str, float, float]]  # (row, column, HOST, replay)
    max_err: Dict[str, float]  # column -> max |replay - HOST|; nan if any error was nan

    def summary(self) -> str:
        first = "none"
        if self.first_mismatch is not None:
            row, col, host, got = self.first_mismatch
            first = f"row {row} {col}: HOST {host!r}, replay {got!r}"
        errs = " ".join(f"{col.split('_', 1)[1]}={err:.2e}" for col, err in self.max_err.items())
        return f"bit-exact rows {self.exact_rows}/{self.rows}; first mismatch: {first}; max|replay - HOST|: {errs}"


def _replay(step: Callable[..., object], fdm: jsbsim.FGFDMExec, rows) -> Replay:
    """Feed every row's four applied commands to ``step``, then compare the
    13 state columns with ``fdm``'s properties using ``==``."""
    max_err = {col: 0.0 for col, _ in FIELDS}
    first = None
    exact_rows = 0
    for i, row in enumerate(rows):
        step(*(row[col] for col in COMMAND_COLUMNS))
        exact = True
        for col, prop in FIELDS:
            got, want = fdm[prop], row[col]
            if got != want:
                exact = False
                err = abs(got - want)
                if math.isnan(err) or err > max_err[col]:  # NaN sticks; max(0.0, nan) would be 0.0
                    max_err[col] = err
                if first is None:
                    first = (i, col, want, got)
        exact_rows += exact
    return Replay(len(rows), exact_rows, first, max_err)


def _assert_misses_from_the_opening(result: Replay, label: str) -> None:
    """Not bit-exact, off from the very first row, and by at least
    UNAMBIGUOUS_ALT_FT of altitude somewhere in the replay."""
    assert result.first_mismatch is not None, f"{label}: bit-exact on r01, the replay cannot tell it from the HOST's"
    assert result.first_mismatch[0] == 0, f"{label}: expected a miss from row 0 (the opening); {result.summary()}"
    assert result.max_err["player1_alt_ft"] >= UNAMBIGUOUS_ALT_FT, f"{label}: {result.summary()}"


# A raw OBS dump (the probe's *_obs.bin, the player's --dump-raw file) is a sequence of records:
# a '<dI' header (receive time, payload length), then the payload (parity_lib.py RAW).
_RAW_RECORD_HEADER = struct.Struct("<dI")
_OBS_PACKET = struct.Struct("<26d")  # one OBS: 26 float64, 208 bytes


class InitPackets(NamedTuple):
    problems: Tuple[str, ...]  # why this is not the committed evidence; empty when it is
    packets: Dict[str, Tuple[float, ...]]  # INIT_INPUTS label -> its INIT packet, 26 float64


class FirstRows(NamedTuple):
    problems: Tuple[str, ...]  # why this is not the committed evidence; empty when it is
    rows: Dict[str, Dict[str, float]]  # CSV_FIRST_ROW_INPUTS label -> row 0's compared columns
    not_repr: int  # compared values whose text is not repr(float(text))
    zero_or_nonfinite: int  # state values that are +-0.0, inf or nan


def _manifest_problem(manifest: Path, entry: str, nbytes: int, sha256: str) -> Optional[str]:
    """Why ``manifest`` does not record exactly one ``entry`` line with ``nbytes`` and
    ``sha256``; None when it does (the check _load() makes for RUNS)."""
    if not manifest.is_file():
        return f"missing committed evidence: {manifest}"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    hits = [cols for cols in (line.split("\t") for line in lines) if cols[0] == entry]
    if len(hits) != 1 or len(hits[0]) < 3:
        return f"{manifest}: expected one '<path>\\t<bytes>\\t<sha256>' line for {entry}, got {hits}"
    recorded, pinned = tuple(hits[0][1:3]), (str(nbytes), sha256)
    if recorded != pinned:
        return f"{manifest} now records {recorded} for {entry}; this test pins {pinned}"
    return None


def _original_bytes(src: Committed) -> Tuple[Optional[bytes], Optional[str]]:
    """The original of one committed input, checked against its pins: the manifest line (when
    ``src.entry`` is listed), then the size and sha256 of the committed file, decompressed if
    it is a .gz. (bytes, None), or (None, why not): recorded, not raised, so the tests FAIL."""
    path = src.folder / src.path
    if not path.is_file():
        return None, f"missing committed evidence: {path}"
    if src.entry is not None:
        problem = _manifest_problem(src.folder / "EVIDENCE_MANIFEST.txt", src.entry, src.nbytes, src.sha256)
        if problem:
            return None, problem
    data = path.read_bytes()
    if path.suffix == ".gz":
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError, zlib.error) as exc:
            return None, f"{path} does not decompress: {exc!r}"
    got_sha = hashlib.sha256(data).hexdigest()
    if (len(data), got_sha) != (src.nbytes, src.sha256):
        form = "decompressed" if path.suffix == ".gz" else "as committed"
        return None, (f"{path} ({form}) is {len(data)} B, sha256 {got_sha}; "
                      f"pinned: {src.nbytes} B, sha256 {src.sha256}")
    return data, None


def _first_obs(dump: bytes) -> Optional[Tuple[float, ...]]:
    """The first 208-byte payload of a raw OBS dump as 26 float64: the INIT packet
    (identify_p2_placement.py first_obs()). None if the dump has none."""
    off = 0
    while off + _RAW_RECORD_HEADER.size <= len(dump):
        _t, n = _RAW_RECORD_HEADER.unpack_from(dump, off)
        off += _RAW_RECORD_HEADER.size
        if off + n > len(dump):
            break
        if n == _OBS_PACKET.size:
            return _OBS_PACKET.unpack_from(dump, off)
        off += n
    return None


def _load_init_packets() -> InitPackets:
    problems, packets = [], {}
    for label, src in INIT_INPUTS.items():
        data, problem = _original_bytes(src)
        if problem:
            problems.append(f"{label}: {problem}")
            continue
        obs = _first_obs(data)
        if obs is None:
            problems.append(f"{label}: no 208-byte OBS in {src.folder / src.path}")
            continue
        packets[label] = obs
    return InitPackets(tuple(problems), packets)


def _load_first_rows() -> FirstRows:
    """Row 0 of every CSV_FIRST_ROW_INPUTS file; the compared columns parsed and counted as in
    _load()."""
    state_columns = {col for col, _ in FIELDS}
    columns = COMMAND_COLUMNS + tuple(col for col, _ in FIELDS)
    problems, rows = [], {}
    not_repr = zero_or_nonfinite = 0
    for label, src in CSV_FIRST_ROW_INPUTS.items():
        data, problem = _original_bytes(src)
        if problem:
            problems.append(f"{label}: {problem}")
            continue
        record = next(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")), None)
        if record is None:
            problems.append(f"{label}: no data row in {src.folder / src.path}")
            continue
        row = {}
        for col in columns:
            text = record[col]
            value = float(text)
            not_repr += repr(value) != text
            if col in state_columns and (value == 0.0 or not math.isfinite(value)):
                zero_or_nonfinite += 1
            row[col] = value
        rows[label] = row
    return FirstRows(tuple(problems), rows, not_repr, zero_or_nonfinite)


@pytest.fixture(scope="module")
def init_packets() -> InitPackets:
    """The 27 committed INIT packets, read and checked once per module."""
    return _load_init_packets()


@pytest.fixture(scope="module")
def first_rows() -> FirstRows:
    """Row 0 of the 25 committed Record CSVs, read and checked once per module."""
    return _load_first_rows()


def _checked_packets(pins: Tuple[str, ...], init_packets: InitPackets) -> Dict[str, Tuple[float, ...]]:
    """The INIT packets, after asserting the JSBSim pins and the data pins; either failing
    FAILS the calling test with the reason."""
    assert not pins, "JSBSim is not the HOST's: " + "; ".join(pins)
    assert not init_packets.problems, "\n".join(init_packets.problems)
    return init_packets.packets


def _checked_first_rows(first_rows: FirstRows) -> Dict[str, Dict[str, float]]:
    """The first rows, after asserting the data pins."""
    assert not first_rows.problems, "\n".join(first_rows.problems)
    return first_rows.rows


def _integer_ic(obs: Tuple[float, ...]) -> Tuple[float, float]:
    """The HOST's integer ic altitude (ft) and heading (deg) behind an INIT packet: obs[2] and
    obs[5] rounded, as identify_p2_placement.py does. The packet is the state after the first
    run(), within 0.01 of them (test_init_packets_are_the_committed_evidence)."""
    return float(round(obs[2])), float(round(obs[5]))


def _opening_plant(obs: Tuple[float, ...]) -> hp.HostPlant:
    """The HOST plant of one round's P1: HostPlant at the HOST's P1 ic lat/lon with the integer
    ic altitude and heading behind ``obs``, host_full, host_up."""
    alt_ft, psi_deg = _integer_ic(obs)
    return hp.HostPlant(lat_deg=hp.HOST_P1_IC_LAT_DEG, lon_deg=hp.HOST_P1_IC_LON_DEG, alt_ft=alt_ft,
                        psi_deg=psi_deg, fuel_mode="host_full", gear_mode="host_up")


def _own_misses(fdm: jsbsim.FGFDMExec, obs: Tuple[float, ...]) -> Dict[str, float]:
    """The own fields on which ``fdm`` is not the INIT packet: property -> plant - HOST."""
    return {prop: fdm[prop] - obs[i] for i, prop in enumerate(OBS_OWN_PROPS) if fdm[prop] != obs[i]}


def _row_misses(fdm: jsbsim.FGFDMExec, row: Dict[str, float]) -> Dict[str, float]:
    """The FIELDS columns on which ``fdm`` is not the CSV row: column -> plant - HOST."""
    return {col: fdm[prop] - row[col] for col, prop in FIELDS if fdm[prop] != row[col]}


# ---- pins ------------------------------------------------------------------


def test_jsbsim_is_the_hosts_version():
    """FAILS (never skips) unless this is JSBSim 1.3.1, the version bundled
    in the 10/08 HOST exe."""
    assert hp.JSBSIM_VERSION == PINNED_JSBSIM_VERSION
    assert hp.jsbsim_version() == jsbsim.__version__
    assert jsbsim.__version__ == PINNED_JSBSIM_VERSION, (
        f"jsbsim {jsbsim.__version__} is installed; the 10/08 HOST runs {PINNED_JSBSIM_VERSION} "
        "(docs/package-diff-2026-10-08.md:144). HostPlant is proven HOST-exact only under that pin."
    )


def test_f16_xml_is_the_host_payload_copy():
    """FAILS unless the f16.xml a HostPlant loads is byte-identical to the
    HOST payload's, and the helper hashes the file the plant actually loads."""
    assert hp.F16_XML_SHA256 == PINNED_F16_XML_SHA256
    path = hp.f16_xml_path()
    assert path.is_file(), f"missing {path}"
    sha = hp.f16_xml_sha256()
    assert sha == PINNED_F16_XML_SHA256, (
        f"{path} has sha256 {sha}; the 10/08 HOST payload's f16.xml is {PINNED_F16_XML_SHA256} "
        "(docs/package-diff-2026-10-08.md:147)"
    )
    plant = _host_plant(RUNS["r01-gsign"], fuel_mode="host_full", gear_mode="host_up")
    loaded = Path(plant.fdm.get_full_aircraft_path()) / f"{hp.AIRCRAFT}.xml"
    assert loaded.is_file() and os.path.samefile(loaded, path), f"the plant loaded {loaded}; the helper hashes {path}"


def test_first_plant_in_a_process_warns_once_on_a_pin_mismatch(monkeypatch):
    """The runtime pin check is wired into HostPlant: from a fresh state (no
    plant built yet in this process), pins that do not hold make the first
    construction emit one RuntimeWarning naming both mismatches -- and still
    build the plant -- and a later construction does not check again. The
    installed jsbsim stays; only the pinned values are patched."""
    monkeypatch.setattr(hp, "_pins_checked", False)
    monkeypatch.setattr(hp, "JSBSIM_VERSION", "0.0.0")
    monkeypatch.setattr(hp, "F16_XML_SHA256", "0" * 64)
    with pytest.warns(RuntimeWarning) as first:
        _host_plant(RUNS["r01-gsign"], fuel_mode="host_full", gear_mode="host_up")
    messages = [str(w.message) for w in first if issubclass(w.category, RuntimeWarning)]
    assert len(messages) == 1, messages
    assert f"jsbsim {jsbsim.__version__} is not the HOST's 0.0.0" in messages[0], messages[0]
    assert f"not the HOST payload's {'0' * 64}" in messages[0], messages[0]
    with warnings.catch_warnings(record=True) as later:
        warnings.simplefilter("always")
        _host_plant(RUNS["r01-gsign"], fuel_mode="host_full", gear_mode="host_up")
    assert not [w for w in later if issubclass(w.category, RuntimeWarning)], "the pins were checked again"


@pytest.mark.parametrize("name", list(RUNS))
def test_host_csv_is_the_committed_evidence(evidence, name):
    """Present, the size and sha256 pinned in RUNS and recorded by the
    manifest, the expected row count, and exact as text: every compared
    value is the shortest repr of its float64, and no state value is zero or
    non-finite, so == is bit for bit."""
    host = evidence[name]
    assert not host.problems, "\n".join(host.problems)
    assert len(host.rows) == RUNS[name].rows
    assert host.not_repr == 0, f"{host.not_repr} compared values are not a float64 repr"
    assert host.zero_or_nonfinite == 0, f"{host.zero_or_nonfinite} state values are +-0.0 or non-finite"


def test_init_packets_are_the_committed_evidence(init_packets):
    """All 27 present, with the size and sha256 pinned in INIT_INPUTS (the four .gz also
    recorded by runs/host-kill-2026-10-09/EVIDENCE_MANIFEST.txt); each holds an OBS whose
    altitude and heading are within 0.01 of an integer, and no own field is +-0.0 or
    non-finite, so == on the raw float64 is bit for bit. The two packets RUNS restates from
    replay_out.txt line 1 equal the dumps."""
    assert not init_packets.problems, "\n".join(init_packets.problems)
    packets = init_packets.packets
    assert sorted(packets) == sorted(INIT_INPUTS) and len(packets) == 27
    off_integer = {label: (obs[2], obs[5]) for label, obs in packets.items()
                   if abs(obs[2] - round(obs[2])) > 0.01 or abs(obs[5] - round(obs[5])) > 0.01}
    assert not off_integer, f"(alt, psi) not within 0.01 of an integer: {off_integer}"
    zero_or_nonfinite = {label: [prop for prop, value in zip(OBS_OWN_PROPS, obs)
                                 if value == 0.0 or not math.isfinite(value)]
                         for label, obs in packets.items()}
    zero_or_nonfinite = {label: props for label, props in zero_or_nonfinite.items() if props}
    assert not zero_or_nonfinite, f"own fields that are +-0.0 or non-finite: {zero_or_nonfinite}"
    for name, label in RUN_SAMPLES.items():
        dumped = {key: packets[label][OBS_OWN_PROPS.index(prop)] for key, prop in INIT_PROPS}
        assert dumped == RUNS[name].init_packet, f"{label}: {dumped}; RUNS[{name!r}]: {RUNS[name].init_packet}"


def test_record_csv_first_rows_are_the_committed_evidence(first_rows):
    """All 25 present, with the size and sha256 pinned in CSV_FIRST_ROW_INPUTS and recorded by
    their folder's EVIDENCE_MANIFEST.txt, and exact as text (as above for RUNS). Every CSV has
    its round's INIT packet (the rounds without a CSV are r10 try1/try2), and the two CSVs RUNS
    pins as well carry the same pins in both tables."""
    assert not first_rows.problems, "\n".join(first_rows.problems)
    assert sorted(first_rows.rows) == sorted(CSV_FIRST_ROW_INPUTS) and len(first_rows.rows) == 25
    assert first_rows.not_repr == 0, f"{first_rows.not_repr} compared values are not a float64 repr"
    assert first_rows.zero_or_nonfinite == 0, f"{first_rows.zero_or_nonfinite} state values are +-0.0 or non-finite"
    assert set(CSV_FIRST_ROW_INPUTS) == set(INIT_INPUTS) - {"r10-overg/try1", "r10-overg/try2"}
    for name, label in RUN_SAMPLES.items():
        src, run = CSV_FIRST_ROW_INPUTS[label], RUNS[name]
        assert (src.folder, src.entry, src.nbytes, src.sha256) == (EVIDENCE_DIR, run.entry, run.nbytes, run.sha256)


# ---- the builder's interface (Freeze Gate C) --------------------------------


def test_modes_are_explicit_keyword_only_and_named_like_arena_config():
    assert hp.FUEL_MODES == typing.get_args(arena_config.FuelMode)
    assert hp.GEAR_MODES == typing.get_args(arena_config.GearMode)
    params = inspect.signature(hp.HostPlant).parameters
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params.values()), params
    no_default = [name for name, p in params.items() if p.default is inspect.Parameter.empty]
    assert no_default == ["lat_deg", "lon_deg", "alt_ft", "psi_deg", "fuel_mode", "gear_mode"]
    assert params["vc_kts"].default == 340.0

    ic = dict(lat_deg=hp.HOST_P1_IC_LAT_DEG, lon_deg=hp.HOST_P1_IC_LON_DEG, alt_ft=14146.0, psi_deg=232.0)
    with pytest.raises(TypeError):
        hp.HostPlant(**ic)
    with pytest.raises(TypeError):
        hp.HostPlant(**ic, fuel_mode="host_full")
    with pytest.raises(ValueError, match="fuel_mode"):
        hp.HostPlant(**ic, fuel_mode="host_fill", gear_mode="host_up")
    with pytest.raises(ValueError, match="gear_mode"):
        hp.HostPlant(**ic, fuel_mode="host_full", gear_mode="up")
    plant = hp.HostPlant(**ic, fuel_mode="host_full", gear_mode="host_up")
    assert (plant.fuel_mode, plant.gear_mode) == ("host_full", "host_up")
    with pytest.raises(AttributeError):
        plant.fuel_mode = "legacy_fdm"  # fixed for the life of the plant, so is the tank lock


def test_initial_conditions_must_be_real_numbers():
    """A bool or a non-number is a TypeError (float(True) would be 1.0), a
    non-finite value a ValueError; int and numpy real scalars are accepted
    and stored as plain floats."""
    ic = dict(lat_deg=hp.HOST_P1_IC_LAT_DEG, lon_deg=hp.HOST_P1_IC_LON_DEG, alt_ft=14146.0, psi_deg=232.0)
    modes = dict(fuel_mode="host_full", gear_mode="host_up")
    for name in ("lat_deg", "lon_deg", "alt_ft", "psi_deg", "vc_kts"):
        for bad in (True, np.bool_(False), "14146", None):
            with pytest.raises(TypeError, match=name):
                hp.HostPlant(**{**ic, name: bad}, **modes)
        with pytest.raises(ValueError, match=f"non-finite.*'{name}'"):
            hp.HostPlant(**{**ic, name: math.nan}, **modes)
    plant = hp.HostPlant(lat_deg=np.float64(hp.HOST_P1_IC_LAT_DEG), lon_deg=np.float64(hp.HOST_P1_IC_LON_DEG),
                         alt_ft=np.int64(14146), psi_deg=np.float32(232.0), vc_kts=340, **modes)
    assert plant.ic == (hp.HOST_P1_IC_LAT_DEG, hp.HOST_P1_IC_LON_DEG, 14146.0, 232.0, 340.0)
    assert all(type(value) is float for value in plant.ic), plant.ic


# ---- the HOST plant reproduces the HOST -------------------------------------


@pytest.mark.parametrize("name", list(RUNS))
def test_opening_state_equals_the_host_init_packet(pins, name):
    """Before any step the plant is in the state the HOST sent as its INIT
    packet, bit for bit -- including the calibrated airspeed, which is only
    340 kt when ic/vc-kts is written after the altitude."""
    assert not pins, "JSBSim is not the HOST's: " + "; ".join(pins)
    run = RUNS[name]
    plant = _host_plant(run, fuel_mode="host_full", gear_mode="host_up")
    got = {key: plant.fdm[prop] for key, prop in INIT_PROPS}
    diff = {key: (run.init_packet[key], got[key]) for key in got if got[key] != run.init_packet[key]}
    assert not diff, f"{name}: (INIT packet, plant) differ for {diff}"


@pytest.mark.parametrize("name", list(RUNS))
def test_host_plant_replays_the_host_record_bit_for_bit(pins, evidence, name):
    rows = _checked_rows(pins, evidence, name)
    run = RUNS[name]
    plant = _host_plant(run, fuel_mode="host_full", gear_mode="host_up")
    result = _replay(plant.step, plant.fdm, rows)
    assert result.rows == run.rows
    assert result.first_mismatch is None and result.exact_rows == run.rows, f"{name} {plant}: {result.summary()}"


def test_host_plant_reproduces_all_27_init_packets(pins, init_packets):
    """Built at the HOST's P1 ic lat/lon with each packet's altitude and heading rounded to
    integers (host_full, host_up) and never stepped, the plant equals the INIT packet's 20 own
    fields (obs[0..19]) with == on all 27 openings: its ic write order has the HOST's shape (vc
    last, psi before theta and phi), which the two full replays above cannot tell (module
    docstring). P2's fields (obs[20..25]) are not compared: HostPlant builds one aircraft."""
    packets = _checked_packets(pins, init_packets)
    misses = {}
    for label, obs in packets.items():
        miss = _own_misses(_opening_plant(obs).fdm, obs)
        if miss:
            misses[label] = miss
    assert not misses, (f"HostPlant equals {len(packets) - len(misses)}/{len(packets)} INIT packets; "
                        f"(plant - HOST) on the others: {misses}")


def test_host_plant_one_step_replays_all_25_record_csv_first_rows(pins, init_packets, first_rows):
    """Each Record CSV paired with its round's INIT packet by label, as identify_p2_placement.py
    section 6b pairs them: the plant of the test above, stepped once with row 0's applied P1
    commands, equals row 0's 13 columns with == in all 25 rounds."""
    packets = _checked_packets(pins, init_packets)
    rows = _checked_first_rows(first_rows)
    misses = {}
    for label, row in rows.items():
        plant = _opening_plant(packets[label])
        plant.step(*(row[col] for col in COMMAND_COLUMNS))
        miss = _row_misses(plant.fdm, row)
        if miss:
            misses[label] = miss
    assert not misses, (f"one HostPlant step equals row 0 of {len(rows) - len(misses)}/{len(rows)} Record CSVs; "
                        f"(plant - HOST) in the others: {misses}")


# ---- negative controls: the replay separates plants ------------------------


@pytest.mark.parametrize("label", list(LEGACY_CONTROLS))
def test_legacy_fuel_or_gear_is_not_the_host_plant(pins, evidence, label):
    fuel_mode, gear_mode, replay_host_alt_ft = LEGACY_CONTROLS[label]
    rows = _checked_rows(pins, evidence, "r01-gsign")
    plant = _host_plant(RUNS["r01-gsign"], fuel_mode=fuel_mode, gear_mode=gear_mode)
    result = _replay(plant.step, plant.fdm, rows)
    _assert_misses_from_the_opening(result, label)
    if replay_host_alt_ft is not None:  # the same plant as replay_host.py's variant
        assert math.isclose(result.max_err["player1_alt_ft"], replay_host_alt_ft, rel_tol=REPLAY_OUT_REL_TOL), (
            f"{label}: replay_host.py reported {replay_host_alt_ft} ft; {result.summary()}"
        )


def _restated_plant(alt_ft: float, psi_deg: float, *, order: Tuple[str, ...]) -> jsbsim.FGFDMExec:
    """The HOST build sequence written out again at the HOST's P1 ic lat/lon, with one switch:
    the seven ic writes go in ``order``. HOSTPLANT_IC_ORDER is HostPlant's; OFFICIAL_IC_ORDER
    writes ic/vc-kts BEFORE the position/altitude, the order of the official
    AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py (:67 vc, :70-72 position);
    OLD_HOSTPLANT_IC_ORDER is HostPlant's until 2026-10-09. Deliberately not a HostPlant
    option."""
    writes = {
        "POS": (("ic/lat-gc-deg", _P1_IC_LAT_LON[0]), ("ic/long-gc-deg", _P1_IC_LAT_LON[1]), ("ic/h-sl-ft", alt_ft)),
        "VC": (("ic/vc-kts", 340.0),),
        "PSI": (("ic/psi-true-deg", psi_deg),),
        "TH": (("ic/theta-deg", 0.0),),
        "PHI": (("ic/phi-deg", 0.0),),
    }
    assert sorted(order) == sorted(writes), f"not an order of the five ic items {sorted(writes)}: {order}"
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    fdm.load_model("f16")
    fdm.set_dt(1 / 60)
    for item in order:
        for prop, value in writes[item]:
            fdm[prop] = value
    fdm.run_ic()
    fdm["propulsion/starter_cmd"] = 1
    for prop in _GEAR_PROPS:
        fdm[prop] = 0.0
    fdm["propulsion/refuel"] = 1
    for prop, lbs in _TANKS_FULL:
        fdm[prop] = lbs
    fdm.run()
    fdm["propulsion/active_engine"] = True
    fdm["propulsion/set-running"] = -1
    return fdm


def _raw_step(fdm: jsbsim.FGFDMExec, *, lock_tanks: bool) -> Callable[..., None]:
    def step(*commands: float) -> None:
        for prop, value in zip(_COMMAND_PROPS, commands):
            fdm[prop] = value
        if lock_tanks:
            for prop, lbs in _TANKS_FULL:
                fdm[prop] = lbs
        fdm.run()

    return step


def test_official_vc_first_ic_order_is_not_the_host_plant(pins, evidence):
    rows = _checked_rows(pins, evidence, "r01-gsign")
    run = RUNS["r01-gsign"]
    # The restatement is faithful: in HostPlant's order it reproduces the HOST,
    # so the order is the only thing the control below changes.
    fdm = _restated_plant(run.alt_ft, run.psi_deg, order=HOSTPLANT_IC_ORDER)
    same = _replay(_raw_step(fdm, lock_tanks=True), fdm, rows)
    assert same.first_mismatch is None, f"restated HostPlant order: {same.summary()}"
    fdm = _restated_plant(run.alt_ft, run.psi_deg, order=OFFICIAL_IC_ORDER)
    _assert_misses_from_the_opening(_replay(_raw_step(fdm, lock_tanks=True), fdm, rows), "vc_first")


def test_old_hostplant_ic_order_is_not_the_host_plant(pins, init_packets, first_rows):
    """HostPlant's ic order until 2026-10-09 (lat, lon, h, vc, psi, theta, phi:
    replay_host.py's), restated here and deliberately not a HostPlant option. The restatement
    is faithful: in HostPlant's order it reproduces all 27 INIT packets and all 25 first rows, so
    the order is the only thing the control changes. In the old order it reproduces fewer than
    27 packets -- exactly the 7 step 0 found, r01-gsign and r10 try3 among them -- and the first
    rows of the same 7 openings (7/25). The measured labels are printed (``pytest -rP`` shows
    them)."""
    packets = _checked_packets(pins, init_packets)
    rows = _checked_first_rows(first_rows)
    exact = {}  # order -> (labels of the exact INIT packets, labels of the exact first rows)
    for order in (HOSTPLANT_IC_ORDER, OLD_HOSTPLANT_IC_ORDER):
        init_exact, row_exact = [], []
        for label, obs in packets.items():
            fdm = _restated_plant(*_integer_ic(obs), order=order)
            if not _own_misses(fdm, obs):
                init_exact.append(label)
            if label in rows:
                _raw_step(fdm, lock_tanks=True)(*(rows[label][col] for col in COMMAND_COLUMNS))
                if not _row_misses(fdm, rows[label]):
                    row_exact.append(label)
        exact[order] = (init_exact, row_exact)
        print(f"ic order {' '.join(order)}: INIT packets {len(init_exact)}/{len(packets)} exact, "
              f"first rows {len(row_exact)}/{len(rows)} exact; exact INIT packets: {init_exact}; "
              f"exact first rows: {row_exact}")
    init_exact, row_exact = exact[HOSTPLANT_IC_ORDER]
    assert (len(init_exact), len(row_exact)) == (len(packets), len(rows)), (
        f"restated HostPlant order: INIT {len(init_exact)}/{len(packets)}, first rows {len(row_exact)}/{len(rows)}")
    init_exact, row_exact = exact[OLD_HOSTPLANT_IC_ORDER]
    measured = (f"old order: INIT {len(init_exact)}/{len(packets)} {init_exact}; "
                f"first rows {len(row_exact)}/{len(rows)} {row_exact}")
    assert len(init_exact) < len(packets), f"the old order reproduces every INIT packet too; {measured}"
    assert sorted(init_exact) == sorted(OLD_ORDER_EXACT_INIT_SAMPLES), f"step 0: 7/27 (step0:104); {measured}"
    assert sorted(row_exact) == sorted(OLD_ORDER_EXACT_FIRST_ROWS), f"step 0: 7/25 (step0:280); {measured}"


def test_stepping_without_the_tank_lock_is_caught(pins, evidence):
    """``plant.fdm.run()`` called directly -- the forgotten lock that
    HostPlant.step() exists to prevent -- is no longer the HOST plant: the
    same miss as replay_host.py's "nolock" variant (fuel full at the opening,
    never re-locked)."""
    rows = _checked_rows(pins, evidence, "r01-gsign")
    plant = _host_plant(RUNS["r01-gsign"], fuel_mode="host_full", gear_mode="host_up")
    result = _replay(_raw_step(plant.fdm, lock_tanks=False), plant.fdm, rows)
    assert result.first_mismatch is not None, "no-lock: bit-exact, so the replay cannot see a forgotten tank lock"
    assert math.isclose(result.max_err["player1_alt_ft"], NOLOCK_ALT_FT, rel_tol=REPLAY_OUT_REL_TOL), (
        f"no-lock: replay_host.py reported {NOLOCK_ALT_FT} ft; {result.summary()}"
    )
