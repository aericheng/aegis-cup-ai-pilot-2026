"""Kill/scoring regression against the 10/08 HOST: replay committed HOST
Record CSVs through ``arena.referee.Referee.step`` with ``ArenaConfig()``
defaults and compare its verdicts and scores with the HOST's own score
columns, row by row.

Freeze Gate B, scoring regression -- user decision in TASK-STATE.md, header
note "10-09 清晨補記" (Freeze Gate B; tolerances on the line starting
"T_kill：用容差"). Once the baseline is frozen, controllers and measurements
rely on arena scoring == HOST scoring, so this file must fail if
``arena/referee.py``, ``arena/geometry.py`` or the ``arena/config.py``
defaults change in a way that breaks parity. It is deliberately separate from
tests/test_host_parity.py: that module skips when its 0919 CSV is absent and
reads ``Score_Kills`` with the old-HOST meaning.

Data: committed ``.gz`` files only. Each sits next to the
EVIDENCE_MANIFEST.txt that records the sha256 of its decompressed bytes; the
hash is pinned in ``_RECORDS`` and must still match the manifest. When a data
pin fails (file, manifest entry or hash), test_host_record_is_pinned shows
FAILED for that record and every other test shows ERROR at setup: all of them
depend on the module-scoped ``host`` fixture (directly or through ``replay``
/ ``swapped``), which loads all six records. Both fail the run; nothing in
this module skips.

  runs/host-kill-2026-10-09/ (P1 = player/player_bfm.py, P2 = HOST built-in):
    r01/飛行競賽Host端Record_20261009_0101.csv.gz      5,829 rows  P1 kill; cone outer edge
    r02/飛行競賽Host端Record_20261009_0104.csv.gz     10,428 rows  P1 kill; cone inner edge
    r04/飛行競賽Host端Record_20261009_0355.csv.gz      6,816 rows  P1 kill; crosses the 3,000 ft cap
    r05/飛行競賽Host端Record_20261009_0400.csv.gz     12,566 rows  P1 kill; K+1 not a multiple of 3
  runs/host-parity-2026-10-08/:
    r10-overg/try3_host_record.csv.gz                  1,719 rows  P1 over 9 G for 181 ticks, no kill
    r08-crash/飛行競賽Host端Record_20261008_1939.csv.gz  2,523 rows  P1 below 50 m on the last row

Background: docs/host-parity-runtime-2026-10-08.md ("the report") §5.2 score
columns, §5.4 over-G, §5.5 crash, §9.3 kill (S_kill in Score_Kills,
FinalAdvantage without S_kill, T_kill = (K+1)/60, measured cone edges).

How arena is driven -- no scoring formula is re-implemented here. Each CSV
row becomes two ``AircraftState``: player1's current lat/lon is the NED
origin for both aircraft (as tests/test_host_parity.py:66-78), ft -> m with
``geo.FT2M``, psi = yaw, theta = pitch, g = raw ``player{N}_g_acc`` (the
referee compares abs(g)); then ``Referee.step(a, b, cfg.dt)``. Per-tick terms
are the change of ``Referee._attack_adv_sum`` / ``_position_adv_sum`` over
one step, cumulative S_adv is ``Referee._s_adv(side)``, and the in-cone /
over-G verdicts are "did ``attack_time_s`` / ``g_time_s`` grow on this step".
The private access is deliberate; arena/referee.py is not changed for this
test. Rows are 0-based data rows (header excluded), as in the report.

HOST columns (new HOST): ``player{N}_Score_Kills`` = S_kill, on the kill row
only; ``player{N}_Score_FinalAdvantage`` excludes S_kill; the opponent's
``score_shot_damage_received`` +1 per in-cone tick;
``*_score_attack_advantage_frame`` / ``*_score_position_advantage_frame`` =
per-tick terms; ``score_g_overload_frames`` +1 per over-G tick and
``Score_GForceOverload`` = frames/60 s; ``system_Final_whoiswinner`` 1 = P1
wins, 2 = P2 wins.

Tolerances (user decision, except the T_G row, which follows the task spec
and reuses the t_kill value; "worst" = measured on these files, 2026-10-09):

  quantity                                       tolerance   worst
  kill row; in-cone and over-G verdicts          exact       --
  t_kill vs (K+1)/60                             1e-9 s      5.9e-11 s (r05)
  s_kill vs Score_Kills[K]                       1e-7        5.9e-9 (r05)
  per-tick attack / position term vs *_frame     1e-4        3.9e-5 (r04, P1 attack)
  cumulative S_adv vs Score_FinalAdvantage       0.05        2.0e-2 (r01, P1)
  T_G vs Score_GForceOverload                    1e-9 s      5.8e-15 s (r10)

They are tolerances rather than equalities because ``Referee.t`` accumulates
dt (arena/referee.py:165) while the HOST uses n/60; the user chose to keep
the accumulation until a full time-representation refactor.

What this data cannot lock: a rule change that leaves every verdict on these
rows unchanged passes. Measured with arena's distance and |TA| on every row
of the six records, both sides (2026-10-09):

  * inclusive vs exclusive cone and range edges ('<=' vs '<',
    arena/referee.py:205-206): the |TA| nearest to 1 deg is 9.7e-5 deg away
    (r01 row 1640, 0.999903 deg, but at 3,362 m, beyond the cap; inside
    500-3,000 ft the nearest is r01 row 5827, 4.3e-4 deg away), and among
    rows with |TA| <= 1 deg the distance nearest to 914.4 m is 0.132 m away
    (r04 row 3238, 914.532 m);
  * collision_dist_m anywhere up to 109.5 m: the closest approach in all six
    records is 109.50 m (r04 row 4381), so no row ends in a collision;
  * attack_min_range_ft anywhere up to about 525 ft, 0 included: the closest
    in-cone row is 160.15 m = 525.4 ft (r05 row 10750), and no row with
    |TA| <= 1 deg is closer (inside 500 ft the smallest |TA| is 6.39 deg, r04).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pytest

from arena import geometry as geo
from arena.config import ArenaConfig
from arena.paths import PROJECT_ROOT
from arena.referee import AircraftState, Referee, RoundResult

# Tolerances: user decision (TASK-STATE.md "10-09 清晨補記"), except T_G_TOL_S (task spec).
T_KILL_TOL_S = 1e-9
S_KILL_TOL = 1e-7
TERM_TOL = 1e-4
FA_TOL = 0.05
T_G_TOL_S = 1e-9

_KILL_DIR = PROJECT_ROOT / "runs" / "host-kill-2026-10-09"
_PARITY_DIR = PROJECT_ROOT / "runs" / "host-parity-2026-10-08"


@dataclass(frozen=True)
class _Record:
    evidence_dir: Path
    original: str  # as listed in evidence_dir/EVIDENCE_MANIFEST.txt; the committed file is original + ".gz"
    nbytes: int  # decompressed size, as in the manifest
    sha256: str  # sha256 of the decompressed bytes, as in the manifest
    rows: int  # data rows, header excluded


_RECORDS: Dict[str, _Record] = {
    "r01": _Record(_KILL_DIR, "r01/飛行競賽Host端Record_20261009_0101.csv", 5586059,
                   "17a2640c5ee196f0313a4db73b226392a3e6d921e340a79459a256885d5f3e6f", 5829),
    "r02": _Record(_KILL_DIR, "r02/飛行競賽Host端Record_20261009_0104.csv", 9993826,
                   "2f908e960d597133dac9377169377fca3e6f61e1b69c496988bdf023bb4392d7", 10428),
    "r04": _Record(_KILL_DIR, "r04/飛行競賽Host端Record_20261009_0355.csv", 6531225,
                   "777a80f6763de975afbaba1dba8a7461c3bfd46a9663497af86281b64f384000", 6816),
    "r05": _Record(_KILL_DIR, "r05/飛行競賽Host端Record_20261009_0400.csv", 12024893,
                   "734a0ca3123319d1c4b383144be4b2b8a387d17f7db5a04f983381b11c69caba", 12566),
    "r10_try3": _Record(_PARITY_DIR, "r10-overg/try3_host_record.csv", 1660634,
                        "988b6ecd9c440ab391c63dffef4d4d6a30497cba1f51072aff59c259b6240e3d", 1719),
    "r08_crash": _Record(_PARITY_DIR, "r08-crash/飛行競賽Host端Record_20261008_1939.csv", 2436091,
                         "eb3a9c88d6d86936ece9dfbad54d556f964b2c8a4745c63bc4288721e7799fd3", 2523),
}
ALL_RUNS = tuple(_RECORDS)
KILL_RUNS = ("r01", "r02", "r04", "r05")

_SIDES = ("a", "b")
_PLAYER = {"a": 1, "b": 2}  # unswapped replay: side a = player1
_TARGET = {"a": 2, "b": 1}  # whose score_shot_damage_received a side's cone tick raises

# Whole-record tick counts per (side a, side b), measured on the pinned files:
# cone ticks = the opponent's final score_shot_damage_received, over-G ticks =
# the player's final score_g_overload_frames.
_CONE_TICKS = {"r01": (180, 0), "r02": (180, 0), "r04": (180, 0), "r05": (180, 0),
               "r10_try3": (0, 0), "r08_crash": (0, 0)}
_OVER_G_TICKS = {"r01": (0, 0), "r02": (0, 0), "r04": (0, 0), "r05": (0, 0),
                 "r10_try3": (181, 0), "r08_crash": (0, 0)}

# HOST rules as measured (report §5.5, §9.3 point 6). Used only for the
# fixture-premise checks below; every in/out verdict comes from the referee
# running ArenaConfig() defaults.
_HOST_CAP_FT = 3000.0
_HOST_MIN_FT = 500.0
_HOST_CONE_DEG = 1.0
_HOST_CRASH_ALT_M = 50.0

# Boundary fixtures: 0-based rows found once with a throwaway replay of the
# pinned files (2026-10-09) and hard-coded here; each test re-checks that its
# row still sits at the boundary before trusting it. With arena's distance and
# TA, r04 pins the cap between 913.35 and 914.53 m (2,996.5-3,000.4 ft) and
# r02/r01 pin the cone edge between 0.99908 and 1.00043 deg; the windows below
# lie just outside those and double as the sensitivity perturbations
# (test_perturbed_config_breaks_parity).
_CAP_BELOW_FT, _CAP_ABOVE_FT = 2996.0, 3001.0
_CONE_BELOW_DEG, _CONE_ABOVE_DEG = 0.9990, 1.0005
_R04_CAP_OUT_ROW = 3238  # 914.532 m, |TA| 0.831 deg: outside 3,000 ft (914.4 m), HOST damage unchanged
_R04_CAP_IN_ROW = 3239  # 913.348 m, |TA| 0.840 deg: inside, HOST damage +1
_R02_EDGE_IN_ROW = 5410  # |TA| 0.999076 deg at 268.9 m: the largest |TA| of any in-cone row, four kill runs
_R01_EDGE_OUT_ROW = 5827  # |TA| 1.000433 deg at 255.5 m: the smallest |TA| of any kill-run row inside
#                           500-3,000 ft that is not in cone (the row before r01's kill row)
_R08_CRASH_ROW = 2522  # player1 at 49.96 m (52.51 m on row 2521): first row below 50 m, the last CSV row

_DF_BANDS = ("<150 m", "150-500 m", "500-1500 m", "1500-3000 m", ">=3000 m")


# --- pinned data --------------------------------------------------------------


def _manifest_entry(rec: _Record) -> Tuple[int, str]:
    """(bytes, sha256) that the evidence manifest records for this file."""
    manifest = rec.evidence_dir / "EVIDENCE_MANIFEST.txt"
    if not manifest.is_file():
        pytest.fail(f"evidence manifest missing: {manifest}")
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split("\t")
        if len(fields) >= 3 and fields[0] == rec.original:
            return int(fields[1]), fields[2]
    pytest.fail(f"{rec.original} is not listed in {manifest}")


def _pinned_bytes(run: str) -> bytes:
    """The decompressed HOST record, after checking it against the hash
    pinned here and the hash its evidence manifest records. Missing or
    different -> FAIL, never skip."""
    rec = _RECORDS[run]
    recorded = _manifest_entry(rec)
    if recorded != (rec.nbytes, rec.sha256):
        pytest.fail(f"{run}: EVIDENCE_MANIFEST.txt now records {recorded}; this test pins {(rec.nbytes, rec.sha256)}")
    gz_path = rec.evidence_dir / (rec.original + ".gz")
    if not gz_path.is_file():
        pytest.fail(f"{run}: committed HOST record missing: {gz_path}")
    raw = gzip.decompress(gz_path.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if (len(raw), digest) != (rec.nbytes, rec.sha256):
        pytest.fail(
            f"{run}: {gz_path} decompresses to {len(raw)} B, sha256 {digest}; pinned {rec.nbytes} B, {rec.sha256}"
        )
    return raw


def _parse(raw: bytes) -> Dict[str, np.ndarray]:
    """Every column as float64. csv + float() reads each decimal string
    exactly (round trip), like pandas' float_precision="round_trip"."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(reader)
    rows = list(reader)
    return {name: np.array([float(row[j]) for row in rows], dtype=np.float64) for j, name in enumerate(header)}


# --- driving the referee ------------------------------------------------------


def _aircraft_states(cols: Dict[str, np.ndarray], i: int) -> Tuple[AircraftState, AircraftState]:
    """(player1, player2) at row i. Player1's current lat/lon is the NED
    origin for both aircraft (tests/test_host_parity.py:66-78)."""
    lat0 = cols["player1_lat_deg"][i]
    lon0 = cols["player1_lon_deg"][i]
    states = []
    for n in (1, 2):
        p = f"player{n}_"
        alt_m = cols[p + "alt_ft"][i] * geo.FT2M
        vel_fps = np.array([cols[p + "vn_fps"][i], cols[p + "ve_fps"][i], cols[p + "vd_fps"][i]], dtype=np.float64)
        states.append(
            AircraftState(
                pos_ned_m=geo.latlon_alt_to_ned_m(cols[p + "lat_deg"][i], cols[p + "lon_deg"][i], alt_m, lat0, lon0),
                psi_deg=cols[p + "yaw_deg"][i],
                theta_deg=cols[p + "pitch_deg"][i],
                vel_ned_mps=vel_fps * geo.FT2M,
                alt_m=alt_m,
                g=cols[p + "g_acc"][i],
            )
        )
    return states[0], states[1]


@dataclass
class _Replay:
    """What the referee did on each replayed row (row i = the (i+1)-th step())."""

    end_row: Optional[int]  # row on which step() returned a RoundResult; None = it never did
    result: Optional[RoundResult]
    referee: Referee  # state after the last replayed row
    in_cone: Dict[str, np.ndarray]  # side -> attack_time_s(side) grew on this step
    over_g: Dict[str, np.ndarray]  # side -> g_time_s(side) grew on this step
    attack_term: Dict[str, np.ndarray]  # side -> change of Referee._attack_adv_sum[side] on this step
    position_term: Dict[str, np.ndarray]  # side -> change of Referee._position_adv_sum[side] on this step
    s_adv: Dict[str, np.ndarray]  # side -> Referee._s_adv(side) after this step
    distance_m: np.ndarray  # |pos_b - pos_a| as fed; fixture checks only

    @property
    def n(self) -> int:
        return len(self.distance_m)


def _replay(cols: Dict[str, np.ndarray], cfg: ArenaConfig, swap: bool = False) -> _Replay:
    """Step one Referee through the HOST rows until it returns a result.
    ``swap`` feeds (player2, player1) as (a, b) -- positions still from
    player1's origin -- so a player1 kill lands on side b."""
    ref = Referee(cfg)
    log = {
        name: {side: [] for side in _SIDES}
        for name in ("in_cone", "over_g", "attack_term", "position_term", "s_adv")
    }
    distance_m = []
    end_row: Optional[int] = None
    result: Optional[RoundResult] = None
    for i in range(len(cols["time"])):
        p1, p2 = _aircraft_states(cols, i)
        state_a, state_b = (p2, p1) if swap else (p1, p2)
        before = {
            side: (ref.attack_time_s(side), ref.g_time_s(side), ref._attack_adv_sum[side], ref._position_adv_sum[side])
            for side in _SIDES
        }
        result = ref.step(state_a, state_b, cfg.dt)
        for side in _SIDES:
            t_att0, t_g0, attack0, position0 = before[side]
            log["in_cone"][side].append(ref.attack_time_s(side) > t_att0)
            log["over_g"][side].append(ref.g_time_s(side) > t_g0)
            log["attack_term"][side].append(ref._attack_adv_sum[side] - attack0)
            log["position_term"][side].append(ref._position_adv_sum[side] - position0)
            log["s_adv"][side].append(ref._s_adv(side))
        distance_m.append(float(np.linalg.norm(state_b.pos_ned_m - state_a.pos_ned_m)))
        if result is not None:
            end_row = i
            break
    arrays = {name: {side: np.asarray(values) for side, values in per_side.items()} for name, per_side in log.items()}
    return _Replay(end_row=end_row, result=result, referee=ref, distance_m=np.asarray(distance_m), **arrays)


def _grew(counter: np.ndarray) -> np.ndarray:
    """Per row: did this HOST counter go up on this row? (Counters start at 0.)"""
    return np.diff(counter, prepend=0.0) > 0


def _kill_row(run: str) -> int:
    """K: the last CSV row, on which the HOST declared the kill."""
    return _RECORDS[run].rows - 1


def _abs_ta_p1(cols: Dict[str, np.ndarray], i: int) -> float:
    """Player1's |TA| at row i, for boundary-premise checks only."""
    p1, p2 = _aircraft_states(cols, i)
    return abs(geo.track_angle_deg(p1.psi_deg, p1.theta_deg, p1.pos_ned_m, p2.pos_ned_m))


def _df_band(distance_m: float) -> str:
    """R19 band of a distance, classified by arena.geometry.distance_factor;
    DF 0.1 is used at both ends of the table, so it is split near/far."""
    df = geo.distance_factor(distance_m)
    if df == 0.1:
        return _DF_BANDS[0] if distance_m < 1500.0 else _DF_BANDS[4]
    return {1.2: _DF_BANDS[1], 1.0: _DF_BANDS[2], 0.5: _DF_BANDS[3]}.get(df, f"DF {df}")


@pytest.fixture(scope="module")
def host():
    """run -> {column: float64 array}; each record hash-checked and parsed once."""
    return {run: _parse(_pinned_bytes(run)) for run in ALL_RUNS}


@pytest.fixture(scope="module")
def replay(host):
    """run -> replay with ArenaConfig() defaults, player1 as side a."""
    cfg = ArenaConfig()
    return {run: _replay(host[run], cfg) for run in ALL_RUNS}


@pytest.fixture(scope="module")
def swapped(host):
    """kill run -> replay with player2 as side a and player1 as side b."""
    cfg = ArenaConfig()
    return {run: _replay(host[run], cfg, swap=True) for run in KILL_RUNS}


# --- data pin -----------------------------------------------------------------


@pytest.mark.parametrize("run", ALL_RUNS)
def test_host_record_is_pinned(run):
    """The committed .gz decompresses to the bytes its evidence manifest
    hashed (and this file pins), with the expected number of data rows."""
    raw = _pinned_bytes(run)
    n_rows = sum(1 for _ in csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))) - 1
    assert n_rows == _RECORDS[run].rows


# --- kill runs: round end and S_kill ------------------------------------------


@pytest.mark.parametrize("run", KILL_RUNS)
def test_kill_ends_round_on_last_host_row(run, host, replay):
    """A1: step() returns None on rows 0..K-1 and a RoundResult on row K.
    Premise: K, the last CSV row, is where the HOST declared the kill --
    whoiswinner and player1_Score_Kills are 0 before it and set on it
    (report §9.3 points 1 and 7)."""
    cols = host[run]
    k = _kill_row(run)
    assert len(cols["time"]) == k + 1
    winner_col = cols["system_Final_whoiswinner"]
    kills1 = cols["player1_Score_Kills"]
    assert not winner_col[:k].any() and winner_col[k] != 0, f"{run}: HOST whoiswinner is not first set on row {k}"
    assert not kills1[:k].any() and kills1[k] > 0, f"{run}: HOST player1_Score_Kills is not first set on row {k}"
    rp = replay[run]
    assert rp.end_row == k, f"{run}: referee ended the round on row {rp.end_row}, the HOST on row {k}"
    assert isinstance(rp.result, RoundResult)


@pytest.mark.parametrize("run", KILL_RUNS)
def test_kill_reason_winner_and_loser_s_kill(run, host, replay):
    """A2: reason "kill", winner "a", no S_kill for side b; the HOST says
    P1 wins (whoiswinner 1) and P2's Score_Kills stays 0."""
    cols = host[run]
    k = _kill_row(run)
    res = replay[run].result
    assert res is not None
    assert (res.reason, res.winner) == ("kill", "a")
    assert res.scores["b"].s_kill == 0.0
    assert cols["system_Final_whoiswinner"][k] == 1
    assert cols["player2_Score_Kills"][k] == 0.0


@pytest.mark.parametrize("run", KILL_RUNS)
def test_t_kill_is_steps_over_60(run, replay):
    """A3: T_kill = (K+1)/60 s -- the number of steps since START including
    the kill step, not quantized (report §9.3 point 3)."""
    k = _kill_row(run)
    res = replay[run].result
    assert res is not None and res.t_kill_s is not None
    err = abs(res.t_kill_s - (k + 1) / 60.0)
    assert err <= T_KILL_TOL_S, f"{run}: t_kill {res.t_kill_s!r} vs (K+1)/60 = {(k + 1) / 60.0!r} ({err:.3e} s)"


@pytest.mark.parametrize("run", KILL_RUNS)
def test_s_kill_matches_host_score_kills(run, host, replay):
    """A4: side a's S_kill vs the HOST's player1_Score_Kills on the kill
    row (report §9.3 points 1 and 5)."""
    cols = host[run]
    k = _kill_row(run)
    res = replay[run].result
    assert res is not None
    err = abs(res.scores["a"].s_kill - cols["player1_Score_Kills"][k])
    assert err <= S_KILL_TOL, f"{run}: s_kill {res.scores['a'].s_kill!r} vs {cols['player1_Score_Kills'][k]!r}"


@pytest.mark.parametrize("run", KILL_RUNS)
def test_s_total_against_fa_plus_score_kills(run, host, replay):
    """A8. ``s_total == s_adv + s_kill`` exactly is arena's own definition
    (arena/referee.py:125). The HOST comparison relies on
    "total = FinalAdvantage + Score_Kills", which is an INFERENCE (report
    §9.3 point 2), not a published HOST rule: the CSV shows the two parts,
    not how the HOST ranks or displays a total. If the organiser publishes a
    different total, change this test."""
    cols = host[run]
    k = _kill_row(run)
    res = replay[run].result
    assert res is not None
    score = res.scores["a"]
    assert score.s_total == score.s_adv + score.s_kill
    host_total = cols["player1_Score_FinalAdvantage"][k] + cols["player1_Score_Kills"][k]
    assert abs(score.s_total - host_total) <= FA_TOL, f"{run}: s_total {score.s_total!r} vs FA + Kills {host_total!r}"


# --- every row, both sides (all six records) ----------------------------------


@pytest.mark.parametrize("run", ALL_RUNS)
def test_in_cone_verdicts_match_host_damage(run, host, replay):
    """A5, every row, both sides, exact: the referee's in-cone verdict
    (attack_time_s grew on this step) == the opponent's
    score_shot_damage_received grew on this row, and the cone ticks
    round(T_att*60) equal the opponent's final damage counter (180 for P1 in
    the kill runs). Also run on r10/r08 (no cone ticks on either side)."""
    cols = host[run]
    rp = replay[run]
    for j, side in enumerate(_SIDES):
        damage = cols[f"player{_TARGET[side]}_score_shot_damage_received"][: rp.n]
        bad = np.flatnonzero(rp.in_cone[side] != _grew(damage))
        assert bad.size == 0, f"{run} side {side}: in-cone verdict differs from HOST damage on rows {bad[:10].tolist()}"
        ticks = round(rp.referee.attack_time_s(side) * 60)
        assert ticks == damage[-1] == _CONE_TICKS[run][j], (
            f"{run} side {side}: {ticks} cone ticks, HOST damage {damage[-1]}, expected {_CONE_TICKS[run][j]}"
        )


@pytest.mark.parametrize("run", ALL_RUNS)
def test_per_tick_terms_match_host_frames(run, host, replay):
    """A6, every row, both sides: the step's change of _attack_adv_sum /
    _position_adv_sum vs *_score_attack_advantage_frame /
    *_score_position_advantage_frame. The kill runs cover every DF band
    (test_kill_runs_cover_every_df_band); r10/r08 are checked as well."""
    cols = host[run]
    rp = replay[run]
    for side in _SIDES:
        p = _PLAYER[side]
        for term, column in (
            ("attack_term", f"player{p}_score_attack_advantage_frame"),
            ("position_term", f"player{p}_score_position_advantage_frame"),
        ):
            err = np.abs(getattr(rp, term)[side] - cols[column][: rp.n])
            worst = int(np.argmax(err))
            assert err[worst] <= TERM_TOL, f"{run} side {side}: row {worst} |{term} - {column}| = {err[worst]:.3e}"


@pytest.mark.parametrize("run", ALL_RUNS)
def test_cumulative_s_adv_matches_host_final_advantage(run, host, replay):
    """A7 (kill runs) and the r10 / r08 FinalAdvantage checks, every row,
    both sides: Referee._s_adv(side) vs player{N}_Score_FinalAdvantage. Both
    exclude S_kill (report §9.3 point 2); the gap is the ~1e-5 per-tick
    residual summed over up to ~10^4 ticks."""
    cols = host[run]
    rp = replay[run]
    for side in _SIDES:
        column = f"player{_PLAYER[side]}_Score_FinalAdvantage"
        err = np.abs(rp.s_adv[side] - cols[column][: rp.n])
        worst = int(np.argmax(err))
        assert err[worst] <= FA_TOL, f"{run} side {side}: row {worst} |s_adv - {column}| = {err[worst]:.3e}"


@pytest.mark.parametrize("run", ALL_RUNS)
def test_over_g_verdicts_match_host_frames(run, host, replay):
    """Every row, both sides, exact: g_time_s grew on this step == the
    player's score_g_overload_frames grew on this row (report §5.4: same
    tick, no delay, no hysteresis); round(T_G*60) == the final frame count;
    T_G vs Score_GForceOverload. Only r10 has over-G ticks (P1, 181, raw g
    down to -10.04, so the referee must compare abs(g)); the other records
    lock "no spurious over-G"."""
    cols = host[run]
    rp = replay[run]
    for j, side in enumerate(_SIDES):
        p = _PLAYER[side]
        frames = cols[f"player{p}_score_g_overload_frames"][: rp.n]
        bad = np.flatnonzero(rp.over_g[side] != _grew(frames))
        assert bad.size == 0, f"{run} side {side}: over-G verdict differs from HOST frames on rows {bad[:10].tolist()}"
        t_g = rp.referee.g_time_s(side)
        assert round(t_g * 60) == frames[-1] == _OVER_G_TICKS[run][j], (
            f"{run} side {side}: {round(t_g * 60)} over-G ticks, HOST frames {frames[-1]}"
        )
        host_t_g = cols[f"player{p}_Score_GForceOverload"][rp.n - 1]
        assert abs(t_g - host_t_g) <= T_G_TOL_S, f"{run} side {side}: T_G {t_g!r} vs Score_GForceOverload {host_t_g!r}"


# --- boundary rows ------------------------------------------------------------


def test_r04_distance_cap_boundary(host, replay):
    """B1: r04 flies in through the 3,000 ft cap with its nose on the
    target: row 3238 (914.53 m, |TA| 0.83 deg) is not in cone, row 3239
    (913.35 m) is (report §9.3 point 6). Premise re-checked here: the two
    rows straddle 914.4 m inside the 2,996-3,001 ft window with |TA| well
    under 1 deg, so only the distance decides. Verdicts: the referee."""
    cols = host["r04"]
    rp = replay["r04"]
    d_out = rp.distance_m[_R04_CAP_OUT_ROW]
    d_in = rp.distance_m[_R04_CAP_IN_ROW]
    assert _CAP_BELOW_FT * geo.FT2M < d_in < _HOST_CAP_FT * geo.FT2M < d_out < _CAP_ABOVE_FT * geo.FT2M, (d_in, d_out)
    for row in (_R04_CAP_OUT_ROW, _R04_CAP_IN_ROW):
        assert _abs_ta_p1(cols, row) < _HOST_CONE_DEG - 0.1
    host_in = _grew(cols["player2_score_shot_damage_received"])
    assert not host_in[_R04_CAP_OUT_ROW] and host_in[_R04_CAP_IN_ROW]
    assert not rp.in_cone["a"][_R04_CAP_OUT_ROW], f"referee counts r04 row {_R04_CAP_OUT_ROW} ({d_out:.3f} m) in cone"
    assert rp.in_cone["a"][_R04_CAP_IN_ROW], f"referee does not count r04 row {_R04_CAP_IN_ROW} ({d_in:.3f} m) in cone"


def test_r02_cone_inner_edge(host, replay):
    """B2: r02 row 5410 is the in-cone row with the largest |TA| of the
    four kill runs (0.99908 deg at 268.9 m); the referee must count it.
    Premise: |TA| in (0.9990, 1] deg, the distance inside 500-3,000 ft, and
    no other r02 row that the default-config referee counts in cone has a
    |TA| as large (measured runner-up: row 7472, 0.99854 deg)."""
    cols = host["r02"]
    rp = replay["r02"]
    row = _R02_EDGE_IN_ROW
    ta = _abs_ta_p1(cols, row)
    assert _CONE_BELOW_DEG < ta <= _HOST_CONE_DEG, ta
    assert _HOST_MIN_FT * geo.FT2M <= rp.distance_m[row] <= _HOST_CAP_FT * geo.FT2M
    in_cone = np.flatnonzero(rp.in_cone["a"])
    ta_in_cone = np.array([_abs_ta_p1(cols, int(i)) for i in in_cone])
    rivals = in_cone[(ta_in_cone >= ta) & (in_cone != row)]
    assert rivals.size == 0, f"r02 rows {rivals[:5].tolist()} are in cone with |TA| >= row {row}'s {ta:.6f} deg"
    assert _grew(cols["player2_score_shot_damage_received"])[row]
    assert rp.in_cone["a"][row], f"referee does not count r02 row {row} (|TA| {ta:.6f} deg) in cone"


def test_r01_cone_outer_edge(host, replay):
    """B3: among kill-run rows inside 500-3,000 ft that are not in cone, r01
    row 5827 has the smallest |TA| (1.00043 deg at 255.5 m); the referee
    must not count it. Premise: |TA| in (1, 1.0005) deg, the distance
    inside 500-3,000 ft, and no other r01 row inside 500-3,000 ft that the
    default-config referee leaves out of the cone has a |TA| as small
    (measured runner-up: row 3814, 1.00057 deg)."""
    cols = host["r01"]
    rp = replay["r01"]
    row = _R01_EDGE_OUT_ROW
    ta = _abs_ta_p1(cols, row)
    assert _HOST_CONE_DEG < ta < _CONE_ABOVE_DEG, ta
    assert _HOST_MIN_FT * geo.FT2M <= rp.distance_m[row] <= _HOST_CAP_FT * geo.FT2M
    window = (rp.distance_m >= _HOST_MIN_FT * geo.FT2M) & (rp.distance_m <= _HOST_CAP_FT * geo.FT2M)
    out_of_cone = np.flatnonzero(~rp.in_cone["a"] & window)
    ta_out = np.array([_abs_ta_p1(cols, int(i)) for i in out_of_cone])
    rivals = out_of_cone[(ta_out <= ta) & (out_of_cone != row)]
    assert rivals.size == 0, (
        f"r01 rows {rivals[:5].tolist()} inside 500-3,000 ft are not in cone with |TA| <= row {row}'s {ta:.6f} deg"
    )
    assert not _grew(cols["player2_score_shot_damage_received"])[row]
    assert not rp.in_cone["a"][row], f"referee counts r01 row {row} (|TA| {ta:.6f} deg) in cone"


# --- side swap ----------------------------------------------------------------


@pytest.mark.parametrize("run", KILL_RUNS)
def test_swapped_sides_lock_kill_b(run, host, swapped):
    """The same kill with player2 fed as side a and player1 as side b
    (positions still from player1's origin) locks the referee's kill_b
    branch: same K and T_kill, S_kill on side b, none on side a. The
    per-row cone verdicts, per-tick terms and cumulative S_adv are checked
    again with the sides swapped: unswapped, side b (player2) never has
    |TA| < 90 deg in these runs, so its attack term is only ever 0 there."""
    cols = host[run]
    k = _kill_row(run)
    rp = swapped[run]
    assert rp.end_row == k, f"{run} swapped: referee ended the round on row {rp.end_row}, the HOST on row {k}"
    res = rp.result
    assert res is not None and res.t_kill_s is not None
    assert (res.reason, res.winner) == ("kill", "b")
    assert abs(res.t_kill_s - (k + 1) / 60.0) <= T_KILL_TOL_S
    assert abs(res.scores["b"].s_kill - cols["player1_Score_Kills"][k]) <= S_KILL_TOL
    assert res.scores["a"].s_kill == 0.0
    for side, player, target in (("a", 2, 1), ("b", 1, 2)):
        bad = np.flatnonzero(rp.in_cone[side] != _grew(cols[f"player{target}_score_shot_damage_received"]))
        assert bad.size == 0, f"{run} swapped side {side}: in-cone verdict differs on rows {bad[:10].tolist()}"
        for values, column, tol in (
            (rp.attack_term[side], f"player{player}_score_attack_advantage_frame", TERM_TOL),
            (rp.position_term[side], f"player{player}_score_position_advantage_frame", TERM_TOL),
            (rp.s_adv[side], f"player{player}_Score_FinalAdvantage", FA_TOL),
        ):
            err = np.abs(values - cols[column])
            worst = int(np.argmax(err))
            assert err[worst] <= tol, f"{run} swapped side {side}: row {worst} |arena - {column}| = {err[worst]:.3e}"


# --- r10 over-G, r08 crash ----------------------------------------------------


def test_r10_over_g_is_a_penalty_not_a_round_end(host, replay):
    """r10 try3: step() returns None on every row; 181 over-G ticks on P1
    cost score only (g_limit_mode "penalty"). Premise: the HOST neither ended
    the round nor took HP (report §5.4). The over-G ticks, T_G and both
    sides' FinalAdvantage are checked row by row by the all-record tests."""
    cols = host["r10_try3"]
    assert not cols["system_Final_whoiswinner"].any()
    for n in (1, 2):
        assert np.all(cols[f"player{n}_Score_RemainingHP"] == 180)
        assert not cols[f"player{n}_Score_Kills"].any()
    rp = replay["r10_try3"]
    assert rp.end_row is None, f"referee ended r10 on row {rp.end_row} ({rp.result.reason})"
    assert rp.n == _RECORDS["r10_try3"].rows
    assert round(rp.referee.g_time_s("a") * 60) == 181
    assert rp.referee.g_time_s("b") == 0.0


def test_r08_crash_ends_round_on_first_row_below_50_m(host, replay):
    """r08: the first row with player1 below 50 m (49.96 m after 52.51 m)
    is the last CSV row; on it the HOST sets player1 HP 180 -> 0 and
    whoiswinner 2 (report §5.5). step() must return None before it and a
    "crash" win for side b on it, with no S_kill for either side. Both
    sides' FinalAdvantage, every row, is in
    test_cumulative_s_adv_matches_host_final_advantage."""
    cols = host["r08_crash"]
    rp = replay["r08_crash"]
    crash = _R08_CRASH_ROW
    below = np.flatnonzero(cols["player1_alt_ft"] * geo.FT2M < _HOST_CRASH_ALT_M)
    assert below.size > 0 and below[0] == crash == _RECORDS["r08_crash"].rows - 1, below[:3]
    hp1 = cols["player1_Score_RemainingHP"]
    winner_col = cols["system_Final_whoiswinner"]
    assert np.all(hp1[:crash] == 180) and hp1[crash] == 0
    assert not winner_col[:crash].any() and winner_col[crash] == 2
    assert not cols["player1_Score_Kills"].any() and not cols["player2_Score_Kills"].any()
    assert rp.end_row == crash, f"referee ended r08 on row {rp.end_row}, the HOST on row {crash}"
    res = rp.result
    assert res is not None
    assert (res.reason, res.winner) == ("crash", "b")
    assert res.scores["a"].s_kill == 0.0 and res.scores["b"].s_kill == 0.0


# --- coverage and sensitivity -------------------------------------------------


def test_kill_runs_cover_every_df_band(replay):
    """Every R19 distance band has kill-run rows on which some per-tick term
    is non-zero, so the per-tick comparison exercises each band's DF value.
    Measured: < 150 m only in r04 (149 rows); every other band >= 934 rows
    in each kill run."""
    rows = {band: 0 for band in _DF_BANDS}
    scored = {band: 0 for band in _DF_BANDS}
    for run in KILL_RUNS:
        rp = replay[run]
        nonzero = np.zeros(rp.n, dtype=bool)
        for side in _SIDES:
            nonzero |= (rp.attack_term[side] != 0.0) | (rp.position_term[side] != 0.0)
        for d, nz in zip(rp.distance_m, nonzero):
            band = _df_band(float(d))
            rows[band] = rows.get(band, 0) + 1
            scored[band] = scored.get(band, 0) + int(nz)
    missing = [band for band in _DF_BANDS if scored[band] == 0]
    assert not missing, f"DF bands without a scored kill-run row: {missing} (rows per band: {rows})"


@pytest.mark.parametrize(
    "run, overrides, boundary_row, kill_row",
    [
        pytest.param("r04", {"attack_max_range_ft": _CAP_BELOW_FT}, _R04_CAP_IN_ROW, None, id="r04-cap-2996ft"),
        pytest.param("r04", {"attack_max_range_ft": _CAP_ABOVE_FT}, _R04_CAP_OUT_ROW, 6814, id="r04-cap-3001ft"),
        pytest.param("r02", {"cone_half_angle_deg": _CONE_BELOW_DEG}, _R02_EDGE_IN_ROW, None, id="r02-cone-0.9990deg"),
        pytest.param("r01", {"cone_half_angle_deg": _CONE_ABOVE_DEG}, _R01_EDGE_OUT_ROW, 5827, id="r01-cone-1.0005deg"),
    ],
)
def test_perturbed_config_breaks_parity(run, overrides, boundary_row, kill_row, host):
    """Discriminating power, by config perturbation only (no code mutation):
    moving the cap or the cone edge just past a boundary row must give the
    outcome measured on the pinned files, and the first in-cone mismatch
    with the HOST must be that boundary row. ``kill_row`` is that outcome:
    None = no kill at all (step() returns no result on any row of the
    record), else the row of side a's kill. Measured: 2,996 ft -> row 3239
    drops out, no kill; 3,001 ft -> row 3238 joins, kill on row 6814 (HOST K
    6815); 0.9990 deg, just below r02's largest in-cone |TA| -> row 5410
    drops out, no kill; 1.0005 deg, just above r01's smallest out-of-cone
    |TA| -> row 5827 joins, kill on row 5827 (HOST K 5828)."""
    cols = host[run]
    k = _kill_row(run)
    rp = _replay(cols, ArenaConfig(**overrides))
    res = rp.result
    if kill_row is None:
        assert rp.end_row is None, (
            f"{run} {overrides}: referee ended the round on row {rp.end_row} ({res.reason if res else None}); "
            f"expected no kill at all (HOST K = {k})"
        )
    else:
        assert rp.end_row == kill_row and res is not None and (res.reason, res.winner) == ("kill", "a"), (
            f"{run} {overrides}: round ended on row {rp.end_row} ({(res.reason, res.winner) if res else None}); "
            f"expected a side-a kill on row {kill_row} (HOST K = {k})"
        )
    host_in = _grew(cols["player2_score_shot_damage_received"])[: rp.n]
    mismatch = np.flatnonzero(rp.in_cone["a"] != host_in)
    assert mismatch.size > 0 and int(mismatch[0]) == boundary_row, (
        f"{run} {overrides}: first in-cone mismatch on rows {mismatch[:5].tolist()}, expected row {boundary_row}"
    )
