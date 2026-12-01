"""ArenaConfig.opening_preset = "host_1008" (user decision 2026-10-09;
docs/opening-parity-2026-10-09.md §3, §7): the 10/08 HOST's opening as an
optional, versioned preset. The default stays "arena" and unchanged.

Evidence: the 27 committed HOST INIT packets and the 25 committed Record
CSV first rows that tests/test_host_physics_replay.py pins (loaded through
its helpers, so the same sha256 pins apply; a missing or altered file
FAILS). For each packet the HOST's integer ic altitude and heading are the
packet's rounded alt / psi, and d is the 3000 / 6000 / 9000 ft choice
nearest to the packet's P1-P2 separation (as
runs/opening-parity-2026-10-09/identify_p2_placement.py does).

Platform (freeze manifest "平台範圍"): the comparisons are bit-exact on
Windows, the canonical platform; on any other platform the JSBSim state
after run() may miss in the last bits, so there they must agree to 1e-9
relative instead, and the P2 ic placement itself (pure Python) must still
be exact against the identified formula.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import math
import sys

import numpy as np
import pytest

import test_host_physics_replay as thpr
from arena import geometry as geo
from arena.config import ArenaConfig
from arena.sim import ENEMY_ICD_PROPS, DualSim, host_1008_plans, host_1008_plant, init_infos, plan_initial_conditions

CANONICAL = sys.platform == "win32"
REL_TOL = 1e-9
DIST_CHOICES_FT = (3000.0, 6000.0, 9000.0)
HOST_CFG = ArenaConfig(opening_preset="host_1008")


def _close(a: float, b: float) -> bool:
    return a == b if CANONICAL else (a == b or abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b)))


def _separation_ft(obs) -> float:
    """P1-P2 horizontal separation of an INIT packet (own obs[0:2], enemy obs[20:22])."""
    n, e, _ = geo.latlon_alt_to_ned_m(obs[20], obs[21], 0.0, obs[0], obs[1])
    return math.hypot(n, e) / geo.FT2M


@pytest.fixture(scope="module")
def packets():
    loaded = thpr._load_init_packets()
    assert not loaded.problems, "\n".join(loaded.problems)
    assert len(loaded.packets) == 27
    return loaded.packets


def _draw(obs):
    alt_ft, psi_deg = thpr._integer_ic(obs)
    d_ft = min(DIST_CHOICES_FT, key=lambda c: abs(c - _separation_ft(obs)))
    return alt_ft, psi_deg, d_ft


# ---------------------------------------------------------------- config
def test_default_is_arena_and_unchanged_fields():
    cfg = ArenaConfig()
    assert cfg.opening_preset == "arena"
    assert cfg.init_geometry == "beam_passing"


@pytest.mark.parametrize("kw", [{"init_geometry": g} for g in
                                ("head_on", "abeam_neutral", "diverging", "tail_to_tail", "offensive", "defensive")]
                         + [{"fuel_mode": "legacy_fdm"}, {"gear_mode": "legacy_fdm"},
                            {"init_speed_mode": "legacy_fdm"}, {"init_same_altitude": False}])
def test_host_1008_outside_its_definition_fails_explicitly(kw):
    with pytest.raises(ValueError, match="host_1008"):
        ArenaConfig(opening_preset="host_1008", **kw)
    with pytest.raises(ValueError, match="host_1008"):
        dataclasses.replace(HOST_CFG, **kw)
    cfg = ArenaConfig(opening_preset="host_1008")
    for k, v in kw.items():
        setattr(cfg, k, v)  # set after construction: the planner checks again
    with pytest.raises(ValueError, match="host_1008"):
        plan_initial_conditions(cfg, np.random.default_rng(0))


def test_unknown_preset_fails():
    with pytest.raises(ValueError, match="opening_preset"):
        ArenaConfig(opening_preset="host")


def test_draws_are_integer_and_shaped_like_the_host():
    for seed in range(40):
        a, b = plan_initial_conditions(HOST_CFG, np.random.default_rng(seed))
        assert a.alt_ft == b.alt_ft == float(int(a.alt_ft)) and 10000 <= a.alt_ft <= 20000
        assert a.psi_deg == float(int(a.psi_deg)) and 0 <= a.psi_deg < 360
        assert b.psi_deg == (a.psi_deg + 180.0) % 360.0
        assert (a.lat_deg, a.lon_deg) == (thpr.hp.HOST_P1_IC_LAT_DEG, thpr.hp.HOST_P1_IC_LON_DEG)
        assert a.speed_kts == b.speed_kts == 340.0
        n, e, _ = geo.latlon_alt_to_ned_m(b.lat_deg, b.lon_deg, 0.0, a.lat_deg, a.lon_deg)
        dist_ft = math.hypot(n, e) / geo.FT2M
        # ellipsoidal d (HOST) measured on the arena's sphere: within 0.5 % (13.4 m at most,
        # docs/opening-parity-2026-10-09.md)
        assert min(abs(dist_ft - c) / c for c in DIST_CHOICES_FT) < 0.005
        bearing = math.degrees(math.atan2(e, n)) % 360.0
        assert abs(((bearing - (a.psi_deg + 270.0)) + 180.0) % 360.0 - 180.0) < 0.5  # left abeam


# ---------------------------------------------------------------- HOST evidence
def test_p2_placement_is_the_identified_formula(packets):
    """The plan's P2 ic lat/lon is CalculateCoordinates(lon1, lat1, (psi+270)%360, d*0.3048) bit for bit
    (pure Python: exact on every platform), and differs from the arena's planar placement."""
    from arena.sim import _official_calculate_coordinates

    calc = _official_calculate_coordinates()
    for label, obs in packets.items():
        alt, psi, d = _draw(obs)
        a, b = host_1008_plans(alt_ft=alt, psi_deg=psi, dist_ft=d, cas_kts=340.0)
        lon2, lat2 = calc(a.lon_deg, a.lat_deg, (psi + 270.0) % 360.0, d * 0.3048)
        assert (b.lat_deg, b.lon_deg) == (lat2, lon2), label
        planar = geo.offset_latlon_deg(a.lat_deg, a.lon_deg, (psi + 270.0) % 360.0, d * geo.FT2M)
        assert planar != (b.lat_deg, b.lon_deg), label


def test_init_state_matches_all_27_host_init_packets(packets):
    """Both aircraft built as DualSim builds them under host_1008: P1's 20 own fields and P2's 6 enemy
    fields equal the HOST INIT packet (bit-exact on Windows)."""
    misses = {}
    for label, obs in packets.items():
        alt, psi, d = _draw(obs)
        plan_a, plan_b = host_1008_plans(alt_ft=alt, psi_deg=psi, dist_ft=d, cas_kts=340.0)
        p1, p2 = host_1008_plant(plan_a, HOST_CFG), host_1008_plant(plan_b, HOST_CFG)
        got = [p1.fdm[p] for p in thpr.OBS_OWN_PROPS] + [p2.fdm[p] for p in ENEMY_ICD_PROPS]
        bad = [i for i, (g, w) in enumerate(zip(got, obs)) if not _close(g, w)]
        if bad:
            misses[label] = bad
    assert not misses, f"{'bit-exact' if CANONICAL else f'{REL_TOL} relative'} misses (obs index): {misses}"


def _player2_first_rows():
    rows = {}
    for label, src in thpr.CSV_FIRST_ROW_INPUTS.items():
        data, problem = thpr._original_bytes(src)
        assert problem is None, f"{label}: {problem}"
        rows[label] = next(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    return rows


def test_one_step_matches_25_record_csv_first_rows_for_both_players(packets):
    """One step with the commands the HOST logged on Record CSV row 0: P1 and P2 equal all 13 logged
    state columns (bit-exact on Windows)."""
    rows = _player2_first_rows()
    assert len(rows) == 25
    misses = {}
    for label, row in rows.items():
        alt, psi, d = _draw(packets[label])
        plans = host_1008_plans(alt_ft=alt, psi_deg=psi, dist_ft=d, cas_kts=340.0)
        for player, plan in zip(("player1", "player2"), plans):
            plant = host_1008_plant(plan, HOST_CFG)
            plant.step(*(float(row[c.replace("player1", player)]) for c in thpr.COMMAND_COLUMNS))
            bad = [col for col, prop in thpr.FIELDS
                   if not _close(plant.fdm[prop], float(row[col.replace("player1", player)]))]
            if bad:
                misses[f"{label}/{player}"] = bad
    assert not misses, f"{'bit-exact' if CANONICAL else f'{REL_TOL} relative'} misses: {misses}"


# ---------------------------------------------------------------- DualSim / InitInfo
def test_dualsim_builds_host_plants_and_init_info_is_the_players():
    from player.player_bfm import FPS_PER_KT, make_init_info

    sim = DualSim(HOST_CFG)
    plan_a, plan_b = sim.reset(seed=5)
    info_a, info_b = init_infos(sim, HOST_CFG, plan_a, plan_b)
    obs_a, obs_b = sim.icd_obs("a"), sim.icd_obs("b")
    assert info_a == make_init_info(obs_a, HOST_CFG.sim_hz) and info_b == make_init_info(obs_b, HOST_CFG.sim_hz)
    # speed_kts is the TAS (obs[13] = vt fps), not the 340 kt CAS of the plan
    assert info_a.speed_kts == obs_a[13] / FPS_PER_KT and info_a.speed_kts > 380.0
    # P2's enemy fields seen by P1 are P2's own state
    assert list(obs_a[20:23]) == list(obs_b[0:3])
    # HostPlant locks the tanks before every run(): one tick's burn below full, every tick
    levels = []
    for _ in range(3):
        sim.step(np.zeros(4), np.array([0.0, 0.0, 0.0, 1.0]))
        levels.append(sim.fdm_a.fdm["propulsion/tank[0]/contents-lbs"])
    assert all(3485.9 < x < 3486.0 for x in levels)  # refilled each tick, never drained


def test_default_init_info_is_the_plan():
    sim = DualSim(ArenaConfig())
    plan_a, plan_b = sim.reset(seed=5)
    info_a, _ = init_infos(sim, ArenaConfig(), plan_a, plan_b)
    assert (info_a.lat_deg, info_a.alt_ft, info_a.speed_kts) == (plan_a.lat_deg, plan_a.alt_ft, plan_a.speed_kts)
