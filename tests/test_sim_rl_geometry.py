"""docs/rl-spec.md §7: offensive/defensive initial geometries and the RL
training geometry mix sampler (arena/sim.py). Large-N sampling checks that
every drawn round satisfies every §7 constraint simultaneously (not just on
average) -- these are hard rejection-sampling constraints, so a single
violation anywhere in the sample means the sampler itself is wrong."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from arena import geometry as geo
from arena.config import ArenaConfig
from arena.sim import DualSim, plan_initial_conditions, sample_training_init_geometry

_MPS_PER_KT = 1.68781 * geo.FT2M
N_SAMPLES = 300


def _to_ned(plan_a, plan_b):
    own_alt_m = plan_a.alt_ft * geo.FT2M
    enemy_alt_m = plan_b.alt_ft * geo.FT2M
    own_pos_ned = np.array([0.0, 0.0, -own_alt_m])
    enemy_pos_ned = geo.latlon_alt_to_ned_m(plan_b.lat_deg, plan_b.lon_deg, enemy_alt_m, plan_a.lat_deg, plan_a.lon_deg)
    return own_pos_ned, enemy_pos_ned


def _heading_diff_deg(psi_a: float, psi_b: float) -> float:
    d = abs(psi_a - psi_b) % 360.0
    return d if d <= 180.0 else 360.0 - d


@pytest.mark.parametrize("geometry", ["offensive", "defensive"])
def test_offensive_defensive_satisfy_every_spec_7_constraint(geometry):
    cfg = ArenaConfig(init_geometry=geometry)
    rng = np.random.default_rng(0)
    for _ in range(N_SAMPLES):
        plan_a, plan_b = plan_initial_conditions(cfg, rng)
        own_pos_ned, enemy_pos_ned = _to_ned(plan_a, plan_b)
        distance_m = float(np.linalg.norm(enemy_pos_ned - own_pos_ned))
        assert 1000.0 - 1e-6 <= distance_m <= 2500.0 + 1e-6

        ta_own = geo.track_angle_deg(plan_a.psi_deg, 0.0, own_pos_ned, enemy_pos_ned)
        ta_enemy = geo.track_angle_deg(plan_b.psi_deg, 0.0, enemy_pos_ned, own_pos_ned)
        aa_own = geo.aspect_angle_deg(
            own_pos_ned, enemy_pos_ned, np.zeros(3),
            use_attitude=True, enemy_psi_deg=plan_b.psi_deg, enemy_theta_deg=0.0,
        )

        assert _heading_diff_deg(plan_a.psi_deg, plan_b.psi_deg) <= 20.0 + 1e-6
        own_alt_m = plan_a.alt_ft * geo.FT2M
        enemy_alt_m = plan_b.alt_ft * geo.FT2M
        assert abs(own_alt_m - enemy_alt_m) <= 300.0 + 1e-6

        # Speed is intentionally NOT checked here: InitPlan.speed_kts is the
        # *calibrated* airspeed (CAS) fed to JSBSim's ic/vc-kts (see arena/
        # sim.py's calibration note above _sample_offensive_or_defensive),
        # not a plain unit-converted true airspeed -- multiplying it by
        # _MPS_PER_KT no longer recovers the planned 200-250 m/s target (an
        # independent verifier caught exactly this: the naive planning-level
        # check here used to pass while the *actual* JSBSim vt landed
        # ~0.84x low). The real spec §7 speed constraint (true airspeed,
        # measured from an actual JSBSim run) is verified in
        # test_offensive_defensive_actual_vt_lands_in_spec_range_via_real_jsbsim
        # below instead.

        if geometry == "offensive":
            assert ta_own <= 30.0 + 1e-6
            assert 0.0 - 1e-6 <= aa_own <= 30.0 + 1e-6
        else:
            assert ta_enemy <= 30.0 + 1e-6
            assert 150.0 - 1e-6 <= aa_own <= 180.0 + 1e-6


_SPEED_TEST_SEEDS = 25  # >= 20 required
_SPEED_TOLERANCE_MPS = 1.0
"""±1 m/s beyond the literal [200, 250] (offensive/own/enemy) and [0, 30]
(defensive enemy-own diff) windows. arena/sim.py's quadratic CAS calibration
measured <0.02 m/s residual error at its own calibration point (the fixed
origin, alt=15000 ft); this tolerance is generous headroom for whatever
small residual remains at the actual (varying per-seed) altitude and the
enemy's few-km lat/lon offset from the origin -- both already measured to
have <0.1 m/s effect independently (see arena/sim.py's calibration note),
so 1 m/s comfortably covers compounding of the two without masking a real
regression (a broken calibration misses by tens of m/s, not fractions)."""


@pytest.mark.parametrize("geometry", ["offensive", "defensive"])
def test_offensive_defensive_actual_vt_lands_in_spec_range_via_real_jsbsim(geometry):
    """docs/rl-spec.md §7's speed constraints are on *true* airspeed (spec
    §7 interpretation note, arena/sim.py) -- the only way to confirm this is
    to build a real DualSim, reset() it, and read JSBSim's own vt straight
    from the ICD obs (index 13, own_vt_fps -- the same value any agent
    actually sees), not just check the *planned* InitPlan.speed_kts (an
    independent verifier caught exactly that gap: the old planning-level
    check above used to pass while real JSBSim vt landed ~0.84x low, since
    InitPlan.speed_kts is CAS, not TAS -- see the "Speed is intentionally
    NOT checked" comment above)."""
    cfg = ArenaConfig(init_geometry=geometry)
    own_vts = []
    enemy_vts = []
    for seed in range(_SPEED_TEST_SEEDS):
        sim = DualSim(cfg)
        sim.reset(seed=seed)
        own_vt_mps = float(sim.icd_obs("a")[13]) * geo.FT2M
        enemy_vt_mps = float(sim.icd_obs("b")[13]) * geo.FT2M
        own_vts.append(own_vt_mps)
        enemy_vts.append(enemy_vt_mps)

        assert 200.0 - _SPEED_TOLERANCE_MPS <= own_vt_mps <= 250.0 + _SPEED_TOLERANCE_MPS, (
            f"{geometry} seed={seed}: own actual vt={own_vt_mps:.2f} m/s out of [200,250] (+/-{_SPEED_TOLERANCE_MPS})"
        )
        if geometry == "offensive":
            assert 200.0 - _SPEED_TOLERANCE_MPS <= enemy_vt_mps <= 250.0 + _SPEED_TOLERANCE_MPS, (
                f"{geometry} seed={seed}: enemy actual vt={enemy_vt_mps:.2f} m/s out of [200,250] (+/-{_SPEED_TOLERANCE_MPS})"
            )
        else:
            diff = enemy_vt_mps - own_vt_mps
            assert -_SPEED_TOLERANCE_MPS <= diff <= 30.0 + _SPEED_TOLERANCE_MPS, (
                f"{geometry} seed={seed}: enemy-own actual vt diff={diff:.2f} m/s out of [0,30] (+/-{_SPEED_TOLERANCE_MPS})"
            )

    print(f"{geometry}: own vt range [{min(own_vts):.2f}, {max(own_vts):.2f}] m/s, "
          f"enemy vt range [{min(enemy_vts):.2f}, {max(enemy_vts):.2f}] m/s")


def test_offensive_defensive_are_reasonably_efficient_to_sample():
    """Not a hard spec requirement, but a regression guard: rejection
    sampling should typically need only a handful of draws per round (see
    module docstring's efficiency note), not thousands -- 300 rounds must
    complete quickly."""
    import time

    cfg_off = ArenaConfig(init_geometry="offensive")
    cfg_def = ArenaConfig(init_geometry="defensive")
    rng = np.random.default_rng(1)
    t0 = time.monotonic()
    for _ in range(N_SAMPLES):
        plan_initial_conditions(cfg_off, rng)
        plan_initial_conditions(cfg_def, rng)
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"offensive/defensive sampling too slow: {elapsed:.2f}s for {2 * N_SAMPLES} rounds"


def test_sample_training_init_geometry_matches_spec_7_mix():
    rng = np.random.default_rng(0)
    n = 40_000
    counts = Counter(sample_training_init_geometry(rng) for _ in range(n))
    assert set(counts) == {"head_on", "beam_passing", "offensive", "defensive"}
    fracs = {k: v / n for k, v in counts.items()}
    assert fracs["head_on"] == pytest.approx(0.20, abs=0.01)
    assert fracs["beam_passing"] == pytest.approx(0.20, abs=0.01)
    assert fracs["offensive"] == pytest.approx(0.30, abs=0.01)
    assert fracs["defensive"] == pytest.approx(0.30, abs=0.01)


# --- RL-V2 decision 3 (2026-09-30 使用者定案): geometry mix + offensive ----
# distance range are now ArenaConfig/sample_training_init_geometry
# parameters instead of hardcoded literals -- rl_v1's own defaults (tested
# above) must stay unchanged; these tests cover the new rl_v2 values.


def test_sample_training_init_geometry_v2_mix():
    from arena.sim import _GEOMETRY_MIX_V2

    assert _GEOMETRY_MIX_V2 == (0.10, 0.10, 0.50, 0.30)
    rng = np.random.default_rng(0)
    n = 40_000
    counts = Counter(sample_training_init_geometry(rng, mix=_GEOMETRY_MIX_V2) for _ in range(n))
    assert set(counts) == {"head_on", "beam_passing", "offensive", "defensive"}
    fracs = {k: v / n for k, v in counts.items()}
    assert fracs["head_on"] == pytest.approx(0.10, abs=0.01)
    assert fracs["beam_passing"] == pytest.approx(0.10, abs=0.01)
    assert fracs["offensive"] == pytest.approx(0.50, abs=0.01)
    assert fracs["defensive"] == pytest.approx(0.30, abs=0.01)


def test_sample_training_init_geometry_v1_mix_unchanged_default():
    """No ``mix`` argument must still reproduce exactly RL-V1's 20/20/30/30
    thresholds -- re-asserted here (in addition to the pre-existing
    test_sample_training_init_geometry_matches_spec_7_mix above) as a direct
    regression guard for the RL-V2 signature change (added an optional
    ``mix`` parameter without touching the default)."""
    from arena.sim import _GEOMETRY_MIX_V1

    assert _GEOMETRY_MIX_V1 == (0.20, 0.20, 0.30, 0.30)
    rng = np.random.default_rng(0)
    default_calls = [sample_training_init_geometry(np.random.default_rng(0)) for _ in range(1000)]
    explicit_calls = [sample_training_init_geometry(np.random.default_rng(0), mix=_GEOMETRY_MIX_V1) for _ in range(1000)]
    assert default_calls == explicit_calls


def test_offensive_distance_range_v2_500_1500_satisfies_other_constraints():
    """RL-V2 decision 3: offensive distance range changes to 500-1500 m;
    every other §7 offensive constraint (TA/AA/heading-diff/alt-diff) must
    still hold, and defensive (not overridden) must stay untouched."""
    cfg = ArenaConfig(init_geometry="offensive", offensive_distance_range_m=(500.0, 1500.0))
    rng = np.random.default_rng(2)
    for _ in range(N_SAMPLES):
        plan_a, plan_b = plan_initial_conditions(cfg, rng)
        own_pos_ned, enemy_pos_ned = _to_ned(plan_a, plan_b)
        distance_m = float(np.linalg.norm(enemy_pos_ned - own_pos_ned))
        assert 500.0 - 1e-6 <= distance_m <= 1500.0 + 1e-6

        ta_own = geo.track_angle_deg(plan_a.psi_deg, 0.0, own_pos_ned, enemy_pos_ned)
        aa_own = geo.aspect_angle_deg(
            own_pos_ned, enemy_pos_ned, np.zeros(3),
            use_attitude=True, enemy_psi_deg=plan_b.psi_deg, enemy_theta_deg=0.0,
        )
        assert ta_own <= 30.0 + 1e-6
        assert 0.0 - 1e-6 <= aa_own <= 30.0 + 1e-6
        assert _heading_diff_deg(plan_a.psi_deg, plan_b.psi_deg) <= 20.0 + 1e-6
        own_alt_m = plan_a.alt_ft * geo.FT2M
        enemy_alt_m = plan_b.alt_ft * geo.FT2M
        assert abs(own_alt_m - enemy_alt_m) <= 300.0 + 1e-6


def test_defensive_distance_range_unaffected_by_offensive_override():
    """使用者原文：「其他 offensive 約束不變；defensive 不變」-- setting
    offensive_distance_range_m must not change defensive's own draw, which
    keeps reading its separate defensive_distance_range_m field (default
    1000-2500, untouched)."""
    cfg = ArenaConfig(init_geometry="defensive", offensive_distance_range_m=(500.0, 1500.0))
    rng = np.random.default_rng(3)
    for _ in range(N_SAMPLES):
        plan_a, plan_b = plan_initial_conditions(cfg, rng)
        own_pos_ned, enemy_pos_ned = _to_ned(plan_a, plan_b)
        distance_m = float(np.linalg.norm(enemy_pos_ned - own_pos_ned))
        assert 1000.0 - 1e-6 <= distance_m <= 2500.0 + 1e-6  # RL-V1's unchanged defensive range


def test_offensive_500_1500_actual_vt_lands_in_spec_range_via_real_jsbsim():
    """Same real-JSBSim vt check as test_offensive_defensive_actual_vt_lands_
    in_spec_range_via_real_jsbsim above, but for the rl_v2 500-1500 m
    offensive distance range -- the speed calibration is range-independent
    (see arena/sim.py's calibration note) but this confirms it directly
    rather than assuming so."""
    cfg = ArenaConfig(init_geometry="offensive", offensive_distance_range_m=(500.0, 1500.0))
    own_vts, enemy_vts = [], []
    for seed in range(_SPEED_TEST_SEEDS):
        sim = DualSim(cfg)
        sim.reset(seed=seed)
        own_vt_mps = float(sim.icd_obs("a")[13]) * geo.FT2M
        enemy_vt_mps = float(sim.icd_obs("b")[13]) * geo.FT2M
        own_vts.append(own_vt_mps)
        enemy_vts.append(enemy_vt_mps)
        assert 200.0 - _SPEED_TOLERANCE_MPS <= own_vt_mps <= 250.0 + _SPEED_TOLERANCE_MPS
        assert 200.0 - _SPEED_TOLERANCE_MPS <= enemy_vt_mps <= 250.0 + _SPEED_TOLERANCE_MPS
    print(f"offensive(500-1500m): own vt range [{min(own_vts):.2f}, {max(own_vts):.2f}] m/s, "
          f"enemy vt range [{min(enemy_vts):.2f}, {max(enemy_vts):.2f}] m/s")


def test_offensive_defensive_unknown_geometry_still_raises():
    """Regression guard: the new early-return branch in plan_initial_
    conditions must not swallow the existing unknown-geometry ValueError."""
    cfg = ArenaConfig()
    cfg.init_geometry = "bogus"  # type: ignore[assignment]
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="unknown init_geometry"):
        plan_initial_conditions(cfg, rng)
