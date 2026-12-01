"""DualSim: two official JSBSim Fdm instances stepped together.

Loads ``JsbsimFdm`` straight from ``AirCombat_Train_Test/envs/jsbsimEnv/
jsbsimFdm.py`` by file path via ``importlib`` (never modified, never copied).
Deliberately avoids ``import envs.jsbsimEnv...`` — that package's
``__init__.py`` unconditionally does ``from envs.jsbsimEnv.jsbsimEnv import
JsbsimEnv``, which has import-time side effects (``time.sleep(2)``, a
``print``, pulling in gymnasium/stable-baselines3) that would tax every
arena import. ``jsbsimFdm.py`` itself only imports stdlib/numpy/jsbsim, so
loading it standalone by path is safe and side-effect free.
"""
from __future__ import annotations

import contextlib
import importlib.util
import math
import os
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

from . import geometry as geo
from .config import ArenaConfig, check_opening_preset
from .paths import AIRCOMBAT_DIR
from .referee import AircraftState


def _load_jsbsim_fdm_class():
    module_path = AIRCOMBAT_DIR / "envs" / "jsbsimEnv" / "jsbsimFdm.py"
    spec = importlib.util.spec_from_file_location("_official_jsbsimFdm", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.JsbsimFdm


Fdm = _load_jsbsim_fdm_class()

Side = Literal["a", "b"]

# Order matches player1_Loadmodel.py:59-86 OBS_ICD_KEYS exactly.
OBS_ICD_KEY_NAMES = [
    "own_lat_deg", "own_lon_deg", "own_alt_ft",
    "own_roll_deg", "own_pitch_deg", "own_yaw_deg",
    "own_vn_fps", "own_ve_fps", "own_vd_fps",
    "own_p_radps", "own_q_radps", "own_r_radps",
    "own_vc_fps", "own_vt_fps", "own_g_acc",
    "own_u_fps", "own_v_fps", "own_w_fps",
    "own_alpha_deg", "own_beta_deg",
    "enemy_lat_deg", "enemy_lon_deg", "enemy_alt_ft",
    "enemy_vn_fps", "enemy_ve_fps", "enemy_vd_fps",
]

OWN_ICD_PROPS = [
    "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft",
    "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
    "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
    "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
    "velocities/vc-fps", "velocities/vt-fps", "accelerations/n-pilot-z-norm",
    "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
    "aero/alpha-deg", "aero/beta-deg",
]

ENEMY_ICD_PROPS = [
    "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft",
    "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
]

ACTION_PROPS = [
    "fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm",
    "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm",
]

# Q21 (``ArenaConfig.fuel_mode``): what the host writes before every step --
# the f16 model's four tank capacities, in tank order.
FULL_TANK_LBS = (3486.0, 3486.0, 2991.0, 2991.0)
TANK_CONTENTS_PROPS = tuple(f"propulsion/tank[{i}]/contents-lbs" for i in range(len(FULL_TANK_LBS)))

# Q22 (``ArenaConfig.gear_mode``): the organiser's five writes, in their order.
GEAR_UP_WRITES = (
    ("gear/gear-cmd-norm", 0.0),
    ("gear/gear-pos-norm", 0.0),
    ("gear/unit[0]/pos-norm", 0),
    ("gear/unit[1]/pos-norm", 0),
    ("gear/unit[2]/pos-norm", 0),
)


def fill_tanks(fdm: Fdm) -> None:
    """Every fuel tank back to capacity (``fuel_mode="host_full"``)."""
    for prop, lbs in zip(TANK_CONTENTS_PROPS, FULL_TANK_LBS):
        fdm.fdm[prop] = lbs


def retract_gear(fdm: Fdm) -> None:
    """Gear command and position to 0 (``gear_mode="host_up"``). One call
    is enough: the model's gear actuator leaves the position where it is
    while the command is 0."""
    for prop, value in GEAR_UP_WRITES:
        fdm.fdm[prop] = value


_MPS_PER_KT = 1.68781 * geo.FT2M
"""1 kt in m/s, derived from the same ft/s-per-kt constant used elsewhere in
this codebase (e.g. ``arena/agents/bfm_v1.py`` ``KT_PER_FPS``,
``arena/agents/straight.py`` ``FPS_PER_KT``) rather than a separately
hand-rounded literal, so all three stay numerically consistent."""

_ORIGIN_LAT_DEG = 25.328313
_ORIGIN_LON_DEG = 121.216911
"""Side A's default initial lat/lon -- matches the official host's real
match location (``runs/official-host/2026-09-19-1640/host_record.csv`` row
0 ``player1_lat_deg``/``player1_lon_deg``), not just an arbitrary nearby
point. Previously 23.0/121.0, about 250 km south of the real field; that
had no effect on arena's own internal battles (NED conversion below is now
always relative to side A's *current* per-tick position, not this fixed
point -- see ``aircraft_state()``) but matters if anything ever compares
against real host telemetry at these coordinates (docs/host-scoring-
reverse.md "重要地雷")."""


@contextlib.contextmanager
def _chdir(path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


@dataclass
class InitPlan:
    lat_deg: float
    lon_deg: float
    alt_ft: float
    psi_deg: float
    speed_kts: float


_OFFENSIVE_DEFENSIVE_MAX_ATTEMPTS = 100_000

# spec §7 interpretation: true airspeed. docs/rl-spec.md §7's "本機速度
# 200-250 m/s" (Offensive/Defensive) is read as *true* airspeed (vt), the
# same quantity every other velocity in this module/the referee/the reward
# works in (NED m/s from obs[6:9]/[23:26], never CAS) -- not the calibrated
# airspeed AirCombat_Train_Test/envs/jsbsimEnv/jsbsimFdm.py:67 actually
# consumes (``self.fdm['ic/vc-kts'] = fdm_ic_v``, i.e. ``InitPlan.speed_kts``
# is CAS, not TAS). Every other geometry in this module (head_on,
# beam_passing, ...) already only ever feeds ``cfg.init_speed_kts`` straight
# through as that same CAS field, unchanged by anything below -- this
# calibration is used *only* by ``_sample_offensive_or_defensive``.
#
# The naive "just convert m/s to kt" mapping (``speed_mps / _MPS_PER_KT``)
# is wrong here: an independent verifier caught it landing ~0.84x low (e.g.
# planned 220.7 m/s -> actual vt 184.9 m/s at this module's own fixed
# origin/altitude range). Empirically (measured by constructing throwaway
# ``Fdm`` instances at this file's ``_ORIGIN_LAT_DEG``/``_ORIGIN_LON_DEG``
# -- the same location every geometry in this module places aircraft near
# -- across cas_kts in [440, 660] and alt_ft in [8000, 22000]), the actual
# resulting vt is a fixed function of ``fdm_ic_v`` (cas_kts) *alone*:
# independent of altitude to 5 significant figures over the whole
# 8,000-22,000 ft range, and independent of small (few-km) lat/lon offsets
# from the origin (<0.1 m/s effect, both measured directly, not assumed).
# This is not a physically "clean" CAS/TAS-at-altitude formula -- most
# likely explained by jsbsimFdm.py:67 assigning ``ic/vc-kts`` *before*
# ``ic/h-sl-ft`` is set a few lines later, so JSBSim's own IC solver
# resolves vc-kts against whatever position/altitude reference is live at
# assignment time, not the caller's intended one; not fixable without
# touching the official file (out of scope), and not worth fully reverse
# engineering given the empirical fit below is stable and precise. A
# quadratic fit of cas_kts as a function of the *desired* vt (inverted
# directly, no runtime root-finding needed) holds to <0.02 m/s across the
# whole 200-280 m/s range this module needs (own 200-250, defensive enemy
# up to 250+30): see tests/test_sim_rl_geometry.py's calibration regression
# test, which re-measures this against a real Fdm and would fail loudly if
# a JSBSim/aircraft-model upgrade ever shifts this relationship.
_CAS_KTS_FROM_TAS_MPS_QUAD_A = -5.34697261e-04
_CAS_KTS_FROM_TAS_MPS_QUAD_B = 2.43384412e00
_CAS_KTS_FROM_TAS_MPS_QUAD_C = -2.61195836e00


_ISA_P0_PA = 101325.0
_ISA_T0_K = 288.15
_ISA_LAPSE_K_PER_M = 0.0065
_ISA_A0_MPS = 340.294
_ISA_R = 287.053
_ISA_G = 9.80665


def _cas_kts_to_tas_mps(cas_kts: float, alt_ft: float) -> float:
    """ISA (troposphere) calibrated -> true airspeed, compressible. Matches
    JSBSim's own IC solver (altitude set before ic/vc-kts) to <0.07 m/s
    over 10,000-20,000 ft at 340 kt, and the public host's first OBS
    (15,657 ft, vc 573.7 ft/s -> vt 713.7 ft/s) to 0.1 m/s."""
    h_m = alt_ft * geo.FT2M
    t_k = _ISA_T0_K - _ISA_LAPSE_K_PER_M * h_m
    p_pa = _ISA_P0_PA * (t_k / _ISA_T0_K) ** (_ISA_G / (_ISA_LAPSE_K_PER_M * _ISA_R))
    a_mps = math.sqrt(1.4 * _ISA_R * t_k)
    vc_mps = cas_kts * _MPS_PER_KT
    qc_pa = _ISA_P0_PA * ((1.0 + 0.2 * (vc_mps / _ISA_A0_MPS) ** 2) ** 3.5 - 1.0)
    mach = math.sqrt(5.0 * ((qc_pa / p_pa + 1.0) ** (2.0 / 7.0) - 1.0))
    return mach * a_mps


def _neutral_ic_speed_kts(cfg: ArenaConfig, alt_ft: float) -> float:
    """The ``fdm_ic_v`` to pass for the neutral geometries (see
    ``ArenaConfig.init_speed_mode``)."""
    if cfg.init_speed_mode == "legacy_fdm":
        return cfg.init_speed_kts
    return _tas_mps_to_cas_kts(_cas_kts_to_tas_mps(cfg.init_speed_kts, alt_ft))


def _tas_mps_to_cas_kts(tas_mps: float) -> float:
    """Desired true airspeed (m/s) -> the ``ic/vc-kts`` value to request so
    the aircraft's *actual* vt lands on ``tas_mps`` (see the calibration
    note above). Only called from ``_sample_offensive_or_defensive``."""
    return (
        _CAS_KTS_FROM_TAS_MPS_QUAD_A * tas_mps * tas_mps
        + _CAS_KTS_FROM_TAS_MPS_QUAD_B * tas_mps
        + _CAS_KTS_FROM_TAS_MPS_QUAD_C
    )


def _sample_offensive_or_defensive(
    cfg: ArenaConfig, rng: np.random.Generator, own_is_attacker: bool
) -> Tuple[InitPlan, InitPlan]:
    """RL training geometry (docs/rl-spec.md §7 Offensive/Defensive): own
    aircraft ("A") starts in the enemy's rear hemisphere (``own_is_attacker
    =True``, "offensive") or the enemy starts in own's rear hemisphere
    (``own_is_attacker=False``, "defensive"), by rejection sampling so every
    condition holds simultaneously at once (spec's own wording for
    Offensive, "以拒絕抽樣確保所有條件同時成立" -- applied the same way to
    Defensive by symmetry, spec doesn't repeat the phrase there):

      - range 1000-2500 m.
      - Offensive: enemy within own's nose +/-30 deg (TA computed from own's
        own attitude toward the enemy, <= 30) AND own within +/-30 deg of
        the enemy's six (spec §9-3 AA convention: ``geometry.aspect_angle_
        deg`` with "own" playing the reference/A role, in [0, 30]).
      - Defensive: own within the enemy's nose +/-30 deg (TA computed from
        the enemy's attitude toward own, <= 30) AND the same "own"-
        referenced AA in [150, 180] -- the enemy sits on own's six.
      - heading difference +/-20 deg, altitude difference +/-300 m.
      - speeds: both 200-250 m/s (Offensive); own 200-250 m/s and enemy
        own + [0, 30] m/s (Defensive, spec §9-4 default).

    Each draw is an independent uniform sample over that condition's own
    full literal range from the spec (e.g. heading_diff ~ U(-20, 20), not a
    narrower proposal) -- a uniform distribution restricted to an accepted
    subset is still uniform on that subset, so drawing this way and then
    rejecting on the *exact* 3D TA/AA (which also depends on the
    independently-drawn altitude difference, so it cannot be reduced to a
    2D bearing check) is exact rejection sampling, not an approximation.
    """
    lat_o, lon_o = _ORIGIN_LAT_DEG, _ORIGIN_LON_DEG
    for _ in range(_OFFENSIVE_DEFENSIVE_MAX_ATTEMPTS):
        # distance_m is the true 3D range (docs/rl-spec.md §7 "距離", same
        # meaning as referee.py's distance_m = |pos_b - pos_a|), not the
        # horizontal offset -- decompose into a horizontal placement
        # distance so the *actual* 3D separation (which also includes the
        # independently-drawn altitude difference below) lands exactly on
        # this draw: horiz_dist_m**2 + alt_diff_m**2 == distance_m**2.
        # RL-V2 decision 3 (2026-09-30): the draw range is now a per-role
        # ArenaConfig field (both default to the RL-V1 literal (1000, 2500);
        # only ArenaRLEnv's rl_v2 preset overrides offensive_distance_range_m
        # to (500, 1500), defensive is unaffected) instead of a hardcoded
        # literal, so this one rejection-sampling loop serves both versions.
        distance_range_m = cfg.offensive_distance_range_m if own_is_attacker else cfg.defensive_distance_range_m
        distance_m = float(rng.uniform(*distance_range_m))
        own_psi = float(rng.uniform(0.0, 360.0))
        heading_diff = float(rng.uniform(-20.0, 20.0))
        enemy_psi = (own_psi + heading_diff) % 360.0
        bearing_from_own = float(rng.uniform(0.0, 360.0))
        alt_diff_m = float(rng.uniform(-300.0, 300.0))
        horiz_dist_m = math.sqrt(max(distance_m * distance_m - alt_diff_m * alt_diff_m, 0.0))
        own_alt_ft = float(rng.uniform(cfg.init_alt_min_ft, cfg.init_alt_max_ft))
        own_alt_m = own_alt_ft * geo.FT2M
        enemy_alt_m = own_alt_m + alt_diff_m

        lat_e, lon_e = geo.offset_latlon_deg(lat_o, lon_o, bearing_from_own, horiz_dist_m)
        own_pos_ned = np.array([0.0, 0.0, -own_alt_m])
        enemy_pos_ned = geo.latlon_alt_to_ned_m(lat_e, lon_e, enemy_alt_m, lat_o, lon_o)

        ta_own = geo.track_angle_deg(own_psi, 0.0, own_pos_ned, enemy_pos_ned)
        ta_enemy = geo.track_angle_deg(enemy_psi, 0.0, enemy_pos_ned, own_pos_ned)
        # "own"-referenced AA: aspect_angle_deg(own, enemy, ...) is exactly
        # the recipe arena/referee.py uses for aa_a (own playing the
        # reference/A role) -- 0 means own sits on the enemy's six
        # (offensive), 180 means the enemy sits on own's six (defensive).
        # At spawn both aircraft are wings-level with velocity along
        # heading, so use_attitude=True (enemy_psi/theta) is exact here.
        aa_own = geo.aspect_angle_deg(
            own_pos_ned, enemy_pos_ned, np.zeros(3),
            use_attitude=True, enemy_psi_deg=enemy_psi, enemy_theta_deg=0.0,
        )

        if own_is_attacker:
            ok = ta_own <= 30.0 and 0.0 <= aa_own <= 30.0
        else:
            ok = ta_enemy <= 30.0 and 150.0 <= aa_own <= 180.0
        if not ok:
            continue

        own_speed_mps = float(rng.uniform(200.0, 250.0))
        if own_is_attacker:
            enemy_speed_mps = float(rng.uniform(200.0, 250.0))
        else:
            enemy_speed_mps = own_speed_mps + float(rng.uniform(0.0, 30.0))  # spec §9-4 default

        # spec §7 interpretation: true airspeed -- own_speed_mps/enemy_speed_mps
        # above are the *target vt*; convert through the empirical CAS
        # calibration (see the module-level note above
        # _sample_offensive_or_defensive) so the InitPlan.speed_kts fed into
        # Fdm(fdm_ic_v=...) (which JSBSim consumes as ic/vc-kts, calibrated
        # airspeed) actually produces that vt after reset(), instead of the
        # naive straight-unit-conversion this used before (which landed
        # ~0.84x low, verified independently).
        plan_a = InitPlan(lat_o, lon_o, own_alt_ft, own_psi, _tas_mps_to_cas_kts(own_speed_mps))
        plan_b = InitPlan(lat_e, lon_e, enemy_alt_m / geo.FT2M, enemy_psi, _tas_mps_to_cas_kts(enemy_speed_mps))
        return plan_a, plan_b

    raise RuntimeError(
        f"offensive/defensive rejection sampling failed after "
        f"{_OFFENSIVE_DEFENSIVE_MAX_ATTEMPTS} attempts (own_is_attacker={own_is_attacker})"
    )


_GEOMETRY_MIX_V1 = (0.20, 0.20, 0.30, 0.30)  # spec §7: Neutral 40% (20/20), Offensive 30%, Defensive 30%
_GEOMETRY_MIX_V2 = (0.10, 0.10, 0.50, 0.30)  # RL-V2 decision 3 (2026-09-30): Neutral 20% (10/10), Offensive 50%, Defensive 30%


def sample_training_init_geometry(
    rng: np.random.Generator, mix: Tuple[float, float, float, float] = _GEOMETRY_MIX_V1
) -> str:
    """RL training opponent geometry mix (docs/rl-spec.md §7/§"RL-V2"):
    ``mix`` = (head_on_frac, beam_passing_frac, offensive_frac,
    defensive_frac), defaulting to RL-V1's Neutral 40% (head_on/beam_passing
    each half -> 20%/20%), Offensive 30%, Defensive 30% -- bit-identical to
    the pre-RL-V2 hardcoded thresholds when called with no ``mix`` argument.
    RL-V2 passes ``_GEOMETRY_MIX_V2`` (Neutral 20% = 10%/10%, Offensive 50%,
    Defensive 30%) via ``arena.rl.env.ArenaRLEnv``'s ``geometry_mix``
    constructor argument. Returns the ``ArenaConfig.init_geometry`` value to
    use for one round; beam_passing's own distance/heading draw
    (``cfg.init_dist_random`` over ``init_dist_choices_ft`` = 3000/6000/9000
    ft, ``cfg.init_random_main_heading``) already implements "3k/6k/9k 各半"
    once that geometry is selected, so this function only picks the
    geometry name -- callers must keep those two ArenaConfig fields at their
    defaults (True) for the "各半" distance split to hold."""
    head_on_frac, beam_passing_frac, offensive_frac, defensive_frac = mix
    r = float(rng.uniform(0.0, 1.0))
    if r < head_on_frac:
        return "head_on"
    if r < head_on_frac + beam_passing_frac:
        return "beam_passing"
    if r < head_on_frac + beam_passing_frac + offensive_frac:
        return "offensive"
    return "defensive"


_official_utils = None


def _official_calculate_coordinates():
    """The official utils.py ``CalculateCoordinates`` (Vincenty direct on
    the WGS-84 ellipsoid), loaded by file path like jsbsimFdm.py above and
    only when the host_1008 opening asks for it."""
    global _official_utils
    if _official_utils is None:
        module_path = AIRCOMBAT_DIR / "envs" / "jsbsimEnv" / "utils" / "utils.py"
        spec = importlib.util.spec_from_file_location("_official_jsbsim_utils", module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        _official_utils = module
    return _official_utils.CalculateCoordinates


def plan_host_1008(cfg: ArenaConfig, rng: np.random.Generator) -> Tuple[InitPlan, InitPlan]:
    """The 10/08 HOST's opening (``ArenaConfig.opening_preset="host_1008"``;
    docs/opening-parity-2026-10-09.md §3, identified bit for bit on 27 INIT
    packets): P1 at the HOST's fixed P1 ic position; integer altitude (ft)
    in [init_alt_min_ft, init_alt_max_ft] shared by both; integer main
    heading psi in [0, 360) (0 when init_random_main_heading is off); P2 at
    ``CalculateCoordinates(lon1, lat1, (psi+270)%360, d*0.3048)`` (left
    abeam, ellipsoidal distance d ft), heading (psi+180)%360; both at CAS
    ``init_speed_kts``, which ``HostPlant`` writes last. ``speed_kts`` in
    the plans is that CAS (the ic value), not the InitInfo speed."""
    check_opening_preset(cfg)
    dist_ft = float(rng.choice(cfg.init_dist_choices_ft)) if cfg.init_dist_random else float(cfg.init_dist_ft)
    alt_ft = float(rng.integers(math.ceil(cfg.init_alt_min_ft), math.floor(cfg.init_alt_max_ft) + 1))
    psi = float(rng.integers(0, 360)) if cfg.init_random_main_heading else 0.0
    return host_1008_plans(alt_ft=alt_ft, psi_deg=psi, dist_ft=dist_ft, cas_kts=float(cfg.init_speed_kts))


def host_1008_plans(*, alt_ft: float, psi_deg: float, dist_ft: float, cas_kts: float) -> Tuple[InitPlan, InitPlan]:
    """The two host_1008 plans for one draw (integer ``alt_ft``/``psi_deg``
    expected; ``plan_host_1008`` draws them)."""
    from .host_plant import HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG

    lat_a, lon_a = HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG
    lon_b, lat_b = _official_calculate_coordinates()(lon_a, lat_a, (psi_deg + 270.0) % 360.0, dist_ft * 0.3048)
    plan_a = InitPlan(lat_a, lon_a, alt_ft, psi_deg, cas_kts)
    plan_b = InitPlan(lat_b, lon_b, alt_ft, (psi_deg + 180.0) % 360.0, cas_kts)
    return plan_a, plan_b


def host_1008_plant(plan: InitPlan, cfg: ArenaConfig):
    """One host_1008 aircraft: ``HostPlant`` at ``plan`` (vc = plan.speed_kts, the CAS, written last)."""
    from .host_plant import HostPlant

    return HostPlant(lat_deg=plan.lat_deg, lon_deg=plan.lon_deg, alt_ft=plan.alt_ft, psi_deg=plan.psi_deg,
                     vc_kts=plan.speed_kts, fuel_mode=cfg.fuel_mode, gear_mode=cfg.gear_mode)


def plan_initial_conditions(cfg: ArenaConfig, rng: np.random.Generator) -> Tuple[InitPlan, InitPlan]:
    """R2-R5 (docs/arena-spec.md §2): resolve one round's initial conditions.

    Geometry conventions (R5/Q5, announcement fig. 3 only sketches this):
      - head_on: A and B separated north/south, noses pointed at each other.
      - abeam_neutral: A and B side by side (east/west), same heading, a
        neutral parallel pass.
      - diverging: A and B side by side, headings splayed apart (NW/NE),
        reproducing fig. 3's blue-NW/red-NE sketch (pre-answer guess).
      - beam_passing (default): host's LINE answer 2026-09-17 -- a random
        main heading H, A heads H and B heads H+180 (parallel, opposite),
        B placed abeam of A (bearing H+90) at the slant distance, same
        altitude. Both start at TA = AA = 90 deg: a neutral beam pass.
      - offensive / defensive (docs/rl-spec.md §7, RL training only): see
        ``_sample_offensive_or_defensive`` above -- entirely separate
        rejection-sampling construction, does not touch/share code with the
        five geometries below.
    """
    check_opening_preset(cfg)
    if cfg.opening_preset == "host_1008":
        return plan_host_1008(cfg, rng)
    if cfg.init_geometry in ("offensive", "defensive"):
        return _sample_offensive_or_defensive(cfg, rng, own_is_attacker=(cfg.init_geometry == "offensive"))
    if cfg.init_dist_random:
        dist_ft = float(rng.choice(cfg.init_dist_choices_ft))
    else:
        dist_ft = cfg.init_dist_ft
    dist_m = dist_ft * geo.FT2M

    if cfg.init_same_altitude:
        alt_a = alt_b = float(rng.uniform(cfg.init_alt_min_ft, cfg.init_alt_max_ft))
    else:
        alt_a = float(rng.uniform(cfg.init_alt_min_ft, cfg.init_alt_max_ft))
        alt_b = float(rng.uniform(cfg.init_alt_min_ft, cfg.init_alt_max_ft))

    lat_a, lon_a = _ORIGIN_LAT_DEG, _ORIGIN_LON_DEG
    if cfg.init_geometry == "head_on":
        lat_b, lon_b = geo.offset_latlon_deg(lat_a, lon_a, bearing_deg=0.0, dist_m=dist_m)
        psi_a, psi_b = 0.0, 180.0
    elif cfg.init_geometry == "abeam_neutral":
        lat_b, lon_b = geo.offset_latlon_deg(lat_a, lon_a, bearing_deg=90.0, dist_m=dist_m)
        psi_a, psi_b = 0.0, 0.0
    elif cfg.init_geometry == "diverging":
        lat_b, lon_b = geo.offset_latlon_deg(lat_a, lon_a, bearing_deg=90.0, dist_m=dist_m)
        psi_a, psi_b = 315.0, 45.0
    elif cfg.init_geometry == "beam_passing":
        main = float(rng.uniform(0.0, 360.0)) if cfg.init_random_main_heading else 0.0
        lat_b, lon_b = geo.offset_latlon_deg(
            lat_a, lon_a, bearing_deg=(main + 90.0) % 360.0, dist_m=dist_m
        )
        psi_a, psi_b = main, (main + 180.0) % 360.0
    elif cfg.init_geometry == "tail_to_tail":
        # Host's second wording ("180 度背離"): B sits directly behind A and
        # both fly away from each other along the connecting line.
        main = float(rng.uniform(0.0, 360.0)) if cfg.init_random_main_heading else 0.0
        lat_b, lon_b = geo.offset_latlon_deg(
            lat_a, lon_a, bearing_deg=(main + 180.0) % 360.0, dist_m=dist_m
        )
        psi_a, psi_b = main, (main + 180.0) % 360.0
    else:
        raise ValueError(f"unknown init_geometry: {cfg.init_geometry!r}")

    plan_a = InitPlan(lat_a, lon_a, alt_a, psi_a, _neutral_ic_speed_kts(cfg, alt_a))
    plan_b = InitPlan(lat_b, lon_b, alt_b, psi_b, _neutral_ic_speed_kts(cfg, alt_b))
    return plan_a, plan_b


class _HostPlantFdm:
    """A ``HostPlant`` behind the two calls DualSim makes on an official
    ``Fdm``: ``sendAction`` stores the four commands, ``step`` hands them
    to ``HostPlant.step`` (commands, tanks full, run()). ``.fdm`` is the
    FGFDMExec, as on ``Fdm``."""

    def __init__(self, plant) -> None:
        self.plant = plant
        self.fdm = plant.fdm
        self._action = None

    def sendAction(self, action) -> None:
        self._action = action

    def step(self) -> None:
        if self._action is None:
            raise RuntimeError("sendAction() before step()")
        a = self._action
        self.plant.step(a[0], a[1], a[2], a[3])


class DualSim:
    def __init__(self, cfg: ArenaConfig) -> None:
        self.cfg = cfg
        self.fdm_a: Optional[Fdm] = None
        self.fdm_b: Optional[Fdm] = None
        self._fuel_locked = False

    def reset(self, seed: Optional[int] = None) -> Tuple[InitPlan, InitPlan]:
        if self.cfg.fuel_mode not in ("host_full", "legacy_fdm"):
            raise ValueError(f"unknown fuel_mode: {self.cfg.fuel_mode!r}")
        if self.cfg.gear_mode not in ("host_up", "legacy_fdm"):
            raise ValueError(f"unknown gear_mode: {self.cfg.gear_mode!r}")
        rng = np.random.default_rng(seed)
        plan_a, plan_b = plan_initial_conditions(self.cfg, rng)
        if self.cfg.opening_preset == "host_1008":
            self.fdm_a = _HostPlantFdm(host_1008_plant(plan_a, self.cfg))
            self.fdm_b = _HostPlantFdm(host_1008_plant(plan_b, self.cfg))
            # HostPlant built gear up and tanks full and locks the tanks in its own step().
            self._fuel_locked = False
            return plan_a, plan_b
        with _chdir(AIRCOMBAT_DIR):
            self.fdm_a = Fdm(
                fdm_id=1, fdm_ic_v=plan_a.speed_kts, fdm_ic_lat=plan_a.lat_deg,
                fdm_ic_long=plan_a.lon_deg, fdm_ic_h=plan_a.alt_ft, fdm_ic_psi=plan_a.psi_deg,
                fdm_freq=self.cfg.sim_hz,
            )
            self.fdm_b = Fdm(
                fdm_id=2, fdm_ic_v=plan_b.speed_kts, fdm_ic_lat=plan_b.lat_deg,
                fdm_ic_long=plan_b.lon_deg, fdm_ic_h=plan_b.alt_ft, fdm_ic_psi=plan_b.psi_deg,
                fdm_freq=self.cfg.sim_hz,
            )
        if self.cfg.gear_mode == "host_up":
            retract_gear(self.fdm_a)
            retract_gear(self.fdm_b)
        # Fixed for the round: step() does not re-read the config.
        self._fuel_locked = self.cfg.fuel_mode == "host_full"
        return plan_a, plan_b

    def _fdm(self, side: Side) -> Fdm:
        fdm = self.fdm_a if side == "a" else self.fdm_b
        if fdm is None:
            raise RuntimeError("DualSim.reset() must be called before use")
        return fdm

    def step(self, action_a: np.ndarray, action_b: np.ndarray) -> None:
        self._fdm("a").sendAction(action_a)
        self._fdm("b").sendAction(action_b)
        if self._fuel_locked:
            # Q21: like the host, right before each aircraft's run().
            fill_tanks(self._fdm("a"))
            fill_tanks(self._fdm("b"))
        self._fdm("a").step()
        self._fdm("b").step()

    def icd_obs(self, side: Side) -> np.ndarray:
        own = self._fdm(side)
        enemy = self._fdm("b" if side == "a" else "a")
        own_vals = [own.fdm[p] for p in OWN_ICD_PROPS]
        # Canonical agent convention for obs[14] (own_g_acc): ~+1 in level
        # flight, growing *positive* under a pull -- the opposite sign of
        # the raw JSBSim accelerations/n-pilot-z-norm property (which this
        # f16 model reports as ~-1.1 to -1.2 level, more negative under a
        # pull -- see directions.ELEVATOR_PULL_SIGN). The pre-10/08 HOST
        # sent this convention (docs/host-scoring-reverse.md E); the 10/08
        # HOST sends the raw value, which player_bfm.py converts at the
        # boundary (arena/host_obs.py). Every agent, SafetyWrapper and test
        # is written against this convention, so negate here.
        own_vals[14] = -own_vals[14]
        enemy_vals = [enemy.fdm[p] for p in ENEMY_ICD_PROPS]
        return np.array(own_vals + enemy_vals, dtype=np.float64)

    def aircraft_state(self, side: Side) -> AircraftState:
        fdm = self._fdm(side)
        lat = fdm.fdm["position/lat-gc-deg"]
        lon = fdm.fdm["position/long-gc-deg"]
        alt_m = fdm.fdm["position/h-sl-meters"]
        # Per-tick local NED origin = side A's *current* lat/lon (docs/
        # host-scoring-reverse.md "重要地雷"): the host recomputes NED from
        # each aircraft's live lat/lon every tick with A as the reference,
        # not a fixed point chosen once at round start. A fixed/round-start
        # origin drifts from A's current position over a 300 s round (cos
        # (lat) scale error grows with distance from the origin), which
        # doesn't matter for two aircraft dogfighting near each other but
        # breaks tick-for-tick parity with host telemetry. Both side "a"
        # and side "b" calls use fdm_a's current position, so A and B share
        # one consistent NED frame each tick (matches referee.py/match.py,
        # which difference two AircraftState.pos_ned_m values together).
        origin_fdm = self._fdm("a")
        origin_lat = origin_fdm.fdm["position/lat-gc-deg"]
        origin_lon = origin_fdm.fdm["position/long-gc-deg"]
        pos_ned = geo.latlon_alt_to_ned_m(lat, lon, alt_m, origin_lat, origin_lon)
        psi = fdm.fdm["attitude/psi-deg"]
        theta = fdm.fdm["attitude/theta-deg"]
        vel_ned = np.array(
            [fdm.fdm["velocities/v-north-fps"], fdm.fdm["velocities/v-east-fps"], fdm.fdm["velocities/v-down-fps"]],
            dtype=np.float64,
        ) * geo.FT2M
        # Raw JSBSim sign convention (NOT the host ICD's obs[14] -- see
        # icd_obs above); the referee only ever compares abs(g), so the
        # sign here is unaffected by the obs[14] fix.
        g = fdm.fdm["accelerations/n-pilot-z-norm"]
        return AircraftState(pos_ned_m=pos_ned, psi_deg=psi, theta_deg=theta, vel_ned_mps=vel_ned, alt_m=alt_m, g=g)

    def pose(self, side: Side) -> Tuple[float, float, float, float, float, float]:
        """(lon_deg, lat_deg, alt_m, roll_deg, pitch_deg, yaw_deg) for ACMI logging."""
        fdm = self._fdm(side)
        return (
            fdm.fdm["position/long-gc-deg"],
            fdm.fdm["position/lat-gc-deg"],
            fdm.fdm["position/h-sl-meters"],
            fdm.fdm["attitude/phi-deg"],
            fdm.fdm["attitude/theta-deg"],
            fdm.fdm["attitude/psi-deg"],
        )


def init_infos(sim: "DualSim", cfg: ArenaConfig, plan_a: InitPlan, plan_b: InitPlan):
    """The two agents' InitInfo for a round ``sim.reset()`` just built.
    "arena": from the plans, as before. "host_1008": from each aircraft's
    first OBS through player/player_bfm.py ``make_init_info`` -- what the
    player does on the HOST (speed_kts is the TAS, obs[13] / 1.68781).
    StraightAgent's use of speed_kts as its target is a separate technical
    debt (TASK-STATE.md), not changed here."""
    from .agents.base import InitInfo

    if cfg.opening_preset == "host_1008":
        from player.player_bfm import make_init_info

        return make_init_info(sim.icd_obs("a"), cfg.sim_hz), make_init_info(sim.icd_obs("b"), cfg.sim_hz)
    return (
        InitInfo(plan_a.lat_deg, plan_a.lon_deg, plan_a.alt_ft, plan_a.psi_deg, plan_a.speed_kts, cfg.sim_hz),
        InitInfo(plan_b.lat_deg, plan_b.lon_deg, plan_b.alt_ft, plan_b.psi_deg, plan_b.speed_kts, cfg.sim_hz),
    )

