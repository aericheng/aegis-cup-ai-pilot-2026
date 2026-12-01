"""ArenaConfig: every tunable rule value in one place.

Each field is annotated with the spec rule id (``docs/arena-spec.md`` §2) or
open-question id (§7) it implements, so every open question maps to a named,
overridable field with a documented default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Tuple

InitGeometry = Literal[
    "head_on", "abeam_neutral", "diverging", "beam_passing", "tail_to_tail", "offensive", "defensive"
]
GLimitMode = Literal["penalty", "instant_loss"]
PTickMode = Literal["dt_weighted", "raw_sum"]
AAReference = Literal["velocity", "attitude"]
InitSpeedMode = Literal["host_cas", "legacy_fdm"]
FuelMode = Literal["host_full", "legacy_fdm"]
GearMode = Literal["host_up", "legacy_fdm"]
ScorePreset = Literal["host_exe_0919", "announced_ref", "official_1003"]
OpeningPreset = Literal["arena", "host_1008"]

# R14/R15/R16 scoring weight presets: (w_time, w_g, w_pos).
# "host_exe_0919": exact least-squares fit against a real host match run
# (residual ~3e-11, docs/host-scoring-reverse.md F#3/G) --
# runs/official-host/2026-09-19-1640/host_record.csv.
# "announced_ref": the announcement PDF's stated reference values, which
# differ 5x (w_time, w_pos) to 10x (w_g) from the observed host build.
# w_base is not observable from that CSV (no kill occurred in the match)
# and is unaffected by this preset.
# "official_1003": LINE pre-announcement 2026-10-03 (official site update
# 10/05) -- identical to the observed host build "host_exe_0919".
_SCORE_WEIGHT_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "host_exe_0919": (10000.0, 100.0, 1.0),
    "announced_ref": (2000.0, 1000.0, 10.0),
    "official_1003": (10000.0, 100.0, 1.0),
}


@dataclass
class ArenaConfig:
    # R1: round length.
    round_seconds: float = 300.0

    # R2 / initial distance (announcement: 3000/6000/9000 ft, pick one).
    init_dist_ft: float = 3000.0
    init_dist_choices_ft: Tuple[float, ...] = (3000.0, 6000.0, 9000.0)
    init_dist_random: bool = True  # host confirmed 3k/6k/9k ft lateral offset (LINE 2026-09-19)

    # R3 / Q4: initial altitude band + whether both sides share one altitude.
    init_alt_min_ft: float = 10000.0
    init_alt_max_ft: float = 20000.0
    init_same_altitude: bool = True

    # R4: initial speed, both sides.
    init_speed_kts: float = 340.0
    # Q19 (LINE 2026-10-04): the match host starts both aircraft at a
    # *calibrated* airspeed of exactly init_speed_kts at their actual
    # altitude. The official jsbsimFdm.py:67 sets ic/vc-kts before the
    # altitude, so feeding 340 straight through ("legacy_fdm", every run
    # before 2026-10-04) starts at vt 145 m/s / ~225 kt CAS instead of
    # ~200-232 m/s. "host_cas" converts CAS->TAS at the planned altitude
    # (ISA) and feeds the calibrated ic value (sim._tas_mps_to_cas_kts).
    # Applies to the five neutral geometries only; offensive/defensive
    # (RL training) already specify true airspeed.
    init_speed_mode: InitSpeedMode = "host_cas"

    # Q21 (LINE 2026-10-05): the next host build writes all four fuel tanks
    # back to full before every 60 Hz step. The official jsbsimFdm.py only
    # sets propulsion/refuel = 1 (line 90): the f16 model starts with
    # 3,000 lb and JSBSim tops it up (net ~98 lb/s at first, ~83 later),
    # so the aircraft grows from 20,630 to 30,584 lb over the first ~110-120 s
    # ("legacy_fdm", every run before 2026-10-05). "host_full" writes
    # propulsion/tank[0..3]/contents-lbs = 3486/3486/2991/2991 before each
    # step (sim.DualSim.step), so it weighs 30,584 lb from the first step.
    fuel_mode: FuelMode = "host_full"

    # Q22 (LINE 2026-10-05): the next host build starts with the landing
    # gear retracted. The official jsbsimFdm.py never touches the gear and
    # JSBSim's default is down, for the whole round ("legacy_fdm", every
    # run before 2026-10-05): at the 340 kt start that is 3,058 lb of the
    # 5,482 lb total drag. "host_up" applies the organiser's five property
    # writes right after each Fdm is built (sim.DualSim.reset).
    gear_mode: GearMode = "host_up"

    # R5 / Q5: initial heading geometry. Host answered on LINE 2026-09-17
    # (主辦管理員 14:25): a random main heading, the two aircraft head
    # 180 deg apart ("平行反向"), a "Beam/Passing" neutral start, same
    # altitude, and the 3000/6000/9000 ft distance is slant (= horizontal).
    # "beam_passing" implements that; "diverging" was the pre-answer guess
    # from fig. 3 and is kept for comparison with runs/t9.
    # A second host answer (LINE 2026-09-19, our Q5) says "初始航向是 180 度
    # 背離", which may instead mean tail-to-tail (each nose pointing away
    # from the other along the connecting line, TA = 180 deg at t=0).
    # "tail_to_tail" implements that reading; follow-up question pending.
    init_geometry: InitGeometry = "beam_passing"
    # beam_passing only: randomise the shared main heading per round
    # (host: "系統隨機決定一主航向"). Physics is heading-invariant, so this
    # mostly matters for agents that read raw heading.
    init_random_main_heading: bool = True

    # Opening semantics (user decision 2026-10-09; docs/opening-parity-2026-10-09.md §7).
    # "arena" (default, unchanged): the arena's own opening above.
    # "host_1008": the 10/08 HOST's opening, versioned -- both aircraft built
    # by arena.host_plant.HostPlant (ic vc written last, gear up and tanks
    # full before the first run()), P1 at the HOST's fixed P1 ic position,
    # integer altitude (ft) and main heading (deg), P2 placed by the official
    # utils.py CalculateCoordinates at bearing (psi+270)%360 and ellipsoidal
    # distance d, heading (psi+180)%360, same altitude, CAS init_speed_kts;
    # InitInfo built from each aircraft's first OBS the way
    # player/player_bfm.py make_init_info does on the HOST (speed_kts = TAS).
    # Valid only with init_geometry "beam_passing", fuel_mode "host_full",
    # gear_mode "host_up", init_speed_mode "host_cas", init_same_altitude;
    # anything else raises. Official-facing evaluations set it explicitly;
    # the default changes only on a closed-loop comparison showing >= 5
    # percentage points with a 95% CI excluding 0.
    opening_preset: OpeningPreset = "arena"

    # docs/rl-spec.md §7 "距離" for the offensive/defensive RL-training
    # geometries only (arena.sim._sample_offensive_or_defensive); both
    # default to the RL-V1 literal value (1000, 2500). RL-V2 decision 3
    # (2026-09-30 使用者拍板) changes only the *offensive* range to
    # (500, 1500) -- defensive is explicitly unaffected by that decision, so
    # it keeps its own separate field/default. arena/rl/env.py's
    # ArenaRLEnv(offensive_distance_range_m=...) is the only caller that
    # ever overrides these away from the shared ArenaConfig default; every
    # non-RL geometry (head_on, abeam_neutral, diverging, beam_passing,
    # tail_to_tail) never reads either field.
    offensive_distance_range_m: Tuple[float, float] = (1000.0, 2500.0)
    defensive_distance_range_m: Tuple[float, float] = (1000.0, 2500.0)

    # R6 / Q1: attack cone is announced as a 2 degree full cone -> +/-1 deg
    # half angle (matches the school-office email's "+/-1 degree" wording).
    cone_half_angle_deg: float = 1.0
    attack_min_range_ft: float = 500.0
    attack_max_range_ft: float = 3000.0

    # R7 / Q2: cumulative (default) vs. requiring an unbroken streak.
    kill_seconds: float = 3.0
    kill_requires_continuous: bool = False

    # R9: crash altitude threshold (meters, per announcement p.7).
    crash_alt_m: float = 50.0

    # R10: mid-air collision distance threshold (meters).
    collision_dist_m: float = 15.0

    # R12 / Q3: announcement only deducts score; the school-office email says
    # instant loss. Default follows the announcement (penalty-only).
    g_limit: float = 9.0
    g_limit_mode: GLimitMode = "penalty"

    # R13 / Q6: no battlefield-bounds rule in the announcement; off by default.
    # When set, expects keys among: lat_min_deg, lat_max_deg, lon_min_deg,
    # lon_max_deg, alt_min_ft, alt_max_ft.
    bounds: Optional[Dict[str, float]] = None

    # R14/R15/R16/R22 scoring weights. score_preset selects the default
    # (w_time, w_g, w_pos) triple from _SCORE_WEIGHT_PRESETS above (see its
    # comment); pass an explicit w_time/w_g/w_pos to override just that
    # field regardless of the preset. w_base is untouched by the preset;
    # 30000 per the 2026-10-03 announcement (R15, multiplicative S_kill).
    score_preset: ScorePreset = "official_1003"
    # R17 P_t angle normalization denominator: 90 = final rule (Q20,
    # organizer 2026-10-04); 180 = the 0919 host exe (parity replay only).
    angle_norm_denom_deg: float = 90.0
    w_base: float = 30000.0
    w_time: Optional[float] = None
    w_g: Optional[float] = None
    w_pos: Optional[float] = None

    def __post_init__(self) -> None:
        check_opening_preset(self)
        preset_time, preset_g, preset_pos = _SCORE_WEIGHT_PRESETS[self.score_preset]
        if self.w_time is None:
            self.w_time = preset_time
        if self.w_g is None:
            self.w_g = preset_g
        if self.w_pos is None:
            self.w_pos = preset_pos

    # R16 / Q7: tick granularity for summing P_t. Referee always computes
    # both; this selects which one feeds S_adv/RoundResult as the canonical
    # sumP (the other is kept on SideScore for comparison).
    # Host errata 2026-09-18 (LINE 主辦管理員 13:16, announcement p.8):
    # P_t is the *instantaneous* index and the formula sums it over the
    # 18000 ticks, so the canonical mode is "raw_sum" (per tick, 60 Hz).
    p_tick_mode: PTickMode = "raw_sum"

    # R18 / Q8: "enemy tail" direction source for AA. Host answered on LINE
    # 2026-09-19 (our Q7): scoring uses the enemy's *attitude* axis; the
    # referee sees both FDMs so it matches the host exactly. Agents still
    # only receive the enemy velocity vector and must estimate.
    aa_reference: AAReference = "attitude"

    # R19 / Q9: distance-factor bucket boundary ownership. Only one
    # convention is implemented (see geometry.distance_factor); kept as a
    # field so the open question has a visible, documented answer.
    df_boundary: Literal["left_closed_right_open"] = "left_closed_right_open"

    # R20: physics + control tick rate.
    sim_hz: int = 60

    # Q10: whether the host's F-16 FDM is assumed identical to
    # AirCombat_Train_Test/aircraft/f16/*.xml. Not independently verifiable
    # locally; recorded here so the assumption is visible in configs/output.
    aircraft_model_assumed_identical_to_host: bool = True

    # Misc / non-spec knobs.
    seed: Optional[int] = None
    void_reround_max_attempts: int = 5

    @property
    def dt(self) -> float:
        return 1.0 / self.sim_hz


OPENING_PRESETS: Tuple[str, ...] = ("arena", "host_1008")


def check_opening_preset(cfg: "ArenaConfig") -> None:
    """ValueError unless ``cfg.opening_preset`` is known and, for
    "host_1008", every setting it depends on is the HOST's."""
    preset = cfg.opening_preset
    if preset not in OPENING_PRESETS:
        raise ValueError(f"unknown opening_preset: {preset!r} (expected one of {OPENING_PRESETS})")
    if preset != "host_1008":
        return
    required = {
        "init_geometry": "beam_passing", "fuel_mode": "host_full", "gear_mode": "host_up",
        "init_speed_mode": "host_cas", "init_same_altitude": True,
    }
    bad = {k: getattr(cfg, k) for k, v in required.items() if getattr(cfg, k) != v}
    if bad:
        raise ValueError(f"opening_preset 'host_1008' is defined only for {required}; got {bad}")

