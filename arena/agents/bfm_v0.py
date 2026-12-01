"""BfmV0Agent: rule-based roll-and-pull pursuit + range management
(docs/bfm-v0-spec.md §1b), wrapped in ``SafetyWrapper`` by default so a
caller only needs this one class.

Decision loop, every tick, using only the 26-value ICD ``obs`` (own 20 +
enemy lat/lon/alt/vn/ve/vd -- no attitude on the enemy, matching the real
competition ICD):

1. Relative geometry: enemy position/velocity in NED relative to own
   position (own lat/lon is the flat-earth origin each tick -- only the
   *difference* is used, so the equirectangular approximation error is
   negligible at these ranges), then rotated into the body frame with the
   own aircraft's yaw/pitch/roll (3-2-1 Euler, ``_ned_to_body``). A small
   fixed lead (aim at enemy position + enemy velocity * lead_time_s) is
   added before the body-frame rotation.
2. Roll-and-pull: ``roll_error_deg = atan2(y_b, -z_b)`` is the clock angle
   of the (lead) target around the velocity/roll axis (0 = straight up in
   the body vertical plane, +90 = right) -- aileron is a P(D) control on
   this angle, which is self-zeroing as the aircraft rolls (roll only
   mixes y_b/z_b, it never changes x_b). ``off_boresight_deg`` is the full
   3D angle between the nose (body +x) and the (lead) target, which is
   roll-invariant, and elevator drives toward a G target that scales with
   it (fine gain within a few degrees to hold the cone smoothly, capped at
   ``g_target_max`` <= 6.5, leaving headroom under SafetyWrapper's 7.0 soft
   cap) via a proportional controller on ``own_g_acc`` (obs[14]).
3. Range management: full throttle beyond 800 m, taper 300-800 m against
   closure rate, cut throttle inside 300 m once closing fast, and inside
   150 m additionally soften the aim (roll_error/G target scaled down) so
   the agent does not keep flying itself into a mid-air collision.
4. Below 1000 m altitude, elevator is clamped to <= 0 (never a push/dive
   command) so the agent does not follow an enemy into the ground.

Sign conventions: see ``arena/agents/directions.py`` (S3, real-JSBSim
1 s probes) -- not assumed from memory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .. import geometry as geo
from .base import Agent, InitInfo
from .directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN
from .safety import SafetyConfig, SafetyWrapper

KT_PER_FPS = 1.0 / 1.68781


@dataclass
class BfmV0Config:
    # Roll-and-pull (§1b step 2).
    lead_time_s: float = 0.5
    fine_track_deg: float = 3.0
    roll_kp: float = 1.0 / 90.0        # full aileron by a 90 deg clock-angle error
    roll_kd: float = 0.15
    roll_kp_fine: float = 1.0 / 120.0  # F3: 1/400 was too gentle to track a maneuvering
    # RL opponent's LOS rate (median in-band TA stayed 12-47 deg even after the
    # F3 lead-taper fix; bfm was often not meaningfully re-correcting once
    # "fine" mode eased off) -- raised while staying well under the coarse
    # 1/90 gain, still gentler than coarse by design (hold, don't chase hard).
    roll_kd_fine: float = 0.30         # damping trimmed to match the higher kp
    elev_full_deg: float = 20.0       # off-boresight angle at which G target saturates
    g_target_fine_min: float = 1.3
    g_target_fine_max: float = 2.5
    g_target_max: float = 6.5
    elev_g_kp: float = 0.16

    # Range management (§1b step 3). Two parts: (1) a station-keeping P
    # controller on range error around ``standoff_m`` that drives a *desired*
    # closure rate (positive when too far, negative -- i.e. open the range
    # back up -- when too close), tracked via throttle; (2) a physics safety
    # clamp on top so throttle never lets the current closure rate demand
    # more deceleration than idle drag can deliver before reaching
    # ``standoff_m`` (measured ~5.5-6 m/s^2 idle deceleration for this
    # airframe around 4000-5000 m / 250 m/s TAS, see
    # docs/bfm-v0-progress.md; ``safe_decel_mps2`` keeps a margin under
    # that). A pure stopping-distance law with no station-keeping term
    # would snap to full throttle the instant closure went <= 0, even while
    # already inside standoff -- that repeatedly re-closed to <150 m and
    # triggered the lag/backstop below (see docs/bfm-v0-progress.md).
    # ``lag_range_m`` still hard-cuts throttle and softens the aim (see
    # _BfmV0Core.act) as a last-resort backstop.
    standoff_m: float = 300.0
    station_tau_s: float = 10.0
    max_closure_mps: float = 80.0
    station_base_throttle: float = 0.5
    station_kp: float = 0.01
    safe_decel_mps2: float = 3.5
    lag_range_m: float = 150.0

    # Merge-break (B4 self-play investigation, docs/bfm-v0-progress.md): two
    # aggressive pursuers can end up on a fast near-head-on pass (observed
    # closure ~380-400 m/s at 900-1900 m range) where a range-triggered
    # backstop fires far too late -- by the time range drops under 100 m
    # only ~0.25 s remains, nowhere near enough to open 15 m of separation.
    # Triggered instead on a closest-point-of-approach prediction
    # (``time_to_cpa_s``/``predicted_miss_m``, scale-invariant in range),
    # which gives several seconds of warning regardless of how far out the
    # merge began. Overrides the pursuit law entirely: roll away from the
    # target's actual (non-lead) lateral offset and pull, maximizing
    # separation rate instead of continuing to aim.
    #
    # F3/F4 tuning follow-up (docs/bfm-v0-progress.md F2-regression note): a
    # fresh 12-round self-play regression check (after the F3 lead-taper/
    # fine-gain changes altered typical closure geometry) turned up a new
    # mid-fight collision at a *sustained* closure of ~210-217 m/s on
    # reciprocal headings -- much faster than the ~380-400 m/s *transient*
    # merge this mechanism was first built for, but held far longer (16+ s
    # straight-line approach from 3570 m). At the original 4.0 s warning,
    # ``time_to_cpa_s`` didn't cross the trigger until range < ~830 m, only
    # ~3.8 s before impact; the escape maneuver held predicted_miss_m in a
    # flat 6-18 m band the whole time (confirmed by direct CSV replay, seed
    # producing round-seed 3757552657) -- never enough to reach 50 m before
    # the two aircraft physically closed.
    #
    # A larger jump (8.0 s) does resolve that scenario but breaks an
    # existing B1 acceptance test (a stationary target dead ahead at 1000 m
    # closed on at 340 kt has time_to_cpa_s ~= 5.72 s with *zero* lateral
    # offset -- intentionally still an "aim, don't evade" case per B1, but
    # a warning window past ~5.7 s misclassifies it as a merge). A first,
    # smaller bump (4.5 s) resolved that specific repro but a fresh 12-round
    # sweep turned up a *second*, distinct sustained-reciprocal-closure
    # collision (seed 1, round 2) that 4.5 s still didn't clear -- direct
    # CSV replay showed the escape maneuver plateauing predicted_miss_m in
    # the same flat single-digit-to-teens-meters band seen in the first
    # case even with the (slightly) larger warning window, i.e. genuinely
    # not enough reaction time rather than a one-off fluke. 5.0 s resolved
    # *both* known collisions when tested directly against their
    # reproductions, but re-running the full 12-round sweep at 5.0 s turned
    # up a *third*, again distinct, collision (seed 0, round 1). Direct CSV
    # replay of that third case showed the trigger firing with almost the
    # full 5.0 s warning available (time_to_cpa_s ~= 4.99 at trigger) and
    # predicted_miss_m still only reaching ~33 m before *declining*
    # monotonically to ~13 m at impact -- i.e. even close to the maximum
    # warning time this mechanism can use without breaking B1, and with
    # aileron/elevator already saturated at +-1 for the whole window, the
    # escape maneuver's rate of lateral separation is still not enough for
    # this geometry.
    #
    # Pushed to 5.3-5.5 s, that third case does resolve -- but a fresh
    # 12-round sweep at 5.5 s then turned up a *fourth*, again distinct,
    # collision (seed 2, round 2) that did *not* occur at 5.0 s: i.e.
    # raising the warning time traded one known failure for a different
    # one rather than net-reducing the failure count (both 5.0 s and 5.5 s
    # produce exactly 1 collision in the same 12-round (3 seed x 4 round)
    # sweep, just on a different round). Sweeping further (5.6, 5.65) still
    # leaves seed 2/round 2 unresolved, and the only value found to clear
    # all four known repros (5.7 s) leaves ~0.02 s of margin under the
    # ~5.72 s B1 ceiling -- too fragile to ship (a hair's difference in
    # closure speed would misclassify a legitimate "aim, don't evade" B1
    # case as a merge). This is treated as a structural limit of a
    # roll-and-pull-only escape law at these closure speeds/geometries
    # (break_side_signed stayed single-signed and consistent in every
    # case -- never a sign/logic bug, always a magnitude-of-separation
    # problem), not something this warning-time scalar can fully close out
    # within the room available under the B1 constraint. Kept at 5.0 s
    # (the better-margined of the two equally-scoring options, and the
    # more thoroughly cross-validated one) rather than continuing to trade
    # failures at 5.5 s. See docs/bfm-v0-progress.md for the full
    # 12-round self-play / 13-round F3 / 5-round B2 batch tables and the
    # honest bottom line: this self-play regression check does **not**
    # reach the 0-collision target (1 collision observed per 12-round
    # sweep, seed 0/round 1) -- a more capable escape maneuver (e.g. an
    # explicit vertical/lag-pursuit split rather than pure wings-rolled
    # pull) would be the next step, but is out of scope for this tuning
    # pass.
    merge_break_warning_s: float = 5.0
    merge_break_safety_radius_m: float = 50.0

    # Altitude (§1b step 4; F4 verifier follow-up, docs/bfm-v0-progress.md):
    # ``alt_no_dive_m`` alone (forbid an active push/dive command below it)
    # was not enough -- banking and pulling toward a target that is itself
    # diving still curves the flight path downward even with elevator
    # clipped to <= 0 (a "no push" nose can still be pointed below the
    # horizon; most of a pulled-G budget goes into turning, not climbing,
    # while banked hard), and a real dogfight vs safe_official_sac bottomed
    # out at 605 m, 5 m from SafetyWrapper's 600 m recovery floor
    # (arena/agents/safety.py). A first ``alt_hard_climb_m`` tier that only
    # floored the elevator (pull >= 0.4, bank untouched) was not enough
    # either -- once the F3 fine-track roll gain was raised (to fix TA
    # convergence), the same scenario reached 497 m, *below* the
    # SafetyWrapper floor, before that wrapper's own 8 G/wings-level
    # emergency recovery could arrest it. This tier now also rolls toward
    # wings-level (own_phi -> 0), the same shape as SafetyWrapper's ground
    # rule, so the forced pull's G budget goes into arresting descent
    # instead of continuing a turn. Gated purely on bfm's own altitude (not
    # the enemy's) so it cannot mis-fire at this game's normal 3000 ft
    # (~914 m) starting band -- see _BfmV0Core.act.
    alt_no_dive_m: float = 1000.0
    alt_hard_climb_m: float = 900.0
    alt_hard_climb_pull: float = 0.7
    alt_hard_climb_roll_kp: float = 1.0 / 60.0
    alt_hard_climb_roll_kd: float = 0.15
    # A predictive (linear-extrapolation) early-warning tier was tried here
    # (see docs/bfm-v0-progress.md F4) to catch a fast, steepening dive
    # several seconds before the current-altitude trigger would -- it did
    # raise the worst-case min altitude, but at 2000 m/8 s lookahead it
    # fired often enough during ordinary vertical maneuvering (loops/yo-yos
    # well above any real danger) to cost bfm_v0 tracking authority at the
    # wrong moment: one F3 regression round went from "bfm_v0 wins by
    # timeout" to "safe_official_sac kills bfm_v0" (reason=kill,
    # winner=b) -- a strictly worse outcome than the altitude shortfall it
    # was fixing. Reverted; the current-altitude-only trigger below is kept
    # (still a real improvement over the original alt_no_dive_m-only rule)
    # and the remaining altitude shortfall (see F4 in the progress doc) is
    # reported honestly rather than papered over with a fix that traded a
    # safety-margin miss for occasional outright losses.


def _ned_to_body(v_ned: np.ndarray, psi_deg: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    """Standard aerospace 3-2-1 (yaw-pitch-roll) direction cosine matrix,
    NED -> body. Independent re-derivation (not imported from geometry.py,
    which is on the "do not modify" list); only uses plain trig, matching
    ``geometry.nose_direction_ned``'s convention (body +x = nose, +y =
    right, +z = down)."""
    psi = math.radians(psi_deg)
    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    cpsi, spsi = math.cos(psi), math.sin(psi)
    cth, sth = math.cos(theta), math.sin(theta)
    cphi, sphi = math.cos(phi), math.sin(phi)
    r_z = np.array([[cpsi, spsi, 0.0], [-spsi, cpsi, 0.0], [0.0, 0.0, 1.0]])
    r_y = np.array([[cth, 0.0, -sth], [0.0, 1.0, 0.0], [sth, 0.0, cth]])
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cphi, sphi], [0.0, -sphi, cphi]])
    r = r_x @ r_y @ r_z
    return r @ np.asarray(v_ned, dtype=np.float64)


@dataclass
class _Geometry:
    los_actual_ned: np.ndarray
    range_m: float
    closure_mps: float
    roll_error_deg: float
    off_boresight_deg: float
    off_boresight_actual_deg: float
    time_to_cpa_s: float
    predicted_miss_m: float
    break_side_signed: float


def compute_geometry(obs: np.ndarray, cfg: BfmV0Config) -> _Geometry:
    own_lat, own_lon, own_alt_ft = float(obs[0]), float(obs[1]), float(obs[2])
    own_phi, own_theta, own_psi = float(obs[3]), float(obs[4]), float(obs[5])
    own_vn, own_ve, own_vd = float(obs[6]), float(obs[7]), float(obs[8])  # fps
    enemy_lat, enemy_lon, enemy_alt_ft = float(obs[20]), float(obs[21]), float(obs[22])
    enemy_vn, enemy_ve, enemy_vd = float(obs[23]), float(obs[24]), float(obs[25])  # fps

    own_alt_m = own_alt_ft * geo.FT2M
    enemy_alt_m = enemy_alt_ft * geo.FT2M
    own_pos_ned = np.array([0.0, 0.0, -own_alt_m])
    enemy_pos_ned = geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)
    los_actual_ned = enemy_pos_ned - own_pos_ned
    range_m = float(np.linalg.norm(los_actual_ned))

    own_vel_ned = np.array([own_vn, own_ve, own_vd]) * geo.FT2M
    enemy_vel_ned = np.array([enemy_vn, enemy_ve, enemy_vd]) * geo.FT2M
    rel_vel_ned = enemy_vel_ned - own_vel_ned  # d(los_actual_ned)/dt
    if range_m > 1e-6:
        range_rate = float(np.dot(los_actual_ned, rel_vel_ned) / range_m)
    else:
        range_rate = 0.0
    closure_mps = -range_rate

    # F3 finding (verifier follow-up, docs/bfm-v0-progress.md): the referee's
    # kill-cone TA is measured against the *actual* target bearing (no lead),
    # but a fixed lead_time_s aim point put a systematic ~3-4 deg gap between
    # "bfm thinks it's nose-on" (off_boresight to the lead point < 3 deg) and
    # the referee's ta_a_deg (median ~2.2 deg, only ~14% <= 1 deg even while
    # bfm reported "fine" tracking) -- confirmed by direct CSV replay of
    # bfm_v0 vs safe_official_sac. Fix: taper the lead time to 0 as the
    # *actual* (non-lead) boresight narrows, so the fast lead-pursuit
    # intercept is used only for the coarse approach (converges faster, like
    # PN) while the terminal fine-tracking phase aims at the real target and
    # can actually converge inside the +-1 deg cone the referee checks.
    aim_body_actual = _ned_to_body(los_actual_ned, own_psi, own_theta, own_phi)
    xa_b, ya_b, za_b = float(aim_body_actual[0]), float(aim_body_actual[1]), float(aim_body_actual[2])
    off_boresight_actual_deg = math.degrees(math.atan2(math.hypot(ya_b, za_b), xa_b))

    lead_scale = min(1.0, off_boresight_actual_deg / cfg.fine_track_deg)
    lead_time_eff = cfg.lead_time_s * lead_scale
    aim_ned = los_actual_ned + enemy_vel_ned * lead_time_eff
    aim_body = _ned_to_body(aim_ned, own_psi, own_theta, own_phi)
    x_b, y_b, z_b = float(aim_body[0]), float(aim_body[1]), float(aim_body[2])
    lateral_mag = math.hypot(y_b, z_b)
    # atan2(0.0, -0.0) is +180 deg (IEEE-754 signed-zero semantics), not 0 --
    # guard the "target exactly on the nose" case explicitly so a dead-ahead
    # target never reads as a spurious full-deflection roll error.
    roll_error_deg = 0.0 if lateral_mag < 1e-6 else math.degrees(math.atan2(y_b, -z_b))
    off_boresight_deg = math.degrees(math.atan2(lateral_mag, x_b))

    # Closest-point-of-approach prediction (straight-line extrapolation of
    # current relative velocity), used by the merge-break rule: a plain
    # range/closure "time to impact" only sees danger once already almost
    # colliding on a near-head-on pass (a real B4 self-play trace had
    # closure ~ 380-400 m/s and TTI already under 3s by 1200m range, too
    # late for any maneuver to open 15m of separation -- see
    # docs/bfm-v0-progress.md). CPA time/miss-distance is scale-invariant in
    # range and gives a multi-second warning regardless of how far out the
    # merge started.
    rel_speed_sq = float(np.dot(rel_vel_ned, rel_vel_ned))
    if rel_speed_sq > 1e-6:
        time_to_cpa_s = float(-np.dot(los_actual_ned, rel_vel_ned) / rel_speed_sq)
        miss_vec_ned = los_actual_ned + rel_vel_ned * time_to_cpa_s
        predicted_miss_m = float(np.linalg.norm(miss_vec_ned))
    else:
        time_to_cpa_s = -1.0
        miss_vec_ned = los_actual_ned
        predicted_miss_m = range_m

    # Signed horizontal side of the predicted CPA position, projected onto
    # "my right" from *yaw only* (own_psi), deliberately ignoring roll/pitch.
    # Used only by the merge-break rule (B4 self-play, verifier finding F2):
    # an earlier version decided break direction from the target's body-frame
    # clock position (full attitude, via _ned_to_body), which is exactly the
    # quantity that degenerated in a real near-head-on encounter -- both
    # aircraft happened to already be banked ~20-40 deg the *same* absolute
    # amount (each independently mid-turn from its own pursuit law) despite
    # reciprocal headings ~180 deg apart, so both computed the same clock
    # sign and broke the same absolute rotational sense (both "clockwise
    # from above"), which converged them (predicted miss shrank from 47.7 m
    # to 6.6 m while both held full opposite-of-apparent deflection).
    # Yaw-only "right" removes the roll dependence that caused the
    # coincidence: for two aircraft on reciprocal headings (psi_b ~= psi_a +
    # 180), right_hat_ned is negated between them and miss_vec_ned (the
    # relative-position vector) is also exactly negated between the two
    # aircraft's own frames, so the signed projection below is provably
    # identical in magnitude *and sign* for both -- meaning "enemy predicted
    # on my right" is reported symmetrically, but because each aircraft's
    # own "right" points to an opposite world direction, breaking away from
    # that side (see _BfmV0Core.act) is anti-symmetric in world frame and
    # reliably diverges instead of both breaking "the same way".
    psi_rad = math.radians(own_psi)
    right_hat_ned = np.array([-math.sin(psi_rad), math.cos(psi_rad), 0.0])
    break_side_signed = float(np.dot(miss_vec_ned[:2], right_hat_ned[:2]))

    return _Geometry(
        los_actual_ned=los_actual_ned,
        range_m=range_m,
        closure_mps=closure_mps,
        roll_error_deg=roll_error_deg,
        off_boresight_deg=off_boresight_deg,
        off_boresight_actual_deg=off_boresight_actual_deg,
        time_to_cpa_s=time_to_cpa_s,
        predicted_miss_m=predicted_miss_m,
        break_side_signed=break_side_signed,
    )


def _throttle_for_range(range_m: float, closure_mps: float, cfg: BfmV0Config) -> float:
    """Station-keep around ``standoff_m`` (see BfmV0Config field docs for
    why this replaced a plain "full throttle unless closing too fast"
    law)."""
    range_error_m = range_m - cfg.standoff_m
    desired_closure_mps = float(np.clip(range_error_m / cfg.station_tau_s, -cfg.max_closure_mps, cfg.max_closure_mps))
    closure_err = desired_closure_mps - closure_mps
    throttle = float(np.clip(cfg.station_base_throttle + cfg.station_kp * closure_err, 0.0, 1.0))

    if closure_mps > 0.0:
        denom = max(range_m - cfg.standoff_m, 1.0)
        a_required = (closure_mps ** 2) / (2.0 * denom)
        if a_required > cfg.safe_decel_mps2:
            throttle = min(throttle, float(np.clip(1.0 - a_required / cfg.safe_decel_mps2, 0.0, 1.0)))

    if range_m < cfg.lag_range_m:
        throttle = 0.0
    return throttle


class _BfmV0Core(Agent):
    """Unsafeguarded roll-and-pull pursuit law. See module docstring."""

    def __init__(self, cfg: Optional[BfmV0Config] = None) -> None:
        self.cfg = cfg or BfmV0Config()

    def reset(self, side: int, init: InitInfo) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        own_p_radps = float(obs[9])
        own_alt_m = float(obs[2]) * geo.FT2M
        own_phi_deg = float(obs[3])
        own_nz = float(obs[14])

        g = compute_geometry(obs, cfg)

        # Merge-break: see BfmV0Config.merge_break_warning_s docstring. Fires
        # before any of the normal pursuit-law gains, and returns
        # immediately -- this is a distinct maneuver, not a scaled-down
        # version of the pursuit law.
        if 0.0 < g.time_to_cpa_s < cfg.merge_break_warning_s and g.predicted_miss_m < cfg.merge_break_safety_radius_m:
            # Break away from the predicted CPA position, using a *yaw-only*
            # (own_psi) notion of "my right" -- see compute_geometry's
            # break_side_signed docstring. Two earlier versions both failed
            # on the same real B4 self-play encounter (round-seed 4,
            # verifier finding F2, near-head-on with both aircraft
            # independently mid-turn at nearly identical bank angles
            # despite reciprocal headings): (1) deciding break direction
            # from the target's full-attitude body-frame clock position
            # degenerated because the coincidentally-matched roll angles
            # made both aircraft compute the same clock sign and both broke
            # the same absolute rotational sense (predicted miss shrank
            # 47.7m -> 6.6m); (2) a fixed "always roll right" convention
            # produced the *identical* command in this case (both were
            # already rolling right) and so made no difference at all.
            # Yaw-only removes the roll dependence: break_side_signed is
            # provably identical in sign for two reciprocal-heading aircraft
            # (each one's own frame is mirrored), so breaking away from that
            # side is anti-symmetric in world frame and reliably diverges.
            break_aileron = -AILERON_ROLL_SIGN * (1.0 if g.break_side_signed >= 0.0 else -1.0)
            # A pull is always a climb-equivalent (never a ground-ward push),
            # so it stays at full authority regardless of alt_no_dive_m.
            break_elevator = ELEVATOR_PULL_SIGN * 1.0
            return np.array([break_aileron, break_elevator, 0.0, 0.0], dtype=np.float64)

        # Gate fine/coarse mode and the G-target schedule on the *actual*
        # (non-lead) boresight, not the lead-point one used for roll_error_deg
        # steering below -- see compute_geometry's off_boresight_actual_deg
        # comment (F3 finding): gating on the lead-biased angle let bfm
        # believe it was "fine" and ease off the pull ~3-4 deg before the
        # referee's actual TA had converged, which is why the kill cone
        # (+-1 deg) was almost never reached even while "in fine mode".
        fine = g.off_boresight_actual_deg < cfg.fine_track_deg
        # Blend continuously between the fine (gentle, precision-hold) and
        # coarse (fast-converging) gains across the fine_track_deg boundary
        # -- a hard switch there produced a sustained ~8-9 s limit-cycle
        # oscillation in ta_a_deg (repeatedly flipping between two very
        # different gains every time off_boresight crossed 3 deg; see
        # docs/bfm-v0-progress.md). ``blend`` is 0 right on the nose and 1
        # at/beyond fine_track_deg.
        blend = min(1.0, g.off_boresight_actual_deg / cfg.fine_track_deg)
        roll_kp = cfg.roll_kp_fine + blend * (cfg.roll_kp - cfg.roll_kp_fine)
        roll_kd = cfg.roll_kd_fine + blend * (cfg.roll_kd - cfg.roll_kd_fine)

        roll_error_deg = g.roll_error_deg
        target_g = (
            cfg.g_target_fine_min
            + (g.off_boresight_actual_deg / cfg.fine_track_deg) * (cfg.g_target_fine_max - cfg.g_target_fine_min)
            if fine
            else cfg.g_target_fine_max
            + min(1.0, (g.off_boresight_actual_deg - cfg.fine_track_deg) / (cfg.elev_full_deg - cfg.fine_track_deg))
            * (cfg.g_target_max - cfg.g_target_fine_max)
        )

        if g.range_m < cfg.lag_range_m:
            lag_scale = max(0.2, g.range_m / cfg.lag_range_m)
            roll_error_deg *= lag_scale
            target_g *= lag_scale

        aileron = AILERON_ROLL_SIGN * roll_kp * roll_error_deg - roll_kd * own_p_radps
        aileron = float(np.clip(aileron, -1.0, 1.0))

        # "Roll-and-pull" only produces the intended nose motion once the
        # roll has zeroed roll_error_deg (target lined up "up" the canopy) --
        # a pull commanded while roll_error_deg is still large drives the
        # nose across the target's line instead of onto it, and integrated
        # over a large ongoing bank change this shows up as a world-frame
        # porpoise/dive (own_phi sweeping through 100-130 deg while nz stays
        # pinned around -4: B3 crash investigation, docs/bfm-v0-progress.md
        # -- that swoop happened at off_boresight ~40 deg, i.e. coarse mode).
        # Gate the coarse-mode G target by how aligned the roll already is,
        # so a big re-roll coasts on roll authority alone until it is close
        # to rolled-on instead of also loading G in a direction that is not
        # yet toward the target. Scoped to coarse only: inside the
        # fine-tracking cone off_boresight is already tiny (nose is on the
        # target regardless of clock position) and roll_error_deg there is a
        # near-singular clock angle -- small lateral noise makes it swing
        # +-100 deg with no real aiming consequence, so gating it there only
        # chops the gentle holding G that finishes the kill (B2 regression:
        # kills dropped from 9/10 to 1/10 when the gate applied unscoped).
        if not fine:
            roll_track_gate = max(0.0, math.cos(math.radians(roll_error_deg)))
            target_g *= roll_track_gate

        # own_nz is obs[14] in the host ICD convention: positive while
        # pulling, ~+1 in level flight (arena/sim.py icd_obs negates the
        # raw JSBSim n-pilot-z-norm before it reaches obs[14] -- see
        # directions.ELEVATOR_PULL_SIGN docstring). target_g is already a
        # plain "how many G to pull" number in that same convention, so it
        # needs no sign flip; only the P-controller error term's order
        # does, since a bigger *positive* own_nz now means "already
        # pulling enough" (less pull needed) -- the opposite polarity from
        # the old raw-nz version of this formula.
        target_nz = target_g
        elevator = float(np.clip(cfg.elev_g_kp * (own_nz - target_nz), -1.0, 1.0))

        if own_alt_m < cfg.alt_no_dive_m:
            elevator = min(elevator, 0.0)
        if own_alt_m < cfg.alt_hard_climb_m:
            # F4: force an actual minimum climb, not just "no worse" -- see
            # BfmV0Config.alt_hard_climb_m docstring. min() only *raises the
            # floor* on pull magnitude (more negative = more pull), so a
            # pursuit law that already wanted a stronger pull still wins.
            # Also roll toward wings-level (same shape as SafetyWrapper's
            # ground rule) so the forced pull's G budget arrests descent
            # instead of continuing to feed a turn. (A predictive lookahead
            # extension of this trigger was tried and reverted -- see the
            # docstring above.)
            elevator = min(elevator, ELEVATOR_PULL_SIGN * cfg.alt_hard_climb_pull)
            aileron = float(np.clip(
                -cfg.alt_hard_climb_roll_kp * own_phi_deg - cfg.alt_hard_climb_roll_kd * own_p_radps,
                -1.0, 1.0,
            ))

        throttle = _throttle_for_range(g.range_m, g.closure_mps, cfg)

        return np.array([aileron, elevator, 0.0, throttle], dtype=np.float64)


class BfmV0Agent(Agent):
    """Roll-and-pull pursuit law + range management, with SafetyWrapper
    applied by default (docs/bfm-v0-spec.md §1b: "内建 SafetyWrapper")."""

    def __init__(self, cfg: Optional[BfmV0Config] = None, safety_cfg: Optional[SafetyConfig] = None) -> None:
        self._core = _BfmV0Core(cfg)
        self._wrapper = SafetyWrapper(self._core, safety_cfg or SafetyConfig())

    def reset(self, side: int, init: InitInfo) -> None:
        self._wrapper.reset(side, init)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._wrapper.act(obs)

    @property
    def stats(self) -> Dict[str, int]:
        return self._wrapper.stats
