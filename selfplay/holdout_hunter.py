"""hunter: held-out scripted opponent for EVALUATION ONLY (never in a training pool, not registered
in any opponent list).

Purpose: measure whether what a learner picked up against the training-pool script transfers to a
different scripted opponent that is also a competent fighter. Written clean-room from the 26-value ICD
obs and the arena rules only, as an energy-managing state machine:

* throttle is governed, not fixed: a calibrated-airspeed band around a per-seed v_target (afterburner
  only when below the band, climbing steeper than 25 deg, extending or recovering; idle when fast or
  over-closing); a closing-speed governor lets it run up to v_target + v_dash on a distant target,
* pursuit by range and geometry: LAG beyond r_far (aim point behind the target, shrinking as we get
  onto its tail), PURE in between (velocity vector on the target plus line-of-sight-rate feed-forward),
  TRACK inside r_track or on a fast head-on pass (the NOSE is driven onto the current line of sight with
  rate feed-forward and a small predicted-LOS lead, OU aim noise, range-keeping throttle), YOYO (lift
  vector raised out of plane, throttle back) when closing too fast in the enemy's rear quarter,
* defence: DEFEND = max-G break toward the attacker; while his velocity is within snap_deg of the line
  to us inside 950 m, the lift vector is rolled out of plane by +-jink_deg (pull kept on through the
  roll, sides switched at random intervals); EXTEND = unload, beam away and accelerate when threatened
  while slow and still outside extend_min_d,
* RECOVER (own ground-collision prediction: roll time + pull-out arc at the G the airspeed allows) and
  AVOID (closest-point-of-approach collision avoidance) override everything.

Steering law: every mode asks for a lift-acceleration vector (turn acceleration minus gravity, capped so
the resulting turn keeps its direction); the jet is banked to put it on the lift axis and the load
factor goes through the FCS as a pull command with a slew limit and a predictive G limiter (< 9 G).

Strength parameters (reaction delay of the mode logic, max G, aim noise, ranges, speeds, jink timing,
floor, ...) are drawn per seed in ``__init__``; ``reset`` re-seeds the noise stream, so one seed gives
the same command sequence every time. Per-tick path is plain ``math`` (no torch).

Entry point: ``build_hunter(seed) -> Agent``.
"""
from __future__ import annotations

import dataclasses
import math
from collections import deque
from typing import Optional, Tuple

import numpy as np

from arena.agents.base import Agent, InitInfo
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN

Vec = Tuple[float, float, float]

FT = 0.3048
G0 = 9.80665
EARTH_R = 6378137.0
DT = 1.0 / 60.0

# modes
RECOVER, AVOID, DEFEND, EXTEND, LAG, PURE, TRACK, YOYO = (
    "recover", "avoid", "defend", "extend", "lag", "pure", "track", "yoyo")


# ------------------------------------------------------------------ small vector helpers (own)
def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _add(a: Vec, b: Vec, k: float = 1.0) -> Vec:
    return (a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2])


def _scale(a: Vec, k: float) -> Vec:
    return (a[0] * k, a[1] * k, a[2] * k)


def _norm(a: Vec) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit(a: Vec, fallback: Vec = (1.0, 0.0, 0.0)) -> Vec:
    n = _norm(a)
    return fallback if n < 1e-9 else (a[0] / n, a[1] / n, a[2] / n)


def _perp(a: Vec, axis_unit: Vec) -> Vec:
    """Component of a perpendicular to a unit axis."""
    return _add(a, axis_unit, -_dot(a, axis_unit))


def _ang(a: Vec, b: Vec) -> float:
    """Angle between two vectors, rad."""
    na, nb = _norm(a), _norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = _dot(a, b) / (na * nb)
    return math.acos(-1.0 if c < -1.0 else 1.0 if c > 1.0 else c)


def _rotate(v: Vec, axis_unit: Vec, angle: float) -> Vec:
    """Rodrigues rotation of v about a unit axis."""
    c, s = math.cos(angle), math.sin(angle)
    kxv = _cross(axis_unit, v)
    kdv = _dot(axis_unit, v)
    return (v[0] * c + kxv[0] * s + axis_unit[0] * kdv * (1 - c),
            v[1] * c + kxv[1] * s + axis_unit[1] * kdv * (1 - c),
            v[2] * c + kxv[2] * s + axis_unit[2] * kdv * (1 - c))


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _body_axes(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Tuple[Vec, Vec, Vec]:
    """Body x (nose), y (right wing), z (floor) unit vectors in NED, 3-2-1 Euler angles."""
    ph, th, ps = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cf, sf, ct, st, cp, sp = math.cos(ph), math.sin(ph), math.cos(th), math.sin(th), math.cos(ps), math.sin(ps)
    x = (ct * cp, ct * sp, -st)
    y = (sf * st * cp - cf * sp, sf * st * sp + cf * cp, sf * ct)
    z = (cf * st * cp + sf * sp, cf * st * sp - sf * cp, cf * ct)
    return x, y, z


UP: Vec = (0.0, 0.0, -1.0)
GRAV: Vec = (0.0, 0.0, G0)


# ------------------------------------------------------------------ parameters
@dataclasses.dataclass
class HunterParams:
    delay_ticks: int = 8            # reaction delay of the mode logic (60 Hz ticks)
    n_max: float = 7.5              # commanded load-factor ceiling (FCS gives ~6.5-7 at most here)
    g_soft: float = 7.8             # above this measured/predicted G the pull is backed off (9 G rule)
    pull_slew: float = 3.0          # max pull-command change per second
    n_slow: float = 3.0             # load-factor cap when far below the energy band
    slice_bias: float = 0.25        # nose-low bias of a slow pursuit turn
    extend_min_d: float = 1100.0    # threatened + slow extends only beyond this range
    vert_lim_deg: float = 25.0      # max lift-vector elevation when slow and climbing
    v_vert_margin: float = 25.0     # 'slow' = below v_target - this
    track_enter_deg: float = 22.0   # ATA to enter nose tracking inside r_track
    track_exit_deg: float = 30.0
    headon_deg: float = 45.0        # ATA to enter nose tracking on a fast-closing pass
    aim_sigma_deg: float = 0.25     # aim noise (OU process) on the tracking line of sight
    aim_tau_s: float = 1.0
    lead_s: float = 0.05            # TRACK aims at the line of sight predicted this far ahead (s)
    k_track: float = 3.0            # 1/s, nose-error gain in TRACK
    k_vel: float = 1.6              # 1/s, velocity-vector error gain in LAG/PURE/YOYO/EXTEND
    v_target: float = 238.0         # m/s CAS, centre of the energy band
    ab_margin: float = 50.0         # m/s CAS below v_target where the afterburner comes in
    thr_mil: float = 0.9            # military-power throttle inside the band
    v_dash: float = 60.0            # m/s CAS above v_target allowed while closing on a distant target
    v_extend: float = 150.0         # m/s CAS, below this a threatened hunter extends first
    r_far: float = 2800.0           # m, LAG beyond this
    r_track: float = 1300.0         # m, TRACK inside this (and ATA small)
    lag_dist: float = 650.0         # m behind the target for LAG
    yoyo_deg: float = 30.0
    decel: float = 7.0              # m/s^2 assumed when deciding whether closure is excessive
    threat_deg: float = 11.0        # enemy velocity within this of the line to us -> threatened
    shoot_back_deg: float = 15.0    # our ATA below this when threatened: keep shooting instead of jinking
    cpa_t: float = 2.4              # s, collision avoidance looks this far ahead
    jink_lo_s: float = 1.2
    jink_hi_s: float = 2.2
    jink_deg: float = 65.0          # out-of-plane rotation of the break-turn lift vector
    snap_deg: float = 4.0           # his velocity this close to the line to us (and < 950 m): jink out of plane
    jink_rate_dps: float = 70.0     # sweep rate of that rotation (pull stays on while sweeping)
    floor_m: float = 190.0          # ground recovery floor (crash is 50 m)
    roll_k: float = 1.1             # aileron per rad of bank error
    roll_damp: float = 0.12         # aileron per rad/s of roll rate


def draw_params(seed: int) -> HunterParams:
    r = np.random.default_rng([int(seed) & 0xFFFFFFFFFFFF, 0x48554E54, 1])
    u = lambda lo, hi: float(r.uniform(lo, hi))  # noqa: E731
    jlo = u(1.0, 1.6)
    return HunterParams(
        delay_ticks=int(r.integers(4, 16)),
        n_max=u(6.5, 7.8),
        aim_sigma_deg=u(0.08, 0.40),
        aim_tau_s=u(0.6, 1.8),
        lead_s=u(0.0, 0.08),
        k_track=u(2.3, 3.8),
        k_vel=u(1.2, 2.0),
        v_target=u(228.0, 248.0),
        v_dash=u(25.0, 45.0),
        ab_margin=u(40.0, 60.0),
        thr_mil=u(0.86, 0.94),
        v_extend=u(140.0, 158.0),
        r_far=u(2400.0, 3200.0),
        r_track=u(1100.0, 1500.0),
        lag_dist=u(400.0, 900.0),
        yoyo_deg=u(20.0, 40.0),
        decel=u(5.0, 9.0),
        threat_deg=u(9.0, 16.0),
        shoot_back_deg=u(10.0, 20.0),
        jink_lo_s=jlo,
        jink_hi_s=jlo + u(0.6, 1.4),
        jink_deg=u(45.0, 80.0),
        jink_rate_dps=u(80.0, 140.0),
        snap_deg=u(2.5, 6.0),
        floor_m=u(170.0, 230.0),
    )


# ------------------------------------------------------------------ agent
class HunterAgent(Agent):
    def __init__(self, seed: Optional[int] = None, **overrides) -> None:
        self.seed = 0 if seed is None else int(seed)
        self.p = draw_params(self.seed)
        for k, v in overrides.items():
            if not hasattr(self.p, k):
                raise ValueError(f"unknown hunter parameter {k!r}")
            setattr(self.p, k, type(getattr(self.p, k))(v))
        self._reset_state()

    # -------------------------------------------------------------- lifecycle
    def _reset_state(self) -> None:
        self._rng = np.random.default_rng([self.seed & 0xFFFFFFFFFFFF, 0x48554E54, 2])
        self.mode = PURE
        self._t = 0.0
        self._t_mode = 0.0
        self._buf = deque(maxlen=max(int(self.p.delay_ticks), 0) + 1)
        self._prev_evel: Optional[Vec] = None
        self._eacc: Vec = (0.0, 0.0, 0.0)
        self._noise = [0.0, 0.0]
        self._pull_prev = 0.0
        self._g_prev: Optional[float] = None
        self._thr = 1.0
        self._ab_ok = True
        self._vc = 200.0
        self._gamma = 0.0
        self._jink_sign = 1.0 if self._rng.random() < 0.5 else -1.0
        self._jink_left = float(self._rng.uniform(self.p.jink_lo_s, self.p.jink_hi_s))
        self._jphase = 0.0
        self._jink_on = False
        self._jink_hold = 0.0

    def reset(self, side: int, init: InitInfo) -> None:
        self._reset_state()

    def _set_mode(self, m: str) -> None:
        if m != self.mode:
            self.mode = m
            self._t_mode = 0.0

    # -------------------------------------------------------------- main
    def act(self, obs: np.ndarray) -> np.ndarray:
        P = self.p
        o = [float(x) for x in obs]
        alt = o[2] * FT
        roll, pitch, yaw = o[3], o[4], o[5]
        vel: Vec = (o[6] * FT, o[7] * FT, o[8] * FT)
        prate = o[9]
        vc = o[12] * FT
        gm = o[14]
        lat0 = math.radians(o[0])
        rel: Vec = ((math.radians(o[20]) - lat0) * EARTH_R,
                    (math.radians(o[21]) - math.radians(o[1])) * EARTH_R * math.cos(lat0),
                    -(o[22] * FT - alt))
        evel: Vec = (o[23] * FT, o[24] * FT, o[25] * FT)
        d = max(_norm(rel), 1e-3)
        xb, yb, zb = _body_axes(roll, pitch, yaw)
        V = max(_norm(vel), 1.0)
        vhat = _scale(vel, 1.0 / V)
        vrel = _add(evel, vel, -1.0)
        closure = -_dot(rel, vrel) / d
        ata = math.degrees(_ang(xb, rel))
        threat = math.degrees(_ang(evel, _scale(rel, -1.0)))

        if self._prev_evel is not None:
            a_raw = _scale(_add(evel, self._prev_evel, -1.0), 1.0 / DT)
            self._eacc = _add(self._eacc, _add(a_raw, self._eacc, -1.0), DT / 0.3)
        self._prev_evel = evel
        self._buf.append((threat, d, ata, closure))
        pth, pd, pata, pclos = self._buf[0]  # perceived (delayed) geometry for the mode logic

        gamma = math.asin(_clip(-vel[2] / V, -1.0, 1.0))
        self._t += DT
        self._vc = vc
        self._gamma = gamma
        self._t_mode += DT
        self._step_noise()

        # ---------------- mode logic
        danger, margin = self._ground_danger(alt, vel, V, vc, roll, gamma)
        cpa_t, cpa_miss = self._cpa(rel, vrel)
        m = self.mode
        if m == RECOVER:
            if not danger and margin > 120.0 and gamma > math.radians(3.0) and self._t_mode > 1.0:
                m = None
        elif danger:
            m = RECOVER
        if m != RECOVER:
            collide = d < 1200.0 and 0.0 < cpa_t < P.cpa_t and cpa_miss < 120.0
            if m == AVOID and (self._t_mode < 0.8 or (0.0 < cpa_t < P.cpa_t + 0.5 and cpa_miss < 160.0)):
                pass
            elif collide:
                m = AVOID
            else:
                m = self._tactical(m, pth, pd, pata, pclos, vc, gamma)
        self._set_mode(m)

        # ---------------- guidance -> lift vector (m/s^2, NED), load cap, throttle
        # energy governor, three regimes: afterburner well below the band (or climbing steeply),
        # military power inside the lower band, proportional back to idle above v_target
        if vc < P.v_target - P.ab_margin or gamma > math.radians(25.0):
            thr_default = 1.0
        elif vc < P.v_target:
            thr_default = P.thr_mil
        else:
            thr_default = _clip(P.thr_mil - 0.04 * (vc - P.v_target), 0.0, P.thr_mil)
        self._ab_ok = thr_default >= 1.0
        mode = self.mode
        if mode == RECOVER:
            return self._recover_cmd(vhat, yb, zb, prate, gm, vc, gamma)
        if mode == TRACK and gamma < self._gamma_min(alt) - math.radians(10.0):
            mode = PURE  # too steep for this height: fly the pursuit with the soft deck instead
        if mode == AVOID:
            # move away from where he will be at the closest approach, the cheapest way: pull along the
            # current lift axis if that already opens the miss distance, push if the escape is behind it,
            # otherwise roll toward the escape while pulling
            miss = _perp(_add(rel, vrel, max(cpa_t, 0.0)), vhat)
            lift_now = _unit(_perp((-zb[0], -zb[1], -zb[2]), vhat), _unit(_perp(UP, vhat), UP))
            esc = _scale(_unit(miss, (zb[0], zb[1], zb[2])), -1.0) if _norm(miss) > 25.0 else lift_now
            c = _dot(esc, lift_now)
            thr = max(thr_default, 0.6)
            if c > -0.2:
                return self._fly(_scale(esc, P.n_max * G0), P.n_max, thr, zb, xb, yb, prate, gm, True)
            pull = self._pull(-1.5, gm)  # escape is under the floor of the cockpit: push
            return self._out(-P.roll_damp * prate, pull, thr)
        if mode == DEFEND:
            lift_dir = self._jink_dir(rel, vhat, alt, threat)
            thr = thr_default
            return self._fly(_scale(lift_dir, P.n_max * G0), P.n_max, thr, zb, xb, yb, prate, gm, True)
        if mode == EXTEND:
            if threat < P.threat_deg + 10.0:
                away = _unit((-rel[0], -rel[1], 0.0), (vhat[0], vhat[1], 0.0))
                side = 1.0 if _dot(_cross(away, vhat), UP) < 0 else -1.0  # short way onto a beam-away line
                hdg = _rotate(away, UP, side * math.radians(45.0))
            else:  # not threatened, just slow: unload toward him and rebuild speed
                hdg = _unit((rel[0], rel[1], 0.0), (vhat[0], vhat[1], 0.0))
            gam = -math.radians(15.0) if alt > P.floor_m + 1500.0 else math.radians(3.0)
            want = _add(_scale(_unit((hdg[0], hdg[1], 0.0)), math.cos(gam)), UP, math.sin(gam))
            lift = self._cap_lift(self._vel_lift(want, vhat, V, P.k_vel, None), vhat, 3.0)
            return self._fly(lift, 3.0, 1.0, zb, xb, yb, prate, gm)
        if mode == TRACK:
            lift, thr, n_cap = self._track(rel, vrel, d, closure, vhat, V, xb, vc, thr_default)
            return self._fly(self._cap_lift(lift, vhat, n_cap), n_cap, thr, zb, xb, yb, prate, gm)
        # velocity-vector modes: closing-speed governor on top of the energy band
        vc_des = _clip(0.06 * (d - 900.0), 0.0, 150.0) if ata < 60.0 else 0.0
        thr_close = _clip(0.8 + 0.03 * (vc_des - closure), 0.0, 1.0 if vc_des - closure > 40.0 else P.thr_mil)
        thr_chase = max(thr_default, thr_close)
        if vc > P.v_target + P.v_dash:
            thr_chase = min(thr_chase, 0.5)
        if mode == LAG:
            ev = _unit(evel, _unit(rel))
            aa = 180.0 - threat  # angle off the enemy tail
            aim = _add(rel, ev, -P.lag_dist * _clip((aa - 10.0) / 50.0, 0.0, 1.0))
            want = _unit(aim)
            ff = None
            thr = thr_chase
        elif mode == YOYO:
            los = _unit(rel)
            want = _unit(_add(los, _unit(_perp(UP, los), UP), math.tan(math.radians(P.yoyo_deg))))
            ff = None
            thr = min(thr_default, 0.25)
        else:  # PURE
            want = _unit(rel)
            ff = _scale(_cross(rel, vrel), 1.0 / (d * d))
            thr = thr_chase
        n_cap = self._n_energy(vc)
        if mode == PURE and n_cap < P.n_max and alt > P.floor_m + 1500.0 and ata > 30.0:
            # slow and far off the nose: slice the turn nose-low to trade height for speed
            want = _unit(_add(want, UP, -P.slice_bias))
        want = self._soft_deck(want, alt)
        lift = self._cap_lift(self._vel_lift(want, vhat, V, P.k_vel, ff), vhat, n_cap)
        return self._fly(lift, n_cap, thr, zb, xb, yb, prate, gm)

    @staticmethod
    def _cap_lift(lift: Vec, vhat: Vec, n_cap: float) -> Vec:
        """Limit the lift to n_cap g while keeping the *resulting* turn acceleration (lift + gravity)
        on the requested direction, so a saturated horizontal turn stays horizontal."""
        lim = n_cap * G0
        if _norm(lift) <= lim:
            return lift
        gp = _perp(GRAV, vhat)
        acc = _add(lift, gp)
        if _norm(acc) < 1e-6:
            return _scale(_unit(lift), lim)
        ah = _unit(acc)
        b = _dot(ah, gp)
        disc = b * b - _dot(gp, gp) + lim * lim
        if disc < 0.0:
            return _scale(_unit(lift), lim)
        s = b + math.sqrt(disc)
        return _add(_scale(ah, s), gp, -1.0)

    def _n_energy(self, vc: float) -> float:
        """Load-factor cap that stops the turn bleeding the aircraft below its energy band."""
        P = self.p
        lo, hi = P.v_target - 80.0, P.v_target - 35.0
        w = _clip((vc - lo) / (hi - lo), 0.0, 1.0)
        return P.n_slow + (P.n_max - P.n_slow) * w

    # -------------------------------------------------------------- tactical state machine
    def _tactical(self, m, pth, pd, pata, pclos, vc, gamma):
        P = self.p
        reach = 1000.0 + 1.5 * max(pclos, 0.0)  # gun range plus ~1.5 s of closure
        # threatened = his velocity points at us inside reach while our own nose is not on him
        # (nose-to-nose inside reach we shoot back instead of jinking)
        threatened = pth < P.threat_deg and pd < reach and pata > P.shoot_back_deg
        if m in (DEFEND, EXTEND):
            still = pth < P.threat_deg + 8.0 and pd < reach + 300.0 and pata > P.shoot_back_deg - 5.0
            if still or self._t_mode < 1.5:
                if m == EXTEND and (vc > P.v_extend + 25.0 or self._t_mode > 8.0 or pd < 900.0):
                    return DEFEND if still else PURE
                return m
        elif threatened:
            return EXTEND if (vc < P.v_extend and pd > P.extend_min_d) else DEFEND
        if m == YOYO:
            done = (pata < 15.0 or pclos < 0.5 * self._closure_allow(pd) or self._t_mode > 6.0 or pd > 2500.0
                    or 180.0 - pth > 90.0)
            if not done:
                return YOYO
        if m in (RECOVER, AVOID, DEFEND, EXTEND, YOYO, None):
            m = PURE
        if pd > P.r_far:
            nxt = LAG
        elif m == TRACK and pata < P.track_exit_deg and pd < P.r_track + 300.0:
            nxt = TRACK
        elif pd < P.r_track and pata < P.track_enter_deg:
            nxt = TRACK
        elif pd < P.r_track + 800.0 and pata < P.headon_deg and pclos > 150.0:
            nxt = TRACK  # head-on pass: bring the nose on for the snap shot
        elif m == TRACK and pd < P.r_track + 800.0 and pata < P.headon_deg + 5.0 and pclos > 120.0:
            nxt = TRACK
        else:
            nxt = PURE
        # overshoot risk only exists in the enemy's rear quarter (angle off its tail < 70 deg);
        # a head-on pass closes fast by nature and must not be "yo-yoed"
        if (nxt in (PURE, TRACK) and pd < 2500.0 and pclos > self._closure_allow(pd) and pata > 25.0
                and 180.0 - pth < 70.0):
            nxt = YOYO
        if nxt != m and self._t_mode < 0.3 and m in (LAG, PURE, TRACK):
            return m
        return nxt

    def _closure_allow(self, d: float) -> float:
        return math.sqrt(2.0 * self.p.decel * max(d - 450.0, 0.0)) + 20.0

    # -------------------------------------------------------------- pieces
    def _step_noise(self) -> None:
        tau, sig = self.p.aim_tau_s, math.radians(self.p.aim_sigma_deg)
        k = math.sqrt(2.0 * DT / tau) * sig
        for i in range(2):
            self._noise[i] += -self._noise[i] * DT / tau + k * float(self._rng.standard_normal())

    def _ground_danger(self, alt, vel, V, vc, roll, gamma):
        P = self.p
        n_av = self._n_avail(vc)
        loss = 0.0
        if gamma < 0.0:
            t_roll = abs(roll) / 80.0 + 0.6
            radius = V * V / (G0 * max(n_av - 1.0, 0.5))
            loss = vel[2] * t_roll + 1.15 * radius * (1.0 - math.cos(gamma))
        margin = alt - loss - P.floor_m
        return (margin < 0.0 or alt < P.floor_m), margin

    @staticmethod
    def _cpa(rel, vrel):
        vv = _dot(vrel, vrel)
        if vv < 1e-6:
            return -1.0, _norm(rel)
        t = -_dot(rel, vrel) / vv
        return t, _norm(_add(rel, vrel, t))

    def _soft_deck(self, want: Vec, alt: float) -> Vec:
        gmin = self._gamma_min(alt)
        g = math.asin(_clip(-want[2], -1.0, 1.0))
        if g >= gmin:
            return want
        h = _unit((want[0], want[1], 0.0))
        return _add(_scale(h, math.cos(gmin)), UP, math.sin(gmin))

    @staticmethod
    def _vel_lift(want: Vec, vhat: Vec, V: float, k: float, ff: Optional[Vec]) -> Vec:
        """Lift acceleration that rotates the velocity vector toward ``want`` (plus optional rate ff)."""
        axis = _cross(vhat, want)
        ang = _ang(vhat, want)
        omega = _scale(_unit(axis, _unit(_perp(UP, vhat), UP)), k * ang) if ang > 1e-6 else (0.0, 0.0, 0.0)
        if ff is not None:
            omega = _add(omega, ff)
        acc = _scale(_cross(omega, vhat), V)
        return _add(acc, _perp(GRAV, vhat), -1.0)

    def _track(self, rel, vrel, d, closure, vhat, V, xb, vc, thr_default):
        P = self.p
        tau = P.lead_s
        r_pred = _add(_add(rel, vrel, tau), self._eacc, 0.5 * tau * tau)
        v_pred = _add(vrel, self._eacc, tau)
        los = _unit(r_pred)
        e1 = _unit(_cross(los, UP), _unit(_cross(los, (1.0, 0.0, 0.0))))
        e2 = _cross(los, e1)
        aim = _unit(_add(_add(los, e1, self._noise[0]), e2, self._noise[1]))
        dp = max(_norm(r_pred), 1.0)
        omega_ff = _scale(_cross(r_pred, v_pred), 1.0 / (dp * dp))
        err_axis = _cross(xb, aim)
        err = _ang(xb, aim)
        omega = _add(omega_ff, _unit(err_axis, (0.0, 0.0, 0.0)), min(P.k_track * err, 0.35))
        acc = _scale(_cross(omega, vhat), V)
        lift = _add(acc, _perp(GRAV, vhat), -1.0)
        # range keeping inside the gun band: desired closure falls to zero at ~520 m
        vc_des = _clip(0.25 * (d - 520.0), -30.0, 90.0)
        thr_range = _clip(0.6 + 0.04 * (vc_des - closure), 0.0, 1.0)
        # nose well off: turn rate first (fly the corner band); nearly on: range keeping
        w = _clip((math.degrees(err) - 2.0) / 4.0, 0.0, 1.0)
        thr = (1.0 - w) * min(thr_range, 1.0 if self._ab_ok else P.thr_mil) + w * thr_default
        if d < 900.0 and closure > vc_des + 15.0:
            thr = min(thr, thr_range)  # closing too fast on a slower target: range first
        if vc < P.v_target - 20.0 and not (d < 700.0 and closure > vc_des + 25.0):
            thr = max(thr, 1.0 if vc < P.v_target - P.ab_margin else P.thr_mil)
        if d < 350.0 and closure > 20.0:
            thr = 0.0
        # far off the nose and slow: do not bleed the jet dry chasing the angle
        w_e = _clip((math.degrees(err) - 4.0) / 6.0, 0.0, 1.0)
        n_cap = P.n_max + (self._n_energy(vc) - P.n_max) * w_e
        return lift, thr, n_cap

    def _jink_dir(self, rel, vhat, alt, threat) -> Vec:
        """Defensive lift direction: the break-turn direction (toward the attacker, perpendicular to our
        velocity) swept out of plane between +-jink_deg at a finite rate, holding each side for a
        random time. The pull stays on through the sweep, so the plane of motion keeps changing."""
        P = self.p
        a = math.radians(P.jink_deg)
        # out-of-plane only while his nose is on us inside gun range; otherwise an in-plane break
        on_us = threat < P.snap_deg and _norm(rel) < 950.0
        if on_us and not self._jink_on:
            self._jink_sign = 1.0 if self._rng.random() < 0.5 else -1.0
            self._jink_left = float(self._rng.uniform(P.jink_lo_s, P.jink_hi_s))
        if on_us:
            self._jink_hold = P.jink_hi_s
        else:
            self._jink_hold -= DT
        self._jink_on = self._jink_hold > 0.0
        target = self._jink_sign * a if self._jink_on else 0.0
        step = math.radians(P.jink_rate_dps) * DT
        if abs(target - self._jphase) <= step:
            self._jphase = target
            if self._jink_on:
                self._jink_left -= DT
                if self._jink_left <= 0.0:
                    self._jink_sign = -self._jink_sign
                    self._jink_left = float(self._rng.uniform(P.jink_lo_s, P.jink_hi_s))
        else:
            self._jphase += step if target > self._jphase else -step
        rp = _perp(rel, vhat)
        up_p = _unit(_perp(UP, vhat), UP)
        base = _unit(rp) if _norm(rp) > 0.15 * _norm(rel) else up_p
        c1 = _rotate(base, vhat, self._jphase)
        gamma = math.asin(_clip(-vhat[2], -1.0, 1.0))
        if alt < P.floor_m + 1200.0 or gamma < self._gamma_min(alt):
            if c1[2] > -0.3:   # not upward enough: lean the lift vector toward the sky
                c1 = _unit(_add(c1, up_p, 1.0))
        return _unit(c1)

    def _gamma_min(self, alt: float) -> float:
        """Steepest flight-path angle tolerated at this height (rad, negative = dive)."""
        fast = max(1.0, (self._vc / 230.0) ** 2)  # the pull-out arc grows with V^2
        return -math.radians(_clip((alt - self.p.floor_m - 300.0) / (25.0 * fast), 0.0, 70.0))

    def _n_avail(self, vc: float) -> float:
        P = self.p
        return min(P.n_max, P.g_soft - 0.5, max(2.5, 4.6 * (vc / 175.0) ** 2))

    def _recover_cmd(self, vhat, yb, zb, prate, gm, vc, gamma) -> np.ndarray:
        """Roll the lift vector to the sky the short way, then pull what the airspeed allows."""
        P = self.p
        up_p = _unit(_perp(UP, vhat), (-zb[0], -zb[1], -zb[2]))
        err = math.atan2(_dot(up_p, yb), -_dot(up_p, zb))
        ail = _clip(P.roll_k * 1.3 * err - P.roll_damp * prate, -1.0, 1.0)
        n_av = self._n_avail(vc)
        ae = abs(err)
        if ae < math.radians(45.0):
            n_cmd = n_av
        elif ae < math.radians(90.0):
            n_cmd = max(1.0, n_av * math.cos(ae))
        else:
            n_cmd = 0.3
        pull = self._pull(n_cmd, gm, wings_level=ae < math.radians(30.0))
        thr = 0.0 if (gamma < -math.radians(10.0) and vc > 190.0) else 1.0
        return self._out(ail, pull, thr)

    def _out(self, ail: float, pull: float, thr: float) -> np.ndarray:
        """Final command; the throttle intent is low-passed (tau 0.4 s) so the governors cannot chatter."""
        self._thr = self._thr + (_clip(thr, 0.0, 1.0) - self._thr) * (DT / 0.4)
        return np.array([AILERON_ROLL_SIGN * _clip(ail, -1.0, 1.0), ELEVATOR_PULL_SIGN * pull, 0.0,
                         _clip(self._thr, 0.0, 1.0)],
                        dtype=np.float64)

    def _pull(self, n_cmd: float, gm: float, wings_level: bool = False) -> float:
        """Load-factor command -> pull (FCS is close to a G command above ~220 m/s CAS). Slew-limited,
        with a predictive G limiter: abrupt stick reversals spike the pilot-station G past 9."""
        P = self.p
        ff = (n_cmd - 1.0) / 5.8 if n_cmd >= 1.0 else (n_cmd - 1.0) / 4.0
        pull = _clip(ff + 0.05 * (n_cmd - gm), -0.5, 1.0)
        gdot = (gm - self._g_prev) / DT if self._g_prev is not None else 0.0
        self._g_prev = gm
        g_pred = gm + 0.25 * gdot
        prev = self._pull_prev
        if g_pred > P.g_soft or gm > P.g_soft:
            pull = min(pull, prev - 0.04)
        pull = _clip(pull, prev - P.pull_slew * DT, prev + P.pull_slew * DT)
        if gm > 8.5:  # last line before the 9 G rule: cut faster than the slew limit
            pull = min(pull, prev - 0.1)
        # at high dynamic pressure a rolling pull spikes the pilot-station G: less stick when fast
        # (not while recovering wings-level from a dive: there the G limiter alone must do, or the
        # recovery arc is far longer than the ground-danger prediction assumes)
        if not wings_level:
            pull = _clip(pull, -0.5, _clip(1.0 - (self._vc - 250.0) / 110.0, 0.5, 1.0))
        self._pull_prev = pull
        return pull

    def _fly(self, lift: Vec, n_cap: float, thr: float, zb: Vec, xb: Vec, yb: Vec, prate: float, gm: float,
             pull_through: bool = False):
        P = self.p
        n = _norm(lift) / G0
        ldir = _unit(lift, (-zb[0], -zb[1], -zb[2]))
        # slow and already climbing: do not pull the lift vector up into the vertical (that loop ends
        # slow, nose high, with him inside); keep it within vert_lim_deg of the horizon
        if self._vc < P.v_target - P.v_vert_margin and self._gamma > math.radians(10.0) and self.mode != AVOID:
            lim = math.sin(math.radians(P.vert_lim_deg))
            if -ldir[2] > lim:
                h = _unit((ldir[0], ldir[1], 0.0), (xb[0], xb[1], 0.0))
                ldir = _add(_scale(h, math.sqrt(1.0 - lim * lim)), UP, lim)
                lift = _scale(ldir, n * G0)
        ly, lz = _dot(ldir, yb), _dot(ldir, zb)
        err_pull = math.atan2(ly, -lz)          # bank change to put ldir on the lift (-z) axis
        if n < 0.6 and abs(err_pull) > math.radians(140.0):
            err_push = math.atan2(-ly, lz)
            roll_err = err_push
            n_cmd = -n * max(math.cos(err_push), 0.0)
        elif pull_through:
            roll_err = err_pull
            ae = abs(err_pull)
            n_cmd = min(n, n_cap) * max(math.cos(err_pull), 0.6) if ae < math.radians(110.0) else 1.0
        else:
            roll_err = err_pull
            n_cmd = min(n, n_cap) * max(math.cos(err_pull), 0.0)
            if abs(err_pull) > math.radians(60.0):
                n_cmd = max(n_cmd, 1.0) if abs(err_pull) < math.radians(100.0) else min(n_cmd, 1.0)
        ail = _clip(P.roll_k * roll_err - P.roll_damp * prate, -1.0, 1.0)
        pull = self._pull(n_cmd, gm)
        return self._out(ail, pull, thr)


def build_hunter(seed: Optional[int] = None) -> Agent:
    """Factory used by selfplay/diag6/trace.py (``factory=selfplay.holdout_hunter:build_hunter``)."""
    return HunterAgent(seed)
