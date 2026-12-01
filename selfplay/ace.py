"""``ace`` -- scripted "punisher" opponent for self-play training (clean-room).

Written from first principles of basic fighter manoeuvring; it uses only the
26-value ICD obs (own full state, enemy lat/lon/alt + NED velocity, no enemy
attitude), exactly like every other scripted opponent.

Behaviour (every tick, 60 Hz):

* afterburner (throttle 1.0) except when it is behind the enemy and closing
  faster than a deceleration profile allows (gun-range closure control);
* steering = "lift-vector control": choose a direction the NOSE should point
  at, turn the angle error into a desired angular rate of the nose (plus the
  line-of-sight rate as feed-forward), convert that into the acceleration the
  lift must provide (gravity included), roll the lift vector onto it (bank
  gain scheduled on dynamic pressure, ``AceConfig.roll_sched``) and pull
  the load factor it needs (capped by ``max_g`` and by airspeed); near the
  nose an integral elevator trim removes the steady pitch lag;
* energy: while neutral / defensive and outside ~1.3 km it aims about 1 km
  above the enemy (altitude advantage), and climbs more when fast;
* far from the enemy: lead pursuit (aim at a predicted enemy position);
  near / inside gun range: pure pursuit of the nose on the enemy's present
  position (what the referee scores) with LOS-rate feed-forward;
* threatened (the enemy's VELOCITY vector points at us -- the only threat
  proxy the obs allows -- while we are not pointing at him), after the
  per-round reaction delay: break turn = max-G turn into the attacker (nose
  kept below ~36 deg up), plus a periodic out-of-plane jink inside 1.2 km;
* collision avoidance (predicted miss distance), keep-out when very close;
* ground protection: the dive angle it may command shrinks with altitude, and
  ``selfplay.guard``'s pull-up law takes the stick below a higher floor than
  the training guard's (220 m / 6.5 s look-ahead).

Strength parameters are drawn once per round in ``reset`` from the agent's own
RNG (seeded by ``build_ace(seed)``; never the global ``np.random``):
reaction delay, maximum G, aim noise. ``build_ace_weakest`` /
``build_ace_strongest`` pin them to the two ends of their ranges.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, Optional, Tuple

import numpy as np

from arena.agents.base import Agent, InitInfo
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN, RUDDER_YAW_SIGN

from .features import FT2M, ned_to_body_matrix, rel_pos_ned_m
from .guard import GuardConfig, guard_active, pull_up_command

G0 = 9.80665
D2R = math.pi / 180.0
R2D = 180.0 / math.pi


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclasses.dataclass
class AceConfig:
    """All constants of the ace. The values marked (tuned) were chosen by a parameter search against the allowed
    tuning opponents only (sp-v5 50M + guard, seeds index >= 500); see the module docstring."""
    # ---- strength ranges (drawn uniformly per round from the agent's own RNG)
    react_s: Tuple[float, float] = (0.10, 0.60)
    """Reaction delay: a threat must be seen this long before the break starts."""
    max_g: Tuple[float, float] = (7.0, 8.6)
    """Load-factor ceiling of the guidance (the G loop keeps the real G below 9)."""
    aim_noise_deg: Tuple[float, float] = (0.0, 0.35)
    """RMS of a slowly wandering (1 s time constant) error added to the aim point."""
    # ---- guidance
    k_ang: float = 2.5
    """Desired nose angular rate per radian of pointing error (1/s), large errors."""
    k_fine: float = 2.0
    fine_lo_deg: float = 2.0
    fine_hi_deg: float = 8.0
    """Below fine_hi_deg of pointing error the gain blends to k_fine and the fine pitch trim is active."""
    lead_max_s: float = 2.5
    lead_far_m: float = 1800.0
    """Beyond this range the aim point is the lead point, inside 914 m it is the enemy itself."""
    lead_scale: float = 1.403  # (tuned)
    ff_los: float = 1.0
    """LOS-rate feed-forward weight."""
    acc_tau_s: float = 0.15
    pred_s: float = 0.0
    """LOS-rate prediction horizon using the enemy's estimated acceleration (0 = off; it hurt in tests)."""
    v_lo: float = 115.0
    v_hi: float = 185.0
    g_at_v_lo: float = 3.5
    """Airspeed-limited G: max_g at v >= v_hi, falling linearly to this at v_lo (m/s TAS)."""
    # ---- energy: stay above the enemy while neutral / defensive
    aim_up_m: float = 981.168  # (tuned)
    aim_up_range_m: float = 1283.411  # (tuned)
    aim_up_threat_deg: float = 104.748  # (tuned)
    """Beyond aim_up_range_m, and while the enemy's velocity is within aim_up_threat_deg of pointing at us,
    aim up to aim_up_m above him (full at aim_up_range_m + 500 m)."""
    climb_bias_deg: float = 11.851  # (tuned)
    climb_v: float = 200.0
    """Beyond 1500 m: aim up to climb_bias_deg higher when faster than climb_v (lower when slower), +-50 m/s."""
    # ---- offensive closure control (enemy ahead, his velocity pointing away)
    closure_ctrl: bool = True
    vc_ata_deg: float = 30.0
    vc_threat_deg: float = 113.507  # (tuned)
    vc_range_m: float = 4500.435  # (tuned)
    vc_dec: float = 0.769  # (tuned)
    """Desired closure = sqrt(2 * vc_dec * (d - vc_d0_m)) (capped at vc_max); throttle is reduced above it."""
    vc_d0_m: float = 450.0
    vc_per_m: float = 1.0 / 6.0
    vc_max: float = 150.0
    vc_band: float = 40.0
    yoyo_k: float = 0.0
    yoyo_margin: float = 20.0
    yoyo_max_m: float = 600.0
    """High yo-yo (0 = off; it hurt in tests)."""
    # ---- threat / break
    threat_deg: float = 10.45  # (tuned)
    threat_range_m: float = 2500.0
    jink_period_s: Tuple[float, float] = (1.2, 2.2)
    jink_deg: float = 30.199  # (tuned)
    break_pitch_max_deg: float = 36.322  # (tuned)
    break_pitch_min_deg: float = -90.0
    # ---- collision
    cpa_horizon_s: float = 3.0
    cpa_miss_m: float = 90.0
    keep_out_m: float = 170.0
    # ---- ground
    floor_m: float = 220.0
    look_ahead_s: float = 6.5
    guard_g: float = 8.0
    dive_m_per_deg: float = 18.0
    """Commanded dive angle is limited to (alt - dive_base_m) / dive_m_per_deg degrees."""
    dive_base_m: float = 350.0
    # ---- inner loops
    roll_kp: float = 1.6
    roll_kd: float = 0.3
    g_ff: float = 0.07
    g_kp: float = 0.5
    g_kp_fine: float = 0.15
    q_kp: float = 0.6
    el_ki: float = 4.0
    el_kp: float = 4.0
    el_i_max: float = 0.5
    """Integral + proportional elevator trim on the aim point's elevation error (fine region only)."""
    push_n: float = 0.0
    """Push (negative G) instead of rolling over only when less than this load factor is needed (0 = never)."""
    alpha_lim_deg: float = 30.0
    alpha_cap_ff: float = 0.65
    alpha_cap_kp: float = 0.08
    """Angle-of-attack cap on the pull (30 deg = effectively off; a 13-14 deg cap lost every ace-vs-ace test)."""
    rud_kp: float = 0.1
    rud_turn: float = 0.507  # (tuned)
    """Top-rudder in hard turns: yaw command -rud_turn * sin(bank) while the G demand is above 2-4 G."""
    throttle: float = 1.0
    open_away_s: float = 0.0
    """Seconds of turning away from the enemy at the start (0 = off)."""
    # ---- bank loop scheduled on dynamic pressure (ace v2). Measured on the arena F-16 from 10 Hz traces: the
    # aileron behaves like a roll-rate command (steady ~1.2-1.5 rad/s per unit at alpha < 8 deg) whose time constant
    # grows as q falls, tau ~ 7 s / q[kPa] (0.35 s at 20 kPa, ~2.8 s at 2.5 kPa). With the fixed roll_kp / roll_kd
    # the bank loop's damping ratio drops to ~0.3 at low q and the aileron sat at full throw in half of the aiming
    # samples; holding ~0.7 needs kp ~ 0.11 * q, i.e. roll_kp * q / 14 kPa.
    roll_sched: bool = True
    roll_q_ref: float = 14.0
    roll_mult: Tuple[float, float] = (0.2, 1.0)
    """roll_kp is multiplied by clip(q / roll_q_ref, *roll_mult) (ISA density, true airspeed); roll_kd is fixed."""


STRENGTH_KEYS = ("react_s", "max_g", "aim_noise_deg")


class AceAgent(Agent):
    """See the module docstring. ``strength`` pins the per-round parameters
    (a dict with any of ``STRENGTH_KEYS``); the rest are drawn."""

    def __init__(self, cfg: Optional[AceConfig] = None, seed: Optional[int] = None,
                 strength: Optional[Dict[str, float]] = None) -> None:
        self.cfg = cfg or AceConfig()
        self._rng = np.random.default_rng(seed)
        self._fixed = dict(strength or {})
        bad = set(self._fixed) - set(STRENGTH_KEYS)
        if bad:
            raise ValueError(f"unknown strength keys {sorted(bad)}")
        self._guard_cfg = GuardConfig(floor_m=self.cfg.floor_m, look_ahead_s=self.cfg.look_ahead_s,
                                      max_g=self.cfg.guard_g)
        self.params: Dict[str, float] = {}
        self.guard_ticks = 0
        self._new_round(60)

    # ------------------------------------------------------------------ per round
    def _draw(self, key: str) -> float:
        lo, hi = getattr(self.cfg, key)
        u = float(self._rng.uniform(0.0, 1.0))  # always one draw per key: fixed or not, same stream
        return float(self._fixed[key]) if key in self._fixed else lo + (hi - lo) * u

    def _new_round(self, sim_hz: int) -> None:
        self.dt = 1.0 / float(sim_hz or 60)
        self.guard_ticks = 0
        self._threat_t = 0.0
        self._jink_t = 0.0
        self._jink_sign = 1.0
        self._noise = [0.0, 0.0]
        self._tick = 0
        self._ev_prev = None
        self._ea = [0.0, 0.0, 0.0]
        self._el_i = 0.0

    def reset(self, side: int, init: InitInfo) -> None:
        self.params = {k: self._draw(k) for k in STRENGTH_KEYS}
        self._jink_period = float(self._rng.uniform(*self.cfg.jink_period_s))
        self._new_round(getattr(init, "sim_hz", 60))

    # ------------------------------------------------------------------ control
    def act(self, obs: np.ndarray) -> np.ndarray:
        if not self.params:  # act() before reset(): behave with mid-range strength
            self.params = {k: 0.5 * (getattr(self.cfg, k)[0] + getattr(self.cfg, k)[1]) for k in STRENGTH_KEYS}
            self._jink_period = 0.5 * sum(self.cfg.jink_period_s)
        cmd = self._steer(obs)
        self._tick += 1
        if guard_active(obs, self._guard_cfg):
            self.guard_ticks += 1
            return pull_up_command(obs, self._guard_cfg)
        return cmd

    def _steer(self, obs: np.ndarray) -> np.ndarray:
        c, P, dt = self.cfg, self.params, self.dt
        roll, pitch, yaw = float(obs[3]), float(obs[4]), float(obs[5])
        alt_m = float(obs[2]) * FT2M
        vn, ve, vd = float(obs[6]) * FT2M, float(obs[7]) * FT2M, float(obs[8]) * FT2M
        p_rate, q_rate = float(obs[9]), float(obs[10])
        vt = max(float(obs[13]) * FT2M, 1.0)
        g_now = float(obs[14])
        alpha = float(obs[18])
        rx, ry, rz = rel_pos_ned_m(float(obs[0]), float(obs[1]), alt_m, float(obs[20]), float(obs[21]),
                                   float(obs[22]) * FT2M)
        en, ee, ed = float(obs[23]) * FT2M, float(obs[24]) * FT2M, float(obs[25]) * FT2M
        d = math.sqrt(rx * rx + ry * ry + rz * rz) or 1e-6
        m = ned_to_body_matrix(roll, pitch, yaw)
        nx, ny, nz = m[0]  # nose (body x) in NED
        # relative velocity, LOS rate (rad/s, NED axis), closure
        wx, wy, wz = en - vn, ee - ve, ed - vd
        closure = -(rx * wx + ry * wy + rz * wz) / d
        d2 = d * d
        # enemy acceleration (filtered finite difference of the observed enemy velocity)
        if self._ev_prev is not None:
            kf = _clip(dt / c.acc_tau_s, 0.0, 1.0)
            ea = self._ea
            ea[0] += ((en - self._ev_prev[0]) / dt - ea[0]) * kf
            ea[1] += ((ee - self._ev_prev[1]) / dt - ea[1]) * kf
            ea[2] += ((ed - self._ev_prev[2]) / dt - ea[2]) * kf
        self._ev_prev = (en, ee, ed)
        lx, ly, lz = (ry * wz - rz * wy) / d2, (rz * wx - rx * wz) / d2, (rx * wy - ry * wx) / d2
        if c.pred_s > 0.0:  # LOS rate a little ahead: relative velocity grows by the enemy's acceleration
            tp = c.pred_s
            px, py, pz = rx + wx * tp, ry + wy * tp, rz + wz * tp
            qx, qy, qz = wx + self._ea[0] * tp, wy + self._ea[1] * tp, wz + self._ea[2] * tp
            dp2 = max(px * px + py * py + pz * pz, 1.0)
            lx, ly, lz = (py * qz - pz * qy) / dp2, (pz * qx - px * qz) / dp2, (px * qy - py * qx) / dp2
        cos_ata = (nx * rx + ny * ry + nz * rz) / d
        ata = math.acos(_clip(cos_ata, -1.0, 1.0)) * R2D
        ev = math.sqrt(en * en + ee * ee + ed * ed) or 1e-6
        threat = math.acos(_clip(-(en * rx + ee * ry + ed * rz) / (ev * d), -1.0, 1.0)) * R2D

        # ---- threat bookkeeping (reaction delay)
        threatened = threat < c.threat_deg and d < c.threat_range_m and ata > 60.0
        self._threat_t = self._threat_t + dt if threatened else 0.0
        breaking = self._threat_t >= P["react_s"]

        # ---- aim point (relative position, NED)
        if d > c.lead_far_m:
            lead = _clip(d / max(closure, 60.0), 0.0, c.lead_max_s)
        elif d > 914.4:
            lead = _clip(d / max(closure, 60.0), 0.0, c.lead_max_s) * (d - 914.4) / (c.lead_far_m - 914.4)
        else:
            lead = 0.0
        lead *= c.lead_scale
        ax, ay, az = rx + en * lead, ry + ee * lead, rz + ed * lead
        t_now = self._tick * dt
        if t_now < c.open_away_s:  # mirror the aim across our own velocity: turn away first
            vv = math.sqrt(vn * vn + ve * ve + vd * vd) or 1.0
            ux0, uy0, uz0 = vn / vv, ve / vv, vd / vv
            da = math.sqrt(ax * ax + ay * ay + az * az)
            pr = (ax * ux0 + ay * uy0 + az * uz0)
            ax, ay, az = 2 * pr * ux0 - ax, 2 * pr * uy0 - ay, 2 * pr * uz0 - az
        offensive = ata < c.vc_ata_deg and threat > c.vc_threat_deg and d < c.vc_range_m
        if c.vc_dec > 0.0:  # closure a constant deceleration can still kill before vc_d0_m
            vc_des = min(math.sqrt(2.0 * c.vc_dec * max(d - c.vc_d0_m, 0.0)) - max(c.vc_d0_m - d, 0.0) * c.vc_per_m, c.vc_max)
        else:
            vc_des = _clip((d - c.vc_d0_m) * c.vc_per_m, -30.0, c.vc_max)
        if c.yoyo_k > 0.0 and offensive and not breaking:  # high yo-yo: too much closure -> go above his plane
            az -= _clip((closure - vc_des - c.yoyo_margin) * c.yoyo_k, 0.0, c.yoyo_max_m)
        if c.aim_up_m > 0.0 and d > c.aim_up_range_m and threat < c.aim_up_threat_deg:
            az -= c.aim_up_m * _clip((d - c.aim_up_range_m) / 500.0, 0.0, 1.0)
        if c.climb_bias_deg != 0.0 and d > 1500.0:
            hz = math.sqrt(ax * ax + ay * ay) or 1.0
            bias = c.climb_bias_deg * _clip((vt - c.climb_v) / 50.0, -1.0, 1.0)
            az -= hz * math.tan(bias * D2R)
        ff = c.ff_los
        gmax = P["max_g"]

        # aim noise (only matters near the nose): slowly wandering offset perpendicular-ish to the LOS
        if P["aim_noise_deg"] > 0.0 and self._tick % 6 == 0:
            tau, h = 1.0, 6 * dt
            a = math.exp(-h / tau)
            s = math.sqrt(1.0 - a * a)
            z = self._rng.standard_normal(2)
            sig = P["aim_noise_deg"] * D2R
            self._noise[0] = a * self._noise[0] + s * sig * float(z[0])
            self._noise[1] = a * self._noise[1] + s * sig * float(z[1])
        if P["aim_noise_deg"] > 0.0:
            # offset along body y and body -z, scaled by aim distance
            da = math.sqrt(ax * ax + ay * ay + az * az)
            by, bz = m[1], m[2]
            ax += da * (self._noise[0] * by[0] - self._noise[1] * bz[0])
            ay += da * (self._noise[0] * by[1] - self._noise[1] * bz[1])
            az += da * (self._noise[0] * by[2] - self._noise[1] * bz[2])

        if breaking:
            # turn hard into the attacker; jink out of plane while he is in gun range
            ax, ay, az, ff = rx, ry, rz, 0.0
            if d < 1200.0:
                self._jink_t += dt
                if self._jink_t >= self._jink_period:
                    self._jink_t = 0.0
                    self._jink_sign = -self._jink_sign
                # tilt the turn plane by about jink_deg: add a component along the wing (body y)
                k = math.tan(c.jink_deg * D2R) * d * self._jink_sign
                by = m[1]
                ax, ay, az = ax + k * by[0], ay + k * by[1], az + k * by[2]
            hz = math.sqrt(ax * ax + ay * ay) or 1.0
            el = math.atan2(-az, hz) * R2D
            el2 = _clip(el, c.break_pitch_min_deg, c.break_pitch_max_deg)
            if el2 != el:
                az = -hz * math.tan(el2 * D2R)
        else:
            self._jink_t = 0.0

        # ---- dive limit near the ground (applies to the aim direction)
        an = math.sqrt(ax * ax + ay * ay + az * az) or 1e-6
        ux, uy, uz = ax / an, ay / an, az / an
        max_dive = max(alt_m - c.dive_base_m, 0.0) / c.dive_m_per_deg  # deg below horizon
        dive = math.asin(_clip(uz, -1.0, 1.0)) * R2D  # NED: +z = down
        if dive > max_dive:
            hz = math.sqrt(ux * ux + uy * uy) or 1e-6
            g2 = max_dive * D2R
            ux, uy, uz = math.cos(g2) * ux / hz, math.cos(g2) * uy / hz, math.sin(g2)
            ff = 0.0

        # ---- desired nose angular rate: k * error about (nose x aim) + LOS-rate feed-forward
        cxp = ny * uz - nz * uy
        cyp = nz * ux - nx * uz
        czp = nx * uy - ny * ux
        s_err = math.sqrt(cxp * cxp + cyp * cyp + czp * czp)
        err = math.atan2(s_err, nx * ux + ny * uy + nz * uz)
        kk = c.k_fine + (c.k_ang - c.k_fine) * _clip((err * R2D - c.fine_lo_deg) / (c.fine_hi_deg - c.fine_lo_deg), 0.0, 1.0)
        k = kk * err / s_err if s_err > 1e-9 else 0.0
        ox, oy, oz = k * cxp + ff * lx, k * cyp + ff * ly, k * czp + ff * lz

        # ---- collision avoidance overrides the rate demand: pull away from the predicted miss vector
        w2 = wx * wx + wy * wy + wz * wz
        avoid = False
        if d < 900.0 and w2 > 1.0:
            t_cpa = -(rx * wx + ry * wy + rz * wz) / w2
            if 0.0 < t_cpa < c.cpa_horizon_s:
                mx, my, mz = rx + wx * t_cpa, ry + wy * t_cpa, rz + wz * t_cpa
                if mx * mx + my * my + mz * mz < c.cpa_miss_m ** 2:
                    avoid = True
        if d < c.keep_out_m and closure > -5.0:
            avoid = True
            mx, my, mz = rx, ry, rz
        if avoid:
            # away from the enemy side: rotate the nose away from the miss vector (or the enemy)
            mxn = math.sqrt(mx * mx + my * my + mz * mz)
            if mxn < 5.0:  # dead-on: go "up" in the body (pull)
                bz = m[2]
                mx, my, mz = bz[0], bz[1], bz[2]
            else:
                mx, my, mz = mx / mxn, my / mxn, mz / mxn
            # rotation that moves the nose toward -miss
            ox = -(ny * mz - nz * my) * 1.0
            oy = -(nz * mx - nx * mz) * 1.0
            oz = -(nx * my - ny * mx) * 1.0
            on = math.sqrt(ox * ox + oy * oy + oz * oz) or 1e-6
            big = gmax * G0 / vt
            ox, oy, oz = ox / on * big, oy / on * big, oz / on * big

        # ---- acceleration the lift must give: V * (omega x nose) - g_perp
        accx = vt * (oy * nz - oz * ny)
        accy = vt * (oz * nx - ox * nz)
        accz = vt * (ox * ny - oy * nx)
        gdot = G0 * nz
        lfx = accx - (0.0 - gdot * nx)
        lfy = accy - (0.0 - gdot * ny)
        lfz = accz - (G0 - gdot * nz)
        by, bz = m[1], m[2]
        l_y = by[0] * lfx + by[1] * lfy + by[2] * lfz
        l_z = bz[0] * lfx + bz[1] * lfy + bz[2] * lfz
        l_mag = math.sqrt(l_y * l_y + l_z * l_z)
        roll_err = math.atan2(l_y, -l_z)
        n_req = l_mag / G0
        push = False
        if abs(roll_err) > 120.0 * D2R and n_req < c.push_n:
            roll_err = math.atan2(-l_y, l_z)
            push = True
        roll_err *= _clip(l_mag / (0.5 * G0), 0.0, 1.0)

        # ---- load factor: airspeed-limited ceiling, unload while the lift vector is far off
        g_cap = gmax if vt >= c.v_hi else max(c.g_at_v_lo, c.g_at_v_lo + (gmax - c.g_at_v_lo) * (vt - c.v_lo) / (c.v_hi - c.v_lo))
        g_cap = min(g_cap, gmax)
        aligned = math.cos(_clip(roll_err, -math.pi, math.pi))
        if push:
            target_g = -min(n_req, 1.0) * max(aligned, 0.0)
        else:
            target_g = _clip(n_req * max(aligned, 0.0), 0.3, g_cap)
        # pitch-rate trim on top of the G loop: desired body-y rate vs measured q
        q_des = m[1][0] * ox + m[1][1] * oy + m[1][2] * oz
        fine_w = _clip((err * R2D - c.fine_lo_deg) / (c.fine_hi_deg - c.fine_lo_deg), 0.0, 1.0)
        gkp = c.g_kp_fine + (c.g_kp - c.g_kp_fine) * fine_w
        pull = c.g_ff * target_g + gkp * (target_g - g_now) + c.q_kp * (q_des - q_rate) * (1.0 if ata < 10.0 else 0.0)
        # elevation error of the aim point in the body x-z plane: integral + proportional trim (fine region only)
        u_bx = m[0][0] * ux + m[0][1] * uy + m[0][2] * uz
        u_bz = m[2][0] * ux + m[2][1] * uy + m[2][2] * uz
        el_err = math.atan2(-u_bz, max(u_bx, 1e-3))
        if fine_w < 1.0 and not avoid and not breaking:
            self._el_i = _clip(self._el_i + el_err * dt, -c.el_i_max, c.el_i_max)
            pull += (1.0 - fine_w) * (c.el_ki * self._el_i + c.el_kp * el_err)
        else:
            self._el_i *= 0.97
        if g_now > gmax + 0.2 and pull > 0.0:
            pull *= 0.5
        pull = min(pull, _clip(c.alpha_cap_ff + c.alpha_cap_kp * (c.alpha_lim_deg - alpha), 0.25, 1.0))
        pull = _clip(pull, -1.0, 1.0)
        kp_roll = c.roll_kp
        if c.roll_sched:  # dynamic pressure from the ISA troposphere density (clamped at 11 km) and TAS
            t_isa = 288.15 - 0.0065 * min(alt_m, 11000.0)
            q_kpa = 0.0005 * 1.225 * (t_isa / 288.15) ** 4.256 * vt * vt
            kp_roll *= _clip(q_kpa / c.roll_q_ref, c.roll_mult[0], c.roll_mult[1])
        roll_cmd = _clip(kp_roll * roll_err - c.roll_kd * p_rate, -1.0, 1.0)

        yaw_cmd = 0.0
        if ata < 5.0 and not avoid and not breaking:
            r_des = m[2][0] * ox + m[2][1] * oy + m[2][2] * oz
            los_by = m[1][0] * rx + m[1][1] * ry + m[1][2] * rz
            yaw_cmd = _clip(c.rud_kp * (math.atan2(los_by, max(cos_ata * d, 1.0)) * R2D) + 2.0 * r_des, -1.0, 1.0)
        thr = c.throttle
        if c.closure_ctrl and offensive and not breaking:
            thr = min(thr, _clip(1.0 - (closure - vc_des) / c.vc_band, 0.0, 1.0))
        if yaw_cmd == 0.0 and c.rud_turn != 0.0 and not avoid:
            yaw_cmd = -c.rud_turn * math.sin(roll * D2R) * _clip((target_g - 2.0) / 2.0, 0.0, 1.0)
        return np.array([AILERON_ROLL_SIGN * roll_cmd, ELEVATOR_PULL_SIGN * pull, RUDDER_YAW_SIGN * yaw_cmd, thr],
                        dtype=np.float64)


def build_ace(seed: Optional[int] = None) -> Agent:
    """Training / evaluation entry point: strength drawn per round from this seed's RNG."""
    return AceAgent(seed=seed)


def _end(i: int) -> Dict[str, float]:
    c = AceConfig()
    # weakest = slowest reaction, lowest G, most noise; strongest = the opposite ends
    if i == 0:
        return {"react_s": c.react_s[1], "max_g": c.max_g[0], "aim_noise_deg": c.aim_noise_deg[1]}
    return {"react_s": c.react_s[0], "max_g": c.max_g[1], "aim_noise_deg": c.aim_noise_deg[0]}


def build_ace_weakest(seed: Optional[int] = None) -> Agent:
    return AceAgent(seed=seed, strength=_end(0))


def build_ace_strongest(seed: Optional[int] = None) -> Agent:
    return AceAgent(seed=seed, strength=_end(1))
