"""6c-2 B: batched scripted opponents of ``selfplay/opponents.py``: ``straight``, ``a150``, ``dive_low``.

    opp = ScriptedBatch(n, device, dtype, mode="exact")
    opp.reset(kind, icd0, dive_target_alt_m=...)          # kind: (n,) long, KIND_* codes; icd0: (n, 26) row 0
    cmd = opp.act(icd, live)                                # every 60 Hz tick: (n, 26) ICD -> (n, 4) command

Like the CPU agents these act on every physics tick, on the 26-value ICD obs of the opponent's own aircraft
(``arena.sim.DualSim.icd_obs`` order and units, ``duel_batch.icd_from_obs``), and return the raw command
(aileron, elevator, rudder, throttle) that ``SelfPlayEnv.step`` sends to the simulator *without* the
learner-side ground guard (scripted opponents keep their own guards, env.py:345).  One batch can mix the
three kinds; a row's kind is ``self.kind`` (``KIND_NONE`` rows return zeros and keep no state).  Each act()
evaluates all three laws for all rows and selects by kind (no data-dependent host branches).

Explicit per-row state (``STATE_FIELDS``), all updated in place only on ``live`` rows of the matching kind:

  straight  target_alt_ft, target_speed_kts (from the InitInfo of reset: row-0 h-sl-ft and vt / 1.68781),
            dt = 1 / 60, prev_roll_err, prev_pitch_err, prev_speed_err (PD derivative memory)
  a150      ground_active (SafetyWrapper latch), merge_active, merge_side, extend_ticks (merge_break /
            merge_lag hooks), gi_tick_count, has_last, last_t, last_vel (3), accel (3) (the geometric-
            intercept kinematic predictor's EMA)
  dive_low  target_alt_m (CPU: uniform 150-400 m from the agent's own seeded rng at reset)

Numerics as in reward_batch.Num: exact mode reproduces the CPU agents bit for bit (OpenBLAS ddot / gemm /
gemv of bfm_v1 through stacked np.matmul, ``math.hypot`` through the math module); fast mode is torch only.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from arena.agents import bfm_v1 as _bfm
from arena.agents import straight as _straight
from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN
from arena.agents.safety import KT_PER_FPS
from selfplay.features import EARTH_R_M, FPS2MPS, FT2M
from selfplay.opponents import DiveLowConfig, build_a150
from selfplay.gpu.reward_batch import DEG2RAD, RAD2DEG, Num, clip, pymax, pymin

Tensor = torch.Tensor
KINDS = ("straight", "a150", "dive_low")
KIND_NONE, KIND_STRAIGHT, KIND_A150, KIND_DIVE = -1, 0, 1, 2
KIND_CODE = {k: i for i, k in enumerate(KINDS)}

STATE_FIELDS = {
    "straight": ("target_alt_ft", "target_speed_kts", "dt", "prev_roll_err", "prev_pitch_err", "prev_speed_err"),
    "a150": ("ground_active", "merge_active", "merge_side", "extend_ticks", "gi_tick_count", "has_last", "last_t",
             "last_vel", "accel"),
    "dive_low": ("target_alt_m",),
}


def _a150_configs():
    """BfmV1Config / SafetyConfig of A150, built by selfplay.opponents.build_a150 itself."""
    ag = build_a150()
    return ag._core.cfg, ag._wrapper.cfg


def _check_a150(cfg, scfg) -> None:
    """The switches this port implements; any other A150 setting fails loudly."""
    on = {k for k in ("far_throttle_v1", "g_loop_v1", "g_loop_v2", "g_loop_v3", "coarse_lead_v1", "merge_lag_v1",
                      "merge_break_v1", "use_rudder", "geometric_intercept", "dynamic_horizon", "gated_gi_v33",
                      "fine_pi_control", "fine_pd_control", "rl_tracking", "rl_throttle", "far_aim_v3",
                      "relative_motion_shadow") if getattr(cfg, k)}
    want = {"g_loop_v3", "merge_lag_v1", "merge_break_v1", "geometric_intercept", "dynamic_horizon", "gated_gi_v33"}
    if on != want:
        raise NotImplementedError(f"A150 switches {sorted(on)} != ported {sorted(want)}")


# ------------------------------------------------------------------ bfm_v1 geometry helpers
def ned_to_body(num: Num, v: Tensor, psi_deg: Tensor, theta_deg: Tensor, phi_deg: Tensor) -> Tensor:
    """bfm_v1._ned_to_body for every row: (r_x @ r_y @ r_z) @ v, v (N, 3)."""
    psi, th, ph = psi_deg * DEG2RAD, theta_deg * DEG2RAD, phi_deg * DEG2RAD
    cpsi, spsi = num.cos(psi), num.sin(psi)
    cth, sth = num.cos(th), num.sin(th)
    cphi, sphi = num.cos(ph), num.sin(ph)
    z, o = torch.zeros_like(cpsi), torch.ones_like(cpsi)
    m = lambda rows: torch.stack([torch.stack(r, 1) for r in rows], 1)
    r_z = m([(cpsi, spsi, z), (-spsi, cpsi, z), (z, z, o)])
    r_y = m([(cth, z, -sth), (z, o, z), (sth, z, cth)])
    r_x = m([(o, z, z), (z, cphi, sphi), (z, -sphi, cphi)])
    r = num.matmul(num.matmul(r_x, r_y), r_z)
    return num.matmul(r, v[:, :, None])[:, :, 0]


def latlon_alt_to_ned(num: Num, lat_deg, lon_deg, alt_m, olat_deg, olon_deg) -> Tensor:
    """arena.geometry.latlon_alt_to_ned_m -> (N, 3)."""
    lat0 = olat_deg * DEG2RAD
    lat = lat_deg * DEG2RAD
    lon = lon_deg * DEG2RAD
    lon0 = olon_deg * DEG2RAD
    dn = (lat - lat0) * EARTH_R_M
    de = (lon - lon0) * EARTH_R_M * num.cos(lat0)
    return torch.stack([dn, de, -alt_m], 1)


def smoothstep(x: Tensor) -> Tensor:
    """bfm_v1.gi_v33_smoothstep: x = min(1, max(0, x)) (NaN -> 0); 3x^2 - 2x^3."""
    x = torch.where(x > 0.0, x, torch.zeros_like(x))
    x = torch.where(x < 1.0, x, torch.ones_like(x))
    return 3.0 * x * x - 2.0 * x * x * x


class ScriptedBatch:
    def __init__(self, n: int, device="cpu", dtype=torch.float64, mode: str = "exact"):
        if mode == "exact":
            assert torch.device(device).type == "cpu" and dtype == torch.float64, "exact mode: CPU float64"
        self.n, self.device, self.dtype, self.mode = int(n), torch.device(device), dtype, mode
        self.num = Num(mode == "exact")
        self.cfg, self.scfg = _a150_configs()
        _check_a150(self.cfg, self.scfg)
        self.dcfg = DiveLowConfig()
        self.kind = torch.full((self.n,), KIND_NONE, dtype=torch.long, device=self.device)
        self.state: Dict[str, Tensor] = {}
        self._alloc()

    # ---------------------------------------------------------- state
    def _alloc(self) -> None:
        n, dev, dt = self.n, self.device, self.dtype
        f = lambda *s: torch.zeros((n,) + s, dtype=dt, device=dev)
        b = lambda: torch.zeros(n, dtype=torch.bool, device=dev)
        i = lambda: torch.zeros(n, dtype=torch.long, device=dev)
        self.state = {
            "target_alt_ft": f(), "target_speed_kts": f(), "dt": f() + 1.0 / 60.0,
            "prev_roll_err": f(), "prev_pitch_err": f(), "prev_speed_err": f(),
            "ground_active": b(), "merge_active": b(), "merge_side": f() + 1.0, "extend_ticks": i(),
            "gi_tick_count": i(), "has_last": b(), "last_t": f(), "last_vel": f(3), "accel": f(3),
            "target_alt_m": f() + float(sum(self.dcfg.band_m) / 2.0),
        }

    def reset(self, kind: Tensor, icd0: Tensor, dive_target_alt_m: Optional[Tensor] = None,
              mask: Optional[Tensor] = None, generator: Optional[torch.Generator] = None) -> None:
        """Agent.reset of the rows in ``mask`` (default all): kind (n,) codes, icd0 (n, 26) the row-0 ICD of
        the opponent's own aircraft (straight's InitInfo: alt_ft = icd0[2], speed_kts = icd0[13] / 1.68781,
        selfplay/env.py:53-55).  dive_low's target altitude: ``dive_target_alt_m`` (n,) if given (the CPU
        agent's own draw, for parity tests), else uniform in band_m from ``generator`` (on this device)."""
        n, dev, dt = self.n, self.device, self.dtype
        m = torch.ones(n, dtype=torch.bool, device=dev) if mask is None else mask.to(dev)
        S = self.state
        # in place (static buffers: a captured CUDA graph keeps reading the same tensors)
        self.kind.copy_(torch.where(m, kind.to(dev).long(), self.kind))
        put = lambda k, v: S[k].copy_(torch.where(m.view(-1, *([1] * (S[k].dim() - 1))), v, S[k]))
        put("target_alt_ft", icd0[:, 2].to(dt))
        put("target_speed_kts", icd0[:, 13].to(dt) / _straight.FPS_PER_KT)
        put("dt", torch.full((n,), 1.0 / 60, dtype=dt, device=dev))
        for k in ("prev_roll_err", "prev_pitch_err", "prev_speed_err", "merge_side", "last_t", "last_vel",
                  "accel"):
            put(k, torch.full_like(S[k], 1.0 if k == "merge_side" else 0.0))
        for k in ("ground_active", "merge_active", "has_last"):
            put(k, torch.zeros_like(S[k]))
        for k in ("extend_ticks", "gi_tick_count"):
            put(k, torch.zeros_like(S[k]))
        if dive_target_alt_m is None:
            lo, hi = self.dcfg.band_m
            u = torch.rand(n, dtype=dt, device=dev, generator=generator)
            dive_target_alt_m = lo + (hi - lo) * u
        put("target_alt_m", dive_target_alt_m.to(dev, dt))

    # ---------------------------------------------------------- the three laws (all rows)
    def _straight(self, icd: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        """arena/agents/straight.py StraightAgent.act."""
        S, num, A = self.state, self.num, _straight
        dt = S["dt"]
        roll_deg, pitch_deg, alt_ft = icd[:, 3], icd[:, 4], icd[:, 2]
        speed_kts = icd[:, 12] / A.FPS_PER_KT
        alt_error = S["target_alt_ft"] - alt_ft
        target_pitch = clip(alt_error * A.ALT_ERROR_TO_PITCH_DEG_PER_FT, *A.PITCH_CLAMP_DEG)
        roll_error = 0.0 - roll_deg
        roll_rate = (roll_error - S["prev_roll_err"]) / dt
        aileron = A.ROLL_KP * roll_error + A.ROLL_KD * roll_rate
        pitch_error = target_pitch - pitch_deg
        pitch_rate = (pitch_error - S["prev_pitch_err"]) / dt
        elevator = -(A.PITCH_KP * pitch_error + A.PITCH_KD * pitch_rate)
        bank = num.sin(roll_deg * DEG2RAD).abs() * A.BANK_COMPENSATION_GAIN
        elevator = elevator - (A.PITCH_BASE_OFFSET + bank)
        aileron = clip(aileron, -1.0, 1.0)
        elevator = clip(elevator, -1.0, 1.0)
        speed_error = S["target_speed_kts"] - speed_kts
        speed_rate = (speed_error - S["prev_speed_err"]) / dt
        throttle = A.BASE_THROTTLE + A.THROTTLE_KP * speed_error + A.THROTTLE_KD * speed_rate
        throttle = clip(throttle, 0.0, 1.0)
        z = torch.zeros_like(aileron)
        cmd = torch.stack([aileron, elevator, z, throttle], 1)
        return cmd, {"prev_roll_err": roll_error, "prev_pitch_err": pitch_error, "prev_speed_err": speed_error}

    def _dive_low(self, icd: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        """selfplay/opponents.py DiveLowAgent.act (plain Python math there; no BLAS)."""
        c, num, S = self.dcfg, self.num, self.state
        roll, pitch, yaw = icd[:, 3], icd[:, 4], icd[:, 5]
        alt_m = icd[:, 2] * FT2M
        vel = (icd[:, 6] * FPS2MPS, icd[:, 7] * FPS2MPS, icd[:, 8] * FPS2MPS)
        vt = icd[:, 13] * FPS2MPS
        g = icd[:, 14]
        # features.rel_pos_ned_m(own lat, lon, alt_m, enemy lat, lon, alt_m)
        lat0 = icd[:, 0] * DEG2RAD
        dn = (icd[:, 20] * DEG2RAD - lat0) * EARTH_R_M
        de = (icd[:, 21] * DEG2RAD - icd[:, 1] * DEG2RAD) * EARTH_R_M * num.cos(lat0)
        rel = (dn, de, -(icd[:, 22] * FT2M - alt_m))
        evel = (icd[:, 23] * FPS2MPS, icd[:, 24] * FPS2MPS, icd[:, 25] * FPS2MPS)
        d = num.sqrt(num.pow2(rel[0]) + num.pow2(rel[1]) + num.pow2(rel[2]))
        lead = c.lead_s_per_km * d / 1000.0
        aim = (rel[0] + evel[0] * lead, rel[1] + evel[1] * lead, rel[2] + evel[2] * lead)
        hdg = num.atan2(aim[1], aim[0])
        gamma = clip((S["target_alt_m"] - alt_m) * c.gamma_per_m_deg, c.gamma_min_deg, c.gamma_max_deg)
        horiz = num.hypot(aim[0], aim[1])
        los_gamma = num.atan2(-aim[2], pymax(horiz, 1.0)) * RAD2DEG
        los_gamma = clip(los_gamma, *c.engage_gamma_deg)
        w = clip((c.engage_range_m - d) / (0.5 * c.engage_range_m), 0.0, 1.0)
        engage = d < c.engage_range_m
        gamma = torch.where(engage, (1.0 - w) * gamma + w * los_gamma, gamma)
        floor = -pymax(alt_m - 100.0, 0.0) / c.descent_m_per_deg
        gamma = pymax(gamma, floor)
        gr = gamma * DEG2RAD
        cgr = num.cos(gr)
        want = [cgr * num.cos(hdg), cgr * num.sin(hdg), -num.sin(gr)]
        predicted = alt_m - vel[2] * c.look_ahead_s
        guard = (alt_m < c.floor_m) | (predicted < c.floor_m)
        climb = -pymax(vt.abs(), 1.0) * 0.5
        want = [torch.where(guard, vel[0], want[0]), torch.where(guard, vel[1], want[1]),
                torch.where(guard, climb, want[2])]
        # features.ned_to_body_matrix(roll, pitch, yaw), plain sums
        ph, th, ps = roll * DEG2RAD, pitch * DEG2RAD, yaw * DEG2RAD
        cph, sph, cth, sth, cps, sps = num.cos(ph), num.sin(ph), num.cos(th), num.sin(th), num.cos(ps), num.sin(ps)
        m = ((cth * cps, cth * sps, -sth),
             (sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth),
             (cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth))
        wb = [m[i][0] * want[0] + m[i][1] * want[1] + m[i][2] * want[2] for i in range(3)]
        nb = num.sqrt(num.pow2(wb[0]) + num.pow2(wb[1]) + num.pow2(wb[2]))
        nb = torch.where(nb == 0.0, torch.ones_like(nb), nb)              # `or 1.0`
        off = num.acos(clip(wb[0] / nb, -1.0, 1.0))
        roll_err = num.atan2(wb[1], -wb[2])
        small = clip(off * RAD2DEG / 8.0, 0.0, 1.0)
        level_err = -(roll * DEG2RAD)
        blended = small * roll_err + (1.0 - small) * 0.3 * level_err
        aligned = num.cos(clip(blended, -math.pi, math.pi))
        tg_free = 1.0 + (c.max_g - 1.0) * clip(off * RAD2DEG / 30.0, 0.0, 1.0) * pymax(aligned, 0.0)
        inverted = roll.abs() > 90.0
        roll_err = torch.where(guard, level_err, blended)
        target_g = torch.where(guard, torch.where(inverted, torch.ones_like(g), torch.full_like(g, c.max_g)), tg_free)
        roll_cmd = clip(c.roll_kp * roll_err, -1.0, 1.0)
        pull = clip(c.g_ff * target_g + c.g_kp * (target_g - g), -0.5, 1.0)
        throttle = torch.where(vt > c.max_speed_mps, torch.full_like(g, 0.2), torch.ones_like(g))
        cmd = torch.stack([AILERON_ROLL_SIGN * roll_cmd, ELEVATOR_PULL_SIGN * pull, torch.zeros_like(g), throttle], 1)
        return cmd, {"dive_guard": guard, "dive_engage": engage}

    def _a150(self, icd: Tensor) -> Tuple[Tensor, Dict[str, Tensor], Dict[str, Tensor]]:
        """arena/agents/bfm_v1.py BfmV1Agent.act with the A150 settings (SafetyWrapper on _BfmV1Core)."""
        cfg, sc, num, S = self.cfg, self.scfg, self.num, self.state
        n = icd.shape[0]
        zero = torch.zeros(n, dtype=icd.dtype, device=icd.device)
        own_p = icd[:, 9]
        own_alt_m = icd[:, 2] * FT2M
        own_phi = icd[:, 3]
        own_nz = icd[:, 14]
        # ---- compute_geometry(obs, cfg, core) (coarse_lead_v1 / far_aim_v3 off) ----
        enemy_alt_m = icd[:, 22] * FT2M
        enemy_pos = latlon_alt_to_ned(num, icd[:, 20], icd[:, 21], enemy_alt_m, icd[:, 0], icd[:, 1])
        own_pos = torch.stack([zero, zero, -own_alt_m], 1)
        los = enemy_pos - own_pos
        range_m = num.norm(los)
        own_vel = icd[:, 6:9] * FT2M
        enemy_vel = icd[:, 23:26] * FT2M
        rel_vel = enemy_vel - own_vel
        range_rate = torch.where(range_m > 1e-6, num.dot(los, rel_vel) / range_m, zero)
        closure = -range_rate
        psi, theta = icd[:, 5], icd[:, 4]
        ab = ned_to_body(num, los, psi, theta, own_phi)
        off = num.atan2(num.hypot(ab[:, 1], ab[:, 2]), ab[:, 0]) * RAD2DEG     # off_boresight_actual_deg
        x = off / cfg.fine_track_deg
        lead_scale = torch.where(x < 1.0, x, torch.ones_like(x))                # min(1.0, x)
        aim = los + enemy_vel * (cfg.lead_time_s * lead_scale)[:, None]
        bb = ned_to_body(num, aim, psi, theta, own_phi)
        lateral = num.hypot(bb[:, 1], bb[:, 2])
        roll_error_g = torch.where(lateral < 1e-6, zero, num.atan2(bb[:, 1], -bb[:, 2]) * RAD2DEG)
        rss = num.dot(rel_vel, rel_vel)
        moving = rss > 1e-6
        tcpa_m = -num.dot(los, rel_vel) / rss
        miss_m_vec = los + rel_vel * tcpa_m[:, None]
        tcpa = torch.where(moving, tcpa_m, torch.full_like(zero, -1.0))
        miss_vec = torch.where(moving[:, None], miss_m_vec, los)
        miss = torch.where(moving, num.norm(miss_m_vec), range_m)
        psi_rad = psi * DEG2RAD
        right2 = torch.stack([-num.sin(psi_rad), num.cos(psi_rad)], 1)
        bss = num.dot(miss_vec[:, :2].contiguous(), right2)
        # ---- geometric intercept predictor: update every tick (incl. merge_break) ----
        cnt = S["gi_tick_count"] + 1
        t_s = cnt.to(icd.dtype) / 60.0
        cur_pos = latlon_alt_to_ned(num, icd[:, 20], icd[:, 21], icd[:, 22] * 0.3048, icd[:, 0], icd[:, 1])
        cur_vel = icd[:, 23:26] * 0.3048
        alpha = 0.2
        dt_p = t_s - S["last_t"]
        upd = S["has_last"] & (dt_p > 0.0)
        inst = (cur_vel - S["last_vel"]) / dt_p[:, None]
        accel = torch.where(upd[:, None], alpha * inst + (1.0 - alpha) * S["accel"], S["accel"])
        # ---- merge break ----
        mb = (0.0 < tcpa) & (tcpa < cfg.merge_break_warning_s) & (miss < cfg.merge_break_safety_radius_m)
        first = mb & ~S["merge_active"]
        side_new = torch.where(bss.abs() < 2.0, torch.full_like(zero, -1.0),
                               torch.where(bss > 0, torch.ones_like(zero), torch.full_like(zero, -1.0)))
        merge_side = torch.where(first, side_new, S["merge_side"])
        trr = (-80.0 * merge_side) * DEG2RAD
        diff = trr - own_phi * DEG2RAD
        rer = num.atan2(num.sin(diff), num.cos(diff))
        mb_ail = clip(rer * 1.5 * AILERON_ROLL_SIGN, -1.0, 1.0)
        red = rer.abs() * RAD2DEG
        mb_pull = torch.where(red > 45.0, torch.full_like(zero, 0.1),
                              torch.where(red < 15.0, torch.ones_like(zero), 1.0 - ((red - 15.0) / 30.0) * 0.9))
        mb_elev = clip(mb_pull * ELEVATOR_PULL_SIGN, -1.0, 1.0)
        mb_thr = torch.ones_like(zero)
        # ---- pursuit branch ----
        fine = off < cfg.fine_track_deg
        blend = lead_scale                                                      # min(1.0, off / fine_track_deg)
        roll_kp = cfg.roll_kp_fine + blend * (cfg.roll_kp - cfg.roll_kp_fine)
        roll_kd = cfg.roll_kd_fine + blend * (cfg.roll_kd - cfg.roll_kd_fine)
        roll_error = roll_error_g
        xc = (off - cfg.fine_track_deg) / (cfg.elev_full_deg - cfg.fine_track_deg)
        xc = torch.where(xc < 1.0, xc, torch.ones_like(xc))
        target_g = torch.where(fine, cfg.g_target_fine_min + (off / cfg.fine_track_deg) * (
            cfg.g_target_fine_max - cfg.g_target_fine_min),
            cfg.g_target_fine_max + xc * (cfg.g_target_max - cfg.g_target_fine_max))
        lag = range_m < cfg.lag_range_m
        ls = range_m / cfg.lag_range_m
        ls = torch.where(ls > 0.2, ls, torch.full_like(ls, 0.2))               # max(0.2, x)
        roll_error = torch.where(lag, roll_error * ls, roll_error)
        target_g = torch.where(lag, target_g * ls, target_g)
        # merge_lag hook (state machine)
        ext0 = torch.where(S["merge_active"], torch.full_like(S["extend_ticks"], 120), S["extend_ticks"])
        in_ext = ext0 > 0
        ext1 = torch.where(in_ext, ext0 - 1, ext0)
        target_g = torch.where(in_ext, torch.full_like(zero, 1.5), target_g)
        roll_error = torch.where(in_ext, -own_phi, roll_error)
        ail = AILERON_ROLL_SIGN * roll_kp * roll_error - roll_kd * own_p
        ail = clip(ail, -1.0, 1.0)
        cg = num.cos(roll_error * DEG2RAD)
        gate = torch.where(cg > 0.0, cg, zero)                                  # max(0.0, cos)
        target_g = torch.where(~fine, target_g * gate, target_g)
        elev = clip(cfg.elev_g_kp * (own_nz - target_g), -1.0, 1.0)
        # g_loop_v3 hook
        e = elev
        damp_in = off < 3.0
        att = damp_in & (off < 1.5) & (e * ELEVATOR_PULL_SIGN > 0)
        e = torch.where(att, e * (off / 1.5), e)
        e = torch.where(damp_in, e + icd[:, 10] * 0.8 * (-ELEVATOR_PULL_SIGN), e)
        e = clip(clip(e, -1.0, 1.0), -1.0, 1.0)
        elev = e
        no_dive = own_alt_m < cfg.alt_no_dive_m
        elev = torch.where(no_dive & (0.0 < elev), zero, elev)                  # min(elev, 0.0)
        hard = own_alt_m < cfg.alt_hard_climb_m
        hc = ELEVATOR_PULL_SIGN * cfg.alt_hard_climb_pull
        elev = torch.where(hard & (hc < elev), torch.full_like(zero, hc), elev)  # min(elev, hc)
        ail_hc = clip(-cfg.alt_hard_climb_roll_kp * own_phi - cfg.alt_hard_climb_roll_kd * own_p, -1.0, 1.0)
        ail = torch.where(hard, ail_hc, ail)
        # gated geometric intercept (V3.3)
        gi_zone = range_m > cfg.intercept_min_dist_m
        nl = -los
        nv, nnl = num.norm(enemy_vel), num.norm(nl)
        cr = torch.stack([enemy_vel[:, 1] * nl[:, 2] - enemy_vel[:, 2] * nl[:, 1],
                          enemy_vel[:, 2] * nl[:, 0] - enemy_vel[:, 0] * nl[:, 2],
                          enemy_vel[:, 0] * nl[:, 1] - enemy_vel[:, 1] * nl[:, 0]], 1)
        ta_opp = num.atan2(num.norm(cr), num.dot(enemy_vel, nl)) * RAD2DEG
        undefined = (nv < 1e-6) | (nnl < 1e-6)
        ta_opp = torch.where(undefined, torch.full_like(zero, float("nan")), ta_opp)
        adv = ta_opp - off
        own_gate = 1.0 - smoothstep((off - _bfm.GI_V33_TA_FULL_DEG) / (_bfm.GI_V33_TA_ZERO_DEG - _bfm.GI_V33_TA_FULL_DEG))
        adv_gate = smoothstep((adv - float(cfg.gated_gi_margin_deg)) / _bfm.GI_V33_ADV_RAMP_DEG)
        w = torch.where(torch.isnan(adv), zero, own_gate * adv_gate)
        gi_on = gi_zone & (w > 0.0)
        hz = clip(range_m / 2000.0, 0.3, 1.5) if cfg.dynamic_horizon else torch.full_like(zero, cfg.pred_horizon_s)
        pred = cur_pos + cur_vel * hz[:, None] + 0.5 * accel * num.pow2(hz)[:, None]
        own_pos2 = torch.stack([zero, zero, -(icd[:, 2] * 0.3048)], 1)
        rb = ned_to_body(num, pred - own_pos2, psi, theta, own_phi)
        err_bank = num.atan2(rb[:, 1], -rb[:, 2])
        err_pitch = num.atan2(-rb[:, 2], rb[:, 0])
        gi_ail = clip(err_bank * cfg.k_roll, -1.0, 1.0)
        gi_elev = clip(-err_pitch * cfg.k_pitch, -1.0, 1.0)
        full_w = w >= 1.0
        ail = torch.where(gi_on, torch.where(full_w, gi_ail, ail + w * (gi_ail - ail)), ail)
        elev = torch.where(gi_on, torch.where(full_w, gi_elev, elev + w * (gi_elev - elev)), elev)
        # _throttle_for_range
        re = range_m - cfg.standoff_m
        desired = clip(re / cfg.station_tau_s, -cfg.max_closure_mps, cfg.max_closure_mps)
        thr = clip(cfg.station_base_throttle + cfg.station_kp * (desired - closure), 0.0, 1.0)
        denom = pymax(range_m - cfg.standoff_m, 1.0)
        a_req = num.pow2(closure) / (2.0 * denom)
        cap = clip(1.0 - a_req / cfg.safe_decel_mps2, 0.0, 1.0)
        brake = (closure > 0.0) & (a_req > cfg.safe_decel_mps2)
        thr = torch.where(brake, pymin(thr, cap), thr)
        thr = torch.where(range_m < cfg.lag_range_m, zero, thr)
        # core output
        c_ail = torch.where(mb, mb_ail, ail)
        c_elev = torch.where(mb, mb_elev, elev)
        c_thr = torch.where(mb, mb_thr, thr)
        # ---- SafetyWrapper ----
        vd = icd[:, 8] * FT2M
        vc_kt = icd[:, 12] * KT_PER_FPS
        predicted = own_alt_m - vd * sc.look_ahead_s
        trigger = (own_alt_m < sc.floor_m) | (predicted < sc.floor_m)
        recovered = (own_alt_m > sc.floor_m + sc.recover_margin_m) & (vd < 0.0)
        ga = torch.where(trigger, torch.ones_like(trigger), torch.where(recovered, torch.zeros_like(trigger),
                                                                          S["ground_active"]))
        g_ail = clip(-sc.ground_roll_kp * own_phi - sc.ground_roll_kd * own_p, -1.0, 1.0)
        g_elev = clip(sc.ground_g_kp * (own_nz - sc.ground_pull_g), -1.0, 0.0)
        a1 = c_elev
        glim = own_nz.abs() > sc.g_soft
        wi = (a1 * ELEVATOR_PULL_SIGN) * own_nz > 0.0
        scale = clip((sc.g_hard - own_nz.abs()) / (sc.g_hard - sc.g_soft), 0.0, 1.0)
        a1 = torch.where(glim & wi, a1 * scale, a1)
        slow = vc_kt < sc.min_speed_kt
        floor_on = slow & ~mb
        a3 = torch.where(floor_on, torch.ones_like(zero), c_thr)
        a1 = torch.where(floor_on, clip(a1, -sc.min_speed_elevator_limit, sc.min_speed_elevator_limit), a1)
        out_ail = torch.where(ga, g_ail, clip(c_ail, -1.0, 1.0))
        out_elev = torch.where(ga, g_elev, clip(a1, -1.0, 1.0))
        out_thr = torch.where(ga, torch.ones_like(zero), clip(a3, 0.0, 1.0))
        cmd = torch.stack([out_ail, out_elev, zero, out_thr], 1)
        new = {
            "ground_active": ga,
            "merge_active": torch.where(mb, torch.ones_like(mb), torch.where(S["merge_active"],
                                                                              torch.zeros_like(mb), S["merge_active"])),
            "merge_side": merge_side,
            "extend_ticks": torch.where(mb, S["extend_ticks"], ext1),
            "gi_tick_count": cnt, "has_last": torch.ones_like(S["has_last"]), "last_t": t_s,
            "last_vel": cur_vel, "accel": accel,
        }
        flags = {"merge_break": mb, "fine": ~mb & fine, "coarse": ~mb & ~fine, "lag_range": ~mb & lag,
                 # "extend": the CPU mode label ':extend' (extend_ticks still > 0 after this tick's decrement);
                 # "extend_active": the merge_lag hook overrode the targets this tick (one tick more)
                 "extend": ~mb & (ext1 > 0), "extend_active": ~mb & in_ext, "alt_no_dive": ~mb & no_dive, "alt_hard_climb": ~mb & hard,
                 "gated_gi_v33": ~mb & gi_on, "ground": ga, "g_limit": ~ga & glim,
                 "speed_floor": ~ga & floor_on, "speed_floor_yield": ~ga & slow & mb}
        return cmd, new, flags

    # ---------------------------------------------------------- one tick
    def act(self, icd: Tensor, live: Optional[Tensor] = None, return_flags: bool = False):
        """Command of every row for this tick; state advances on ``live`` rows (default all)."""
        n = icd.shape[0]
        assert n == self.n
        live = torch.ones(n, dtype=torch.bool, device=icd.device) if live is None else live
        S = self.state
        c_s, new_s = self._straight(icd)
        c_d, fl_d = self._dive_low(icd)
        c_a, new_a, fl_a = self._a150(icd)
        k = self.kind[:, None]
        cmd = torch.where(k == KIND_STRAIGHT, c_s, torch.where(k == KIND_A150, c_a,
                          torch.where(k == KIND_DIVE, c_d, torch.zeros_like(c_s))))
        for kind_code, new in ((KIND_STRAIGHT, new_s), (KIND_A150, new_a)):
            m = live & (self.kind == kind_code)
            for name, v in new.items():
                mm = m.view(-1, *([1] * (v.dim() - 1)))
                S[name].copy_(torch.where(mm, v, S[name]))          # in place: CUDA-graph safe
        if not return_flags:
            return cmd
        flags = {k2: v & (self.kind == KIND_A150) for k2, v in fl_a.items()}
        flags.update({k2: v & (self.kind == KIND_DIVE) for k2, v in fl_d.items()})
        return cmd, flags

    # ---------------------------------------------------------- state vectors (tests / ref_record_env layout)
    def state_vector(self, kind: str) -> Tensor:
        """(n, k) in ref_record_env.OPP_STATE_COLS order."""
        S = self.state
        f = lambda x: x.to(self.dtype)
        if kind == "straight":
            return torch.stack([S["prev_roll_err"], S["prev_pitch_err"], S["prev_speed_err"]], 1)
        if kind == "a150":
            return torch.cat([torch.stack([f(S["ground_active"]), f(S["merge_active"]), S["merge_side"],
                                           f(S["extend_ticks"]), f(S["gi_tick_count"]), f(S["has_last"]),
                                           S["last_t"]], 1), S["last_vel"], S["accel"]], 1)
        return torch.zeros((self.n, 0), dtype=self.dtype, device=self.device)

    def set_state_vector(self, kind: str, v: Tensor) -> None:
        S = self.state
        if kind == "straight":
            for j, k in enumerate(("prev_roll_err", "prev_pitch_err", "prev_speed_err")):
                S[k].copy_(v[:, j])
        elif kind == "a150":
            S["ground_active"].copy_(v[:, 0] != 0)
            S["merge_active"].copy_(v[:, 1] != 0)
            S["merge_side"].copy_(v[:, 2])
            S["extend_ticks"].copy_(v[:, 3].long())
            S["gi_tick_count"].copy_(v[:, 4].long())
            S["has_last"].copy_(v[:, 5] != 0)
            S["last_t"].copy_(v[:, 6])
            S["last_vel"].copy_(v[:, 7:10])
            S["accel"].copy_(v[:, 10:13])
