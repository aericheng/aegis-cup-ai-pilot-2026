"""6c-2 B: batched per-decision reward of ``selfplay.env.SelfPlayEnv`` (total and the nine ``rp_*`` parts).

    rb = RewardBatch(env_cfg.reward, mode="exact")               # same RewardConfig fields as the CPU env
    state = rb.init_state(st0, acc0, seat_L)                      # at reset (st0: seat-ordered states)
    reward, parts, state = rb.step(state, st1, acc1, n_ticks, done, reason, winner, s_total, seat_L, progress)

Pure functions + explicit state.  The only cross-step quantities of the CPU reward are listed in
``RewardState``: the shaping potential of the previous step (``env._phi``) and the referee accumulators at
the start of the step (``t_att0`` / ``t_g0`` / ``p0`` of ``env.step``).  Everything else is a function of
the step's inputs:

* ``st`` -- both aircraft after the step, seat order (a, b), referee frame (``arena.sim.aircraft_state``,
  origin = seat a's current lat/lon): ``pos`` (G, 2, 3) m, ``vel`` (G, 2, 3) m/s, ``psi`` / ``theta`` (G, 2)
  deg, ``alt_m`` (G, 2).  ``states_from_duel`` converts ``DuelBatch``'s (2G, ...) ``aircraft_states``.
* ``acc`` -- referee accumulators, seat order: ``t_att``, ``t_g``, ``sum_p_dt`` (G, 2) (``DuelBatch.ref``).
* ``n_ticks`` (G,) physics ticks of the step (6 unless the round ended inside it), ``done`` (G,) the round
  ended in this step, ``reason`` / ``winner`` (DuelBatch codes), ``s_total`` (G, 2) the referee's final
  scores (``DuelBatch.scores()["s_total"]``), ``seat_L`` (G,) 0 = a / 1 = b, ``progress`` (G,) or float, the
  global env-step count (``SelfPlayEnv.set_progress``) that drives the pursuit-scale curriculum.

Numerics: ``mode="exact"`` (CPU float64) reproduces the CPU env bit for bit -- elementary functions through
numpy / the C runtime, Python ``x ** 2`` through ``np.power(x, 2.0)``, ``math.tanh`` through the math module
itself (numpy's tanh differs in the last bit for ~19 % of arguments on this machine), and every expression
in the CPU order.  ``mode="fast"`` uses torch ops only (any device), no host synchronisation.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from selfplay.config import ACTION_REPEAT, REWARD_PART_NAMES, RewardConfig
from selfplay.features import CRASH_ALT_M

Tensor = torch.Tensor
DEG2RAD = math.pi / 180.0          # math.radians
RAD2DEG = 180.0 / math.pi          # math.degrees
DT = 1.0 / 60.0                    # ArenaConfig().dt = env.dt

# DuelBatch result codes (selfplay/gpu/duel_batch.py REASONS; tests assert they agree)
REASONS = ("", "kill", "crash", "collision", "timeout", "void", "invalid")
R_NONE, R_KILL, R_CRASH, R_COLLISION, R_TIMEOUT, R_VOID, R_INVALID = range(7)
PART_INDEX = {n: i for i, n in enumerate(REWARD_PART_NAMES)}


# ------------------------------------------------------------------ numerics
class Num:
    """Elementary functions in the two modes.  exact: CPU tensors only, values computed by numpy (C runtime)
    or, where numpy is not bit-identical to the ``math`` module, by the ``math`` function itself applied
    element-wise; fast: torch."""

    def __init__(self, exact: bool):
        self.exact = bool(exact)

    @staticmethod
    def _np(fn, *xs) -> Tensor:
        arrs = [x.detach().numpy() if isinstance(x, Tensor) else x for x in xs]
        with np.errstate(all="ignore"):
            out = fn(*arrs)
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float64))

    @staticmethod
    def _py(fn, nin: int, *xs) -> Tensor:
        """``math.<fn>`` element-wise (exact Python semantics)."""
        arrs = [x.detach().numpy() if isinstance(x, Tensor) else x for x in xs]
        out = np.frompyfunc(fn, nin, 1)(*arrs)
        return torch.from_numpy(np.ascontiguousarray(np.asarray(out, dtype=np.float64)))

    def sin(self, x):
        return self._np(np.sin, x) if self.exact else torch.sin(x)

    def cos(self, x):
        return self._np(np.cos, x) if self.exact else torch.cos(x)

    def acos(self, x):
        return self._np(np.arccos, x) if self.exact else torch.acos(x)

    def atan2(self, y, x):
        return self._np(np.arctan2, y, x) if self.exact else torch.atan2(y, x)

    def sqrt(self, x):
        return self._np(np.sqrt, x) if self.exact else torch.sqrt(x)

    def exp(self, x):
        return self._np(np.exp, x) if self.exact else torch.exp(x)

    def tanh(self, x):
        """``math.tanh``."""
        return self._py(math.tanh, 1, x) if self.exact else torch.tanh(x)

    def hypot(self, x, y):
        """``math.hypot`` (CPython's own algorithm; neither numpy nor torch match it bit for bit)."""
        return self._py(math.hypot, 2, x, y) if self.exact else torch.hypot(x, y)

    def pow2(self, x):
        """Python ``x ** 2`` on a float / np.float64 (C ``pow``; not always equal to ``x * x``)."""
        return self._np(lambda a: np.power(a, 2.0), x) if self.exact else x * x

    def sign(self, x):
        return torch.sign(x)

    # ---- BLAS (numpy small-vector / matrix ops of the CPU code) ----
    def dot(self, a: Tensor, b: Tensor) -> Tensor:
        """``np.dot`` of two n-vectors per row ((N, n) inputs): OpenBLAS ddot (FMA) in exact mode."""
        if self.exact:
            an = np.ascontiguousarray(a.detach().numpy(), dtype=np.float64)
            bn = np.ascontiguousarray(b.detach().numpy(), dtype=np.float64)
            return torch.from_numpy(np.ascontiguousarray(np.matmul(an[:, None, :], bn[:, :, None])[:, 0, 0]))
        return (a * b).sum(-1)

    def norm(self, a: Tensor) -> Tensor:
        """``np.linalg.norm`` of an n-vector per row (sqrt of ddot)."""
        return self.sqrt(self.dot(a, a))

    def matmul(self, a: Tensor, b: Tensor) -> Tensor:
        """``a @ b`` per row for stacked small matrices (N, n, m) @ (N, m, k) (OpenBLAS gemm / gemv)."""
        if self.exact:
            an = np.ascontiguousarray(a.detach().numpy(), dtype=np.float64)
            bn = np.ascontiguousarray(b.detach().numpy(), dtype=np.float64)
            return torch.from_numpy(np.ascontiguousarray(np.matmul(an, bn)))
        return torch.matmul(a, b)


def clip(x: Tensor, lo: float, hi: float) -> Tensor:
    """selfplay ``_clip`` / ``np.clip`` on a scalar: lo if x < lo else hi if x > hi else x."""
    return torch.where(x < lo, torch.full_like(x, lo), torch.where(x > hi, torch.full_like(x, hi), x))


def pymax(a: Tensor, b) -> Tensor:
    """Python ``max(a, b)``: a unless b > a."""
    b = b if isinstance(b, Tensor) else torch.full_like(a, b)
    return torch.where(b > a, b, a)


def pymin(a: Tensor, b) -> Tensor:
    """Python ``min(a, b)``: a unless b < a."""
    b = b if isinstance(b, Tensor) else torch.full_like(a, b)
    return torch.where(b < a, b, a)


def full(like: Tensor, v: float) -> Tensor:
    return torch.full_like(like, v)


# ------------------------------------------------------------------ geometry (selfplay/features.py)
def nose_ned(num: Num, psi_deg: Tensor, theta_deg: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """features.nose_ned."""
    ps, th = psi_deg * DEG2RAD, theta_deg * DEG2RAD
    cth = num.cos(th)
    return cth * num.cos(ps), cth * num.sin(ps), -num.sin(th)


def angle_deg(num: Num, a, b) -> Tensor:
    """features._angle_deg (plain sums, no FMA); a, b: 3-tuples of (N,) tensors."""
    na = num.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    nb = num.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)
    ang = num.acos(clip(c, -1.0, 1.0)) * RAD2DEG
    return torch.where((na < 1e-9) | (nb < 1e-9), torch.zeros_like(ang), ang)


def cone_geometry(num: Num, own_pos: Tensor, own_psi: Tensor, own_theta: Tensor, e_pos: Tensor, e_vel: Tensor):
    """features.cone_geometry -> (distance_m, ATA_nose_deg, enemy_threat_proxy_deg); pos / vel (N, 3)."""
    los = (e_pos[:, 0] - own_pos[:, 0], e_pos[:, 1] - own_pos[:, 1], e_pos[:, 2] - own_pos[:, 2])
    d = num.sqrt(num.pow2(los[0]) + num.pow2(los[1]) + num.pow2(los[2]))
    ata = angle_deg(num, nose_ned(num, own_psi, own_theta), los)
    threat = angle_deg(num, (e_vel[:, 0], e_vel[:, 1], e_vel[:, 2]), (-los[0], -los[1], -los[2]))
    return d, ata, threat


def low_altitude_danger(num: Num, alt_m: Tensor, vd_mps: Tensor, threshold_m: float, descent_scale_mps: float,
                        tti_horizon_s: float) -> Tensor:
    """features.low_altitude_danger, in [0, 2]."""
    h = alt_m - CRASH_ALT_M
    low = clip((threshold_m - h) / threshold_m, 0.0, 1.0)
    descent = pymax(vd_mps, 0.0)
    desc = clip(descent / descent_scale_mps, 0.0, 1.0)
    tti_f = torch.where(descent > 0.1, clip(1.0 - (pymax(h, 0.0) / descent) / tti_horizon_s, 0.0, 1.0),
                        torch.zeros_like(h))
    return low * (0.25 + 0.75 * desc) + tti_f


# ------------------------------------------------------------------ inputs / state
def states_from_duel(st: Dict[str, Tensor], G: int) -> Dict[str, Tensor]:
    """DuelBatch ``aircraft_states`` (rows: seat a = g, seat b = G + g) -> seat-ordered (G, 2, ...)."""
    pair = lambda x: torch.stack([x[:G], x[G:]], 1)
    return {"pos": pair(st["pos"]), "vel": pair(st["vel"]), "psi": pair(st["psi"]),
            "theta": pair(st["theta"]), "alt_m": pair(st["alt_m"])}


def acc_from_duel(ref: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """DuelBatch.ref -> the accumulators the reward reads (copies, seat order)."""
    return {k: ref[k].clone() for k in ("t_att", "t_g", "sum_p_dt")}


@dataclasses.dataclass
class RewardState:
    """The cross-step quantities of SelfPlayEnv's reward (per game)."""
    phi: Tensor                      # (G,) env._phi: shaping potential after the previous step (0 once done)
    t_att0: Tensor                   # (G, 2) referee cone time at the start of the step
    t_g0: Tensor                     # (G, 2) referee time above the G limit at the start of the step
    p0: Tensor                       # (G, 2) referee sum_p_dt at the start of the step

    def update_(self, mask: Tensor, other: "RewardState") -> "RewardState":
        """In place: take ``other`` on the games in mask (static buffers for a captured CUDA graph)."""
        m1, m2 = mask, mask[:, None]
        self.phi.copy_(torch.where(m1, other.phi, self.phi))
        for k in ("t_att0", "t_g0", "p0"):
            getattr(self, k).copy_(torch.where(m2, getattr(other, k), getattr(self, k)))
        return self

    def where(self, mask: Tensor, other: "RewardState") -> "RewardState":
        """Per game: ``other`` where mask, else self (e.g. merge in freshly reset games)."""
        m1, m2 = mask, mask[:, None]
        return RewardState(torch.where(m1, other.phi, self.phi), torch.where(m2, other.t_att0, self.t_att0),
                           torch.where(m2, other.t_g0, self.t_g0), torch.where(m2, other.p0, self.p0))


def _pick(x: Tensor, seat: Tensor) -> Tensor:
    """x (G, 2, ...) -> x[g, seat[g]]."""
    return x[torch.arange(x.shape[0], device=x.device), seat]


class RewardBatch:
    def __init__(self, rc: Optional[RewardConfig] = None, mode: str = "exact", crash_alt_m: float = CRASH_ALT_M,
                 dt: float = DT):
        self.rc = rc or RewardConfig()
        self.mode = mode
        self.num = Num(mode == "exact")
        self.crash_alt_m = float(crash_alt_m)
        self.dt = float(dt)

    # ---- pieces (env.py helpers) ----
    def geometry(self, st: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """env._geometry: d, ATA and threat proxy of both seats ((G,) each, seat order a, b)."""
        num = self.num
        pa, pb = st["pos"][:, 0], st["pos"][:, 1]
        d, ata_a, thr_a = cone_geometry(num, pa, st["psi"][:, 0], st["theta"][:, 0], pb, st["vel"][:, 1])
        _, ata_b, thr_b = cone_geometry(num, pb, st["psi"][:, 1], st["theta"][:, 1], pa, st["vel"][:, 0])
        return {"d": d, "ata": torch.stack([ata_a, ata_b], 1), "thr": torch.stack([thr_a, thr_b], 1)}

    def range_soft(self, d: Tensor, center: float, width: float) -> Tensor:
        """env._range_soft: exp(-((d - center) / width) ** 2)."""
        return self.num.exp(-self.num.pow2((d - center) / width))

    def potential(self, st: Dict[str, Tensor], seat_L: Tensor, geom: Optional[Dict[str, Tensor]] = None) -> Tensor:
        """env._potential (Phi of the learner), (G,)."""
        rc, num = self.rc, self.num
        g = geom or self.geometry(st)
        seat_E = 1 - seat_L
        ata_l, ata_e = _pick(g["ata"], seat_L), _pick(g["ata"], seat_E)
        rs = self.range_soft(g["d"], rc.range_center_m, rc.range_width_m)
        phi = rc.w_angle * (ata_e - ata_l) / 180.0
        phi = phi + rc.w_aim * rs * (num.exp(-ata_l / rc.aim_scale_deg) - num.exp(-ata_e / rc.aim_scale_deg))
        phi = phi + rc.w_range * rs * (num.pow2(1.0 - ata_l / 180.0) - num.pow2(1.0 - ata_e / 180.0))
        alt_l, vd_l = _pick(st["alt_m"], seat_L), _pick(st["vel"], seat_L)[:, 2]
        phi = phi - rc.w_low * low_altitude_danger(num, alt_l, vd_l, rc.low_alt_threshold_m,
                                                   rc.low_descent_scale_mps, rc.low_tti_horizon_s)
        return phi

    def pursuit_scale_deg(self, progress: Union[Tensor, float], like: Tensor) -> Tensor:
        """env.pursuit_scale_deg for every game (progress = global env steps)."""
        rc = self.rc
        p = progress if isinstance(progress, Tensor) else torch.full_like(like, float(progress))
        p = p.to(like.dtype)
        f = pymin(pymax(p / max(rc.pursuit_anneal_steps, 1.0), 0.0), 1.0)
        return rc.pursuit_scale_start_deg + f * (rc.pursuit_scale_end_deg - rc.pursuit_scale_start_deg)

    def pursuit_term(self, g: Dict[str, Tensor], seat_L: Tensor, progress) -> Tensor:
        """env._pursuit_term: aim_c(own) - aim_c(enemy), in [-1, 1]."""
        rc, num = self.rc, self.num
        rs = self.range_soft(pymax(g["d"], rc.range_center_m), rc.range_center_m, rc.pursuit_range_width_m)
        sc = self.pursuit_scale_deg(progress, g["d"])
        ata_l, ata_e = _pick(g["ata"], seat_L), _pick(g["ata"], 1 - seat_L)
        return rs * (num.exp(-ata_l / sc) - num.exp(-ata_e / sc))

    def terminal_reward(self, reason: Tensor, winner: Tensor, s_total: Tensor, seat_L: Tensor,
                        alt_m: Tensor) -> Tuple[Tensor, Tensor]:
        """env._terminal_reward -> (r, learner_crashed); meaningful where the round ended.  ``invalid`` (a
        batch-only outcome, non-finite aircraft) gets 0."""
        rc, num = self.rc, self.num
        z = torch.zeros_like(s_total[:, 0])
        seat_E = 1 - seat_L
        coll = reason == R_COLLISION
        tmo = (reason == R_TIMEOUT) | (reason == R_VOID)
        win = winner == seat_L
        lose = winner == seat_E
        crash = reason == R_CRASH
        kill = reason == R_KILL
        r_coll = 0.0 - full(z, rc.w_collision)
        ds = _pick(s_total, seat_L) - _pick(s_total, seat_E)
        r_tmo = 0.0 + rc.w_timeout * (0.5 * num.sign(ds) + 0.5 * num.tanh(ds / rc.timeout_score_scale))
        r_win = 0.0 + rc.w_win * torch.where(crash, full(z, rc.enemy_crash_win_scale), full(z, 1.0))
        r_win = r_win + torch.where(kill, full(z, rc.w_kill), z)
        r_lose = 0.0 - full(z, rc.w_win)
        r = torch.where(coll, r_coll, torch.where(tmo, r_tmo, torch.where(win, r_win, torch.where(lose, r_lose, z))))
        crashed = crash & (_pick(alt_m, seat_L) < self.crash_alt_m)
        r = torch.where(crashed, r - rc.w_crash, r)
        r = torch.where(reason == R_INVALID, z, r)
        return r, crashed

    # ---- state ----
    def init_state(self, st0: Dict[str, Tensor], acc0: Dict[str, Tensor], seat_L: Tensor) -> RewardState:
        """env.reset: Phi of the opening, accumulators at the start of the first step."""
        return RewardState(self.potential(st0, seat_L), acc0["t_att"].clone(), acc0["t_g"].clone(),
                           acc0["sum_p_dt"].clone())

    # ---- one decision step ----
    def step(self, state: RewardState, st: Dict[str, Tensor], acc: Dict[str, Tensor], n_ticks: Tensor,
             done: Tensor, reason: Tensor, winner: Tensor, s_total: Tensor, seat_L: Tensor, progress
             ) -> Tuple[Tensor, Tensor, RewardState]:
        """env.step's reward for every game -> (reward (G,), parts (G, 9) in REWARD_PART_NAMES order, new
        state).  Games that are already over before this step should be masked by the caller."""
        rc, num, dt = self.rc, self.num, self.dt
        seat_E = 1 - seat_L
        z = torch.zeros_like(state.phi)
        nt = n_ticks.to(z.dtype)
        parts = [z] * len(REWARD_PART_NAMES)

        d_att_l = _pick(acc["t_att"], seat_L) - _pick(state.t_att0, seat_L)
        d_att_e = _pick(acc["t_att"], seat_E) - _pick(state.t_att0, seat_E)
        cone = rc.w_cone * (d_att_l - d_att_e) / 3.0
        g_over = rc.w_g_over * (_pick(acc["t_g"], seat_L) - _pick(state.t_g0, seat_L))
        reward = cone
        reward = reward - g_over
        parts[PART_INDEX["cone"]] = cone
        parts[PART_INDEX["g_over"]] = -g_over
        if rc.w_pos_dense:
            pd = rc.w_pos_dense * ((_pick(acc["sum_p_dt"], seat_L) - _pick(state.p0, seat_L))
                                   - (_pick(acc["sum_p_dt"], seat_E) - _pick(state.p0, seat_E)))
            reward = reward + pd
            parts[PART_INDEX["pos_dense"]] = pd

        # terminal branch
        r_term, _ = self.terminal_reward(reason, winner, s_total, seat_L, st["alt_m"])
        reward_d = reward + r_term
        # running branch
        g = self.geometry(st)
        phi_run = self.potential(st, seat_L, g)
        live = ~done
        rn = reward
        if rc.w_pursuit:
            x = rc.w_pursuit * nt * dt * self.pursuit_term(g, seat_L, progress)
            rn = rn + x
            parts[PART_INDEX["pursuit"]] = torch.where(live, x, z)
        if rc.w_prox:
            one_minus = 1.0 - g["d"] / rc.prox_m
            x = rc.w_prox * nt * dt * torch.where(one_minus > 0.0, one_minus, z)
            rn = rn - x
            parts[PART_INDEX["prox"]] = torch.where(live, -x, z)
        if rc.w_alt:
            dang = low_altitude_danger(num, _pick(st["alt_m"], seat_L), _pick(st["vel"], seat_L)[:, 2],
                                       rc.alt_threshold_m, rc.low_descent_scale_mps, rc.low_tti_horizon_s)
            x = rc.w_alt * nt * dt * dang
            rn = rn - x
            parts[PART_INDEX["alt"]] = torch.where(live, -x, z)
        if rc.w_idle:
            ata_l, ata_e = _pick(g["ata"], seat_L), _pick(g["ata"], seat_E)
            idle = pymin(ata_l, ata_e) > rc.idle_ata_deg
            x = rc.w_idle * nt * dt
            rn = torch.where(idle, rn - x, rn)
            parts[PART_INDEX["idle"]] = torch.where(live & idle, -x, z)
        reward = torch.where(done, reward_d, rn)
        parts[PART_INDEX["terminal"]] = torch.where(done, r_term, z)
        phi_new = torch.where(done, z, phi_run)
        shaping = rc.gamma * phi_new - state.phi
        reward = reward + shaping
        parts[PART_INDEX["shaping"]] = shaping
        new_state = RewardState(phi_new, acc["t_att"].clone(), acc["t_g"].clone(), acc["sum_p_dt"].clone())
        return reward, torch.stack(parts, 1), new_state
