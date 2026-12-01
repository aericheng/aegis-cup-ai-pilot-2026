"""6c-1: batched one-on-one rounds on top of the batched F-16 (selfplay/gpu/f16_batch.py).

    duel = DuelBatch(n_games, device, dtype, mode, side_L=SideSpec.from_npz(pathL, guard=True),
                     side_E=SideSpec.from_npz(pathE, guard=True))
    feat_L, feat_E = duel.reset(openings, seat_L)          # openings: OpeningTable.for_seeds(seeds)
    while not duel.done.all():
        feat_L, feat_E, done, info = duel.step(pol_L.act(feat_L), pol_E.act(feat_E))

Batched re-implementation (torch, leading dim = batch, no per-game Python loops) of the CPU round
that ``selfplay/diag6/trace.py`` plays (arena DualSim + Referee, selfplay PolicyAgent + GuardedAgent):

  layer                        CPU original                                  here
  ICD obs (26)                 arena/sim.py DualSim.icd_obs                  icd_from_obs
  aircraft state (referee)     arena/sim.py DualSim.aircraft_state           aircraft_states
  tracker (60 Hz)              selfplay/features.py IcdTracker.update        tracker_update
  observation (44, float32)    selfplay/features.py observe                  features
  action decoding              selfplay/actions.py bins_to_semantic/...      ActionDecoder
  ground guard (60 Hz)         selfplay/guard.py guard_active/pull_up_command  guard_command
  referee (60 Hz)              arena/referee.py Referee.step                 Referee.step (this file)

Aircraft rows: seat a of game g is row g, seat b is row G + g (one F16Batch of 2G aircraft).
``seat_L[g]`` (0 = a, 1 = b) says which seat side L flies in game g.

Numerics (``mode``): "exact" (CPU, float64) evaluates every elementary function through numpy, which
on this machine is bit-identical to the ``math`` module / C runtime used by the CPU code, and every
``np.dot`` / ``np.linalg.norm`` of the CPU code through ``np.matmul`` of stacked 3-vectors (the same
OpenBLAS ddot, which uses FMA); Python ``x ** 2`` through ``np.power(x, 2.0)``.  "fast" uses torch
ops only (CPU or CUDA, float64), no host synchronisation inside a physics step.  Same code path.

A finished round is frozen: both of its aircraft get the F16Batch ``crashed`` flag (F16Batch then
keeps their state and observation), the referee and tracker stop updating it.  ``reset(..., idx=games)``
restarts only those games (F16Batch partial reset; this drops a captured CUDA graph, see duel.md).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from arena import geometry as _geo
from arena.config import ArenaConfig
from selfplay import features as _feat
from selfplay.actions import bins_to_semantic, semantic_to_surfaces
from selfplay.config import ACTION_REPEAT, N_BINS
from selfplay.guard import GuardConfig
from selfplay.gpu.f16_batch import F16Batch
from selfplay.gpu import row0_provider as R0

Tensor = torch.Tensor

DEG2RAD = math.pi / 180.0          # math.radians
RAD2DEG = 180.0 / math.pi          # math.degrees
FT2M = _geo.FT2M                   # 0.3048
FPS2MPS = _feat.FPS2MPS
EARTH_R_M = _feat.EARTH_R_M        # 6378137.0 (features.py and geometry.py use the same value)
assert EARTH_R_M == 6378137.0
CRASH_ALT_M = _feat.CRASH_ALT_M
GUN_MIN_M = _feat.GUN_MIN_M
GUN_MAX_M = _feat.GUN_MAX_M
CONE_DEG = _feat.CONE_DEG
KILL_S = _feat.KILL_S
_EPS = 1e-9                        # geometry._EPS

# ICD order (arena/sim.py OWN_ICD_PROPS + ENEMY_ICD_PROPS)
from arena.sim import ENEMY_ICD_PROPS, OWN_ICD_PROPS  # noqa: E402

# every F16Batch observation key this module reads; all are part of the row-0 values
# (row0_provider.ROW0_NAMES), so nothing stale is read right after a (partial) reset
READ_KEYS = tuple(dict.fromkeys(list(OWN_ICD_PROPS) + ["position/h-sl-meters"]))
assert set(READ_KEYS) <= set(R0.ROW0_NAMES), set(READ_KEYS) - set(R0.ROW0_NAMES)

REASONS = ("", "kill", "crash", "collision", "timeout", "void", "invalid")
R_NONE, R_KILL, R_CRASH, R_COLLISION, R_TIMEOUT, R_VOID, R_INVALID = range(7)


# ------------------------------------------------------------------ numerics
class Ops:
    """Elementary functions in the two modes (see module docstring)."""

    def __init__(self, exact: bool):
        self.exact = bool(exact)

    def _np(self, fn, *xs):
        arrs = [x.detach().numpy() if isinstance(x, Tensor) else x for x in xs]
        with np.errstate(all="ignore"):
            out = fn(*arrs)
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float64))

    def sin(self, x):
        return self._np(np.sin, x) if self.exact else torch.sin(x)

    def cos(self, x):
        return self._np(np.cos, x) if self.exact else torch.cos(x)

    def acos(self, x):
        return self._np(np.arccos, x) if self.exact else torch.acos(x)

    def log10(self, x):
        return self._np(np.log10, x) if self.exact else torch.log10(x)

    def sqrt(self, x):
        return self._np(np.sqrt, x) if self.exact else torch.sqrt(x)

    def pow2(self, x):
        """Python ``x ** 2`` (C pow)."""
        return self._np(lambda a: np.power(a, 2.0), x) if self.exact else x * x

    def dot3(self, a: Tensor, b: Tensor) -> Tensor:
        """``np.dot`` of two 3-vectors per row (OpenBLAS ddot: FMA chain) for (N, 3) inputs."""
        if self.exact:
            an = np.ascontiguousarray(a.detach().numpy(), dtype=np.float64)
            bn = np.ascontiguousarray(b.detach().numpy(), dtype=np.float64)
            return torch.from_numpy(np.ascontiguousarray(np.matmul(an[:, None, :], bn[:, :, None])[:, 0, 0]))
        return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]

    def norm3(self, a: Tensor) -> Tensor:
        """``np.linalg.norm`` of a 3-vector per row."""
        return self.sqrt(self.dot3(a, a))


def clip(x: Tensor, lo: float, hi: float) -> Tensor:
    """selfplay ``_clip``: lo if x < lo else hi if x > hi else x (NaN passes through)."""
    return torch.where(x < lo, lo, torch.where(x > hi, hi, x))


def pymax(a: Tensor, b: float) -> Tensor:
    """Python ``max(a, b)`` for a tensor a and a float b (keeps a unless b > a)."""
    return torch.where(b > a, b, a)


# ------------------------------------------------------------------ ICD and aircraft state
def icd_from_obs(obs: Dict[str, Tensor], partner: Tensor) -> Tensor:
    """(2G, 26) ICD obs of every aircraft (arena/sim.py icd_obs: obs[14] = -n-pilot-z-norm)."""
    own = [obs[p] for p in OWN_ICD_PROPS]
    own[14] = -own[14]
    enemy = [obs[p][partner] for p in ENEMY_ICD_PROPS]
    return torch.stack(own + enemy, dim=1)


def nose_ned(ops: Ops, psi_deg: Tensor, theta_deg: Tensor) -> Tensor:
    """geometry.nose_direction_ned (same formula as features.nose_ned)."""
    ps, th = psi_deg * DEG2RAD, theta_deg * DEG2RAD
    cth = ops.cos(th)
    return torch.stack([cth * ops.cos(ps), cth * ops.sin(ps), -ops.sin(th)], dim=1)


def latlon_to_ned(ops: Ops, lat_deg, lon_deg, alt_m, olat_deg, olon_deg) -> Tensor:
    """geometry.latlon_alt_to_ned_m (origin = seat a's current position)."""
    lat0 = olat_deg * DEG2RAD
    lat = lat_deg * DEG2RAD
    lon = lon_deg * DEG2RAD
    lon0 = olon_deg * DEG2RAD
    dn = (lat - lat0) * EARTH_R_M
    de = (lon - lon0) * EARTH_R_M * ops.cos(lat0)
    return torch.stack([dn, de, -alt_m], dim=1)


def aircraft_states(ops: Ops, obs: Dict[str, Tensor], G: int) -> Dict[str, Tensor]:
    """DualSim.aircraft_state of all 2G aircraft: pos (2G, 3) NED m with origin = the game's seat a,
    psi, theta (deg), vel (2G, 3) m/s, alt_m, g (raw n-pilot-z-norm)."""
    lat, lon = obs["position/lat-gc-deg"], obs["position/long-gc-deg"]
    olat, olon = lat[:G].repeat(2), lon[:G].repeat(2)
    alt_m = obs["position/h-sl-meters"]
    pos = latlon_to_ned(ops, lat, lon, alt_m, olat, olon)
    vel = torch.stack([obs["velocities/v-north-fps"], obs["velocities/v-east-fps"],
                       obs["velocities/v-down-fps"]], dim=1) * FT2M
    return {"pos": pos, "psi": obs["attitude/psi-deg"], "theta": obs["attitude/theta-deg"], "vel": vel,
            "alt_m": alt_m, "g": obs["accelerations/n-pilot-z-norm"]}


# ------------------------------------------------------------------ geometry (arena/geometry.py)
def unit(ops: Ops, v: Tensor) -> Tensor:
    n = ops.norm3(v)
    return torch.where((n < _EPS)[:, None], torch.zeros_like(v), v / n[:, None])


def angle_between_deg(ops: Ops, v1: Tensor, v2: Tensor) -> Tensor:
    u1, u2 = unit(ops, v1), unit(ops, v2)
    small = (ops.norm3(u1) < _EPS) | (ops.norm3(u2) < _EPS)
    c = ops.dot3(u1, u2)
    c = torch.where(c < -1.0, -1.0, torch.where(c > 1.0, 1.0, c))
    ang = ops.acos(c) * RAD2DEG
    return torch.where(small, 0.0, ang)


def track_angle_deg(ops: Ops, psi, theta, own_pos, enemy_pos) -> Tensor:
    return angle_between_deg(ops, nose_ned(ops, psi, theta), enemy_pos - own_pos)


def aspect_angle_att_deg(ops: Ops, own_pos, enemy_pos, enemy_psi, enemy_theta) -> Tensor:
    """geometry.aspect_angle_deg(use_attitude=True)."""
    return angle_between_deg(ops, -nose_ned(ops, enemy_psi, enemy_theta), own_pos - enemy_pos)


def distance_factor(d: Tensor) -> Tensor:
    # explicit dtype: torch.where(cond, scalar, scalar) would be float32
    f = lambda v: torch.full_like(d, v)
    return torch.where(d < 150.0, f(0.1), torch.where(d < 500.0, f(1.2), torch.where(
        d < 1500.0, f(1.0), torch.where(d < 3000.0, f(0.5), f(0.1)))))


def norm_angle_advantage(angle: Tensor, denom: float) -> Tensor:
    a = angle.abs()
    return torch.where(a < 90.0, (denom - a) / denom, 0.0)


# ------------------------------------------------------------------ selfplay/features.py
def _angle_deg_py(ops: Ops, a, b) -> Tensor:
    """features._angle_deg (plain Python sums, no FMA); a, b: 3-tuples of (N,) tensors."""
    na = ops.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    nb = ops.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)
    ang = ops.acos(clip(c, -1.0, 1.0)) * RAD2DEG
    return torch.where((na < 1e-9) | (nb < 1e-9), 0.0, ang)


def _mul(m, v):
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def ned_to_body_matrix(ops: Ops, roll, pitch, yaw):
    ph, th, ps = roll * DEG2RAD, pitch * DEG2RAD, yaw * DEG2RAD
    cph, sph, cth, sth, cps, sps = ops.cos(ph), ops.sin(ph), ops.cos(th), ops.sin(th), ops.cos(ps), ops.sin(ps)
    return ((cth * cps, cth * sps, -sth),
            (sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth),
            (cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth))


def rel_pos_ned_m(ops: Ops, own_lat, own_lon, own_alt_m, e_lat, e_lon, e_alt_m):
    lat0 = own_lat * DEG2RAD
    dn = (e_lat * DEG2RAD - lat0) * EARTH_R_M
    de = (e_lon * DEG2RAD - own_lon * DEG2RAD) * EARTH_R_M * ops.cos(lat0)
    return dn, de, -(e_alt_m - own_alt_m)


def features(ops: Ops, icd: Tensor, t_att_own: Tensor, t_threat: Tensor, t_elapsed: Tensor,
             prev_u: Tensor, round_seconds: float = 300.0, f32: bool = True) -> Tensor:
    """features.observe for every row: icd (N, 26) float64, prev_u (N, 4) -> (N, 44) float32
    (``f32=False``: the float64 values before observe's final float32 cast; for tolerance checks)."""
    c = icd.unbind(1)
    lat, lon, alt_ft, roll, pitch, yaw = c[0], c[1], c[2], c[3], c[4], c[5]
    vn, ve, vd = c[6] * FPS2MPS, c[7] * FPS2MPS, c[8] * FPS2MPS
    p, q, r = c[9], c[10], c[11]
    vt = c[13] * FPS2MPS
    g = c[14]
    alpha, beta = c[18], c[19]
    e_lat, e_lon, e_alt_ft = c[20], c[21], c[22]
    evn, eve, evd = c[23] * FPS2MPS, c[24] * FPS2MPS, c[25] * FPS2MPS

    alt_m = alt_ft * FT2M
    e_alt_m = e_alt_ft * FT2M
    h = alt_m - CRASH_ALT_M
    e_h = e_alt_m - CRASH_ALT_M
    descent = pymax(vd, 0.0)
    tti = torch.where(descent < 0.1, 1.0, clip(pymax(h, 0.0) / descent / 30.0, 0.0, 1.0))

    m = ned_to_body_matrix(ops, roll, pitch, yaw)
    rel = rel_pos_ned_m(ops, lat, lon, alt_m, e_lat, e_lon, e_alt_m)
    d = ops.sqrt(ops.pow2(rel[0]) + ops.pow2(rel[1]) + ops.pow2(rel[2]))
    dd = pymax(d, 1e-6)
    los_b = _mul(m, (rel[0] / dd, rel[1] / dd, rel[2] / dd))
    relv = (evn - vn, eve - ve, evd - vd)
    relv_b = _mul(m, relv)
    ev_b = _mul(m, (evn, eve, evd))
    closure = -(rel[0] * relv[0] + rel[1] * relv[1] + rel[2] * relv[2]) / dd
    ata = ops.acos(clip(los_b[0], -1.0, 1.0)) * RAD2DEG
    threat = _angle_deg_py(ops, (evn, eve, evd), (-rel[0], -rel[1], -rel[2]))
    aa = 180.0 - threat
    rb = _mul(m, rel)
    d2 = pymax(d * d, 1.0)
    w = ((rb[1] * relv_b[2] - rb[2] * relv_b[1]) / d2,
         (rb[2] * relv_b[0] - rb[0] * relv_b[2]) / d2,
         (rb[0] * relv_b[1] - rb[1] * relv_b[0]) / d2)
    pr, pp, py, pt = prev_u.unbind(1)
    one = torch.ones_like(d)
    f = (
        ops.sin(roll * DEG2RAD), ops.cos(roll * DEG2RAD), pitch / 90.0,
        alt_m / 5000.0 - 1.0, clip(h / 500.0, 0.0, 2.0) - 1.0, clip(-vd / 100.0, -3.0, 3.0), tti,
        vt / 200.0 - 1.0,
        clip(p / 3.0, -3.0, 3.0), clip(q / 1.5, -3.0, 3.0), clip(r / 1.0, -3.0, 3.0),
        clip(g / 9.0, -2.0, 2.0), clip(alpha / 20.0, -3.0, 3.0), clip(beta / 10.0, -3.0, 3.0),
        pr, pp, py, 2.0 * pt - 1.0,
        los_b[0], los_b[1], los_b[2],
        clip(ops.log10(pymax(d, 10.0) / 100.0) / 2.0, -0.5, 1.5), clip(d / 3000.0, 0.0, 4.0),
        torch.where((GUN_MIN_M <= d) & (d <= GUN_MAX_M), one, 0.0),
        clip(relv_b[0] / 200.0, -3.0, 3.0), clip(relv_b[1] / 200.0, -3.0, 3.0), clip(relv_b[2] / 200.0, -3.0, 3.0),
        clip(ev_b[0] / 300.0, -3.0, 3.0), clip(ev_b[1] / 300.0, -3.0, 3.0), clip(ev_b[2] / 300.0, -3.0, 3.0),
        clip(closure / 200.0, -3.0, 3.0),
        ata / 180.0, clip(ata / 10.0, 0.0, 1.0), aa / 180.0, 1.0 - clip(threat / 10.0, 0.0, 1.0),
        clip((e_alt_m - alt_m) / 1000.0, -3.0, 3.0), clip(e_h / 500.0, 0.0, 2.0) - 1.0,
        clip(-evd / 100.0, -3.0, 3.0),
        clip(w[0] / 0.3, -3.0, 3.0), clip(w[1] / 0.3, -3.0, 3.0), clip(w[2] / 0.3, -3.0, 3.0),
        clip(t_att_own / KILL_S, 0.0, 1.0), clip(t_threat / KILL_S, 0.0, 2.0),
        clip((round_seconds - t_elapsed) / 300.0, 0.0, 1.0),
    )
    out = torch.stack(f, dim=1)
    return out.to(torch.float32) if f32 else out


def tracker_update(ops: Ops, icd: Tensor, t: Tensor, t_att_own: Tensor, t_threat: Tensor, dt: float,
                   proxy_cone_deg: float) -> Tuple[Tensor, Tensor, Tensor]:
    """features.IcdTracker.update for every row (returns the new t, t_att_own, t_threat_enemy)."""
    c = icd.unbind(1)
    own_alt_m = c[2] * FT2M
    rel = rel_pos_ned_m(ops, c[0], c[1], own_alt_m, c[20], c[21], c[22] * FT2M)
    # cone_geometry((0,0,0), psi, theta, (0,0,0), rel, enemy velocity in fps)
    los = (rel[0] - 0.0, rel[1] - 0.0, rel[2] - 0.0)
    d = ops.sqrt(ops.pow2(los[0]) + ops.pow2(los[1]) + ops.pow2(los[2]))
    nose = nose_ned(ops, c[5], c[4]).unbind(1)
    ata = _angle_deg_py(ops, nose, los)
    threat = _angle_deg_py(ops, (c[23], c[24], c[25]), (-los[0], -los[1], -los[2]))
    in_rng = (GUN_MIN_M <= d) & (d <= GUN_MAX_M)
    t_new = t + dt
    att_new = torch.where((ata <= CONE_DEG) & in_rng, t_att_own + dt, t_att_own)
    thr_new = torch.where((threat <= proxy_cone_deg) & in_rng, t_threat + dt, t_threat)
    return t_new, att_new, thr_new


# ------------------------------------------------------------------ selfplay/guard.py
def guard_command(ops: Ops, icd: Tensor, cfg: GuardConfig) -> Tuple[Tensor, Tensor]:
    """(active (N,) bool, pull-up command (N, 4)) -- guard_active / pull_up_command."""
    from arena.agents.directions import AILERON_ROLL_SIGN, ELEVATOR_PULL_SIGN
    alt_m = icd[:, 2] * FT2M
    v_down = icd[:, 8] * FPS2MPS
    active = (alt_m < cfg.floor_m) | (alt_m - v_down * cfg.look_ahead_s < cfg.floor_m)
    roll_deg, g = icd[:, 3], icd[:, 14]
    target_g = torch.where(roll_deg.abs() > 90.0, torch.full_like(roll_deg, 1.0), torch.full_like(roll_deg, cfg.max_g))
    roll_cmd = clip(cfg.roll_kp * -(roll_deg * DEG2RAD), -1.0, 1.0)
    pull = clip(cfg.g_ff * target_g + cfg.g_kp * (target_g - g), -0.5, 1.0)
    z = torch.zeros_like(alt_m)
    cmd = torch.stack([AILERON_ROLL_SIGN * roll_cmd, ELEVATOR_PULL_SIGN * pull, z, z + 1.0], dim=1)
    return active, cmd


# ------------------------------------------------------------------ selfplay/actions.py
class ActionDecoder:
    """bins -> semantic action and surface command, via tables built with the CPU functions
    themselves (bins_to_semantic / semantic_to_surfaces), so the values are the CPU's bit for bit."""

    def __init__(self, nvec: Sequence[int], throttle_levels: Optional[Sequence[float]], curve: float,
                 device, dtype):
        self.nvec = [int(n) for n in nvec]
        self.throttle_levels = None if throttle_levels is None else tuple(float(x) for x in throttle_levels)
        nmax = max(self.nvec)
        sem = np.full((4, nmax), np.nan)
        srf = np.full((4, nmax), np.nan)
        for ax in range(4):
            for b in range(self.nvec[ax]):
                bins = [N_BINS // 2] * 3 + [0]
                bins[ax] = b
                u = bins_to_semantic(bins, curve, self.throttle_levels)
                s = semantic_to_surfaces(*u)
                sem[ax, b], srf[ax, b] = u[ax], s[ax]
        self.sem = torch.as_tensor(sem, dtype=torch.float64).to(device, dtype)
        self.srf = torch.as_tensor(srf, dtype=torch.float64).to(device, dtype)
        self._ax = torch.arange(4, device=device)

    def __call__(self, bins: Tensor) -> Tuple[Tensor, Tensor]:
        b = bins.long()
        return self.sem[self._ax, b], self.srf[self._ax, b]


# ------------------------------------------------------------------ openings (host_1008)
class OpeningTable:
    """host_1008 openings for seeds, through arena's own draw (arena.sim.plan_host_1008: distance,
    altitude, heading from np.random.default_rng(seed); P2 by the official CalculateCoordinates) and
    row-0 states through Row0Provider (CPU HostPlant build, cached)."""

    def __init__(self, cache_path: Optional[str] = None, verify: bool = True):
        self.cfg = ArenaConfig(round_seconds=300.0, opening_preset="host_1008")
        self.prov = R0.Row0Provider(cache_path=cache_path, verify=verify)

    def plans(self, seed: int):
        from arena.sim import plan_host_1008
        return plan_host_1008(self.cfg, np.random.default_rng(seed))

    @staticmethod
    def ic(plan) -> Dict[str, float]:
        return {"lat_deg": plan.lat_deg, "lon_deg": plan.lon_deg, "alt_ft": plan.alt_ft,
                "psi_deg": plan.psi_deg, "vc_kts": plan.speed_kts}

    def for_seeds(self, seeds: Sequence[int]) -> Dict[str, np.ndarray]:
        """Row-0 dict of 2G aircraft: seat a of every seed, then seat b."""
        pa, pb = zip(*(self.plans(int(s)) for s in seeds))
        init = self.prov.batch([self.ic(p) for p in pa] + [self.ic(p) for p in pb])
        if self.prov.n_built and self.prov.cache_path is not None:
            self.prov.save()
            self.prov.n_built = 0
        return init

    @staticmethod
    def p2_table(cas_kts: float = 340.0) -> Dict[Tuple[int, float], Tuple[float, float]]:
        """P2 (lat, lon) for every (integer heading, distance) of host_1008: 360 x 3 entries."""
        from arena.sim import host_1008_plans
        out = {}
        for psi in range(360):
            for dist in ArenaConfig().init_dist_choices_ft:
                _, pb = host_1008_plans(alt_ft=15000.0, psi_deg=float(psi), dist_ft=float(dist), cas_kts=cas_kts)
                out[(psi, float(dist))] = (pb.lat_deg, pb.lon_deg)
        return out


# ------------------------------------------------------------------ sides
@dataclasses.dataclass
class SideSpec:
    nvec: Tuple[int, ...] = (N_BINS,) * 4
    throttle_levels: Optional[Tuple[float, ...]] = None
    guard: Optional[GuardConfig] = None

    @classmethod
    def from_npz(cls, path, guard: bool = True) -> "SideSpec":
        with np.load(path, allow_pickle=False) as z:
            nvec = tuple(int(n) for n in z["nvec"])
            lv = tuple(float(x) for x in z["throttle_levels"]) if "throttle_levels" in z.files else None
        return cls(nvec, lv, GuardConfig() if guard else None)


# ------------------------------------------------------------------ referee
class RefereeBatch:
    """arena/referee.py Referee for G games at once (penalty G-limit mode, raw_sum P, attitude AA,
    cumulative cone time).  ``step(st, live, bad)`` advances the live games by one physics tick;
    ``st`` = aircraft_states of the 2G aircraft.  Finished games keep their values."""

    FIELDS2 = ("t_att", "t_att_streak", "t_g", "sum_p_dt", "sum_p_raw", "attack_adv", "position_adv", "max_g")

    def __init__(self, ops: Ops, cfg: ArenaConfig, G: int, device, dtype):
        self.ops, self.cfg, self.G, self.dt = ops, cfg, int(G), cfg.dt
        self.device, self.dtype = device, dtype
        self.reset()

    def reset(self, idx=None):
        G, dev = self.G, self.device
        if idx is None:
            self.ref = {k: torch.zeros(G, dtype=self.dtype, device=dev) for k in ("t", "t_kill")}
            for k in self.FIELDS2:
                self.ref[k] = torch.zeros((G, 2), dtype=self.dtype, device=dev)
            self.done = torch.zeros(G, dtype=torch.bool, device=dev)
            self.reason = torch.zeros(G, dtype=torch.long, device=dev)
            self.winner = torch.full((G,), -1, dtype=torch.long, device=dev)
            return
        for v in self.ref.values():
            v[idx] = 0.0
        self.done[idx] = False
        self.reason[idx] = R_NONE
        self.winner[idx] = -1

    def _s_adv(self) -> Tensor:
        c, R = self.cfg, self.ref
        return c.w_time * R["t_att"] - c.w_g * R["t_g"] + c.w_pos * R["sum_p_raw"]

    def _tiebreak(self) -> Tensor:
        s = self._s_adv()
        return torch.where((s[:, 0] - s[:, 1]).abs() < 1e-9, -1, torch.where(s[:, 0] > s[:, 1], 0, 1))

    def step(self, st: Dict[str, Tensor], live: Tensor, bad: Tensor):
        ops, c, R, G, dt = self.ops, self.cfg, self.ref, self.G, self.dt
        R["t"] = torch.where(live, R["t"] + dt, R["t"])
        pa, pb = st["pos"][:G], st["pos"][G:]
        dist = ops.norm3(pb - pa)
        ta_a = track_angle_deg(ops, st["psi"][:G], st["theta"][:G], pa, pb)
        ta_b = track_angle_deg(ops, st["psi"][G:], st["theta"][G:], pb, pa)
        aa_a = aspect_angle_att_deg(ops, pa, pb, st["psi"][G:], st["theta"][G:])
        aa_b = aspect_angle_att_deg(ops, pb, pa, st["psi"][:G], st["theta"][:G])
        df = distance_factor(dist)
        den = c.angle_norm_denom_deg
        att = torch.stack([norm_angle_advantage(ta_a, den) * df, norm_angle_advantage(ta_b, den) * df], 1)
        pos = torch.stack([norm_angle_advantage(aa_a, den) * df, norm_angle_advantage(aa_b, den) * df], 1)
        p = att + pos
        lv = live[:, None]
        R["sum_p_dt"] = torch.where(lv, R["sum_p_dt"] + p * dt, R["sum_p_dt"])
        R["sum_p_raw"] = torch.where(lv, R["sum_p_raw"] + p, R["sum_p_raw"])
        R["attack_adv"] = torch.where(lv, R["attack_adv"] + att, R["attack_adv"])
        R["position_adv"] = torch.where(lv, R["position_adv"] + pos, R["position_adv"])
        gabs = torch.stack([st["g"][:G].abs(), st["g"][G:].abs()], 1)
        R["t_g"] = torch.where(lv & (gabs > c.g_limit), R["t_g"] + dt, R["t_g"])
        R["max_g"] = torch.where(lv, torch.maximum(R["max_g"], gabs), R["max_g"])
        min_m, max_m = c.attack_min_range_ft * FT2M, c.attack_max_range_ft * FT2M
        rng_ok = (min_m <= dist) & (dist <= max_m)
        in_env = torch.stack([(ta_a.abs() <= c.cone_half_angle_deg) & rng_ok,
                              (ta_b.abs() <= c.cone_half_angle_deg) & rng_ok], 1)
        R["t_att"] = torch.where(lv & in_env, R["t_att"] + dt, R["t_att"])
        R["t_att_streak"] = torch.where(lv, torch.where(in_env, R["t_att_streak"] + dt, 0.0), R["t_att_streak"])
        # termination (collision > crash > kill > timeout); a non-finite aircraft ends the round as invalid
        tb = self._tiebreak()
        crash_a = st["alt_m"][:G] < c.crash_alt_m
        crash_b = st["alt_m"][G:] < c.crash_alt_m
        kill = R["t_att"] >= c.kill_seconds - 1e-9
        kill_a, kill_b = kill[:, 0], kill[:, 1]
        reason = torch.full_like(self.reason, R_NONE)
        winner = torch.full_like(self.winner, -1)
        timeout = R["t"] >= c.round_seconds - 1e-9
        # assign from the lowest priority up so the highest priority wins
        reason = torch.where(timeout, torch.where(tb < 0, R_VOID, R_TIMEOUT), reason)
        winner = torch.where(timeout, tb, winner)
        k_any = kill_a | kill_b
        reason = torch.where(k_any, R_KILL, reason)
        winner = torch.where(k_any, torch.where(kill_a & kill_b, tb, torch.where(kill_a, 0, 1)), winner)
        c_any = crash_a | crash_b
        reason = torch.where(c_any, R_CRASH, reason)
        winner = torch.where(c_any, torch.where(crash_a & crash_b, tb, torch.where(crash_a, 1, 0)), winner)
        coll = dist < c.collision_dist_m
        reason = torch.where(coll, R_COLLISION, reason)
        winner = torch.where(coll, tb, winner)
        reason = torch.where(bad, R_INVALID, reason)
        winner = torch.where(bad, -1, winner)
        fin = live & (reason != R_NONE)
        self.reason = torch.where(fin, reason, self.reason)
        self.winner = torch.where(fin, winner, self.winner)
        R["t_kill"] = torch.where(fin & (reason == R_KILL), R["t"], R["t_kill"])
        self.done = self.done | fin
        return fin

    def scores(self) -> Dict[str, Tensor]:
        """Referee._side_score for every game: s_adv, s_kill, s_total (G, 2) (seat order a, b)."""
        c, R = self.cfg, self.ref
        s_adv = self._s_adv()
        has_kill = (self.reason == R_KILL)[:, None] & (R["t_att"] >= c.kill_seconds - 1e-9)
        s_kill = torch.where(has_kill, c.w_base * (1.0 + (c.round_seconds - R["t_kill"][:, None]) / c.round_seconds),
                             0.0)
        return {"s_adv": s_adv, "s_kill": s_kill, "s_total": s_adv + s_kill}


# ------------------------------------------------------------------ the duel
class DuelBatch:
    def __init__(self, n_games: int, device="cpu", dtype=torch.float64, mode: str = "exact",
                 side_L: Optional[SideSpec] = None, side_E: Optional[SideSpec] = None,
                 round_seconds: float = 300.0, action_curve: float = 1.5, proxy_cone_deg: float = 5.0,
                 record: bool = False):
        self.G = int(n_games)
        self.device = torch.device(device)
        self.dtype = dtype
        self.mode = mode
        self.ops = Ops(mode == "exact")
        self.cfg = ArenaConfig(round_seconds=round_seconds, opening_preset="host_1008")
        assert self.cfg.g_limit_mode == "penalty" and self.cfg.p_tick_mode == "raw_sum"
        assert not self.cfg.kill_requires_continuous and self.cfg.aa_reference == "attitude"
        self.dt = self.cfg.dt                         # 1/60, the referee's and the tracker's dt
        self.round_seconds = float(round_seconds)
        self.proxy = float(proxy_cone_deg)
        self.sides = {"L": side_L or SideSpec(), "E": side_E or SideSpec()}
        self.dec = {k: ActionDecoder(s.nvec, s.throttle_levels, action_curve, self.device, dtype)
                    for k, s in self.sides.items()}
        self.sim = F16Batch(2 * self.G, device=self.device, dtype=dtype, mode=mode)
        G2 = 2 * self.G
        self.partner = (torch.arange(G2, device=self.device) + self.G) % G2
        self.record = record
        self.log: List[Dict[str, Tensor]] = []

    # referee state (RefereeBatch)
    ref = property(lambda self: self.rb.ref)
    done = property(lambda self: self.rb.done)
    reason = property(lambda self: self.rb.reason)
    winner = property(lambda self: self.rb.winner)

    def scores(self):
        return self.rb.scores()

    # ---------------------------------------------------------- helpers
    def _z(self, *shape, dtype=None):
        return torch.zeros(shape, dtype=dtype or self.dtype, device=self.device)

    def rows(self, side: str) -> Tensor:
        """(G,) aircraft row of side L or E in every game."""
        g = torch.arange(self.G, device=self.device)
        s = self.seat_L if side == "L" else 1 - self.seat_L
        return g + self.G * s

    def _row_game_mask(self, gmask: Tensor) -> Tensor:
        return gmask.repeat(2)

    # ---------------------------------------------------------- reset
    def reset(self, init: Dict[str, np.ndarray], seat_L, idx=None) -> Tuple[Tensor, Tensor]:
        """init: row-0 dict of the 2B aircraft of the B games being reset (seat a rows, then seat b);
        seat_L: (B,) 0/1.  idx None: all G games (B = G); else (B,) game indices."""
        seat_L = torch.as_tensor(np.asarray(seat_L), dtype=torch.long, device=self.device)
        if idx is None:
            assert seat_L.shape[0] == self.G
            self.sim.reset(init)
            G, G2 = self.G, 2 * self.G
            self.seat_L = seat_L
            self.prev_u = self._z(G2, 4)
            self.prev_u[:, 3] = 0.5
            self.cmd_pol = self._z(G2, 4)
            self.trk_t, self.trk_att, self.trk_thr = self._z(G2), self._z(G2), self._z(G2)
            self.guard_ticks = self._z(G2, dtype=torch.long)
            self.min_alt = torch.full((G2,), float("inf"), dtype=self.dtype, device=self.device)
            self.rb = RefereeBatch(self.ops, self.cfg, G, self.device, self.dtype)
            self.ticks = self._z(G, dtype=torch.long)
            self.n_invalid = 0
            self.log = []
        else:
            gi = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.device)
            rows = torch.cat([gi, gi + self.G])
            self.sim.reset(init, idx=rows)
            self.seat_L = self.seat_L.clone()
            self.seat_L[gi] = seat_L
            self.prev_u[rows] = torch.tensor([0.0, 0.0, 0.0, 0.5], dtype=self.dtype, device=self.device)
            self.cmd_pol[rows] = 0.0
            for name in ("trk_t", "trk_att", "trk_thr"):
                getattr(self, name)[rows] = 0.0
            self.guard_ticks[rows] = 0
            self.min_alt[rows] = float("inf")
            self.rb.reset(gi)
            self.ticks[gi] = 0
        self.L_rows, self.E_rows = self.rows("L"), self.rows("E")
        return self.observe()

    # ---------------------------------------------------------- observation
    def icd(self) -> Tensor:
        return icd_from_obs(self.sim.observe(), self.partner)

    def observe(self) -> Tuple[Tensor, Tensor]:
        """(feat_L, feat_E), each (G, 44) float32: features.observe of the current tick."""
        f = features(self.ops, self.icd(), self.trk_att, self.trk_thr, self.trk_t, self.prev_u,
                     self.round_seconds)
        return f[self.L_rows], f[self.E_rows]

    # ---------------------------------------------------------- one decision step
    def step(self, bins_L: Tensor, bins_E: Tensor, observe: bool = True, cmd_hook=None,
             guard_rows: Optional[Tensor] = None, tick_hook=None, track: bool = True):
        """Apply the decisions of both sides at this 10 Hz tick and advance 6 physics steps.
        Rounds that end inside the 6 steps stop at their last step (frozen afterwards).

        6c-2 options (defaults = the 6c-1 behaviour): ``observe=False`` skips the final features
        (returns None for them; selfplay/gpu/duel_env.py computes them after its masked reset);
        ``cmd_hook(duel, icd, j, live_r) -> (mask (2G,) bool, cmd (2G, 4))`` replaces the held policy
        command of the masked aircraft at physics tick j (before the guard), e.g. a scripted opponent
        that runs at 60 Hz.

        6c-3 options (selfplay/gpu/train_env.py): ``guard_rows`` (2G,) bool -- the aircraft the ground
        guard may take over, per row (default: every row of a side whose SideSpec has a guard); the one
        GuardConfig is side L's (or E's).  ``tick_hook(duel, st, live_g, fin)`` is called after the referee
        at every physics tick (st = aircraft_states of that tick).  ``track=False`` skips the IcdTracker."""
        ops, G = self.ops, self.G
        uL, cL = self.dec["L"](bins_L.to(self.device))
        uE, cE = self.dec["E"](bins_E.to(self.device))
        live_g = ~self.done
        live_r = live_g.repeat(2)
        # decision: prev_u and the held policy command of the live games' aircraft
        u = self.prev_u.clone()
        cmd = self.cmd_pol.clone()
        u[self.L_rows], u[self.E_rows] = uL, uE
        cmd[self.L_rows], cmd[self.E_rows] = cL, cE
        self.prev_u = torch.where(live_r[:, None], u, self.prev_u)
        self.cmd_pol = torch.where(live_r[:, None], cmd, self.cmd_pol)
        if guard_rows is None:
            guard_rows = self._z(2 * G, dtype=torch.bool)
            gcfg = {}
            for k, rows in (("L", self.L_rows), ("E", self.E_rows)):
                if self.sides[k].guard is not None:
                    guard_rows.index_fill_(0, rows, True)   # (no host scalar copy: CUDA-graph safe)
                    gcfg[k] = self.sides[k].guard
            if gcfg and len({dataclasses.astuple(v) for v in gcfg.values()}) != 1:
                raise NotImplementedError("both sides' guards must use the same GuardConfig")
            gc = next(iter(gcfg.values())) if gcfg else None
        else:
            gc = self.sides["L"].guard or self.sides["E"].guard
            if gc is None:
                raise ValueError("guard_rows given but neither side has a GuardConfig")
        fins = self._z(G, dtype=torch.bool)
        for j in range(ACTION_REPEAT):
            live_g = ~self.done
            live_r = live_g.repeat(2)
            icd = self.icd()
            held = self.cmd_pol
            if cmd_hook is not None:
                h_mask, h_cmd = cmd_hook(self, icd, j, live_r)
                held = torch.where(h_mask[:, None], h_cmd.to(self.dtype), held)
            if gc is not None:
                g_act, g_cmd = guard_command(ops, icd, gc)
                g_act = g_act & guard_rows & live_r
                exe = torch.where(g_act[:, None], g_cmd, held)
            else:
                g_act = self._z(2 * G, dtype=torch.bool)
                exe = held
            self.guard_ticks = self.guard_ticks + g_act.long()
            if self.record and j == 0:
                self._record(icd, g_act, exe)
            # (i) commands: finite and inside the stick / throttle range (a no-op for valid commands)
            exe = torch.nan_to_num(exe, nan=0.0, posinf=0.0, neginf=0.0)
            exe = torch.cat([exe[:, :3].clamp(-1.0, 1.0), exe[:, 3:].clamp(0.0, 1.0)], 1)
            # finished rounds are frozen by the F16Batch crashed flag
            # (in place: with a captured CUDA graph the flag is the graph's static buffer)
            self.sim.state["crashed"].logical_or_(~live_r)
            self.sim.step(exe)
            obs = self.sim.observe()
            st = aircraft_states(ops, obs, G)
            self.min_alt = torch.where(live_r, torch.minimum(self.min_alt, st["alt_m"]), self.min_alt)
            bad_r = self.sim.state["bad"]
            bad = bad_r[:G] | bad_r[G:]
            fin = self.rb.step(st, live_g, bad)
            fins = fins | fin
            self.ticks = self.ticks + live_g.long()
            if tick_hook is not None:
                tick_hook(self, st, live_g, fin)
            if track:
                # tracker update of the next tick, for the rounds still running
                still = (live_g & ~fin).repeat(2)
                t, a, th = tracker_update(ops, self.icd(), self.trk_t, self.trk_att, self.trk_thr, self.dt,
                                          self.proxy)
                self.trk_t = torch.where(still, t, self.trk_t)
                self.trk_att = torch.where(still, a, self.trk_att)
                self.trk_thr = torch.where(still, th, self.trk_thr)
            if self.mode == "exact" and bool(self.done.all()):
                break
        self.n_invalid = int((self.reason == R_INVALID).sum()) if self.mode == "exact" else self.n_invalid
        if not observe:
            return None, None, self.done, {"finished": fins}
        fL, fE = self.observe()
        return fL, fE, self.done.clone(), {"finished": fins}

    # ---------------------------------------------------------- recording (tests)
    def _record(self, icd: Tensor, g_act: Tensor, exe: Tensor):
        """trace.py's 10 Hz sample of every game at a decision tick (before the step)."""
        st = aircraft_states(self.ops, self.sim.observe(), self.G)
        ata = track_angle_deg(self.ops, st["psi"], st["theta"], st["pos"], st["pos"][self.partner])
        G = self.G
        t_att = torch.cat([self.ref["t_att"][:, 0], self.ref["t_att"][:, 1]])
        side = torch.stack([icd[:, 2] * 0.3048, icd[:, 3], icd[:, 4], icd[:, 5], icd[:, 6] * 0.3048,
                            icd[:, 7] * 0.3048, icd[:, 8] * 0.3048, icd[:, 9], icd[:, 10], icd[:, 11],
                            icd[:, 13] * 0.3048, icd[:, 14], icd[:, 18], ata, t_att, g_act.to(self.dtype)], 1)
        side = torch.cat([side, exe], 1)                                  # (2G, 20) = trace SIDE_COLS
        L, E = self.L_rows, self.E_rows
        rel = st["pos"][E] - st["pos"][L]
        d = self.ops.norm3(rel)
        row = torch.cat([self.ref["t"][:, None], side[L], side[E], d[:, None], rel,
                         self.cmd_pol[L, 3:4], self.cmd_pol[E, 3:4]], 1)  # (G, 47) = trace COLS
        self.log.append({"S": row.detach().cpu(), "live": (~self.done).detach().cpu()})

    # ---------------------------------------------------------- results
    def results(self) -> Dict[str, Tensor]:
        """trace.py result fields of every game, from L's view (tensors of shape (G,))."""
        G = self.G
        idx = torch.arange(G, device=self.device)
        sL, sE = self.seat_L, 1 - self.seat_L
        sc = self.rb.scores()["s_total"]
        obs = self.sim.observe()
        alt = obs["position/h-sl-meters"]
        fin_L, fin_E = alt[self.L_rows], alt[self.E_rows]
        res = torch.where(self.winner == sL, 1, torch.where(self.winner == sE, -1, 0))
        crash = self.reason == R_CRASH
        return {
            "result": res, "reason": self.reason,
            "kill": (self.reason == R_KILL) & (res == 1), "killed": (self.reason == R_KILL) & (res == -1),
            "learner_crashed": crash & (fin_L < self.cfg.crash_alt_m),
            "enemy_crashed": crash & (fin_E < self.cfg.crash_alt_m),
            "collision": self.reason == R_COLLISION,
            "min_alt_learner_m": self.min_alt[self.L_rows], "min_alt_enemy_m": self.min_alt[self.E_rows],
            "length_s": self.ref["t"],
            "t_att_learner": self.ref["t_att"][idx, sL], "t_att_enemy": self.ref["t_att"][idx, sE],
            "s_learner": sc[idx, sL], "s_enemy": sc[idx, sE],
            "guard_s": self.guard_ticks[self.L_rows].to(self.dtype) / self.cfg.sim_hz,
            "guard_s_enemy": self.guard_ticks[self.E_rows].to(self.dtype) / self.cfg.sim_hz,
            "final_alt_l": fin_L, "final_alt_e": fin_E, "ticks": self.ticks,
        }
