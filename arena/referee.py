"""Pure-function referee: accumulates T_att/T_G/sumP and judges rounds.

Never touches JSBSim. Consumes ``AircraftState`` snapshots + dt so an RL
reward can later import this module directly and be guaranteed to optimize
the same target the competition scores on (docs/arena-spec.md §3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional

import numpy as np

from . import geometry as geo
from .config import ArenaConfig

Reason = Literal["kill", "crash", "collision", "timeout", "void", "g_limit", "out_of_bounds"]
Side = Literal["a", "b"]
_OTHER: Dict[Side, Side] = {"a": "b", "b": "a"}


@dataclass
class AircraftState:
    """Minimal per-tick snapshot the referee needs from one aircraft."""

    pos_ned_m: np.ndarray
    psi_deg: float
    theta_deg: float
    vel_ned_mps: np.ndarray
    alt_m: float
    g: float
    """accelerations/n-pilot-z-norm, raw JSBSim sign convention: empirically
    ~ -1.1 to -1.2 for this f16 model in level flight (not +1.0), and grows
    more negative under a positive-G pull (tighter turn, more lift). The
    announcement's "9G" limit is a magnitude limit on G-force regardless of
    pull/push direction, so the referee compares abs(g), not g itself."""


@dataclass
class SideScore:
    t_att_s: float
    t_g_s: float
    sum_p_dt: float
    sum_p_raw: float
    attack_adv_sum: float
    """Cumulative raw sum of AttackAdvantage_t (the TA-norm*DF term of P_t)
    over the round, kept separate from ``sum_p_raw`` so results can be
    compared column-for-column against host telemetry (docs/host-scoring-
    reverse.md F#2 / R17)."""
    position_adv_sum: float
    """Cumulative raw sum of PositionAdvantage_t (the AA-norm*DF term of
    P_t) over the round; ``sum_p_raw == attack_adv_sum + position_adv_sum``."""
    s_adv: float
    s_kill: float
    s_total: float


@dataclass
class RoundResult:
    winner: Optional[Side]
    reason: Reason
    round_time_s: float
    scores: Dict[Side, SideScore]
    t_kill_s: Optional[float] = None
    bounds_applied: bool = False
    max_g_a: float = 0.0  # max |G| seen this round (see AircraftState.g docstring)
    max_g_b: float = 0.0


class Referee:
    def __init__(self, cfg: ArenaConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.t = 0.0
        self._t_att: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._t_att_streak: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._t_g: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._sum_p_dt: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._sum_p_raw: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._attack_adv_sum: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._position_adv_sum: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._max_g: Dict[Side, float] = {"a": 0.0, "b": 0.0}
        self._done = False

    def attack_time_s(self, side: Side) -> float:
        return self._t_att[side]

    def g_time_s(self, side: Side) -> float:
        return self._t_g[side]

    def max_g_seen(self, side: Side) -> float:
        return self._max_g[side]

    def _s_adv(self, side: Side) -> float:
        cfg = self.cfg
        sum_p = self._sum_p_dt[side] if cfg.p_tick_mode == "dt_weighted" else self._sum_p_raw[side]
        return cfg.w_time * self._t_att[side] - cfg.w_g * self._t_g[side] + cfg.w_pos * sum_p

    def _tiebreak(self) -> Optional[Side]:
        """Higher S_adv wins (R8/R10); exact tie -> None (void)."""
        s_a, s_b = self._s_adv("a"), self._s_adv("b")
        if abs(s_a - s_b) < 1e-9:
            return None
        return "a" if s_a > s_b else "b"

    def _side_score(self, side: Side, t_kill: Optional[float]) -> SideScore:
        cfg = self.cfg
        t_att = self._t_att[side]
        s_adv = self._s_adv(side)
        s_kill = 0.0
        if t_kill is not None and t_att >= cfg.kill_seconds - 1e-9:
            # R15 (2026-10-03 announcement): W_base * (1 + (300 - T_kill) / 300).
            s_kill = cfg.w_base * (1.0 + (cfg.round_seconds - t_kill) / cfg.round_seconds)
        return SideScore(
            t_att_s=t_att,
            t_g_s=self._t_g[side],
            sum_p_dt=self._sum_p_dt[side],
            sum_p_raw=self._sum_p_raw[side],
            attack_adv_sum=self._attack_adv_sum[side],
            position_adv_sum=self._position_adv_sum[side],
            s_adv=s_adv,
            s_kill=s_kill,
            s_total=s_adv + s_kill,
        )

    def _finish(
        self,
        reason: Reason,
        winner: Optional[Side],
        t_kill: Optional[float] = None,
        bounds_applied: bool = False,
    ) -> RoundResult:
        self._done = True
        scores = {side: self._side_score(side, t_kill) for side in ("a", "b")}
        return RoundResult(
            winner=winner,
            reason=reason,
            round_time_s=self.t,
            scores=scores,
            t_kill_s=t_kill,
            bounds_applied=bounds_applied,
            max_g_a=self._max_g["a"],
            max_g_b=self._max_g["b"],
        )

    def _check_bounds(self, state: AircraftState, origin_lat_deg: float, origin_lon_deg: float) -> bool:
        """R13/Q6: only meaningful when cfg.bounds is set. Returns True if inside bounds."""
        b = self.cfg.bounds
        if b is None:
            return True
        alt_ft = state.alt_m / geo.FT2M
        if "alt_min_ft" in b and alt_ft < b["alt_min_ft"]:
            return False
        if "alt_max_ft" in b and alt_ft > b["alt_max_ft"]:
            return False
        return True

    def step(self, state_a: AircraftState, state_b: AircraftState, dt: float) -> Optional[RoundResult]:
        """Advance by dt seconds. Returns RoundResult once the round ends, else None."""
        if self._done:
            raise RuntimeError("Referee already finished this round; call reset() before reusing it")
        cfg = self.cfg
        self.t += dt

        distance_m = float(np.linalg.norm(np.asarray(state_b.pos_ned_m) - np.asarray(state_a.pos_ned_m)))

        ta_a = geo.track_angle_deg(state_a.psi_deg, state_a.theta_deg, state_a.pos_ned_m, state_b.pos_ned_m)
        ta_b = geo.track_angle_deg(state_b.psi_deg, state_b.theta_deg, state_b.pos_ned_m, state_a.pos_ned_m)

        use_attitude = cfg.aa_reference == "attitude"
        aa_a = geo.aspect_angle_deg(
            state_a.pos_ned_m, state_b.pos_ned_m, state_b.vel_ned_mps,
            use_attitude=use_attitude, enemy_psi_deg=state_b.psi_deg, enemy_theta_deg=state_b.theta_deg,
        )
        aa_b = geo.aspect_angle_deg(
            state_b.pos_ned_m, state_a.pos_ned_m, state_a.vel_ned_mps,
            use_attitude=use_attitude, enemy_psi_deg=state_a.psi_deg, enemy_theta_deg=state_a.theta_deg,
        )

        df = geo.distance_factor(distance_m)
        attack_a, position_a = geo.position_advantage(ta_a, aa_a, df, cfg.angle_norm_denom_deg)
        attack_b, position_b = geo.position_advantage(ta_b, aa_b, df, cfg.angle_norm_denom_deg)
        p_a = attack_a + position_a
        p_b = attack_b + position_b
        self._sum_p_dt["a"] += p_a * dt
        self._sum_p_dt["b"] += p_b * dt
        self._sum_p_raw["a"] += p_a
        self._sum_p_raw["b"] += p_b
        self._attack_adv_sum["a"] += attack_a
        self._attack_adv_sum["b"] += attack_b
        self._position_adv_sum["a"] += position_a
        self._position_adv_sum["b"] += position_b

        if abs(state_a.g) > cfg.g_limit:
            self._t_g["a"] += dt
        if abs(state_b.g) > cfg.g_limit:
            self._t_g["b"] += dt
        self._max_g["a"] = max(self._max_g["a"], abs(state_a.g))
        self._max_g["b"] = max(self._max_g["b"], abs(state_b.g))

        min_m = cfg.attack_min_range_ft * geo.FT2M
        max_m = cfg.attack_max_range_ft * geo.FT2M
        in_env_a = abs(ta_a) <= cfg.cone_half_angle_deg and min_m <= distance_m <= max_m
        in_env_b = abs(ta_b) <= cfg.cone_half_angle_deg and min_m <= distance_m <= max_m

        for side, in_env in (("a", in_env_a), ("b", in_env_b)):
            if in_env:
                self._t_att[side] += dt
                self._t_att_streak[side] += dt
            else:
                self._t_att_streak[side] = 0.0

        # --- termination checks (priority: G-instant-loss > collision > crash > kill > timeout;
        #     same-frame order per organizer LINE reply 2026-10-15, docs/arena-spec.md Q32) ---
        if cfg.g_limit_mode == "instant_loss":
            over_a = abs(state_a.g) > cfg.g_limit
            over_b = abs(state_b.g) > cfg.g_limit
            if over_a or over_b:
                winner = self._tiebreak() if (over_a and over_b) else ("b" if over_a else "a")
                return self._finish("g_limit", winner)

        if distance_m < cfg.collision_dist_m:
            winner = self._tiebreak()
            return self._finish("collision", winner)

        crash_a = state_a.alt_m < cfg.crash_alt_m
        crash_b = state_b.alt_m < cfg.crash_alt_m
        if crash_a or crash_b:
            winner = self._tiebreak() if (crash_a and crash_b) else ("b" if crash_a else "a")
            return self._finish("crash", winner)

        att_a = self._t_att_streak["a"] if cfg.kill_requires_continuous else self._t_att["a"]
        att_b = self._t_att_streak["b"] if cfg.kill_requires_continuous else self._t_att["b"]
        kill_a = att_a >= cfg.kill_seconds - 1e-9
        kill_b = att_b >= cfg.kill_seconds - 1e-9
        if kill_a or kill_b:
            winner = self._tiebreak() if (kill_a and kill_b) else ("a" if kill_a else "b")
            return self._finish("kill", winner, t_kill=self.t)

        if self.t >= cfg.round_seconds - 1e-9:
            winner = self._tiebreak()
            reason: Reason = "timeout" if winner is not None else "void"
            return self._finish(reason, winner)

        return None
