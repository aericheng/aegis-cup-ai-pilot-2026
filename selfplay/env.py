"""SelfPlayEnv: one learner seat vs. one sampled opponent, arena physics and rules.

* Physics: ``arena.sim.DualSim`` (JSBSim 1.3.1 F-16, 60 Hz) -- the arena's
  HOST-parity plant, unmodified.
* Rules: ``arena.referee.Referee`` stepped every 60 Hz tick (cone time,
  kill, crash, collision, timeout, 9 G penalty) -- the episode ends exactly
  when the competition round would.
* Decision: 10 Hz; each ``step`` holds the learner's command for 6 ticks.
  Scripted opponents act every tick (as in a real round); snapshot
  opponents decide every 6 ticks through the same observation code as the
  learner.
"""
from __future__ import annotations

import dataclasses
import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from arena.config import ArenaConfig
from arena.referee import AircraftState, Referee, RoundResult
from arena.agents.base import InitInfo
from arena.sim import DualSim, init_infos

from .actions import bins_to_semantic, semantic_to_surfaces, throttle_table
from .config import ACTION_REPEAT, N_BINS, REWARD_PART_NAMES, EnvConfig
from .features import OBS_DIM, cone_geometry, in_gun_envelope, low_altitude_danger, observe
from .guard import GuardConfig, guard_command
from .opponents import build_scripted
from .policy import NumpyPolicy

SIDES = ("a", "b")
OTHER = {"a": "b", "b": "a"}
NEUTRAL_U = (0.0, 0.0, 0.0, 0.5)


def make_init_infos(sim: DualSim, cfg: ArenaConfig, plan_a, plan_b) -> Tuple[InitInfo, InitInfo]:
    """InitInfo for both seats. 'arena' opening: arena.sim.init_infos. 'host_1008':
    built here from each aircraft's first ICD obs (lat, lon, alt, psi, TAS in kt) --
    the HOST player's behaviour as documented in arena.sim.init_infos -- instead of
    calling arena.sim.init_infos, whose host_1008 branch imports player/player_bfm.py
    and through it arena/agent_spec.py (which loads third-party-derived agents this
    clean-room package must not import)."""
    if cfg.opening_preset != "host_1008":
        return init_infos(sim, cfg, plan_a, plan_b)
    out = []
    for side in SIDES:
        o = sim.icd_obs(side)
        out.append(InitInfo(float(o[0]), float(o[1]), float(o[2]), float(o[5]), float(o[13]) / 1.68781, cfg.sim_hz))
    return out[0], out[1]


def _range_soft(d: float, center: float, width: float) -> float:
    return math.exp(-((d - center) / width) ** 2)


class SelfPlayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[EnvConfig] = None, seed: Optional[int] = None) -> None:
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self._arena_cfgs: Dict[str, ArenaConfig] = {}
        for key in (self.cfg.opening_mix or {self.cfg.opening_preset: 1.0}):
            if key in ("host_1008", "arena"):
                self._arena_cfgs[key] = ArenaConfig(round_seconds=self.cfg.round_seconds, opening_preset=key)
            else:  # an ArenaConfig.init_geometry on the arena's own opening
                self._arena_cfgs[key] = ArenaConfig(round_seconds=self.cfg.round_seconds, opening_preset="arena",
                                                    init_geometry=key)
        self._opening_key = next(iter(self._arena_cfgs))
        self.arena_cfg = self._arena_cfgs[self._opening_key]
        self.dt = self.arena_cfg.dt
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)
        self._throttle = throttle_table(self.cfg.throttle_levels)  # None = the classic 21-bin throttle axis
        self.action_space = spaces.MultiDiscrete([N_BINS] * 3 + [N_BINS if self._throttle is None else len(self._throttle)])
        self._rp: Optional[Dict[str, float]] = None
        self.sim = DualSim(self.arena_cfg)
        self.ref = Referee(self.arena_cfg)
        self._rng = np.random.default_rng(seed)
        self._pool_files: List[Path] = []
        self._pool_cache: "OrderedDict[str, NumpyPolicy]" = OrderedDict()
        self._episodes = 0
        self._done = True
        self._forced_opponent: Optional[str] = None
        self._opp_argmax = False  # True while the opponent is the frozen one (see step)
        self._progress_steps = 0.0
        self._pfsp_stats: Dict[str, Tuple[float, float]] = {}
        self._guard: Optional[GuardConfig] = None
        if self.cfg.guard:
            self._guard = GuardConfig(floor_m=self.cfg.guard_floor_m, look_ahead_s=self.cfg.guard_look_ahead_s)
        self.guard_ticks = {"a": 0, "b": 0}

    def set_progress(self, global_steps: float) -> None:
        """train.py hook: global env-step count, drives the pursuit-scale curriculum."""
        self._progress_steps = float(global_steps)

    def set_pfsp_stats(self, stats: Dict[str, Tuple[float, float]]) -> None:
        """train.py hook: global (wins, games) per snapshot stem; replaces this worker's own counts."""
        self._pfsp_stats = dict(stats)

    def pursuit_scale_deg(self) -> float:
        rc = self.cfg.reward
        f = min(max(self._progress_steps / max(rc.pursuit_anneal_steps, 1.0), 0.0), 1.0)
        return rc.pursuit_scale_start_deg + f * (rc.pursuit_scale_end_deg - rc.pursuit_scale_start_deg)

    def _sum_p(self, side: str) -> float:
        # Referee keeps the R17 integral private and arena/ is read-only for selfplay;
        # it is our own code, so read the attribute directly.
        return self.ref._sum_p_dt[side]

    # ------------------------------------------------------------------ pool
    def _rescan_pool(self) -> None:
        d = self.cfg.pool_dir
        if d and os.path.isdir(d):
            self._pool_files = sorted(Path(d).glob("*.npz"))
        else:
            self._pool_files = []

    def _load_snapshot(self, path: Path) -> NumpyPolicy:
        key = str(path)
        if key in self._pool_cache:
            self._pool_cache.move_to_end(key)
            return self._pool_cache[key]
        pol = NumpyPolicy.load(path)
        self._pool_cache[key] = pol
        while len(self._pool_cache) > 16:
            self._pool_cache.popitem(last=False)
        return pol

    def _sample_opponent(self) -> Tuple[str, Any]:
        mix = self.cfg.opponents
        w = mix.weights()
        names = list(w)
        kind = names[int(self._rng.choice(len(names), p=[w[n] for n in names]))]
        if kind == "frozen":
            # sp-v6 arm A': the fixed external snapshot. Label "frozen:<stem>", never "snap:", so it is not mixed
            # with this run's own snapshot of the same name in the PFSP win table; no random draw is made here.
            path = Path(self.cfg.frozen_path)
            return f"frozen:{path.stem}", self._load_snapshot(path)
        if kind == "selfplay":
            if self._episodes % max(self.cfg.pool_rescan_episodes, 1) == 0 or not self._pool_files:
                self._rescan_pool()
            if not self._pool_files:
                kind = "a150"
            else:
                if self._rng.random() < mix.latest_frac:
                    path = self._pool_files[-1]
                elif mix.pfsp_power > 0:
                    path = self._pool_files[int(self._rng.choice(len(self._pool_files), p=self._pfsp_probs()))]
                else:
                    path = self._pool_files[int(self._rng.integers(len(self._pool_files)))]
                return f"snap:{path.stem}", self._load_snapshot(path)
        return kind, build_scripted(kind, seed=int(self._rng.integers(2**31)))

    def _pfsp_probs(self) -> np.ndarray:
        """(1 - p)^power over the pool, p = learner win rate vs each snapshot (prior 1/2)."""
        w = np.empty(len(self._pool_files))
        for i, f in enumerate(self._pool_files):
            wins, games = self._pfsp_stats.get(f.stem, (0.0, 0.0))
            p = (wins + 1.0) / (games + 2.0)
            w[i] = (1.0 - p) ** self.cfg.opponents.pfsp_power + 1e-3
        return w / w.sum()

    def set_opponent_for_next_reset(self, spec: Optional[str]) -> None:
        """Test/eval hook: 'straight' | 'a150' | 'dive_low' | path to .npz; None = sample."""
        self._forced_opponent = spec

    # ----------------------------------------------------------------- reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        side = options.get("learner_side") or self.cfg.learner_side or SIDES[int(self._rng.integers(2))]
        self.L, self.E = side, OTHER[side]

        forced = options.get("opponent", self._forced_opponent)
        if options.get("opponent_agent") is not None:  # test/eval hook: any arena Agent
            opp = options["opponent_agent"]
            self.opp_kind = options.get("opponent_name", type(opp).__name__)
        elif forced is None:
            self.opp_kind, opp = self._sample_opponent()
        elif str(forced).endswith(".npz"):
            self.opp_kind, opp = f"snap:{Path(forced).stem}", self._load_snapshot(Path(forced))
        else:
            self.opp_kind, opp = forced, build_scripted(forced, seed=int(self._rng.integers(2**31)))
        self.opp_policy: Optional[NumpyPolicy] = opp if isinstance(opp, NumpyPolicy) else None
        self.opp_agent = None if self.opp_policy is not None else opp
        self._opp_argmax = self.opp_kind.startswith("frozen:")
        self._episodes += 1

        key = options.get("opening")
        if key is None and self.cfg.opening_mix:
            keys = list(self.cfg.opening_mix)
            key = keys[int(self._rng.choice(len(keys), p=[self.cfg.opening_mix[k] for k in keys]))]
        if key is not None and key != self._opening_key:
            if key not in self._arena_cfgs:
                raise ValueError(f"opening {key!r} not in this env's opening_mix {list(self._arena_cfgs)}")
            self._opening_key = key
            self.arena_cfg = self._arena_cfgs[key]
            self.sim = DualSim(self.arena_cfg)  # light wrapper: the FDMs are built in reset()
            self.ref = Referee(self.arena_cfg)
        sim_seed = int(options.get("sim_seed", self._rng.integers(2**31)))
        self.sim_seed = sim_seed
        plan_a, plan_b = self.sim.reset(seed=sim_seed)
        self.ref.reset()
        info_a, info_b = make_init_infos(self.sim, self.arena_cfg, plan_a, plan_b)
        if self.opp_agent is not None:
            self.opp_agent.reset(SIDES.index(self.E), info_a if self.E == "a" else info_b)

        self.threat = {"a": 0.0, "b": 0.0}
        self.prev_u = {"a": NEUTRAL_U, "b": NEUTRAL_U}
        self.min_alt = {"a": plan_a.alt_ft * 0.3048, "b": plan_b.alt_ft * 0.3048}
        self.guard_ticks = {"a": 0, "b": 0}
        self.init_dist_m = None
        self._states = {s: self.sim.aircraft_state(s) for s in SIDES}
        self._geom = self._geometry()
        self.init_dist_m = self._geom["d"]
        self._phi = self._potential()
        self._result: Optional[RoundResult] = None
        self._ret = 0.0
        self._rp = {n: 0.0 for n in REWARD_PART_NAMES} if self.cfg.log_reward_parts else None
        self._steps = 0
        self._done = False
        return self._obs(self.L), {"opponent": self.opp_kind, "learner_side": self.L}

    # --------------------------------------------------------------- helpers
    def _obs(self, side: str) -> np.ndarray:
        return observe(self.sim.icd_obs(side), self.ref.attack_time_s(side), self.threat[side], self.ref.t,
                       self.arena_cfg.round_seconds, self.prev_u[side])

    def _geometry(self) -> Dict[str, float]:
        sa, sb = self._states["a"], self._states["b"]
        d, ata_a, thr_on_a = cone_geometry(sa.pos_ned_m, sa.psi_deg, sa.theta_deg, sa.vel_ned_mps, sb.pos_ned_m, sb.vel_ned_mps)
        _, ata_b, thr_on_b = cone_geometry(sb.pos_ned_m, sb.psi_deg, sb.theta_deg, sb.vel_ned_mps, sa.pos_ned_m, sa.vel_ned_mps)
        return {"d": d, "ata_a": ata_a, "ata_b": ata_b, "thr_a": thr_on_a, "thr_b": thr_on_b}

    def _potential(self) -> float:
        rc = self.cfg.reward
        g = self._geom
        ata_l, ata_e = g["ata_" + self.L], g["ata_" + self.E]
        d = g["d"]
        rs = _range_soft(d, rc.range_center_m, rc.range_width_m)
        phi = rc.w_angle * (ata_e - ata_l) / 180.0
        phi += rc.w_aim * rs * (math.exp(-ata_l / rc.aim_scale_deg) - math.exp(-ata_e / rc.aim_scale_deg))
        phi += rc.w_range * rs * ((1.0 - ata_l / 180.0) ** 2 - (1.0 - ata_e / 180.0) ** 2)
        st = self._states[self.L]
        phi -= rc.w_low * low_altitude_danger(st.alt_m, float(st.vel_ned_mps[2]), rc.low_alt_threshold_m,
                                              rc.low_descent_scale_mps, rc.low_tti_horizon_s)
        return phi

    def _alt_danger(self) -> float:
        """Dense low-altitude danger of the learner (sp-v4 w_alt term), in [0, 2]."""
        rc = self.cfg.reward
        st = self._states[self.L]
        return low_altitude_danger(st.alt_m, float(st.vel_ned_mps[2]), rc.alt_threshold_m,
                                   rc.low_descent_scale_mps, rc.low_tti_horizon_s)

    def _pursuit_term(self) -> float:
        """aim_c(own) - aim_c(enemy) at the current geometry, in [-1, 1]."""
        rc = self.cfg.reward
        g = self._geom
        rs = _range_soft(max(g["d"], rc.range_center_m), rc.range_center_m, rc.pursuit_range_width_m)
        sc = self.pursuit_scale_deg()
        return rs * (math.exp(-g["ata_" + self.L] / sc) - math.exp(-g["ata_" + self.E] / sc))

    def _terminal_reward(self, res: RoundResult) -> Tuple[float, Dict[str, Any]]:
        rc = self.cfg.reward
        L, E = self.L, self.E
        r = 0.0
        if res.reason == "collision":
            # Never positive: the referee's tiebreak winner (kept in res / outcome["result"]
            # for statistics) is ignored here, otherwise ramming while ahead on score
            # (+w_win - w_collision) would pay more than winning on time.
            r -= rc.w_collision
        elif res.reason == "timeout" or res.reason == "void":
            ds = res.scores[L].s_total - res.scores[E].s_total
            r += rc.w_timeout * (0.5 * float(np.sign(ds)) + 0.5 * math.tanh(ds / rc.timeout_score_scale))
        elif res.winner == L:
            # a win by "crash" is the enemy hitting the ground (the learner's own crash is a loss)
            r += rc.w_win * (rc.enemy_crash_win_scale if res.reason == "crash" else 1.0)
            r += rc.w_kill if res.reason == "kill" else 0.0
        elif res.winner == E:
            r -= rc.w_win
        crashed = res.reason == "crash" and self._states[L].alt_m < self.arena_cfg.crash_alt_m
        if crashed:
            r -= rc.w_crash
        outcome = {
            "opponent": self.opp_kind,
            "learner_side": L,
            "result": 1 if res.winner == L else (-1 if res.winner == E else 0),
            "reason": res.reason,
            "learner_crashed": bool(crashed),
            "enemy_crashed": bool(res.reason == "crash" and self._states[E].alt_m < self.arena_cfg.crash_alt_m),
            "t_att_learner": res.scores[L].t_att_s,
            "t_att_enemy": res.scores[E].t_att_s,
            "s_learner": res.scores[L].s_total,
            "s_enemy": res.scores[E].s_total,
            "min_alt_learner_m": self.min_alt[L],
            "min_alt_enemy_m": self.min_alt[E],
            "guard_s_learner": self.guard_ticks[L] * self.dt,
            "guard_s_enemy": self.guard_ticks[E] * self.dt,
            "length_s": res.round_time_s,
            "init_dist_m": self.init_dist_m,
            "opening": self._opening_key,
            "sim_seed": self.sim_seed,
            "terminal_reward": r,
        }
        return r, outcome

    # ------------------------------------------------------------------ step
    def step(self, action):
        if self._done:
            raise RuntimeError("step() after episode end; call reset()")
        rc = self.cfg.reward
        L, E = self.L, self.E
        u_l = bins_to_semantic(action, self.cfg.action_curve, self._throttle)
        cmd = {L: semantic_to_surfaces(*u_l)}
        if self.opp_policy is not None:
            o = self._obs(E)
            # the frozen opponent always plays argmax, whatever snapshot_stochastic says: it stands in for the
            # gate's fixed yardstick (sp4_10M + ground guard, deterministic), so it must keep that strength
            bins = self.opp_policy.act(o, deterministic=self._opp_argmax or not self.cfg.opponents.snapshot_stochastic,
                                       rng=self._rng)
            # a snapshot opponent is decoded with ITS OWN throttle axis, not the learner's
            u_e = bins_to_semantic(bins, self.cfg.action_curve, self.opp_policy.throttle_levels)
            self.prev_u[E] = u_e
            cmd[E] = semantic_to_surfaces(*u_e)
        self.prev_u[L] = u_l

        t_att0 = {s: self.ref.attack_time_s(s) for s in SIDES}
        t_g0 = self.ref.g_time_s(L)
        p0 = {s: self._sum_p(s) for s in SIDES}
        res: Optional[RoundResult] = None
        n_ticks = 0
        proxy = self.cfg.proxy_cone_deg
        # ground guard: the policy's command stays in cmd / prev_u (what the deployed
        # GuardedAgent's inner PolicyAgent sees); only the surfaces of this tick change
        guarded = () if self._guard is None else ((L, E) if self.opp_policy is not None else (L,))
        for _ in range(ACTION_REPEAT):
            if self.opp_agent is not None:
                cmd[E] = np.asarray(self.opp_agent.act(self.sim.icd_obs(E)), dtype=np.float64)
            tick = cmd
            for s in guarded:
                over = guard_command(self.sim.icd_obs(s), self._guard)
                if over is not None:
                    tick = dict(tick, **{s: over})
                    self.guard_ticks[s] += 1
            self.sim.step(tick["a"], tick["b"])
            sa, sb = self.sim.aircraft_state("a"), self.sim.aircraft_state("b")
            self._states = {"a": sa, "b": sb}
            res = self.ref.step(sa, sb, self.dt)
            n_ticks += 1
            # observable threat proxy for each seat: enemy *velocity* pointing at me, in gun range
            d, _, thr_a = cone_geometry(sa.pos_ned_m, sa.psi_deg, sa.theta_deg, sa.vel_ned_mps, sb.pos_ned_m, sb.vel_ned_mps)
            _, _, thr_b = cone_geometry(sb.pos_ned_m, sb.psi_deg, sb.theta_deg, sb.vel_ned_mps, sa.pos_ned_m, sa.vel_ned_mps)
            if in_gun_envelope(d, thr_a, proxy):
                self.threat["a"] += self.dt
            if in_gun_envelope(d, thr_b, proxy):
                self.threat["b"] += self.dt
            self.min_alt["a"] = min(self.min_alt["a"], sa.alt_m)
            self.min_alt["b"] = min(self.min_alt["b"], sb.alt_m)
            if res is not None:
                break
        self._steps += 1

        d_att_l = self.ref.attack_time_s(L) - t_att0[L]
        d_att_e = self.ref.attack_time_s(E) - t_att0[E]
        # reward-part bookkeeping (EnvConfig.log_reward_parts): ``rp`` mirrors each ``reward`` line below with the
        # same expression; it only reads, so the ``reward`` arithmetic and its order are untouched
        rp = self._rp
        reward = rc.w_cone * (d_att_l - d_att_e) / 3.0
        if rp is not None:
            rp["cone"] += rc.w_cone * (d_att_l - d_att_e) / 3.0
        reward -= rc.w_g_over * (self.ref.g_time_s(L) - t_g0)
        if rp is not None:
            rp["g_over"] -= rc.w_g_over * (self.ref.g_time_s(L) - t_g0)
        if rc.w_pos_dense:
            reward += rc.w_pos_dense * ((self._sum_p(L) - p0[L]) - (self._sum_p(E) - p0[E]))
            if rp is not None:
                rp["pos_dense"] += rc.w_pos_dense * ((self._sum_p(L) - p0[L]) - (self._sum_p(E) - p0[E]))

        info: Dict[str, Any] = {}
        if res is not None:
            phi_new = 0.0
            r_term, outcome = self._terminal_reward(res)
            reward += r_term
            if rp is not None:
                rp["terminal"] += r_term
            self._result = res
            self._done = True
        else:
            self._geom = self._geometry()
            phi_new = self._potential()
            if rc.w_pursuit:
                reward += rc.w_pursuit * n_ticks * self.dt * self._pursuit_term()
                if rp is not None:
                    rp["pursuit"] += rc.w_pursuit * n_ticks * self.dt * self._pursuit_term()
            if rc.w_prox:
                reward -= rc.w_prox * n_ticks * self.dt * max(0.0, 1.0 - self._geom["d"] / rc.prox_m)
                if rp is not None:
                    rp["prox"] -= rc.w_prox * n_ticks * self.dt * max(0.0, 1.0 - self._geom["d"] / rc.prox_m)
            if rc.w_alt:
                reward -= rc.w_alt * n_ticks * self.dt * self._alt_danger()
                if rp is not None:
                    rp["alt"] -= rc.w_alt * n_ticks * self.dt * self._alt_danger()
            if rc.w_idle and min(self._geom["ata_" + L], self._geom["ata_" + E]) > rc.idle_ata_deg:
                reward -= rc.w_idle * n_ticks * self.dt
                if rp is not None:
                    rp["idle"] -= rc.w_idle * n_ticks * self.dt
        reward += rc.gamma * phi_new - self._phi
        if rp is not None:
            rp["shaping"] += rc.gamma * phi_new - self._phi
        self._phi = phi_new
        self._ret += reward
        if res is not None:
            if self.opp_kind.startswith("snap:"):  # PFSP bookkeeping (this worker only)
                wins, games = self._pfsp_stats.get(self.opp_kind[5:], (0.0, 0.0))
                self._pfsp_stats[self.opp_kind[5:]] = (wins + (outcome["result"] == 1), games + 1.0)
            outcome["return"] = self._ret
            outcome["steps"] = self._steps
            if rp is not None:  # outcome keys "rp_" + REWARD_PART_NAMES: whole-episode sums, add up to "return"
                for name in REWARD_PART_NAMES:
                    outcome["rp_" + name] = rp[name]
            info["outcome"] = outcome
        obs = self._obs(L)
        return obs, float(reward), res is not None, False, info
