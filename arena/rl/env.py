"""ArenaRLEnv: gymnasium.Env wrapping arena's DualSim/Referee for training
the bfm_v1 rl_tracking interception point (docs/rl-spec.md).

The RL-controlled aircraft is always side "a" (ego); the opponent is always
side "b", sampled per spec §6. This is a pure plumbing choice (arena's own
geometry/physics are side-symmetric) with no control-law implication, so
it isn't flagged as a design decision the way the reward/geometry/opponent-
mix choices are.

One env.step() call = one RL decision step = 4 physics ticks (spec §2, "每
4 tick（15 Hz）決策一次，action 保持 4 tick"). Reward, termination and the
observation returned all follow docs/rl-spec.md §3/§4/§5 -- see
``RewardConfig`` and ``_reward_for_step`` for the exact per-term mapping to
spec §4, and the module-level comments flagging the two implementer
readings not explicit in spec §9 (lag_range_m under RL, and the ticks-per-
step ratio denominator on a round that ends mid-decision-step).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import geometry as geo
from ..agent_spec import build_light_agent, expand_named_spec
from ..agents.base import Agent, InitInfo
from ..agents.bfm_v0 import BfmV0Agent
from ..agents.bfm_v1 import BfmV1Agent
from ..agents.official_sac import OfficialSACAgent
from ..agents.safety import SafetyConfig, SafetyWrapper
from ..config import ArenaConfig
from ..match import _tick_metrics
from ..mode_label import _tick_mode
from ..referee import Referee, RoundResult
from ..sim import DualSim, init_infos, sample_training_init_geometry
from .action import ACTION_DIM, map_action
from .features import extract_features, feature_dim
from .opponent_pool import BASE_SPEC_NAME, SelfPlayPool

TICKS_PER_DECISION = 4  # spec §2: 15 Hz decision rate at sim_hz=60
ROUND_SECONDS = 60.0  # spec §5


@dataclass
class RewardConfig:
    """docs/rl-spec.md §4 -- one field per reward term, defaults equal to
    the numbers spec §4 gives.

    RL-V1 decision 2 (2026-09-30 使用者拍板) adds the kinetic-energy "soft
    floor" penalty spec §4 originally left blank ("動能懲罰：留白，等量測
    結果"): specific energy E = own_alt_m + (own_vt_mps)^2/(2*9.81) (meters,
    "energy height" -- altitude plus the height-equivalent of kinetic
    energy per unit mass); when E < energy_floor_m, reward +=
    energy_penalty_coef * (energy_floor_m - E) / 1000.0. See
    ``ArenaRLEnv._reward_for_step`` for where this is applied -- it is
    added unconditionally (even on a non-RL/override decision step), a
    user-confirmed decision (2026-09-30): unlike the attack-zone/angle/
    distance terms, this is an independent term, not one of the three the
    flat ``non_rl_step_penalty`` replaces."""

    kill_reward: float = 10.0
    death_penalty: float = -10.0
    opponent_crash_reward: float = 0.0  # spec §9-5 default: "對手墜毀：給 0，不算擊殺"
    attack_zone_reward: float = 1.0
    angle_shape_coef: float = 0.1
    distance_penalty_coef: float = -0.02
    distance_penalty_threshold_m: float = 914.4  # spec §4 literal value (== 3000 ft)
    non_rl_step_penalty: float = -0.1
    # RL-V3 (2026-09-30 使用者定案, docs/TASK-STATE.md §2k4): whether a
    # non-RL/override decision step *replaces* the attack-zone/shaping
    # block with the flat ``non_rl_step_penalty`` (False, rl_v1/rl_v2's
    # original behaviour -- default here keeps both presets bit-identical)
    # or *stacks* it on top of the normally-computed attack-zone/shaping
    # terms (True, rl_v3: "非 RL 步改為「疊加」（照算 v2 塑形＋能量，再加
    # −0.02）"). See ``_reward_for_step`` for where this branches.
    non_rl_step_stacks: bool = False
    energy_penalty_enabled: bool = True  # RL-V1 decision 2: "RewardConfig 新欄位，預設啟用"
    energy_penalty_coef: float = -0.05  # RL-V1 decision 2 literal value
    energy_floor_m: float = 1500.0  # RL-V1 decision 2 literal value ("E < 1500")
    # RL-V2 third supplement（2026-09-30 使用者定案）: floor on the energy
    # penalty's *value* (slope/coef unchanged, only how negative it can get
    # is bounded) -- ``max(energy_penalty_cap, energy_penalty_coef *
    # deficit_m / 1000.0)``. rl_v1 default ``-math.inf`` means this max()
    # never binds (bit-identical to the original uncapped formula for every
    # E, not just E within 1000 m of the floor); rl_v2 preset sets -0.04.
    energy_penalty_cap: float = -math.inf

    # RL-V2 decision 1（2026-09-30 使用者拍板，同日兩次補充後定案）:
    # shaping_mode selects which formula replaces the attack-zone/angle/
    # distance-penalty pairing's *shaping* half (angle_shape_coef +
    # distance_penalty_coef) in ``_reward_for_step`` -- "v1" (default, the
    # two fields above, bit-identical to pre-RL-V2 behaviour) or "v2"
    # (``_shaping_v2_reward`` below, three range segments). attack_zone_
    # reward/energy_penalty_*/non_rl_step_penalty and the terminal terms are
    # unaffected by shaping_mode (使用者原文：「其他項...維持」).
    shaping_mode: str = "v1"
    shaping_v2_far_range_m: float = 1500.0  # RL-V2 decision 1 literal value (also the far-segment's boundary/denominator)
    shaping_v2_dist_norm_m: float = 1350.0  # RL-V2 decision 1 literal value (mid segment)
    shaping_v2_angle_norm_deg: float = 90.0  # RL-V2 decision 1 literal value (mid segment)
    shaping_v2_weight: float = 0.5  # RL-V2 decision 1 literal value (mid segment)
    # far segment (range_m > shaping_v2_far_range_m): linear-in-range
    # penalty shaping_v2_far_coef * (range_m / shaping_v2_far_range_m),
    # floored at shaping_v2_far_cap so it doesn't grow unboundedly negative
    # as range_m -> infinity -- ``max(far_cap, far_coef * range_m/far_range_m)``.
    # Final values (使用者 2026-09-30 定案，取代先前暫填的固定 -0.05).
    shaping_v2_far_coef: float = -0.02  # RL-V2 decision 1 final literal value
    shaping_v2_far_cap: float = -0.05  # RL-V2 decision 1, 三次補充 #1 final literal value
    # near segment (range_m < near_floor_m): flat near_penalty -- final
    # values (使用者 2026-09-30 定案，取代先前 PENDING 暫填值).
    near_floor_m: float = 150.0  # RL-V2 decision 1 補充 B final literal value
    near_penalty: float = -0.02  # RL-V2 decision 1 補充 B final literal value


def _shaping_v2_reward(range_m: float, ta_deg: float, rc: "RewardConfig") -> float:
    """RL-V2 decision 1 shaping term (replaces v1's ``angle_shape_coef +
    distance_penalty`` pair when ``RewardConfig.shaping_mode == "v2"``),
    final values (2026-09-30 使用者定案, 取代所有先前的暫填/PENDING 值):

      - range_m > shaping_v2_far_range_m (1500): max(shaping_v2_far_cap,
        shaping_v2_far_coef * (range_m / shaping_v2_far_range_m)) --
        linear-in-range penalty floored at far_cap so it doesn't grow
        unboundedly negative as range_m -> infinity, e.g. range_m=3000 ->
        max(-0.05, -0.02*(3000/1500)) = max(-0.05, -0.04) = -0.04;
        range_m=3750 -> max(-0.05, -0.05) = -0.05 (exactly at the cap);
        range_m=5000/50000 -> both -0.05 (capped).
      - range_m < near_floor_m (150): near_penalty (-0.02), flat.
      - otherwise (near_floor_m <= range_m <= shaping_v2_far_range_m,
        i.e. 150 <= range_m <= 1500 inclusive on both ends -- at exactly
        1500 this branch fires, not the far one, giving dist_weight=0):
        dist_weight = clip((far_range_m - range_m) / dist_norm_m, 0, 1);
        angle_weight = max(0, 1 - ta_deg / angle_norm_deg);
        shaping = weight * dist_weight * angle_weight.
    """
    if range_m > rc.shaping_v2_far_range_m:
        return max(rc.shaping_v2_far_cap, rc.shaping_v2_far_coef * (range_m / rc.shaping_v2_far_range_m))
    if range_m < rc.near_floor_m:
        return rc.near_penalty
    dist_weight = max(0.0, min(1.0, (rc.shaping_v2_far_range_m - range_m) / rc.shaping_v2_dist_norm_m))
    angle_weight = max(0.0, 1.0 - ta_deg / rc.shaping_v2_angle_norm_deg)
    return rc.shaping_v2_weight * dist_weight * angle_weight


def _terminal_reward(result: Optional[RoundResult], own_crashed: bool, reward_cfg: RewardConfig) -> float:
    """spec §4 terminal reward, evaluated from the RL agent's own ("a")
    perspective. ``own_crashed`` is computed by the caller directly from
    that tick's altitude (not inferred from ``RoundResult``, which doesn't
    record which side crashed)."""
    if result is None:
        return 0.0
    if result.reason == "kill":
        if result.winner == "a":
            return reward_cfg.kill_reward
        if result.winner == "b":
            return reward_cfg.death_penalty
        return 0.0  # exact S_adv tie on a mutual kill (Referee._tiebreak) -- rare edge case, not in spec
    if result.reason == "collision":
        return reward_cfg.death_penalty
    if result.reason == "crash":
        return reward_cfg.death_penalty if own_crashed else reward_cfg.opponent_crash_reward
    # timeout / void / g_limit / out_of_bounds: not reachable under this
    # env's ArenaConfig (g_limit_mode="penalty" default, bounds=None
    # default -- neither reason ever fires), kept only as a safe fallback.
    return 0.0


_OPPONENT_WEIGHTS = (("safe_official_sac", 0.5), ("bfm_v0", 0.3), ("self_play", 0.2))  # spec §6

_TERMINATED_REASONS = ("kill", "crash", "collision")  # spec §5: natural MDP-ending conditions
_TRUNCATED_REASONS = ("timeout", "void")  # time-limit cutoffs (both occur only at t >= round_seconds)


def _terminated_truncated(reason: Optional[str]) -> Tuple[bool, bool]:
    """gymnasium terminated/truncated split for one arena.referee.Reason
    (``None`` when the round hasn't ended this decision step). Spec §5 only
    lists kill/being-killed/crash/collision as ending a round early; the 60 s
    cutoff (timeout, or its exact-tie sibling void) is a standard truncation,
    not part of the reward-bearing MDP dynamics."""
    if reason is None:
        return False, False
    return reason in _TERMINATED_REASONS, reason in _TRUNCATED_REASONS


class ArenaRLEnv(gym.Env):
    metadata: Dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[ArenaConfig] = None,
        reward_cfg: Optional[RewardConfig] = None,
        rl_throttle: bool = False,
        opponent_pool_dir: Optional[Path] = None,
        seed: Optional[int] = None,
        feature_version: int = 1,
        geometry_mix: Optional[Tuple[float, float, float, float]] = None,
        offensive_distance_range_m: Optional[Tuple[float, float]] = None,
        fixed_opponent_kind: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._cfg = cfg or ArenaConfig(round_seconds=ROUND_SECONDS)
        self.reward_cfg = reward_cfg or RewardConfig()
        self._rl_throttle = bool(rl_throttle)
        # RL-V2 decision 4 (feature version) / decision 3 (geometry mix +
        # offensive distance range): all three default to RL-V1's exact
        # pre-RL-V2 behaviour (feature_version=1 -> 40-dim obs;
        # geometry_mix=None -> sample_training_init_geometry's own default
        # 40/30/30 mix; offensive_distance_range_m=None -> ArenaConfig's own
        # default (1000, 2500) is left untouched), so an env constructed
        # with none of these three arguments is bit-identical to before
        # RL-V2 existed.
        self._feature_version = int(feature_version)
        feature_dim(self._feature_version)  # raises early on an unknown version
        self._geometry_mix = geometry_mix
        self._offensive_distance_range_m = offensive_distance_range_m
        # Eval-only knob (RL-V3 EvalCallback, docs/TASK-STATE.md §2k4): when
        # set, ``_build_opponent`` always returns this opponent kind instead
        # of sampling spec §6's weighted mix -- lets an eval env reuse this
        # class's exact control loop (rl_agent scaffold, feature extraction,
        # reward bookkeeping) against a fixed opponent (safe_official_sac)
        # without touching training-time env construction at all (defaults
        # to None, i.e. unchanged spec §6 sampling).
        self._fixed_opponent_kind = fixed_opponent_kind
        # Set at the end of a round (``step()``'s ``result is not None``
        # branch) so an external caller -- e.g. ArenaEvalCallback in
        # tools/train_rl.py -- can read the just-finished round's full
        # ``arena.referee.RoundResult`` (kills/t_att/margin/...) without this
        # env writing anything to disk (coordinator instruction 2026-09-30:
        # EvalCallback must not write per-tick CSV/ACMI).
        self.last_round_result: Optional[RoundResult] = None

        # spec §1's "其餘參數沿用 V1_BASE_0929b 的 preset": the RL agent
        # flies the same fixed scaffold (merge_break_v1, elev_g_kp, alt
        # guards, g_loop_v3, ...) with rl_tracking (and optionally
        # rl_throttle) turned on. Stored as the "bfm_v1:..." overrides
        # substring so self-play checkpoint opponents (opponent_pool.py)
        # can be built under the identical scaffold.
        rl_spec = expand_named_spec(BASE_SPEC_NAME) + ",rl_tracking=True"
        if self._rl_throttle:
            rl_spec += ",rl_throttle=True"
        self._rl_agent_spec = rl_spec
        self._rl_overrides = rl_spec.split(":", 1)[1]

        pool_dir = Path(opponent_pool_dir) if opponent_pool_dir is not None else Path("runs/rl/_default_pool")
        self._pool = SelfPlayPool(pool_dir)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(feature_dim(self._feature_version),), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self._sim: Optional[DualSim] = None
        self._ref: Optional[Referee] = None
        self._rl_agent: Optional[BfmV1Agent] = None
        self._opponent: Optional[Agent] = None
        self._opponent_kind: str = ""
        self._last_obs_a: Optional[np.ndarray] = None

        # Perf: constructing safe_official_sac/a self-play checkpoint agent
        # means an SB3 SAC.load() disk read+deserialize, not cheap -- with
        # spec §6's 50%/20% draw odds that would otherwise happen on most
        # episode resets. Neither agent's identity is part of the MDP the
        # policy trains against (spec §6 only fixes the *kind* mix, not
        # object identity), so caching and calling .reset() between
        # episodes -- exactly how arena/match.py's run_match() already
        # reuses one agent instance across rounds -- changes nothing
        # observable, only saves the reload. Self-play checkpoints are
        # cached per exact spec string (path-keyed) with a small bound so a
        # long run doesn't grow this unboundedly as the pool churns.
        self._cached_safe_official_sac: Optional[Agent] = None
        self._self_play_cache: "Dict[str, Agent]" = {}
        self._self_play_cache_limit = 8

    # --- opponent construction (spec §6) ---------------------------------

    def _build_opponent(self) -> Tuple[Agent, str]:
        if self._fixed_opponent_kind is not None:
            kind = self._fixed_opponent_kind
        else:
            r = float(self._rng.uniform(0.0, 1.0))
            acc = 0.0
            kind = _OPPONENT_WEIGHTS[-1][0]
            for name, weight in _OPPONENT_WEIGHTS:
                acc += weight
                if r < acc:
                    kind = name
                    break
        if kind == "safe_official_sac":
            # Not built via build_light_agent (agent_spec.py's light
            # builders deliberately exclude the torch-backed official SAC,
            # see its module docstring) -- this whole env module already
            # requires torch/SB3 for the learner itself, so a direct
            # construction here is fine. CPU-pinned, same as
            # arena/agents/official_sac.py's own module docstring: leaves
            # the GPU free for tools/train_rl.py's learner.
            if self._cached_safe_official_sac is None:
                self._cached_safe_official_sac = SafetyWrapper(OfficialSACAgent(), SafetyConfig())
            return self._cached_safe_official_sac, "safe_official_sac"
        if kind == "bfm_v0":
            return BfmV0Agent(), "bfm_v0"
        # self_play (spec §6): base V1_BASE_0929b + up to 5 FIFO checkpoints,
        # uniformly sampled (opponent_pool.py).
        spec = self._pool.sample_spec(self._rng, self._rl_overrides)
        if spec == BASE_SPEC_NAME:
            return build_light_agent(spec), f"self_play:{spec}"
        cached = self._self_play_cache.get(spec)
        if cached is None:
            if len(self._self_play_cache) >= self._self_play_cache_limit:
                self._self_play_cache.pop(next(iter(self._self_play_cache)))  # drop oldest inserted
            cached = build_light_agent(spec)
            self._self_play_cache[spec] = cached
        return cached, f"self_play:{spec.split(':', 1)[0]}"

    # --- gymnasium API -----------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self._geometry_mix is not None:
            geometry = sample_training_init_geometry(self._rng, mix=self._geometry_mix)
        else:
            geometry = sample_training_init_geometry(self._rng)
        replace_kwargs: Dict[str, Any] = {"init_geometry": geometry}
        if self._offensive_distance_range_m is not None:
            replace_kwargs["offensive_distance_range_m"] = self._offensive_distance_range_m
        # Eval-only (RL-V3 EvalCallback round-robin, TASK-STATE §2k4): pin the
        # beam_passing lateral offset for this round instead of drawing from
        # init_dist_choices_ft. Training (SB3 VecEnv) never passes options, so
        # its geometry sampling is unchanged.
        if options is not None and "init_dist_ft" in options:
            replace_kwargs["init_dist_random"] = False
            replace_kwargs["init_dist_ft"] = float(options["init_dist_ft"])
        round_cfg = dataclasses.replace(self._cfg, **replace_kwargs)
        round_seed = int(self._rng.integers(0, 2**31 - 1))

        self._sim = DualSim(round_cfg)
        plan_a, plan_b = self._sim.reset(seed=round_seed)
        self._ref = Referee(round_cfg)
        self._round_cfg = round_cfg

        self._rl_agent = build_light_agent(self._rl_agent_spec)
        assert isinstance(self._rl_agent, BfmV1Agent)
        self._opponent, self._opponent_kind = self._build_opponent()

        info_a, info_b = init_infos(self._sim, round_cfg, plan_a, plan_b)
        self._rl_agent.reset(0, info_a)
        self._opponent.reset(1, info_b)

        self._max_ticks = int(round_cfg.round_seconds * round_cfg.sim_hz) + round_cfg.sim_hz * 5
        self._tick = 0

        obs_a = self._sim.icd_obs("a")
        self._last_obs_a = obs_a
        info: Dict[str, Any] = {"opponent": self._opponent_kind, "init_geometry": geometry}
        return extract_features(obs_a, feature_version=self._feature_version), info

    def step(self, action: np.ndarray):
        assert self._sim is not None and self._ref is not None and self._rl_agent is not None and self._opponent is not None
        target_g, roll_error_deg, throttle = map_action(action)
        self._rl_agent.set_rl_action(target_g, roll_error_deg, throttle if self._rl_throttle else None)

        cone_ticks = 0
        ticks_run = 0
        override_tick = False
        last_ta_a = 180.0
        last_distance_m = 0.0
        last_own_alt_m = 0.0
        last_own_vt_fps = 0.0
        result: Optional[RoundResult] = None
        own_crashed = False

        for _ in range(TICKS_PER_DECISION):
            obs_a = self._sim.icd_obs("a")
            obs_b = self._sim.icd_obs("b")
            stats_before_a = dict(getattr(self._rl_agent, "stats", {}) or {})
            action_a = np.asarray(self._rl_agent.act(obs_a), dtype=np.float64)
            action_b = np.asarray(self._opponent.act(obs_b), dtype=np.float64)
            self._sim.step(action_a, action_b)
            self._tick += 1
            ticks_run += 1

            t_att_before = self._ref.attack_time_s("a")
            state_a = self._sim.aircraft_state("a")
            state_b = self._sim.aircraft_state("b")
            result = self._ref.step(state_a, state_b, self._round_cfg.dt)
            t_att_after = self._ref.attack_time_s("a")
            if (t_att_after - t_att_before) > 1e-12:
                cone_ticks += 1

            metrics = _tick_metrics(self._sim, self._ref, self._round_cfg)
            last_ta_a = metrics["ta_a_deg"]
            last_distance_m = metrics["distance_m"]
            # spec §9-2 convention: sampled at the decision step's last tick,
            # post-step (same instant as last_ta_a/last_distance_m above, so a
            # fresh icd_obs read, not the pre-step obs_a). obs indices from
            # arena/sim.py OBS_ICD_KEY_NAMES: 2=own_alt_ft, 13=own_vt_fps.
            obs_a_post = self._sim.icd_obs("a")
            last_own_alt_m = float(obs_a_post[2]) * geo.FT2M
            last_own_vt_fps = float(obs_a_post[13])

            mode_a = _tick_mode(self._rl_agent, stats_before_a)
            if "merge_break" in mode_a or mode_a.startswith("safety:") or "merge_lag_v1:extend" in mode_a:
                # RL-V1 decision 6 (2026-09-30 使用者拍板): the merge_lag_v1
                # "extend" window (120 ticks after a merge_break, bfm_v1.py's
                # own "+merge_lag_v1:extend" mode-label suffix) also counts
                # as a non-RL step, same rule as merge_break/safety:.
                override_tick = True

            if result is not None:
                own_crashed = state_a.alt_m < self._round_cfg.crash_alt_m
                break
            if self._tick > self._max_ticks:
                raise RuntimeError(f"round did not terminate within {self._max_ticks} ticks (referee bug?)")

        reward = self._reward_for_step(
            override_tick, cone_ticks, ticks_run, last_ta_a, last_distance_m,
            last_own_alt_m, last_own_vt_fps, result, own_crashed,
        )

        terminated, truncated = _terminated_truncated(result.reason if result is not None else None)

        next_obs_a = self._sim.icd_obs("a")
        self._last_obs_a = next_obs_a
        info: Dict[str, Any] = {
            "opponent": self._opponent_kind,
            "override_tick": override_tick,
            "ta_a_deg": last_ta_a,
            "distance_m": last_distance_m,
        }
        if result is not None:
            info["reason"] = result.reason
            info["winner"] = result.winner
            self.last_round_result = result
        return extract_features(next_obs_a, feature_version=self._feature_version), float(reward), bool(terminated), bool(truncated), info

    def _reward_for_step(
        self,
        override_tick: bool,
        cone_ticks: int,
        ticks_run: int,
        last_ta_a_deg: float,
        last_distance_m: float,
        last_own_alt_m: float,
        last_own_vt_fps: float,
        result: Optional[RoundResult],
        own_crashed: bool,
    ) -> float:
        rc = self.reward_cfg
        reward = 0.0
        if override_tick and not rc.non_rl_step_stacks:
            # spec §4 "非RL控制步" / RL-V1-RL-V2 behaviour (default, rl_v1/
            # rl_v2 presets never set non_rl_step_stacks): replaces the
            # attack-zone/angle/distance terms entirely with a flat penalty
            # for this decision step.
            reward += rc.non_rl_step_penalty
        else:
            # spec §9-2 default: attack-zone credit is the *fraction* of
            # this step's ticks that were in the referee's own attack
            # envelope (cumulative T_att growth), max 1.0; angle/distance
            # use the last tick's values. ``ticks_run`` is normally
            # TICKS_PER_DECISION (4) but can be fewer if the round ended
            # mid-decision-step (implementer reading, not explicit in spec
            # §9: use the ticks actually simulated this step as the
            # denominator rather than always 4, so a round-ending tick 1/2
            # doesn't get silently diluted).
            attack_frac = min(1.0, cone_ticks / ticks_run) if ticks_run else 0.0
            reward += rc.attack_zone_reward * attack_frac
            if rc.shaping_mode == "v2":
                # RL-V2 decision 1 (2026-09-30 使用者拍板): replaces the two
                # lines below (angle_shape_coef + distance_penalty) with the
                # range/angle-weighted formula (+ decision-1-補充-B近距段).
                reward += _shaping_v2_reward(last_distance_m, last_ta_a_deg, rc)
            else:  # "v1" (default): bit-identical to pre-RL-V2 behaviour
                reward += rc.angle_shape_coef * (1.0 - last_ta_a_deg / 180.0)
                if last_distance_m > rc.distance_penalty_threshold_m:
                    reward += rc.distance_penalty_coef * (last_distance_m - rc.distance_penalty_threshold_m) / 1000.0
            if override_tick:
                # RL-V3 (docs/TASK-STATE.md §2k4, non_rl_step_stacks=True):
                # "非 RL 步改為「疊加」（照算 v2 塑形＋能量，再加 −0.02）" --
                # the attack-zone/shaping terms above are computed exactly
                # as on a normal step, then this flat penalty is added on
                # top rather than replacing them.
                reward += rc.non_rl_step_penalty
        # RL-V1 decision 2 (user-confirmed 2026-09-30): kinetic-energy soft
        # floor. Applied regardless of override_tick -- it's an independent
        # term, not one of the three the flat non_rl_step_penalty replaces.
        # RL-V2 third supplement (2026-09-30 使用者定案): floor the penalty
        # value at energy_penalty_cap (slope/coef unchanged) -- rl_v1's
        # default -math.inf makes max() a no-op so this is bit-identical to
        # the original uncapped formula for every energy_m, not just within
        # 1000 m of the floor (see RewardConfig.energy_penalty_cap docstring).
        if rc.energy_penalty_enabled:
            own_vt_mps = last_own_vt_fps * geo.FT2M
            energy_m = last_own_alt_m + (own_vt_mps * own_vt_mps) / (2.0 * 9.81)
            deficit_m = max(0.0, rc.energy_floor_m - energy_m)
            raw_energy_penalty = rc.energy_penalty_coef * deficit_m / 1000.0
            reward += max(rc.energy_penalty_cap, raw_energy_penalty)
        reward += _terminal_reward(result, own_crashed, rc)
        return reward

    def close(self) -> None:
        self._sim = None
        self._ref = None
        self._rl_agent = None
        self._opponent = None
