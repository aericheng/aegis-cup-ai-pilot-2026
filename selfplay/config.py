"""All tunables of the self-play pipeline, one dataclass per concern.

Nothing here imports arena/torch, so the config can be pickled into
SubprocVecEnv workers and dumped to JSON next to every run.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, Optional

DECISION_HZ = 10
SIM_HZ = 60
ACTION_REPEAT = SIM_HZ // DECISION_HZ  # 6 physics ticks per decision
N_BINS = 21  # per action channel
# whole-episode sums logged when EnvConfig.log_reward_parts is on (outcome keys "rp_" + name)
REWARD_PART_NAMES = ("cone", "g_over", "pos_dense", "terminal", "pursuit", "prox", "alt", "idle", "shaping")
REWARD_PART_FIELDS = tuple("rp_" + n for n in REWARD_PART_NAMES)
# EnvConfig fields that to_jsonable leaves out while they equal this value
_OMIT_AT_DEFAULT = {"throttle_levels": None, "log_reward_parts": False, "frozen_path": ""}
_OMIT_AT_DEFAULT_MIX = {"ace": 0.0, "frozen": 0.0}  # the same rule for keys of EnvConfig.opponents


@dataclass
class RewardConfig:
    """Per-decision-step reward, from the learner's point of view.

    Zero-sum core (cone time, outcome) + potential-based shaping
    (r = gamma * Phi(s') - Phi(s), Phi(terminal) = 0) + two safety terms
    that only ever penalise the learner itself (crash, low-altitude danger).
    """

    # --- zero-sum core ---------------------------------------------------
    w_cone: float = 2.0
    """Reward per 3 s (one kill's worth) of *net* cone time:
    w_cone * (dT_att_own - dT_att_enemy) / 3."""
    w_win: float = 10.0
    """Round won (kill, enemy crash) -> +w_win, lost -> -w_win. Not applied to collisions."""
    enemy_crash_win_scale: float = 1.0
    """Multiplier on the +w_win of a round won because the *enemy* hit the ground (1 = sp-v1..v4).
    sp-v5 uses 0: in sp-v2 self-play 28-52 % of the wins were enemy crashes and 0-4 % kills, which
    paid for dragging the fight to the deck. The learner's own crash still costs -w_win - w_crash."""
    w_timeout: float = 5.0
    """Timeout: w_timeout * (0.5 * sign(dS) + 0.5 * tanh(dS / timeout_score_scale))."""
    timeout_score_scale: float = 20000.0
    w_g_over: float = 0.5
    """Per second above the 9 G limit (the rule deducts 100 points/s)."""

    # --- learner-only safety --------------------------------------------
    w_crash: float = 10.0
    """Extra penalty on top of the loss when the learner itself crashes (< 50 m),
    so a crash is strictly worse than being shot."""
    w_collision: float = 15.0
    """A mid-air collision (< 15 m) ends the episode with exactly -w_collision for the
    learner, whoever the referee's tiebreak favours (no +-w_win term), so ramming is
    never rewarded. Must stay > w_win, so ramming is also worse than being shot."""

    # --- potential-based shaping ---------------------------------------
    w_angle: float = 0.5
    """Phi_angle = w_angle * (ATA_enemy - ATA_own) / 180 (zero-sum)."""
    w_aim: float = 0.5
    """Phi_aim = w_aim * (aim(own) - aim(enemy)), aim = exp(-ATA/aim_scale_deg) * range_soft(d)."""
    aim_scale_deg: float = 5.0
    w_range: float = 0.3
    """Phi_range = w_range * range_soft(d) * ((1-ATA_own/180)^2 - (1-ATA_enemy/180)^2) (zero-sum)."""
    range_center_m: float = 530.0
    range_width_m: float = 900.0

    # --- dense, non-potential terms (sp-v2; 0 = off, the sp-v1 reward) ---------
    w_pursuit: float = 0.0
    """Per second: w_pursuit * (aim_c(own) - aim_c(enemy)), aim_c = exp(-ATA/scale) * range_soft(d)
    (zero-sum). Not potential-based: a deliberate bias toward pointing the nose at the enemy,
    because the 1 deg cone alone was never reached in sp-v1 (0 kills in 88M steps)."""
    pursuit_scale_start_deg: float = 30.0
    pursuit_scale_end_deg: float = 5.0
    pursuit_anneal_steps: float = 30_000_000
    """aim_c's scale goes linearly from start to end over this many global env steps
    (train.py pushes the step count into every worker via set_progress)."""
    pursuit_range_width_m: float = 3000.0
    """aim_c's range factor: 1 inside range_center_m, exp(-((d - center) / width)^2) beyond.
    Much wider than range_width_m: openings start 2-3 km apart, where range_soft is ~0."""
    w_pos_dense: float = 0.0
    """Per step: w_pos_dense * (dSumP(own) - dSumP(enemy)), SumP = the referee's R17
    position-advantage integral (p * s), i.e. a dense copy of the timeout tiebreak."""

    w_prox: float = 0.0
    """Per second, learner only: -w_prox * max(0, 1 - d / prox_m). Pushes the fight out of
    the < 152 m no-shoot zone where sp-v2's self-play rammed (~9% of late episodes)."""
    prox_m: float = 150.0

    w_alt: float = 0.0
    """Per second, learner only, NOT potential-based (changes the optimum on purpose):
    -w_alt * low_altitude_danger(own; alt_threshold_m, low_descent_scale_mps, low_tti_horizon_s).
    sp-v4: sp-v3 followed low enemies into the ground (2/20 vs dive_low, finals R16 pattern)."""
    alt_threshold_m: float = 300.0

    w_kill: float = 0.0
    """Terminal, on top of w_win, when the learner wins by *kill* (not enemy crash / timeout):
    self-play settled into a defensive stalemate (sp-v3 vs its own snapshots: ~0 kills,
    both cone times ~0.05 s), so finishing is paid extra."""
    w_idle: float = 0.0
    """Per second, learner only, NOT potential-based: -w_idle while neither aircraft points
    within idle_ata_deg of the other (nobody is attacking). Zero whenever the learner is
    chasing (own ATA small), so it never discourages pursuit, only mutual avoidance."""
    idle_ata_deg: float = 30.0

    w_low: float = 2.0
    """Phi_low = -w_low * danger(own). danger in [0, 2]: see features.low_altitude_danger."""
    low_alt_threshold_m: float = 600.0
    """Height above the 50 m crash floor below which danger starts."""
    low_descent_scale_mps: float = 60.0
    low_tti_horizon_s: float = 10.0
    """Time-to-floor (height / descent rate) below which danger starts."""

    gamma: float = 0.995
    """Must equal PPO's gamma for the shaping to be policy-invariant."""


@dataclass
class OpponentMix:
    """Per-episode opponent sampling weights (normalised on use)."""

    selfplay: float = 0.5
    straight: float = 0.05
    a150: float = 0.25
    dive_low: float = 0.2
    korea: float = 0.0
    """The Korean public model as a sparring opponent (selfplay/sparring.py; sp-v3 on)."""
    latest_frac: float = 0.5
    """Within 'selfplay': probability of the newest snapshot, else from history."""
    pfsp_power: float = 0.0
    """History pick weight (1 - p)^pfsp_power, p = this worker's learner win rate vs that
    snapshot (prior 1 win / 2 games). 0 = uniform (sp-v1/v2)."""
    snapshot_stochastic: bool = True
    ace: float = 0.0
    """sp-v6 P0: the scripted ``ace`` opponent (selfplay/ace.py; strength drawn per round). While it is 0 the key
    is absent from weights() and from the serialised config, so earlier mixes sample and fingerprint as before."""
    frozen: float = 0.0
    """sp-v6 arm A': one fixed external snapshot (EnvConfig.frozen_path) as a "frozen" opponent. The path cannot live
    here (parse() turns every value into a float). While it is 0 the key is absent from weights() and from the
    serialised config, like ``ace``."""

    def weights(self) -> Dict[str, float]:
        w = {"selfplay": self.selfplay, "straight": self.straight, "a150": self.a150, "dive_low": self.dive_low,
             "korea": self.korea}
        if self.ace > 0:
            w["ace"] = self.ace
        if self.frozen > 0:
            w["frozen"] = self.frozen
        tot = sum(max(v, 0.0) for v in w.values())
        if tot <= 0:
            raise ValueError("OpponentMix: all weights are zero")
        return {k: max(v, 0.0) / tot for k, v in w.items()}

    @staticmethod
    def parse(spec: str, base: Optional["OpponentMix"] = None) -> "OpponentMix":
        """'selfplay=0.5,a150=0.3' -> OpponentMix (unlisted keys keep their default)."""
        mix = dataclasses.replace(base) if base is not None else OpponentMix()
        names = {f.name for f in dataclasses.fields(OpponentMix)}
        for item in [s for s in spec.split(",") if s.strip()]:
            k, v = item.split("=", 1)
            k = k.strip()
            if k not in names:
                raise ValueError(f"unknown opponent-mix key {k!r}; valid: {sorted(names)}")
            cur = getattr(mix, k)
            setattr(mix, k, (v.strip().lower() in ("1", "true", "yes")) if isinstance(cur, bool) else float(v))
        return mix


@dataclass
class EnvConfig:
    reward: RewardConfig = field(default_factory=RewardConfig)
    opponents: OpponentMix = field(default_factory=OpponentMix)
    pool_dir: Optional[str] = None
    """Directory of .npz policy snapshots (selfplay opponents)."""
    round_seconds: float = 300.0
    opening_preset: str = "host_1008"
    """ArenaConfig.opening_preset: 'host_1008' (default: the 10/08 HOST's opening --
    HostPlant aircraft, integer alt/heading, official P2 placement) or 'arena'."""
    opening_mix: Dict[str, float] = field(default_factory=dict)
    """Per-episode opening draw, e.g. {'host_1008': 0.5, 'offensive': 0.2, 'defensive': 0.2,
    'head_on': 0.1}. Empty = always opening_preset. 'host_1008' is the HOST's opening; the
    other keys are ArenaConfig.init_geometry values on the 'arena' preset (offensive /
    defensive = the RL-spec rear-hemisphere starts at 1-2.5 km, seen from seat 'a').
    Diversifies the fight instead of always starting from the neutral beam pass."""
    learner_side: Optional[str] = None
    """'a' / 'b' to pin the learner's seat; None = random per episode."""
    action_curve: float = 1.5
    """Stick shaping for roll/pitch/yaw bins: u = sign(x) * |x|^curve (finer near centre)."""
    proxy_cone_deg: float = 5.0
    """Half-angle for the observable enemy-threat-time proxy (enemy velocity vector vs. LOS)."""
    pool_rescan_episodes: int = 5
    """Re-list pool_dir every N episodes (per worker)."""
    guard: bool = False
    """sp-v5: fly the learner and snapshot opponents with the rule-based ground guard
    (selfplay/guard.py) inside the 60 Hz loop, as the deployed agent does (GuardedAgent).
    Scripted opponents keep their own ground guards. Off = sp-v1..v4."""
    guard_floor_m: float = 100.0
    guard_look_ahead_s: float = 5.0
    throttle_levels: Optional[int] = None
    """None = the 21-bin throttle axis (command = bin / 20; sp-v1..v5). 3 = three throttle bins,
    bin 0 / 1 / 2 -> command 0.0 (idle) / 0.5 (military) / 1.0 (full afterburner); the action space
    becomes MultiDiscrete([21, 21, 21, 3]). Fixed for the life of a run (train.py refuses to resume
    with another value); a snapshot carries its own levels, see policy.NumpyPolicy."""
    log_reward_parts: bool = False
    """True = every finished episode's outcome carries ``rp_*`` keys (REWARD_PART_NAMES), the whole-episode
    sum of each reward term; train.py writes them to episodes.csv. Pure bookkeeping, the reward is unchanged."""
    frozen_path: str = ""
    """Path (as given: absolute or relative to the working directory) of the .npz policy that opponents.frozen > 0
    plays as the "frozen" opponent. "" = none; left out of the serialised config while it is empty."""


OPENINGS = ("host_1008", "arena", "beam_passing", "head_on", "offensive", "defensive")


def parse_opening_mix(spec: str) -> Dict[str, float]:
    """'host_1008=0.5,offensive=0.3,defensive=0.2' -> dict (normalised); '' -> {}."""
    out: Dict[str, float] = {}
    for item in [s for s in spec.split(",") if s.strip()]:
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in OPENINGS:
            raise ValueError(f"unknown opening {k!r}; valid: {OPENINGS}")
        out[k] = float(v)
    total = sum(out.values())
    if out and total <= 0:
        raise ValueError("opening mix weights must sum to > 0")
    return {k: v / total for k, v in out.items()}


def to_jsonable(obj) -> dict:
    d = dataclasses.asdict(obj)
    if isinstance(obj, EnvConfig):
        # keys added after sp-v5 are left out while they sit at their default, so a switched-off config
        # serialises exactly as before (config.json, the regress.py env fingerprint)
        for k, default in _OMIT_AT_DEFAULT.items():
            if k in d and d[k] == default and type(d[k]) is type(default):
                del d[k]
        for k, default in _OMIT_AT_DEFAULT_MIX.items():
            mix = d.get("opponents", {})
            if k in mix and mix[k] == default and type(mix[k]) is type(default):
                del mix[k]
    return d


def env_config_from_dict(d: dict) -> EnvConfig:
    d = dict(d)
    reward = RewardConfig(**d.pop("reward", {}))
    opp = OpponentMix(**d.pop("opponents", {}))
    return EnvConfig(reward=reward, opponents=opp, **d)
