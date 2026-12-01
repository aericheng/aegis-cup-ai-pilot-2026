"""Round + batch match orchestration (docs/arena-spec.md §3)."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import geometry as geo
from .agents.base import Agent, InitInfo
from .config import ArenaConfig
from .logging import (
    AcmiWriter,
    ConeEventTracker,
    CsvWriter,
    acmi_destroyed,
    round_result_to_dict,
    write_round_json,
    write_summary_json,
)
from .referee import Referee, RoundResult
from .sim import DualSim, init_infos

from .mode_label import _SAFETY_RULE_PRIORITY, _tick_event, _tick_mode  # noqa: F401  (re-exported)


def _tick_metrics(sim: DualSim, ref: Referee, cfg: ArenaConfig) -> Dict[str, float]:
    state_a = sim.aircraft_state("a")
    state_b = sim.aircraft_state("b")
    distance_m = float(np.linalg.norm(state_b.pos_ned_m - state_a.pos_ned_m))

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
    p_a = sum(geo.position_advantage(ta_a, aa_a, df, cfg.angle_norm_denom_deg))
    p_b = sum(geo.position_advantage(ta_b, aa_b, df, cfg.angle_norm_denom_deg))

    return {
        "distance_m": distance_m, "ta_a_deg": ta_a, "aa_a_deg": aa_a, "ta_b_deg": ta_b, "aa_b_deg": aa_b,
        "df": df, "p_a": p_a, "p_b": p_b,
        "t_att_a_s": ref.attack_time_s("a"), "t_att_b_s": ref.attack_time_s("b"),
        "t_g_a_s": ref.g_time_s("a"), "t_g_b_s": ref.g_time_s("b"),
    }


def run_round(
    cfg: ArenaConfig,
    agent_a: Agent,
    agent_b: Agent,
    seed: Optional[int] = None,
    csv_path: Optional[Path] = None,
    acmi_path: Optional[Path] = None,
) -> RoundResult:
    """Run one round to termination; optionally write per-tick CSV/ACMI logs."""
    sim = DualSim(cfg)
    plan_a, plan_b = sim.reset(seed=seed)
    ref = Referee(cfg)
    info_a, info_b = init_infos(sim, cfg, plan_a, plan_b)
    agent_a.reset(0, info_a)
    agent_b.reset(1, info_b)

    csv_writer = CsvWriter(csv_path) if csv_path is not None else None
    acmi_writer = AcmiWriter(acmi_path) if acmi_path is not None else None
    cone_tracker = ConeEventTracker()

    max_ticks = int(cfg.round_seconds * cfg.sim_hz) + cfg.sim_hz * 5
    result: Optional[RoundResult] = None
    tick = 0
    try:
        while result is None:
            obs_a = sim.icd_obs("a")
            obs_b = sim.icd_obs("b")
            # Snapshotted before act() (see _tick_mode docstring): agents'
            # own `.stats` dict is a live, mutated-in-place reference (e.g.
            # BfmV0Agent/BfmV1Agent.stats forwards SafetyWrapper.stats
            # directly), so the "before" value must be a copy taken now, not
            # a second read of the same object after act() has already run.
            stats_before_a = dict(getattr(agent_a, "stats", None) or {}) if hasattr(agent_a, "stats") else None
            stats_before_b = dict(getattr(agent_b, "stats", None) or {}) if hasattr(agent_b, "stats") else None
            action_a = np.asarray(agent_a.act(obs_a), dtype=np.float64)
            action_b = np.asarray(agent_b.act(obs_b), dtype=np.float64)
            sim.step(action_a, action_b)
            tick += 1
            t = tick * cfg.dt

            state_a = sim.aircraft_state("a")
            state_b = sim.aircraft_state("b")
            result = ref.step(state_a, state_b, cfg.dt)

            if csv_writer is not None:
                metrics = _tick_metrics(sim, ref, cfg)
                mode_a = _tick_mode(agent_a, stats_before_a)
                mode_b = _tick_mode(agent_b, stats_before_b)
                event_a = _tick_event(agent_a)
                event_b = _tick_event(agent_b)
                csv_writer.write_tick(
                    tick, t, obs_a, obs_b, action_a, action_b, metrics,
                    mode_a=mode_a, mode_b=mode_b, event_a=event_a, event_b=event_b,
                )
            if acmi_writer is not None:
                events = cone_tracker.step({"a": ref.attack_time_s("a"), "b": ref.attack_time_s("b")})
                if result is not None and result.reason == "kill" and result.winner is not None:
                    events += acmi_destroyed("b" if result.winner == "a" else "a")
                acmi_writer.write_tick(t, sim.pose("a"), sim.pose("b"), events)

            if tick > max_ticks:
                raise RuntimeError(f"round did not terminate within {max_ticks} ticks (referee bug?)")
    finally:
        if csv_writer is not None:
            csv_writer.close()
        if acmi_writer is not None:
            acmi_writer.close()

    return result


@dataclasses.dataclass
class MatchSummary:
    rounds: int
    win_rate_a: float
    win_rate_b: float
    void: int
    kills: int
    crashes: int
    collisions: int
    mean_s_a: float
    mean_s_b: float
    mean_t_att_a: float
    mean_t_att_b: float
    mean_t_g_a: float
    mean_t_g_b: float
    max_g_seen: float
    bounds_applied: bool


def run_match(
    cfg: ArenaConfig,
    agent_a: Agent,
    agent_b: Agent,
    n_rounds: int,
    seed: Optional[int] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[List[RoundResult], MatchSummary]:
    """Run n_rounds rounds; void rounds (R11) are automatically re-rolled.

    Round seeds are derived via ``np.random.SeedSequence(seed).spawn(n_rounds)``
    (R2 finding, docs/arena-spec.md near R20; docs/bfm-v0-progress.md F1) --
    the previous ``base_seed = seed + i`` made ``--seed 1 --rounds 5`` produce
    the *same* rounds as ``--seed 0``'s rounds 1-5 (a fixed round-index offset
    is indistinguishable from a different top-level seed under a linear
    scheme), so "seed 0 x10" and any "seed 1/2" generalization check were
    silently re-running the same handful of initial conditions.
    ``SeedSequence.spawn`` gives statistically independent, non-overlapping
    child streams per (seed, round-index) pair; ``generate_state(1)[0]``
    turns each child into a plain uint32 usable wherever an int seed was
    used before (``sim.py`` calls ``np.random.default_rng(seed)``, which
    accepts either). Determinism (T8/D1) is unaffected: the same top-level
    seed still deterministically produces the same round seeds and results;
    only the *mapping* from (seed, i) to round content changed, so results
    from old runs are not byte-reproducible under the new scheme, but a
    fresh same-seed rerun still is.
    """
    if n_rounds < 0:
        # numpy 1.26 does not reject a negative count: SeedSequence.spawn(-1) allocates without bound.
        raise ValueError(f"n_rounds must be >= 0, got {n_rounds}")
    results: List[RoundResult] = []
    round_seeds: Optional[List[int]] = (
        None if seed is None else [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_rounds)]
    )
    for i in range(n_rounds):
        base_seed = None if round_seeds is None else round_seeds[i]
        result: Optional[RoundResult] = None
        for attempt in range(cfg.void_reround_max_attempts + 1):
            round_seed = None if base_seed is None else base_seed + attempt * 100_000
            csv_path = (Path(out_dir) / f"round_{i}.csv") if out_dir is not None else None
            acmi_path = (Path(out_dir) / f"round_{i}.acmi") if out_dir is not None else None
            result = run_round(cfg, agent_a, agent_b, seed=round_seed, csv_path=csv_path, acmi_path=acmi_path)
            if result.reason != "void":
                break
        assert result is not None
        results.append(result)
        if out_dir is not None:
            write_round_json(Path(out_dir) / f"round_{i}.json", result)

    n = len(results)
    wins_a = sum(1 for r in results if r.winner == "a")
    wins_b = sum(1 for r in results if r.winner == "b")
    summary = MatchSummary(
        rounds=n,
        win_rate_a=(wins_a / n) if n else 0.0,
        win_rate_b=(wins_b / n) if n else 0.0,
        void=sum(1 for r in results if r.reason == "void"),
        kills=sum(1 for r in results if r.reason == "kill"),
        crashes=sum(1 for r in results if r.reason == "crash"),
        collisions=sum(1 for r in results if r.reason == "collision"),
        mean_s_a=float(np.mean([r.scores["a"].s_total for r in results])) if n else 0.0,
        mean_s_b=float(np.mean([r.scores["b"].s_total for r in results])) if n else 0.0,
        mean_t_att_a=float(np.mean([r.scores["a"].t_att_s for r in results])) if n else 0.0,
        mean_t_att_b=float(np.mean([r.scores["b"].t_att_s for r in results])) if n else 0.0,
        mean_t_g_a=float(np.mean([r.scores["a"].t_g_s for r in results])) if n else 0.0,
        mean_t_g_b=float(np.mean([r.scores["b"].t_g_s for r in results])) if n else 0.0,
        max_g_seen=float(max([max(r.max_g_a, r.max_g_b) for r in results], default=0.0)),
        bounds_applied=cfg.bounds is not None,
    )
    if out_dir is not None:
        write_summary_json(
            Path(out_dir) / "summary.json",
            {"rounds": [round_result_to_dict(r) for r in results], "summary": dataclasses.asdict(summary)},
        )
    return results, summary
