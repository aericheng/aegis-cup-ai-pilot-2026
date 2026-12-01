"""``python -m arena --a <agent> --b <agent> --rounds N --seed S --out DIR``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

from .agent_spec import KOREA_BUILDERS
from .agents.base import Agent
from .agents.bfm_v0 import BfmV0Agent
from .agents.bfm_v1 import BfmV1Agent
from .agents.official_sac import OfficialSACAgent
from .agents.official_sac_1008 import OfficialSAC1008Agent
from .agents.safety import SafetyConfig, SafetyWrapper
from .agents.straight import StraightAgent
from .agents.udp_bridge import UDPBridgeAgent
from .config import _SCORE_WEIGHT_PRESETS, ArenaConfig
from .match import run_match

# Other teams' public SAC checkpoints are not distributed with this repository
# (see NOTICE.md). Without the loader module the agents are simply not registered.
try:
    from .agents.third_party_sac_1008 import THIRD_PARTY_SAC_MODELS, make_third_party_sac
except ModuleNotFoundError as _exc:  # pragma: no cover - depends on what is distributed
    if not (_exc.name or "").endswith("third_party_sac_1008"):
        raise
    THIRD_PARTY_SAC_MODELS = ()
    make_third_party_sac = None


def _make_safe_official_sac() -> Agent:
    return SafetyWrapper(OfficialSACAgent(), SafetyConfig())


def _make_safe_official_sac_1008() -> Agent:
    return SafetyWrapper(OfficialSAC1008Agent(), SafetyConfig())


def _third_party_factory(name: str) -> Callable[[], Agent]:
    return lambda: make_third_party_sac(name)


def _safe_third_party_factory(name: str) -> Callable[[], Agent]:
    return lambda: SafetyWrapper(make_third_party_sac(name), SafetyConfig())


AGENT_FACTORIES: Dict[str, Callable[[], Agent]] = {
    "straight": StraightAgent,
    "official_sac": OfficialSACAgent,
    "official_sac_1008": OfficialSAC1008Agent,
    "udp_bridge": UDPBridgeAgent,
    "bfm_v0": BfmV0Agent,
    "bfm_v1": BfmV1Agent,
    "safe_official_sac": _make_safe_official_sac,
    "safe_official_sac_1008": _make_safe_official_sac_1008,
    # D 類 (docs/opponent-pool.md): publicly released third-party SAC checkpoints.
    **{name: _third_party_factory(name) for name in THIRD_PARTY_SAC_MODELS},
    **{f"safe_{name}": _safe_third_party_factory(name) for name in THIRD_PARTY_SAC_MODELS},
    # E 類 (docs/opponent-pool.md): Korean 1st-place PPO (arena/agents/korea_ppo.py).
    **{name: (lambda b=b: b({})) for name, b in KOREA_BUILDERS.items()},
}


def build_agent(name: str) -> Agent:
    if name not in AGENT_FACTORIES:
        raise ValueError(
            f"unknown agent: {name!r} (choices: {sorted(AGENT_FACTORIES)}); "
            "agents that wrap third-party models are not distributed with this repository, see NOTICE.md"
        )
    return AGENT_FACTORIES[name]()


def build_config(args: argparse.Namespace) -> ArenaConfig:
    cfg = ArenaConfig() if args.score_preset is None else ArenaConfig(score_preset=args.score_preset)
    if args.init_dist is not None:
        cfg.init_dist_ft = float(args.init_dist)
        cfg.init_dist_random = False  # explicit distance overrides the 3k/6k/9k draw
    if args.geometry is not None:
        cfg.init_geometry = args.geometry
    if args.round_seconds is not None:
        cfg.round_seconds = float(args.round_seconds)
    return cfg


def _print_report(results, summary) -> None:
    print(f"{'round':>5} {'reason':>10} {'winner':>6} {'S_a':>10} {'S_b':>10} "
          f"{'T_att_a':>8} {'T_att_b':>8} {'T_G_a':>7} {'T_G_b':>7} {'maxG_a':>7} {'maxG_b':>7}")
    for i, r in enumerate(results):
        print(
            f"{i:>5} {r.reason:>10} {str(r.winner):>6} "
            f"{r.scores['a'].s_total:>10.1f} {r.scores['b'].s_total:>10.1f} "
            f"{r.scores['a'].t_att_s:>8.2f} {r.scores['b'].t_att_s:>8.2f} "
            f"{r.scores['a'].t_g_s:>7.2f} {r.scores['b'].t_g_s:>7.2f} "
            f"{r.max_g_a:>7.2f} {r.max_g_b:>7.2f}"
        )
    print()
    print(
        f"rounds={summary.rounds} win_rate_a={summary.win_rate_a:.2f} win_rate_b={summary.win_rate_b:.2f} "
        f"void={summary.void} kills={summary.kills} crashes={summary.crashes} collisions={summary.collisions}"
    )
    print(
        f"mean_S_a={summary.mean_s_a:.1f} mean_S_b={summary.mean_s_b:.1f} "
        f"mean_T_att_a={summary.mean_t_att_a:.2f} mean_T_att_b={summary.mean_t_att_b:.2f} "
        f"mean_T_G_a={summary.mean_t_g_a:.2f} mean_T_G_b={summary.mean_t_g_b:.2f} "
        f"max_G_seen={summary.max_g_seen:.2f}"
    )
    if not summary.bounds_applied:
        print("[note] battlefield bounds not applied (R13/Q6 open question, ArenaConfig.bounds=None)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m arena", description="Local 1v1 JSBSim F-16 arena")
    parser.add_argument("--a", required=True, choices=sorted(AGENT_FACTORIES), help="side A agent")
    parser.add_argument("--b", required=True, choices=sorted(AGENT_FACTORIES), help="side B agent")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--init-dist", type=float, default=None, help="initial distance, feet (R2); omit to draw 3000/6000/9000 per round")
    parser.add_argument(
        "--geometry",
        choices=["head_on", "abeam_neutral", "diverging", "beam_passing", "tail_to_tail"],
        default=None,
        help="initial geometry; default follows ArenaConfig (beam_passing per host's LINE answer)",
    )
    parser.add_argument("--round-seconds", type=float, default=None)
    parser.add_argument(
        "--score-preset",
        choices=sorted(_SCORE_WEIGHT_PRESETS),
        default=None,
        help=(
            "scoring weight preset for w_time/w_g/w_pos (R14/R15/R16/R22); "
            "default follows ArenaConfig (host_exe_0919 = exact fit against "
            "a real host match run, docs/host-scoring-reverse.md F#3)"
        ),
    )
    parser.add_argument("--out", type=str, required=True, help="output directory for CSV/ACMI/JSON logs")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")

    cfg = build_config(args)
    agent_a = build_agent(args.a)
    agent_b = build_agent(args.b)
    out_dir = Path(args.out)

    results, summary = run_match(cfg, agent_a, agent_b, n_rounds=args.rounds, seed=args.seed, out_dir=out_dir)
    _print_report(results, summary)
    print(f"score_preset={cfg.score_preset} w_time={cfg.w_time} w_g={cfg.w_g} w_pos={cfg.w_pos} w_base={cfg.w_base}")
    print(f"logs written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
