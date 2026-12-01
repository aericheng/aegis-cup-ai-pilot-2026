"""T6 (docs/arena-spec.md §6): Straight vs Straight runs to timeout, no NaN."""
import math

from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.match import run_round


def test_t6_straight_vs_straight_timeout_no_nan_zero_attack():
    cfg = ArenaConfig(round_seconds=300.0)
    result = run_round(cfg, StraightAgent(), StraightAgent(), seed=0)

    assert result.reason == "timeout"
    assert abs(result.round_time_s - cfg.round_seconds) < cfg.dt + 1e-9

    for side in ("a", "b"):
        score = result.scores[side]
        assert not math.isnan(score.t_att_s)
        assert not math.isnan(score.t_g_s)
        assert not math.isnan(score.s_adv)
        assert not math.isnan(score.s_total)
        assert score.t_att_s == 0.0
