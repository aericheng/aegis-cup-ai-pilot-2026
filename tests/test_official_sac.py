"""T8 (docs/arena-spec.md §6): same-seed determinism for official_sac vs straight."""
import hashlib
from pathlib import Path

from arena.agents.official_sac import OfficialSACAgent
from arena.agents.straight import StraightAgent
from arena.config import ArenaConfig
from arena.match import run_round


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_t8_official_sac_vs_straight_is_deterministic(tmp_path):
    cfg = ArenaConfig()
    csv1 = tmp_path / "round_1.csv"
    csv2 = tmp_path / "round_2.csv"

    agent_a1, agent_b1 = OfficialSACAgent(), StraightAgent()
    result1 = run_round(cfg, agent_a1, agent_b1, seed=0, csv_path=csv1)

    agent_a2, agent_b2 = OfficialSACAgent(), StraightAgent()
    result2 = run_round(cfg, agent_a2, agent_b2, seed=0, csv_path=csv2)

    assert result1.reason == result2.reason
    assert result1.winner == result2.winner
    assert result1.round_time_s == result2.round_time_s
    assert _sha256(csv1) == _sha256(csv2)
