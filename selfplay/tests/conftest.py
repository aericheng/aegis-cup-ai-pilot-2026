import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import dataclasses  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture
def place(monkeypatch):
    """place(fn): make every DualSim.reset use plans returned by fn(cfg, rng),
    where fn may call the original planner via place.orig."""
    import arena.sim as sim_mod

    orig = sim_mod.plan_initial_conditions

    def _install(fn):
        monkeypatch.setattr(sim_mod, "plan_initial_conditions", lambda cfg, rng: fn(cfg, rng))

    _install.orig = orig
    return _install
