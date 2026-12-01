"""The one non-clean-room module: the Korean champion's public model as a sparring opponent.

From sp-v3 on (user decision 2026-11-09) the Korean model ``korea_gylee20k_rg`` -- the
version we flew in the finals (RamGuardWrapper around KoreaPPOAgent, numpy inference
from the converted ``models/opponents/korea/gylee_20k.npz``; no .pt, no torch.load) --
is one of the training opponents. Runs that use it must state "trained with the Korean
public model as a sparring partner"; sp-v1 / sp-v2 never loaded it.

Everything third-party is imported lazily here, only when an episode actually draws
the ``korea`` opponent, so runs with ``OpponentMix.korea == 0`` still never load any
korea_* module (``tests/test_opponents.py::test_selfplay_never_loads_third_party_agent_modules``).
Training with it is launched through ``run_segments.py`` (every segment inside
``tools/safe_run.py``'s Job Object).
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

from typing import Optional

KOREA_SPEC = "korea_gylee20k_rg"


def build_korea(seed: Optional[int] = None):
    """A fresh ``korea_gylee20k_rg`` agent (deterministic; ``seed`` unused)."""
    from arena.agent_spec import build_light_agent

    return build_light_agent(KOREA_SPEC)
