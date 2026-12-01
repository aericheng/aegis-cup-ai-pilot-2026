"""Per-tick diagnostics mode label, shared by arena/match.py (arena CSV
``mode_a``/``mode_b``) and player/player_bfm.py (player CSV ``mode``).
Kept free of simulator/torch imports so the competition player can use it."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from .agents.base import Agent

# SafetyWrapper rule priority, matching arena/agents/safety.py's own module
# docstring ("ground avoidance > G limit > minimum airspeed"). Used only to
# pick a single label when more than one rule's counter incremented on the
# same tick (g_limit and speed_floor are not mutually exclusive there).
_SAFETY_RULE_PRIORITY: Tuple[str, ...] = ("ground", "g_limit", "speed_floor")


def _tick_mode(agent: Agent, stats_before: Optional[Dict[str, int]]) -> str:
    """Per-tick diagnostics label for one side's agent, for the CSV
    ``mode_a``/``mode_b`` columns (arena/logging.py). Never modifies
    ``arena/agents/safety.py`` -- SafetyWrapper only exposes cumulative
    trigger *counts* in ``.stats``, not a per-tick "did I override this
    exact tick" flag, so an override is inferred by diffing ``.stats``
    across this one ``act()`` call (``stats_before`` snapshotted by the
    caller immediately before calling ``act()``, compared against the
    agent's live ``.stats`` immediately after).

    Priority when a SafetyWrapper is present: any rule whose counter grew
    this tick wins over the inner agent's own ``.mode`` (SafetyWrapper's own
    priority order, ground > g_limit > speed_floor, per its module
    docstring) -- reported as ``"safety:<rule>"``. Note ``g_limit``'s
    counter increments whenever |nz| is over the soft cap even on the rare
    tick where the scale-down check (``would_increase``) leaves the command
    unchanged (safety.py's own "envelope was tight" vs. "wrapper had to
    intervene" distinction, see its module docstring) -- this label follows
    that same wrapper-native semantics rather than a stricter "actually
    changed the command" test, since safety.py cannot be modified to expose
    one.

    Falls back to the agent's own ``.mode`` (only ``BfmV1Agent`` sets one)
    when no safety counter grew this tick, else ``""`` for an agent with
    neither attribute (straight, official_sac, udp_bridge, bare bfm_v0/v1
    core without a wrapper).
    """
    stats_after = getattr(agent, "stats", None)
    if stats_before is not None and stats_after is not None:
        for name in _SAFETY_RULE_PRIORITY:
            if stats_after.get(name, 0) > stats_before.get(name, 0):
                return f"safety:{name}"
    mode = getattr(agent, "mode", None)
    return mode if isinstance(mode, str) else ""


def _tick_event(agent: object) -> str:
    """Per-tick event label for one side's agent, for the CSV ``a_event``/
    ``b_event`` columns (arena/logging.py). An agent opts into this pipeline
    purely by exposing a plain ``event`` attribute (a ``str``, or ``None`` on
    ticks with nothing to report) -- e.g. a reactive target agent sets
    ``self.event = "break_turn"`` right before returning from ``act()``.
    Falls back to ``""`` for any agent that never exposes ``event`` at all
    (every agent in this repo today: straight, official_sac, bfm_v0, bfm_v1,
    udp_bridge), exactly like ``_tick_mode``'s own fallback shape.

    ``SafetyWrapper`` (arena/agents/safety.py) does not forward ``.mode``
    from its wrapped agent either -- it only ever *peeks* at
    ``self.inner.mode`` internally for its own min-airspeed rule
    (``getattr(self.inner, "mode", "")``). This function applies the same
    peek-through-``.inner`` pattern for ``event``, so an ``event``-emitting
    agent built as ``SafetyWrapper(MyTargetAgent())`` (the same composition
    ``arena/cli.py`` and ``tools/compare_agents.py`` already use for
    ``safe_official_sac``) still reaches the CSV -- walking ``.inner`` to
    arbitrary depth in case of multiple nested wrappers.
    """
    current = agent
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "event"):
            value = getattr(current, "event")
            return value if isinstance(value, str) else ""
        current = getattr(current, "inner", None)
    return ""
