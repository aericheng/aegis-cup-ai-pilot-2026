"""Deploy path of a self-play snapshot: the agent a HOST player (``python -m player
--agent-spec selfplay:model=...``) flies, plus a wall-clock timing wrapper.

* ``build_policy_agent`` is the one assembly of ``NumpyPolicy`` + ``PolicyAgent`` + optional
  ``GuardedAgent``; ``selfplay/gate.py::_policy_agent`` builds the same object from the same
  defaults (``tests/test_host_path.py`` pins that bit for bit), so what the gate passed is what
  flies. numpy only: no torch, no stable_baselines3, no gymnasium (the player process stays light).
* ``TimedAgent`` wraps any ``Agent``: records the wall time of every ``act()`` and writes a JSON
  summary (count, mean, p50, p99, max, count over one 60 Hz frame), and exposes the guard state the
  player CSV has no column for: ``.mode`` is ``"guard"`` on the ticks the ground guard took the
  stick (``arena/mode_label.py`` reads it into the CSV ``mode`` column), ``.guard_ticks`` is the
  running count. ``selfplay/guard.py`` is untouched.

The timing covers ``agent.act()`` only, not the UDP receive/send or the CSV write of the player.
"""
from __future__ import annotations

import atexit
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from arena.agents.base import Agent, InitInfo

from .config import EnvConfig
from .guard import GuardConfig, GuardedAgent
from .policy import NumpyPolicy, PolicyAgent

FRAME_BUDGET_MS = 1000.0 / 60.0
"""The HOST runs at 60 Hz (Setting.txt RUN_FPS): one tick is 16.67 ms."""
GUARD_MODE = "guard"
_FLUSH_EVERY_ACTS = 3600  # rewrite the JSON about once a minute of flight, so a killed player still leaves one


def build_policy_agent(path, guard: bool = True, guard_cfg: Optional[GuardConfig] = None,
                       round_seconds: float = 300.0, action_curve: Optional[float] = None,
                       proxy_cone_deg: Optional[float] = None) -> Agent:
    """``PolicyAgent(NumpyPolicy.load(path))``, wrapped in ``GuardedAgent`` when ``guard``.
    Same argmax decoding and defaults as the gate: round 300 s, ``EnvConfig`` curve and cone,
    ``GuardConfig()`` (100 m / 5 s)."""
    env = EnvConfig()
    agent = PolicyAgent(NumpyPolicy.load(path), round_seconds=round_seconds,
                        action_curve=env.action_curve if action_curve is None else action_curve,
                        proxy_cone_deg=env.proxy_cone_deg if proxy_cone_deg is None else proxy_cone_deg)
    if not guard:
        return agent
    return GuardedAgent(agent, guard_cfg or GuardConfig())


def build_deploy_agent(path, guard: bool = True, latency_log: Optional[str] = None) -> Agent:
    """What ``arena.agent_spec``'s ``selfplay`` builder returns: the gate's agent inside a
    ``TimedAgent`` (always, so the guard state reaches the player CSV ``mode`` column; the JSON
    is only written when ``latency_log`` is given)."""
    return TimedAgent(build_policy_agent(path, guard=guard), latency_log, label=str(path))


def _stats_ms(ms: List[float]) -> Dict[str, Any]:
    if not ms:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p99_ms": None, "max_ms": None, "n_over_frame": 0}
    a = np.asarray(ms, dtype=np.float64)
    return {"n": int(a.size), "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max()),
            "n_over_frame": int((a > FRAME_BUDGET_MS).sum())}


class TimedAgent(Agent):
    """Pass-through wrapper: same output as ``inner`` bit for bit, plus timing and guard state.
    ``reset`` closes the current round's record (the player resets once per round), and the JSON
    is rewritten at every reset, about once a minute, on ``close()`` and at interpreter exit."""

    def __init__(self, inner: Agent, log_path: Optional[str] = None, label: str = "") -> None:
        self.inner = inner
        self.log_path = None if not log_path else Path(log_path)
        self.label = label
        self._all_ms: List[float] = []
        self._rounds: List[Dict[str, Any]] = []
        self._cur_ms: List[float] = []
        self._cur_guard0 = 0
        self._cur_obs14: Optional[float] = None
        self._mode = ""
        if self.log_path is not None:
            atexit.register(self.close)

    # ---- guard state (read-only) ----------------------------------------
    @property
    def mode(self) -> str:
        """``"guard"`` if the ground guard overrode the last ``act``, else ``""``."""
        return self._mode

    @property
    def guard_ticks(self) -> int:
        return int(getattr(self.inner, "guard_ticks", 0))

    # ---- Agent interface ------------------------------------------------
    def reset(self, side: int, init: InitInfo) -> None:
        self._close_round()
        self.inner.reset(side, init)
        self._cur_guard0 = 0
        self._cur_obs14 = None
        self._mode = ""
        self._flush()

    def act(self, obs: np.ndarray) -> np.ndarray:
        g0 = self.guard_ticks
        t0 = time.perf_counter()
        cmd = self.inner.act(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._all_ms.append(dt_ms)
        self._cur_ms.append(dt_ms)
        if self._cur_obs14 is None:
            self._cur_obs14 = float(obs[14])
        self._mode = GUARD_MODE if self.guard_ticks > g0 else ""
        if self.log_path is not None and len(self._all_ms) % _FLUSH_EVERY_ACTS == 0:
            self._flush()
        return cmd

    # ---- report ---------------------------------------------------------
    def _round_record(self) -> Dict[str, Any]:
        rec = _stats_ms(self._cur_ms)
        rec["guard_ticks"] = self.guard_ticks - self._cur_guard0
        rec["first_obs14_agent_facing"] = self._cur_obs14
        return rec

    def _close_round(self) -> None:
        if self._cur_ms:
            self._rounds.append(self._round_record())
            self._cur_ms = []

    def summary(self) -> Dict[str, Any]:
        rounds = self._rounds + ([self._round_record()] if self._cur_ms else [])
        out = {"label": self.label, "frame_budget_ms": FRAME_BUDGET_MS,
               "scope": "agent.act() wall time only (time.perf_counter); no UDP, no CSV"}
        out.update(_stats_ms(self._all_ms))
        out["guard_ticks"] = sum(r["guard_ticks"] for r in rounds)
        out["rounds"] = rounds
        return out

    def _flush(self) -> None:
        if self.log_path is None or not self._all_ms:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text(json.dumps(self.summary(), indent=1), encoding="utf-8", newline="\n")
        except OSError:
            pass  # a full disk or a locked file must never take the player down

    def close(self) -> None:
        self._flush()
