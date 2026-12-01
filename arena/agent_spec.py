"""Agent spec strings: ``name`` or ``name:field=value,field2=value2``.

Shared by ``tools/compare_agents.py`` / ``tools/eval_gate.py`` (which add
builders for the heavy agents such as official_sac) and
``player/player_bfm.py --agent-spec`` (which only needs the rule-based
agents, so this module must not import torch/SB3). Overrides are applied to
the agent's config dataclass(es) by field name; see ``apply_overrides``.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Tuple

from .agents.base import Agent
from .agents.bfm_v0 import BfmV0Agent, BfmV0Config
from .agents.bfm_v1 import BfmV1Agent, BfmV1Config
from .agents.host_p2 import HostP2Agent, HostP2Config
from .agents.ram_guard import RamGuardConfig, RamGuardWrapper
from .agents.safety import SafetyConfig, SafetyWrapper
from .agents.straight import StraightAgent
from .agents.targets import PRESETS as _TARGET_PRESETS, TargetAgent


# Named presets: a single memorable token that expands to a full spec
# string, so match-day operators never have to hand-type a long
# field=value,... list. Add new finalized control laws here; never remove
# one that has already flown (docs/finals-day-sop.md links to these names).
_V1_BASE_0929B = (
    "bfm_v1:merge_break_v1=True,merge_lag_v1=True,elev_g_kp=0.3,"
    "alt_no_dive_m=1800,alt_hard_climb_m=1500,merge_break_warning_s=6.0,"
    "merge_break_safety_radius_m=150,g_loop_v3=True"
)

# RL-tracking opponents (docs/rl-spec.md, docs/opponent-pool.md category A):
# V1_BASE_0929b's bfm_v1 control law with its coarse-tracking roll/G
# decision handed off to a frozen SAC checkpoint instead
# (rl_tracking=True,rl_model=<checkpoint>). The checkpoints are the tracked
# copies under models/deploy/ (sources in its README.md, sha256 in its
# SHA256SUMS), byte-for-byte the files the 2026-09-30 evaluations loaded
# from runs/rl/ (runs/eg-{rlv1,rlv2,rlv3best}-sac-s*-2026-09-30.log /
# runs/pool-{rlv1,rlv2,rlv3best}-sac-s0-5-2026-09-30.txt), so apart from the
# model path these are exactly the spec strings run and logged there.
# rl_v1/rl_v2 are their run's final_model.zip; rl_v3 is its run's
# best_model.zip, because that is what those runs evaluated.
_RL_V1_MODEL = "models/deploy/rl_v1.zip"
_RL_V2_MODEL = "models/deploy/rl_v2.zip"
_RL_V3_MODEL = "models/deploy/rl_v3.zip"

NAMED_SPECS: Dict[str, str] = {
    "V1_BASE_0929b": _V1_BASE_0929B,
    "rl_v1": f"{_V1_BASE_0929B},rl_tracking=True,rl_model={_RL_V1_MODEL}",
    "rl_v2": f"{_V1_BASE_0929B},rl_tracking=True,rl_model={_RL_V2_MODEL}",
    "rl_v3": f"{_V1_BASE_0929B},rl_tracking=True,rl_model={_RL_V3_MODEL}",
}


def expand_named_spec(spec: str) -> str:
    """Expand a named preset (``NAMED_SPECS``) into its full
    ``name:field=value,...`` spec string. Any spec whose leading name is not
    a known preset is returned unchanged. A preset combined with its own
    trailing overrides (``"V1_BASE_0929b:elev_g_kp=0.5"``) expands the preset
    first and lets the trailing overrides win (last occurrence of a
    field=value pair wins, same rule as ``parse_agent_spec`` uses for a
    plain spec with repeated fields)."""
    name = spec.split(":", 1)[0]
    if name not in NAMED_SPECS:
        return spec
    expanded = NAMED_SPECS[name]
    if ":" in spec:
        _, rest = spec.split(":", 1)
        return f"{expanded},{rest}"
    return expanded


def parse_agent_spec(spec: str) -> Tuple[str, Dict[str, str]]:
    """``"bfm_v0"`` -> ("bfm_v0", {}); ``"bfm_v0:a=1,b=2"`` -> ("bfm_v0", {"a": "1", "b": "2"}).
    Named presets (``NAMED_SPECS``) are expanded first, so
    ``"V1_BASE_0929b"`` parses exactly like its full spec string."""
    spec = expand_named_spec(spec)
    if ":" not in spec:
        return spec, {}
    name, rest = spec.split(":", 1)
    overrides: Dict[str, str] = {}
    for item in rest.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"bad override {item!r} in agent spec {spec!r}; expected field=value")
        k, v = item.split("=", 1)
        overrides[k.strip()] = v.strip()
    return name, overrides


def coerce(value: str, target_type: type) -> Any:
    """Coerce a CLI string into the type of the dataclass field's current
    (default) value. Field *annotations* are unusable for this: every
    agents/*.py file has ``from __future__ import annotations``, so
    ``dataclasses.fields(...).type`` is a string, not a real type -- the
    runtime type of the current value is used instead."""
    if target_type is bool:
        low = value.strip().lower()
        if low in ("true", "1", "yes", "y"):
            return True
        if low in ("false", "0", "no", "n"):
            return False
        raise ValueError(f"cannot parse bool from {value!r} (use true/false)")
    if target_type in (int, float, str):
        return target_type(value)
    # Optional[float]/etc. default None -> best-effort numeric parse.
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except ValueError:
        return value


def apply_overrides(named_cfgs: Dict[str, Any], overrides: Dict[str, str], agent_name: str) -> None:
    """Apply ``overrides`` (field -> string value) across one or more
    dataclass instances in ``named_cfgs`` (e.g. {"BfmV0Config": cfg1,
    "SafetyConfig": cfg2}), matching each key against each dataclass's field
    names in order. Unmatched keys raise with the full list of valid field
    names across all of this agent's config dataclasses."""
    remaining = dict(overrides)
    for obj in named_cfgs.values():
        field_names = {f.name for f in dataclasses.fields(obj)}
        for key in list(remaining):
            if key in field_names:
                current = getattr(obj, key)
                setattr(obj, key, coerce(remaining.pop(key), type(current)))
    if remaining:
        valid = sorted({f.name for obj in named_cfgs.values() for f in dataclasses.fields(obj)})
        raise ValueError(
            f"agent {agent_name!r}: unknown config field(s) {sorted(remaining)}; "
            f"valid fields ({'+'.join(named_cfgs)}): {valid}"
        )


def no_config_builder(agent_name: str, agent_cls: Callable[[], Agent]) -> Callable[[Dict[str, str]], Agent]:
    def _build(overrides: Dict[str, str]) -> Agent:
        if overrides:
            raise ValueError(
                f"agent {agent_name!r} has no overridable config dataclass "
                f"(got overrides {sorted(overrides)}); only bfm_v0, bfm_v1 and "
                f"safe_official_sac support field=value"
            )
        return agent_cls()

    return _build


def build_bfm_v0(overrides: Dict[str, str]) -> Agent:
    bfm_cfg = BfmV0Config()
    safety_cfg = SafetyConfig()
    apply_overrides({"BfmV0Config": bfm_cfg, "SafetyConfig": safety_cfg}, overrides, "bfm_v0")
    return BfmV0Agent(cfg=bfm_cfg, safety_cfg=safety_cfg)


def build_bfm_v1(overrides: Dict[str, str]) -> Agent:
    bfm_cfg = BfmV1Config()
    safety_cfg = SafetyConfig()
    apply_overrides({"BfmV1Config": bfm_cfg, "SafetyConfig": safety_cfg}, overrides, "bfm_v1")
    if bfm_cfg.rl_tracking and bfm_cfg.rl_model:
        # docs/rl-spec.md §8 deployment: "bfm_v1:...,rl_tracking=True,
        # rl_model=<path>" loads a frozen SB3 SAC checkpoint. Imported here,
        # not at module level, so this module keeps working without
        # torch/SB3 installed for every other spec (module docstring above).
        from .rl.deploy import RLTrackingBfmV1Agent

        return RLTrackingBfmV1Agent(bfm_cfg, safety_cfg)
    return BfmV1Agent(cfg=bfm_cfg, safety_cfg=safety_cfg)


def build_host_p2(overrides: Dict[str, str]) -> Agent:
    bank_cfg = HostP2Config()
    safety_cfg = SafetyConfig()
    apply_overrides({"HostP2Config": bank_cfg, "SafetyConfig": safety_cfg}, overrides, "host_p2")
    return SafetyWrapper(HostP2Agent(bank_cfg), safety_cfg)


def _build_target(name: str) -> Callable[[Dict[str, str]], Agent]:
    def _build(overrides: Dict[str, str]) -> Agent:
        cfg = dataclasses.replace(_TARGET_PRESETS[name])
        safety_cfg = SafetyConfig()
        apply_overrides({"TargetConfig": cfg, "SafetyConfig": safety_cfg}, overrides, name)
        return SafetyWrapper(TargetAgent(cfg), safety_cfg)

    return _build


# E 類 (docs/opponent-pool.md): the Korean 1st-place PPO actors, numpy only
# (arena/agents/korea_ppo.py). Agent name suffix -> KoreaPPOConfig.model.
KOREA_AGENT_MODELS: Dict[str, str] = {"gylee20k": "gylee20k", "gylee46k": "gylee46k"}


def _load_korea_ppo(agent_name: str):
    """Import the adapter for the Korean PPO only when such an agent is really built.
    That model and its adapter are not distributed with this repository."""
    try:
        from .agents.korea_ppo import KoreaPPOAgent, KoreaPPOConfig
    except ModuleNotFoundError as exc:
        if not (exc.name or "").endswith(("korea_ppo", "korea_obs", "korea_weights")):
            raise
        raise RuntimeError(
            f"agent {agent_name!r} needs a third-party model that is not distributed "
            "with this repository; see NOTICE.md"
        ) from exc
    return KoreaPPOAgent, KoreaPPOConfig


def _build_korea(model: str, safe: bool, ram_guard: bool = False) -> Callable[[Dict[str, str]], Agent]:
    """``korea_<m>``: raw policy, KoreaPPOConfig overrides
    (throttle_history_scale, origin_mode). ``korea_<m>_rg``:
    ``RamGuardWrapper(KoreaPPOAgent)`` with no SafetyWrapper, also accepts
    RamGuardConfig overrides (11/02 finals candidate: RamGuard only, safety
    layer off; same per-tick output as ``safe_korea_<m>_rg`` with every
    SafetyWrapper rule disabled). ``safe_korea_<m>``: wrapped in
    SafetyWrapper, also accepts SafetyConfig overrides. ``safe_korea_<m>_rg``:
    ``SafetyWrapper(RamGuardWrapper(KoreaPPOAgent))``, also accepts
    RamGuardConfig overrides (arena/agents/ram_guard.py)."""
    name = f"{'safe_' if safe else ''}korea_{model}{'_rg' if ram_guard else ''}"

    def _build(overrides: Dict[str, str]) -> Agent:
        KoreaPPOAgent, KoreaPPOConfig = _load_korea_ppo(name)
        cfg = KoreaPPOConfig(model=KOREA_AGENT_MODELS[model])
        if not safe:
            if ram_guard:
                guard_cfg = RamGuardConfig()
                apply_overrides({"KoreaPPOConfig": cfg, "RamGuardConfig": guard_cfg}, overrides, name)
                return RamGuardWrapper(KoreaPPOAgent(cfg), guard_cfg)
            apply_overrides({"KoreaPPOConfig": cfg}, overrides, name)
            return KoreaPPOAgent(cfg)
        safety_cfg = SafetyConfig()
        if ram_guard:
            guard_cfg = RamGuardConfig()
            apply_overrides(
                {"KoreaPPOConfig": cfg, "SafetyConfig": safety_cfg, "RamGuardConfig": guard_cfg}, overrides, name
            )
            return SafetyWrapper(RamGuardWrapper(KoreaPPOAgent(cfg), guard_cfg), safety_cfg)
        apply_overrides({"KoreaPPOConfig": cfg, "SafetyConfig": safety_cfg}, overrides, name)
        return SafetyWrapper(KoreaPPOAgent(cfg), safety_cfg)

    return _build


KOREA_BUILDERS: Dict[str, Callable[[Dict[str, str]], Agent]] = {
    **{f"korea_{m}": _build_korea(m, safe=False) for m in KOREA_AGENT_MODELS},
    **{f"korea_{m}_rg": _build_korea(m, safe=False, ram_guard=True) for m in KOREA_AGENT_MODELS},
    **{f"safe_korea_{m}": _build_korea(m, safe=True) for m in KOREA_AGENT_MODELS},
    **{f"safe_korea_{m}_rg": _build_korea(m, safe=True, ram_guard=True) for m in KOREA_AGENT_MODELS},
}


@dataclasses.dataclass
class SelfplayDeployConfig:
    """Fields of the ``selfplay`` spec. ``model``: .npz snapshot (relative = from the repo root,
    no comma); ``guard``: ground guard 100 m / 5 s (0/1); ``latency_log``: optional JSON path
    for the act() timing summary (relative = from the repo root)."""

    model: str = ""
    guard: bool = True
    latency_log: str = ""


def _build_selfplay(overrides: Dict[str, str]) -> Agent:
    """``selfplay:model=<snapshot.npz>[,guard=0|1][,latency_log=<out.json>]``: a self-play PPO
    snapshot (selfplay/deploy.py). Imported here, not at module level, so this module keeps
    working without the selfplay package and without any torch/SB3 import."""
    from pathlib import Path

    cfg = SelfplayDeployConfig()
    apply_overrides({"SelfplayDeployConfig": cfg}, overrides, "selfplay")
    if not cfg.model:
        raise ValueError("agent 'selfplay': model=<snapshot.npz> is required")
    root = Path(__file__).resolve().parent.parent
    model = (root / cfg.model).resolve()  # an absolute cfg.model stays as it is
    if not model.is_file():
        raise FileNotFoundError(f"agent 'selfplay': model snapshot not found: {model}")
    log = str((root / cfg.latency_log).resolve()) if cfg.latency_log else None
    from selfplay.deploy import build_deploy_agent

    return build_deploy_agent(model, guard=cfg.guard, latency_log=log)


LIGHT_AGENT_BUILDERS: Dict[str, Callable[[Dict[str, str]], Agent]] = {
    "straight": no_config_builder("straight", StraightAgent),
    "bfm_v0": build_bfm_v0,
    "bfm_v1": build_bfm_v1,
    "host_p2": build_host_p2,
    **{name: _build_target(name) for name in _TARGET_PRESETS},
    **KOREA_BUILDERS,
    "selfplay": _build_selfplay,
}


def build_light_agent(spec: str) -> Agent:
    """Build a rule-based agent from a spec string (no torch/SB3 imports).
    ``spec`` may be a named preset (``NAMED_SPECS``, e.g. "V1_BASE_0929b")."""
    name, overrides = parse_agent_spec(spec)
    if name not in LIGHT_AGENT_BUILDERS:
        raise ValueError(
            f"unknown agent {name!r} (choices: {sorted(LIGHT_AGENT_BUILDERS)}; "
            f"named presets: {sorted(NAMED_SPECS)})"
        )
    return LIGHT_AGENT_BUILDERS[name](overrides)
