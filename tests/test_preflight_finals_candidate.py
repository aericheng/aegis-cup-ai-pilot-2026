"""tools/preflight.py checks 9 and 10: the finals candidate ``korea_gylee20k_rg`` (2026-11-02: RamGuardWrapper around
the Korean PPO actor, no SafetyWrapper) and its weights file, plus the three fallbacks ``FALLBACK_SAFE_KOREA_SPEC``
(safe_korea_gylee20k_rg, the 2026-11-01 candidate) / ``FALLBACK_A150_SPEC`` / ``FALLBACK_B150_SPEC`` pinned to the
verified agents.
History: M60 adopted 2026-10-16, L8 2026-10-20, B150 2026-10-21, A150 2026-10-25, safe_korea_gylee20k_rg 2026-11-01
(runs/korea-switch-2026-11-01/CHANGES.md), korea_gylee20k_rg 2026-11-02 (runs/korea-switch-2026-11-02/CHANGES.md).

Check 9 builds the match-day ``--agent-spec`` string and must FAIL for every other agent: the first fallback with its
outer SafetyWrapper, the Korean policy without RamGuard, the 46k model, any changed or extra config value, and the
previous bfm candidates (A150, B150, M60L8).
Builds real agents (no simulation, no sockets), a few seconds in total.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# the arm verified in arena (K-A) and on the Host copy (runs/korea-host-2026-11-02/spec_korea_ka.txt)
KOREA_SPEC = "korea_gylee20k_rg"
# the 2026-11-01 candidate (runs/korea-host-2026-11-01/spec_korea_rg.txt), now the first fallback; must FAIL check 9
SAFE_KOREA_SPEC = "safe_korea_gylee20k_rg"
# older candidate (2026-10-20 .. 2026-10-21); must FAIL check 9
M60L8_SPEC = (
    "V1_BASE_0929b:safe_decel_mps2=3.5,ground_pull_g=8.0,geometric_intercept=True,"
    "dynamic_horizon=True,gated_gi_v33=True,gated_gi_margin_deg=60,look_ahead_s=8"
)
# B150 as verified (runs/b150-host-player-2026-10-21/spec_b150.txt, 617 chars): safe_decel_mps2 and
# gated_gi_margin_deg appear twice, the later (searched) value wins
B150_VERIFIED_SPEC = (
    "V1_BASE_0929b:safe_decel_mps2=3.5,ground_pull_g=8.0,geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,gated_gi_margin_deg=60,look_ahead_s=8,lead_time_s=0.0,fine_track_deg=1.5,"
    "roll_kp=0.022222222222222227,roll_kd=0.05,g_target_fine_max=3.8879085288018564,g_target_max=8.5,"
    "elev_g_kp=0.6,standoff_m=192.93745579150308,max_closure_mps=200.0,station_base_throttle=0.6105783145729854,"
    "safe_decel_mps2=3.8337577456036307,merge_break_warning_s=6.110466146639952,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=1679.1697156691778,k_roll=1.5392057882698031,k_pitch=1.0,"
    "gated_gi_margin_deg=22.996989261307167"
)
# the de-duplicated B150 string (candidate 2026-10-21 .. 10-25, now the third fallback: preflight.FALLBACK_B150_SPEC)
B150_SPEC = (
    "V1_BASE_0929b:ground_pull_g=8.0,geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,look_ahead_s=8,lead_time_s=0.0,fine_track_deg=1.5,"
    "roll_kp=0.022222222222222227,roll_kd=0.05,g_target_fine_max=3.8879085288018564,g_target_max=8.5,"
    "elev_g_kp=0.6,standoff_m=192.93745579150308,max_closure_mps=200.0,station_base_throttle=0.6105783145729854,"
    "safe_decel_mps2=3.8337577456036307,merge_break_warning_s=6.110466146639952,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=1679.1697156691778,k_roll=1.5392057882698031,k_pitch=1.0,"
    "gated_gi_margin_deg=22.996989261307167"
)
# A150 as the g2-confirm batch played it (pc3_core.candidate_spec, 560 chars; runs/g2-confirm-2026-10-25): safe_decel_mps2 and
# gated_gi_margin_deg appear twice, the later (searched) value wins
A150_VERIFIED_SPEC = (
    "V1_BASE_0929b:safe_decel_mps2=3.5,ground_pull_g=8.0,geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,gated_gi_margin_deg=60,look_ahead_s=8,lead_time_s=0.0,fine_track_deg=1.5,"
    "roll_kp=0.022222222222222227,roll_kd=0.11452492143951748,g_target_fine_max=4.0,g_target_max=8.5,"
    "elev_g_kp=0.6,standoff_m=401.6805395057774,max_closure_mps=200.0,station_base_throttle=0.9000000000000001,"
    "safe_decel_mps2=6.0,merge_break_warning_s=5.017851076562811,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=2000.0,k_roll=0.8,k_pitch=1.0,"
    "gated_gi_margin_deg=20.0"
)
# the de-duplicated A150 string (candidate 2026-10-25 .. 11-01, now the second fallback: preflight.FALLBACK_A150_SPEC)
A150_SPEC = (
    "V1_BASE_0929b:ground_pull_g=8.0,geometric_intercept=True,dynamic_horizon=True,"
    "gated_gi_v33=True,look_ahead_s=8,lead_time_s=0.0,fine_track_deg=1.5,"
    "roll_kp=0.022222222222222227,roll_kd=0.11452492143951748,g_target_fine_max=4.0,g_target_max=8.5,"
    "elev_g_kp=0.6,standoff_m=401.6805395057774,max_closure_mps=200.0,station_base_throttle=0.9000000000000001,"
    "safe_decel_mps2=6.0,merge_break_warning_s=5.017851076562811,merge_break_safety_radius_m=150.0,"
    "intercept_min_dist_m=2000.0,k_roll=0.8,k_pitch=1.0,"
    "gated_gi_margin_deg=20.0"
)
# the 17 values of runs/redteam-pool-search-2026-10-20/state3_A/best.json (sha256 40eec5e4aee86f6d845cacb9fbd125528fdad6fd8389f6472f5d2b75633149e0)
# with merge_break_safety_radius_m = 150.0: the second fallback
SEARCHED_17_A150 = {
    "lead_time_s": 0.0, "fine_track_deg": 1.5, "roll_kp": 0.022222222222222227, "roll_kd": 0.11452492143951748,
    "g_target_fine_max": 4.0, "g_target_max": 8.5, "elev_g_kp": 0.6,
    "standoff_m": 401.6805395057774, "max_closure_mps": 200.0, "station_base_throttle": 0.9000000000000001,
    "safe_decel_mps2": 6.0, "merge_break_warning_s": 5.017851076562811,
    "merge_break_safety_radius_m": 150.0, "intercept_min_dist_m": 2000.0,
    "k_roll": 0.8, "k_pitch": 1.0, "gated_gi_margin_deg": 20.0,
}
# the 17 values of state3_B best.json (radius 150.0): the third fallback
SEARCHED_17_B150 = {
    "lead_time_s": 0.0, "fine_track_deg": 1.5, "roll_kp": 0.022222222222222227, "roll_kd": 0.05,
    "g_target_fine_max": 3.8879085288018564, "g_target_max": 8.5, "elev_g_kp": 0.6,
    "standoff_m": 192.93745579150308, "max_closure_mps": 200.0, "station_base_throttle": 0.6105783145729854,
    "safe_decel_mps2": 3.8337577456036307, "merge_break_warning_s": 6.110466146639952,
    "merge_break_safety_radius_m": 150.0, "intercept_min_dist_m": 1679.1697156691778,
    "k_roll": 1.5392057882698031, "k_pitch": 1.0, "gated_gi_margin_deg": 22.996989261307167,
}
# BfmV1Config flags both bfm fallbacks (A150, B150) have on / off (check 8's preset plus GI and the V3.3 gate; PREREG V3.3 section 6 item 5)
FALLBACK_FLAGS_ON = ("merge_break_v1", "merge_lag_v1", "g_loop_v3", "geometric_intercept", "dynamic_horizon", "gated_gi_v33")
FALLBACK_FLAGS_OFF = ("g_loop_v1", "g_loop_v2", "far_throttle_v1", "coarse_lead_v1", "use_rudder", "far_aim_v3")


def _load_preflight():
    spec = importlib.util.spec_from_file_location("preflight_finals_under_test", PROJECT_ROOT / "tools" / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


preflight = _load_preflight()


def run_check(spec: str):
    """Run check 9 on ``spec``; return (status, detail) of the single record it writes."""
    preflight.Results.clear()
    preflight.check_finals_candidate_spec(spec)
    assert len(preflight.Results) == 1, preflight.Results
    _name, status, detail = preflight.Results[0]
    preflight.Results.clear()
    return status, detail


def _build(spec: str):
    from arena.agent_spec import build_light_agent

    return build_light_agent(spec)


# ---- the constants ----------------------------------------------------------------------------------------
def test_candidate_constant_is_the_verified_korea_arm():
    assert preflight.FINALS_CANDIDATE_SPEC == KOREA_SPEC
    for rel in ("runs/korea-host-2026-11-02/spec_korea_ka.txt", "runs/korea-switch-2026-11-02/spec_korea_ka.txt"):
        assert (PROJECT_ROOT / rel).read_text(encoding="utf-8").strip() == KOREA_SPEC, rel


def test_fallback_constants_are_safe_korea_then_a150_then_b150():
    assert preflight.FALLBACK_SAFE_KOREA_SPEC == SAFE_KOREA_SPEC
    for rel in ("runs/korea-host-2026-11-01/spec_korea_rg.txt", "runs/korea-switch-2026-11-01/spec_korea_rg.txt"):
        assert (PROJECT_ROOT / rel).read_text(encoding="utf-8").strip() == SAFE_KOREA_SPEC, rel
    assert preflight.FALLBACK_A150_SPEC == A150_SPEC
    assert preflight.FALLBACK_B150_SPEC == B150_SPEC
    assert len({preflight.FINALS_CANDIDATE_SPEC, SAFE_KOREA_SPEC, A150_SPEC, B150_SPEC}) == 4


def test_pinned_npz_sha256_matches_test_korea_ppo_pin():
    spec = importlib.util.spec_from_file_location("test_korea_ppo_pins", PROJECT_ROOT / "tests" / "test_korea_ppo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert preflight.KOREA_CANDIDATE_MODEL == "gylee20k"
    assert preflight.KOREA_CANDIDATE_NPZ_SHA256 == mod.NPZ_SHA256["gylee20k"]


# ---- check 9 on real builds ----------------------------------------------------------------------------------
def test_check_name_names_the_candidate():
    preflight.Results.clear()
    preflight.check_finals_candidate_spec()
    assert preflight.Results[0][0] == "finals candidate spec (korea_gylee20k_rg)"
    preflight.Results.clear()


def test_candidate_passes():
    status, detail = run_check(KOREA_SPEC)
    assert status == "PASS", detail
    assert detail.startswith("RamGuardWrapper -> KoreaPPOAgent (no SafetyWrapper)") and "13 act() calls" in detail
    assert detail.endswith(f"match-day --agent-spec {KOREA_SPEC}")


def test_candidate_build_has_no_safety_wrapper():
    from arena.agents.korea_ppo import KoreaPPOAgent
    from arena.agents.ram_guard import RamGuardWrapper
    from arena.agents.safety import SafetyWrapper

    agent = _build(KOREA_SPEC)
    assert type(agent) is RamGuardWrapper and type(agent.inner) is KoreaPPOAgent
    assert not isinstance(agent, SafetyWrapper) and not isinstance(agent.inner, SafetyWrapper)


def test_default_argument_is_the_candidate():
    preflight.Results.clear()
    preflight.check_finals_candidate_spec()
    assert [r[1] for r in preflight.Results] == ["PASS"], preflight.Results
    preflight.Results.clear()


@pytest.mark.parametrize(
    "override",
    ["throttle_history_scale=unit", "origin_mode=own", "trigger_range_m=260.0", "roll_damp=0.3", "model=gylee20k"],
)
def test_overriding_a_value_with_its_default_is_the_same_agent(override):
    status, detail = run_check(f"{KOREA_SPEC}:{override}")
    assert status == "PASS", detail


SAFETY_OUTER = "outer agent is SafetyWrapper"


@pytest.mark.parametrize(
    "spec, needle",
    [
        (SAFE_KOREA_SPEC, SAFETY_OUTER),                            # the first fallback (outer SafetyWrapper)
        (SAFE_KOREA_SPEC + ":look_ahead_s=5.0", SAFETY_OUTER),
        ("safe_korea_gylee20k", SAFETY_OUTER),
        ("safe_korea_gylee46k_rg", SAFETY_OUTER),
        ("safe_korea_gylee46k", SAFETY_OUTER),
        ("korea_gylee20k", "outer agent is KoreaPPOAgent (expected RamGuardWrapper)"),  # no RamGuard
        ("korea_gylee46k", "outer agent is KoreaPPOAgent (expected RamGuardWrapper)"),
        ("korea_gylee46k_rg", "korea.model='gylee46k'"),            # the 46k model
        (A150_SPEC, "expected RamGuardWrapper"),                    # second fallback
        (A150_VERIFIED_SPEC, "expected RamGuardWrapper"),
        (B150_SPEC, "expected RamGuardWrapper"),                    # third fallback
        (M60L8_SPEC, "expected RamGuardWrapper"),
        ("V1_BASE_0929b", "expected RamGuardWrapper"),
        ("bfm_v0", "expected RamGuardWrapper"),
        ("straight", "expected RamGuardWrapper"),
    ],
)
def test_other_agents_fail(spec, needle):
    status, detail = run_check(spec)
    assert status == "FAIL", detail
    assert needle in detail


def test_first_fallback_fails_naming_the_safety_wrapper():
    status, detail = run_check(SAFE_KOREA_SPEC)
    assert status == "FAIL"
    assert detail.startswith("outer agent is SafetyWrapper (expected RamGuardWrapper") and "no SafetyWrapper" in detail


def test_46k_model_also_fails_on_the_weights_path():
    status, detail = run_check("korea_gylee46k_rg")
    assert status == "FAIL"
    assert "korea.weights.path" in detail and "gylee_46k_headon.npz" in detail


@pytest.mark.parametrize(
    "override",
    ["look_ahead_s=5.0", "look_ahead_s=8", "ground_pull_g=7.0", "floor_m=500", "g_hard=9.0", "min_speed_kt=200"],
)
def test_safety_overrides_are_not_accepted_by_the_candidate(override):
    """korea_gylee20k_rg has no SafetyConfig: any SafetyConfig field is an unknown field and the build FAILs."""
    status, detail = run_check(f"{KOREA_SPEC}:{override}")
    assert status == "FAIL"
    assert "build_light_agent" in detail and "unknown config field" in detail


@pytest.mark.parametrize(
    "override, needle",
    [
        ("throttle_history_scale=signed", "korea.throttle_history_scale"),
        ("origin_mode=first", "korea.origin_mode"),
        ("trigger_range_m=300", "ram_guard.trigger_range_m"),
        ("release_range_m=500", "ram_guard.release_range_m"),
        ("min_closure_mps=10", "ram_guard.min_closure_mps"),
        ("hold_range_m=200", "ram_guard.hold_range_m"),
        ("throttle_idle=0.1", "ram_guard.throttle_idle"),
        ("avoid_elevator=0.5", "ram_guard.avoid_elevator"),
        ("roll_damp=0.2", "ram_guard.roll_damp"),
    ],
)
def test_changed_config_value_fails(override, needle):
    status, detail = run_check(f"{KOREA_SPEC}:{override}")
    assert status == "FAIL", detail
    assert needle in detail


def test_unbuildable_spec_fails_not_raises():
    status, detail = run_check(KOREA_SPEC + ":no_such_field=1")
    assert status == "FAIL"
    assert "failed" in detail


# ---- the pure verdicts ----------------------------------------------------------------------------------------
def test_problems_empty_for_candidate():
    assert preflight.finals_candidate_problems(_build(KOREA_SPEC)) == []


def test_stub_objects_are_mismatches_not_passes():
    assert preflight.finals_candidate_problems(SimpleNamespace()) != []
    agent = _build(KOREA_SPEC)
    duck = SimpleNamespace(inner=agent.inner, cfg=agent.cfg)  # duck-typed RamGuard
    assert any("expected RamGuardWrapper" in p for p in preflight.finals_candidate_problems(duck))
    agent = _build(KOREA_SPEC)
    agent.inner = SimpleNamespace(cfg=agent.inner.cfg, weights=agent.inner.weights)
    assert any("expected KoreaPPOAgent" in p for p in preflight.finals_candidate_problems(agent))


def test_a_safety_wrapper_anywhere_in_the_chain_fails():
    from arena.agents.ram_guard import RamGuardWrapper
    from arena.agents.safety import SafetyWrapper

    agent = _build(KOREA_SPEC)
    outer = preflight.finals_candidate_problems(SafetyWrapper(agent))
    assert len(outer) == 1 and outer[0].startswith(SAFETY_OUTER)
    inner = preflight.finals_candidate_problems(RamGuardWrapper(SafetyWrapper(agent.inner), agent.cfg))
    assert len(inner) == 1 and inner[0].startswith("RamGuardWrapper.inner is SafetyWrapper")


def test_missing_config_object_is_reported():
    agent = _build(KOREA_SPEC)
    agent.cfg = SimpleNamespace()
    agent.inner.cfg = None
    problems = preflight.finals_candidate_problems(agent)
    assert any(p.startswith("ram_guard.trigger_range_m=None") for p in problems)
    assert any(p.startswith("korea.model=None") for p in problems)
    assert not any(p.startswith("safety.") for p in problems)


def test_wrong_weights_object_is_reported():
    from arena.agents.korea_weights import KOREA_MODELS

    agent = _build(KOREA_SPEC)
    agent.inner.weights = SimpleNamespace(path=KOREA_MODELS["gylee46k"])
    assert any("korea.weights.path" in p for p in preflight.finals_candidate_problems(agent))
    agent.inner.weights = None
    assert any("korea.weights.path=None" in p for p in preflight.finals_candidate_problems(agent))


def test_int_float_confusion_is_rejected():
    agent = _build(KOREA_SPEC)
    agent.cfg.trigger_range_m = 260  # equals the default 260.0, but is not the float the candidate has
    assert any("ram_guard.trigger_range_m" in p for p in preflight.finals_candidate_problems(agent))


def test_act_smoke_passes_and_reaches_the_third_decision():
    agent = _build(KOREA_SPEC)
    problems, last = preflight.finals_candidate_act_problems(agent)
    assert problems == [] and len(last) == 4
    assert agent.inner.n_decisions == 3 and agent.inner.tick == 13


def test_act_smoke_obs_changes_every_tick():
    obs = [preflight._korea_smoke_obs(i) for i in range(preflight._KOREA_SMOKE_TICKS)]
    assert all(not np.array_equal(a, b) for a, b in zip(obs, obs[1:]))


@pytest.mark.parametrize(
    "bad, needle",
    [
        ([0.0, 0.0, 0.0, 1.5], "throttle [0,1]"),
        ([0.0, 0.0, 0.0, -0.1], "throttle [0,1]"),
        ([1.2, 0.0, 0.0, 0.5], "throttle [0,1]"),
        ([float("nan"), 0.0, 0.0, 0.5], "4 finite values"),
        ([0.0, 0.0, 0.5], "4 finite values"),
    ],
)
def test_act_smoke_rejects_bad_actions(bad, needle):
    agent = _build(KOREA_SPEC)
    agent.inner.act = lambda obs: np.array(bad)
    agent.act = lambda obs: np.array(bad)
    problems, _last = preflight.finals_candidate_act_problems(agent)
    assert any(needle in p for p in problems), problems


def test_act_smoke_rejects_a_policy_that_never_decides():
    agent = _build(KOREA_SPEC)
    agent.inner.act = lambda obs: np.array([0.0, 0.0, 0.0, 0.5])
    problems, _last = preflight.finals_candidate_act_problems(agent)
    assert any("n_decisions=0" in p for p in problems), problems


def test_act_smoke_reports_exceptions():
    agent = _build(KOREA_SPEC)

    def boom(obs):
        raise FloatingPointError("x")

    agent.inner.act = boom
    problems, last = preflight.finals_candidate_act_problems(agent)
    assert last == [] and any("raised" in p for p in problems)


# ---- check 10 ------------------------------------------------------------------------------------------------------
def _real_npz():
    from arena.agents.korea_weights import KOREA_MODELS

    path = KOREA_MODELS["gylee20k"]
    return path, path.parent / "SHA256SUMS"


def test_weights_problems_empty_for_the_real_file():
    path, sums = _real_npz()
    assert preflight.korea_weights_problems(path, sums) == []


def test_weights_missing_file_fails(tmp_path):
    _path, sums = _real_npz()
    problems = preflight.korea_weights_problems(tmp_path / "gylee_20k.npz", sums)
    assert problems and "missing" in problems[0]


def test_weights_tampered_file_fails(tmp_path):
    path, sums = _real_npz()
    bad = tmp_path / path.name
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    bad.write_bytes(bytes(data))
    problems = preflight.korea_weights_problems(bad, sums)
    assert any("!= SHA256SUMS" in p for p in problems)
    assert any("!= pinned" in p for p in problems)


def test_weights_sums_without_entry_or_wrong_digest_fails(tmp_path):
    path, _sums = _real_npz()
    copy = tmp_path / path.name
    shutil.copyfile(path, copy)
    no_entry = tmp_path / "SHA256SUMS_none"
    no_entry.write_text(f"{'0' * 64} *other.npz\n", encoding="utf-8")
    assert any("has no line" in p for p in preflight.korea_weights_problems(copy, no_entry))
    wrong = tmp_path / "SHA256SUMS_wrong"
    wrong.write_text(f"{'0' * 64} *{path.name}\n", encoding="utf-8")
    problems = preflight.korea_weights_problems(copy, wrong)
    assert any("!= SHA256SUMS" in p for p in problems) and not any("pinned" in p for p in problems)


def test_weights_pin_mismatch_fails():
    path, sums = _real_npz()
    problems = preflight.korea_weights_problems(path, sums, pinned_sha256="0" * 64)
    assert problems and all("!= pinned" in p for p in problems)


def test_weights_unloadable_file_fails(tmp_path):
    path, _sums = _real_npz()
    junk = tmp_path / path.name
    junk.write_bytes(b"not an npz")
    import hashlib

    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{hashlib.sha256(b'not an npz').hexdigest()} *{path.name}\n", encoding="utf-8")
    problems = preflight.korea_weights_problems(junk, sums, pinned_sha256=hashlib.sha256(b"not an npz").hexdigest())
    assert len(problems) == 1 and "KoreaPolicyWeights load failed" in problems[0]


def test_check_korea_weights_passes_and_prints_cold_start_seconds():
    preflight.Results.clear()
    preflight.check_korea_weights()
    assert len(preflight.Results) == 1, preflight.Results
    name, status, detail = preflight.Results[0]
    preflight.Results.clear()
    assert name == "Korean weights gylee_20k.npz"
    assert status == "PASS", detail
    assert re.search(r"import arena\.agent_spec \d+\.\d\d s \+ build korea_gylee20k_rg \d+\.\d\d s", detail), detail


# ---- the fallbacks stay the verified agents --------------------------------------------------------------------
def test_first_fallback_is_the_2026_11_01_candidate():
    """safe_korea_gylee20k_rg = SafetyWrapper(RamGuardWrapper(KoreaPPOAgent(gylee_20k.npz))), every config at its
    default, and its RamGuard + Korean layers are exactly the candidate's."""
    from arena.agents.korea_ppo import KoreaPPOAgent
    from arena.agents.korea_weights import KOREA_MODELS
    from arena.agents.ram_guard import RamGuardConfig, RamGuardWrapper
    from arena.agents.safety import SafetyConfig, SafetyWrapper

    fb = _build(preflight.FALLBACK_SAFE_KOREA_SPEC)
    assert type(fb) is SafetyWrapper and type(fb.inner) is RamGuardWrapper and type(fb.inner.inner) is KoreaPPOAgent
    assert fb.cfg == SafetyConfig() and fb.inner.cfg == RamGuardConfig()
    assert Path(fb.inner.inner.weights.path).resolve() == KOREA_MODELS["gylee20k"].resolve()
    cand = _build(preflight.FINALS_CANDIDATE_SPEC)
    assert fb.inner.cfg == cand.cfg and fb.inner.inner.cfg == cand.inner.cfg
    assert preflight.finals_candidate_problems(fb.inner) == []


def _cfg_dicts(spec):
    agent = _build(spec)
    return (
        {f.name: getattr(agent._core.cfg, f.name) for f in dataclasses.fields(agent._core.cfg)},
        {f.name: getattr(agent._wrapper.cfg, f.name) for f in dataclasses.fields(agent._wrapper.cfg)},
    )


@pytest.mark.parametrize(
    "dedup, verified, searched",
    [(A150_SPEC, A150_VERIFIED_SPEC, SEARCHED_17_A150), (B150_SPEC, B150_VERIFIED_SPEC, SEARCHED_17_B150)],
    ids=["A150", "B150"],
)
def test_fallback_spec_is_the_verified_agent(dedup, verified, searched):
    """The fallback launchers carry the de-duplicated string: same agent as the string that was verified,
    all 17 values exact floats, the flags on/off, look_ahead_s 8 and ground_pull_g 8."""
    core_a, wrap_a = _cfg_dicts(dedup)
    core_b, wrap_b = _cfg_dicts(verified)
    for a, b in ((core_a, core_b), (wrap_a, wrap_b)):
        assert a.keys() == b.keys()
        for k in a:
            assert a[k] == b[k] and type(a[k]) is type(b[k]), k
    for k, v in searched.items():
        assert core_a[k] == v and type(core_a[k]) is float, k
    for k in FALLBACK_FLAGS_ON:
        assert core_a[k] is True, k
    for k in FALLBACK_FLAGS_OFF:
        assert core_a[k] is False, k
    assert wrap_a["look_ahead_s"] == 8.0 and type(wrap_a["look_ahead_s"]) is float
    assert wrap_a["ground_pull_g"] == 8.0


@pytest.mark.parametrize("dedup, verified", [(A150_SPEC, A150_VERIFIED_SPEC), (B150_SPEC, B150_VERIFIED_SPEC)], ids=["A150", "B150"])
def test_fallback_spec_only_drops_first_occurrence_of_two_keys(dedup, verified):
    kept = verified.replace("V1_BASE_0929b:safe_decel_mps2=3.5,", "V1_BASE_0929b:", 1).replace(",gated_gi_margin_deg=60", "", 1)
    assert kept == dedup


def test_a150_and_b150_differ_in_exactly_the_searched_values():
    core_a, _ = _cfg_dicts(preflight.FALLBACK_A150_SPEC)
    core_b, _ = _cfg_dicts(preflight.FALLBACK_B150_SPEC)
    diff = {k for k in core_a if core_a[k] != core_b[k]}
    assert diff == {k for k in SEARCHED_17_A150 if SEARCHED_17_A150[k] != SEARCHED_17_B150[k]}
    assert core_a["merge_break_safety_radius_m"] == core_b["merge_break_safety_radius_m"] == 150.0


# ---- wiring ---------------------------------------------------------------------------------------------------
def test_main_runs_checks_8_9_10_in_order():
    src = inspect.getsource(preflight.main)
    calls = re.findall(r"^\s+(check_\w+)\(\)", src, flags=re.M)
    assert len(calls) == 10, calls
    assert calls[-3:] == ["check_v1_base_0929b_preset", "check_finals_candidate_spec", "check_korea_weights"]


def test_check_8_tables_are_untouched():
    assert preflight._V1_BASE_0929B_EXPECT_OFF == ("g_loop_v1", "g_loop_v2", "far_throttle_v1", "coarse_lead_v1", "use_rudder")
    assert "geometric_intercept" not in preflight._V1_BASE_0929B_EXPECT
    preflight.Results.clear()
    preflight.check_v1_base_0929b_preset()
    assert [r[1] for r in preflight.Results] == ["PASS"]
    preflight.Results.clear()
