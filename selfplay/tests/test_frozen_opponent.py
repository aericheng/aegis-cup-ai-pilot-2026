"""sp-v6 arm A': the ``frozen`` key of OpponentMix + EnvConfig.frozen_path (one fixed external snapshot as opponent).

Like ``ace`` (test_ace_register.py) the switch must be invisible while it is off: same sampling list, same JSON
(config.json and the regress.py env fingerprint), same RNG consumption, so every earlier run replays bit for bit.
"""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from selfplay.config import EnvConfig, OpponentMix, env_config_from_dict, to_jsonable

OLD_KINDS = ["selfplay", "straight", "a150", "dive_low", "korea"]
ROOT = Path(__file__).resolve().parents[2]
FROZEN_NPZ = ROOT / "selfplay" / "out" / "sp-v4" / "pool" / "snap_000010000000.npz"
needs_npz = pytest.mark.skipif(not FROZEN_NPZ.is_file(), reason="sp-v4 10M snapshot not on disk")


# ------------------------------------------------------------------ config
def test_default_is_the_old_mix_and_json():
    mix = OpponentMix()
    assert mix.frozen == 0.0 and EnvConfig().frozen_path == ""
    assert list(mix.weights()) == OLD_KINDS
    names = [f.name for f in dataclasses.fields(OpponentMix)]
    assert names[-1] == "frozen" and names[-2] == "ace"  # appended after ace
    d = to_jsonable(EnvConfig())
    assert "frozen_path" not in d and "frozen" not in d["opponents"] and "ace" not in d["opponents"]
    assert list(d["opponents"]) == ["selfplay", "straight", "a150", "dive_low", "korea", "latest_frac", "pfsp_power",
                                    "snapshot_stochastic"]
    # explicit defaults are the defaults too
    cfg = EnvConfig(opponents=OpponentMix.parse("frozen=0"), frozen_path="")
    assert to_jsonable(cfg) == d


def test_old_config_json_loads():
    d = to_jsonable(EnvConfig())
    old = json.loads(json.dumps(d))  # has neither frozen nor frozen_path, as every pre-A' config.json
    back = env_config_from_dict(old)
    assert back.frozen_path == "" and back.opponents.frozen == 0.0
    assert back.opponents == OpponentMix() and to_jsonable(back) == d


def test_switched_on_is_recorded_and_round_trips():
    mix = OpponentMix.parse("selfplay=0.4,frozen=0.1,a150=0.2,dive_low=0.15,straight=0.15,latest_frac=0.5,pfsp_power=2.0")
    assert mix.frozen == 0.1
    w = mix.weights()
    assert list(w) == OLD_KINDS + ["frozen"]
    assert w["frozen"] == pytest.approx(0.1) and sum(w.values()) == pytest.approx(1.0)
    # with ace as well: ace first, frozen last
    w2 = OpponentMix.parse("ace=0.1,frozen=0.1").weights()
    assert list(w2) == OLD_KINDS + ["ace", "frozen"]
    assert list(OpponentMix(frozen=-1.0).weights()) == OLD_KINDS  # negative = off

    path = "selfplay/out/sp-v4/pool/snap_000010000000.npz"
    cfg = EnvConfig(opponents=mix, frozen_path=path)
    d = to_jsonable(cfg)
    assert d["opponents"]["frozen"] == 0.1 and d["frozen_path"] == path
    back = env_config_from_dict(json.loads(json.dumps(d)))
    assert back.opponents == mix and back.frozen_path == path and to_jsonable(back) == d


# --------------------------------------------------------------------- env
def _frozen_cfg(frozen_share="frozen=1", **kw):
    mix = OpponentMix.parse(f"selfplay=0,a150=0,dive_low=0,straight=0,{frozen_share}")
    return EnvConfig(opponents=mix, frozen_path=str(FROZEN_NPZ), **kw)


def test_default_draws_are_unchanged_when_frozen_is_off():
    """Same RNG, same sequence as the old five-key list (the ``ace`` test's check, now with frozen written out as 0)."""
    from selfplay.env import SelfPlayEnv

    mix = OpponentMix.parse("selfplay=0,a150=0.4,dive_low=0.4,straight=0.2,frozen=0")
    env = SelfPlayEnv(EnvConfig(opponents=mix), seed=5)
    got = [env._sample_opponent()[0] for _ in range(30)]
    env.close()
    rng = np.random.default_rng(5)
    p = [0.0, 0.2, 0.4, 0.4, 0.0]
    want = []
    for _ in range(30):
        want.append(OLD_KINDS[int(rng.choice(5, p=p))])
        rng.integers(2**31)  # the scripted opponent's seed
    assert got == want


@needs_npz
def test_env_samples_frozen_with_its_own_label():
    from selfplay.env import SelfPlayEnv
    from selfplay.policy import NumpyPolicy
    from selfplay.train import opp_group

    mix = OpponentMix.parse("selfplay=0,a150=0.45,dive_low=0.45,straight=0,frozen=0.1")
    env = SelfPlayEnv(EnvConfig(opponents=mix, frozen_path=str(FROZEN_NPZ)), seed=3)
    draws = [env._sample_opponent() for _ in range(400)]
    env.close()
    labels = [k for k, _ in draws]
    n = sum(k.startswith("frozen:") for k in labels)
    assert 15 <= n <= 70  # 10 % of 400
    assert set(k for k in labels if k.startswith("frozen:")) == {"frozen:snap_000010000000"}
    assert not any(k.startswith("snap:") for k in labels)  # never mistaken for this run's own snapshots
    assert set(labels) <= {"frozen:snap_000010000000", "a150", "dive_low"}
    assert all(isinstance(o, NumpyPolicy) for k, o in draws if k.startswith("frozen:"))
    # train.py: only "snap:" rows feed the PFSP win table and the "selfplay" TensorBoard group
    assert opp_group("frozen:snap_000010000000") == "frozen:snap_000010000000"
    assert opp_group("snap:snap_000010000000") == "selfplay"


@needs_npz
def test_frozen_opponent_plays_argmax_inside_the_guard(monkeypatch):
    from selfplay import env as env_mod
    from selfplay.env import SelfPlayEnv

    # snapshot_stochastic=True (the default) must NOT make the frozen opponent sample
    cfg = _frozen_cfg(guard=True, throttle_levels=3, round_seconds=30.0)
    assert cfg.opponents.snapshot_stochastic is True
    env = SelfPlayEnv(cfg, seed=7)
    guard_sides = []
    real_guard = env_mod.guard_command

    def spy_guard(obs, gcfg):
        guard_sides.append(len(guard_sides))
        return real_guard(obs, gcfg)

    monkeypatch.setattr(env_mod, "guard_command", spy_guard)
    obs, info = env.reset(seed=7, options={"learner_side": "a"})
    assert info["opponent"] == "frozen:snap_000010000000"
    pol = env.opp_policy
    assert pol is not None and env.opp_agent is None
    assert pol.nvec == [21, 21, 21, 21] and pol.throttle_levels is None  # classic 21-bin throttle axis
    calls = []
    real_act = pol.act

    def spy_act(o, deterministic=True, rng=None):
        bins = real_act(o, deterministic, rng)
        calls.append((deterministic, np.array(bins)))
        return bins

    monkeypatch.setattr(pol, "act", spy_act)
    state0 = env._rng.bit_generator.state
    act = np.array([10, 10, 10, 1])
    n_steps = 15
    for _ in range(n_steps):
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break
    assert len(calls) >= 5
    assert all(det is True for det, _ in calls)
    for _, bins in calls:
        assert bins.shape == (4,) and (bins >= 0).all() and (bins <= 20).all()
    # argmax draws no random numbers at all from the env's generator
    assert env._rng.bit_generator.state == state0
    # same observation twice -> same action
    o = env._obs(env.E) if not env._done else obs
    a1, a2 = real_act(o, True, None), real_act(o, True, None)
    assert np.array_equal(a1, a2)
    # the guard ran for BOTH seats on every tick: 6 ticks per step, learner + opponent
    assert len(guard_sides) == 2 * 6 * len(calls)
    env.close()


@needs_npz
def test_guard_wraps_the_frozen_opponent_like_any_snapshot(monkeypatch):
    """With cfg.guard an override of guard_command is applied to the opponent seat and counted in guard_ticks[E]."""
    import selfplay.env as env_mod
    from selfplay.actions import semantic_to_surfaces
    from selfplay.env import SelfPlayEnv

    env = SelfPlayEnv(_frozen_cfg(guard=True, throttle_levels=3, round_seconds=30.0), seed=1)
    assert env._guard is not None
    env.reset(seed=1, options={"learner_side": "a"})
    assert env.guard_ticks == {"a": 0, "b": 0}
    seen = []
    neutral = semantic_to_surfaces(0.0, 0.0, 0.0, 0.5)
    monkeypatch.setattr(env_mod, "guard_command", lambda obs, gcfg: (seen.append(1), neutral)[1])
    env.step(np.array([10, 10, 10, 1]))
    assert len(seen) == 12 and env.guard_ticks == {"a": 6, "b": 6}  # 6 ticks, both seats overridden
    env.close()


# ------------------------------------------------------------------- train
def test_train_refuses_bad_frozen_combinations(tmp_path):
    from selfplay import train

    ok = tmp_path / "x.npz"
    ok.write_bytes(b"")
    mix = "selfplay=0.5,frozen=0.1"

    # 1. frozen > 0 but no path
    with pytest.raises(SystemExit, match="needs --frozen-path"):
        train.check_new_run_args(train.parse_args(["--opp-mix", mix]))
    # 2. path does not exist
    with pytest.raises(SystemExit, match="not a file"):
        train.check_new_run_args(train.parse_args(["--opp-mix", mix, "--frozen-path", str(tmp_path / "nope.npz")]))
    # 3. path given but frozen == 0 (also when the key is absent)
    with pytest.raises(SystemExit, match="never be played"):
        train.check_new_run_args(train.parse_args(["--opp-mix", "selfplay=0.5", "--frozen-path", str(ok)]))
    with pytest.raises(SystemExit, match="never be played"):
        train.check_new_run_args(train.parse_args(["--opp-mix", "frozen=0", "--frozen-path", str(ok)]))
    # 4. --resume with another path than the run's
    cfg = EnvConfig(opponents=OpponentMix.parse(mix), frozen_path=str(ok))
    with pytest.raises(SystemExit, match="fixed for the life of a run"):
        train.check_resume_compat(train.parse_args(["--frozen-path", str(tmp_path / "other.npz")]), cfg)
    # ... and the run's own path vanished / the run has none but frozen > 0
    with pytest.raises(SystemExit, match="not a file"):
        train.check_frozen(0.1, str(tmp_path / "gone.npz"), "--resume: ")
    with pytest.raises(SystemExit, match="--resume"):
        train.check_resume_compat(train.parse_args(["--frozen-path", str(ok)]), EnvConfig())

    # the legal cases pass
    train.check_new_run_args(train.parse_args(["--opp-mix", mix, "--frozen-path", str(ok)]))
    train.check_new_run_args(train.parse_args(["--opp-mix", "selfplay=0.5"]))
    train.check_new_run_args(train.parse_args([]))
    train.check_resume_compat(train.parse_args([]), cfg)
    train.check_resume_compat(train.parse_args(["--frozen-path", str(ok)]), cfg)
