"""official_sac_1008 / safe_official_sac_1008: the 2026-10-08 package's official
SAC, loaded with that package's own player1_Loadmodel.py (arena/agents/official_sac_1008.py)."""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from arena.agents.base import InitInfo
from arena.agents.official_sac_1008 import OfficialSAC1008Agent
from arena.agents.safety import SafetyWrapper
from arena.agents.straight import StraightAgent
from arena.cli import build_agent
from arena.config import ArenaConfig
from arena.match import run_round
from arena.paths import (
    AIRCOMBAT_DIR,
    OFFICIAL_1008_MODEL_PATH,
    OFFICIAL_MODEL_PATH,
    PLAYER1_1008_LOADMODEL_PATH,
    PLAYER1_LOADMODEL_PATH,
    PROJECT_ROOT,
)

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import compare_agents  # noqa: E402

MODEL_1008_SHA256 = "d0a16a51de6deeffddb37e6d852f823cc3ef911991f5d572add671fece3e2b88"
PLAYER1_1008_SHA256 = "f3b360d61368d166bcc2da1e1d5e06fad1c0adce8b45c660b1e52fd606f3ff9e"
OFFICIAL_ZIP_1008 = PROJECT_ROOT / "official" / "package-2026-10-08" / "ai-pilot-materials-2026-10-08.zip"

ROUND_SECONDS = 6.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Recorder:
    """Wraps an agent and records every (obs, action) pair it sees."""

    def __init__(self, inner):
        self.inner = inner
        self.obs = []
        self.actions = []

    def reset(self, side, init):
        self.inner.reset(side, init)

    def act(self, obs):
        out = self.inner.act(obs)
        self.obs.append(np.array(obs, dtype=np.float64))
        self.actions.append(np.array(out, dtype=np.float64))
        return out


def _record_round(seed: int = 0):
    cfg = ArenaConfig(round_seconds=ROUND_SECONDS)
    rec = _Recorder(OfficialSAC1008Agent())
    result = run_round(cfg, rec, StraightAgent(), seed=seed)
    return rec, result


def test_weights_are_the_1008_package_file_and_differ_from_old():
    assert OFFICIAL_1008_MODEL_PATH != OFFICIAL_MODEL_PATH
    assert _sha256(OFFICIAL_1008_MODEL_PATH) == MODEL_1008_SHA256
    assert _sha256(OFFICIAL_1008_MODEL_PATH) != _sha256(OFFICIAL_MODEL_PATH)


def test_weights_and_loadmodel_match_the_official_zip():
    outer = zipfile.ZipFile(OFFICIAL_ZIP_1008)
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    by_suffix = {}
    for name in inner.namelist():
        for suffix in ("model/jsbsim_sac_140800000_steps.zip", "/player1_Loadmodel.py"):
            if name.endswith(suffix):
                by_suffix[suffix] = hashlib.sha256(inner.read(name)).hexdigest()
    assert by_suffix["model/jsbsim_sac_140800000_steps.zip"] == _sha256(OFFICIAL_1008_MODEL_PATH)
    assert by_suffix["/player1_Loadmodel.py"] == _sha256(PLAYER1_1008_LOADMODEL_PATH) == PLAYER1_1008_SHA256


def test_old_and_new_loadmodel_differ_only_in_model_path():
    old = PLAYER1_LOADMODEL_PATH.read_text(encoding="utf-8").splitlines()
    new = PLAYER1_1008_LOADMODEL_PATH.read_text(encoding="utf-8").splitlines()
    assert len(old) == len(new)
    diff = [(o, n) for o, n in zip(old, new) if o != n]
    assert len(diff) == 1
    assert diff[0][0].startswith("MODEL_PATH") and diff[0][1].startswith("MODEL_PATH")
    assert "140800000" in diff[0][1] and "314400000" in diff[0][0]


def test_agent_uses_the_1008_package_module_not_the_old_one():
    agent = OfficialSAC1008Agent()
    assert Path(agent._player1.__file__) == PLAYER1_1008_LOADMODEL_PATH
    from arena.agents import official_sac

    assert agent._player1 is not official_sac._player1
    assert AIRCOMBAT_DIR not in Path(agent._player1.__file__).parents


def test_cli_and_compare_agents_build_both_names():
    assert isinstance(build_agent("official_sac_1008"), OfficialSAC1008Agent)
    safe = build_agent("safe_official_sac_1008")
    assert isinstance(safe, SafetyWrapper) and isinstance(safe.inner, OfficialSAC1008Agent)
    assert isinstance(compare_agents.build_agent("official_sac_1008"), OfficialSAC1008Agent)
    safe2 = compare_agents.build_agent("safe_official_sac_1008")
    assert isinstance(safe2, SafetyWrapper) and isinstance(safe2.inner, OfficialSAC1008Agent)


def test_act_output_shape_and_range():
    rec, result = _record_round()
    assert len(rec.actions) > 100
    acts = np.stack(rec.actions)
    assert acts.shape[1] == 4
    assert np.all(np.isfinite(acts))
    assert acts[:, :3].min() >= -1.0 and acts[:, :3].max() <= 1.0
    assert acts[:, 3].min() >= 0.0 and acts[:, 3].max() <= 1.0
    assert result.reason is not None


def test_two_instances_do_not_interfere():
    rec, _ = _record_round()
    obs = rec.obs[:200]
    init = InitInfo(lat_deg=0.0, lon_deg=0.0, alt_ft=0.0, psi_deg=0.0, speed_kts=0.0, sim_hz=60)

    solo = OfficialSAC1008Agent()
    solo.reset(0, init)
    solo_actions = [solo.act(o) for o in obs]

    x, y = OfficialSAC1008Agent(), OfficialSAC1008Agent()
    x.reset(0, init)
    y.reset(1, init)
    interleaved = []
    for i, o in enumerate(obs):
        interleaved.append(x.act(o))
        y.act(obs[(i * 7 + 3) % len(obs)])  # a different observation stream on y

    for i, (a, b) in enumerate(zip(solo_actions, interleaved)):
        assert np.array_equal(a, b), f"tick {i}: {a} != {b}"


def test_same_round_replayed_twice_is_identical_per_tick():
    rec1, res1 = _record_round(seed=3)
    rec2, res2 = _record_round(seed=3)
    assert len(rec1.actions) == len(rec2.actions)
    for i, (a, b) in enumerate(zip(rec1.actions, rec2.actions)):
        assert np.array_equal(a, b), f"tick {i}"
    for i, (a, b) in enumerate(zip(rec1.obs, rec2.obs)):
        assert np.array_equal(a, b, equal_nan=True), f"obs tick {i}"
    assert (res1.reason, res1.winner, res1.round_time_s) == (res2.reason, res2.winner, res2.round_time_s)
