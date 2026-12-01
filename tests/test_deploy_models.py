"""models/deploy/: the tracked RL checkpoints behind the named specs rl_v1/rl_v2/rl_v3.

The checkpoints are part of the repository (models/deploy/README.md), so any
checkout must hold them byte-for-byte: every file listed in
``models/deploy/SHA256SUMS`` is hashed and compared, and every RL named spec
(arena/agent_spec.py ``NAMED_SPECS``) must load one of the listed files.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict

import pytest

from arena.agent_spec import NAMED_SPECS, parse_agent_spec

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEPLOY_DIR = _PROJECT_ROOT / "models" / "deploy"


def _listed_sums() -> Dict[str, str]:
    """``sha256sum`` binary-mode lines: ``<hex digest> *<file name>``."""
    sums: Dict[str, str] = {}
    for line in (_DEPLOY_DIR / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split(" *", 1)
        sums[name] = digest
    return sums


if not (_DEPLOY_DIR / "SHA256SUMS").is_file():
    pytest.skip("models/deploy/ (RL checkpoints) is not distributed with this repository",
                allow_module_level=True)

_SUMS = _listed_sums()
_RL_SPEC_NAMES = sorted(name for name, spec in NAMED_SPECS.items() if "rl_model=" in spec)


def test_sha256sums_lists_the_three_checkpoints():
    assert {"rl_v1.zip", "rl_v2.zip", "rl_v3.zip"} <= set(_SUMS)


@pytest.mark.parametrize("name", sorted(_SUMS))
def test_listed_file_matches_its_sha256(name):
    assert hashlib.sha256((_DEPLOY_DIR / name).read_bytes()).hexdigest() == _SUMS[name]


def test_the_three_rl_named_specs_are_registered():
    assert {"rl_v1", "rl_v2", "rl_v3"} <= set(_RL_SPEC_NAMES)


@pytest.mark.parametrize("name", _RL_SPEC_NAMES)
def test_rl_named_spec_loads_a_listed_checkpoint(name):
    _, overrides = parse_agent_spec(name)
    model = Path(overrides["rl_model"])
    assert not model.is_absolute()  # resolved against the project root, like every spec path
    assert (_PROJECT_ROOT / model).parent == _DEPLOY_DIR
    assert model.name in _SUMS
