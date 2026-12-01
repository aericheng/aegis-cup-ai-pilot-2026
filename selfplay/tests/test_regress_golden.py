"""Bit-exact regression against the frozen pre-P0-a golden (selfplay/tests/golden_pre_p0a.json).

The golden was recorded on 2026-11-11 with the code as it was BEFORE any P0-a change
(source hashes in the JSON's ``_meta``; a copy of the JSON is in
selfplay/out/sp-v6-p0/backup/golden_pre_p0a.json). It pins, for fixed seeds, every obs / reward /
terminated / truncated byte and every episode outcome of short rollouts through each
random-number consumption path of selfplay/ (see selfplay/regress.py for the scenarios), plus
NumpyPolicy, the action decoding, PolicyAgent / GuardedAgent and a 1,024-step train.py run.

DO NOT RE-RECORD THE GOLDEN TO MAKE THIS TEST PASS. A failing scenario means the behaviour with
every new switch OFF changed -- fix the code, or report first and let the owner decide.
Re-recording (``regress.py --write``) is allowed only after a written report of what changed and why.

The training scenario (l_train_short, ~10 s) can be skipped with REGRESS_SKIP_TRAIN=1.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from selfplay import regress

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_pre_p0a.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["scenarios"]


def test_golden_covers_exactly_the_registered_scenarios():
    assert sorted(GOLDEN) == sorted(regress.SCENARIOS)


def _params():
    for name in GOLDEN:
        marks = []
        if name == "l_train_short" and os.environ.get("REGRESS_SKIP_TRAIN") == "1":
            marks.append(pytest.mark.skip(reason="REGRESS_SKIP_TRAIN=1"))
        yield pytest.param(name, id=name, marks=marks)


@pytest.mark.parametrize("name", list(_params()))
def test_scenario_matches_golden(name):
    got = regress.compute_golden([name])[name]
    want = GOLDEN[name]
    assert got["sha256"] == want["sha256"], (
        f"{name}: fingerprint changed; differing summary fields: "
        f"{sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))}")
    assert got == want
