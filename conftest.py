"""Test configuration shared by ``tests/``, ``selfplay/tests/`` and ``selfplay/gpu/tests/``.

This repository is the public subset of a larger private working tree. Some tests were written
against files that are deliberately not distributed here (recorded runs under ``runs/``, the
match-day launchers, the organiser's packages, third-party model weights and adapters, the
self-play outputs under ``selfplay/out/``). Two mechanisms turn "that file is not here" into a
skip with the reason; everything else still fails:

* ``_NEEDS_FILE`` / ``_NEEDS_GIT``: explicit node-id prefixes, skipped at collection time when the
  named file (or a ``.git`` directory) is absent.
* a run-time check on the exception itself (``excinfo.exconly()``, never the test source or the
  rest of the traceback): only a missing-file kind of exception (``FileNotFoundError``,
  ``ImportError``, ``RuntimeError`` raised by this repository about an undistributed model,
  ``AssertionError`` / ``pytest.fail`` whose message names a missing undistributed path) whose
  message names an undistributed path or module is skipped.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
_SEP = r"[\\/]+"
_MISSING = re.compile(
    "|".join(
        [
            # an absolute path inside this checkout, below something that is not distributed
            re.escape(ROOT.name) + _SEP + r"(?:runs|launch|official|pkg1008|selfplay" + _SEP + r"out|models" + _SEP
            + r"(?:deploy|opponents)|docs" + _SEP + r"(?:finals-day-sop|static-ip-sop|laptop-setup)|tests" + _SEP
            + r"test_korea)",
            # the same, as a relative path (FileNotFoundError from a relative open)
            r"models" + _SEP + r"(?:deploy|opponents)" + _SEP,
            r"selfplay/out/\S+ not found above",
            # third-party adapters and weights
            r"No module named 'arena\.agents\.(?:korea_\w+|third_party_sac_\w+)'",
            r"needs a third-party model that is not distributed",
        ]
    )
)
# the exception kinds a missing file produces in this suite (counted over the 339 affected tests):
# pytest.fail.Exception (evidence manifest missing), AssertionError (missing committed evidence,
# tracked anchor missing, checkpoint missing, the same RuntimeError quoted in an assert message),
# FileNotFoundError, ModuleNotFoundError
# Known limit: the check is on the exception message only. A new test that fails for another reason
# but names one of these paths in its own message would also be reported as skipped.
_MISSING_KINDS = (FileNotFoundError, ImportError, RuntimeError, AssertionError, pytest.fail.Exception)

# tests that drive a tool kept under runs/ (it is not distributed): (node id prefix, file that must exist)
_NEEDS_FILE = [
    ("tests/test_batch_d_ceiling.py::test_compare_", "runs/batch-d-ceiling-2026-10-12-windows/compare_rerun.py"),
    ("tests/test_batch_d_qsched.py::test_compare_", "runs/batch-d-envelope-overg-2026-10-10-windows/compare_pull.py"),
    ("tests/test_export_relative_motion_shadow.py::test_real_rl_v1_named_spec_exports_sidecar",
     "models/deploy/rl_v1.zip"),
    # these compare launch/ (the match-day launchers, not distributed) with a fresh build
    ("tests/test_launchers.py::test_launch_dir_has_exactly_the_expected_files", "launch/p1.cmd"),
    ("tests/test_launchers.py::test_checked_in_launchers_equal_a_fresh_build", "launch/p1.cmd"),
    ("tests/test_launchers.py::test_rerunning_the_script_leaves_bytes_unchanged", "launch/p1.cmd"),
]
# tests that record ``git rev-parse HEAD`` in a run manifest: they need a git checkout
_NEEDS_GIT = (
    "tests/test_measurement_tools.py::test_t7_energy_run_manifest_is_complete",
    "tests/test_measurement_tools.py::test_t7_ceiling_run_manifest_is_complete",
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        nid = item.nodeid.replace("\\", "/")
        for prefix, rel in _NEEDS_FILE:
            if nid.startswith(prefix) and not (ROOT / rel).exists():
                item.add_marker(pytest.mark.skip(
                    reason=f"needs {rel}, which is not distributed with this repository"))
        if nid.startswith(_NEEDS_GIT) and not (ROOT / ".git").exists():
            item.add_marker(pytest.mark.skip(reason="needs a git checkout (the test records the git HEAD)"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not rep.failed or call.excinfo is None:
        return
    if not issubclass(call.excinfo.type, _MISSING_KINDS):
        return
    if _MISSING.search(call.excinfo.exconly()):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.fspath), item.location[1] or 0,
                        "Skipped: needs files that are not distributed with this repository "
                        "(runs/, launch/, official packages, third-party models; see NOTICE.md)")
