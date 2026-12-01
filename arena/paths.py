"""Filesystem paths shared across the arena package.

Resolved relative to this file (not the caller's cwd) so that
``python -m arena`` works from the project root while JSBSim itself still
needs its own cwd set to ``AirCombat_Train_Test/`` at model-load time (see
docs/env-setup.md). Nothing here modifies any file under ``official/`` or
``AirCombat_Train_Test/``.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
AIRCOMBAT_DIR = PROJECT_ROOT / "AirCombat_Train_Test"
OFFICIAL_MODEL_PATH = AIRCOMBAT_DIR / "model" / "jsbsim_sac_314400000_steps.zip"
PLAYER1_LOADMODEL_PATH = AIRCOMBAT_DIR / "player1_Loadmodel.py"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

# 2026-10-08 official package, unzipped for HOST parity runs (gitignored; see
# .gitignore "pkg1008/"). Its player1_Loadmodel.py differs from the original
# package's only in MODEL_PATH (docs/package-diff-2026-10-08.md).
PKG1008_AIRCOMBAT_DIR = PROJECT_ROOT / "pkg1008" / "AirCombat_Train_Test"
OFFICIAL_1008_MODEL_PATH = PKG1008_AIRCOMBAT_DIR / "model" / "jsbsim_sac_140800000_steps.zip"
PLAYER1_1008_LOADMODEL_PATH = PKG1008_AIRCOMBAT_DIR / "player1_Loadmodel.py"
