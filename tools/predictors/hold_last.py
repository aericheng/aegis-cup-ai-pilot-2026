"""tools/predictors/hold_last.py -- "zero-order hold" reference predictor.

This is the ONE predictor this repo ships. It is deliberately a non-model:
its forecast for any horizon is just "the enemy is still where I last saw
it" (zero-order hold / constant-position extrapolation; velocity is passed
through unused). It exists only so tools/eval_predictor.py has a fixed,
content-free baseline to report "relative improvement over hold-last %"
against a real predictor -- it is NOT a suggestion for how to build one, and
it never reacts to the enemy's velocity when forming its position guess.

Also doubles as the minimal worked example of the ``Predictor`` contract
that tools/eval_predictor.py loads via ``--predictor <this file>`` (see
docs/eval-predictor.md "寫自己的 Predictor" section): ``reset()`` /
``update(obs, t_s)`` / ``predict(horizon_s) -> dict``. Deliberately
standalone (no import of tools/eval_predictor.py) so it also serves as a
copy-pasteable template.

Coordinate contract (docs/eval-predictor.md): ``predict()``'s
``enemy_pos_ned_m`` is NED meters (North, East, Down), origin = this
aircraft's OWN lat/lon from the most recent ``update()`` call, down
measured directly from absolute altitude (``-alt_m``, not origin-relative).
Same convention arena/agents/bfm_v1.py's ``compute_geometry`` already uses
for ``own_pos_ned``/``enemy_pos_ned`` (docs/bfm-v1-control-reference.md
section 4), reusing ``arena.geometry.latlon_alt_to_ned_m`` unmodified.

obs layout (26,) float64, own[0:20] + enemy[20:26], exactly
arena/sim.py:42-52 OBS_ICD_KEY_NAMES order -- this file only reads the 9
fields it needs (own lat/lon/alt for the origin, enemy lat/lon/alt/vn/ve/vd)
by fixed index, duplicated here (not imported from arena.sim) so this file
stays a self-contained template a user's own predictor file does not need
to depend on tools/ or arena/ internals to imitate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena import geometry as geo  # noqa: E402  (pure math, no JSBSim; see arena/geometry.py)

# Fixed indices into the 26-dim obs vector -- arena/sim.py:42-52 OBS_ICD_KEY_NAMES.
_IDX_OWN_LAT_DEG = 0
_IDX_OWN_LON_DEG = 1
_IDX_OWN_ALT_FT = 2
_IDX_ENEMY_LAT_DEG = 20
_IDX_ENEMY_LON_DEG = 21
_IDX_ENEMY_ALT_FT = 22
_IDX_ENEMY_VN_FPS = 23
_IDX_ENEMY_VE_FPS = 24
_IDX_ENEMY_VD_FPS = 25


class Predictor:
    """Zero-order-hold baseline. ``predict(horizon_s)`` ignores ``horizon_s``
    entirely and ignores the enemy's velocity when forming its position
    guess: the returned position is always just the last observed enemy
    position, unchanged regardless of how far ahead it is asked to look."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._have_update = False
        self._enemy_pos_ned_m = np.zeros(3, dtype=np.float64)
        self._enemy_vel_ned_mps = np.zeros(3, dtype=np.float64)

    def update(self, obs: np.ndarray, t_s: float) -> None:
        own_lat = float(obs[_IDX_OWN_LAT_DEG])
        own_lon = float(obs[_IDX_OWN_LON_DEG])
        enemy_lat = float(obs[_IDX_ENEMY_LAT_DEG])
        enemy_lon = float(obs[_IDX_ENEMY_LON_DEG])
        enemy_alt_m = float(obs[_IDX_ENEMY_ALT_FT]) * geo.FT2M
        self._enemy_pos_ned_m = geo.latlon_alt_to_ned_m(enemy_lat, enemy_lon, enemy_alt_m, own_lat, own_lon)
        self._enemy_vel_ned_mps = np.array(
            [float(obs[_IDX_ENEMY_VN_FPS]), float(obs[_IDX_ENEMY_VE_FPS]), float(obs[_IDX_ENEMY_VD_FPS])],
            dtype=np.float64,
        ) * geo.FT2M
        self._have_update = True

    def predict(self, horizon_s: float) -> dict:
        # horizon_s intentionally unused -- see class docstring.
        if not self._have_update:
            return {
                "enemy_pos_ned_m": np.zeros(3, dtype=np.float64),
                "enemy_vel_ned_mps": np.zeros(3, dtype=np.float64),
            }
        return {
            "enemy_pos_ned_m": self._enemy_pos_ned_m.copy(),
            "enemy_vel_ned_mps": self._enemy_vel_ned_mps.copy(),
        }
