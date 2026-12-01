"""Shadow-only relative-motion diagnostics for bfm_v1 (2026-10-05).

The formulas are the user's specification; this module only computes and
records them. Nothing in here feeds the live control law:
``_BfmV1Core.act()`` calls ``shadow_step`` once per tick when
``BfmV1Config.relative_motion_shadow`` is True and reads nothing back. The
only side effect is on the ``rms_*`` keys of the core's ``_state`` dict
(``rms`` = relative_motion_shadow, not root-mean-square). ``_BfmV1Core.reset()``
creates all six; after that only this module and the failure handler around
the call in ``act()`` (``rms_ok`` / ``rms_error``) write to them.

Frames and units -- the same ones ``bfm_v1.compute_geometry`` uses:
  * NED, metres. Origin = the own aircraft's current lat/lon at sea level
    (``geometry.latlon_alt_to_ned_m``), so ``p_own = [0, 0, -own_alt_m]``
    and the frame is re-anchored every tick.
  * Velocities: obs[6:9] (own) and obs[23:26] (target), NED ft/s, times
    ``geometry.FT2M``. The observation carries no target attitude, body
    rates, alpha/beta, load factor or airspeed, and none is assumed.
  * Body axes: ``bfm_v1._ned_to_body`` (x nose, y right, z down), called
    with obs[5] (psi), obs[4] (theta), obs[3] (phi).
  * Time base: fixed ``DT_S`` = 1/60 s, the arena tick. Deployment/host
    packet timing is unverified and out of scope for this pass.

Per tick (the first act() after reset is tick 1):
  r        = p_target - p_own
  R        = ||r||
  v_rel    = v_target - v_own
  Vc       = -v_rel . (r / R)                     closing speed, + = closing
  w_LOS    = (r x v_rel) / R^2                    LOS angular rate, rad/s, NED axes
  a_raw    = (v_target[k] - v_target[k-1]) / dt   zeros on the first sample
  a_filt   = alpha*a_raw + (1 - alpha)*a_filt_prev   starts at zeros, unchanged on the first sample
  p_pred   = p_target + v_target*tau + 0.5*a_filt*tau^2
  d_direct = r / R
  d_pred   = (p_pred - p_own) / ||p_pred - p_own||
  w        = smoothstep((R - near) / (far - near))   weight of d_pred: 0 at/below near, 1 at/above far
  d_blend  = normalize((1 - w)*d_direct + w*d_pred)
  b        = NED->body(d_blend)
  horizontal error = atan2(b_y, b_x)    deg, + = right of the nose
  vertical error   = atan2(-b_z, b_x)   deg, + = above the nose
The two angle conventions are the repo's existing ones (``_hook_rudder``'s
az, ``_hook_geometric_intercept``'s err_pitch, tools/diagnose_near_miss.py).

A vector no longer than ``RANGE_EPS_M`` has no direction: Vc, w_LOS and the
unit vector are then reported as zeros instead of dividing by ~0.

A record never carries a non-finite number. If an obs field read here is
NaN/inf, or the obs or configuration make any computed value non-finite,
the tick is a shadow failure (see ``shadow_step``): nothing is filtered or
recorded as if it were valid, and the filter state is left untouched.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .. import geometry as geo
from .bfm_v1 import _ned_to_body

DT_S = 1.0 / 60.0
RANGE_EPS_M = 1e-6  # same threshold compute_geometry uses before dividing by range

# Every key the shadow owns in _BfmV1Core._state (created in reset()).
STATE_KEYS = (
    "rms_tick_count",
    "rms_prev_target_vel_ned",
    "rms_accel_filt_ned",
    "rms_buffer",
    "rms_ok",
    "rms_error",
)

# One record per act() call. Vectors are 3-tuples of float; a failure record
# carries tick, t_s, shadow_ok=False, shadow_error and None everywhere else.
RECORD_KEYS = (
    "tick",
    "t_s",
    "range_m",
    "closing_speed_mps",
    "relative_position_ned_m",
    "relative_velocity_ned_mps",
    "los_rate_ned_radps",
    "los_rate_mag_radps",
    "target_accel_raw_ned_mps2",
    "target_accel_filt_ned_mps2",
    "prediction_horizon_s",
    "direct_direction_ned",
    "predicted_direction_ned",
    "blend_factor",
    "blended_direction_ned",
    "blended_direction_body",
    "horizontal_error_deg",
    "vertical_error_deg",
    "shadow_ok",
    "shadow_error",
)


def unit_or_zero(v: np.ndarray) -> np.ndarray:
    """v / ||v||, or zeros when ||v|| <= RANGE_EPS_M."""
    n = float(np.linalg.norm(v))
    if n > RANGE_EPS_M:
        return v / n
    return np.zeros(3)


def relative_state(
    p_own: np.ndarray, v_own: np.ndarray, p_target: np.ndarray, v_target: np.ndarray
) -> Tuple[np.ndarray, float, np.ndarray, float, np.ndarray]:
    """Returns (r, R, v_rel, Vc, w_LOS). Vc and w_LOS are zeros when R <= RANGE_EPS_M."""
    r = p_target - p_own
    range_m = float(np.linalg.norm(r))
    v_rel = v_target - v_own
    if range_m > RANGE_EPS_M:
        closing_speed_mps = -float(np.dot(r, v_rel) / range_m)
        los_rate_radps = np.cross(r, v_rel) / (range_m * range_m)
    else:
        closing_speed_mps = 0.0
        los_rate_radps = np.zeros(3)
    return r, range_m, v_rel, closing_speed_mps, los_rate_radps


def target_acceleration(
    v_target: np.ndarray, v_target_prev: Optional[np.ndarray], a_filt_prev: np.ndarray, alpha: float, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (a_raw, a_filt). With no previous sample (first tick after
    reset) a_raw is zeros and the filter is left as it was, so the first
    observation cannot produce a spike."""
    if v_target_prev is None:
        return np.zeros(3), a_filt_prev
    a_raw = (v_target - v_target_prev) / dt
    return a_raw, alpha * a_raw + (1.0 - alpha) * a_filt_prev


def predict_position(p: np.ndarray, v: np.ndarray, a: np.ndarray, tau: float) -> np.ndarray:
    """Constant-acceleration extrapolation: p + v*tau + 0.5*a*tau^2."""
    return p + v * tau + 0.5 * a * tau * tau


def blend_factor(range_m: float, near_m: float, far_m: float) -> float:
    """Weight of the predicted direction: 0 for range <= near_m, 1 for
    range >= far_m, smoothstep (3s^2 - 2s^3) in between. Needs far_m > near_m."""
    s = (range_m - near_m) / (far_m - near_m)
    s = min(1.0, max(0.0, s))
    return s * s * (3.0 - 2.0 * s)


def blend_direction(d_direct: np.ndarray, d_pred: np.ndarray, w: float) -> np.ndarray:
    """normalize((1 - w)*d_direct + w*d_pred); falls back to d_direct if the
    mix cancels out (the two directions opposed)."""
    mix = (1.0 - w) * d_direct + w * d_pred
    n = float(np.linalg.norm(mix))
    if n > RANGE_EPS_M:
        return mix / n
    return d_direct


def direction_errors_deg(d_body: np.ndarray) -> Tuple[float, float]:
    """(horizontal, vertical) error of a body-frame direction, degrees:
    horizontal = atan2(y, x), + = right of the nose; vertical = atan2(-z, x),
    + = above the nose."""
    x, y, z = float(d_body[0]), float(d_body[1]), float(d_body[2])
    return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(-z, x))


def _vec(v: np.ndarray) -> Tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _record_is_finite(record: Dict[str, Any]) -> bool:
    for value in record.values():
        if isinstance(value, tuple):
            if not all(math.isfinite(x) for x in value):
                return False
        elif isinstance(value, float) and not math.isfinite(value):
            return False
    return True


def _advance(state: Dict[str, Any], obs: np.ndarray, cfg: Any) -> None:
    tick = state["rms_tick_count"] + 1
    state["rms_tick_count"] = tick

    alpha = float(cfg.rms_accel_ema_alpha)
    horizon_s = float(cfg.rms_pred_horizon_s)
    near_m = float(cfg.rms_blend_near_m)
    far_m = float(cfg.rms_blend_far_m)
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"rms_accel_ema_alpha must be in (0, 1], got {alpha}")
    if not 0.0 <= horizon_s < math.inf:
        raise ValueError(f"rms_pred_horizon_s must be finite and >= 0, got {horizon_s}")
    if not -math.inf < near_m < far_m < math.inf:
        raise ValueError(f"rms_blend_far_m ({far_m}) must be > rms_blend_near_m ({near_m}), both finite")

    o = np.array(obs, dtype=np.float64)  # private copy: the live obs is never written
    if o.shape != (26,):
        raise ValueError(f"obs must have shape (26,), got {o.shape}")
    if not (np.isfinite(o[0:9]).all() and np.isfinite(o[20:26]).all()):
        raise ValueError("non-finite value in the obs fields the shadow reads (obs[0:9], obs[20:26])")

    p_own = np.array([0.0, 0.0, -float(o[2]) * geo.FT2M])
    p_target = geo.latlon_alt_to_ned_m(float(o[20]), float(o[21]), float(o[22]) * geo.FT2M, float(o[0]), float(o[1]))
    v_own = o[6:9] * geo.FT2M
    v_target = o[23:26] * geo.FT2M

    r, range_m, v_rel, closing_speed_mps, los_rate_radps = relative_state(p_own, v_own, p_target, v_target)
    a_raw, a_filt = target_acceleration(
        v_target, state["rms_prev_target_vel_ned"], state["rms_accel_filt_ned"], alpha, DT_S
    )
    p_pred = predict_position(p_target, v_target, a_filt, horizon_s)

    d_direct = unit_or_zero(r)
    d_pred = unit_or_zero(p_pred - p_own)
    w = blend_factor(range_m, near_m, far_m)
    d_blend = blend_direction(d_direct, d_pred, w)
    d_blend_body = _ned_to_body(d_blend, float(o[5]), float(o[4]), float(o[3]))
    horizontal_error_deg, vertical_error_deg = direction_errors_deg(d_blend_body)

    record = {
        "tick": tick,
        "t_s": tick * DT_S,
        "range_m": range_m,
        "closing_speed_mps": closing_speed_mps,
        "relative_position_ned_m": _vec(r),
        "relative_velocity_ned_mps": _vec(v_rel),
        "los_rate_ned_radps": _vec(los_rate_radps),
        "los_rate_mag_radps": float(np.linalg.norm(los_rate_radps)),
        "target_accel_raw_ned_mps2": _vec(a_raw),
        "target_accel_filt_ned_mps2": _vec(a_filt),
        "prediction_horizon_s": horizon_s,
        "direct_direction_ned": _vec(d_direct),
        "predicted_direction_ned": _vec(d_pred),
        "blend_factor": w,
        "blended_direction_ned": _vec(d_blend),
        "blended_direction_body": _vec(d_blend_body),
        "horizontal_error_deg": horizontal_error_deg,
        "vertical_error_deg": vertical_error_deg,
        "shadow_ok": True,
        "shadow_error": None,
    }
    if not (_record_is_finite(record) and np.isfinite(p_pred).all()):
        raise ValueError("non-finite value in the shadow computation (obs or configuration out of range)")

    state["rms_prev_target_vel_ned"] = v_target
    state["rms_accel_filt_ned"] = a_filt
    state["rms_buffer"].append(record)


def _describe(exc: BaseException) -> str:
    """``"<Type>: <message>"``, or just the type name when ``str(exc)`` raises."""
    name = type(exc).__name__
    try:
        return f"{name}: {exc}"
    except Exception:
        return name


def _mark_failed(state: Dict[str, Any], exc: Exception) -> None:
    message = _describe(exc)
    state["rms_ok"] = False
    state["rms_error"] = message
    tick = state.get("rms_tick_count")
    buffer = state.get("rms_buffer")
    if isinstance(buffer, list):
        record = dict.fromkeys(RECORD_KEYS)
        record["tick"] = tick
        record["t_s"] = tick * DT_S if isinstance(tick, int) else None
        record["shadow_ok"] = False
        record["shadow_error"] = message
        buffer.append(record)


def shadow_step(state: Dict[str, Any], obs: np.ndarray, cfg: Any) -> None:
    """One shadow update per ``_BfmV1Core.act()`` call: appends one record to
    ``state["rms_buffer"]``. A failure inside the computation is recorded
    here (``rms_ok`` False, ``rms_error`` set, one failure record) and the
    shadow stays off until the next ``reset()``; anything that still escapes
    is caught by the guard around the call in ``_BfmV1Core.act()``."""
    try:
        if not state["rms_ok"]:
            return
        _advance(state, obs, cfg)
    except Exception as exc:
        _mark_failed(state, exc)
