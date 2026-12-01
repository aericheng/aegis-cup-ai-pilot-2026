"""6b-2 component "eom": equations of motion of the JSBSim 1.3.1 f16 (HostPlant path),
batched in PyTorch float64.

Ported from (JSBSim 1.3.1 source, selfplay/out/gpu/ref/jsbsim-1.3.1/src/):
    models/FGPropagate.cpp      state integration, frame matrices, derived state
    models/FGAccelerations.cpp  body / inertial accelerations
    models/FGInertial.cpp       WGS84 constants, J2 gravity
    models/FGMassBalance.cpp    inertia-matrix inverse (Run, lines 232-256)
    models/FGAuxiliary.cpp      kinematic derived values (Euler rates, pilot accel,
                                Nx/Ny/Nz, ground speed, flight-path angle, track)
    math/FGLocation.cpp         ECEF -> lon / geocentric lat / geodetic lat & alt
    math/FGQuaternion.cpp/.h    quaternion <-> matrix, derivative, normalisation
    math/FGMatrix33.cpp/.h      matrix products (column-major, summation order)
    math/FGColumnVector3.cpp/.h vector ops
    FGFDMExec.cpp               model order (Run, LoadInputs)
The algorithms are JSBSim's (LGPL 2.1); this is a re-implementation.

Conventions
-----------
* Every tensor is float64, first dimension = batch.  Vectors are (B, 3), matrices
  (B, 3, 3) with M[:, i, j] = JSBSim M(i+1, j+1), quaternions (B, 4) = JSBSim
  data[0..3].
* All products and sums are written out element by element in JSBSim's order
  (FGMatrix33::operator*, FGColumnVector3 ops); no matmul/einsum (BLAS would
  change the summation order and use FMA).
* Pure functions + explicit state:  ``new_state, out = step(state, inputs)``.

Model order inside one FGFDMExec::Run() (FGFDMExec.h:225 enum, FGFDMExec.cpp:420):
    Propagate -> Input -> Inertial -> Atmosphere -> Winds -> Systems(FCS) ->
    MassBalance -> Auxiliary -> Propulsion -> Aerodynamics -> GroundReactions ->
    ExternalReactions -> BuoyantForces -> Aircraft -> Accelerations -> Output
So a run integrates with the derivatives of the PREVIOUS run's Accelerations
(``propagate``), then the forces of the new state are summed and the new
derivatives computed (``accelerations``).  FGAuxiliary runs before
Accelerations, so its pilot acceleration / Nx,Ny,Nz use the previous run's
body acceleration and PQRidot (``auxiliary``).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch

from . import num

Tensor = torch.Tensor
F64 = torch.float64

# ---------------------------------------------------------------------------
# Constants
# FGInertial.cpp:59-63 (Earth defaults; f16 / HostPlant loads no planet file)
ROTATION_RATE = 0.00007292115          # rad/s   FGInertial.cpp:59
GM = 14.0764417572E15                  # ft3/s2  FGInertial.cpp:60
J2 = 1.08262982E-03                    # -       FGInertial.cpp:61
SEMIMAJOR = 20925646.32546             # ft      FGInertial.cpp:62
SEMIMINOR = 20855486.5951              # ft      FGInertial.cpp:63
# FGLocation::SetEllipse (FGLocation.cpp:259-269)
EC = SEMIMINOR / SEMIMAJOR
EC2 = EC * EC
E2 = 1.0 - EC2
C_ELL = SEMIMAJOR * E2
# FGInertial.h:208  gAccelReference = 9.80665 / fttom ; FGJSBBase.h:301 fttom = 0.3048
G_ACCEL_REFERENCE = 9.80665 / 0.3048
INCHTOFT = 1.0 / 12.0                  # FGJSBBase.h:304
TWO_PI = 2 * math.pi                   # FGMatrix33.cpp:185  2*M_PI
HALF_PI = 0.5 * math.pi                # FGMatrix33.cpp:165
# FGPropagate::FGPropagate / InitModel defaults (FGPropagate.cpp:93-96, 131-134):
#   rotational rate     eRectEuler,   translational rate     eAdamsBashforth2,
#   rotational position eRectEuler,   translational position eAdamsBashforth3.
# (the recorded simulation/integrator/* properties are 1, 3, 1, 4 = these enums)
DT_HOSTPLANT = 1.0 / 60.0              # Propagate dt = FDMExec dT (FGFDMExec.cpp:438), set_dt(1/60)


def _t(x, like: Tensor) -> Tensor:
    return torch.as_tensor(x, dtype=like.dtype, device=like.device)


def _sdiv(s: float, t: Tensor) -> Tensor:
    """scalar / tensor as a true IEEE division.  torch evaluates ``s / t`` as
    reciprocal(t) * s (Tensor.__rtruediv__), which is NOT correctly rounded
    (measured: 27 % of quotients 1 ulp off for s = a*ec); 1.0 / t is exact."""
    return torch.full_like(t, s) / t


# ---------------------------------------------------------------------------
# Trigonometric functions.
# JSBSim calls the C runtime's sin/cos/atan2/asin/atan.  torch's vectorised CPU
# kernels (and CUDA) differ from it in the last bit for a few % of arguments
# (measured 2026-11-13: torch.sin vs math.sin 1-3 %, torch.asin 12 %).  That is
# the only non-bit-exact operation left in this module.
#   TRIG_BACKEND = "torch": torch ops (GPU path; default)
#   TRIG_BACKEND = "crt"  : numpy on CPU, which calls the same C runtime as the
#                           JSBSim build on this machine (numpy == math checked);
#                           CPU only, for parity tests.
TRIG_BACKEND = "torch"
# 6b-3: f16.num.MODE == "exact" (F16Batch mode="exact") also selects "crt".


def _torch_trig() -> bool:
    return TRIG_BACKEND == "torch" and not num.is_exact()


def _crt(fn, *xs):
    import numpy as np
    dev = xs[0].device
    arr = [x.detach().cpu().numpy() for x in xs]
    return torch.as_tensor(getattr(np, fn)(*arr), dtype=xs[0].dtype, device=dev)


def _sin(x):
    return torch.sin(x) if _torch_trig() else _crt("sin", x)


def _cos(x):
    return torch.cos(x) if _torch_trig() else _crt("cos", x)


def _atan2(y, x):
    if _torch_trig():
        return torch.atan2(y, x)
    y, x = torch.broadcast_tensors(y, x)
    return _crt("arctan2", y, x)


def _asin(x):
    return torch.asin(x) if _torch_trig() else _crt("arcsin", x)


def _atan(x):
    return torch.atan(x) if _torch_trig() else _crt("arctan", x)


# ---------------------------------------------------------------------------
# Correctly rounded square root.
# JSBSim's sqrt (C runtime / SSE2 sqrtsd) is IEEE correctly rounded.  torch.sqrt
# on CPU with the AVX512 kernel is NOT: measured 1.3 % of random float64
# arguments 1 ulp off (2026-11-13, torch 2.11.0 CPU).  One ulp in the quaternion
# norm breaks the bit-exact attitude chain within ~100 steps, so every sqrt
# here goes through sqrt_cr: torch.sqrt, then pick among {r-ulp, r, r+ulp} the
# value whose square is closest to x, with the residual x - r*r computed
# exactly (Dekker two-product, no FMA needed).
EXACT_SQRT = True
_SPLIT = 134217729.0  # 2**27 + 1 (Veltkamp)


def _two_prod_sq(r: Tensor):
    p = r * r
    c = _SPLIT * r
    h = c - (c - r)
    l = r - h
    err = ((h * h - p) + h * l + l * h) + l * l
    return p, err


def _sqrt_residual(x: Tensor, r: Tensor) -> Tensor:
    p, err = _two_prod_sq(r)
    return (x - p) - err


def sqrt_cr(x: Tensor) -> Tensor:
    r = torch.sqrt(x)
    if not EXACT_SQRT or num.is_fast():   # fast mode: plain torch.sqrt (IEEE on CUDA)
        return r
    lo = torch.nextafter(r, torch.zeros_like(r))
    hi = torch.nextafter(r, torch.full_like(r, math.inf))
    e0 = _sqrt_residual(x, r).abs()
    el = _sqrt_residual(x, lo).abs()
    eh = _sqrt_residual(x, hi).abs()
    out = torch.where(el < e0, lo, r)
    e0 = torch.minimum(e0, el)
    out = torch.where(eh < e0, hi, out)
    # keep zeros, infinities and NaN as torch.sqrt gives them
    return torch.where(torch.isfinite(r) & (r > 0), out, r)


# ---------------------------------------------------------------------------
# Vector / matrix helpers in JSBSim's operation order

def vec(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    return torch.stack((x, y, z), dim=-1)


def mat(m11, m12, m13, m21, m22, m23, m31, m32, m33) -> Tensor:
    """FGMatrix33(m11, m12, ..., m33) (row-major arguments)."""
    r1 = torch.stack((m11, m12, m13), dim=-1)
    r2 = torch.stack((m21, m22, m23), dim=-1)
    r3 = torch.stack((m31, m32, m33), dim=-1)
    return torch.stack((r1, r2, r3), dim=-2)


def transposed(M: Tensor) -> Tensor:
    return M.transpose(-1, -2)


def mv(M: Tensor, v: Tensor) -> Tensor:
    """FGMatrix33::operator*(FGColumnVector3) (FGMatrix33.cpp:481-500)."""
    v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2]
    t1 = v1 * M[..., 0, 0]
    t2 = v1 * M[..., 1, 0]
    t3 = v1 * M[..., 2, 0]
    t1 = t1 + v2 * M[..., 0, 1]
    t2 = t2 + v2 * M[..., 1, 1]
    t3 = t3 + v2 * M[..., 2, 1]
    t1 = t1 + v3 * M[..., 0, 2]
    t2 = t2 + v3 * M[..., 1, 2]
    t3 = t3 + v3 * M[..., 2, 2]
    return vec(t1, t2, t3)


def mm(A: Tensor, B: Tensor) -> Tensor:
    """FGMatrix33::operator*(FGMatrix33) (FGMatrix33.cpp:380-395):
    P(i,j) = A(i,1)*B(1,j) + A(i,2)*B(2,j) + A(i,3)*B(3,j), left to right."""
    rows = []
    for i in range(3):
        cols = []
        for j in range(3):
            cols.append(A[..., i, 0] * B[..., 0, j] + A[..., i, 1] * B[..., 1, j] + A[..., i, 2] * B[..., 2, j])
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows, dim=-2)


def cross(a: Tensor, b: Tensor) -> Tensor:
    """FGColumnVector3::operator*(FGColumnVector3) (FGColumnVector3.h:186-190)."""
    return vec(a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
               a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
               a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


def magnitude(v: Tensor) -> Tensor:
    """FGColumnVector3::Magnitude (FGColumnVector3.cpp:114-117)."""
    return sqrt_cr(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2])


def magnitude_xy(v: Tensor) -> Tensor:
    """FGColumnVector3::Magnitude(eX, eY) (FGColumnVector3.cpp:133-135)."""
    return sqrt_cr(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1])


def vdiv(v: Tensor, s: Tensor) -> Tensor:
    """FGColumnVector3::operator/(double): multiply by 1/scalar (FGColumnVector3.cpp:84-88)."""
    return v * (1.0 / s).unsqueeze(-1)


def _sign(x: Tensor) -> Tensor:
    """FGJSBBase::sign (FGJSBBase.h:293): num >= 0 ? 1 : -1."""
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


# ---------------------------------------------------------------------------
# Quaternion (FGQuaternion)

def quat_T(q: Tensor) -> Tensor:
    """FGQuaternion::ComputeDerivedUnconditional, matrix part (FGQuaternion.cpp:188-213)."""
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    q0q0 = q0 * q0; q1q1 = q1 * q1; q2q2 = q2 * q2; q3q3 = q3 * q3
    q0q1 = q0 * q1; q0q2 = q0 * q2; q0q3 = q0 * q3
    q1q2 = q1 * q2; q1q3 = q1 * q3; q2q3 = q2 * q3
    return mat(q0q0 + q1q1 - q2q2 - q3q3, 2.0 * (q1q2 + q0q3), 2.0 * (q1q3 - q0q2),
               2.0 * (q1q2 - q0q3), q0q0 - q1q1 + q2q2 - q3q3, 2.0 * (q2q3 + q0q1),
               2.0 * (q1q3 + q0q2), 2.0 * (q2q3 - q0q1), q0q0 - q1q1 - q2q2 + q3q3)


def matrix_euler(M: Tensor) -> Tensor:
    """FGMatrix33::GetEuler (FGMatrix33.cpp:159-190) -> (phi, theta, psi)."""
    m13 = M[..., 0, 2]  # data[6]
    lock_lo = m13 <= -1.0
    lock_hi = m13 >= 1.0
    lock = lock_lo | lock_hi
    tht = torch.where(lock_lo, torch.full_like(m13, HALF_PI),
                      torch.where(lock_hi, torch.full_like(m13, -HALF_PI),
                                  _asin(torch.clamp(-m13, -1.0, 1.0))))
    phi = torch.where(lock, _atan2(-M[..., 2, 1], M[..., 1, 1]), _atan2(M[..., 1, 2], M[..., 2, 2]))
    psi = _atan2(M[..., 0, 1], M[..., 0, 0])
    psi = torch.where(psi < 0.0, psi + TWO_PI, psi)
    psi = torch.where(lock, torch.zeros_like(psi), psi)
    return vec(phi, tht, psi)


def quat_euler_trig(q: Tensor):
    """Euler angles, their sines and cosines as cached by FGQuaternion
    (FGQuaternion.cpp:222-231).  Returns (euler, T, sin, cos)."""
    T = quat_T(q)
    e = matrix_euler(T)
    s = vec(_sin(e[..., 0]), -T[..., 0, 2], _sin(e[..., 2]))
    c = vec(_cos(e[..., 0]), _cos(e[..., 1]), _cos(e[..., 2]))
    return e, T, s, c


def matrix_quat(M: Tensor) -> Tensor:
    """FGMatrix33::GetQuaternion (FGMatrix33.cpp:106-153); no normalisation."""
    m11, m22, m33 = M[..., 0, 0], M[..., 1, 1], M[..., 2, 2]
    t0 = 1.0 + m11 + m22 + m33
    t1 = 1.0 + m11 - m22 - m33
    t2 = 1.0 - m11 + m22 - m33
    t3 = 1.0 - m11 - m22 + m33
    # idx = first maximum with strict '>' (FGMatrix33.cpp:119-120)
    idx = torch.zeros_like(m11, dtype=torch.long)
    best = t0
    for i, ti in ((1, t1), (2, t2), (3, t3)):
        better = ti > best
        idx = torch.where(better, torch.full_like(idx, i), idx)
        best = torch.where(better, ti, best)
    d1, d2, d3 = M[..., 1, 0], M[..., 2, 0], M[..., 0, 1]   # data[1]=M21, data[2]=M31, data[3]=M12
    d5, d6, d7 = M[..., 2, 1], M[..., 0, 2], M[..., 1, 2]   # data[5]=M32, data[6]=M13, data[7]=M23
    # case 0
    a1 = 0.50 * sqrt_cr(torch.clamp(t0, min=0.0))
    c0 = vec(a1, 0.25 * (d7 - d5) / a1, 0.25 * (d2 - d6) / a1)
    c0 = torch.cat((c0, (0.25 * (d3 - d1) / a1).unsqueeze(-1)), dim=-1)
    # case 1
    b2 = 0.50 * sqrt_cr(torch.clamp(t1, min=0.0))
    c1 = torch.stack((0.25 * (d7 - d5) / b2, b2, 0.25 * (d3 + d1) / b2, 0.25 * (d2 + d6) / b2), dim=-1)
    # case 2
    e3 = 0.50 * sqrt_cr(torch.clamp(t2, min=0.0))
    c2 = torch.stack((0.25 * (d2 - d6) / e3, 0.25 * (d3 + d1) / e3, e3, 0.25 * (d7 + d5) / e3), dim=-1)
    # case 3
    f4 = 0.50 * sqrt_cr(torch.clamp(t3, min=0.0))
    c3 = torch.stack((0.25 * (d3 - d1) / f4, 0.25 * (d6 + d2) / f4, 0.25 * (d7 + d5) / f4, f4), dim=-1)
    i = idx.unsqueeze(-1)
    return torch.where(i == 0, c0, torch.where(i == 1, c1, torch.where(i == 2, c2, c3)))


def quat_normalize(q: Tensor) -> Tensor:
    """FGQuaternion::Normalize (FGQuaternion.cpp:167-179): untouched if the norm
    is 0 or within 1e-10 of 1."""
    norm = sqrt_cr(q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1] + q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3])
    skip = (norm == 0.0) | (torch.abs(norm - 1.000) < 1e-10)
    rnorm = 1.0 / torch.where(skip, torch.ones_like(norm), norm)
    return torch.where(skip.unsqueeze(-1), q, q * rnorm.unsqueeze(-1))


def quat_dot(q: Tensor, pqr: Tensor) -> Tensor:
    """FGQuaternion::GetQDot (FGQuaternion.cpp:155-163)."""
    d0, d1, d2, d3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    P, Q, R = pqr[..., 0], pqr[..., 1], pqr[..., 2]
    return torch.stack((-0.5 * (d1 * P + d2 * Q + d3 * R),
                        0.5 * (d0 * P - d3 * Q + d2 * R),
                        0.5 * (d3 * P + d0 * Q - d1 * R),
                        0.5 * (-d2 * P + d1 * Q + d0 * R)), dim=-1)


def euler_quat(phi: Tensor, tht: Tensor, psi: Tensor) -> Tensor:
    """FGQuaternion::InitializeFromEulerAngles (FGQuaternion.cpp:103-132), normalised."""
    thtd2 = 0.5 * tht; psid2 = 0.5 * psi; phid2 = 0.5 * phi
    Sthtd2 = _sin(thtd2); Spsid2 = _sin(psid2); Sphid2 = _sin(phid2)
    Cthtd2 = _cos(thtd2); Cpsid2 = _cos(psid2); Cphid2 = _cos(phid2)
    Cphid2Cthtd2 = Cphid2 * Cthtd2
    Cphid2Sthtd2 = Cphid2 * Sthtd2
    Sphid2Sthtd2 = Sphid2 * Sthtd2
    Sphid2Cthtd2 = Sphid2 * Cthtd2
    q = torch.stack((Cphid2Cthtd2 * Cpsid2 + Sphid2Sthtd2 * Spsid2,
                     Sphid2Cthtd2 * Cpsid2 - Cphid2Sthtd2 * Spsid2,
                     Cphid2Sthtd2 * Cpsid2 + Sphid2Cthtd2 * Spsid2,
                     Cphid2Cthtd2 * Spsid2 - Sphid2Sthtd2 * Cpsid2), dim=-1)
    return quat_normalize(q)


# ---------------------------------------------------------------------------
# Location (FGLocation, WGS84 ellipse set)

def location(ecef: Tensor) -> Dict[str, Tensor]:
    """FGLocation::ComputeDerivedUnconditional (FGLocation.cpp:283-373) plus
    GetSeaLevelRadius (FGLocation.cpp:273-279).  Radius 0 is not handled (never
    happens for a flying aircraft)."""
    x, y, z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
    radius = magnitude(ecef)
    rxy = magnitude_xy(ecef)
    pole = rxy == 0.0
    rxy_s = torch.where(pole, torch.ones_like(rxy), rxy)
    sinLon = torch.where(pole, torch.zeros_like(rxy), y / rxy_s)
    cosLon = torch.where(pole, torch.ones_like(rxy), x / rxy_s)
    lon = torch.where(pole, torch.zeros_like(rxy), _atan2(y, x))
    lat = _atan2(z, rxy)
    # Fukushima (2006), one Halley iteration (FGLocation.cpp:327-347)
    s0 = torch.abs(z)
    zc = EC * s0
    c0 = EC * rxy
    c02 = c0 * c0
    s02 = s0 * s0
    a02 = c02 + s02
    a0 = sqrt_cr(a02)
    a03 = a02 * a0
    s1 = zc * a03 + C_ELL * s02 * s0
    c1 = rxy * a03 - C_ELL * c02 * c0
    cs0c0 = C_ELL * c0 * s0
    b0 = 1.5 * cs0c0 * ((rxy * s0 - zc * c0) * a0 - cs0c0)
    s1 = s1 * a03 - b0 * s0
    cc = EC * (c1 * a03 - b0 * c0)
    sgn = _sign(z)
    geod_lat = sgn * _atan(s1 / cc)
    s12 = s1 * s1
    cc2 = cc * cc
    norm = sqrt_cr(s12 + cc2)
    cosLat = cc / norm
    sinLat = sgn * s1 / norm
    geod_alt = (rxy * cc + s0 * s1 - SEMIMAJOR * sqrt_cr(EC2 * s12 + cc2)) / norm
    Tec2l = mat(-cosLon * sinLat, -sinLon * sinLat, cosLat,
                -sinLon, cosLon, torch.zeros_like(x),
                -cosLon * cosLat, -sinLon * cosLat, -sinLat)
    cosLatGc = _cos(lat)
    slr = _sdiv(SEMIMAJOR * EC, sqrt_cr(1.0 - E2 * cosLatGc * cosLatGc))
    return {"radius": radius, "lon": lon, "lat": lat, "geod_lat": geod_lat,
            "geod_alt": geod_alt, "Tec2l": Tec2l, "sea_level_radius": slr}


def position_geodetic(lon: Tensor, lat: Tensor, height: Tensor) -> Tensor:
    """FGLocation::SetPositionGeodetic (FGLocation.cpp:243-255) -> ECEF."""
    slat = _sin(lat)
    clat = _cos(lat)
    RN = _sdiv(SEMIMAJOR, sqrt_cr(1.0 - E2 * slat * slat))
    return vec((RN + height) * clat * _cos(lon),
               (RN + height) * clat * _sin(lon),
               ((1 - E2) * RN + height) * slat)


def gravity_j2(ecef: Tensor, radius: Tensor, lat_gc: Tensor) -> Tensor:
    """FGInertial::GetGravityJ2 (FGInertial.cpp:204-223), ECEF frame.  This is
    the default model (gravType = gtWGS84, FGInertial.cpp:64; the recorded
    simulation/gravity-model is 1 = gtWGS84)."""
    r = radius
    sinLat = _sin(lat_gc)
    adivr = _sdiv(SEMIMAJOR, r)
    preCommon = 1.5 * J2 * adivr * adivr
    xy = 1.0 - 5.0 * (sinLat * sinLat)
    zz = 3.0 - 5.0 * (sinLat * sinLat)
    GMOverr2 = _sdiv(GM, r * r)
    return vec(-GMOverr2 * ((1.0 + (preCommon * xy)) * ecef[..., 0] / r),
               -GMOverr2 * ((1.0 + (preCommon * xy)) * ecef[..., 1] / r),
               -GMOverr2 * ((1.0 + (preCommon * zz)) * ecef[..., 2] / r))


def omega_planet(like: Tensor) -> Tensor:
    z = torch.zeros(like.shape[:-1] if like.dim() > 1 else like.shape, dtype=like.dtype, device=like.device)
    return vec(z, z, z + ROTATION_RATE)


# ---------------------------------------------------------------------------
# Kinematics of one state (FGPropagate::Run steps 2-6 + derived getters)

def kinematics(r_i: Tensor, v_i: Tensor, q_i: Tensor, pqri: Tensor, epa: Tensor,
               cos_epa: Optional[Tensor] = None, sin_epa: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """Everything FGPropagate::Run computes after the integration
    (FGPropagate.cpp:238-279), plus FGInertial::Run gravity and the derived
    property getters.  Input: ECI position/velocity, ECI attitude quaternion,
    inertial body rates, earth position angle.  cos_epa / sin_epa: optional
    C-runtime values (``EpaTable``); torch.cos/sin differ in the last bit for
    some arguments."""
    w = omega_planet(r_i)
    if cos_epa is None:
        cos_epa = _cos(epa)
    if sin_epa is None:
        sin_epa = _sin(epa)
    zero = torch.zeros_like(epa)
    one = torch.ones_like(epa)
    Ti2ec = mat(cos_epa, sin_epa, zero, -sin_epa, cos_epa, zero, zero, zero, one)
    Tec2i = transposed(Ti2ec)
    ecef = mv(Ti2ec, r_i)
    loc = location(ecef)
    Tec2l = loc["Tec2l"]                     # Tl2ec = loc.GetTl2ec(); Tec2l = Tl2ec^T
    Tl2ec = transposed(Tec2l)
    Ti2l = mm(Tec2l, Ti2ec)
    Tl2i = transposed(Ti2l)
    Ti2b = quat_T(q_i)
    Tb2i = transposed(Ti2b)
    Tl2b = mm(Ti2b, Tl2i)
    Tb2l = transposed(Tl2b)
    Tec2b = mm(Ti2b, Tec2i)
    Tb2ec = transposed(Tec2b)
    uvw = mv(Ti2b, v_i - cross(w, r_i))                      # CalculateUVW
    pqr = pqri - mv(Ti2b, w)                                  # FGPropagate.cpp:267
    qdot = quat_dot(q_i, pqri)                                # CalculateQuatdot
    q_local = matrix_quat(Tl2b)                               # FGPropagate.cpp:272
    euler, _, sin_e, cos_e = quat_euler_trig(q_local)
    vned = mv(Tb2l, uvw)                                      # FGPropagate.cpp:276
    grav = gravity_j2(ecef, loc["radius"], loc["lat"])        # FGInertial::Run
    return {
        "r_i": r_i, "v_i": v_i, "q_i": q_i, "pqri": pqri, "epa": epa,
        "ecef": ecef, "Ti2ec": Ti2ec, "Tec2i": Tec2i, "Tec2l": Tec2l, "Tl2ec": Tl2ec,
        "Ti2l": Ti2l, "Tl2i": Tl2i, "Ti2b": Ti2b, "Tb2i": Tb2i, "Tl2b": Tl2b, "Tb2l": Tb2l,
        "Tec2b": Tec2b, "Tb2ec": Tb2ec, "uvw": uvw, "pqr": pqr, "qdot": qdot,
        "q_local": q_local, "euler": euler, "sin_euler": sin_e, "cos_euler": cos_e,
        "vned": vned, "grav": grav, **{k: v for k, v in loc.items() if k != "Tec2l"},
    }


class EpaTable:
    """Earth position angle by step: epa_0 = 0 at run_ic (FGInitialCondition.cpp:128),
    then every run() adds ROTATION_RATE*dt (FGPropagate.cpp:239), so row k
    (k = number of run() after run_ic, row 0 = 1) has the same epa for every
    aircraft.  cos/sin are taken with numpy (= the C runtime JSBSim uses), so
    Ti2ec is bit-identical; torch.cos/sin would differ in the last bit for a
    few % of the steps.  ``get(row)`` with an integer tensor of row indices."""

    def __init__(self, n_rows: int, dt: float = DT_HOSTPLANT, device=None, dtype=F64):
        import numpy as np
        epa = np.empty(n_rows + 1)
        e = 0.0
        for k in range(n_rows + 1):
            e = e + ROTATION_RATE * dt      # same accumulation as JSBSim (row 0 = first run)
            epa[k] = e
        self.epa = torch.as_tensor(epa, dtype=dtype, device=device)
        self.cos = torch.as_tensor(np.cos(epa), dtype=dtype, device=device)
        self.sin = torch.as_tensor(np.sin(epa), dtype=dtype, device=device)

    def get(self, row: Tensor):
        return self.epa[row], self.cos[row], self.sin[row]


# ---------------------------------------------------------------------------
# Integration (FGPropagate::Run + Integrate)

def _ab2(v0: Tensor, v1: Tensor, dt) -> Tensor:
    # FGPropagate.cpp:350  dt*(1.5*ValDot[0] - 0.5*ValDot[1])
    return (1.5 * v0 - 0.5 * v1) * dt


def _ab3(v0: Tensor, v1: Tensor, v2: Tensor, dt) -> Tensor:
    # FGPropagate.cpp:352  (1/12.0)*dt*(23.0*ValDot[0] - 16.0*ValDot[1] + 5.0*ValDot[2])
    return (23.0 * v0 - 16.0 * v1 + 5.0 * v2) * ((1 / 12.0) * dt)


def propagate(state: Dict[str, Tensor], dt: float = DT_HOSTPLANT,
              cos_epa: Optional[Tensor] = None, sin_epa: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """FGPropagate::Run with the default integrators.  ``state`` holds the
    previous row's (k-1) values:

        r_i, v_i (ECI ft, ft/s), q_i (ECI quaternion), pqri (rad/s), epa (rad)
        pqridot      Accelerations PQRidot of row k-1   (in.vPQRidot)
        uvwidot      Accelerations UVWidot of row k-1   (in.vUVWidot, pushed now)
        uvwidot_h1   UVWidot pushed one run earlier     (dqUVWidot[1] after the push)
        vi_h1, vi_h2 ECI velocity of rows k-2, k-3      (dqInertialVelocity[1], [2])

    Returns the kinematics of row k (see ``kinematics``) plus the updated
    history entries.  Order of the four integrations: FGPropagate.cpp:228-231.
    cos_epa / sin_epa: optional C-runtime cos/sin of the NEW epa (``EpaTable``)."""
    q_prev = state["q_i"]
    pqri_prev = state["pqri"]
    qdot = quat_dot(q_prev, pqri_prev)                                  # vQtrndot of row k-1
    q_new = quat_normalize(q_prev + qdot * dt)                          # eRectEuler + Normalize
    pqri_new = pqri_prev + state["pqridot"] * dt                        # eRectEuler
    r_new = state["r_i"] + _ab3(state["v_i"], state["vi_h1"], state["vi_h2"], dt)   # eAdamsBashforth3
    v_new = state["v_i"] + _ab2(state["uvwidot"], state["uvwidot_h1"], dt)         # eAdamsBashforth2
    epa_new = state["epa"] + ROTATION_RATE * dt                          # FGPropagate.cpp:239
    kin = kinematics(r_new, v_new, q_new, pqri_new, epa_new, cos_epa, sin_epa)
    kin["vi_h1"] = state["v_i"]
    kin["vi_h2"] = state["vi_h1"]
    kin["uvwidot_h1"] = state["uvwidot"]
    return kin


# ---------------------------------------------------------------------------
# Accelerations (FGAccelerations::CalculatePQRdot / CalculateUVWdot), no ground

def inertia_matrices(ixx, iyy, izz, ixy, ixz, iyz):
    """J and Jinv from the recorded inertia/* properties.
    FGMassBalance.h:229-234: ixx..izz = mJ(i,i), ixy = -mJ(1,2), ixz = +mJ(1,3),
    iyz = -mJ(2,3).  Jinv: FGMassBalance.cpp:232-256 (Ixy=-mJ(1,2), Ixz=-mJ(1,3),
    Iyz=-mJ(2,3))."""
    J12 = -ixy
    J13 = ixz
    J23 = -iyz
    J = mat(ixx, J12, J13, J12, iyy, J23, J13, J23, izz)
    Ixx, Iyy, Izz = ixx, iyy, izz
    Ixy = -J12
    Ixz = -J13
    Iyz = -J23
    k1 = (Iyy * Izz - Iyz * Iyz)
    k2 = (Iyz * Ixz + Ixy * Izz)
    k3 = (Ixy * Iyz + Iyy * Ixz)
    denom = 1.0 / (Ixx * k1 - Ixy * k2 - Ixz * k3)
    k1 = k1 * denom
    k2 = k2 * denom
    k3 = k3 * denom
    k4 = (Izz * Ixx - Ixz * Ixz) * denom
    k5 = (Ixy * Ixz + Iyz * Ixx) * denom
    k6 = (Ixx * Iyy - Ixy * Ixy) * denom
    Jinv = mat(k1, k2, k3, k2, k4, k5, k3, k5, k6)
    return J, Jinv


def accelerations(kin: Dict[str, Tensor], force: Tensor, moment: Tensor, mass: Tensor,
                  J: Tensor, Jinv: Tensor) -> Dict[str, Tensor]:
    """FGAccelerations::Run without hold-down, gravity torque or ground
    friction (FGAccelerations.cpp:139-206).  ``force``/``moment`` = the
    aircraft totals (forces/fb[xyz]-total-lbs, moments/[lmn]-total-lbsft),
    body frame, without gravity.  ``kin`` = kinematics of the same row."""
    w = omega_planet(kin["r_i"])
    pqri = kin["pqri"]
    Ti2b = kin["Ti2b"]
    Ti2b_w = mv(Ti2b, w)
    pqridot = mv(Jinv, moment - cross(pqri, mv(J, pqri)))
    pqrdot = pqridot + cross(pqri, Ti2b_w)
    body_accel = vdiv(force, mass)
    uvwdot = body_accel - cross(kin["pqr"] + 2.0 * Ti2b_w, kin["uvw"])
    uvwdot = uvwdot - mv(Ti2b, cross(w, cross(w, kin["r_i"])))
    grav = kin["grav"]
    uvwdot = uvwdot + mv(kin["Tec2b"], grav)
    uvwidot = mv(kin["Tb2i"], body_accel) + mv(kin["Tec2i"], grav)
    weight = mv(kin["Tec2b"], grav) * mass.unsqueeze(-1)       # FGAccelerations.h:305 in.Mass * (Tec2b*g)(idx)
    return {"pqridot": pqridot, "pqrdot": pqrdot, "body_accel": body_accel, "uvwdot": uvwdot,
            "uvwidot": uvwidot, "weight": weight, "grav_mag": magnitude(grav)}


# ---------------------------------------------------------------------------
# Auxiliary kinematics (FGAuxiliary::Run, FGAuxiliary.cpp:151-155, 195-199, 213-225)

def to_eye_point(eyepoint_in: Tensor, cg_in: Tensor) -> Tensor:
    """FGMassBalance::StructuralToBody (FGMassBalance.cpp:389-391) of the eye point."""
    return vec(INCHTOFT * (cg_in[..., 0] - eyepoint_in[..., 0]),
               INCHTOFT * (eyepoint_in[..., 1] - cg_in[..., 1]),
               INCHTOFT * (cg_in[..., 2] - eyepoint_in[..., 2]))


def auxiliary(kin: Dict[str, Tensor], prev_body_accel: Tensor, prev_pqridot: Tensor,
              to_eye: Tensor) -> Dict[str, Tensor]:
    """Kinematic part of FGAuxiliary::Run for row k.  ``kin`` = row k;
    ``prev_body_accel`` / ``prev_pqridot`` = FGAccelerations outputs of row k-1
    (Auxiliary runs before Accelerations, FGFDMExec.cpp:470-474)."""
    pqr = kin["pqr"]
    P, Q, R = pqr[..., 0], pqr[..., 1], pqr[..., 2]
    SinPhi, SinTht = kin["sin_euler"][..., 0], kin["sin_euler"][..., 1]
    CosPhi, CosTht = kin["cos_euler"][..., 0], kin["cos_euler"][..., 1]
    thtdot = Q * CosPhi - R * SinPhi
    nz = CosTht != 0.0
    psidot = (Q * SinPhi + R * CosPhi) / torch.where(nz, CosTht, torch.ones_like(CosTht))
    phidot = P + psidot * SinTht
    # vEulerRates is initialised to 0 and only overwritten when CosTht != 0
    psidot = torch.where(nz, psidot, torch.zeros_like(psidot))
    phidot = torch.where(nz, phidot, torch.zeros_like(phidot))
    vned = kin["vned"]
    vN, vE, vD = vned[..., 0], vned[..., 1], vned[..., 2]
    vground = sqrt_cr(vN * vN + vE * vE)
    psigt = _atan2(vE, vN)
    psigt = torch.where(psigt < 0.0, psigt + TWO_PI, psigt)
    gamma = _atan2(-vD, vground)
    # vdiv by the constant g0: v * (1/g0), the reciprocal taken in Python
    # double (bit-identical to 1.0/tensor(g0); avoids a host->device copy)
    rg0 = 1.0 / G_ACCEL_REFERENCE
    ncg = prev_body_accel * rg0
    pqri = kin["pqri"]
    pilot = prev_body_accel + cross(prev_pqridot, to_eye)
    pilot = pilot + cross(pqri, cross(pqri, to_eye))
    pilot_n = pilot * rg0
    return {"euler_rates": vec(phidot, thtdot, psidot), "vground": vground, "psigt": psigt,
            "gamma": gamma, "Nx": ncg[..., 0], "Ny": ncg[..., 1], "Nz": -ncg[..., 2],
            "pilot_accel": pilot, "n_pilot": pilot_n}


# ---------------------------------------------------------------------------
# Derived property values of one row

def terrain_elevation(kin: Dict[str, Tensor]) -> Tensor:
    """FGPropagate::GetTerrainElevation with the default ground callback
    (terrain elevation 0): geodetic altitude of the sea-level point below."""
    contact = position_geodetic(kin["lon"], kin["geod_lat"], torch.zeros_like(kin["lon"]))
    return location(contact)["geod_alt"]


def row_outputs(kin: Dict[str, Tensor], acc: Optional[Dict[str, Tensor]] = None,
                aux: Optional[Dict[str, Tensor]] = None) -> Dict[str, Tensor]:
    """Property name -> value for row k."""
    out: Dict[str, Tensor] = {}
    for i, ax in enumerate("xyz"):
        out[f"position/eci-{ax}-ft"] = kin["r_i"][..., i]
        out[f"position/ecef-{ax}-ft"] = kin["ecef"][..., i]
        out[f"velocities/eci-{ax}-fps"] = kin["v_i"][..., i]
        out[f"velocities/ecef-{ax}-fps"] = mv(kin["Tb2ec"], kin["uvw"])[..., i]
    for i, ax in enumerate("uvw"):
        out[f"velocities/{ax}-fps"] = kin["uvw"][..., i]
    for i, ax in enumerate("pqr"):
        out[f"velocities/{ax}-rad_sec"] = kin["pqr"][..., i]
        out[f"velocities/{ax}i-rad_sec"] = kin["pqri"][..., i]
    for i, ax in enumerate(("north", "east", "down")):
        out[f"velocities/v-{ax}-fps"] = kin["vned"][..., i]
    out["velocities/h-dot-fps"] = -kin["vned"][..., 2]
    out["velocities/eci-velocity-mag-fps"] = magnitude(kin["v_i"])
    out["velocities/ned-velocity-mag-fps"] = magnitude(kin["uvw"])
    for i, ax in enumerate(("phi", "theta", "psi")):
        out[f"attitude/{ax}-rad"] = kin["euler"][..., i]
    out["position/lat-gc-rad"] = kin["lat"]
    out["position/long-gc-rad"] = kin["lon"]
    out["position/lat-geod-rad"] = kin["geod_lat"]
    out["position/geod-alt-ft"] = kin["geod_alt"]
    out["position/h-agl-ft"] = kin["geod_alt"] - 0.0
    out["position/h-sl-ft"] = kin["radius"] - kin["sea_level_radius"]
    out["position/radius-to-vehicle-ft"] = kin["radius"]
    out["inertial/sea-level-radius_ft"] = kin["sea_level_radius"]
    out["position/epa-rad"] = kin["epa"]
    out["position/terrain-elevation-asl-ft"] = terrain_elevation(kin)
    if acc is not None:
        for i, ax in enumerate("pqr"):
            out[f"accelerations/{ax}dot-rad_sec2"] = acc["pqrdot"][..., i]
            out[f"accelerations/{ax}idot-rad_sec2"] = acc["pqridot"][..., i]
        for i, ax in enumerate("uvw"):
            out[f"accelerations/{ax}dot-ft_sec2"] = acc["uvwdot"][..., i]
            out[f"accelerations/{ax}idot-ft_sec2"] = acc["uvwidot"][..., i]
        for i, ax in enumerate("xyz"):
            out[f"forces/fb{ax}-weight-lbs"] = acc["weight"][..., i]
        out["accelerations/gravity-ft_sec2"] = acc["grav_mag"]
    if aux is not None:
        for i, ax in enumerate(("phi", "theta", "psi")):
            out[f"velocities/{ax}dot-rad_sec"] = aux["euler_rates"][..., i]
        for i, ax in enumerate("xyz"):
            out[f"accelerations/a-pilot-{ax}-ft_sec2"] = aux["pilot_accel"][..., i]
            out[f"accelerations/n-pilot-{ax}-norm"] = aux["n_pilot"][..., i]
        out["accelerations/Nx"] = aux["Nx"]
        out["accelerations/Ny"] = aux["Ny"]
        out["accelerations/Nz"] = aux["Nz"]
        out["velocities/vg-fps"] = aux["vground"]
        out["flight-path/psi-gt-rad"] = aux["psigt"]
        out["flight-path/gamma-rad"] = aux["gamma"]
    return out


# ---------------------------------------------------------------------------
# Full step for teacher forcing / integration in the whole machine

STATE_KEYS = ("r_i", "v_i", "q_i", "pqri", "epa", "pqridot", "uvwidot", "uvwidot_h1",
              "vi_h1", "vi_h2", "body_accel")


def step(state: Dict[str, Tensor], inputs: Dict[str, Tensor], dt: float = DT_HOSTPLANT):
    """One FGFDMExec::Run worth of EOM.  ``state`` = row k-1 (see
    ``propagate``; plus ``body_accel`` of row k-1 for FGAuxiliary).
    ``inputs`` (row k): force (B,3), moment (B,3), mass (B,), inertia (B,6)
    = ixx, iyy, izz, ixy, ixz, iyz (recorded property values), to_eye (B,3)
    (``to_eye_point``); optional cos_epa, sin_epa (B,) of the new row
    (``EpaTable``).  In the whole machine force/moment come from the other
    components evaluated on ``propagate(state)``; this function is the
    teacher-forced composition.  Returns (new_state, outputs)."""
    kin = propagate(state, dt, inputs.get("cos_epa"), inputs.get("sin_epa"))
    aux = auxiliary(kin, state["body_accel"], state["pqridot"], inputs["to_eye"])
    I = inputs["inertia"]
    J, Jinv = inertia_matrices(I[..., 0], I[..., 1], I[..., 2], I[..., 3], I[..., 4], I[..., 5])
    acc = accelerations(kin, inputs["force"], inputs["moment"], inputs["mass"], J, Jinv)
    new_state = {"r_i": kin["r_i"], "v_i": kin["v_i"], "q_i": kin["q_i"], "pqri": kin["pqri"],
                 "epa": kin["epa"], "pqridot": acc["pqridot"], "uvwidot": acc["uvwidot"],
                 "uvwidot_h1": kin["uvwidot_h1"], "vi_h1": kin["vi_h1"], "vi_h2": kin["vi_h2"],
                 "body_accel": acc["body_accel"]}
    return new_state, row_outputs(kin, acc, aux)


# ---------------------------------------------------------------------------
# State reconstruction from recorded property values

def q_eci_from_euler(r_i: Tensor, epa: Tensor, euler: Tensor) -> Tensor:
    """Rebuild the ECI attitude quaternion (no property) from the recorded
    local Euler angles, ECI position and EPA: Tl2b from the Euler angles,
    Ti2b = Tl2b * Ti2l (FGPropagate.cpp:165 analogue).  Exact to a few ulp;
    sign is arbitrary (q and -q integrate to the same matrices)."""
    cos_epa = _cos(epa); sin_epa = _sin(epa)
    zero = torch.zeros_like(epa); one = torch.ones_like(epa)
    Ti2ec = mat(cos_epa, sin_epa, zero, -sin_epa, cos_epa, zero, zero, zero, one)
    loc = location(mv(Ti2ec, r_i))
    Ti2l = mm(loc["Tec2l"], Ti2ec)
    Tl2b = quat_T(euler_quat(euler[..., 0], euler[..., 1], euler[..., 2]))
    return quat_normalize(matrix_quat(mm(Tl2b, Ti2l)))


def _scalar_euler_quat(phi: float, tht: float, psi: float):
    """FGQuaternion::InitializeFromEulerAngles in Python floats (math = the C
    runtime's sin/cos, which is what the JSBSim build uses; torch's vectorised
    trig differs in the last bit for a few % of arguments)."""
    thtd2 = 0.5 * tht; psid2 = 0.5 * psi; phid2 = 0.5 * phi
    Sthtd2 = math.sin(thtd2); Spsid2 = math.sin(psid2); Sphid2 = math.sin(phid2)
    Cthtd2 = math.cos(thtd2); Cpsid2 = math.cos(psid2); Cphid2 = math.cos(phid2)
    Cphid2Cthtd2 = Cphid2 * Cthtd2
    Cphid2Sthtd2 = Cphid2 * Sthtd2
    Sphid2Sthtd2 = Sphid2 * Sthtd2
    Sphid2Cthtd2 = Sphid2 * Cthtd2
    q = [Cphid2Cthtd2 * Cpsid2 + Sphid2Sthtd2 * Spsid2,
         Sphid2Cthtd2 * Cpsid2 - Cphid2Sthtd2 * Spsid2,
         Cphid2Sthtd2 * Cpsid2 + Sphid2Cthtd2 * Spsid2,
         Cphid2Cthtd2 * Spsid2 - Sphid2Sthtd2 * Cpsid2]
    norm = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if norm == 0.0 or abs(norm - 1.000) < 1e-10:
        return q
    r = 1.0 / norm
    return [x * r for x in q]


def _scalar_quat_euler(q):
    """FGQuaternion::ComputeDerivedUnconditional -> FGMatrix33::GetEuler, Python floats."""
    q0, q1, q2, q3 = q
    q0q0 = q0 * q0; q1q1 = q1 * q1; q2q2 = q2 * q2; q3q3 = q3 * q3
    q0q1 = q0 * q1; q0q2 = q0 * q2; q0q3 = q0 * q3
    q1q2 = q1 * q2; q1q3 = q1 * q3; q2q3 = q2 * q3
    m11 = q0q0 + q1q1 - q2q2 - q3q3
    m12 = 2.0 * (q1q2 + q0q3)
    m13 = 2.0 * (q1q3 - q0q2)
    m22 = q0q0 - q1q1 + q2q2 - q3q3
    m23 = 2.0 * (q2q3 + q0q1)
    m32 = 2.0 * (q2q3 - q0q1)
    m33 = q0q0 - q1q1 - q2q2 + q3q3
    if m13 <= -1.0:
        return [math.atan2(-m32, m22), 0.5 * math.pi, 0.0]
    if m13 >= 1.0:
        return [math.atan2(-m32, m22), -0.5 * math.pi, 0.0]
    psi = math.atan2(m12, m11)
    if psi < 0.0:
        psi += 2 * math.pi
    return [math.atan2(m23, m33), math.asin(-m13), psi]


def ic_local_quaternion(psi_deg: float, theta_deg: float = 0.0, phi_deg: float = 0.0):
    """FGInitialCondition orientation after HostPlant's writes ic/psi-true-deg,
    ic/theta-deg, ic/phi-deg (in that order; arena/host_plant.py:341-343).
    Start: FGQuaternion(0,0,0) (FGInitialCondition.cpp:137); each write is
    SetEulerAngleRadIC (FGInitialCondition.cpp:453-463): Euler angles of the
    current quaternion, replace one, rebuild.  degtorad = M_PI/180
    (FGJSBBase.h:297).  CPU, Python floats; returns a list of 4 floats."""
    degtorad = math.pi / 180.
    q = _scalar_euler_quat(0.0, 0.0, 0.0)
    for idx, deg in ((2, psi_deg), (1, theta_deg), (0, phi_deg)):
        e = _scalar_quat_euler(q)
        e[idx] = deg * degtorad
        q = _scalar_euler_quat(e[0], e[1], e[2])
    return q


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    """FGQuaternion::operator*(FGQuaternion) (FGQuaternion.h:406-411)."""
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack((a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0), dim=-1)


def q_eci_at_ic(r_ic: Tensor, q_local_ic: Tensor) -> Tensor:
    """FGPropagate::SetInitialState (FGPropagate.cpp:148-165) with epa = 0
    (FGInitialCondition.cpp:128): Ti2ec = I, Ti2l = Tec2l(location_ic),
    qAttitudeECI = Ti2l.GetQuaternion() * qAttitudeLocal.  r_ic = ECI = ECEF
    position after run_ic; Tec2l uses no trig, so this is exact."""
    Tec2l = location(r_ic)["Tec2l"]
    one = torch.ones_like(r_ic[..., 0]); zero = torch.zeros_like(one)
    Ti2ec = mat(one, zero, zero, -zero, one, zero, zero, zero, one)
    Ti2l = mm(Tec2l, Ti2ec)
    return quat_mul(matrix_quat(Ti2l), q_local_ic)


def q_eci_row0(r_ic: Tensor, q_local_ic: Tensor, pqri_ic: Tensor, dt: float = DT_HOSTPLANT) -> Tensor:
    """ECI quaternion of row 0: HostPlant's first run() integrates the IC
    quaternion once (eRectEuler + Normalize) with the run_ic body rates."""
    q_ic = q_eci_at_ic(r_ic, q_local_ic)
    return quat_normalize(q_ic + quat_dot(q_ic, pqri_ic) * dt)


def q_eci_chain(q0: Tensor, pqri_rows: Tensor, dt: float = DT_HOSTPLANT) -> Tensor:
    """Exact ECI quaternion of every recorded row: q_k = Normalize(q_{k-1} +
    dt*QDot(q_{k-1}, PQRi_{k-1})), PQRi_{k-1} = recorded velocities/[pqr]i-rad_sec.
    Only + * / sqrt, so bit-identical to JSBSim given an exact q0.
    q0 (B,4), pqri_rows (N,B,3) -> (N,B,4)."""
    out = [q0]
    q = q0
    for k in range(1, pqri_rows.shape[0]):
        q = quat_normalize(q + quat_dot(q, pqri_rows[k - 1]) * dt)
        out.append(q)
    return torch.stack(out, 0)


def state_from_rows(row: Dict[str, Tensor], row_m1: Dict[str, Tensor], row_m2: Dict[str, Tensor],
                    q_i: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """State at row k (input for computing row k+1) from recorded values of
    rows k, k-1, k-2 (valid for k >= 2; for k = 0, 1 see
    ``state_at_row0`` / the report: the history then holds run_ic values).
    Each ``row*`` maps property name -> (B,) tensor."""
    def v3(r, fmt, axes):
        return vec(*(r[fmt.format(a)] for a in axes))
    r_i = v3(row, "position/eci-{}-ft", "xyz")
    euler = v3(row, "attitude/{}-rad", ("phi", "theta", "psi"))
    if q_i is None:
        q_i = q_eci_from_euler(r_i, row["position/epa-rad"], euler)
    mass = row["inertia/mass-slugs"]
    return {
        "r_i": r_i,
        "v_i": v3(row, "velocities/eci-{}-fps", "xyz"),
        "q_i": q_i,
        "pqri": v3(row, "velocities/{}i-rad_sec", "pqr"),
        "epa": row["position/epa-rad"],
        "pqridot": v3(row, "accelerations/{}idot-rad_sec2", "pqr"),
        "uvwidot": v3(row, "accelerations/{}idot-ft_sec2", "uvw"),
        "uvwidot_h1": v3(row_m1, "accelerations/{}idot-ft_sec2", "uvw"),
        "vi_h1": v3(row_m1, "velocities/eci-{}-fps", "xyz"),
        "vi_h2": v3(row_m2, "velocities/eci-{}-fps", "xyz"),
        "body_accel": vdiv(v3(row, "forces/fb{}-total-lbs", "xyz"), mass),
    }


def state_at_row0(row0: Dict[str, Tensor], vi_ic: Optional[Tensor] = None,
                  uvwidot_ic: Optional[Tensor] = None, q_i: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """State at row 0 (HostPlant just built).  The history then is
    dqInertialVelocity = [Vi_ic, Vi_ic, ...] and dqUVWidot = [a_ic, ...]
    (FGFDMExec::RunIC -> FGPropagate::InitializeDerivatives, FGPropagate.cpp:190-196;
    HostPlant's first run() pushed Vi_ic / a_ic once more).  Vi_ic and a_ic
    (ECI velocity and UVWidot right after run_ic) have no property in row 0:

    * exact: pass them (read velocities/eci-*-fps and accelerations/[uvw]idot-ft_sec2
      right after fdm.run_ic(); selfplay/gpu/ref_record_eom_ic.py does that);
    * otherwise they are guessed as Vi_0 - dt*a_0 and a_0 (wrong by up to
      ~0.1 ft/s on row 1, see the report) -- do not use that for parity work.

    q_i: exact ECI quaternion of row 0 (``q_eci_row0``); if None it is rebuilt
    from the Euler angles (a few ulp off, much worse near theta = +-90 deg)."""
    st = state_from_rows(row0, row0, row0, q_i=q_i)
    if uvwidot_ic is None:
        uvwidot_ic = st["uvwidot"]
    if vi_ic is None:
        vi_ic = st["v_i"] - st["uvwidot"] * DT_HOSTPLANT
    st["uvwidot_h1"] = uvwidot_ic
    st["vi_h1"] = vi_ic
    st["vi_h2"] = vi_ic
    return st
