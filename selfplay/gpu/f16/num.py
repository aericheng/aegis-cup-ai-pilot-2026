"""Shared numerics switch for the f16 batch port (6b-3).

The component modules call the elementary functions through this module so
that one process can run the same code in three numerical flavours:

    MODE = "torch"  (default; what the 6b-2 component tests use)
        torch.sin/cos/atan2/asin/atan/pow/exp/log/sqrt.  eom keeps its own
        switches (eom.TRIG_BACKEND, eom.EXACT_SQRT) exactly as before.
    MODE = "exact"  (F16Batch mode="exact"; CPU only)
        trig / pow / exp / log through numpy, which calls the same C runtime
        (UCRT) as the JSBSim 1.3.1 build on this machine; sqrt correctly
        rounded (eom.sqrt_cr).  Goal: bit-for-bit with JSBSim.
    MODE = "fast"   (F16Batch mode="fast"; CPU or CUDA)
        plain torch everywhere, plain torch.sqrt (IEEE on CUDA), and no
        data-dependent host synchronisation (fcs kinematic loops run a
        fixed number of passes).

``using(mode)`` is a context manager; F16Batch.step wraps each physics step
in it, so the switch is never left in a non-default state.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

Tensor = torch.Tensor

MODES = ("torch", "exact", "fast")
MODE = "torch"


@contextlib.contextmanager
def using(mode: str):
    global MODE
    if mode not in MODES:
        raise ValueError(f"unknown numerics mode {mode!r}")
    old = MODE
    MODE = mode
    try:
        yield
    finally:
        MODE = old


def is_exact() -> bool:
    return MODE == "exact"


def is_fast() -> bool:
    return MODE == "fast"


def _np(fn, *xs):
    """Apply numpy ufunc ``fn`` (C runtime) to CPU tensors; keeps dtype/device."""
    ref = None
    arrs = []
    for x in xs:
        if isinstance(x, Tensor):
            ref = x if ref is None else ref
            arrs.append(x.detach().cpu().numpy())
        else:
            arrs.append(x)
    with np.errstate(all="ignore"):   # unused torch.where branches may be NaN, as with torch
        out = getattr(np, fn)(*arrs)
    return torch.as_tensor(np.asarray(out), dtype=ref.dtype, device=ref.device)


def sin(x: Tensor) -> Tensor:
    return _np("sin", x) if MODE == "exact" else torch.sin(x)


def cos(x: Tensor) -> Tensor:
    return _np("cos", x) if MODE == "exact" else torch.cos(x)


def atan2(y: Tensor, x: Tensor) -> Tensor:
    if MODE == "exact":
        y, x = torch.broadcast_tensors(y, x)
        return _np("arctan2", y, x)
    return torch.atan2(y, x)


def asin(x: Tensor) -> Tensor:
    return _np("arcsin", x) if MODE == "exact" else torch.asin(x)


def atan(x: Tensor) -> Tensor:
    return _np("arctan", x) if MODE == "exact" else torch.atan(x)


def exp(x: Tensor) -> Tensor:
    return _np("exp", x) if MODE == "exact" else torch.exp(x)


def log(x: Tensor) -> Tensor:
    return _np("log", x) if MODE == "exact" else torch.log(x)


def pow(x, y) -> Tensor:
    """C pow(x, y); x and/or y tensors (python floats allowed for one side)."""
    if MODE == "exact":
        if isinstance(x, Tensor) and isinstance(y, Tensor):
            x, y = torch.broadcast_tensors(x, y)
        return _np("power", x, y)
    return torch.pow(x, y)


def sqrt(x: Tensor) -> Tensor:
    """sqrt for the modules that used torch.sqrt (aero, atmosphere, engine):
    correctly rounded in exact mode, torch.sqrt otherwise (unchanged)."""
    if MODE == "exact":
        from .eom import sqrt_cr
        return sqrt_cr(x)
    return torch.sqrt(x)


def sdiv(s: float, t: Tensor) -> Tensor:
    """C++ ``double / double`` with a constant numerator.  torch evaluates
    ``s / t`` as reciprocal(t) * s (Tensor.__rtruediv__), which is not
    correctly rounded (selfplay/out/gpu/port/eom.md section 6 point 2)."""
    return torch.full_like(t, s) / t
