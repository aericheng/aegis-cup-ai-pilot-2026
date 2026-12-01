"""F-16 flight control system (JSBSim 1.3.1 ``<flight_control name="F-16 FC">``),
batched in PyTorch float64.

Algorithm ported from JSBSim 1.3.1 (LGPL 2.1), read from the official sources
in ``selfplay/out/gpu/ref/jsbsim-1.3.1/src``:

- ``models/FGFCS.cpp``            Run() (cmd->pos copies, channel order), bind()
                                    (tied rad/deg/norm/mag surface families)
- ``models/FGFCSChannel.h``        Execute() (components in XML order)
- ``models/flight_control/FGFCSComponent.cpp``  dt captured at construction,
                                    output nodes (<output> first, then name), Clip()
- ``models/flight_control/FGSummer.cpp``, ``FGGain.cpp`` (pure_gain,
  scheduled_gain, aerosurface_scale), ``FGSwitch.cpp`` (+ ``math/FGCondition.cpp``),
  ``FGKinemat.cpp``, ``FGPID.cpp``, ``FGFCSFunction.cpp`` (+ ``math/FGFunction.cpp``)
- ``math/FGTable.cpp``             GetValue(double) (1-D lookup, clamped ends)
- ``FGJSBBase.h``                  EqualToRoundoff, Constrain, radtodeg/degtorad

The component list, gains, tables, detents and switch tests are parsed at run
time from the installed jsbsim package's ``aircraft/f16/f16.xml``; no table or
coefficient of that file is copied here.

Interface: pure function + explicit state::

    fcs = F16FCS()
    state = fcs.init_state_from_row(X_row, cols)          # or fcs.zero_state(B)
    new_state, out = fcs.step(state, inputs)

``inputs`` maps every name in ``fcs.external_inputs`` to a (B,) float64 tensor
(see ``fcs.input_timing`` for which simulation step each one must come from when
wiring into the full aircraft). ``out`` maps every FCS-owned property name
(115 ``fcs/*`` names plus ``gear/gear-pos-norm``) to a (B,) tensor.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import num

Tensor = torch.Tensor

# FGJSBBase.h:296-297
RADTODEG = 180.0 / math.pi
DEGTORAD = math.pi / 180.0
# FGJSBBase.h:257-260 (double version): eps = 2*DBL_EPSILON
_EQ_EPS = 2.0 * 2.220446049250313e-16

# JSBSim default FDMExec dt (FGFDMExec constructor, 1/120 s). FGFCSComponent
# stores fcs->GetChannelDeltaT() at construction (FGFCSComponent.cpp:59), and
# HostPlant calls set_dt(1/60) only after load_model, so every component keeps
# 1/120 s for the whole run.
COMPONENT_DT = 1.0 / 120.0

# FGFCS::bind (FGFCS.cpp:732-764): tied surface families. key -> (rad, deg, norm, mag)
_TIED = {
    "left-aileron": ("fcs/left-aileron-pos-rad", "fcs/left-aileron-pos-deg",
                     "fcs/left-aileron-pos-norm", "fcs/mag-left-aileron-pos-rad"),
    "right-aileron": ("fcs/right-aileron-pos-rad", "fcs/right-aileron-pos-deg",
                      "fcs/right-aileron-pos-norm", "fcs/mag-right-aileron-pos-rad"),
    "elevator": ("fcs/elevator-pos-rad", "fcs/elevator-pos-deg",
                 "fcs/elevator-pos-norm", "fcs/mag-elevator-pos-rad"),
    "rudder": ("fcs/rudder-pos-rad", "fcs/rudder-pos-deg",
               "fcs/rudder-pos-norm", "fcs/mag-rudder-pos-rad"),
    "flap": ("fcs/flap-pos-rad", "fcs/flap-pos-deg", "fcs/flap-pos-norm", None),
    "speedbrake": ("fcs/speedbrake-pos-rad", "fcs/speedbrake-pos-deg",
                   "fcs/speedbrake-pos-norm", "fcs/mag-speedbrake-pos-rad"),
    "spoiler": ("fcs/spoiler-pos-rad", "fcs/spoiler-pos-deg",
                "fcs/spoiler-pos-norm", "fcs/mag-spoiler-pos-rad"),
}
_TIED_LOOKUP = {}
for _fam, _names in _TIED.items():
    for _form, _n in zip(("rad", "deg", "norm", "mag"), _names):
        if _n is not None:
            _TIED_LOOKUP[_n] = (_fam, _form)

# FGFCS::Run (FGFCS.cpp:163-166): pos = cmd before the channels run.
_POS_FROM_CMD = (
    ("fcs/throttle-pos-norm", "fcs/throttle-cmd-norm"),
    ("fcs/mixture-pos-norm", "fcs/mixture-cmd-norm"),
    ("fcs/advance-pos-norm", "fcs/advance-cmd-norm"),
    ("fcs/feather-pos-norm", "fcs/feather-cmd-norm"),
)

# Properties tied by FGFCS::bind / bindThrottle that are pure commands (set by
# the user, never by the FCS): they are inputs and are echoed in the output.
_FCS_COMMAND_PROPS = (
    "fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm",
    "fcs/flap-cmd-norm", "fcs/speedbrake-cmd-norm", "fcs/spoiler-cmd-norm",
    "fcs/pitch-trim-cmd-norm", "fcs/roll-trim-cmd-norm", "fcs/yaw-trim-cmd-norm",
    "fcs/left-brake-cmd-norm", "fcs/right-brake-cmd-norm", "fcs/center-brake-cmd-norm",
    "fcs/wing-fold-pos-norm",
    "fcs/throttle-cmd-norm", "fcs/mixture-cmd-norm", "fcs/advance-cmd-norm",
    "fcs/feather-cmd-norm",
)

# Which simulation step each external input must come from, measured on the
# reference data (selfplay/out/gpu/port/fcs.md section 2): "this" = the value
# after the previous Propagate of the current step (= the recorded row k for
# the row-k output), "prev" = the value recorded at row k-1 (models that run
# after the FCS in FGFDMExec's order: Auxiliary, Accelerations), "cmd" = the
# command written before this step's run().
INPUT_TIMING = {
    "velocities/vc-kts": "prev",
    "velocities/mach": "prev",
    "velocities/vg-fps": "prev",
    "velocities/p-aero-rad_sec": "prev",
    "velocities/q-aero-rad_sec": "prev",
    "velocities/r-aero-rad_sec": "prev",
    "aero/alpha-rad": "prev",
    "aero/alpha-deg": "prev",
    "accelerations/n-pilot-z-norm": "prev",
    "accelerations/n-pilot-y-norm": "prev",
    "attitude/pitch-rad": "this",
    "attitude/roll-rad": "this",
    # FGPropagate-tied (FGPropagate.cpp:835-836), like pitch/roll; the data
    # cannot tell (no branch they gate flips differently), so set by source.
    "velocities/u-fps": "this",
    "velocities/v-fps": "this",
}


def default_xml_path() -> Path:
    import jsbsim  # the installed package (the HostPlant's f16.xml)
    return Path(jsbsim.get_default_root_dir()) / "aircraft" / "f16" / "f16.xml"


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------

def _num(text: str) -> Optional[float]:
    try:
        return float(text.strip())
    except ValueError:
        return None


class _Param:
    """FGParameterValue: a number or a (possibly '-'-signed) property."""

    __slots__ = ("value", "prop", "sign")

    def __init__(self, text: str):
        text = text.strip()
        v = _num(text)
        if v is not None:
            self.value, self.prop, self.sign = v, None, 1.0
        else:
            self.value = None
            if text.startswith("-"):
                self.prop, self.sign = text[1:], -1.0
            else:
                self.prop, self.sign = text, 1.0

    def refs(self) -> List[str]:
        return [self.prop] if self.prop else []


class _Cond:
    """FGCondition (math/FGCondition.cpp)."""

    OPS = {"!=": "ne", "<": "lt", "<=": "le", "==": "eq", ">": "gt", ">=": "ge",
           "EQ": "eq", "GE": "ge", "GT": "gt", "LE": "le", "LT": "lt", "NE": "ne",
           "eq": "eq", "ge": "ge", "gt": "gt", "le": "le", "lt": "lt", "ne": "ne"}

    def __init__(self, elem: Optional[ET.Element] = None, line: Optional[str] = None):
        self.subs: List[_Cond] = []
        self.leaf = None
        if line is not None:
            toks = line.split()
            if len(toks) != 3:
                raise ValueError(f"invalid conditional test: {line!r}")
            p1 = _Param(toks[0])
            if p1.prop is None:
                raise ValueError(f"first term must be a property: {line!r}")
            if toks[1] not in self.OPS:
                raise ValueError(f"unknown comparison {toks[1]!r}")
            self.leaf = (p1, self.OPS[toks[1]], _Param(toks[2]))
            return
        logic = elem.get("logic", "")
        if logic == "":
            self.logic = "AND"  # FGCondition.cpp:71
        elif logic in ("AND", "OR"):
            self.logic = logic
        else:
            raise ValueError(f"unrecognized logic {logic!r}")
        for ln in (elem.text or "").split("\n"):
            ln = ln.strip()
            if ln:
                self.subs.append(_Cond(line=ln))
        for child in elem:
            if child.tag != elem.tag:
                raise ValueError(f"unrecognized tag {child.tag!r} in condition")
            self.subs.append(_Cond(elem=child))
            for ln in (child.tail or "").split("\n"):
                ln = ln.strip()
                if ln:
                    self.subs.append(_Cond(line=ln))
        if not self.subs:
            raise ValueError("empty conditional")

    def refs(self) -> List[str]:
        if self.leaf is not None:
            return self.leaf[0].refs() + self.leaf[2].refs()
        out = []
        for s in self.subs:
            out += s.refs()
        return out


class _Table1D:
    """FGTable 1-D (math/FGTable.cpp:598-622)."""

    def __init__(self, elem: ET.Element):
        ivs = elem.findall("independentVar")
        if len(ivs) != 1:
            raise NotImplementedError("only 1-D tables are used by the F-16 FCS")
        lk = ivs[0].get("lookup", "row")
        if lk not in ("", "row", "axis1"):
            raise NotImplementedError(f"lookup={lk!r}")
        self.prop = ivs[0].text.strip()
        vals = [float(t) for t in elem.find("tableData").text.split()]
        if len(vals) % 2:
            raise ValueError("1-D tableData must have two columns")
        self.x = vals[0::2]
        self.y = vals[1::2]
        for a, b in zip(self.x, self.x[1:]):
            if not b > a:
                raise ValueError("table breakpoints must increase")


class _Func:
    """Minimal FGFunction evaluator (math/FGFunction.cpp) for the operations
    the F-16 FCS uses; anything else raises."""

    def __init__(self, elem: ET.Element):
        self.op = elem.tag
        self.args: List = []
        if self.op == "property":
            self.prop = _Param(elem.text)
            return
        if self.op == "value":
            self.const = float(elem.text)
            return
        if self.op not in ("function", "product", "sum", "cos", "sin", "difference"):
            raise NotImplementedError(f"fcs_function operation <{self.op}>")
        self.args = [_Func(c) for c in elem if c.tag != "description"]
        if self.op == "function" and len(self.args) != 1:
            raise ValueError("<function> must have exactly one child")

    def refs(self) -> List[str]:
        if self.op == "property":
            return self.prop.refs()
        out = []
        for a in self.args:
            out += a.refs()
        return out


class _Comp:
    pass


def _parse_component(el: ET.Element) -> _Comp:
    c = _Comp()
    c.kind = el.tag
    c.name = el.get("name")
    if "/" not in c.name:
        raise NotImplementedError("legacy component names (no '/') are not used by f16")
    c.inputs = []  # list of _Param (property, sign)
    for ie in el.findall("input"):
        p = _Param(ie.text)
        if p.prop is None:
            raise ValueError("input must be a property")
        c.inputs.append(p)
    # FGFCSComponent ctor pushes <output> nodes first, then bind() adds the
    # name node (FGFCSComponent.cpp:129-147, 303-327).
    c.outputs = [oe.text.strip() for oe in el.findall("output")] + [c.name]
    if el.find("delay") is not None:
        raise NotImplementedError("<delay> is not used by the F-16 FCS")
    ce = el.find("clipto")
    c.clip = None
    if ce is not None:
        if ce.get("type") == "cyclic":
            raise NotImplementedError("cyclic clip")
        c.clip = (_Param(ce.find("min").text), _Param(ce.find("max").text))
    k = c.kind
    if k == "summer":
        b = el.find("bias")
        c.bias = float(b.text) if b is not None else 0.0
    elif k in ("pure_gain", "scheduled_gain", "aerosurface_scale"):
        g = el.find("gain")
        c.gain = _Param(g.text) if g is not None else _Param("1.0")
        if k == "scheduled_gain":
            c.table = _Table1D(el.find("table"))
        if k == "aerosurface_scale":
            c.in_min, c.in_max = -1.0, 1.0  # FGGain.cpp:58-59
            d = el.find("domain")
            if d is not None and d.find("max") is not None and d.find("min") is not None:
                c.in_max = float(d.find("max").text)
                c.in_min = float(d.find("min").text)
            r = el.find("range")
            c.out_max = float(r.find("max").text)
            c.out_min = float(r.find("min").text)
            c.zero_centered = True
            z = el.find("zero_centered")
            if z is not None and z.text.strip() in ("0", "false"):
                c.zero_centered = False
    elif k == "switch":
        c.tests = []  # (cond or None for default, _Param)
        d = el.find("default")
        if d is not None:
            c.tests.append((None, _Param(d.get("value"))))
        for te in el.findall("test"):
            c.tests.append((_Cond(elem=te), _Param(te.get("value"))))
    elif k == "kinematic":
        c.do_scale = el.find("noscale") is None
        c.detents, c.times = [], []
        for s in el.find("traverse").findall("setting"):
            c.detents.append(float(s.find("position").text))
            c.times.append(float(s.find("time").text))
        if len(c.detents) <= 1:
            raise ValueError("kinematic needs > 1 setting")
    elif k == "pid":
        if el.get("type", "") == "standard":
            raise NotImplementedError("standard-form pid is not used by f16")
        c.kp = _Param(el.find("kp").text) if el.find("kp") is not None else _Param("0")
        kie = el.find("ki")
        if kie is not None:
            itype = kie.get("type", "")
            # FGPID.cpp:77-88: no/unknown type -> Adams-Bashforth 2
            c.int_type = {"rect": "rect", "trap": "trap", "ab2": "ab2", "ab3": "ab3"}.get(itype, "ab2")
            c.ki = _Param(kie.text)
        else:
            c.int_type, c.ki = "none", _Param("0")
        c.kd = _Param(el.find("kd").text) if el.find("kd") is not None else _Param("0")
        if el.find("pvdot") is not None:
            raise NotImplementedError("<pvdot> is not used by f16")
        te = el.find("trigger")
        c.trigger = _Param(te.text) if te is not None else None
    elif k == "fcs_function":
        c.func = _Func(el.find("function"))
    else:
        raise NotImplementedError(f"FCS component <{k}> is not used by the F-16 FCS")
    return c


def _comp_refs(c: _Comp) -> List[str]:
    out = [p.prop for p in c.inputs]
    if c.clip:
        out += c.clip[0].refs() + c.clip[1].refs()
    k = c.kind
    if k in ("pure_gain", "scheduled_gain", "aerosurface_scale"):
        out += c.gain.refs()
        if k == "scheduled_gain":
            out.append(c.table.prop)
    elif k == "switch":
        for cond, val in c.tests:
            out += val.refs()
            if cond is not None:
                out += cond.refs()
    elif k == "pid":
        for p in (c.kp, c.ki, c.kd):
            out += p.refs()
        if c.trigger is not None:
            out += c.trigger.refs()
    elif k == "fcs_function":
        out += c.func.refs()
    elif k == "kinematic":
        out.append(c.outputs[0])  # FGKinemat::Run reads OutputNodes[0]
    return out


# ---------------------------------------------------------------------------
# The FCS
# ---------------------------------------------------------------------------

class F16FCS:
    def __init__(self, xml_path: Optional[Path] = None, device="cpu",
                 dt: float = COMPONENT_DT, dtype: torch.dtype = torch.float64):
        self.device = torch.device(device)
        self.dtype = dtype
        self._kin_tabs: Dict[int, Tuple[Tensor, Tensor]] = {}
        self.dt = float(dt)
        self.xml_path = Path(xml_path) if xml_path else default_xml_path()
        root = ET.parse(self.xml_path).getroot()
        fc = root.find("flight_control")
        self.interface_props = [p.text.strip() for p in fc.findall("property")]
        self.channels: List[Tuple[str, List[_Comp]]] = []
        for ch in fc.findall("channel"):
            if ch.get("execute") or ch.get("execrate") not in (None, "", "1", "0"):
                raise NotImplementedError("channel execute/execrate not used by f16")
            comps = [_parse_component(e) for e in ch]
            self.channels.append((ch.get("name"), comps))
        self.components = [c for _, cs in self.channels for c in cs]

        written = set(p for p, _ in _POS_FROM_CMD)
        for c in self.components:
            written.update(c.outputs)
        for n in list(written):
            if n in _TIED_LOOKUP:
                fam = _TIED[_TIED_LOOKUP[n][0]]
                written.update(x for x in fam if x is not None)
        # Externally supplied properties (read before / without being written)
        ext = set(self.interface_props) | set(_FCS_COMMAND_PROPS)
        for c in self.components:
            for r in _comp_refs(c):
                if r not in written:
                    ext.add(r)
        ext -= {p for p, _ in _POS_FROM_CMD}
        self.external_inputs = sorted(ext)
        self.input_timing = dict(INPUT_TIMING)

        # Kinematic state: the property each kinematic reads back (OutputNodes[0]).
        self.kinematic_state_props = [c.outputs[0] for c in self.components if c.kind == "kinematic"]
        # Properties written by nothing in a step but owned by the FCS (tied
        # family members never set, e.g. right-aileron-pos-norm) and the tied
        # forms that a write does not refresh: carried in the state.
        tied_all = [n for fam in _TIED.values() for n in fam if n is not None]
        self.carried_props = sorted(set(self.kinematic_state_props) | set(tied_all))
        self.pids = [c for c in self.components if c.kind == "pid"]
        out_names = list(dict.fromkeys(
            list(_FCS_COMMAND_PROPS) + [p for p, _ in _POS_FROM_CMD] + tied_all
            + list(self.interface_props)
            + [n for n in self.external_inputs if n.startswith("fcs/")]
            + [o for c in self.components for o in c.outputs]))
        self.output_names = out_names

    # ----- helpers -----------------------------------------------------
    def _t(self, v, like: Tensor) -> Tensor:
        return torch.full_like(like, float(v))

    def _get(self, env: Dict[str, Tensor], name: str) -> Tensor:
        try:
            return env[name]
        except KeyError:
            raise KeyError(f"FCS property {name!r} has no value (missing input/state)") from None

    def _pval(self, env, p: _Param, like: Tensor) -> Tensor:
        if p.prop is None:
            return self._t(p.value, like)
        v = self._get(env, p.prop)
        return v * p.sign if p.sign != 1.0 else v

    def _set(self, env, name: str, v: Tensor) -> None:
        """Property write, honouring FGFCS's tied setters (FGFCS.cpp:186-315)."""
        if name in _TIED_LOOKUP:
            fam, form = _TIED_LOOKUP[name]
            rad_n, deg_n, norm_n, mag_n = _TIED[fam]
            if form == "rad":
                env[rad_n] = v
                env[deg_n] = v * RADTODEG
            elif form == "deg":
                env[rad_n] = v * DEGTORAD
                env[deg_n] = v
            elif form == "norm":
                env[norm_n] = v
            else:
                raise ValueError(f"{name} is read-only")
            if mag_n is not None:
                env[mag_n] = torch.abs(env[rad_n])
        else:
            env[name] = v

    @staticmethod
    def _constrain(lo: Tensor, x: Tensor, hi: Tensor) -> Tensor:
        # FGJSBBase::Constrain: value<min ? min : (value>max ? max : value)
        return torch.where(x < lo, lo, torch.where(x > hi, hi, x))

    def _clip(self, env, c: _Comp, out: Tensor) -> Tensor:
        if c.clip is None:
            return out
        lo = self._pval(env, c.clip[0], out)
        hi = self._pval(env, c.clip[1], out)
        # FGFCSComponent::Clip: range < 0 -> clipping ignored
        clipped = self._constrain(lo, out, hi)
        return torch.where(hi - lo < 0.0, out, clipped)

    def _cond(self, env, cond: _Cond, like: Tensor) -> Tensor:
        if cond.leaf is not None:
            p1, op, p2 = cond.leaf
            a = self._pval(env, p1, like)
            b = self._pval(env, p2, like)
            return {"eq": torch.eq, "ne": torch.ne, "gt": torch.gt, "ge": torch.ge,
                    "lt": torch.lt, "le": torch.le}[op](a, b)
        res = [self._cond(env, s, like) for s in cond.subs]
        out = res[0]
        for r in res[1:]:
            out = (out & r) if cond.logic == "AND" else (out | r)
        return out

    def _table(self, env, tab: _Table1D, like: Tensor) -> Tensor:
        key = self._get(env, tab.prop)
        x, y = tab.x, tab.y
        n = len(x)
        # interior: first r (1-based, r>=2) with x[r] >= key  (FGTable.cpp:611-612)
        res = torch.full_like(key, float(y[0]))
        found = torch.zeros_like(key, dtype=torch.bool)
        for r in range(1, n):
            hit = (~found) & (x[r] >= key)
            x0, y0 = x[r - 1], y[r - 1]
            factor = (key - x0) / (x[r] - x0)
            val = factor * (y[r] - y0) + y0
            res = torch.where(hit, val, res)
            found = found | hit
        # NaN key: the C++ loop stops at r=2 (NaN comparisons false)
        x0, y0 = x[0], y[0]
        nan_val = ((key - x0) / (x[1] - x0)) * (y[1] - y0) + y0
        res = torch.where(found, res, nan_val)
        res = torch.where(key >= x[n - 1], self._t(y[n - 1], key), res)
        res = torch.where(key <= x[0], self._t(y[0], key), res)
        return res

    def _func(self, env, f: _Func, like: Tensor) -> Tensor:
        op = f.op
        if op == "property":
            return self._pval(env, f.prop, like)
        if op == "value":
            return self._t(f.const, like)
        if op == "function":
            return self._func(env, f.args[0], like)
        vals = [self._func(env, a, like) for a in f.args]
        if op == "product":
            t = self._t(1.0, like)
            for v in vals:
                t = t * v
            return t
        if op == "sum":
            t = self._t(0.0, like)
            for v in vals:
                t = t + v
            return t
        if op == "difference":
            t = vals[0]
            for v in vals[1:]:
                t = t - v
            return t
        if op == "cos":
            return num.cos(vals[0])
        if op == "sin":
            return num.sin(vals[0])
        raise NotImplementedError(op)

    def _kinematic(self, c: _Comp, inp: Tensor, out: Tensor) -> Tensor:
        """FGKinemat::Run (FGKinemat.cpp:94-155), trim status false."""
        d, T = c.detents, c.times
        n = len(d)
        if c.do_scale:
            inp = inp * d[-1]
        front = self._t(d[0], inp)
        back = self._t(d[-1], inp)
        inp = self._constrain(front, inp, back)
        dt0 = self._t(self.dt, inp)
        active = torch.ones_like(inp, dtype=torch.bool)
        # Each pass either finishes or moves Output onto the next detent, so
        # n passes cover every possible traverse (n-1 intervals + the final one).
        for _ in range(n + 1):
            eq = torch.abs(inp - out) <= _EQ_EPS * torch.maximum(torch.abs(inp), torch.abs(out))
            active = active & (dt0 > 0.0) & (~eq)
            # early exit needs a host sync; fast mode runs the fixed n+1 passes
            # (a pass with no active element changes nothing, so the result is the same)
            if not num.is_fast() and not bool(active.any()):
                break
            down = inp < out
            # for (ind = 1; (In<Out) ? D[ind] < Out : D[ind] <= Out; ++ind)
            ind = torch.ones_like(inp, dtype=torch.long)
            for j in range(1, n - 1):
                cont = torch.where(down, d[j] < out, d[j] <= out)
                ind = torch.where(cont & (ind == j), ind + 1, ind)
            key = id(c)
            if key not in self._kin_tabs or self._kin_tabs[key][0].device != inp.device                     or self._kin_tabs[key][0].dtype != inp.dtype:
                self._kin_tabs[key] = (torch.tensor(d, dtype=inp.dtype, device=inp.device),
                                       torch.tensor(T, dtype=inp.dtype, device=inp.device))
            dt_tab, T_tab = self._kin_tabs[key]
            d_hi = dt_tab[ind]
            d_lo = dt_tab[ind - 1]
            t_i = T_tab[ind]
            instant = t_i <= 0.0
            rate = (d_hi - d_lo) / torch.where(instant, torch.ones_like(t_i), t_i)
            this_in = self._constrain(d_lo, inp, d_hi)
            this_dt = torch.abs((this_in - out) / rate)
            partial = dt0 < this_dt
            step = dt0 * rate
            moved = torch.where(out < inp, out + step, out - step)
            new_out = torch.where(partial, moved, this_in)
            new_out = torch.where(instant, inp, new_out)
            new_dt0 = torch.where(partial, dt0 - dt0, dt0 - this_dt)
            out = torch.where(active, new_out, out)
            dt0 = torch.where(active & ~instant, new_dt0, dt0)
            active = active & ~instant
        return out

    # ----- state -------------------------------------------------------
    def build_time_pid_state(self, batch: int) -> Dict[str, Dict[str, Tensor]]:
        """The pid hidden state the HostPlant build leaves behind, derived from
        reading FGFDMExec::RunIC / FGFCS / FGPID (fcs.md section 4):

        run_ic() runs the models twice with the integration suspended; on the
        first pass (FGFDMExec::Initialize) the FCS runs before Auxiliary has
        ever run, so velocities/vc-kts = 0 and every trigger switch outputs 0
        (vc < 20/5/10 kt): each pid integrates once with Input_prev = 0. All
        Auxiliary/Accelerations-derived inputs (p, q, r, n-pilot-*, alpha) are
        still 0 on that pass and attitude is the IC (theta = phi = 0), so
        roll-trim-error = 0, yaw-trim-error = 0 and pitch-trim-error =
        0 + 0 - 0.020*(0 - cos0*cos0) = 0.020. From the second pass on vc is
        the IC's 340 kt and the triggers are 1, so I never changes again until
        a trigger is 0 in flight.  I = Ki*dt*(1.5*In - 0.5*0).

        Computed here by running one FCS pass from the zero state with every
        external input = 0 (that first pass). Valid when the IC CAS is above
        every trigger threshold (20 kt), as in HostPlant (340 kt).
        """
        z = torch.zeros(batch, dtype=self.dtype, device=self.device)
        first_pass = {n: z.clone() for n in self.external_inputs}
        st, _ = self.step(self.zero_state(batch), first_pass)
        return st["pid_I"]

    def init_state_from_row(self, X_row, cols: Sequence[str],
                            pid_I: Optional[Dict[str, Tensor]] = None,
                            X_prev_row=None) -> Dict[str, Dict[str, Tensor]]:
        """State after the row ``X_row`` (shape (B, ncols) or (ncols,)).

        - kinematic / carried properties: read from the row (exact).
        - pid Input_prev (and Input_prev2): the pid input property at the row
          (exact: fcs/roll-trim-error, fcs/pitch-trim-error, fcs/yaw-trim-error).
        - pid I_out_total: not a property. Priority: ``pid_I`` if given; else,
          with ``X_prev_row``, solved from Output = Kp*In + I + Kd*(In-In_prev)/dt
          where the output is not clipped; otherwise the build-time value
          (valid for any row reached without a trigger = 0 step).
        """
        X = torch.as_tensor(X_row, dtype=self.dtype, device=self.device)
        if X.dim() == 1:
            X = X[None]
        idx = {c: i for i, c in enumerate(cols)}
        B = X.shape[0]
        props = {}
        for n in self.carried_props:
            props[n] = X[:, idx[n]].clone()
        prev, prev2 = {}, {}
        for c in self.pids:
            prev[c.name] = X[:, idx[c.inputs[0].prop]].clone() * c.inputs[0].sign
            prev2[c.name] = torch.zeros(B, dtype=self.dtype, device=self.device)
        I = self.build_time_pid_state(B)
        if X_prev_row is not None and pid_I is None:
            Xp = torch.as_tensor(X_prev_row, dtype=self.dtype, device=self.device)
            if Xp.dim() == 1:
                Xp = Xp[None]
            for c in self.pids:
                inn = prev[c.name]
                inp = Xp[:, idx[c.inputs[0].prop]] * c.inputs[0].sign
                outv = X[:, idx[c.name]]
                kd = c.kd.value
                solved = outv - c.kp.value * inn - kd * ((inn - inp) / self.dt)
                ok = torch.ones_like(outv, dtype=torch.bool)
                if c.clip is not None:
                    ok = (outv > c.clip[0].value) & (outv < c.clip[1].value)
                I[c.name] = torch.where(ok, solved, I[c.name])
            for c in self.pids:
                prev2[c.name] = Xp[:, idx[c.inputs[0].prop]] * c.inputs[0].sign
        if pid_I is not None:
            I = {k: torch.as_tensor(v, dtype=self.dtype, device=self.device).reshape(B).clone()
                 for k, v in pid_I.items()}
        return {"props": props, "pid_I": I, "pid_prev": prev, "pid_prev2": prev2}

    def pid_I_history(self, X_traj, cols: Sequence[str]) -> Dict[str, Tensor]:
        """I_out_total after every row of one recorded trajectory, shape (T,).

        Uses only recorded properties: the pid input and the trigger switch
        output at each row (FGPID::Run, FGPID.cpp:154-212). Row 0 holds the
        build-time value; row k: reset if trigger < 0, then
        I += Ki*dt*delta(In_k, In_{k-1}) when |trigger| < 1e-6.
        """
        X = torch.as_tensor(X_traj, dtype=self.dtype, device=self.device)
        idx = {c: i for i, c in enumerate(cols)}
        T = X.shape[0]
        I0 = self.build_time_pid_state(1)
        res = {}
        for c in self.pids:
            inn = X[:, idx[c.inputs[0].prop]] * c.inputs[0].sign
            trig = X[:, idx[c.trigger.prop]] * c.trigger.sign if c.trigger is not None \
                else torch.zeros_like(inn)
            ki = c.ki.value
            prev = torch.cat([inn[:1] * 0.0, inn[:-1]])
            prev2 = torch.cat([inn[:2] * 0.0, inn[:-2]])[:T]
            if c.int_type == "ab2":
                delta = 1.5 * inn - 0.5 * prev
            elif c.int_type == "rect":
                delta = inn
            elif c.int_type == "trap":
                delta = 0.5 * (inn + prev)
            elif c.int_type == "ab3":
                delta = (23.0 * inn - 16.0 * prev + 5.0 * prev2) / 12.0
            else:
                delta = torch.zeros_like(inn)
            integ = torch.abs(trig) < 0.000001
            incr = torch.where(integ, ki * self.dt * delta, torch.zeros_like(inn))
            out = torch.empty_like(inn)
            cur = float(I0[c.name][0])
            # sequential (exact float order); only rows with a trigger <= 0 change I
            out[0] = cur
            changes = torch.nonzero(integ | (trig < 0.0)).flatten().tolist()
            last = 0
            incr_l = incr.tolist()
            trig_l = trig.tolist()
            for k in changes:
                if k == 0:
                    continue
                out[last + 1:k] = cur
                if trig_l[k] < 0.0:
                    cur = 0.0
                cur = cur + incr_l[k]
                out[k] = cur
                last = k
            out[last + 1:] = cur
            res[c.name] = out
        return res

    def zero_state(self, batch: int) -> Dict[str, Dict[str, Tensor]]:
        """All carried properties 0 (the values after FGFCS::InitModel / model
        load), pid state as after construction (I = Input_prev = 0)."""
        z = torch.zeros(batch, dtype=self.dtype, device=self.device)
        return {"props": {n: z.clone() for n in self.carried_props},
                "pid_I": {c.name: z.clone() for c in self.pids},
                "pid_prev": {c.name: z.clone() for c in self.pids},
                "pid_prev2": {c.name: z.clone() for c in self.pids}}

    # ----- one FGFCS::Run ----------------------------------------------
    def step(self, state, inputs: Dict[str, Tensor]):
        like = None
        env: Dict[str, Tensor] = {}
        for n in self.external_inputs:
            v = inputs[n] if n in inputs else None
            if v is None:
                raise KeyError(f"missing FCS input {n!r}")
            env[n] = v
            like = v
        for n, v in state["props"].items():
            if n not in env:
                env[n] = v
        # FGFCS::Run: ThrottlePos = ThrottleCmd, MixturePos = MixtureCmd, ...
        for pos, cmd in _POS_FROM_CMD:
            env[pos] = env[cmd]
        new_I, new_prev, new_prev2 = {}, {}, {}
        for c in self.components:
            k = c.kind
            if k == "summer":
                out = torch.zeros_like(like)
                for p in c.inputs:
                    out = out + self._pval(env, p, like)
                out = out + c.bias
            elif k == "pure_gain":
                x = self._pval(env, c.inputs[0], like)
                out = self._pval(env, c.gain, like) * x
            elif k == "scheduled_gain":
                x = self._pval(env, c.inputs[0], like)
                out = (self._pval(env, c.gain, like) * self._table(env, c.table, like)) * x
            elif k == "aerosurface_scale":
                x = self._pval(env, c.inputs[0], like)
                if c.zero_centered:
                    pos = (x / c.in_max) * c.out_max
                    neg = (x / c.in_min) * c.out_min if c.in_min != 0.0 else (x / 0.0) * c.out_min
                    out = torch.where(x == 0.0, torch.zeros_like(x), torch.where(x > 0, pos, neg))
                else:
                    out = c.out_min + ((x - c.in_min) / (c.in_max - c.in_min)) * (c.out_max - c.out_min)
                out = out * self._pval(env, c.gain, like)
            elif k == "switch":
                # FGSwitch::Run: tests in order; the first passing test wins;
                # the default is read when its entry is reached.
                out = torch.zeros_like(like)
                default = torch.zeros_like(like)
                decided = torch.zeros_like(like, dtype=torch.bool)
                for cond, val in c.tests:
                    v = self._pval(env, val, like)
                    if cond is None:
                        default = v
                    else:
                        ok = self._cond(env, cond, like) & ~decided
                        out = torch.where(ok, v, out)
                        decided = decided | ok
                out = torch.where(decided, out, default)
            elif k == "kinematic":
                x = self._pval(env, c.inputs[0], like)
                o = self._get(env, c.outputs[0])
                out = self._kinematic(c, x, o)
            elif k == "pid":
                x = self._pval(env, c.inputs[0], like)
                ip = state["pid_prev"][c.name]
                ip2 = state["pid_prev2"][c.name]
                I = state["pid_I"][c.name]
                dval = (x - ip) / self.dt
                test = self._pval(env, c.trigger, like) if c.trigger is not None else torch.zeros_like(x)
                integ = torch.abs(test) < 0.000001
                if c.int_type == "rect":
                    delta = x
                elif c.int_type == "trap":
                    delta = 0.5 * (x + ip)
                elif c.int_type == "ab2":
                    delta = 1.5 * x - 0.5 * ip
                elif c.int_type == "ab3":
                    delta = (23.0 * x - 16.0 * ip + 5.0 * ip2) / 12.0
                else:
                    delta = torch.zeros_like(x)
                delta = torch.where(integ, delta, torch.zeros_like(x))
                I = torch.where(test < 0.0, torch.zeros_like(I), I)
                I = I + self._pval(env, c.ki, like) * self.dt * delta
                out = self._pval(env, c.kp, like) * x + I + self._pval(env, c.kd, like) * dval
                new_I[c.name] = I
                new_prev2[c.name] = torch.where(test < 0.0, torch.zeros_like(ip), ip)
                new_prev[c.name] = x
            elif k == "fcs_function":
                out = self._func(env, c.func, like)
                if c.inputs:
                    out = out * self._pval(env, c.inputs[0], like)
            else:
                raise NotImplementedError(k)
            out = self._clip(env, c, out)
            for o in c.outputs:  # SetOutput: every output node, <output>s first
                self._set(env, o, out)
        outputs = {n: env[n] for n in self.output_names}
        new_state = {"props": {n: env[n] for n in self.carried_props},
                     "pid_I": new_I, "pid_prev": new_prev, "pid_prev2": new_prev2}
        return new_state, outputs
