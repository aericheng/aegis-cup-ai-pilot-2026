"""6b-3: the whole JSBSim 1.3.1 f16 (HostPlant path) as one batched simulator.

    sim = F16Batch(n, device="cpu", dtype=torch.float64, mode="exact")
    sim.reset(init)            # init = Row0Provider(...).batch(ics) (or row0_provider.stack/from_record)
    for k in range(N):
        sim.step(cmd)          # cmd (n, 4): aileron, elevator, rudder, throttle cmd-norm
        obs = sim.observe()    # {JSBSim property name: (n,) tensor} of the row just computed

Algorithms: JSBSim 1.3.1 (LGPL 2.1), via the component modules in
selfplay/gpu/f16/ (eom, fcs, engine, aero, atmosphere, mass, tables).

One physics step (= one FGFDMExec::Run, dt 1/60 s; FGFDMExec.h:225-241 model order)
---------------------------------------------------------------------------------
    state(k-1) --eom.propagate (AB3/AB2/RectEuler with the derivatives of k-1)--> kin(k)
    kin(k): ECI r, v, q, PQRi, epa -> uvw, pqr, Euler (+ cached sin/cos), NED vel,
            lat/lon/h, Tl2b/Tb2l, gravity
    FCS     <- cmd(k); pitch/roll/u/v of kin(k); vc, mach, vg, p/q/r-aero, alpha,
               n-pilot-y/z of row k-1 (Auxiliary runs after the FCS)            [dt 1/120 inside]
    Atmosphere <- h-sl-ft(k)
    Auxiliary  <- kin(k), atmosphere(k), udot/vdot/wdot(k-1) (alphadot), residual wind
    Propulsion <- throttle-pos-norm (FCS k), mach/qbar (Aux k), density-alt/sigma/T (Atm k)   [dt 1/60]
    Aerodynamics <- Aux(k) + surface positions (FCS k)
    Aircraft: F = F_aero + F_prop, M = M_aero + M_prop (FGAircraft.cpp:99-109; gear/external/buoyant 0)
    Accelerations <- kin(k), F, M, mass, J, Jinv (steady inertia set, aero.md section 4)
    Auxiliary pilot accel / n-pilot <- body accel and PQRidot of k-1, PQRi(k)
    state(k) = kin(k) + accelerations(k) + FCS/engine states + aux values for the next FCS

Modes (one code path, switched by f16.num.MODE inside ``step``):
    "exact": CPU, float64, C-runtime trig/pow/exp/log (numpy), correctly rounded sqrt,
             fcs kinematic loops stop early (host check).  Target: bit-for-bit with JSBSim.
    "fast":  torch ops only, plain torch.sqrt, no per-step host synchronisation
             (fixed-count kinematic loops; EpaTable growth is decided on the host-side
             step counter).  For GPU training; float32 allowed (recording only).

Ground contact is not modelled: an aircraft whose h-sl < 50 m (or whose new state is
not finite) is flagged ``crashed`` / ``bad`` and its whole state is frozen from then on
(the other aircraft are unaffected).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch

from selfplay.gpu.f16 import aero as aero_mod
from selfplay.gpu.f16 import engine as engine_mod
from selfplay.gpu.f16 import eom, num
from selfplay.gpu.f16.atmosphere import atmosphere
from selfplay.gpu.f16.fcs import F16FCS, INPUT_TIMING
from selfplay.gpu.f16.mass import MassModel

Tensor = torch.Tensor
DT = 1.0 / 60.0
FTTOM = 0.3048                         # FGJSBBase.h:300
RADTODEG = 180.0 / math.pi             # FGJSBBase.h:295
CRASH_ALT_M = 50.0                     # arena/config.py crash altitude (m)
CMD_PROPS = ("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm")
PREV_INPUTS = tuple(n for n, t in INPUT_TIMING.items() if t == "prev")
# FCS external inputs that are constant on the HostPlant path (checked on all
# 191 reference runs; the three gear/WOW inputs are not recorded and are 0
# with the gear up and no ground contact).
FCS_CONSTANTS = {"fcs/mixture-cmd-norm": 1.0}
AERO_SURFACES = ("fcs/aileron-pos-rad", "fcs/elevator-pos-rad", "fcs/rudder-pos-rad", "fcs/lef-pos-rad",
                 "fcs/speedbrake-pos-rad", "fcs/flaperon-mix-rad", "gear/gear-pos-norm")


def _tree_where(mask: Tensor, new, old):
    """Per-aircraft select over nested dict / tuple / NamedTuple of (n, ...) tensors."""
    if isinstance(new, dict):
        return {k: _tree_where(mask, new[k], old[k]) for k in new}
    if isinstance(new, tuple) and hasattr(new, "_fields"):
        return type(new)(*(_tree_where(mask, a, b) for a, b in zip(new, old)))
    if isinstance(new, (tuple, list)):
        return type(new)(_tree_where(mask, a, b) for a, b in zip(new, old))
    m = mask.view(mask.shape + (1,) * (new.dim() - 1))
    return torch.where(m, new, old)


def _tree_index_put(dst, idx: Tensor, src):
    """dst[idx] = src over a nested structure (returns a new structure)."""
    if isinstance(dst, dict):
        return {k: _tree_index_put(dst[k], idx, src[k]) for k in dst}
    if isinstance(dst, tuple) and hasattr(dst, "_fields"):
        return type(dst)(*(_tree_index_put(a, idx, b) for a, b in zip(dst, src)))
    out = dst.clone()
    out[idx] = src.to(out.dtype)
    return out


def _tree_map(fn, tree):
    if isinstance(tree, dict):
        return {k: _tree_map(fn, v) for k, v in tree.items()}
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(_tree_map(fn, v) for v in tree))
    return fn(tree)


def _tree_copy_(dst, src):
    """In-place dst <- src over a nested structure (same keys / shapes)."""
    if isinstance(dst, dict):
        for k in dst:
            _tree_copy_(dst[k], src[k])
        return
    if isinstance(dst, tuple) and hasattr(dst, "_fields"):
        for a, b in zip(dst, src):
            _tree_copy_(a, b)
        return
    dst.copy_(src)


def tree_take(tree, idx: Tensor):
    """Select aircraft ``idx`` from a nested state (for snapshots)."""
    if isinstance(tree, dict):
        return {k: tree_take(v, idx) for k, v in tree.items()}
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(tree_take(v, idx) for v in tree))
    return tree[idx].clone()


def tree_cat(trees):
    t0 = trees[0]
    if isinstance(t0, dict):
        return {k: tree_cat([t[k] for t in trees]) for k in t0}
    if isinstance(t0, tuple) and hasattr(t0, "_fields"):
        return type(t0)(*(tree_cat([t[i] for t in trees]) for i in range(len(t0))))
    return torch.cat(trees, 0)


def tree_to(tree, device, dtype):
    if isinstance(tree, dict):
        return {k: tree_to(v, device, dtype) for k, v in tree.items()}
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(tree_to(v, device, dtype) for v in tree))
    if tree.is_floating_point():
        return tree.to(device=device, dtype=dtype)
    return tree.to(device=device)


class F16Batch:
    def __init__(self, n: int, device="cpu", dtype=torch.float64, mode: str = "exact"):
        if mode not in ("exact", "fast"):
            raise ValueError("mode must be 'exact' or 'fast'")
        self.device = torch.device(device)
        if mode == "exact" and (self.device.type != "cpu" or dtype != torch.float64):
            raise ValueError("mode='exact' is CPU float64 only")
        self.n = int(n)
        self.dtype = dtype
        self.mode = mode
        dev = self.device
        self.aero = aero_mod.AeroModel(dev, dtype)
        self.fcs = F16FCS(device=dev, dtype=dtype)
        self.eng = engine_mod.load_params(dev, dtype)
        # mass, cg, inertia: host_full -> constant; steady set (aero.md section 4)
        m = MassModel("cpu").compute(batch=1)
        J, Jinv = eom.inertia_matrices(*(m[f"inertia/{c}-slugs_ft2"] for c in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        # leading dim 1: broadcasts against any batch size (the batch is the state's)
        f = lambda t: t.to(dev, dtype).contiguous()
        self.J, self.Jinv = f(J), f(Jinv)
        self.mass = f(m["mass"])
        self.cg = m["cg"][0].tolist()
        self.cg_t = {a: torch.full((1,), c, dtype=dtype, device=dev) for a, c in zip("xyz", self.cg)}
        self.rp_body = f(m["rp_body"])
        self.to_eye = f(m["eyept_body"])
        self.mass_props = {k: float(m[k][0]) for k in m if k.startswith("inertia/")}
        # constant FCS inputs (filled per step with the batch size)
        dynamic = set(CMD_PROPS) | set(INPUT_TIMING)
        self.fcs_const = {name: FCS_CONSTANTS.get(name, 0.0) for name in self.fcs.external_inputs
                          if name not in dynamic}
        self._epa = None
        self._epa_rows = 0
        self.kmax = 0          # host-side upper bound of every aircraft's step index
        self.state = None
        self.obs: Dict[str, Tensor] = {}

    # ------------------------------------------------------------------ epa
    def _epa_table(self, need: int):
        if self._epa is None or need > self._epa_rows:
            rows = max(need, 2 * self._epa_rows, 20000)
            self._epa = eom.EpaTable(rows, DT, device=self.device, dtype=self.dtype)
            self._epa_rows = rows
        return self._epa

    # ---------------------------------------------------------------- reset
    def _t(self, x) -> Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float64).to(self.device, self.dtype)

    def _init_state(self, init: Dict[str, np.ndarray]):
        """Full state (and row-0 observation) from a row-0 dict (row0_provider)."""
        B = int(np.asarray(init["ic/alt_ft"]).shape[0])
        r = {k: self._t(v) for k, v in init.items() if not k.startswith(("hidden/", "ic/"))}
        with num.using(self.mode):
            st = eom.state_at_row0(r, vi_ic=self._t(init["hidden/vi_ic"]), uvwidot_ic=self._t(init["hidden/a_ic"]),
                                   q_i=self._t(init["hidden/q0"]))
            # body_accel = forces/fb*-total / mass (no thrust in row 0 totals; eom.md section 4)
            names = list(self.fcs.carried_props) + [c.inputs[0].prop for c in self.fcs.pids]
            names = list(dict.fromkeys(names))
            X = torch.stack([r[n] for n in names], dim=1)
            fst = self.fcs.init_state_from_row(X, names)
            einp = {"throttle_pos": r["fcs/throttle-pos-norm"], "mach": r["velocities/mach"],
                    "density_alt": r["atmosphere/density-altitude"], "density_ratio": r["atmosphere/sigma"],
                    "temperature": r["atmosphere/T-R"], "qbar": r["aero/qbar-psf"],
                    "cg_x": self.cg_t["x"], "cg_y": self.cg_t["y"], "cg_z": self.cg_t["z"]}
            est, eout = engine_mod.initial_state(self.eng, einp)
        state = {
            "eom": st,
            "uvwdot": eom.vec(*(r[f"accelerations/{a}dot-ft_sec2"] for a in "uvw")),
            "fcs": fst,
            "eng": est,
            "aux_prev": {n: r[n] for n in PREV_INPUTS},
            "wind": eom.vec(*(r[f"atmosphere/total-wind-{a}-fps"] for a in ("north", "east", "down"))),
            "k": torch.zeros(B, dtype=torch.long, device=self.device),
            "crashed": r["position/h-sl-ft"] * FTTOM < CRASH_ALT_M,
            "bad": torch.zeros(B, dtype=torch.bool, device=self.device),
        }
        obs = {n: r[n] for n in r}
        obs["propulsion/engine/thrust-lbs"] = eout["thrust"]
        obs["crashed"] = state["crashed"].to(self.dtype)
        obs["bad"] = state["bad"].to(self.dtype)
        return state, obs

    def reset(self, init: Dict[str, np.ndarray], idx=None):
        """init: row-0 dict with leading dim B.  idx None -> all n aircraft (B == n);
        otherwise an index tensor/list (len B) or a bool mask (n,) of the aircraft to reset."""
        self._graph = None
        st, ob = self._init_state(init)
        if idx is None:
            self.state, self.obs = st, ob
            self.n = int(st["k"].shape[0])
            self.kmax = 0
            return
        idx = torch.as_tensor(idx, device=self.device)
        if idx.dtype == torch.bool:
            idx = torch.nonzero(idx).flatten()
        if self.state is None:
            raise ValueError("first reset must cover all aircraft")
        self.state = _tree_index_put(self.state, idx, st)
        self.obs = {k: _tree_index_put(v, idx, ob[k]) if k in ob else v for k, v in self.obs.items()}

    def set_state(self, state, obs):
        """Install a state taken from another simulator (snapshots; tree_take/tree_cat/tree_to)."""
        self._graph = None
        self.state = tree_to(state, self.device, self.dtype)
        self.obs = {k: v.to(self.device, self.dtype) for k, v in obs.items()}
        self.kmax = int(self.state["k"].max().item())
        self.n = int(self.state["k"].shape[0])

    # ----------------------------------------------------------------- step
    def step(self, cmd: Tensor):
        if getattr(self, "_graph", None) is not None:
            return self._graph_step(cmd)
        cmd = torch.as_tensor(cmd).to(self.device, self.dtype)
        with num.using(self.mode):
            new_state, obs = self._step(self.state, cmd)
        self.state, self.obs = self._merge(self.state, new_state, obs, self.obs)
        self.kmax += 1

    def _merge(self, S, new_state, obs, old_obs):
        alive = ~(S["crashed"] | S["bad"])
        # a non-finite new state is rejected (kept frozen) and flagged
        fin = torch.isfinite(new_state["eom"]["r_i"]).all(-1) & torch.isfinite(new_state["eom"]["v_i"]).all(-1) \
            & torch.isfinite(new_state["eom"]["q_i"]).all(-1) & torch.isfinite(new_state["eom"]["pqri"]).all(-1)
        accept = alive & fin
        merged = _tree_where(accept, {k: new_state[k] for k in ("eom", "uvwdot", "fcs", "eng", "aux_prev", "k")},
                             {k: S[k] for k in ("eom", "uvwdot", "fcs", "eng", "aux_prev", "k")})
        merged["wind"] = S["wind"]
        merged["bad"] = S["bad"] | (alive & ~fin)
        crashed_now = accept & (obs["position/h-sl-ft"] * FTTOM < CRASH_ALT_M)
        merged["crashed"] = S["crashed"] | crashed_now
        new_obs = {k: torch.where(accept, v, old_obs[k]) if k in old_obs else v for k, v in obs.items()}
        new_obs["crashed"] = merged["crashed"].to(self.dtype)
        new_obs["bad"] = merged["bad"].to(self.dtype)
        return merged, new_obs

    # ------------------------------------------------- optional CUDA graph (fast mode)
    def capture_graph(self, warmup: int = 3, max_rows: int = 200000):
        """Record one physics step as a CUDA graph (mode "fast", CUDA only).
        After this, ``step`` copies the command into a static buffer and
        replays the graph; the state lives in fixed buffers updated in place.
        Same kernels as the eager step.  Call after reset (and at least one
        eager step); a later ``reset``/``set_state`` drops the graph."""
        if self.mode != "fast" or self.device.type != "cuda":
            raise ValueError("CUDA graphs need mode='fast' on CUDA")
        if "accelerations/Nz" not in self.obs:
            raise ValueError("run at least one eager step before capture_graph (fixes the observation keys)")
        self._graph = None
        self._epa_table(max_rows)
        self._graph_rows = max_rows
        clone = lambda t: _tree_map(lambda x: x.clone(), t)
        self.state = clone(self.state)
        self.obs = {k: v.clone() for k, v in self.obs.items()}
        saved_state, saved_obs, saved_k = clone(self.state), {k: v.clone() for k, v in self.obs.items()}, self.kmax
        self._static_cmd = torch.zeros((self.n, 4), dtype=self.dtype, device=self.device)

        def body():
            with num.using("fast"):
                new_state, obs = self._step(self.state, self._static_cmd)
                merged, new_obs = self._merge(self.state, new_state, obs, self.obs)
            _tree_copy_(self.state, merged)
            for k in self.obs:
                self.obs[k].copy_(new_obs[k])

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        _tree_copy_(self.state, saved_state)
        for k in self.obs:
            self.obs[k].copy_(saved_obs[k])
        self.kmax = saved_k
        self._graph = g

    def _graph_step(self, cmd):
        if self.kmax + 2 > self._graph_rows:
            raise RuntimeError("EpaTable too small for the captured graph")
        self._static_cmd.copy_(torch.as_tensor(cmd).to(self.device, self.dtype))
        self._graph.replay()
        self.kmax += 1

    def _step(self, S, cmd: Tensor):
        dt = DT
        k_new = S["k"] + 1
        tab = self._epa_table(self.kmax + 2)
        _, ce, se = tab.get(k_new)
        kin = eom.propagate(S["eom"], dt, ce, se)
        phi, theta = kin["euler"][:, 0], kin["euler"][:, 1]
        uvw, pqr = kin["uvw"], kin["pqr"]
        h_sl = kin["radius"] - kin["sea_level_radius"]
        h_agl = kin["geod_alt"] - 0.0
        # ---- FCS (Systems)
        z = torch.zeros_like(cmd[:, 0])
        inp = {name: z + v for name, v in self.fcs_const.items()}
        for j, name in enumerate(CMD_PROPS):
            inp[name] = cmd[:, j]
        inp["attitude/pitch-rad"] = theta
        inp["attitude/roll-rad"] = phi
        inp["velocities/u-fps"] = uvw[:, 0]
        inp["velocities/v-fps"] = uvw[:, 1]
        inp.update(S["aux_prev"])
        fcs_state, fo = self.fcs.step(S["fcs"], inp)
        # ---- Atmosphere, Auxiliary (aero part)
        atm = atmosphere(h_sl)
        trig = (kin["sin_euler"][:, 0], kin["cos_euler"][:, 0], kin["sin_euler"][:, 1], kin["cos_euler"][:, 1])
        ax = self.aero.auxiliary(uvw, pqr, atm, phi, theta, h_agl, self.rp_body, uvwdot_prev=S["uvwdot"],
                                 vel_ned=kin["vned"], psi=None, wind_ned=S["wind"], trig=trig,
                                 Tl2b=kin["Tl2b"], Tb2l=kin["Tb2l"])
        # ---- Propulsion
        einp = {"throttle_pos": fo["fcs/throttle-pos-norm"], "mach": ax["velocities/mach"],
                "density_alt": atm["atmosphere/density-altitude"], "density_ratio": atm["atmosphere/sigma"],
                "temperature": atm["atmosphere/T-R"], "qbar": ax["aero/qbar-psf"],
                "cg_x": self.cg_t["x"], "cg_y": self.cg_t["y"], "cg_z": self.cg_t["z"]}
        est, eo = engine_mod.step(self.eng, S["eng"], einp, dt)
        # ---- Aerodynamics
        surf = {n: fo[n] for n in AERO_SURFACES}
        coef = self.aero.coefficients(ax, surf)
        fm = self.aero.forces_moments(ax, coef, self.rp_body)
        # ---- Aircraft totals (FGAircraft.cpp:99-109; ground/external/buoyant = 0)
        Fa = eom.vec(fm["forces/fbx-aero-lbs"], fm["forces/fby-aero-lbs"], fm["forces/fbz-aero-lbs"])
        Ma = eom.vec(fm["moments/l-aero-lbsft"], fm["moments/m-aero-lbsft"], fm["moments/n-aero-lbsft"])
        F = Fa + eom.vec(eo["fbx"], eo["fby"], eo["fbz"])
        M = Ma + eom.vec(eo["mx"], eo["my"], eo["mz"])
        # ---- Accelerations, Auxiliary pilot accelerations (uses row k-1 derivatives)
        acc = eom.accelerations(kin, F, M, self.mass, self.J, self.Jinv)
        auxk = eom.auxiliary(kin, S["eom"]["body_accel"], S["eom"]["pqridot"], self.to_eye)
        new_eom = {"r_i": kin["r_i"], "v_i": kin["v_i"], "q_i": kin["q_i"], "pqri": kin["pqri"],
                   "epa": kin["epa"], "pqridot": acc["pqridot"], "uvwidot": acc["uvwidot"],
                   "uvwidot_h1": kin["uvwidot_h1"], "vi_h1": kin["vi_h1"], "vi_h2": kin["vi_h2"],
                   "body_accel": acc["body_accel"]}
        aux_prev = {
            "velocities/vc-kts": ax["velocities/vc-kts"], "velocities/mach": ax["velocities/mach"],
            "velocities/vg-fps": ax["velocities/vg-fps"],
            "velocities/p-aero-rad_sec": ax["velocities/p-aero-rad_sec"],
            "velocities/q-aero-rad_sec": ax["velocities/q-aero-rad_sec"],
            "velocities/r-aero-rad_sec": ax["velocities/r-aero-rad_sec"],
            "aero/alpha-rad": ax["aero/alpha-rad"], "aero/alpha-deg": ax["aero/alpha-deg"],
            "accelerations/n-pilot-z-norm": auxk["n_pilot"][:, 2],
            "accelerations/n-pilot-y-norm": auxk["n_pilot"][:, 1],
        }
        assert set(aux_prev) == set(PREV_INPUTS)
        new_state = {"eom": new_eom, "uvwdot": acc["uvwdot"], "fcs": fcs_state, "eng": est,
                     "aux_prev": aux_prev, "k": k_new}
        # ---- observation (JSBSim property names) of row k
        e = kin["euler"]
        lat, lon = kin["lat"], kin["lon"]
        obs = {
            "position/lat-gc-rad": lat, "position/long-gc-rad": lon, "position/lat-geod-rad": kin["geod_lat"],
            "position/lat-gc-deg": RADTODEG * lat, "position/long-gc-deg": RADTODEG * lon,
            "position/h-sl-ft": h_sl, "position/h-sl-meters": h_sl * FTTOM, "position/geod-alt-ft": kin["geod_alt"],
            "attitude/phi-rad": e[:, 0], "attitude/theta-rad": e[:, 1], "attitude/psi-rad": e[:, 2],
            "attitude/phi-deg": e[:, 0] * RADTODEG, "attitude/theta-deg": e[:, 1] * RADTODEG,
            "attitude/psi-deg": e[:, 2] * RADTODEG,
            "velocities/v-north-fps": kin["vned"][:, 0], "velocities/v-east-fps": kin["vned"][:, 1],
            "velocities/v-down-fps": kin["vned"][:, 2], "velocities/h-dot-fps": -kin["vned"][:, 2],
            "velocities/p-rad_sec": pqr[:, 0], "velocities/q-rad_sec": pqr[:, 1], "velocities/r-rad_sec": pqr[:, 2],
            "velocities/u-fps": uvw[:, 0], "velocities/v-fps": uvw[:, 1], "velocities/w-fps": uvw[:, 2],
            "velocities/vc-fps": ax["velocities/vc-fps"], "velocities/vc-kts": ax["velocities/vc-kts"],
            "velocities/vt-fps": ax["velocities/vt-fps"], "velocities/mach": ax["velocities/mach"],
            "velocities/vg-fps": ax["velocities/vg-fps"],
            "flight-path/psi-gt-rad": ax["flight-path/psi-gt-rad"], "flight-path/gamma-rad": ax["flight-path/gamma-rad"],
            "aero/alpha-rad": ax["aero/alpha-rad"], "aero/beta-rad": ax["aero/beta-rad"],
            "aero/alpha-deg": ax["aero/alpha-deg"], "aero/beta-deg": ax["aero/beta-deg"],
            "aero/qbar-psf": ax["aero/qbar-psf"],
            "accelerations/n-pilot-x-norm": auxk["n_pilot"][:, 0],
            "accelerations/n-pilot-y-norm": auxk["n_pilot"][:, 1],
            "accelerations/n-pilot-z-norm": auxk["n_pilot"][:, 2],
            "accelerations/Nz": auxk["Nz"],
            "propulsion/engine/n1": eo["n1"], "propulsion/engine/n2": eo["n2"],
            "propulsion/engine/thrust-lbs": eo["thrust"],
            "propulsion/engine/fuel-flow-rate-pps": eo["fuel_flow_pps"],
        }
        for i, a in enumerate(_AXES):
            obs[f"position/ecef-{a}-ft"] = kin["ecef"][:, i]
        for name in CMD_PROPS + AERO_SURFACES + ("fcs/throttle-pos-norm", "fcs/left-aileron-pos-rad",
                                                 "fcs/elevator-pos-norm", "fcs/rudder-pos-norm",
                                                 "fcs/left-aileron-pos-norm"):
            obs[name] = fo[name]
        return new_state, obs

    # -------------------------------------------------------------- observe
    def observe(self) -> Dict[str, Tensor]:
        return self.obs


_AXES = "xyz"
