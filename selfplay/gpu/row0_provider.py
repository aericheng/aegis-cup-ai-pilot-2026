"""6b-3: row-0 initial state provider for the batch F-16 (selfplay/gpu/f16_batch.py).

For one initial condition (lat, lon, altitude ft, heading deg, CAS kt) this
builds the aircraft on the CPU exactly as ``arena.host_plant.HostPlant``
does (``_build``: same writes, same order, constants imported from
arena.host_plant), and returns everything ``F16Batch.reset`` needs:

* the visible row-0 values (``ROW0_NAMES``: the property values right after
  HostPlant construction, i.e. row 0 of a selfplay/gpu/ref_record.py run);
* the EOM hidden values that exist only right after ``run_ic()``
  (selfplay/out/gpu/port/eom.md section 4):
      hidden/vi_ic (3)  ECI velocity after run_ic   (AB3 history of rows 1, 2)
      hidden/a_ic  (3)  UVWidot after run_ic        (AB2 history of row 1)
      hidden/q0    (4)  ECI attitude quaternion of row 0, rebuilt exactly
                        from r_ic, PQRi_ic and the IC heading
                        (eom.q_eci_row0 / ic_local_quaternion; checked
                        against JSBSim's own Tec2b of row 0 bit for bit)
  plus r_ic / pqri_ic (inputs of q0) for reference.
* the engine and FCS initial states are derived by F16Batch from the row-0
  values (engine.initial_state, F16FCS.init_state_from_row).

The replicated build is checked against a real ``HostPlant`` built with the
same arguments (all ROW0_NAMES bit-identical) unless ``verify=False``.

Cache: one build per distinct IC (exact float key); ``save``/``load`` an npz.
Does not modify anything under arena/.  CPU only.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import jsbsim  # noqa: E402

from arena.host_plant import (AIRCRAFT, DT_S, FULL_TANK_WRITES, GEAR_UP_WRITES,  # noqa: E402
                              HOST_IC_VC_KTS, HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG,
                              HostPlant)

_AX = "xyz"
# Row-0 property values F16Batch.reset reads.  The FCS carried / pid-input
# names are added from the FCS definition at import time (below).
_BASE_NAMES: List[str] = (
    [f"position/eci-{a}-ft" for a in _AX]
    + [f"velocities/eci-{a}-fps" for a in _AX]
    + [f"velocities/{a}i-rad_sec" for a in "pqr"]
    + ["position/epa-rad"]
    + [f"accelerations/{a}idot-rad_sec2" for a in "pqr"]
    + [f"accelerations/{a}idot-ft_sec2" for a in "uvw"]
    + [f"accelerations/{a}dot-ft_sec2" for a in "uvw"]
    + [f"forces/fb{a}-total-lbs" for a in _AX]
    + ["inertia/mass-slugs"]
    + [f"attitude/{a}-rad" for a in ("phi", "theta", "psi")]
    # FCS inputs taken from the previous row (fcs.INPUT_TIMING "prev")
    + ["velocities/vc-kts", "velocities/mach", "velocities/vg-fps",
       "velocities/p-aero-rad_sec", "velocities/q-aero-rad_sec", "velocities/r-aero-rad_sec",
       "aero/alpha-rad", "aero/alpha-deg",
       "accelerations/n-pilot-z-norm", "accelerations/n-pilot-y-norm"]
    # engine.initial_state inputs
    + ["fcs/throttle-pos-norm", "atmosphere/density-altitude", "atmosphere/sigma",
       "atmosphere/T-R", "aero/qbar-psf"]
    # residual IC wind (1e-13 ft/s, aero.md section 6 point 3)
    + [f"atmosphere/total-wind-{a}-fps" for a in ("north", "east", "down")]
    # observation of row 0 (F16Batch.observe before the first step)
    + ["position/lat-gc-rad", "position/long-gc-rad", "position/lat-geod-rad", "position/h-sl-ft",
       "position/geod-alt-ft",
       "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-meters",
       "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
       "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
       "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
       "velocities/vc-fps", "velocities/vt-fps",
       "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
       "aero/beta-deg", "aero/beta-rad", "velocities/h-dot-fps", "flight-path/psi-gt-rad",
       "flight-path/gamma-rad"]
    + [f"position/ecef-{a}-ft" for a in _AX]
    + ["fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm",
       "fcs/aileron-pos-rad", "fcs/elevator-pos-rad", "fcs/rudder-pos-rad", "fcs/lef-pos-rad",
       "fcs/flaperon-mix-rad", "fcs/speedbrake-pos-rad",
       "propulsion/engine/n1", "propulsion/engine/n2", "propulsion/engine/thrust-lbs"]
)


def _fcs_names() -> List[str]:
    from selfplay.gpu.f16.fcs import F16FCS
    f = F16FCS()
    names = list(f.carried_props)
    names += [c.inputs[0].prop for c in f.pids]
    return names


def _unique(seq: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(seq))


ROW0_NAMES: List[str] = _unique(_BASE_NAMES + _fcs_names())
HIDDEN_KEYS = ("hidden/vi_ic", "hidden/a_ic", "hidden/q0", "hidden/r_ic", "hidden/pqri_ic")
IC_KEYS = ("ic/lat_deg", "ic/lon_deg", "ic/alt_ft", "ic/psi_deg", "ic/vc_kts")


def _build_capture(lat, lon, alt, psi, vc):
    """arena.host_plant._build write for write (gear up, tanks full), reading
    the EOM hidden values right after run_ic()."""
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    if not fdm.load_model(AIRCRAFT):
        raise RuntimeError("load_model failed")
    fdm.set_dt(DT_S)
    fdm["ic/lat-gc-deg"] = lat
    fdm["ic/long-gc-deg"] = lon
    fdm["ic/h-sl-ft"] = alt
    fdm["ic/psi-true-deg"] = psi
    fdm["ic/theta-deg"] = 0.0
    fdm["ic/phi-deg"] = 0.0
    fdm["ic/vc-kts"] = vc
    if not fdm.run_ic():
        raise RuntimeError("run_ic failed")
    cap = {
        "hidden/vi_ic": np.array([fdm[f"velocities/eci-{a}-fps"] for a in _AX]),
        "hidden/a_ic": np.array([fdm[f"accelerations/{a}idot-ft_sec2"] for a in "uvw"]),
        "hidden/r_ic": np.array([fdm[f"position/eci-{a}-ft"] for a in _AX]),
        "hidden/pqri_ic": np.array([fdm[f"velocities/{a}i-rad_sec"] for a in "pqr"]),
    }
    fdm["propulsion/starter_cmd"] = 1
    for prop, value in GEAR_UP_WRITES:
        fdm[prop] = value
    fdm["propulsion/refuel"] = 1
    for prop, lbs in FULL_TANK_WRITES:
        fdm[prop] = lbs
    fdm.run()
    fdm["propulsion/active_engine"] = True
    fdm["propulsion/set-running"] = -1
    return fdm, cap


def _q0_and_check(cap, psi_deg, fdm) -> Tuple[np.ndarray, bool]:
    import torch
    from selfplay.gpu.f16 import eom, num
    with num.using("exact"):
        r_ic = torch.as_tensor(cap["hidden/r_ic"], dtype=torch.float64)[None]
        pqri = torch.as_tensor(cap["hidden/pqri_ic"], dtype=torch.float64)[None]
        ql = torch.as_tensor(eom.ic_local_quaternion(psi_deg), dtype=torch.float64)[None]
        q0 = eom.q_eci_row0(r_ic, ql, pqri)
        # Tec2b of row 0 = Ti2b(q0) * Tec2i(epa_0)
        epa = np.array([fdm["position/epa-rad"]], dtype=np.float64)
        c = torch.as_tensor(np.cos(epa)); s = torch.as_tensor(np.sin(epa))   # C runtime cos/sin
        z, o = torch.zeros_like(c), torch.ones_like(c)
        Ti2ec = eom.mat(c, s, z, -s, c, z, z, z, o)
        Tec2b = eom.mm(eom.quat_T(q0), eom.transposed(Ti2ec))
    ref = np.array(fdm.get_propagate().get_Tec2b(), dtype=np.float64)
    ok = bool(np.array_equal(Tec2b[0].numpy(), ref))
    return q0[0].numpy(), ok


def build_row0(lat_deg: float = HOST_P1_IC_LAT_DEG, lon_deg: float = HOST_P1_IC_LON_DEG,
               alt_ft: float = 15000.0, psi_deg: float = 0.0, vc_kts: float = HOST_IC_VC_KTS,
               verify: bool = True) -> Dict[str, np.ndarray]:
    """One initial condition -> {name: value} (scalars / small vectors, float64)."""
    lat, lon, alt, psi, vc = (float(x) for x in (lat_deg, lon_deg, alt_ft, psi_deg, vc_kts))
    fdm, cap = _build_capture(lat, lon, alt, psi, vc)
    out: Dict[str, np.ndarray] = {n: np.float64(fdm[n]) for n in ROW0_NAMES}
    if verify:
        hp = HostPlant(lat_deg=lat, lon_deg=lon, alt_ft=alt, psi_deg=psi, vc_kts=vc,
                       fuel_mode="host_full", gear_mode="host_up")
        bad = [n for n in ROW0_NAMES if not (hp.fdm[n] == out[n] or (math.isnan(hp.fdm[n]) and math.isnan(out[n])))]
        if bad:
            raise RuntimeError(f"replicated build differs from HostPlant on {bad[:5]}")
    q0, ok = _q0_and_check(cap, psi, fdm)
    if not ok:
        raise RuntimeError("row-0 quaternion does not reproduce JSBSim's Tec2b bit for bit")
    out.update(cap)
    out["hidden/q0"] = q0
    for k, v in zip(IC_KEYS, (lat, lon, alt, psi, vc)):
        out[k] = np.float64(v)
    return out


class Row0Provider:
    """Cached row-0 builder.  ``get(...)`` -> one IC dict; ``batch(ics)`` ->
    stacked dict (leading dim B) ready for ``F16Batch.reset``."""

    def __init__(self, cache_path: Optional[str] = None, verify: bool = True):
        self.verify = verify
        self.cache: Dict[Tuple[float, ...], Dict[str, np.ndarray]] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        self.n_built = 0
        if self.cache_path is not None and self.cache_path.exists():
            self.load(self.cache_path)

    @staticmethod
    def key(lat, lon, alt, psi, vc) -> Tuple[float, ...]:
        return tuple(float(x) for x in (lat, lon, alt, psi, vc))

    def get(self, alt_ft: float, psi_deg: float, vc_kts: float = HOST_IC_VC_KTS,
            lat_deg: float = HOST_P1_IC_LAT_DEG, lon_deg: float = HOST_P1_IC_LON_DEG) -> Dict[str, np.ndarray]:
        k = self.key(lat_deg, lon_deg, alt_ft, psi_deg, vc_kts)
        if k not in self.cache:
            self.cache[k] = build_row0(lat_deg, lon_deg, alt_ft, psi_deg, vc_kts, verify=self.verify)
            self.n_built += 1
        return self.cache[k]

    def batch(self, ics: Sequence[Dict[str, float]]) -> Dict[str, np.ndarray]:
        """ics: list of dicts with alt_ft, psi_deg and optional vc_kts, lat_deg, lon_deg."""
        rows = [self.get(ic["alt_ft"], ic["psi_deg"], ic.get("vc_kts", HOST_IC_VC_KTS),
                         ic.get("lat_deg", HOST_P1_IC_LAT_DEG), ic.get("lon_deg", HOST_P1_IC_LON_DEG))
                for ic in ics]
        return stack(rows)

    def save(self, path: Optional[str] = None) -> None:
        path = Path(path) if path else self.cache_path
        rows = list(self.cache.values())
        if not rows:
            return
        st = stack(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{_enc(k): v for k, v in st.items()},
                 __names__=np.array(list(st.keys())),
                 __meta__=np.array(json.dumps({"jsbsim": jsbsim.__version__})))

    def load(self, path) -> None:
        d = np.load(path, allow_pickle=False)
        names = [str(x) for x in d["__names__"]]
        st = {n: d[_enc(n)] for n in names}
        B = st[IC_KEYS[0]].shape[0]
        for i in range(B):
            row = {n: v[i] for n, v in st.items()}
            self.cache[self.key(*(row[k] for k in IC_KEYS))] = row


def _enc(name: str) -> str:
    return name.replace("/", "__")


def stack(rows: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {n: np.stack([np.asarray(r[n], dtype=np.float64) for r in rows]) for n in rows[0]}


def from_record(X0: np.ndarray, cols: Sequence[str], hidden: Dict[str, np.ndarray],
                ic: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Row-0 dict from a recorded row 0 (ref_record npz) plus the hidden values
    (selfplay/out/gpu/ref/runs_extra/eom/ic_history.npz)."""
    idx = {c: i for i, c in enumerate(cols)}
    out = {n: np.float64(X0[idx[n]]) for n in ROW0_NAMES}
    out.update({k: np.asarray(v, dtype=np.float64) for k, v in hidden.items()})
    for k, n in zip(IC_KEYS, ("lat_deg", "lon_deg", "alt_ft", "psi_deg", "vc_kts")):
        out[k] = np.float64(ic[n])
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    r = build_row0(alt_ft=15000.0, psi_deg=37.0)
    print(f"built in {time.time() - t:.3f} s; {len(ROW0_NAMES)} names; q0 = {r['hidden/q0']}")
