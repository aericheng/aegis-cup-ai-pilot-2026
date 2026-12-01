"""6b-3 CPU reference recorder for PLAN 4.3 (b) envelope, (c) open loop, (d) full game.

Same approach as selfplay/gpu/ref_record.py (HostPlant, host_full / host_up,
60 Hz, row 0 = state after construction, cmd[k] = command written before the
run() that gives X[k], cmd[0] = NaN), but a compact column set and the
command scripts of selfplay/gpu/closed_loop_scripts.py.  The envelope script
is state feedback: the commands are computed from this HostPlant's own state
with the same torch function the batch side uses.

Recording stops before a step when h-sl < 50 m (the batch simulator's crash
flag) and records the stop row.

Output: selfplay/out/gpu/ref/runs_extra/closed_loop/<suite>/<name>.npz
(cols, X, cmd, meta).  Refuses to overwrite an existing file.

Usage (repo root):
    .venv/Scripts/python.exe -B tools/safe_run.py --mem-gb 4 --job-mem-gb 16 --timeout 3000 -- \
        .venv/Scripts/python.exe -B selfplay/gpu/ref_record_closed_loop.py --suite envelope|openloop|fullgame
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from arena.host_plant import (DT_S, HOST_IC_VC_KTS, HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG,  # noqa: E402
                              HostPlant, f16_xml_sha256, jsbsim_version)
from selfplay.gpu import closed_loop_scripts as CS  # noqa: E402

OUT = REPO / "selfplay/out/gpu/ref/runs_extra/closed_loop"
CRASH_ALT_M = 50.0
REC_COLS = (
    ["position/lat-gc-rad", "position/long-gc-rad", "position/h-sl-ft", "position/lat-geod-rad"]
    + [f"position/ecef-{a}-ft" for a in "xyz"]
    + [f"attitude/{a}-rad" for a in ("phi", "theta", "psi")]
    + [f"velocities/{a}-fps" for a in "uvw"]
    + [f"velocities/{a}-rad_sec" for a in "pqr"]
    + [f"velocities/v-{a}-fps" for a in ("north", "east", "down")]
    + ["accelerations/n-pilot-z-norm", "aero/alpha-rad", "aero/beta-rad", "velocities/mach", "velocities/vc-kts",
       "velocities/vt-fps", "flight-path/psi-gt-rad", "velocities/h-dot-fps",
       "fcs/aileron-pos-rad", "fcs/elevator-pos-rad", "fcs/rudder-pos-rad", "fcs/left-aileron-pos-rad",
       "fcs/flaperon-mix-rad", "fcs/lef-pos-rad", "fcs/throttle-pos-norm",
       "propulsion/engine/n1", "propulsion/engine/n2", "propulsion/engine/thrust-lbs"]
)


def _plant(alt_ft, psi_deg):
    return HostPlant(lat_deg=HOST_P1_IC_LAT_DEG, lon_deg=HOST_P1_IC_LON_DEG, alt_ft=alt_ft, psi_deg=psi_deg,
                     vc_kts=HOST_IC_VC_KTS, fuel_mode="host_full", gear_mode="host_up")


def record_one(out: Path, alt_ft, psi_deg, n_steps, cmd_fn, meta_extra):
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    plant = _plant(alt_ft, psi_deg)
    fdm = plant.fdm
    X = np.full((n_steps + 1, len(REC_COLS)), np.nan)
    cmd = np.full((n_steps + 1, 4), np.nan)

    def read(k):
        X[k] = [fdm[c] for c in REC_COLS]

    read(0)
    stop = "n_steps reached"
    n_done = 0
    for k in range(1, n_steps + 1):
        if fdm["position/h-sl-ft"] * 0.3048 < CRASH_ALT_M:
            stop = f"h-sl < {CRASH_ALT_M} m after row {k - 1}"
            break
        c = cmd_fn(k, fdm)
        cmd[k] = c
        plant.step(*[float(x) for x in c])
        read(k)
        n_done = k
    X = np.ascontiguousarray(X[:n_done + 1])
    cmd = np.ascontiguousarray(cmd[:n_done + 1])
    meta = {"init": {"lat_deg": HOST_P1_IC_LAT_DEG, "lon_deg": HOST_P1_IC_LON_DEG, "alt_ft": alt_ft,
                     "psi_deg": psi_deg, "vc_kts": HOST_IC_VC_KTS},
            "n_steps_requested": n_steps, "n_steps_recorded": n_done, "stop_reason": stop,
            "jsbsim_version": jsbsim_version(), "f16_xml_sha256": f16_xml_sha256(),
            "hostplant": {"fuel_mode": "host_full", "gear_mode": "host_up", "dt_s": DT_S},
            "X_sha256": hashlib.sha256(X.tobytes()).hexdigest(), "argv": sys.argv[1:], **meta_extra}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cols=np.array(REC_COLS), X=X, cmd=cmd, meta=np.array(json.dumps(meta)))
    return n_done, stop


def envelope_cmd_fn(p):
    held = {"c": None}

    def fn(k, fdm):
        # 10 Hz: recompute at rows 1, 7, 13, ... from the state of row k-1, hold 6 steps
        if (k - 1) % CS.DECISION_STEPS == 0:
            t = torch.tensor([(k - 1) * DT_S], dtype=torch.float64)
            phi = torch.tensor([fdm["attitude/phi-rad"]], dtype=torch.float64)
            f = lambda v: torch.tensor([v], dtype=torch.float64)
            held["c"] = CS.turn_command(t, phi, f(p["throttle"]), f(p["pull"]), f(p["bank_deg"]))[0].tolist()
        return held["c"]
    return fn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=("envelope", "openloop", "fullgame"))
    a = ap.parse_args(argv)
    d = OUT / a.suite
    if a.suite == "envelope":
        n = int(round(CS.ENV_SECONDS * 60))
        for p in CS.envelope_grid():
            name = CS.envelope_name(p)
            r = record_one(d / f"{name}.npz", p["alt_ft"], p["psi_deg"], n, envelope_cmd_fn(p), {"case": p})
            print(name, r)
    elif a.suite == "openloop":
        for i in range(CS.OPEN_N):
            c = CS.openloop_case(i)
            C = c["cmd"]
            r = record_one(d / f"open_{i:03d}.npz", c["alt_ft"], c["psi_deg"], len(C) - 1,
                           lambda k, fdm, C=C: C[k], {"case": {k: v for k, v in c.items() if k != "cmd"}})
            if i % 20 == 0:
                print(i, r)
    else:
        for i, c in enumerate(CS.fullgame_cases()):
            C = c["cmd"]
            r = record_one(d / f"game_{i:02d}.npz", c["alt_ft"], c["psi_deg"], len(C) - 1,
                           lambda k, fdm, C=C: C[k], {"case": {k: v for k, v in c.items() if k != "cmd"}})
            print(i, c["dir"], c["seat"], c["seed"], c["alt_ft"], c["psi_deg"], r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
