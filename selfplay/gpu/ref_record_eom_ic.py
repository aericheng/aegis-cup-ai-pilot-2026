"""6b-2 eom: record the EOM hidden state that the reference runs do not show.

For every selfplay/out/gpu/ref/runs/*.npz this rebuilds the aircraft exactly as
arena/host_plant.py _build() does (same writes, same order; the constants are
imported from arena.host_plant) and reads, right after fdm.run_ic():

    velocities/eci-[xyz]-fps            Vi_ic   (dqInertialVelocity entries)
    accelerations/[uvw]idot-ft_sec2     a_ic    (dqUVWidot entry pushed by the first run())
    position/eci-[xyz]-ft               r_ic    (= ECEF at IC, epa = 0)
    velocities/[pqr]i-rad_sec           PQRi_ic (with q_ic gives the first quaternion step)
    FGPropagate::GetTec2b()             Tec2b_ic (= Ti2b at IC, since Tec2i = I)

then finishes the build (first run(), active_engine, set-running), reads
Tec2b of row 0 and checks a set of row-0 columns against the recorded row 0
bit for bit.  For the runs in REPLAY it then replays the recorded commands
the way HostPlant.step() does (commands, four tanks full, run()) and stores
Tec2b of every row (checking eci position and velocity against the record).

Output (selfplay/out/gpu/ref/runs_extra/eom/):
    ic_history.npz   names (F,), vi_ic, uidot_ic, r_ic, pqri_ic (F,3),
                     tec2b_ic, tec2b_row0 (F,3,3), row0_ok (F,)
    tec2b_<stem>.npz tec2b (N+1,3,3) for the REPLAY runs, replay_ok

Usage (repo root):
    .venv/Scripts/python.exe -B tools/safe_run.py --mem-gb 4 --job-mem-gb 16 --timeout 3000 -- \
        .venv/Scripts/python.exe -B selfplay/gpu/ref_record_eom_ic.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import jsbsim  # noqa: E402

from arena.host_plant import (AIRCRAFT, COMMAND_PROPS, DT_S, FULL_TANK_WRITES,  # noqa: E402
                              GEAR_UP_WRITES)

RUNS = REPO / "selfplay/out/gpu/ref/runs"
OUT_DIR = REPO / "selfplay/out/gpu/ref/runs_extra/eom"
CHECK = ["position/eci-x-ft", "position/eci-y-ft", "position/eci-z-ft",
         "velocities/eci-x-fps", "velocities/eci-y-fps", "velocities/eci-z-fps",
         "accelerations/uidot-ft_sec2", "accelerations/widot-ft_sec2", "attitude/psi-rad"]
REPLAY_CHECK = ["position/eci-x-ft", "position/eci-y-ft", "position/eci-z-ft",
                "velocities/eci-x-fps", "velocities/eci-y-fps", "velocities/eci-z-fps",
                "attitude/phi-rad", "attitude/theta-rad", "attitude/psi-rad"]
# a spread of profiles, including the rows where Euler angles are ill-conditioned
REPLAY = ["a_zero_h15000", "e2_pump_p1.2_h15000", "f_dive45_h25000", "f_climb45_thr1_h8000",
          "e_pull_t0.4_b0_h20000", "e2_hipull_t0.0_b0_h36000", "L_thrrand_h25000",
          "d_rand_nofloor_1", "g_low_ab_800", "c_thrrand_h30000"]


def build(ic: dict):
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    if not fdm.load_model(AIRCRAFT):
        raise RuntimeError("load_model failed")
    fdm.set_dt(DT_S)
    fdm["ic/lat-gc-deg"] = ic["lat_deg"]
    fdm["ic/long-gc-deg"] = ic["lon_deg"]
    fdm["ic/h-sl-ft"] = ic["alt_ft"]
    fdm["ic/psi-true-deg"] = ic["psi_deg"]
    fdm["ic/theta-deg"] = 0.0
    fdm["ic/phi-deg"] = 0.0
    fdm["ic/vc-kts"] = ic["vc_kts"]
    if not fdm.run_ic():
        raise RuntimeError("run_ic failed")
    cap = {"vi_ic": [fdm[f"velocities/eci-{a}-fps"] for a in "xyz"],
           "uidot_ic": [fdm[f"accelerations/{a}idot-ft_sec2"] for a in "uvw"],
           "r_ic": [fdm[f"position/eci-{a}-ft"] for a in "xyz"],
           "pqri_ic": [fdm[f"velocities/{a}i-rad_sec"] for a in "pqr"],
           "tec2b_ic": np.array(fdm.get_propagate().get_Tec2b(), dtype=np.float64)}
    fdm["propulsion/starter_cmd"] = 1
    for prop, value in GEAR_UP_WRITES:
        fdm[prop] = value
    fdm["propulsion/refuel"] = 1
    for prop, lbs in FULL_TANK_WRITES:
        fdm[prop] = lbs
    fdm.run()
    fdm["propulsion/active_engine"] = True
    fdm["propulsion/set-running"] = -1
    cap["tec2b_row0"] = np.array(fdm.get_propagate().get_Tec2b(), dtype=np.float64)
    return fdm, cap


def replay(fdm, cmd, X, cols):
    T = np.empty((len(cmd), 3, 3))
    T[0] = np.array(fdm.get_propagate().get_Tec2b())
    ok = True
    idx = [cols.index(n) for n in REPLAY_CHECK]
    for k in range(1, len(cmd)):
        for prop, value in zip(COMMAND_PROPS, cmd[k]):
            fdm[prop] = float(value)
        for prop, lbs in FULL_TANK_WRITES:
            fdm[prop] = lbs
        fdm.run()
        T[k] = np.array(fdm.get_propagate().get_Tec2b())
        if ok and any(fdm[n] != X[k, i] for n, i in zip(REPLAY_CHECK, idx)):
            ok = False
            print(f"  replay diverges at row {k}")
    return T, ok


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "ic_history.npz"
    if out.exists():
        print(f"refusing to overwrite {out}")
        return 2
    files = sorted(RUNS.glob("*.npz"))
    acc = {k: [] for k in ("names", "vi_ic", "uidot_ic", "r_ic", "pqri_ic", "tec2b_ic", "tec2b_row0", "row0_ok")}
    all_ok = True
    for f in files:
        d = np.load(f, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        cols = list(d["cols"])
        X = d["X"]
        hp = meta["hostplant"]
        if hp.get("fuel_mode") != "host_full" or hp.get("gear_mode") != "host_up":
            raise RuntimeError(f"{f.name}: unexpected hostplant settings {hp}")
        fdm, cap = build(meta["init"])
        ok = all(fdm[n] == X[0, cols.index(n)] for n in CHECK)
        all_ok &= ok
        acc["names"].append(f.stem)
        acc["row0_ok"].append(ok)
        for k, v in cap.items():
            acc[k].append(np.asarray(v, dtype=np.float64))
        if f.stem in REPLAY:
            T, rok = replay(fdm, d["cmd"], X, cols)
            all_ok &= rok
            np.savez(OUT_DIR / f"tec2b_{f.stem}.npz", tec2b=T, replay_ok=np.array(rok))
            print(f"replayed {f.stem}: {len(T)} rows, bit-exact={rok}")
    np.savez(out, **{k: np.array(v) for k, v in acc.items()})
    print(f"{len(files)} files, row0 bit-exact: {sum(acc['row0_ok'])}/{len(files)} -> {out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
