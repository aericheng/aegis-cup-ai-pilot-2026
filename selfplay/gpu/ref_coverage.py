"""Coverage check for the 6b-1 reference npz files (PLAN.md section 4.1).

27 bins: alpha (aero/alpha-deg, signed) <10 / 10-20 / >20 deg
       x Mach (velocities/mach) <0.4 / 0.4-0.8 / >0.8
       x altitude (position/h-sl-ft) <1 / 1-5 / >5 km.
Every recorded row (incl. row 0) is one sample. Also: afterburner steps,
alpha>15 steps, distinct values of every f16 switch output, lef/tef ranges,
command ranges.

    .venv/Scripts/python.exe -B selfplay/gpu/ref_coverage.py --runs selfplay/out/gpu/ref/runs --out selfplay/out/gpu/ref/coverage.md
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import jsbsim  # noqa: E402

KM_PER_FT = 0.0003048
A_EDGES = (10.0, 20.0)
M_EDGES = (0.4, 0.8)
H_EDGES = (1.0, 5.0)
A_LAB = ("alpha<10", "alpha 10-20", "alpha>20")
M_LAB = ("M<0.4", "M 0.4-0.8", "M>0.8")
H_LAB = ("h<1km", "h 1-5km", "h>5km")


def switch_names():
    p = Path(jsbsim.get_default_root_dir()) / "aircraft" / "f16" / "f16.xml"
    root = ET.parse(p).getroot()
    out = []
    for ch in root.find("flight_control").findall("channel"):
        for comp in ch.findall("switch"):
            nm = comp.get("name")
            out.append(nm if "/" in nm else "fcs/" + nm)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="directories (searched recursively) or npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None, help="optional: write the raw numbers here")
    a = ap.parse_args(argv)

    files = []
    for r in a.runs:
        p = Path(r)
        files += sorted(p.rglob("*.npz")) if p.is_dir() else [p]
    if not files:
        raise SystemExit("no npz files")

    sw = switch_names()
    counts = np.zeros((3, 3, 3), dtype=np.int64)  # alpha, mach, h
    per_file_bins = {}
    total = 0
    ab_steps = alpha15 = alpha_neg10 = 0
    sw_vals = {n: set() for n in sw}
    sw_rng = {n: [np.inf, -np.inf] for n in sw}
    amax = np.full((3, 3), -np.inf)  # max alpha per (Mach, h) bin
    nzmin = np.full((3, 3), np.inf)
    rng_cols = {n: [np.inf, -np.inf] for n in (
        "fcs/lef-pos-rad", "fcs/lef-pos-deg", "fcs/lef-pos-norm", "fcs/tef-pos-rad", "fcs/tef-pos-norm",
        "fcs/throttle-pos-norm", "aero/alpha-deg", "aero/beta-deg", "velocities/mach", "position/h-sl-ft",
        "accelerations/n-pilot-z-norm", "aero/qbar-psf", "aero/stall-hyst-norm")}
    cmd_rng = np.array([[np.inf, -np.inf]] * 4)
    alt_min_m = np.inf
    n_files = 0
    for f in files:
        d = np.load(f, allow_pickle=False)
        cols = list(d["cols"])
        ix = {c: i for i, c in enumerate(cols)}
        X = d["X"]
        n_files += 1
        al = X[:, ix["aero/alpha-deg"]]
        ma = X[:, ix["velocities/mach"]]
        hk = X[:, ix["position/h-sl-ft"]] * KM_PER_FT
        ai = np.digitize(al, A_EDGES)
        mi = np.digitize(ma, M_EDGES)
        hi = np.digitize(hk, H_EDGES)
        c = np.zeros((3, 3, 3), dtype=np.int64)
        np.add.at(c, (ai, mi, hi), 1)
        counts += c
        per_file_bins[f.name] = int((c > 0).sum())
        total += len(X)
        ab_steps += int((X[:, ix["derived/aug-active"]] > 0.5).sum())
        alpha15 += int((al > 15.0).sum())
        alpha_neg10 += int((al < -10.0).sum())
        nz = X[:, ix["accelerations/n-pilot-z-norm"]]
        for jm in range(3):
            for kh in range(3):
                m = (mi == jm) & (hi == kh)
                if m.any():
                    amax[jm, kh] = max(amax[jm, kh], float(al[m].max()))
                    nzmin[jm, kh] = min(nzmin[jm, kh], float(nz[m].min()))
        for n in sw:
            if n in ix:
                u = np.unique(X[:, ix[n]])
                sw_vals[n].update(u.tolist() if len(u) <= 64 else u[:64].tolist())
                sw_rng[n][0] = min(sw_rng[n][0], float(u[0]))
                sw_rng[n][1] = max(sw_rng[n][1], float(u[-1]))
                if len(u) > 64:
                    sw_vals[n].update(range(1000))  # mark as continuous (>64 distinct values)
        for n, r in rng_cols.items():
            r[0] = min(r[0], float(X[:, ix[n]].min()))
            r[1] = max(r[1], float(X[:, ix[n]].max()))
        cm = d["cmd"][1:]
        if len(cm):
            cmd_rng[:, 0] = np.minimum(cmd_rng[:, 0], cm.min(axis=0))
            cmd_rng[:, 1] = np.maximum(cmd_rng[:, 1], cm.max(axis=0))
        alt_min_m = min(alt_min_m, float(X[:, ix["position/h-sl-ft"]].min()) * 0.3048)

    L = []
    L.append("# 6b-1 reference data coverage")
    L.append("")
    L.append(f"files: {n_files}, total samples (rows): {total}; minimum altitude seen: {alt_min_m:.1f} m")
    L.append("")
    L.append("## 27 bins (samples per bin; target >= 200)")
    L.append("")
    L.append("| alpha | Mach | h<1km | h 1-5km | h>5km |")
    L.append("|---|---|---:|---:|---:|")
    for i in range(3):
        for j in range(3):
            row = counts[i, j]
            L.append(f"| {A_LAB[i]} | {M_LAB[j]} | " + " | ".join(
                (f"**{v}**" if v < 200 else str(v)) for v in row) + " |")
    ok = int((counts >= 200).sum())
    L.append("")
    L.append(f"bins with >= 200 samples: **{ok} / 27**; bins with 0 samples: {int((counts == 0).sum())}")
    short = [(A_LAB[i], M_LAB[j], H_LAB[k], int(counts[i, j, k]))
             for i in range(3) for j in range(3) for k in range(3) if counts[i, j, k] < 200]
    if short:
        L.append("")
        L.append("bins below 200: " + "; ".join(f"[{x[0]}, {x[1]}, {x[2]}] = {x[3]}" for x in short))
    L.append("")
    L.append("## other counts")
    L.append("")
    L.append(f"- afterburner active steps (throttle-pos > 1, i.e. AugmentCmd > 0): {ab_steps}")
    L.append(f"- alpha > 15 deg steps: {alpha15}")
    L.append(f"- alpha < -10 deg steps (negative alpha, in the alpha<10 bins): {alpha_neg10}")
    L.append("")
    L.append("## f16 flight_control switch outputs: distinct values seen")
    L.append("")
    L.append("| switch | min | max | distinct values |")
    L.append("|---|---:|---:|---|")
    for n in sw:
        v = sorted(sw_vals[n])
        if len(v) > 64:
            shown = "continuous (> 64 distinct values; the switch passes a signal through)"
        else:
            shown = f"{len(v)}: " + ", ".join(f"{x:.6g}" for x in v)
        L.append(f"| {n} | {sw_rng[n][0]:.6g} | {sw_rng[n][1]:.6g} | {shown} |")
    L.append("")
    L.append("## max alpha (deg) and min n-pilot-z (g, HOST sign: pulling up is negative) per (Mach, altitude) bin")
    L.append("")
    L.append("| Mach | h<1km | h 1-5km | h>5km |")
    L.append("|---|---|---|---|")
    for j in range(3):
        L.append(f"| {M_LAB[j]} | " + " | ".join(
            (f"{amax[j, k]:.1f} / {nzmin[j, k]:.2f}" if np.isfinite(amax[j, k]) else "-") for k in range(3)) + " |")
    L.append("")
    if short:
        L.append("")
        L.append("## bins below 200: what was tried, why they are not reached")
        L.append("")
        for (al_, ma_, h_, n_) in short:
            j = M_LAB.index(ma_)
            k = H_LAB.index(h_)
            L.append(f"- [{al_}, {ma_}, {h_}] = {n_} samples. Max alpha ever recorded in the (Mach, altitude) bin "
                     f"containing it: {amax[j, k]:.1f} deg, with min n-pilot-z {nzmin[j, k]:.2f} g.")
        L.append("")
        L.append("Tried (all in ref_batch.py): full-back-stick pulls (e_pull*, e2_hipull*) at throttle 0/0.4/1 and bank 0/30/50/60 deg from 1,000-44,000 ft; "
                 "level acceleration to Mach 0.85/0.9/0.95/1.0 at full afterburner and then full back stick held >= 2-6 s after alpha > 22 "
                 "(e_pullm*, e2_pullm*); elevator pumping at 0.6/1.2/2.4 s period at Mach ~0.9 (e2_pump*); full-travel random commands (d_rand*); "
                 "dives to Mach 1.4 and pull-outs (f_dive*). At Mach > 0.8 below 5 km the flight-control law (g limiter, alpha limiter) holds alpha "
                 "to the values in the table while normal load factor reaches 9-13 g; alpha > 20 only shows up once Mach has decayed below 0.8 "
                 "or at high altitude (> 5 km, mostly > 9 km), where dynamic pressure is low. Not reachable with the four HostPlant commands, so no further profile was added.")
    L.append("## ranges")
    L.append("")
    L.append("| quantity | min | max |")
    L.append("|---|---:|---:|")
    for n, r in rng_cols.items():
        L.append(f"| {n} | {r[0]:.6g} | {r[1]:.6g} |")
    for nm, r in zip(("aileron cmd", "elevator cmd", "rudder cmd", "throttle cmd"), cmd_rng):
        L.append(f"| {nm} | {r[0]:.6g} | {r[1]:.6g} |")
    L.append("")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    if a.json:
        Path(a.json).write_text(json.dumps({
            "bins": counts.tolist(), "total": total, "n_files": n_files, "ab_steps": ab_steps,
            "alpha15": alpha15, "per_file_nonempty_bins": per_file_bins}, indent=1), encoding="utf-8")
    print(f"bins>=200: {ok}/27, total rows {total}, AB steps {ab_steps}, alpha>15 {alpha15}")
    print("short bins:", short)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
