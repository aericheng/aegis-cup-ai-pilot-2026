"""Dump the JSBSim property catalog of a host_1008 / host_full / gear-up F-16
(arena.host_plant.HostPlant) with current values, flags and recording status,
and check the property names that port_inventory.md section 6 marks
"unverified".

    .venv/Scripts/python.exe -B selfplay/gpu/ref_catalog.py --out selfplay/out/gpu/ref/property_catalog.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ref_record as rr  # noqa: E402
from arena.host_plant import HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG  # noqa: E402

# port_inventory.md section 6, the names marked [unverified] (+ speedbrake/gear ones queried in 2.2)
UNVERIFIED = [
    "forces/fbx-aero-lbs", "forces/fby-aero-lbs", "forces/fbz-aero-lbs",
    "forces/fbx-prop-lbs", "moments/l-aero-lbsft", "moments/m-aero-lbsft", "moments/n-aero-lbsft",
    "forces/fwx-aero-lbs",
    "propulsion/engine/n1", "propulsion/engine/n2", "propulsion/engine/thrust-lbs",
    "propulsion/engine/fuel-flow-rate-pps", "propulsion/engine/set-running",
    "propulsion/engine[0]/IdleThrust", "propulsion/engine[0]/MilThrust", "propulsion/engine/IdleThrust",
    "propulsion/engine/MilThrust", "propulsion/total-fuel-lbs",
    "propulsion/tank[0]/contents-lbs", "propulsion/tank[1]/contents-lbs",
    "propulsion/tank[2]/contents-lbs", "propulsion/tank[3]/contents-lbs",
    "atmosphere/density-altitude",
    "inertia/weight-lbs", "inertia/cg-x-in", "inertia/cg-y-in", "inertia/cg-z-in", "inertia/ixx-slugs_ft2",
    "atmosphere/rho-slugs_ft3", "atmosphere/a-fps", "atmosphere/T-R", "atmosphere/P-psf",
    "fcs/speedbrake-pos-rad", "gear/gear-pos-norm",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--alt-ft", type=float, default=20000.0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    plant = rr.build_plant(HOST_P1_IC_LAT_DEG, HOST_P1_IC_LON_DEG, a.alt_ft, 0.0, 340.0)
    fdm = plant.fdm
    cat = rr.parse_catalog(fdm.query_property_catalog(""))
    cols, excluded = rr.discover(fdm)
    recorded = set(cols)
    exc = dict(excluded)
    lines = [
        f"# JSBSim {rr.jsbsim_version()} property catalog, f16 (sha256 {rr.f16_xml_sha256()})",
        f"# HostPlant host_full/host_up, init alt {a.alt_ft} ft, vc 340 kt, row-0 state (after first run())",
        f"# {len(cat)} catalog entries; {len(recorded)} recorded by ref_record.py (REC), the rest listed with reason",
        "# format: name | flags | value | status",
    ]
    for name, flags in cat:
        val = ""
        if "R" in flags:
            try:
                val = repr(float(fdm[name]))
            except Exception as exc_:  # noqa: BLE001
                val = f"<read error {type(exc_).__name__}>"
        if name in recorded:
            st = "REC"
        elif name in exc:
            st = f"EXCLUDED: {exc[name]}"
        elif not name.startswith(rr.PREFIXES):
            st = "not recorded: outside the requested prefixes"
        else:
            st = "not recorded"
        lines.append(f"{name} | {flags} | {val} | {st}")
    lines += ["", "# extra names recorded that are NOT in the catalog listing (read directly):"]
    in_cat = {n for n, _ in cat}
    for c in cols:
        if c not in in_cat:
            lines.append(f"{c} | extra | {float(fdm[c])!r} | REC")
    lines += ["", "# port_inventory.md section 6 names marked [unverified]: existence by direct read + catalog listing"]
    for n in UNVERIFIED:
        try:
            v = float(fdm[n])
            ex = f"EXISTS (value {v!r})"
        except Exception as exc_:  # noqa: BLE001
            ex = f"MISSING ({type(exc_).__name__})"
        lines.append(f"{n} | in_catalog={n in in_cat} | {ex}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
