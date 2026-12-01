"""The 6b-1 reference batch definition: prints one ref_record.py command line
per job (deterministic list; seeds fixed). Run them with xargs -P, each wrapped
in tools/safe_run.py. Output npz files go to --out-dir (existing files are
skipped, so the batch can be resumed).

    .venv/Scripts/python.exe -B selfplay/gpu/ref_batch.py --out-dir selfplay/out/gpu/ref/runs > jobs.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

HZ = 60


def jobs():
    J = []  # (name, seed, seconds, profile, alt_ft, heading_deg)
    seed = 1000

    def add(name, secs, prof, alt, hdg=0, sd=None):
        nonlocal seed
        seed += 1
        J.append((name, seed if sd is None else sd, secs, prof, alt, hdg))

    # (a) all-zero commands, straight flight
    for alt in (3000, 8000, 15000, 25000, 35000):
        add(f"a_zero_h{alt}", 30, "zero", alt, hdg=(alt // 1000 * 17) % 360)

    # (b) single-axis steps and square waves
    durs = (0.5, 1.0, 2.0, 4.0)
    alts = (6000, 12000, 18000, 25000)
    n = 0
    for ax in ("elev", "ail", "rud"):
        for amp in (0.25, 0.5, 1.0):
            for sgn in (1, -1):
                d = durs[n % 4]
                alt = alts[n % 4]
                a = amp * sgn
                add(f"b_step_{ax}_{a:+.2f}_d{d}_h{alt}", 20, f"step:{ax}:{a}:{d}", alt, hdg=(n * 37) % 360)
                n += 1
    for ax in ("elev", "ail", "rud"):
        for amp in (0.25, 0.5, 1.0):
            per = (1.0, 2.0, 4.0)[n % 3]
            alt = alts[n % 4]
            add(f"b_sq_{ax}_{amp:.2f}_p{per}_h{alt}", 24, f"square:{ax}:{amp}:{per}", alt, hdg=(n * 29) % 360)
            n += 1
    # with high and low throttle baselines
    for ax in ("elev", "ail"):
        for thr in (0.0, 1.0):
            add(f"b_sq_{ax}_0.50_thr{thr}", 24, f"square:{ax}:0.5:2.0:{thr}", 20000, hdg=90)

    # (c) throttle
    add("c_thrseq_h25000", 60, "thrseq", 25000)
    add("c_thrseq_h12000", 60, "thrseq", 12000, hdg=180)
    add("c_thrseq_h35000", 60, "thrseq", 35000, hdg=270)
    for i, alt in enumerate((10000, 20000, 30000)):
        add(f"c_thrrand_h{alt}", 60, "thrrand", alt, hdg=i * 100)

    # (d) piecewise-constant random, all four axes
    for i, alt in enumerate((6000, 10000, 15000, 20000, 25000, 30000, 38000, 15000, 20000, 25000, 10000, 30000)):
        add(f"d_rand_floor2000_{i}", 40 if i % 2 else 60, "rand:2000", alt, hdg=(i * 53) % 360)
    for i, alt in enumerate((20000, 30000, 40000, 25000)):
        add(f"d_rand_nofloor_{i}", 30, "rand", alt, hdg=(i * 71) % 360)
    for i, alt in enumerate((4000, 8000, 5000)):
        add(f"d_rand_floor500_{i}", 40, "rand:500", alt, hdg=i * 120)

    # (e) sustained pull to high alpha
    k = 0
    for thr in (0.0, 0.4, 1.0):
        for bank in (0, 60):
            for alt in (1800, 3000, 6000, 9000, 12000, 20000, 30000):
                add(f"e_pull_t{thr}_b{bank}_h{alt}", 30, f"pull:{thr}:2:{bank}:300", alt, hdg=(k * 41) % 360)
                k += 1
    for alt in (2500, 9000, 20000, 14000, 25000, 5000):
        for m in (0.9, 1.0):
            add(f"e_pullm{m}_h{alt}", 60, f"pull:1.0:2:0:300:{m}", alt, hdg=(alt // 100) % 360)
    for alt in (2500, 9000, 14000):
        add(f"e_pullm0.9_b50_h{alt}", 60, f"pull:1.0:2:50:300:0.9", alt, hdg=(alt // 100) % 360)

    # (e2) gap fillers found with ref_coverage.py: alpha>20 at low altitude / moderate Mach
    # (steep-bank idle pull) and alpha>20 at M>0.8 above 5 km (high-altitude pull)
    for alt in (1000, 1500, 2200):
        for bank in (70, 85):
            add(f"e2_lowpull_b{bank}_h{alt}", 25, f"pull:0.0:4:{bank}:250", alt, hdg=(alt // 10 + bank) % 360)
    for alt in (33000, 36000, 40000, 44000):
        for thr, bank in ((0.0, 0), (1.0, 0), (0.0, 50), (1.0, 50)):
            add(f"e2_hipull_t{thr}_b{bank}_h{alt}", 30, f"pull:{thr}:5:{bank}:250", alt, hdg=(alt // 100 + bank) % 360)
    # attempts at alpha>20 with M>0.8 below 5 km (physically not reached, see README)
    for alt in (4000, 9000, 15000):
        for per in (0.6, 1.2, 2.4):
            add(f"e2_pump_p{per}_h{alt}", 30, f"square:elev:-1.0:{per}:1.0", alt, hdg=(alt // 100) % 360)
    for alt in (6000, 14000):
        add(f"e2_pullm0.85_h{alt}", 50, "pull:1.0:6:0:250:0.85", alt, hdg=(alt // 100) % 360)
        add(f"e2_pullm0.85_b30_h{alt}", 50, "pull:1.0:6:30:250:0.85", alt, hdg=(alt // 100) % 360)

    # (f) dive and zoom climb
    for g in (-20, -45, -70):
        for alt in (15000, 25000, 38000):
            add(f"f_dive{-g}_h{alt}", 45, f"dive:{g}", alt, hdg=(alt // 100 + g) % 360)
    for g in (30, 60, 80):
        for alt in (5000, 10000, 15000):
            add(f"f_climb{g}_h{alt}", 60, f"climb:{g}", alt, hdg=(alt // 100 + g) % 360)
    add("f_climb45_thr1_h8000", 60, "climb:45:0.35:1.0", 8000)

    # (g) low altitude
    for mode in ("idle", "mil", "ab", "rand"):
        for hold in (1200, 2500):
            add(f"g_low_{mode}_{hold}", 60, f"lowalt:{hold}:{mode}", 3000, hdg=(hold // 10) % 360)
    for i in range(4):
        add(f"g_low_rand_{i}", 40, "lowalt:1500:rand", 4000, hdg=i * 90)
    add("g_low_idle_800", 60, "lowalt:800:idle", 2500)
    add("g_low_ab_800", 60, "lowalt:800:ab", 2500)

    # 300 s long runs
    add("L_rand_floor3000_h20000", 300, "rand:3000", 20000, hdg=10)
    add("L_thrrand_h25000", 300, "thrrand", 25000, hdg=100)
    add("L_lowalt_rand_h3000", 300, "lowalt:2000:rand", 3000, hdg=200)
    add("L_rand_floor2000_h30000", 300, "rand:2000", 30000, hdg=300)
    add("L_lowalt_rand_h5000", 300, "lowalt:3000:rand", 5000, hdg=45)
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default=None, help="name prefix filter")
    a = ap.parse_args()
    out = Path(a.out_dir)
    for name, seed, secs, prof, alt, hdg in jobs():
        if a.only and not name.startswith(a.only):
            continue
        if (out / f"{name}.npz").exists():
            continue
        print(
            f".venv/Scripts/python.exe -B selfplay/gpu/ref_record.py --seed {seed} --n-steps {secs * HZ} "
            f"--profile {prof} --init-alt-ft {alt} --init-heading-deg {hdg} --out {out.as_posix()}/{name}.npz"
        )


if __name__ == "__main__":
    main()
