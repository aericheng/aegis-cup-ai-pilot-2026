"""Plot the last seconds before a collision (or any round end), read-only.

Six panels, t = 0 at the last logged tick:
  (a) enemy position in side A's body frame (az/el, deg), colored by time
  (b) top view (east/north, m) and (c) side view (horizontal range/alt, m)
      of both aircraft, origin = side A position at window start
  (d) range, predicted CPA miss, break_side_signed
  (e) side A roll, side A merge_break target roll (replayed latch), side B roll
  (f) side A pull_cmd (= -elevator), aileron, nz; side B nz and pitch

The merge_break target roll is replayed from the logged obs with the same
rule as ``_hook_merge_break`` v3 (latch on the first merge_break tick of each
contiguous merge_break stretch; |break_side_signed| < 2 m -> -1.0 i.e. roll
right; otherwise +1.0 if > 0 else -1.0; target = -80 * side).

Usage:
  python tools/plot_collision.py --csv <round.csv> --out <png> [--pre-s 4.5]
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arena import geometry as geo  # noqa: E402
from arena.agents.bfm_v1 import BfmV1Config, _ned_to_body, compute_geometry  # noqa: E402
from arena.sim import OBS_ICD_KEY_NAMES  # noqa: E402

HZ = 60.0


def _obs(row: dict, side: str) -> np.ndarray:
    return np.array([float(row[f"{side}_" + k]) for k in OBS_ICD_KEY_NAMES])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pre-s", type=float, default=4.5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, newline="")))
    n = len(rows)
    start = max(0, n - int(round(args.pre_s * HZ)))
    cfg = BfmV1Config()

    # replay the merge_break latch from the first tick of the round so a
    # stretch that began before the window is latched correctly
    latched = None
    target_roll = np.full(n, np.nan)
    geoms = []
    for i, row in enumerate(rows):
        in_mb = "merge_break" in row["mode_a"]
        if i >= start or in_mb:
            g = compute_geometry(_obs(row, "a"), cfg)
        else:
            g = None
        if in_mb:
            if latched is None:
                bss = g.break_side_signed
                latched = -1.0 if abs(bss) < 2.0 else (1.0 if bss > 0 else -1.0)
            target_roll[i] = -80.0 * latched
        else:
            latched = None
        if i >= start:
            geoms.append(g)

    w = rows[start:]
    t = np.array([(k - (len(w) - 1)) / HZ for k in range(len(w))])
    f = lambda key: np.array([float(r[key]) for r in w])  # noqa: E731

    # enemy az/el in A body frame
    az, el = [], []
    for r, g in zip(w, geoms):
        o = _obs(r, "a")
        b = _ned_to_body(g.los_actual_ned, o[5], o[4], o[3])
        az.append(math.degrees(math.atan2(b[1], b[0])))
        el.append(math.degrees(math.atan2(-b[2], b[0])))

    # common local NED frame, origin = A at window start
    lat0, lon0 = float(w[0]["a_own_lat_deg"]), float(w[0]["a_own_lon_deg"])
    pos = {}
    for side in ("a", "b"):
        pts = [geo.latlon_alt_to_ned_m(float(r[f"{side}_own_lat_deg"]), float(r[f"{side}_own_lon_deg"]),
                                       float(r[f"{side}_own_alt_ft"]) * geo.FT2M, lat0, lon0) for r in w]
        pos[side] = np.array(pts)

    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    (ax_ae, ax_top), (ax_side, ax_rng), (ax_roll, ax_cmd) = axes

    sc = ax_ae.scatter(az, el, c=t, cmap="viridis", s=10)
    ax_ae.plot(az[0], el[0], "gs", ms=9, label="start")
    ax_ae.plot(az[-1], el[-1], "rX", ms=11, label="end (t=0)")
    ax_ae.axhline(0, color="0.85", lw=0.6)
    ax_ae.axvline(0, color="0.85", lw=0.6)
    ax_ae.set_xlabel("az (deg, + = right of A nose)")
    ax_ae.set_ylabel("el (deg, + = above A nose)")
    ax_ae.set_title("enemy direction in A body frame")
    ax_ae.legend(fontsize=8)
    fig.colorbar(sc, ax=ax_ae, label="t (s)")

    for side, color, name in (("a", "tab:blue", "A (ours)"), ("b", "tab:red", "B (enemy)")):
        p = pos[side]
        ax_top.plot(p[:, 1], p[:, 0], color=color, label=name)
        ax_top.plot(p[0, 1], p[0, 0], "o", color=color)
        ax_top.plot(p[-1, 1], p[-1, 0], "X", color=color, ms=10)
        horiz = np.hypot(p[:, 0], p[:, 1])
        ax_side.plot(t, -p[:, 2], color=color, label=f"{name} alt")
    ax_top.set_xlabel("east (m)")
    ax_top.set_ylabel("north (m)")
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_title("top view (o = window start, X = end)")
    ax_top.legend(fontsize=8)
    ax_side.set_xlabel("t (s)")
    ax_side.set_ylabel("altitude (m, local)")
    ax_side.set_title("altitude")
    ax_side.legend(fontsize=8)

    ax_rng.plot(t, f("distance_m"), label="range (m)")
    ax_rng.plot(t, [g.predicted_miss_m for g in geoms], label="predicted CPA miss (m)")
    ax_rng.plot(t, [g.break_side_signed for g in geoms], label="break_side_signed (m)")
    ax_rng.axhline(15.0, color="k", ls="--", lw=1, label="collision 15 m")
    ax_rng.axhline(0.0, color="0.85", lw=0.6)
    ax_rng.set_xlabel("t (s)")
    ax_rng.set_title("range / CPA geometry (A's view)")
    ax_rng.legend(fontsize=8)

    ax_roll.plot(t, f("a_own_roll_deg"), color="tab:blue", label="A roll")
    ax_roll.plot(t, target_roll[start:], color="tab:blue", ls="--", label="A merge_break target roll")
    ax_roll.plot(t, f("b_own_roll_deg"), color="tab:red", label="B roll")
    ax_roll.plot(t, f("a_own_pitch_deg"), color="tab:cyan", lw=0.8, label="A pitch")
    ax_roll.plot(t, f("b_own_pitch_deg"), color="tab:orange", lw=0.8, label="B pitch")
    ax_roll.set_xlabel("t (s)")
    ax_roll.set_ylabel("deg")
    ax_roll.set_title("attitudes")
    ax_roll.legend(fontsize=8)

    ax_cmd.plot(t, -f("a_elevator"), color="tab:red", label="A pull_cmd (-elevator)")
    ax_cmd.plot(t, f("a_aileron"), color="tab:blue", label="A aileron")
    ax_cmd.plot(t, f("a_throttle"), color="tab:purple", lw=0.8, label="A throttle")
    ax_cmd.plot(t, f("a_own_g_acc"), color="tab:green", label="A nz (g)")
    ax_cmd.plot(t, f("b_own_g_acc"), color="0.3", label="B nz (g)")
    ax_cmd.set_xlabel("t (s)")
    ax_cmd.set_title("A commands, both nz")
    ax_cmd.legend(fontsize=8)

    mb = ["merge_break" in r["mode_a"] for r in w]
    for ax in (ax_side, ax_rng, ax_roll, ax_cmd):
        for k in range(len(w)):
            if mb[k] and (k == 0 or not mb[k - 1]):
                k2 = k
                while k2 + 1 < len(w) and mb[k2 + 1]:
                    k2 += 1
                ax.axvspan(t[k], t[k2], color="tab:orange", alpha=0.08)
    fig.suptitle(f"{args.csv}\nlast {args.pre_s:g} s; shaded = A in merge_break; t=0 = last tick")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
