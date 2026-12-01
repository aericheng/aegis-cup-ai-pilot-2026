"""Baseline table of DESIGN-sp6.md section 9.1 item 7: new 400-game runs next to the old 40-game traces and the
numbers printed in DESIGN-sp6.md section 7.2, with a flag where the old value lies outside the new 95 % interval.

    .venv/Scripts/python.exe -B selfplay/diag6/make_baseline.py --out-dir selfplay/out/sp-v6-p0/baseline \
        --k20 RUN --vs4 RUN [--note TEXT ...]

Old runs (read-only): selfplay/out/research/diag/runs/ sp5_50M_guard__vs__korea_gylee20k_rg (old 40 games k20),
sp5_50M_guard__vs__sp4_10M_guard (vs4), sp4_10M_guard__vs__korea_gylee20k_rg (sp4k20, the current best against 20k).
The old 40 games are the first 20 seeds x 2 seats, i.e. a subset of the new 400.
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402

from selfplay.diag6 import metrics as M  # noqa: E402

OLD = REPO / "selfplay" / "out" / "research" / "diag" / "runs"
OLD_RUNS = {"k20": OLD / "sp5_50M_guard__vs__korea_gylee20k_rg", "vs4": OLD / "sp5_50M_guard__vs__sp4_10M_guard",
            "sp4k20": OLD / "sp4_10M_guard__vs__korea_gylee20k_rg"}

# DESIGN-sp6.md lines 473-480, "sp-v5 50M + guard" column (all against Korea 20k, 40 games)
PRINTED_7_2_SP5 = {"ab_intent": "2%", "turn": "-0.55 deg/s", "nose_self": "1 (of 40; enemy first 34)", "ata10": "0.3%",
                   "tas": "100 m/s", "g": "0.7", "below300": "34 of 40"}


def wilson_row(k, n):
    return (k / n if n else None), M.wilson(k, n)


def rows(side):
    o, t3, t4, ab, nu = side["outcomes"], side["t3_defense"], side["t4_under_fire"], side["afterburner_share"], side["neutral_5_60s"]
    nf, lo = side["nose_on_first"], side["low_altitude"]
    G = o["games"]
    R = {}

    def add(key, label, val, ci, fmt):
        R[key] = {"label": label, "val": val, "ci": ci, "fmt": fmt}

    v, c = wilson_row(o["wins"], G)
    add("win", "win rate", v, c, "{:.1%}")
    v, c = wilson_row(o["killed"], G)
    add("killed", "shot down (killed) share", v, c, "{:.1%}")
    v, c = wilson_row(o["self_crash"], G)
    add("crash", "own ground crash share", v, c, "{:.1%}")
    add("ata10", "ATA<10 deg share (all 10 Hz samples)", side["ata_lt10"]["share"], side["ata_lt10"]["ci95_game_bootstrap"], "{:.2%}")
    add("t3", "T3: chased -> other gets cone within 15 s", t3["share"], t3["ci95_game_bootstrap"], "{:.1%}")
    for key, label, q, fmt in (("tas", "T4 TAS while other has cone (median, m/s)", t4["tas_mps"], "{:.1f}"),
                               ("g", "T4 G while other has cone (median)", t4["g"], "{:.2f}"),
                               ("thr_i", "T4 throttle intent while other has cone (median)", t4["throttle_intent"], "{:.2f}"),
                               ("thr_e", "T4 throttle executed while other has cone (median)", t4["throttle_executed"], "{:.2f}")):
        add(key, label, q["p50"] if q else None, q.get("median_ci95_game_bootstrap") if q else None, fmt)
    add("ab_intent", "full afterburner, intent (top level)", ab["intent"]["share"] if ab["intent"] else None,
        ab["intent"]["ci95_game_bootstrap"] if ab["intent"] else None, "{:.1%}")
    add("ab_exec", "full afterburner, executed (>=0.999)", ab["executed"]["share"], ab["executed"]["ci95_game_bootstrap"], "{:.1%}")
    q = nu["turn_rate_diff_degps"]
    add("turn", "neutral 5-60 s turn-rate diff (median, deg/s, self - other)", q["p50"], q.get("median_ci95_game_bootstrap"), "{:+.2f}")
    v, c = wilson_row(nf["self_first"], nf["games"])
    add("nose_self", "nose on first: self first (share of games)", v, c, "{:.1%}")
    v, c = wilson_row(nf["other_first"] + nf["tie"], nf["games"])
    add("nose_other", "nose on first: other first (ties counted here, as the old scripts)", v, c, "{:.1%}")
    v, c = wilson_row(lo["games_below_300m_trace"], lo["games"])
    add("below300", "games with own altitude < 300 m (10 Hz trace)", v, c, "{:.1%}")
    return R


def fmtv(row):
    if row["val"] is None:
        return "-"
    return row["fmt"].format(row["val"])


def fmtci(row):
    if row["ci"] is None:
        return ""
    return f" [{row['fmt'].format(row['ci'][0])} to {row['fmt'].format(row['ci'][1])}]"


def flag(new, old):
    """ok = old 40-game value inside the new 95 % interval; 'outside CI (small)' = outside but close; BIG = outside the
    interval AND the difference is at least half of the larger value (or >= 10 percentage points for a share)."""
    if new["val"] is None or old["val"] is None:
        return "n/a"
    if new["ci"] is None:
        return "n/a (no interval)"
    lo, hi = new["ci"]
    if lo <= old["val"] <= hi:
        return "ok"
    d = abs(new["val"] - old["val"])
    big = d >= 0.5 * max(abs(new["val"]), abs(old["val"])) or ("%" in new["fmt"] and d >= 0.10)
    return "**BIG**: old 40-game value outside the new 95% interval and far from it" if big else "outside CI, small difference"


def table(title, new_side, old_side, printed=None, old_label="old 40 games"):
    N, O = rows(new_side), rows(old_side)
    lines = [f"### {title}", "", f"| metric | new (n={new_side['outcomes']['games']} games) [95% CI] | {old_label} | DESIGN 7.2 printed | check |",
             "|---|---|---|---|---|"]
    flags = []
    for k, n in N.items():
        o = O[k]
        fl = flag(n, o)
        if "BIG" in fl:
            flags.append((title, n["label"], fmtv(n) + fmtci(n), fmtv(o)))
        lines.append(f"| {n['label']} | {fmtv(n)}{fmtci(n)} | {fmtv(o)} | {(printed or {}).get(k, '')} | {fl} |")
    lines.append("")
    return lines, flags


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k20", required=True, help="run dir: sp5 50M+guard vs korea 20k (400 games)")
    ap.add_argument("--vs4", required=True, help="run dir: sp5 50M+guard vs sp4 10M+guard (400 games)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--note", action="append", default=[])
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    if (out_dir / "baseline_metrics.json").exists() or (out_dir / "baseline_metrics.md").exists():
        raise SystemExit("refusing to overwrite an existing baseline")

    new = {"k20": M.build_report([a.k20])["runs"][0], "vs4": M.build_report([a.vs4])["runs"][0]}
    old = {k: M.build_report([str(p)])["runs"][0] for k, p in OLD_RUNS.items()}

    md = ["# Baseline mechanism metrics (DESIGN-sp6.md section 9.1 item 7)", "",
          f"generated {datetime.datetime.now().isoformat(timespec='seconds')} by selfplay/diag6/make_baseline.py (metrics definitions: selfplay/diag6/README.md)", "",
          "- L = sp-v5 50M + ground guard (snap_000050000000.npz), argmax actions, host_1008, 300 s, gate seeds SeedSequence(0).spawn(200) x 2 seats = 400 games per matchup.",
          "- Intervals: 95 % bootstrap over whole games (ATA, T3, afterburner shares, medians), Wilson for game-level proportions. Medians in T4 pool the samples of all games.",
          "- 'old 40 games' = the old trace under selfplay/out/research/diag/runs/ recomputed with the same diag6 code (identical to the old scripts, see diag/equivalence/equivalence.md); it is the first 20 seeds of the new runs.",
          "- check: ok = the old 40-game value lies inside the new 95 % interval; **BIG** = outside the interval and the difference is at least half of the larger value (or >= 10 percentage points for a share); 'outside CI, small difference' = outside but close. The 40 games are a subset of the 400, so this measures how unrepresentative the small sample was.", ""]
    md += [f"- {n}" for n in a.note]
    md.append("")
    all_flags = []
    for key, title, printed in (("k20", "sp-v5 50M+guard (L) vs Korea 20k (E) - side L", PRINTED_7_2_SP5),):
        ls, fl = table(title, new[key]["L"], old[key]["L"], printed)
        md += ls
        all_flags += fl
    ls, fl = table("sp-v5 50M+guard (L) vs Korea 20k (E) - side E (Korea 20k)", new["k20"]["E"], old["k20"]["E"])
    md += ls
    all_flags += fl
    ls, fl = table("sp-v5 50M+guard (L) vs sp-v4 10M+guard (E) - side L", new["vs4"]["L"], old["vs4"]["L"])
    md += ls
    all_flags += fl
    ls, fl = table("sp-v5 50M+guard (L) vs sp-v4 10M+guard (E) - side E (sp-v4 10M+guard)", new["vs4"]["E"], old["vs4"]["E"])
    md += ls
    all_flags += fl

    # reference: the current best against 20k, old 40 games only (not re-measured; 400 games were not asked for)
    ref = rows(old["sp4k20"]["L"])
    md += ["### reference: sp-v4 10M+guard vs Korea 20k, old 40 games only (not re-measured), side L", "",
           "| metric | old 40 games | DESIGN 7.2 printed (sp-v4 column) |", "|---|---|---|"]
    printed4 = {"ab_intent": "92%", "turn": "+0.35 deg/s", "nose_self": "19 (enemy first 13)", "ata10": "8.7%", "tas": "159 m/s", "g": "3.4", "below300": "1 of 40"}
    for k, r in ref.items():
        md.append(f"| {r['label']} | {fmtv(r)} | {printed4.get(k, '')} |")
    md.append("")
    md += ["## BIG differences between the old 40-game numbers and the new 400-game numbers", ""]
    if all_flags:
        md += ["| table | metric | new | old 40 |", "|---|---|---|---|"] + [f"| {t} | {m} | {n} | {o} |" for t, m, n, o in all_flags]
    else:
        md.append("none")
    md.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "baseline_metrics.json").write_text(json.dumps(M._py({
        "generated": datetime.datetime.now().isoformat(timespec="seconds"), "new": new, "old_40_games": old,
        "design_7_2_printed_sp5_vs_20k": PRINTED_7_2_SP5, "flags": [dict(zip(("table", "metric", "new", "old40"), f)) for f in all_flags],
        "notes": a.note}), indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"wrote {out_dir}/baseline_metrics.{{md,json}}; flags: {len(all_flags)}")


if __name__ == "__main__":
    main()
