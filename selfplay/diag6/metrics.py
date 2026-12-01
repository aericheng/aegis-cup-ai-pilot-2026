"""Mechanism metrics (DESIGN-sp6.md section 7.2) from traced runs, computed for BOTH sides of every run.

Input: one or more run directories written by selfplay/diag6/trace.py (or the old
selfplay/out/research/diag/trace.py; old runs lack the intent columns and the action-spec block, the
metrics then degrade and say so in ``notes``). Output: JSON + markdown.

Side naming: L = the side the run was started for with --L (the old scripts' "ours" / learner), E = the
other one. Every metric is computed twice, once per side as X with the other side as Y; for X = L the
definitions are bit-for-bit those of the old scripts, for X = E the roles swap (nothing else changes).

Old-script line references below are to selfplay/out/research/diag/analyze.py (A) and detail.py (D).
This module does not import them (they read hard-coded directories on import).

    .venv/Scripts/python.exe -B selfplay/diag6/metrics.py RUN_DIR [RUN_DIR ...] [--pool NAME] \
        [--out-json X.json] [--out-md X.md]

Conventions (A:1-11): alt m MSL, vt m/s TAS, angles deg, g pull-positive G, ATA_X = angle between X's nose and
the line X -> other, 10 Hz samples (every 6th 60 Hz tick, pre-step state), cone sample = X_t_att increased
since the previous sample (A:81-82).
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
import math  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

FORBIDDEN_OUT = REPO / "selfplay" / "out" / "research"
ASSUMED_BINS = 21  # only used (and flagged) for old traces whose results.json has no action spec
AB_EXEC = 0.999  # executed throttle counted as full afterburner (D:28)
G0 = 9.80665
DEF_VERSION = "diag6-metrics-1"


# ---------------------------------------------------------------- loading
def load_run(run_dir):
    """-> (meta dict from results.json, list of per-game dicts). Per-game dict: one numpy column per COLS entry,
    'res' (the results.json row), optional 'bins' (L decisions) / 'opp_bins' (E decisions), derived arrays."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    cols = meta["cols"]
    games = []
    for r in meta["games"]:
        z = np.load(run_dir / f"{r['seat']}_{r['seed']}.npz")
        S = z["S"]
        g = {c: S[:, i] for i, c in enumerate(cols)}
        g["res"] = r
        for k in ("bins", "opp_bins"):
            if k in z.files:
                g[k] = z[k]
        # A:57-60: every array is cut to the shortest of S and the decision rows (never differs in practice)
        n = len(S)
        for k in ("bins", "opp_bins"):
            if k in g:
                n = min(n, len(g[k]))
        g["_trunc"] = n < len(S)
        for k in list(g):
            if k not in ("res", "_trunc") and len(g[k]) >= n:
                g[k] = g[k][:n]
        derive(g)
        games.append(g)
    return meta, games


def derive(g):
    """A:67-83 reduced to what the metrics need: turn rate (A:70-75) and cone samples (A:81-82)."""
    t = g["t"]
    dt = np.diff(t, prepend=np.nan)
    for s in ("L", "E"):
        v = np.stack([g[f"{s}_vn"], g[f"{s}_ve"], g[f"{s}_vd"]], 1)
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        c = np.clip((u[1:] * u[:-1]).sum(1), -1, 1)
        g[f"{s}_turn"] = np.concatenate([[np.nan], np.degrees(np.arccos(c)) / dt[1:]])
        ta = g[f"{s}_t_att"]
        g[f"{s}_cone"] = np.concatenate([[False], np.diff(ta) > 1e-9])


# ---------------------------------------------------------------- small helpers
def _py(x):
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    return x


def quant(x, groups=None):
    """n (all values), mean, p25, p50, p75 -- the same percentiles as A:89-95 pct(). ``groups`` (optional): the same
    values split per game; adds a 95 % game-cluster bootstrap interval of the median."""
    x = np.asarray(x, float)
    n = int(len(x))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": n, "mean": None, "p25": None, "p50": None, "p75": None}
    p = np.percentile(x, (25, 50, 75))
    out = {"n": n, "mean": float(x.mean()), "p25": float(p[0]), "p50": float(p[1]), "p75": float(p[2])}
    if groups is not None:
        out["median_ci95_game_bootstrap"] = cluster_median_ci(groups)
    return out


def cluster_median_ci(groups, boot=500, seed=0):
    """95 % percentile-bootstrap interval of the pooled median, resampling whole games (fixed seed)."""
    groups = [np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for v in groups]
    groups = [v for v in groups if len(v)]
    if len(groups) < 2:
        return None
    rs = np.random.RandomState(seed)
    med = [np.median(np.concatenate([groups[i] for i in rs.randint(0, len(groups), len(groups))])) for _ in range(boot)]
    lo, hi = np.percentile(med, (2.5, 97.5))
    return [float(lo), float(hi)]


def wilson(k, n, z=1.96):
    """95 % Wilson interval of k / n (same as selfplay/gate.py:65-73)."""
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def cluster_ci(num, den, boot=2000, seed=0):
    """95 % percentile-bootstrap interval of sum(num)/sum(den), resampling whole games (samples inside a game are
    strongly autocorrelated, so a per-sample interval would be far too narrow). Fixed seed -> reproducible."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    keep = den > 0
    num, den = num[keep], den[keep]
    if len(num) < 2:
        return None
    idx = np.random.RandomState(seed).randint(0, len(num), size=(boot, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(r, (2.5, 97.5))
    return [float(lo), float(hi)]


def ratio(num_pg, den_pg):
    """Ratio metric from per-game numerators / denominators: counts, share, game-cluster bootstrap CI."""
    num_pg, den_pg = np.asarray(num_pg, float), np.asarray(den_pg, float)
    k, n = float(num_pg.sum()), float(den_pg.sum())
    return {"num": int(k), "den": int(n), "games": int(len(num_pg)), "games_with_den": int((den_pg > 0).sum()),
            "share": (k / n) if n else None, "ci95_game_bootstrap": cluster_ci(num_pg, den_pg)}


def first(mask, t):
    """A:107-109"""
    i = np.flatnonzero(mask)
    return t[i[0]] if len(i) else np.nan


# ---------------------------------------------------------------- per-side throttle intent
def intent_info(g, X, meta, notes):
    """Policy intent of side X per decision. Returns dict(thr=array|None, top=bool array|None, source=str).
    Preference: decision bins (old-compatible: bin / (n_bins-1), top bin = highest level), else the
    ``X_thr_intent`` trace column (pre-guard command of the agent; for scripted agents = the command)."""
    side = (meta.get("sides") or {}).get(X) or {}
    bins = g.get("bins" if X == "L" else "opp_bins")
    if bins is not None:
        nvec = side.get("nvec")
        if nvec:
            nb = int(nvec[3])
            lv = side.get("throttle_levels")
            src = "decision bins + action spec in results.json"
        else:
            nb, lv = ASSUMED_BINS, None
            src = f"decision bins, ASSUMED {ASSUMED_BINS} throttle levels (old trace without action spec)"
            notes.add(f"{X}: throttle levels assumed = {ASSUMED_BINS} (no action spec in results.json)")
        b = bins[:, 3].astype(int)
        if lv:
            lv = np.asarray(lv, float)
            thr, top = lv[b], b == int(np.argmax(lv))
        else:
            thr, top = b / (nb - 1), b == nb - 1
        return {"thr": thr, "top": top, "source": src, "nbins": nb}
    col = f"{X}_thr_intent"
    if col in g:
        thr = g[col]
        return {"thr": thr, "top": thr >= AB_EXEC, "source": "trace column (pre-guard command)", "nbins": None}
    notes.add(f"{X}: policy-intent throttle not available (old trace, side without decision bins)")
    return {"thr": None, "top": None, "source": None, "nbins": None}


# ---------------------------------------------------------------- one side
def side_metrics(games, X, meta):
    """All metrics with X as 'our' side and Y as the other."""
    Y = "E" if X == "L" else "L"
    notes = set()
    sgn = 1 if X == "L" else -1  # result field is from L's view
    rs = [g["res"] for g in games]
    G = len(games)
    out = {"label": (meta.get("sides") or {}).get(X, {}).get("label")}

    # -- outcomes (results rows; A:113-123 / gate.summarise fields), X's view
    res = [sgn * r["result"] for r in rs]
    k_kill = [r["kill"] if X == "L" else r["killed"] for r in rs]
    k_killed = [r["killed"] if X == "L" else r["kill"] for r in rs]
    crash_x = [r["learner_crashed"] if X == "L" else r["enemy_crashed"] for r in rs]
    crash_y = [r["enemy_crashed"] if X == "L" else r["learner_crashed"] for r in rs]
    reasons = Counter(r["reason"] for r in rs)
    wins, losses = res.count(1), res.count(-1)
    out["outcomes"] = {
        "games": G, "wins": wins, "losses": losses, "draws": res.count(0),
        "win_rate": wins / G if G else None, "win_rate_ci95_wilson": wilson(wins, G),
        "reason_counts": dict(reasons),
        "wins_by_reason": dict(Counter(r["reason"] for r, v in zip(rs, res) if v == 1)),
        "losses_by_reason": dict(Counter(r["reason"] for r, v in zip(rs, res) if v == -1)),
        "draws_by_reason": dict(Counter(r["reason"] for r, v in zip(rs, res) if v == 0)),
        "kills": int(sum(k_kill)), "killed": int(sum(k_killed)),
        "self_crash": int(sum(crash_x)), "opponent_crash": int(sum(crash_y)), "collisions": int(sum(r["collision"] for r in rs)),
        "timeout_wins": sum(1 for r, v in zip(rs, res) if v == 1 and r["reason"] == "timeout"),
        "timeout_losses": sum(1 for r, v in zip(rs, res) if v == -1 and r["reason"] == "timeout"),
        "guard_s_mean": float(np.mean([r["guard_s" if X == "L" else "guard_s_enemy"] for r in rs])) if rs else None,
    }

    # -- ATA<10 deg share of ALL 10 Hz samples (A:265: np.mean(a < 10), a = concat of all games)
    num = [int(np.sum(g[f"{X}_ata"] < 10)) for g in games]
    den = [len(g[f"{X}_ata"]) for g in games]
    out["ata_lt10"] = ratio(num, den)

    # -- T3 (D:53-79): X defends. entry = Y_ata<30 & X_ata>90 & d<1500, entries >= 3 s (30 samples) apart
    #    (prev is updated at EVERY in-state sample, D:76), Y reaches a cone sample within the next 150 samples.
    n_ent, n_cone, g_ent, g_cone = [], [], 0, 0
    for g in games:
        m = (g[f"{Y}_ata"] < 30) & (g[f"{X}_ata"] > 90) & (g["d"] < 1500)
        prev, ne, nc = -1000, 0, 0
        for i in np.flatnonzero(m):
            if i - prev > 30:
                ne += 1
                nc += bool(g[f"{Y}_cone"][slice(i, min(i + 150, len(m)))].any())
            prev = i
        n_ent.append(ne)
        n_cone.append(nc)
    t3 = ratio(n_cone, n_ent)
    t3["entries"] = t3.pop("den")
    t3["entries_with_cone_in_15s"] = t3.pop("num")
    t3["entries_per_game"] = t3["entries"] / G if G else None
    t3["definition"] = (f"{X} is chased (ATA_{Y}<30, ATA_{X}>90, d<1500, >=3 s apart); share of entries where {Y} gets a "
                        f"cone sample within 15 s")
    out["t3_defense"] = t3

    # -- intent / executed throttle
    per_game_intent = []
    for g in games:
        per_game_intent.append(intent_info(g, X, meta, notes))
    has_intent = all(p["thr"] is not None for p in per_game_intent)
    src = per_game_intent[0]["source"] if per_game_intent else None

    # -- T4 (D:82-97): X's state while Y accumulates cone time (Y cone samples)
    vt, gg, thr_i, thr_e = [], [], [], []
    for g, p in zip(games, per_game_intent):
        c = g[f"{Y}_cone"]
        vt.append(g[f"{X}_vt"][c])
        gg.append(g[f"{X}_g"][c])
        thr_e.append(g[f"{X}_u_thr"][c])
        if has_intent:
            thr_i.append(p["thr"][c])
    cat = lambda a: np.concatenate(a) if a else np.array([])  # noqa: E731
    out["t4_under_fire"] = {
        "samples": int(sum(len(v) for v in vt)), "games_with_samples": int(sum(len(v) > 0 for v in vt)),
        "tas_mps": quant(cat(vt), vt), "g": quant(cat(gg), gg),
        "throttle_intent": quant(cat(thr_i), thr_i) if has_intent else None,
        "throttle_executed": quant(cat(thr_e), thr_e),
        "definition": f"{X} true airspeed / G / throttle at the samples where {Y} gains cone time",
    }

    # -- full afterburner share: intent (top throttle level, decisions) and executed (>= 0.999, samples)
    ab = {}
    if has_intent:
        ab["intent"] = ratio([int(p["top"].sum()) for p in per_game_intent], [len(p["top"]) for p in per_game_intent])
        ab["intent"]["source"] = src
        ab["intent"]["levels"] = per_game_intent[0]["nbins"]
    else:
        ab["intent"] = None
    ab["executed"] = ratio([int(np.sum(g[f"{X}_u_thr"] >= AB_EXEC)) for g in games], [len(g[f"{X}_u_thr"]) for g in games])
    ab["executed"]["threshold"] = AB_EXEC
    out["afterburner_share"] = ab

    # -- neutral phase 5-60 s paired per-game means, X minus Y (D:32-50); games shorter than 60.1 s skipped (D:40)
    dts, dvs, dgs = [], [], []
    for g in games:
        w = (g["t"] >= 5) & (g["t"] < 60)
        if g["t"][-1] < 60.1:
            continue
        dts.append(np.nanmean(g[f"{X}_turn"][w] - g[f"{Y}_turn"][w]))
        dvs.append(np.mean(g[f"{X}_vt"][w] - g[f"{Y}_vt"][w]))
        dgs.append(np.mean(g[f"{X}_g"][w] - g[f"{Y}_g"][w]))
    out["neutral_5_60s"] = {"games": len(dts), "games_skipped_short": G - len(dts),
                            "turn_rate_diff_degps": quant(dts, [[v] for v in dts]), "tas_diff_mps": quant(dvs, [[v] for v in dvs]),
                            "g_diff": quant(dgs, [[v] for v in dgs]),
                            "definition": f"mean over 5<=t<60 s of ({X} - {Y}), then median over games"}

    # -- who gets the nose on first (A:144-148,151-179): ATA<10 & d<1500; ties go to 'other' in the old counting
    fs = fo = tie = nv = 0
    for g in games:
        tX = first((g[f"{X}_ata"] < 10) & (g["d"] < 1500), g["t"])
        tY = first((g[f"{Y}_ata"] < 10) & (g["d"] < 1500), g["t"])
        if np.isnan(tX) and np.isnan(tY):
            nv += 1
        elif not np.isnan(tX) and np.isnan(tY):
            fs += 1
        elif np.isnan(tX):
            fo += 1
        elif tX < tY:
            fs += 1
        elif tX > tY:
            fo += 1
        else:
            tie += 1
    out["nose_on_first"] = {"games": G, "self_first": fs, "other_first": fo, "tie": tie, "neither": nv,
                            "note": "old scripts count a tie as 'other first' (A:164)"}

    # -- low altitude and cone time
    alt = [g[f"{X}_alt"] for g in games]
    out["low_altitude"] = {
        "games_below_300m_trace": int(sum(bool(np.any(a < 300)) for a in alt)),  # A:672-674 (10 Hz samples)
        "games_below_300m_allticks": int(sum(r["min_alt_learner_m" if X == "L" else "min_alt_enemy_m"] < 300 for r in rs)),
        "sample_share_below_300m": ratio([int(np.sum(a < 300)) for a in alt], [len(a) for a in alt]),  # A:199 "own <300 m"
        "games": G,
    }
    ta = [r["t_att_learner" if X == "L" else "t_att_enemy"] for r in rs]
    out["cone_time"] = {"games": G, "mean_s_per_game": float(np.mean(ta)) if ta else None, "median_s_per_game": float(np.median(ta)) if ta else None,
                        "games_with_cone": int(sum(t > 0 for t in ta)),
                        "note": "referee t_att_s at the end of each round (60 Hz accumulation)"}
    out["_notes"] = sorted(notes)
    return out


def run_metrics(meta, games, run_dir, name):
    L = side_metrics(games, "L", meta)
    E = side_metrics(games, "E", meta)
    notes = sorted(set(L.pop("_notes")) | set(E.pop("_notes")))
    if any(g["_trunc"] for g in games):
        notes.append("some games had fewer decision rows than samples; arrays were cut like the old loader")
    sides = meta.get("sides") or {}
    if not sides:
        notes.append("old trace: no sides/action-spec block in results.json")
        lab = meta["matchup"].split("__vs__")
        L["label"], E["label"] = lab[0], lab[1] if len(lab) > 1 else None
    return {"run": name, "run_dir": str(run_dir), "matchup": meta["matchup"], "games": len(games),
            "seats": sorted({g["res"]["seat"] for g in games}), "n_seeds": len({g["res"]["seed"] for g in games}),
            "notes": notes, "L": L, "E": E}


# ---------------------------------------------------------------- markdown
def f_share(r, d=1):
    if r is None or r["share"] is None:
        return "-"
    ci = r.get("ci95_game_bootstrap")
    s = f"{r['share']:.{d}%} ({r['num']}/{r['den']} samples, {r['games']} games)"
    return s + (f" CI {ci[0]:.{d}%}-{ci[1]:.{d}%}" if ci else "")


def f_q(q, fmt="{:.1f}"):
    if q is None or q["p50"] is None:
        return "-"
    ci = q.get("median_ci95_game_bootstrap")
    return (f"{fmt.format(q['p50'])} ({fmt.format(q['p25'])} to {fmt.format(q['p75'])}), mean {fmt.format(q['mean'])}, n={q['n']}"
            + (f", median CI {fmt.format(ci[0])} to {fmt.format(ci[1])}" if ci else ""))


def side_rows(s):
    o, t3, t4, ab, nu = s["outcomes"], s["t3_defense"], s["t4_under_fire"], s["afterburner_share"], s["neutral_5_60s"]
    nf, lo, ct = s["nose_on_first"], s["low_altitude"], s["cone_time"]
    ci3 = t3.get("ci95_game_bootstrap")
    wl = o["win_rate_ci95_wilson"]
    return [
        ("W-L-D", f"{o['wins']}-{o['losses']}-{o['draws']} (win {o['win_rate']:.1%}, CI {wl[0]:.1%}-{wl[1]:.1%})"),
        ("end reasons (all games)", ", ".join(f"{k} {v}" for k, v in sorted(o["reason_counts"].items()))),
        ("kills / killed / self-crash / collisions", f"{o['kills']} / {o['killed']} / {o['self_crash']} / {o['collisions']}"),
        ("timeout wins / losses", f"{o['timeout_wins']} / {o['timeout_losses']}"),
        ("ATA<10 deg share (all 10 Hz samples)", f_share(s["ata_lt10"])),
        ("T3: chased -> other gets cone within 15 s",
         "-" if t3["share"] is None else f"{t3['share']:.1%} ({t3['entries_with_cone_in_15s']}/{t3['entries']} entries, "
         f"{t3['games_with_den']}/{t3['games']} games with entries)" + (f" CI {ci3[0]:.1%}-{ci3[1]:.1%}" if ci3 else "")),
        ("T4: TAS m/s while other has cone", f"{f_q(t4['tas_mps'])}; {t4['samples']} samples in {t4['games_with_samples']} games"),
        ("T4: G while other has cone", f_q(t4["g"])),
        ("T4: throttle intent while other has cone", f_q(t4["throttle_intent"], "{:.2f}")),
        ("T4: throttle executed while other has cone", f_q(t4["throttle_executed"], "{:.2f}")),
        ("full afterburner, intent (top level)", f_share(ab["intent"])),
        ("full afterburner, executed (>=0.999)", f_share(ab["executed"])),
        ("neutral 5-60 s turn-rate diff deg/s (self - other)", f"{f_q(nu['turn_rate_diff_degps'], '{:+.2f}')} ({nu['games']} games)"),
        ("neutral 5-60 s TAS diff m/s", f_q(nu["tas_diff_mps"], "{:+.1f}")),
        ("nose on first (ATA<10, d<1500): self / other / tie / neither",
         f"{nf['self_first']} / {nf['other_first']} / {nf['tie']} / {nf['neither']} of {nf['games']}"),
        ("games below 300 m (10 Hz trace / all ticks)", f"{lo['games_below_300m_trace']} / {lo['games_below_300m_allticks']} of {lo['games']}"),
        ("samples below 300 m", f_share(lo["sample_share_below_300m"])),
        ("cone seconds per game (mean / median)", f"{ct['mean_s_per_game']:.3f} / {ct['median_s_per_game']:.3f} ({ct['games_with_cone']}/{ct['games']} games with cone)"),
    ]


def to_markdown(report):
    lines = [f"# Mechanism metrics ({DEF_VERSION})", "", f"generated {report['generated']}", ""]
    for r in report["runs"]:
        lines += [f"## {r['run']}", "", f"- matchup `{r['matchup']}`, {r['games']} games, {r['n_seeds']} seeds, seats {','.join(r['seats'])}",
                  f"- run dir(s): {r['run_dir']}"]
        lines += [f"- NOTE: {n}" for n in r["notes"]]
        lines += ["", f"| metric | L = {r['L']['label']} | E = {r['E']['label']} |", "|---|---|---|"]
        for (k, a), (_, b) in zip(side_rows(r["L"]), side_rows(r["E"])):
            lines.append(f"| {k} | {a} | {b} |")
        lines.append("")
    lines += ["Definitions and old-script line references: selfplay/diag6/README.md. CI = 95 % percentile bootstrap over whole games "
              "(samples within a game are autocorrelated); win-rate CI = Wilson.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def build_report(run_dirs, pool=None):
    runs = []
    if pool:
        metas, allg = [], []
        for d in run_dirs:
            m, g = load_run(d)
            metas.append(m)
            allg += g
        if any(m["cols"] != metas[0]["cols"] for m in metas):
            raise SystemExit("--pool: runs have different trace columns")
        meta = dict(metas[0])
        runs.append(run_metrics(meta, allg, "; ".join(str(d) for d in run_dirs), pool))
    else:
        for d in run_dirs:
            m, g = load_run(d)
            runs.append(run_metrics(m, g, d, Path(d).name))
    return {"tool": "selfplay/diag6/metrics.py", "version": DEF_VERSION,
            "generated": datetime.datetime.now().isoformat(timespec="seconds"), "runs": runs}


def _safe_out(p):
    p = Path(p).resolve()
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    if p == FORBIDDEN_OUT or FORBIDDEN_OUT in p.parents:
        raise SystemExit(f"refusing to write under {FORBIDDEN_OUT}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--pool", default=None, help="merge all given run dirs into one report with this name")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    a = ap.parse_args(argv)
    pj = _safe_out(a.out_json) if a.out_json else None
    pm = _safe_out(a.out_md) if a.out_md else None
    rep = build_report(a.run_dirs, a.pool)
    md = to_markdown(rep)
    if pj:
        pj.write_text(json.dumps(_py(rep), indent=1), encoding="utf-8", newline="\n")
    if pm:
        pm.write_text(md, encoding="utf-8", newline="\n")
    if not pj and not pm:
        print(md)
    else:
        print(f"wrote {pj or ''} {pm or ''}")


if __name__ == "__main__":
    main()
