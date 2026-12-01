"""Definition-equivalence check: selfplay/diag6/metrics.py against the OLD scripts on the OLD traces.

Read-only on selfplay/out/research/diag/ (the old analyze.py / detail.py only read runs/; python -B writes no .pyc).
For every table the old scripts print for a metric, the old function is executed with its print precision raised
(source patched in memory: ':.0%' -> ':.12%', pct() with 12 decimals), the rows are parsed, and every cell is
compared with the same cell computed by diag6.metrics from its own loader. In addition the loader arrays
(10 Hz columns, turn rate, cone samples, policy-intent throttle) are compared bit for bit with analyze.load().

    .venv/Scripts/python.exe -B selfplay/diag6/verify_equiv.py --out-dir selfplay/out/sp-v6-p0/diag/equivalence
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
OLD = REPO / "selfplay" / "out" / "research" / "diag"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import textwrap  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(OLD))  # old scripts import each other by module name
import analyze as A  # noqa: E402  (old; read-only)
import detail as D  # noqa: E402  (old; read-only)

from selfplay.diag6 import metrics as M  # noqa: E402


def hi_pct(x, ps=(25, 50, 75), fmt=None):
    return A.pct(x, ps, "{:.12f}")


def run_old(mod, fname):
    """Execute the old print function with raised precision; return {first cell: [cells]}."""
    src = textwrap.dedent(inspect.getsource(getattr(mod, fname)))
    src = re.sub(r":\.\d+%\}", ":.12%}", src)
    src = re.sub(r":\.\d+f\}", ":.12f}", src)
    ns = dict(vars(mod))
    ns["pct"] = hi_pct
    exec(compile(src, f"<patched {mod.__name__}.{fname}>", "exec"), ns)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns[fname]()
    rows = {}
    for line in buf.getvalue().splitlines():
        if line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            rows[cells[0].strip()] = [c.strip() for c in cells]
    return rows


def q12(q):
    if q["p50"] is None:
        return "-"
    return f"{q['p50']:.12f} ({q['p25']:.12f}–{q['p75']:.12f})"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=RUN_DIR",
                    help="point an analyze.M key at another run directory (e.g. k20=<new 400-game run>) so the OLD scripts "
                         "are re-run on new traces; the old loader reads the new npz files unchanged")
    a = ap.parse_args()
    for ov in a.override:
        k, d = ov.split("=", 1)
        assert k in A.M, k
        A.M[k] = str(Path(d).resolve())
    out_dir = Path(a.out_dir).resolve()
    if (out_dir / "equivalence.md").exists():
        raise SystemExit("refusing to overwrite an existing equivalence.md")

    # mine, for every old key
    mine = {}
    for key, name in A.M.items():
        meta, games = M.load_run(OLD / "runs" / name)
        mine[key] = {"games": games, "meta": meta, "L": M.side_metrics(games, "L", meta), "E": M.side_metrics(games, "E", meta)}

    table = []  # (key, metric, old, new, same)

    def cmp(key, metric, old, new):
        table.append({"key": key, "metric": metric, "old": old, "new": new, "same": old == new})

    # ---- loader arrays, bit for bit
    arr_ok = {}
    for key in A.M:
        og = A.load(key)
        ng = mine[key]["games"]
        bad = []
        assert len(og) == len(ng)
        for o, n in zip(og, ng):
            assert (o["res"]["seat"], o["res"]["seed"]) == (n["res"]["seat"], n["res"]["seed"])
            for c in ("t", "d", "L_ata", "E_ata", "L_vt", "E_vt", "L_g", "E_g", "L_alt", "E_alt", "L_u_thr", "E_u_thr",
                      "L_turn", "E_turn", "L_cone", "E_cone", "L_t_att", "E_t_att", "L_guard"):
                if not np.array_equal(o[c], n[c], equal_nan=True):
                    bad.append(c)
            intent = M.intent_info(n, "L", mine[key]["meta"], set())["thr"]
            if not np.array_equal(o["sem"][:, 3], intent):
                bad.append("L intent throttle (bins/20)")
        arr_ok[key] = sorted(set(bad))
        cmp(key, "loader arrays (19 trace columns/derived + intent throttle), all games", "identical", "identical" if not bad else f"DIFF {sorted(set(bad))}")

    # ---- ATA<10 share (A:265)
    for k, row in run_old(A, "sec_aim").items():
        if k in mine:
            cmp(k, "ATA_L<10 deg share, all samples (analyze sec_aim)", row[2], f"{mine[k]['L']['ata_lt10']['share']:.12%}")
            # raw float, no formatting
            a_all = np.concatenate([g["L_ata"] for g in A.load(k)])
            table.append({"key": k, "metric": "ATA_L<10 share, raw float64 (np.mean vs num/den)", "old": repr(float(np.mean(a_all < 10))),
                          "new": repr(mine[k]["L"]["ata_lt10"]["share"]), "same": float(np.mean(a_all < 10)) == mine[k]["L"]["ata_lt10"]["share"]})

    # ---- T3 (D:53-79)
    for k, row in run_old(D, "defense").items():
        if k in mine:
            t3 = mine[k]["L"]["t3_defense"]
            cmp(k, "T3 entries per game (detail defense)", row[1], f"{t3['entries_per_game']:.12f}")
            cmp(k, "T3 enemy reaches cone within 15 s (share of entries)", row[2], f"{t3['share']:.12%}")

    # ---- T4 (D:82-97)
    for k, row in run_old(D, "under_fire").items():
        if k in mine:
            t4 = mine[k]["L"]["t4_under_fire"]
            cmp(k, "T4 samples (enemy cone samples)", row[1], str(t4["samples"]))
            cmp(k, "T4 our TAS", row[2], q12(t4["tas_mps"]))
            cmp(k, "T4 our G", row[4], q12(t4["g"]))
            cmp(k, "T4 policy throttle intent", row[7], q12(t4["throttle_intent"]))

    # ---- T2 (D:32-50)
    for k, row in run_old(D, "turn_fight").items():
        if k in mine:
            nu = mine[k]["L"]["neutral_5_60s"]
            cmp(k, "T2 games", row[1], str(nu["games"]))
            cmp(k, "T2 turn-rate diff L-E", row[2], q12(nu["turn_rate_diff_degps"]))
            cmp(k, "T2 TAS diff L-E", row[3], q12(nu["tas_diff_mps"]))
            cmp(k, "T2 G diff L-E", row[4], q12(nu["g_diff"]))

    # ---- nose first (A:151-179)
    for k, row in run_old(A, "sec_initiative").items():
        if k in mine:
            nf = mine[k]["L"]["nose_on_first"]
            cmp(k, "nose-on first: L first", row[2], str(nf["self_first"]))
            cmp(k, "nose-on first: E first (old counts ties here)", row[3], str(nf["other_first"] + nf["tie"]))
            cmp(k, "nose-on first: never either", row[4], str(nf["neither"]))
            if nf["tie"]:
                table[-1]["note"] = f"{nf['tie']} tie(s) in this run"

    # ---- afterburner (D:17-29): own = bin==20 (intent), opponent = executed >= 0.999
    for k, row in run_old(D, "throttle_bins").items():
        base = k.split(" ")[0]
        if base not in mine:
            continue
        if k.endswith("(own)"):
            cmp(base, "full afterburner, L intent (bin==top) (detail T1 own)", row[1], f"{mine[base]['L']['afterburner_share']['intent']['share']:.12%}")
        else:
            cmp(base, "full afterburner, E executed >=0.999 (detail T1 opponent)", row[1], f"{mine[base]['E']['afterburner_share']['executed']['share']:.12%}")

    # ---- low altitude games (A:672) and own <300 m sample share (A:199)
    for k, row in run_old(A, "sec_low_alt_drag").items():
        if k in mine:
            cmp(k, "games reaching <300 m (analyze A4c)", row[6], f"{mine[k]['L']['low_altitude']['games_below_300m_trace']}/{mine[k]['L']['low_altitude']['games']}")
    for k, row in run_old(A, "sec_states").items():
        if k in mine:
            cmp(k, "own <300 m sample share (analyze A2c)", row[6], f"{mine[k]['L']['low_altitude']['sample_share_below_300m']['share']:.12%}")

    # ---- outcomes (A:113-123)
    for k, row in run_old(A, "sec_outcomes").items():
        if k in mine:
            o = mine[k]["L"]["outcomes"]
            cmp(k, "outcomes n/W/killed/own crash/collision/timeout-loss", " ".join(row[1:7]),
                f"{o['games']} {o['wins']} {o['killed']} {o['self_crash']} {o['collisions']} {o['timeout_losses']}")

    # ---- E-side symmetry: swapping the roles in the data must turn side E's metrics into side L's, exactly
    swap_res = [("kill", "killed"), ("learner_crashed", "enemy_crashed"), ("min_alt_learner_m", "min_alt_enemy_m"),
                ("t_att_learner", "t_att_enemy"), ("guard_s", "guard_s_enemy"), ("s_learner", "s_enemy"),
                ("final_alt_l", "final_alt_e")]

    def mirror(games):
        out = []
        for g in games:
            m = {}
            for k, v in g.items():
                if k == "res":
                    continue
                if k.startswith("L_"):
                    m["E_" + k[2:]] = v
                elif k.startswith("E_"):
                    m["L_" + k[2:]] = v
                elif k == "bins":
                    m["opp_bins"] = v
                elif k == "opp_bins":
                    m["bins"] = v
                else:
                    m[k] = v
            r = dict(g["res"])
            for x, y in swap_res:
                r[x], r[y] = g["res"][y], g["res"][x]
            r["result"] = -g["res"]["result"]
            m["res"] = r
            out.append(m)
        return out

    for key in A.M:
        meta = dict(mine[key]["meta"])
        sides = meta.get("sides") or {}
        meta_m = dict(meta, sides={"L": sides.get("E"), "E": sides.get("L")} if sides else {})
        lhs = M._py(M.side_metrics(mirror(mine[key]["games"]), "L", meta_m))
        rhs = M._py(M.side_metrics(mine[key]["games"], "E", meta))
        for d in (lhs, rhs):  # role letters appear in the free-text definitions and notes only
            d.pop("label", None)
            d.pop("_notes", None)
            for sub in d.values():
                if isinstance(sub, dict):
                    sub.pop("definition", None)
        cmp(key, "E-side symmetry: metrics(E) == metrics(L) of the role-swapped data (all metrics, incl. CIs)",
            "identical", "identical" if lhs == rhs else "DIFF " + ",".join(k for k in rhs if lhs.get(k) != rhs.get(k)))

    n_same = sum(t["same"] for t in table)
    lines = ["# diag6 metrics vs old scripts: definition equivalence", "",
             "Old functions executed unchanged on disk (read-only); print precision raised in memory to 12 decimals. "
             "Keys = analyze.M keys (old trace directories under selfplay/out/research/diag/runs/).", "",
             f"cells compared: {len(table)}, identical: {n_same}, different: {len(table) - n_same}", "",
             "| key | metric | old script | diag6 | same |", "|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['key']} | {t['metric']} | {t['old']} | {t['new']} | {'same' if t['same'] else 'DIFFERENT'}{(' (' + t['note'] + ')') if t.get('note') else ''} |")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "equivalence.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "equivalence.json").write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"cells {len(table)} same {n_same} different {len(table) - n_same} -> {out_dir}")
    for t in table:
        if not t["same"]:
            print("DIFF", t["key"], t["metric"], "old:", t["old"], "new:", t["new"])


if __name__ == "__main__":
    main()
