"""6c-1: whole-round parity of DuelBatch against the CPU trace, fast-CUDA comparison, throughput.

    .venv/Scripts/python.exe -B selfplay/gpu/validate_duel.py --part games      # exact, CPU, 400 rounds
    .venv/Scripts/python.exe -B selfplay/gpu/validate_duel.py --part fast       # fast, CUDA, same 400 rounds
    .venv/Scripts/python.exe -B selfplay/gpu/validate_duel.py --part throughput # fast, CUDA, 2048 / 8192 games

Writes selfplay/out/gpu/port/duel_parts/<part>.json.  The CPU reference is the trace.py run
selfplay/out/gpu/ref/games/sp5_50M_guard__vs__armN_s0_50M_guard (BRIEF-6c1).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from typing import Dict, List, Optional  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from selfplay.gpu.duel_batch import REASONS, DuelBatch, OpeningTable, SideSpec  # noqa: E402
from selfplay.gpu.policy_batch import PolicyBatch  # noqa: E402

RUN = "sp5_50M_guard__vs__armN_s0_50M_guard"
TRACE_DIR = REPO / "selfplay" / "out" / "gpu" / "ref" / "games" / RUN
FULL_DIR = REPO / "selfplay" / "out" / "gpu" / "ref" / "games_full" / RUN
SNAP_L = REPO / "selfplay" / "out" / "sp-v5" / "pool" / "snap_000050000000.npz"
SNAP_E = REPO / "selfplay" / "out" / "sp-v6-p0" / "p0b" / "armN_s0" / "pool" / "snap_000050000000.npz"
ROW0_CACHE = REPO / "selfplay" / "out" / "gpu" / "duel" / "row0_cache.npz"
PARTS = REPO / "selfplay" / "out" / "gpu" / "port" / "duel_parts"
RESULT_KEYS = ["result", "reason", "kill", "killed", "learner_crashed", "enemy_crashed", "collision",
               "min_alt_learner_m", "min_alt_enemy_m", "length_s", "t_att_learner", "t_att_enemy",
               "s_learner", "s_enemy", "guard_s", "guard_s_enemy", "final_alt_l", "final_alt_e"]


def load_trace(trace_dir: Path = TRACE_DIR, limit: int = 0):
    meta = json.loads((trace_dir / "results.json").read_text(encoding="utf-8"))
    games = meta["games"][:limit] if limit else meta["games"]
    return meta, games


def openings(games, cache: Optional[Path] = ROW0_CACHE):
    tab = OpeningTable(cache_path=str(cache) if cache else None)
    seeds = [g["seed"] for g in games]
    seat_L = [0 if g["seat"] == "a" else 1 for g in games]
    return tab.for_seeds(seeds), seat_L


def play(init, seat_L, mode="exact", device="cpu", dtype=torch.float64, record=False, max_steps=10 ** 6):
    """Play all rounds to the end.  Returns (duel, decisions) where decisions is a list (one per 10 Hz
    step) of dicts with bins/features of both sides and the live mask (record=True only)."""
    G = len(seat_L)
    sL, sE = SideSpec.from_npz(SNAP_L, guard=True), SideSpec.from_npz(SNAP_E, guard=True)
    duel = DuelBatch(G, device=device, dtype=dtype, mode=mode, side_L=sL, side_E=sE, record=record)
    pL = PolicyBatch(SNAP_L, device=device, dtype=dtype, mode=mode)
    pE = PolicyBatch(SNAP_E, device=device, dtype=dtype, mode=mode)
    fL, fE = duel.reset(init, seat_L)
    decs: List[Dict] = []
    for _ in range(max_steps):
        live = ~duel.done
        if mode == "exact":  # only the live rounds' policies are evaluated (exact: host-side mask)
            idx = torch.nonzero(live).flatten()
            bL = torch.zeros((G, 4), dtype=torch.long)
            bE = torch.zeros((G, 4), dtype=torch.long)
            bL[idx] = pL.act(fL[idx])
            bE[idx] = pE.act(fE[idx])
        else:
            bL, bE = pL.act(fL), pE.act(fE)
        if record:
            decs.append({"bL": bL.cpu(), "bE": bE.cpu(), "fL": fL.cpu(), "fE": fE.cpu(), "live": live.cpu()})
        fL, fE, done, _ = duel.step(bL, bE)
        if bool(done.all()):
            break
    duel.policies = (pL, pE)
    return duel, decs


def _bits_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def compare(duel: DuelBatch, decs, games, trace_dir: Path = TRACE_DIR) -> Dict:
    """Round-by-round comparison with the trace: bins, executed commands, 10 Hz state columns, results."""
    meta = json.loads((trace_dir / "results.json").read_text(encoding="utf-8"))
    cols = meta["cols"]
    live = torch.stack([d["live"] for d in decs]).numpy()                    # (M, G)
    bL = torch.stack([d["bL"] for d in decs]).numpy()
    bE = torch.stack([d["bE"] for d in decs]).numpy()
    fLm = torch.stack([d["fL"] for d in decs]).numpy()
    fEm = torch.stack([d["fE"] for d in decs]).numpy()
    S = torch.stack([r["S"] for r in duel.log]).numpy()                       # (M, G, 47)
    res = {k: v.cpu().numpy() for k, v in duel.results().items()}
    per_game, n_rows, n_rows_bit, n_cells, n_cells_bit = [], 0, 0, 0, 0
    col_bad = np.zeros(len(cols), dtype=np.int64)
    first_diffs = []
    n_all = 0
    for g, row in enumerate(games):
        z = np.load(trace_dir / f"{row['seat']}_{row['seed']}.npz")
        m = np.nonzero(live[:, g])[0]
        D = z["bins"].shape[0]
        info = {"seat": row["seat"], "seed": row["seed"], "n_dec_ref": int(D), "n_dec": int(len(m))}
        same_len = len(m) == D
        k = min(len(m), D)
        mm = m[:k]
        bins_ok = same_len and np.array_equal(bL[mm, g], z["bins"][:k]) and np.array_equal(bE[mm, g], z["opp_bins"][:k])
        feat_ok = same_len and np.array_equal(fLm[mm, g], z["feat"][:k]) and np.array_equal(fEm[mm, g], z["opp_feat"][:k])
        Sb, Sr = S[mm, g], z["S"][:k]
        eq = _bits_equal(Sb, Sr)
        n_rows += k
        n_rows_bit += int(eq.all(1).sum())
        n_cells += eq.size
        n_cells_bit += int(eq.sum())
        col_bad += (~eq).sum(0)
        rmatch = {}
        for key in RESULT_KEYS:
            ours = res[key][g]
            if key == "reason":
                ours = REASONS[int(ours)]
            elif isinstance(row[key], bool):
                ours = bool(ours)
            elif isinstance(row[key], int):
                ours = int(ours)
            else:
                ours = float(ours)
            rmatch[key] = ours == row[key]
        info.update(bins_equal=bool(bins_ok), feat_equal=bool(feat_ok), S_rows_bit=int(eq.all(1).sum()),
                    S_rows=int(k), result_equal=all(rmatch.values()),
                    result_mismatch=[k_ for k_, v in rmatch.items() if not v])
        whole = bins_ok and feat_ok and bool(eq.all()) and all(rmatch.values())
        info["whole"] = whole
        n_all += whole
        if not whole:
            # first differing decision: bins / features / S
            fd = {}
            for name, a, b in (("bins_L", bL[mm, g], z["bins"][:k]), ("bins_E", bE[mm, g], z["opp_bins"][:k]),
                               ("feat_L", fLm[mm, g], z["feat"][:k]), ("feat_E", fEm[mm, g], z["opp_feat"][:k])):
                bad = np.nonzero(~(a == b).all(1))[0]
                if len(bad):
                    i = int(bad[0])
                    cidx = np.nonzero(a[i] != b[i])[0]
                    fd[name] = {"step": i, "cols": cidx.tolist()[:8],
                                "max_abs": float(np.abs(a[i].astype(np.float64) - b[i]).max())}
            badS = np.nonzero(~eq.all(1))[0]
            if len(badS):
                i = int(badS[0])
                cidx = np.nonzero(~eq[i])[0]
                fd["S"] = {"step": i, "cols": [cols[c] for c in cidx[:8]],
                           "max_abs": float(np.nanmax(np.abs(Sb[i, cidx] - Sr[i, cidx])))}
            info["first_diff"] = fd
            first_diffs.append(info)
        per_game.append(info)
    return {"n_games": len(games), "n_whole_equal": int(n_all),
            "n_bins_equal": int(sum(p["bins_equal"] for p in per_game)),
            "n_feat_equal": int(sum(p["feat_equal"] for p in per_game)),
            "n_result_equal": int(sum(p["result_equal"] for p in per_game)),
            "S_rows": n_rows, "S_rows_bit": n_rows_bit, "S_cells": n_cells, "S_cells_bit": n_cells_bit,
            "S_col_mismatch": {cols[i]: int(c) for i, c in enumerate(col_bad) if c},
            "first_diffs": first_diffs[:50], "per_game": per_game}


def summarize(res: Dict[str, np.ndarray]) -> Dict:
    """Win/loss and outcome statistics from L's view."""
    r = res["result"]
    reasons = [REASONS[int(x)] for x in res["reason"]]
    out = {"n": int(len(r)), "W": int((r == 1).sum()), "L": int((r == -1).sum()), "D": int((r == 0).sum()),
           "mean_length_s": float(np.mean(res["length_s"])),
           "mean_t_att_L": float(np.mean(res["t_att_learner"])), "mean_t_att_E": float(np.mean(res["t_att_enemy"])),
           "reasons": {}}
    for rs in sorted(set(reasons)):
        for v in (1, -1, 0):
            c = sum(1 for a, b in zip(reasons, r) if a == rs and b == v)
            if c:
                out["reasons"][f"{rs} {v:+d}"] = c
    return out


def trace_res(games) -> Dict[str, np.ndarray]:
    out = {k: np.asarray([g[k] for g in games]) for k in RESULT_KEYS if k != "reason"}
    out["reason"] = np.asarray([REASONS.index(g["reason"]) for g in games])
    return out


def save_part(name: str, data: Dict) -> Path:
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{name}.json"
    p.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    return p


# ------------------------------------------------------------------ parts
def part_games(limit: int = 0) -> Dict:
    meta, games = load_trace(limit=limit)
    init, seat_L = openings(games)
    t0 = time.perf_counter()
    duel, decs = play(init, seat_L, mode="exact", device="cpu", record=True)
    wall = time.perf_counter() - t0
    cmp = compare(duel, decs, games)
    pL, pE = duel.policies
    cmp.update(wall_s=wall, policy_fallback={"L": [pL.n_fallback, pL.n_rows], "E": [pE.n_fallback, pE.n_rows]},
               n_invalid=duel.n_invalid, summary_batch=summarize({k: v.cpu().numpy() for k, v in duel.results().items()}),
               summary_ref=summarize(trace_res(games)))
    return cmp


def part_fast(device: str = "cuda") -> Dict:
    meta, games = load_trace()
    init, seat_L = openings(games)
    torch.cuda.synchronize() if device.startswith("cuda") else None
    t0 = time.perf_counter()
    duel, _ = play(init, seat_L, mode="fast", device=device, record=False)
    torch.cuda.synchronize() if device.startswith("cuda") else None
    wall = time.perf_counter() - t0
    rb = {k: v.cpu().numpy() for k, v in duel.results().items()}
    rr = trace_res(games)
    same_outcome = (rb["result"] == rr["result"]) & (rb["reason"] == rr["reason"])
    sb, sr = summarize(rb), summarize(rr)
    n = len(games)
    out = {"device": device, "wall_s": wall, "batch": sb, "ref": sr,
           "same_result_and_reason": int(same_outcome.sum()), "same_result": int((rb["result"] == rr["result"]).sum()),
           "win_rate_batch": sb["W"] / n, "win_rate_ref": sr["W"] / n,
           "win_rate_diff_pp": 100.0 * (sb["W"] - sr["W"]) / n,
           "loss_rate_diff_pp": 100.0 * (sb["L"] - sr["L"]) / n,
           "n_invalid": int((rb["reason"] == REASONS.index("invalid")).sum()),
           "per_game": [{"seat": g["seat"], "seed": g["seed"], "ref": [g["result"], g["reason"], g["length_s"]],
                         "batch": [int(rb["result"][i]), REASONS[int(rb["reason"][i])], float(rb["length_s"][i])]}
                        for i, g in enumerate(games)]}
    return out


def part_throughput(sizes=(2048, 8192), steps: int = 50, warmup: int = 5, device: str = "cuda") -> Dict:
    """End-to-end decision-step rate: observation, both policies, decoding, guard, 6 physics steps,
    referee and tracker per 10 Hz step.  Rate = 2 * n_games * steps / seconds ("aircraft x decision steps").
    Openings: the first 200 seeds repeated (row-0 states are copied; physics is per aircraft anyway)."""
    meta, games = load_trace()
    base_init, base_seat = openings(games)
    out = []
    for n in sizes:
        rep = -(-n // len(games))
        ga = {k: np.concatenate([v[:len(games)]] * rep)[:n] for k, v in base_init.items()}
        gb = {k: np.concatenate([v[len(games):]] * rep)[:n] for k, v in base_init.items()}
        init = {k: np.concatenate([ga[k], gb[k]]) for k in ga}
        seat = (base_seat * rep)[:n]
        sL, sE = SideSpec.from_npz(SNAP_L, guard=True), SideSpec.from_npz(SNAP_E, guard=True)
        duel = DuelBatch(n, device=device, dtype=torch.float64, mode="fast", side_L=sL, side_E=sE)
        pL = PolicyBatch(SNAP_L, device=device, mode="fast")
        pE = PolicyBatch(SNAP_E, device=device, mode="fast")
        torch.cuda.reset_peak_memory_stats()
        fL, fE = duel.reset(init, seat)
        for _ in range(warmup):
            fL, fE, _, _ = duel.step(pL.act(fL), pE.act(fE))
        for physics in ("eager", "graph"):
            if physics == "graph":   # the F16Batch physics step only (duel layers stay eager)
                duel.sim.capture_graph()
                for _ in range(warmup):
                    fL, fE, _, _ = duel.step(pL.act(fL), pE.act(fE))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                fL, fE, _, _ = duel.step(pL.act(fL), pE.act(fE))
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            out.append({"n_games": n, "aircraft": 2 * n, "physics": physics, "steps": steps, "seconds": sec,
                        "ms_per_decision_step": 1000.0 * sec / steps,
                        "aircraft_decision_steps_per_s": 2 * n * steps / sec,
                        "game_decision_steps_per_s": n * steps / sec,
                        "gpu_peak_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                        "done_after": int(duel.done.sum())})
    return {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": out}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["games", "fast", "throughput"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    if a.part == "games":
        r = part_games(a.limit)
        print(json.dumps({k: v for k, v in r.items() if k not in ("per_game", "first_diffs")}, indent=1))
        print(json.dumps(r["first_diffs"][:5], indent=1))
    elif a.part == "fast":
        r = part_fast()
        print(json.dumps({k: v for k, v in r.items() if k != "per_game"}, indent=1))
    else:
        r = part_throughput()
        print(json.dumps(r, indent=1))
    print("->", save_part(a.part + (f"__{a.tag}" if a.tag else ""), r))


if __name__ == "__main__":
    main()
