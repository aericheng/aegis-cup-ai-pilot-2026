"""diag6e_gap: opening distributions of the training pool vs the gate pool (first 50 seeds = the CPU eval openings).

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/pool_stats.py
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

from selfplay.gpu.duel_env import OpeningPool  # noqa: E402

D = REPO / "selfplay" / "out" / "gpu" / "duel"
OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "pool_stats.json"


def q(a):
    return {f"p{p}": round(float(np.percentile(a, p)), 1) for p in (0, 10, 50, 90, 100)}


def stats(path, n=None):
    pool = OpeningPool.load(path)
    S = pool.S
    k = S if n is None else n
    I = pool.init
    alt_key = next(x for x in I if "h-sl-ft" in x)
    out = {"S": S, "used": k, "alt_key": alt_key}
    alt = np.asarray(I[alt_key], float) * 0.3048
    out["alt_m_seat_a"] = q(alt[:k])
    out["alt_m_seat_b"] = q(alt[S:S + k])
    pa = np.stack([np.asarray(I[f"position/eci-{c}-ft"], float) for c in "xyz"], 1)
    out["init_dist_m"] = q(np.linalg.norm(pa[S:S + k] - pa[:k], axis=1) * 0.3048)
    for key in ("velocities/vc-kts", "attitude/psi-rad"):
        v = np.asarray(I[key], float)
        out[key + "_a"] = q(v[:k])
        out[key + "_b"] = q(v[S:S + k])
    return out


def main():
    res = {"train_32768": stats(D / "pool_train_32768.npz"), "gate_first50": stats(D / "pool_gate_1100.npz", 50),
           "gate_1100": stats(D / "pool_gate_1100.npz")}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
