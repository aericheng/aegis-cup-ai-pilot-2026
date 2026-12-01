"""6b-3 command scripts shared by the CPU reference recorder
(selfplay/gpu/ref_record_closed_loop.py) and the batch side
(selfplay/gpu/validate_closed_loop.py).  Both sides call exactly the same
functions, so a state-feedback script produces the same commands from the
same state.

* ``turn_command`` -- PLAN 4.3 (b) performance envelope: constant throttle,
  bank-angle hold at a fixed bank command (P law on the bank error, wrapped
  to +-180 deg), and from t = 2 s a constant aft-stick ``pull``.  Commands are
  recomputed every 6 physics steps (10 Hz, like the policies) and held.
* ``openloop_commands`` -- PLAN 4.3 (c): seeded piecewise-constant random
  manoeuvres with full-travel stick and throttle steps (no feedback).
* ``fullgame_commands`` -- PLAN 4.3 (d): the L-side 10 Hz commands of an
  existing evaluation game (sp-v6-p0 p0b, ``__vs__sp4_10M_guard`` folders).
Note: this needs a third-party model that is not distributed with this repository; see NOTICE.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
DECISION_STEPS = 6
DT = 1.0 / 60.0

# ---------------------------------------------------------------- (b) envelope
ENV_ALTS_FT = (5000.0, 15000.0, 25000.0, 35000.0)
ENV_THROTTLES = (0.5, 1.0)        # 0.5 -> throttle-pos-norm 1.0 (military); 1.0 -> 2.0 (full afterburner)
ENV_PULLS = (0.3, 0.6, 1.0)
ENV_BANK_DEG = 75.0               # fixed bank command (all grid points)
ENV_SECONDS = 30.0
ENV_AVG_SECONDS = 10.0            # turn rate and Ps averaged over the last 10 s
ENV_HEADING_DEG = 0.0
K_BANK = 0.02                     # aileron per deg of bank error
PULL_START_S = 2.0


def envelope_grid() -> List[Dict[str, float]]:
    g = []
    for alt in ENV_ALTS_FT:
        for thr in ENV_THROTTLES:
            for pull in ENV_PULLS:
                g.append({"alt_ft": alt, "throttle": thr, "pull": pull, "bank_deg": ENV_BANK_DEG,
                          "psi_deg": ENV_HEADING_DEG})
    return g


def envelope_name(p: Dict[str, float]) -> str:
    return f"env_h{int(p['alt_ft'])}_t{p['throttle']:.1f}_p{p['pull']:.1f}"


def turn_command(t_s: torch.Tensor, phi_rad: torch.Tensor, throttle: torch.Tensor, pull: torch.Tensor,
                 bank_deg: torch.Tensor) -> torch.Tensor:
    """(B,) tensors -> (B, 4) commands.  Pure torch arithmetic (float64 on the
    CPU recorder side; same dtype as the batch side)."""
    phi_deg = phi_rad * (180.0 / math.pi)
    err = torch.remainder(bank_deg - phi_deg + 180.0, 360.0) - 180.0
    ail = torch.clamp(K_BANK * err, -1.0, 1.0)
    elev = torch.where(t_s >= PULL_START_S, -pull, torch.zeros_like(pull))
    rud = torch.zeros_like(ail)
    return torch.stack([ail, elev, rud, throttle], dim=-1)


def turn_metrics(t, psi_gt, vt, h, g=32.174049) -> Tuple[float, float]:
    """Mean turn rate (deg/s, from the unwrapped ground-track heading) and mean
    specific excess power Ps = d/dt(h + V^2/2g) (ft/s) over the last
    ENV_AVG_SECONDS; arrays sampled every physics step, t in s."""
    t = np.asarray(t); psi = np.unwrap(np.asarray(psi_gt)); vt = np.asarray(vt); h = np.asarray(h)
    i1 = len(t) - 1
    i0 = int(np.argmin(np.abs(t - (t[i1] - ENV_AVG_SECONDS))))
    dt = t[i1] - t[i0]
    rate = math.degrees(psi[i1] - psi[i0]) / dt
    e1 = h[i1] + vt[i1] ** 2 / (2 * g)
    e0 = h[i0] + vt[i0] ** 2 / (2 * g)
    return rate, (e1 - e0) / dt


# ---------------------------------------------------------------- (c) open loop
OPEN_N = 200
OPEN_SECONDS = 10.0
OPEN_SEED0 = 6_300_000           # new seeds (ref_batch.py uses small seeds); trajectory i -> seed OPEN_SEED0 + i
OPEN_ALT_RANGE_FT = (5000.0, 40000.0)


def openloop_case(i: int) -> Dict:
    """Initial altitude / heading and the (n+1, 4) command array (row 0 NaN,
    like ref_record) of open-loop trajectory i."""
    rng = np.random.default_rng(OPEN_SEED0 + i)
    alt = float(np.round(rng.uniform(*OPEN_ALT_RANGE_FT)))
    psi = float(rng.integers(0, 360))
    n = int(round(OPEN_SECONDS * 60))
    cmds = np.zeros((n + 1, 4))
    k = 1
    thr = float(rng.choice([0.0, 0.5, 1.0]))
    while k <= n:
        seg = int(round(rng.uniform(0.2, 2.0) * 60))
        c = np.empty(4)
        for j in range(3):
            u = rng.random()
            c[j] = rng.choice([-1.0, 1.0]) if u < 0.35 else (0.0 if u < 0.40 else rng.uniform(-1, 1))
        u = rng.random()
        if u < 0.5:                                   # throttle step
            thr = float(rng.choice([0.0, 0.25, 0.5, 0.51, 0.75, 1.0]))
        c[3] = thr
        cmds[k:k + seg] = c
        k += seg
    cmds[0] = np.nan
    return {"alt_ft": alt, "psi_deg": psi, "cmd": cmds, "seed": OPEN_SEED0 + i}


# ---------------------------------------------------------------- (d) full game
GAME_BASE = REPO / "selfplay/out/sp-v6-p0/p0b/eval/runs"
GAME_N = 50
GAME_SEED = 20261113
GAME_SECONDS = 300.0


def game_dirs() -> List[Path]:
    """Only folders named '*__vs__sp4_10M_guard' (never a folder with 'korea' in its name)."""
    return sorted(d for d in GAME_BASE.iterdir()
                  if d.is_dir() and d.name.endswith("__vs__sp4_10M_guard") and "korea" not in d.name)


def fullgame_cases() -> List[Dict]:
    """GAME_N games drawn uniformly (fixed seed) from all games of the allowed
    folders.  Initial altitude (integer ft) and heading (integer deg) are read
    back from the first row of S (row 0 = state after HostPlant construction);
    the L side's 10 Hz commands are expanded to physics steps (each held 6 steps).
    Position: the HOST P1 ic position for every game (see report)."""
    pool = []
    for d in game_dirs():
        r = json.loads((d / "results.json").read_text())
        for gi, g in enumerate(r["games"]):
            pool.append((d, gi, g))
    rng = np.random.default_rng(GAME_SEED)
    pick = sorted(rng.choice(len(pool), size=GAME_N, replace=False).tolist())
    cases = []
    for p in pick:
        d, gi, g = pool[p]
        r = json.loads((d / "results.json").read_text())
        cols = r["cols"]
        S = np.load(d / f"{g['seat']}_{g['seed']}.npz", allow_pickle=False)["S"]
        alt_m = S[0, cols.index("L_alt")]
        yaw = S[0, cols.index("L_yaw")]
        alt_ft = float(round(alt_m / 0.3048))
        psi = float(round(yaw)) % 360.0
        n_dec = min(S.shape[0], int(math.floor(g["length_s"] * 10 + 1e-6)))
        U = S[:n_dec, [cols.index(c) for c in ("L_u_ail", "L_u_elev", "L_u_rud", "L_u_thr")]]
        cmds = np.repeat(U, DECISION_STEPS, axis=0)
        cmds = np.concatenate([np.full((1, 4), np.nan), cmds], 0)
        cases.append({"dir": d.name, "seat": g["seat"], "seed": int(g["seed"]), "alt_ft": alt_ft, "psi_deg": psi,
                      "alt_m_row0": float(alt_m), "yaw_row0": float(yaw), "length_s": float(g["length_s"]),
                      "learner_crashed": bool(g.get("learner_crashed", False)), "cmd": cmds})
    return cases
