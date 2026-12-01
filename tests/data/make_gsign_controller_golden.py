"""Generate (or --check) tests/data/gsign_controller_golden.json.

Controller regression for the HOST G-sign boundary patch
(tests/test_host_gsign.py; docs/host-parity-runtime-2026-10-08.md §7.4).
The file was written at the pre-patch commit, so the test can show that the
patch changed only the interface: for the same canonical (pull-positive)
obs, the match-day agent (V1_BASE_0929b), the fallback (bfm_v0) and
straight return bit-identical actions before and after, and the arena's own
closed loop (arena/sim.py icd_obs -> agent) is unchanged.

Contents:
- sequence: SEQ_TICKS canonical obs_a recorded from sim.icd_obs('a') in an
  arena round (ArenaConfig() defaults, seed 0, V1_BASE_0929b vs straight),
  and each agent's actions when replayed open-loop on that sequence after
  reset(0, make_init_info(obs[0])) -- the same reset player_bfm.py does.
- g_cases: one synthetic geometry (enemy 1,500 m ahead, 20 deg above) with
  obs[14] set to each of G_VALUES, one fresh agent per value.
- arena_closed_loop: sha256 of that round's per-tick obs_a, obs_b,
  action_a, action_b bytes, with the jsbsim/numpy versions it was computed
  under (the test skips this part under other versions).

Arrays are stored bit-exactly: base64 of little-endian float64 for the
sequence, float.hex() strings for the g_cases.

Usage (repo root):
  .venv/Scripts/python.exe tests/data/make_gsign_controller_golden.py           # write
  .venv/Scripts/python.exe tests/data/make_gsign_controller_golden.py --check   # recompute, compare, exit 1 on mismatch
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jsbsim  # noqa: E402

from arena import geometry as geo  # noqa: E402
from arena.agent_spec import build_light_agent  # noqa: E402
from arena.agents.base import InitInfo  # noqa: E402
from arena.config import ArenaConfig  # noqa: E402
from arena.sim import DualSim  # noqa: E402
from player.player_bfm import FPS_PER_KT, build_agent, make_init_info  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "gsign_controller_golden.json"
SEQ_TICKS = 600
SEED = 0
G_VALUES = (-1.0, 1.0, 3.4, 7.5, 8.8, 9.0, 9.5)
# name -> how player_bfm.py builds it (--agent-spec V1_BASE_0929b / --agent NAME)
AGENTS = ("V1_BASE_0929b", "bfm_v0", "straight")


def make_agent(name: str):
    return build_light_agent(name) if name == "V1_BASE_0929b" else build_agent(name)


def g_case_obs(g: float) -> np.ndarray:
    """Own aircraft level, heading north, 340 kt, at 5,000 m; enemy 1,500 m
    away at bearing 0 deg, elevation 20 deg, stationary (the
    tests/test_bfm_v1.py _make_geom_obs layout), with obs[14] = g
    (canonical, pull-positive)."""
    own_lat, own_lon, own_alt_m = 23.0, 121.0, 5000.0
    dist_m, elev_deg = 1500.0, 20.0
    lat, lon = geo.offset_latlon_deg(own_lat, own_lon, 0.0, dist_m * math.cos(math.radians(elev_deg)))
    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1], obs[2] = own_lat, own_lon, own_alt_m / geo.FT2M
    obs[6] = 340.0 * FPS_PER_KT
    obs[12] = obs[13] = obs[15] = 340.0 * FPS_PER_KT
    obs[14] = g
    obs[20], obs[21] = lat, lon
    obs[22] = (own_alt_m + dist_m * math.sin(math.radians(elev_deg))) / geo.FT2M
    return obs


def arena_round():
    """Closed loop exactly like arena.match.run_round (no referee/logging):
    returns (obs_a sequence, sha256 of obs_a/obs_b/action_a/action_b)."""
    cfg = ArenaConfig()
    sim = DualSim(cfg)
    plan_a, plan_b = sim.reset(seed=SEED)
    agent_a = make_agent("V1_BASE_0929b")
    agent_b = make_agent("straight")
    agent_a.reset(0, InitInfo(plan_a.lat_deg, plan_a.lon_deg, plan_a.alt_ft, plan_a.psi_deg, plan_a.speed_kts, cfg.sim_hz))
    agent_b.reset(1, InitInfo(plan_b.lat_deg, plan_b.lon_deg, plan_b.alt_ft, plan_b.psi_deg, plan_b.speed_kts, cfg.sim_hz))
    h = hashlib.sha256()
    obs_seq = []
    for _ in range(SEQ_TICKS):
        obs_a = sim.icd_obs("a")
        obs_b = sim.icd_obs("b")
        action_a = np.asarray(agent_a.act(obs_a), dtype=np.float64)
        action_b = np.asarray(agent_b.act(obs_b), dtype=np.float64)
        for arr in (obs_a, obs_b, action_a, action_b):
            h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
        obs_seq.append(obs_a.copy())
        sim.step(action_a, action_b)
    return np.array(obs_seq), h.hexdigest()


def replay(name: str, obs_seq: np.ndarray) -> np.ndarray:
    agent = make_agent(name)
    agent.reset(0, make_init_info(obs_seq[0]))
    return np.array([np.asarray(agent.act(o), dtype=np.float64) for o in obs_seq])


def g_case_actions(name: str) -> list:
    out = []
    for g in G_VALUES:
        obs = g_case_obs(g)
        agent = make_agent(name)
        agent.reset(0, make_init_info(obs))
        out.append([float(v).hex() for v in np.asarray(agent.act(obs), dtype=np.float64)])
    return out


def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f8").tobytes()).decode("ascii")


def build() -> dict:
    obs_seq, sha = arena_round()
    g14 = obs_seq[:, 14]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        # tracked files only: an untracked new file under these dirs is not seen
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "arena", "player", "tools"], cwd=ROOT).returncode != 0
    except OSError:
        commit, dirty = "unknown", None
    return {
        "generated_by": "tests/data/make_gsign_controller_golden.py",
        "generated_at_commit": commit,
        "arena_player_tools_modified_vs_commit": dirty,
        "python": platform.python_version(),
        "agents": list(AGENTS),
        "sequence": {
            "source": f"arena round: ArenaConfig() defaults, seed {SEED}, V1_BASE_0929b vs straight, sim.icd_obs('a')",
            "ticks": SEQ_TICKS,
            "obs14_min": float(g14.min()),
            "obs14_max": float(g14.max()),
            "obs_b64": b64(obs_seq),
            "actions_b64": {name: b64(replay(name, obs_seq)) for name in AGENTS},
        },
        "g_cases": {
            "geometry": "own level, heading north, 340 kt, 5,000 m; enemy 1,500 m at bearing 0 deg, elevation 20 deg, stationary",
            "g_values": list(G_VALUES),
            "actions_hex": {name: g_case_actions(name) for name in AGENTS},
        },
        "arena_closed_loop": {
            "agent_a": "V1_BASE_0929b",
            "agent_b": "straight",
            "seed": SEED,
            "ticks": SEQ_TICKS,
            "sha256": sha,
            "jsbsim": jsbsim.__version__,
            "numpy": np.__version__,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="recompute and compare with the existing file instead of writing")
    a = ap.parse_args()
    new = build()
    if not a.check:
        GOLDEN_PATH.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {GOLDEN_PATH} (commit {new['generated_at_commit']}, modified={new['arena_player_tools_modified_vs_commit']})")
        print(f"sequence obs14 range [{new['sequence']['obs14_min']:.3f}, {new['sequence']['obs14_max']:.3f}]; "
              f"arena sha256 {new['arena_closed_loop']['sha256']}")
        return 0
    old = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    ok = True
    for section, key in (("sequence", "obs_b64"), ("sequence", "actions_b64"), ("g_cases", "actions_hex"),
                         ("arena_closed_loop", "sha256")):
        same = old[section][key] == new[section][key]
        ok &= same
        print(f"{section}.{key}: {'identical' if same else 'DIFFERENT'}")
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
