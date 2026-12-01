"""diag6e_gap: is the evaluated npz the trained policy?  Logits of checkpoints/final.pt (torch ActorCritic) vs
pool/snap_000300417024.npz (NumpyPolicy) on the feature vectors recorded by an existing GPU run (gpu_duel.py does
not store features, so random + boundary vectors from the feature ranges are used: 20,000 rows).

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/check_snapshot.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

from selfplay.gpu.ppo import ActorCritic  # noqa: E402
from selfplay.policy import NumpyPolicy  # noqa: E402

RUN = REPO / "selfplay" / "out" / "gpu" / "train6e" / "Q1_s8"


def main():
    ck = torch.load(RUN / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
    cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    hidden = [int(x) for x in cfg["args"]["net"].split(",")]
    m = ActorCritic(44, cfg["nvec"], hidden)
    m.load_state_dict(ck["model"])
    m.eval()
    pol = NumpyPolicy.load(RUN / "pool" / "snap_000300417024.npz")
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.5, 1.5, size=(20000, 44)).astype(np.float32)
    with torch.no_grad():
        lt = m.logits_only(torch.as_tensor(x)).double().numpy()
    ln = np.concatenate(pol.logits(x), axis=-1)
    off = np.concatenate([[0], np.cumsum(cfg["nvec"])])
    am_eq = all(np.array_equal(lt[:, off[a]:off[a + 1]].argmax(1), ln[:, off[a]:off[a + 1]].argmax(1)) for a in range(4))
    out = {"max_abs_logit_diff": float(np.abs(lt - ln).max()), "argmax_equal_all_axes": bool(am_eq),
           "ckpt_num_timesteps": ck.get("num_timesteps"), "npz_throttle_levels": pol.throttle_levels,
           "npz_nvec": list(pol.nvec)}
    print(json.dumps(out))
    (REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "check_snapshot.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
