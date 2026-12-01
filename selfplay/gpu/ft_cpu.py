"""6f section 13 (selfplay/gpu/DESIGN-6f.md): run selfplay/train.py unchanged, but start a NEW run from a GPU
checkpoint (.pt of selfplay/gpu/train_gpu.py; same network as the SB3 MlpPolicy, incl. the value net).

train.py refuses --init-from together with --throttle-levels and only reads SB3 .zip, so this wrapper hooks the
one function train.py calls on a new 3-throttle run right after building the model (init_throttle_bias) and
loads the GPU weights there. On --resume that function is not called, so later segments are plain train.py.

env FT_INIT_PT   : path of the GPU checkpoint (.pt)
env FT_CHECK_NPZ : actor snapshot (.npz) that must give the same logits as the loaded policy

usage (repo root):
  .venv/Scripts/python.exe selfplay/gpu/ft_cpu.py <train.py arguments>
"""
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import selfplay.train as T  # noqa: E402

_orig = T.init_throttle_bias


def _patched(policy, levels):
    _orig(policy, levels)
    pt = os.environ.get("FT_INIT_PT")
    zp = os.environ.get("FT_INIT_ZIP")      # SB3 checkpoint .zip of selfplay/train.py (policy.pth inside)
    if not pt and not zp:
        return
    import numpy as np
    import torch
    from selfplay.policy import NumpyPolicy

    if zp:
        import io
        import zipfile
        with zipfile.ZipFile(zp) as z:
            sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=False)
        policy.load_state_dict(sd)
        msg = "ft_cpu: loaded %s" % zp
    else:
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["model"])
        msg = "ft_cpu: loaded %s (num_timesteps %s)" % (pt, ck.get("num_timesteps"))
    chk = os.environ.get("FT_CHECK_NPZ")
    if chk:
        a, b = NumpyPolicy.from_sb3(policy), NumpyPolicy.load(chk)
        obs = np.random.default_rng(0).normal(size=(256, 44))
        d = max(float(np.max(np.abs(x - y))) for x, y in zip(a.logits(obs), b.logits(obs)))
        if not d <= 1e-4:
            raise SystemExit("ft_cpu: loaded policy differs from %s (max logit diff %g)" % (chk, d))
        msg += "; max logit diff vs %s = %.2e" % (pathlib.Path(chk).name, d)
    print(msg, flush=True)


T.init_throttle_bias = _patched

if __name__ == "__main__":
    T.main()
