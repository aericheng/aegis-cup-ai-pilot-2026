"""diag6e_gap step 3 (CPU half): factories for selfplay/diag6/trace.py's existing ``factory=path.py:func[+guard]``
side spec.  Each returns the same PolicyAgent that gate._policy_agent builds (round_seconds 300, action_curve 1.5,
proxy_cone_deg 5.0 -- trace.py's task defaults), except ``deterministic=False`` (sampling from the logits, as the
training env does).  The ground guard is added by trace.py when the spec ends in ``+guard`` (GuardConfig() defaults,
same as the snapshot path).  No existing file is changed.

The RNG seed is derived from the round seed and a per-side salt, so the learner and the opponent never share a stream.

  --L factory=selfplay/gpu/diag6e_gap/stoch_factory.py:q1s8_sample+guard
  --E factory=selfplay/gpu/diag6e_gap/stoch_factory.py:R0_s0_sample+guard
"""
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
LEARNER = REPO / "selfplay/out/gpu/train6e/Q1_s8/pool/snap_000300417024.npz"
SNAP = "snap_000300417024.npz"


def _agent(path, seed, salt):
    from selfplay.policy import NumpyPolicy, PolicyAgent
    s = int(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, salt]).generate_state(1)[0])
    return PolicyAgent(NumpyPolicy.load(str(path)), round_seconds=300.0, action_curve=1.5, proxy_cone_deg=5.0,
                       deterministic=False, seed=s)


def _member(name):
    return REPO / "selfplay" / "out" / "gpu" / "train6d2" / name / "pool" / SNAP


def q1s8_sample(seed):
    return _agent(LEARNER, seed, 1)


def R0_s0_sample(seed):
    return _agent(_member("R0_s0"), seed, 2)


def R2_s0_sample(seed):
    return _agent(_member("R2_s0"), seed, 2)


def R1_s1_sample(seed):
    return _agent(_member("R1_s1"), seed, 2)
