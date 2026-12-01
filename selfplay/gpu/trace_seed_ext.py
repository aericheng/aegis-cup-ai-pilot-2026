"""6c-2: run selfplay/diag6/trace.py unchanged, but with more than its SEED_K = 1000 gate seeds.

BRIEF-6c2 asks for the 2,200-round CPU baseline = seed indices 0-199 (existing) + ``--seed-start 200
--n-seeds 900``, i.e. indices up to 1,099, while trace.py stops at index 999 (``gate_seeds`` raises when
start + n > SEED_K).  ``np.random.SeedSequence(0).spawn(K)[i]`` depends only on i (trace.py's own comment,
checked again below), so indices >= 1000 are the natural continuation of the same seed rule.  This wrapper
only raises ``trace.SEED_K`` and then calls ``trace.main`` with the given arguments; every round is played
by trace.py's own ``play_traced``.

    .venv/Scripts/python.exe -B selfplay/gpu/trace_seed_ext.py --seed-k 1100 -- <trace.py arguments>
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from selfplay.diag6 import trace  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    k = 1000
    if argv[:1] == ["--seed-k"]:
        k = int(argv[1])
        argv = argv[2:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    # the first 1000 children do not depend on K
    a = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(trace.SEED_ROOT).spawn(1000)]
    b = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(trace.SEED_ROOT).spawn(k)][:1000]
    assert a == b
    trace.SEED_K = max(k, trace.SEED_K)
    trace.main(argv)


if __name__ == "__main__":
    main()
