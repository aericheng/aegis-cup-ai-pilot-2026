"""diag6e_gap restore (bonus): frozen params dumped by restore_run.py (--mode learn) against the 10 population
members, the gpu_duel.py way (frozen, both sides sample, training opening pool, 2,000 rounds), unchanged code:
gpu_duel.main() is imported and run with its output directory redirected to restore/duel/.

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/restore_duel.py <tag> <params npz> [<params npz> ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

from selfplay.gpu.diag6e_gap import gpu_duel  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "restore" / "duel"
MEMBERS = "R0_s0,R1_s0,R2_s0,R3_s0,R0_s1,R1_s1,R2_s1,R3_s1,R1_s2,R3_s2"


def main():
    tag, paths = sys.argv[1], sys.argv[2:]
    gpu_duel.OUT = OUT
    for pth in paths:
        stem = Path(pth).stem
        sys.argv = ["gpu_duel.py", "--tag", f"{tag}_{stem}", "--obs", "env", "--L", "sample", "--E", "sample",
                    "--pool", "train", "--members", MEMBERS, "--reps", "2", "--learner", str(pth)]
        gpu_duel.main()


if __name__ == "__main__":
    main()
