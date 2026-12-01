"""diag6e_gap restore: sha256 of the protected train6e files (read only).

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/restore_sha.py <label>
writes selfplay/out/gpu/diag6e_gap/restore/sha_<label>.json
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.stdout.reconfigure(encoding='utf-8', newline='\n')

import hashlib  # noqa: E402
import json  # noqa: E402

OUT = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "restore"
FILES = ["checkpoints/final.pt", "status.json", "progress.jsonl", "config.json"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    label = sys.argv[1]
    res = {}
    for run in ("Q1_s8", "Q1_s9"):
        for f in FILES:
            p = REPO / "selfplay" / "out" / "gpu" / "train6e" / run / f
            res[f"{run}/{f}"] = sha(p)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sha_{label}.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    other = OUT / ("sha_before.json" if label != "before" else "sha_after.json")
    if other.exists() and label != "before":
        b = json.loads(other.read_text(encoding="utf-8"))
        print("identical_to_before:", b == res)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
