"""diag6e_gap restore: list every file under the repo (except .venv) modified after the marker file.

usage: .venv/Scripts/python.exe -B selfplay/gpu/diag6e_gap/restore_newer.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.stdout.reconfigure(encoding='utf-8', newline='\n')
MARK = REPO / "selfplay" / "out" / "gpu" / "diag6e_gap" / "restore" / ".marker"


def main():
    t = MARK.stat().st_mtime
    n = 0
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".venv", ".git")]
        for f in files:
            p = Path(root) / f
            try:
                if p.stat().st_mtime > t:
                    print(p.relative_to(REPO).as_posix())
                    n += 1
            except OSError:
                pass
    print("total", n)


if __name__ == "__main__":
    main()
