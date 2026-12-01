"""Entry point for ``python -m player``. See player/player_bfm.py."""
from __future__ import annotations

import sys

from .player_bfm import main

if __name__ == "__main__":
    sys.exit(main())
