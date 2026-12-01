"""Self-play opponent pool (docs/rl-spec.md §6).

Filesystem-backed so it works across ``arena/rl/env.py`` instances running
in separate ``SubprocVecEnv`` worker processes: the training callback (main
process, ``tools/train_rl.py``'s ``SelfPlayPoolCallback``) is the only
writer, every env instance only reads, so there is no cross-process locking
to get right beyond making the writer's index update atomic
(``Path.replace``, atomic on both POSIX and Windows).

Layout under ``pool_dir``::

    index.json         {"checkpoints": ["ckpt_000100000.zip", ...]}  (oldest first, FIFO)
    ckpt_<step>.zip     SB3 SAC checkpoints (``model.save()`` output)

No torch import here -- checkpoints are opaque files as far as this module
is concerned; loading one happens in ``arena/rl/deploy.py`` (via
``arena.agent_spec.build_light_agent``), only when a sampled spec is
actually built into an ``Agent``.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np

BASE_SPEC_NAME = "V1_BASE_0929b"
POOL_CAPACITY = 5  # spec §6: FIFO capacity 5 + the base preset = 6 options total


@dataclass
class SelfPlayPool:
    pool_dir: Path
    base_spec: str = BASE_SPEC_NAME
    capacity: int = POOL_CAPACITY

    def __post_init__(self) -> None:
        self.pool_dir = Path(self.pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _index_path(self) -> Path:
        return self.pool_dir / "index.json"

    def _read_index(self) -> List[str]:
        if not self._index_path.exists():
            return []
        try:
            with open(self._index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return list(data.get("checkpoints", []))
        except (json.JSONDecodeError, OSError):
            # A reader raced the writer mid-replace; Path.replace is atomic
            # on both POSIX and Windows so this should be rare/impossible,
            # but fall back to "pool is just the base spec" rather than
            # crash a training worker over one bad read.
            return []

    def add_checkpoint(self, model_path: Union[str, Path], step: int) -> Path:
        """Main-process-only (the training callback): copy ``model_path``
        (an SB3 ``.zip``) into the pool, append it to the FIFO, and delete
        the oldest entry's file once the list exceeds ``capacity``. Returns
        the copied checkpoint's path. Writes ``index.json`` atomically
        (temp file + ``Path.replace``) so a concurrent reader in another
        process never observes a half-written file."""
        checkpoints = self._read_index()
        dest_name = f"ckpt_{step:09d}.zip"
        dest_path = self.pool_dir / dest_name
        shutil.copy2(str(model_path), str(dest_path))
        checkpoints.append(dest_name)
        while len(checkpoints) > self.capacity:
            oldest = checkpoints.pop(0)
            oldest_path = self.pool_dir / oldest
            if oldest_path.exists():
                oldest_path.unlink()
        tmp_path = self.pool_dir / "index.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump({"checkpoints": checkpoints}, f)
        tmp_path.replace(self._index_path)
        return dest_path

    def size(self) -> int:
        """Number of options available right now, including the base spec
        (1 to capacity+1)."""
        return 1 + len(self._read_index())

    def sample_spec(self, rng: np.random.Generator, rl_overrides: str) -> str:
        """Uniformly sample one of ``[base_spec] + current checkpoints``
        (spec §6 "均勻抽樣"). ``rl_overrides`` is the ``bfm_v1``
        ``field=value,...`` string (without the leading ``"bfm_v1:"``) to
        combine with ``rl_tracking=True,rl_model=<path>`` for a checkpoint
        pick -- must be the same overrides the training run's own RL agent
        uses, so a frozen historical checkpoint flies under the identical
        rule-based scaffold (merge_break_v1, elev_g_kp, alt guards,
        g_loop_v3, ... -- spec §1 "其餘參數沿用 V1_BASE_0929b 的 preset")."""
        checkpoints = self._read_index()
        options: List[str] = [self.base_spec] + [str(self.pool_dir / c) for c in checkpoints]
        choice = options[int(rng.integers(0, len(options)))]
        if choice == self.base_spec:
            return self.base_spec
        return f"bfm_v1:{rl_overrides},rl_tracking=True,rl_model={choice}"
