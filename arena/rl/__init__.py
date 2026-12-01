"""RL training infrastructure for the bfm_v1 rl_tracking interception point
(docs/rl-spec.md). Kept as a separate subpackage so nothing under
``arena/agents``/``arena/*.py`` needs to import torch/gymnasium/SB3 unless a
caller actually reaches into ``arena.rl`` (or a ``bfm_v1:...,rl_model=...``
spec string, which lazily imports ``arena.rl.deploy`` from inside
``arena/agent_spec.py``)."""
