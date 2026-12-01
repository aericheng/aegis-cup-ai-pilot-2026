# Models

## `selfplay/g3_s0_snap_9M.npz`

The final self-trained model described in the top-level README: a PPO actor snapshot (NumPy arrays, no pickle) taken at 9 M steps of the `g3_s0` run.

- **Trained after the competition. It is not the agent that flew in the finals.**
- It was trained with a publicly released third-party PPO checkpoint ("20k") as a black-box sparring opponent (20 % of the opponent mix): that checkpoint only played rounds against it. Neither its weights nor any adapter for it are part of this repository, so the reported win rates cannot be reproduced from this repository alone.
- It must be flown **with the ground guard** (`selfplay/guard.py`: 100 m / 5 s). All reported numbers use "snapshot plus ground guard". The loader below enables the guard by default.
- It was never run against the real host executable.
- SHA-256: `e879be0442efa948eb266f74624524a4ccd24cb8c9db22fefae03916741a2863`

### Loading

Needs the repository root on `sys.path` and the organiser's example package in `AirCombat_Train_Test/` (see the top-level README, "Caveats").

```python
from arena.agent_spec import build_light_agent

agent = build_light_agent("selfplay:model=models/selfplay/g3_s0_snap_9M.npz")  # guard=1 by default
```

The same spec string works for `player/player_bfm.py --agent-spec`. Lower level (`selfplay/deploy.py`):

```python
from selfplay.deploy import build_policy_agent

agent = build_policy_agent("models/selfplay/g3_s0_snap_9M.npz", guard=True)
```

Use `guard=0` in the spec (or `guard=False`) only to reproduce the unguarded raw policy.
