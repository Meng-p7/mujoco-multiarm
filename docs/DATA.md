# Data collection and export

The core platform stores trajectories in a simple HDF5 schema and converts them
to LeRobot only when the optional LeRobot feature is installed.

## HDF5 schema

`scripts/collect_demos.py` writes one group per episode:

```text
/episodes/episode_00000/
    observations  float32 [T+1, observation_dim]
    actions       float32 [T, action_dim]
    rewards       float32 [T]
    terminated    bool    [T]
    truncated     bool    [T]
    infos         UTF-8 JSON strings [T]
```

Root attributes contain `format_version`, `metadata`, `observation_names`, and
`action_names`. Episode attributes contain `steps`, `success`, `outcome`, and
per-episode `metadata`.

Read episodes programmatically with:

```python
from mujoco_multiarm.runners import read_episodes

episodes = read_episodes("data/demos.hdf5")
print(episodes[0].steps, episodes[0].success)
```

## Collect demonstrations

```bash
pixi run collect --episodes 10 --output data/yam_peg.hdf5
pixi run python scripts/collect_demos.py \
  --robot franka --task pick_place --episodes 10 \
  --output data/franka_pick.hdf5
```

By default only successful expert episodes are kept. Use `--keep-failures` to
retain failure trajectories for recovery or contrastive learning.

## LeRobot export

LeRobot pulls in PyTorch and dataset tooling, so it is intentionally not part of
the default simulation environment. The optional feature pins the verified
`datasets 4.8.0`, `pyarrow 21.0.0`, `pandas 2.3.3`, and `fsspec 2026.2.0`
combination to avoid Arrow serialization incompatibilities:

```bash
pixi install -e lerobot
pixi run -e lerobot python scripts/export_lerobot.py \
  data/yam_peg.hdf5 \
  --repo-id <user>/yam-peg \
  --root data/lerobot/yam-peg \
  --fps 25
```

The exporter writes `observation.state` and `action` features, calls
`save_episode()` for every trajectory, and always calls `finalize()` before
returning. `--push-to-hub` is explicit and opt-in.

## Policy interface

Policies only need `reset(observation_space, action_space)` and `act(observation)`.
`RandomPolicy`, `ExpertPolicy`, `CallablePolicy`, `ChunkedPolicy`, and the lazy
`TorchPolicy` adapter implement this contract. ACT-style action chunks can be
wrapped with `ChunkedPolicy`; PPO or custom torch networks can be loaded with a
caller-supplied `model_factory`. No training framework is imported by the core
environment.
