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
    timestamps    float64 [T+1]  simulation time aligned with observations
    images/<camera> uint8 [T+1, H, W, 3]  optional RGB frames
```

Root attributes contain `format_version`（当前为 2）、`metadata`、
`observation_names` 和 `action_names`。Episode attributes 包含 `steps`、
`success`、`outcome`、`final_info` 和 per-episode `metadata`。

`observations[t]`、`actions[t]`、`images[t]` 和 `timestamps[t]` 对应同一控制步：
观测是执行动作前的状态，动作由该状态产生。最后一个观测对应终止或截断状态。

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
  --robot piper --task pick_place --episodes 10 \
  --output data/piper_pick.hdf5 --record-images
```

默认只保留成功专家回合。使用 `--keep-failures` 保留失败轨迹。
`--record-images` 记录所有固定和腕部相机；也可重复 `--camera <name>` 选择相机。
图像尺寸由 `--image-height` 和 `--image-width` 控制。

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

Exporter 写入 `observation.state`、`action`、每路 `observation.images.*` 和
`simulation_time`。每个轨迹调用 `save_episode()`，返回前始终调用 `finalize()`。
`--push-to-hub` 为显式可选操作。图像以 `use_videos=False` 保存，避免额外视频编码依赖。

## Policy interface

Policies only need `reset(observation_space, action_space)` and `act(observation)`.
`RandomPolicy`, `ExpertPolicy`, `CallablePolicy`, `ChunkedPolicy`, and the lazy
`TorchPolicy` adapter implement this contract. ACT-style action chunks can be
wrapped with `ChunkedPolicy`; PPO or custom torch networks can be loaded with a
caller-supplied `model_factory`. No training framework is imported by the core
environment。

自定义策略可通过 `module:factory(env)` 加载：

```bash
pixi run python scripts/evaluate.py --robot piper --task pick_place \
  --policy my_package.policies:create --episodes 3
```

轨迹回放 API 为 `replay_episode(env, record, seed=...)`，返回实际回放产生的
`EpisodeRecord`；`scripts/replay_demo.py` 会比较记录与实际成功结果。
