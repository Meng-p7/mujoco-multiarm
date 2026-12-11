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

`--randomize-objects` 在 reset 时随机化任务物体位置。按目标成功条数采集时使用
`--successes N --max-attempts M`；达到 N 条成功或耗尽 M 次尝试后停止，未达标会以
非零状态退出。每条轨迹元数据包含 `seed`、`control_dt`、`control_fps`，Pick-and-Place
还包含 `object_initial_position`。

### 纯视觉观测

`--observation-mode` 支持三种模式，默认 `full` 保持原有行为：

- `full`：机器人本体状态 + 任务特权状态。
- `proprioceptive`：仅机器人 `qpos/qvel/TCP pose/gripper opening`。
- `vision`：`{"state": proprioceptive_array, "images": {camera: rgb_array}}`。

`vision` 模式不会把物体位置、目标位置或任务状态传给策略；HDF5 的 `infos` 也仅保留
成功、步数和失败原因等非特权字段。采集视觉数据示例：

```bash
MUJOCO_GL=egl pixi run python scripts/collect_demos.py \
  --robot piper --task pick_place --randomize-objects \
  --observation-mode vision --successes 50 --max-attempts 100 \
  --output data/piper_pick_place_50.hdf5
```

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
  --root data/lerobot/yam-peg
```

导出器默认从 HDF5 的 `control_fps` 和时间戳推导 FPS，并验证所有轨迹步长一致。
只有需要刻意改变数据集标注频率时才传 `--fps`；显式覆盖不会修改 HDF5 的原始时间轴。

Exporter 写入 `observation.state`、`action`、每路 `observation.images.*` 和
`simulation_time`。每个轨迹调用 `save_episode()`，返回前始终调用 `finalize()`。
`--push-to-hub` 为显式可选操作。图像以 `use_videos=False` 保存，避免额外视频编码依赖。

## Policy interface

Policies only need `reset(observation_space, action_space)` and `act(observation)`.
在 `full`/`proprioceptive` 模式下，`observation` 仍是原来的 `float32` 数组；在
`vision` 模式下，它是 `{"state": float32[T, state_dim], "images": {camera: uint8[H, W, 3]}}`。
`run_episode()` 和 `evaluate()` 原样传递该对象，因此既有专家/随机策略无需修改，外部
ACT 策略也可以直接消费多视角图像和纯本体状态。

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
