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
`vision` 模式下，它是 `{"state": float32[state_dim], "images": {camera: uint8[H, W, 3]}}`。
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

## Kaggle 批训练与部署

`kaggle/act/` 是非交互脚本 kernel。它从 Hub 加载 `dream0906/pick_and_place`，在 T4 上训练固定步数，将 `pretrained_model/`（含归一化和反归一化统计）及日志写入 `/kaggle/working/export/` 后退出。优化器状态不在导出目录内。复现时将 `kernel-metadata.json` 中的 `id` 改为自己的 Kaggle 命名空间：

```bash
kaggle kernels push -p kaggle/act -t 14400
kaggle kernels status <owner>/mujoco-multiarm-act
# 状态为 COMPLETE 后，下载到 Git 已忽略的目录
kaggle kernels output <owner>/mujoco-multiarm-act -p checkpoints/kaggle-act
```

下载后将 `checkpoints/kaggle-act/export/pretrained_model` 传给策略即可；本次评测使用的本地路径见下例。

## ACT 闭环推理

LeRobot ACT 权重可通过 `act:<checkpoint>` 策略名接入。策略只消费 `vision` 观测中的
纯本体状态和顶视/腕部 RGB 图像，不读取任务特权真值：

```bash
MUJOCO_GL=egl pixi run -e lerobot python scripts/evaluate.py \
  --robot piper --task pick_place --randomize-objects \
  --observation-mode vision --episodes 20 \
  --policy act:checkpoints/mujoco_multiarm_act/pretrained_model \
  --policy-device cpu --output data/act_temporal_ensemble.json
```

默认启用指数权重 Temporal Ensembling，每个控制步都会推理并融合重叠动作块。
`--open-loop` 切换到开环动作队列，`--ensemble-coeff` 调整 lag 权重衰减，
`--action-steps` 可限制开环执行长度。脚本默认只为成功回合生成 `piper-act.gif`；若需保存一次实际失败的诊断录像，必须显式指定 `--act-allow-failure`，此时输出名为 `piper-act-failure.gif`。复现本次录像：

```bash
MUJOCO_GL=egl pixi run -e lerobot python scripts/render_demo_assets.py \
  --only act --act-checkpoint checkpoints/mujoco_multiarm_act/pretrained_model \
  --act-seed 50 --act-allow-failure --output-dir docs/assets
```
