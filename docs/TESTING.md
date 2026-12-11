# 验证记录

本页记录实际执行过的命令与结果。最终结果以代码库中的 pytest 为准。

## 环境

- Python 3.12（Pixi default/test environment）
- MuJoCo 3.17.0
- Gymnasium 1.3.0
- NumPy 2.2.6
- h5py 3.16.0
- Pixi 0.73.0

## 核心回归

```bash
MUJOCO_GL=egl pixi run pytest -q
pixi run ruff check src tests scripts examples
```

当前核心结果：**86 passed, 1 skipped**。默认环境不安装 LeRobot，因此跳过可选集成测试模块；在 LeRobot 环境中运行完整套件为 **89 passed**。

覆盖内容：

- 3 个机器人 + Menagerie YAM 来源的独立编译与运行时元数据。
- 同型双 YAM、YAM/Piper 异构场景、命名空间、任务资产与相机。
- 3×2 机器人/任务组合的 reset/step。
- Peg 掉落终止、Pick-and-Place 状态量、接触力世界坐标系输出。
- 顶视与腕部相机 RGB 渲染、同步图像/时间戳 HDF5 往返。
- EGL 无头 RGB 渲染。
- DLS IK、关节限位、夹爪绝对/增量适配。
- YAM 专家完整回合：seed 0，142 步成功。
- Piper 专家完整回合：seed 0，124 步成功。
- Franka 专家完整回合：seed 0，147 步成功。
- YAM + Piper 异构交接：seed 0，307 步成功，两臂均真实接触、抓取和抬升，且无跨机器人碰撞。
- Episode record、batch evaluation、自定义策略加载、轨迹回放、HDF5 往返。
- `failure_reasons` 失败原因统计，且不改变原有 `outcomes` 与结果结构。
- Handoff 空闲夹爪命令、Pick-and-Place 抓取偏移锁定、MJCF 无限关节与夹爪 ID 校验。
- 多尺寸 Renderer 缓存、human 渲染节流/关窗退出、控制台 Reset 复用与终止保护。
- 可选 LeRobot 导出。

## YAM + Piper 交接碰撞审计

复现参数：`make_env(["yam", "piper"], "handoff", max_steps=500)`、seed 0、
`frame_skip=10`、`action_scale=0.05`、MuJoCo 步长 0.002 s；GIF 使用
`overhead_cam`、stride 2、25 fps。审计覆盖每个 `mj_step` 后的 `data.contact`。

README 旧 GIF 对应 `2fb890a` 的 306 步回合。检查结论是**真实物理碰撞**，不是单纯
顶视投影重叠：YAM `link_4` 的碰撞胶囊与 Piper `link3` 的碰撞体在 YAM `place`
阶段接触，接触点处两碰撞体的三维最近点重合。两个 geom 在 MJCF 中未命名，编译后
分别为 geom 18 和 geom 121；geom 18 是半径 0.030 m、半长 0.015 m 的胶囊，geom 121
是 `link3` 碰撞网格编译出的胶囊代理。

| 控制步（从 0 开始） | 物理子步 | 时间（s） | dist（m） | 法向力（N） |
|---:|---:|---:|---:|---:|
| 119 | 1198 | 2.396 | -0.000645 | 54.462 |
| 119 | 1199 | 2.398 | -0.001183 | 48.570 |
| 119 | 1200 | 2.400 | -0.001522 | 43.111 |
| 120 | 1201 | 2.402 | -0.001701 | 31.447 |
| 120 | 1202 | 2.404 | -0.001741 | 27.733 |
| 120 | 1203 | 2.406 | -0.001665 | 24.595 |
| 120 | 1204 | 2.408 | -0.001496 | 21.933 |
| 120 | 1205 | 2.410 | -0.001251 | 19.684 |
| 120 | 1206 | 2.412 | -0.000944 | 17.780 |
| 120 | 1207 | 2.414 | -0.000586 | 15.994 |
| 120 | 1208 | 2.416 | -0.000187 | 14.335 |

碰撞配置检查未发现遗漏：YAM 的 37 个、Piper 的 11 个 group 3 碰撞 geom 的
`contype/conaffinity` 均为 `1/1`；94 个零掩码 geom 全部是 group 2 视觉网格，场景
也没有跨机器人 `contact/exclude`。修复前当前 HEAD 的同一任务更存在 178 个跨机器人
接触子步、6 组接触对，最大法向力 57.61 N，最小 `dist` 为 -0.006233 m。

修复仅将默认交接区从 `(0.40, 0.00, 0.02)` 移至 `(0.42, 0.04, 0.02)`，保留全部
机器人碰撞检测。修复后 seed 0 回合 **307 步成功**，两臂均完成接触、抓取和抬升；
逐子步跨机器人接触为 **0**，碰撞代理全程最小净距约 **18.3 mm**。现有交接专家测试
已加入逐 `mj_step` 跨机器人接触断言，GIF 也已用修复后的真实回合重新生成。

LeRobot 0.7 已实际验证：Piper 124 步成功回合的 HDF5 导出到
`/tmp/piper_lerobot`，包含 `observation.state`、`action`、两路
`observation.images.*`、`simulation_time` 与 `meta/info.json`。可选 feature 固定
`datasets==4.8.0`、`pyarrow==21.0.0`、`pandas==2.3.3`、`fsspec==2026.2.0`。
本次集成测试还在不联网下载权重的条件下加载本地 ACT、验证动作反归一化并拒绝错误的状态维度或缺失视角。

## Piper 视觉数据链路验收

- CLI 随机化专家评估：`--robot piper --task pick_place --randomize-objects
  --policy expert --episodes 20 --seed 0`，结果 **20/20 成功**，平均成功步数
  122.95。
- EGL 采集：`--observation-mode vision --successes 50 --max-attempts 100`，
  实际 50 次尝试获得 50 条成功轨迹，共 6143 帧。
- HDF5：状态 20 维、动作 7 维、顶视与腕部图像均为 `240×320×3`、控制频率
  50 FPS；50 个随机种子对应 50 个不同物体初始位置。
- LeRobot：`dream0906/pick_and_place`，50 episodes / 6143 frames / 50 FPS，
  已推送至 Hugging Face Hub；数据集特征不包含物体或目标特权字段。

## Piper ACT：从采集到部署

[训练数据](https://huggingface.co/datasets/dream0906/pick_and_place)有 50 条成功轨迹（种子 0–49，6143 个动作帧）。[Kaggle 批任务 v6](https://www.kaggle.com/code/moon4413/mujoco-multiarm-act/version/6) 使用 `NvidiaTeslaT4`，状态为 `COMPLETE`。LeRobot 0.7 ACT 使用两路 240×320 RGB、20 维本体状态和 7 维动作；`batch_size=8`，`chunk_size=10`，关闭 VAE 和 dropout，学习率 `1e-4`。

- 30,000 步训练循环耗时 **1:25:42**；包含加载和保存的训练子进程耗时 **1:27:02**。在每 100 步的日志中，主 `loss` 从 **0.404** 到 **0.095**，最小 **0.085**，前/后 10 个记录均值为 **0.272 / 0.100**。这些是训练指标，不是任务成功率。
- 本地推理目录：`checkpoints/mujoco_multiarm_act/pretrained_model/`，含权重、配置与预/后处理归一化统计，不含优化器。权重 SHA-256：`6d90f6457a5812f74949fb5c0c52fa8bcb0db8e6cb3a233aedb561df211caaf9`。训练日志在 `checkpoints/mujoco_multiarm_act/export/train.log`。

### 随机化闭环对照

同一 checkpoint、相同的 **20 个未参与采集的种子 50–69**，EGL/CPU 推理，控制频率 50 Hz，每回合上限 500 步。动作块模式每 10 步重新观测并预测；融合模式每步预测，按 `exp(-0.01 × lag)` 对当前时刻的重叠动作归一化加权。`run_episode` 将上一步返回的图像和本体状态交给下一次 `act()`；记录与非记录路径均有回归测试。专家、任务真值和奖励不参与动作生成。

| 执行方式 | 成功 | `grasp_miss` | `lift_miss` | 超时 |
|---|---:|---:|---:|---:|
| 开环执行动作块 | 0/20 | 15 | 5 | 20 |
| Temporal Ensembling | 0/20 | 17 | 3 | 20 |

[逐种子报告](benchmarks/piper-act-v6.json)。推理闭环打通，但没有观察到成功放置；仅从本结果不能判定是数据量、动作分布还是训练配置造成。另用采集过的种子 0–4 尝试录制融合模式演示，0/5 成功，不计入上表。下面是**失败录像**，不是成功示例：种子 50，`grasp_miss`，500 步。

![Piper ACT 顶视与腕部的真实失败回合](assets/piper-act-failure.gif)

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 pixi run -e lerobot python scripts/compare_act.py \
  --robot piper --task pick_place --randomize-objects --observation-mode vision \
  --episodes 20 --seed 50 --max-steps 500 \
  --checkpoint checkpoints/mujoco_multiarm_act/pretrained_model --output data/act_v6_seeds50-69.json
```

## Wheel 可移植性

```bash
uv build --wheel --out-dir dist
uv pip install --python .pixi/envs/default/bin/python \
  --target /tmp/mujoco_wheel_test --no-deps dist/mujoco_multiarm-*.whl
```

已从 `/tmp` 使用 wheel 隔离安装实际加载 Piper Pick-and-Place 和 YAM + Piper
Handoff，完成 reset/step 并列出顶视/腕部相机。Wheel 内含 `configs/robots`、
全部 `assets` 和 `visualization`，不依赖源码仓库当前目录。

## 命令行冒烟

```bash
pixi run demo
pixi run handoff
pixi run python scripts/simulate.py --robot piper --task peg_insert --max-steps 3
pixi run python scripts/evaluate.py --robot piper --task pick_place --policy expert
MUJOCO_GL=egl pixi run python scripts/collect_demos.py --robot piper \
  --task pick_place --episodes 1 --output /tmp/piper_demo.hdf5 --record-images
pixi run python scripts/replay_demo.py /tmp/piper_demo.hdf5 \
  --robot piper --task pick_place
MUJOCO_GL=egl xvfb-run -a pixi run python scripts/control_console.py --smoke-test
```

上述命令均已实际执行并通过。

## GUI 边界

当前工作环境为无头环境。Tk 控制台已在 Xvfb 中真实启动，完成 Apply、单步、相机
页签、状态文本和 TCP 轨迹渲染，并生成顶视/腕部截图检查布局；未进行人工桌面视觉
验收。`scripts/run_expert.py --render` 已在 Xvfb 中实际完成 142 步成功回合并正常退出；
`pixi run view` 的默认渲染路径已在 Xvfb 中持续运行至验证超时。`--render` 路径使用
`mujoco.viewer.launch_passive()`，需要在有 OpenGL/GLFW 的桌面会话中运行。
