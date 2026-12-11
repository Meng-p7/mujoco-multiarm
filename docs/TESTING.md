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
pixi run ruff check src tests scripts
```

当前核心结果：**75 passed, 1 skipped**。跳过项是可选 LeRobot 导出测试，默认环境
未安装 LeRobot；在 LeRobot 环境中运行完整套件结果为 **77 passed**。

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
完整 LeRobot 环境回归结果为 **77 passed**。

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
