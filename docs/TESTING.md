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

当前核心结果：**62 passed, 1 skipped**。跳过项是可选 LeRobot 导出测试，默认环境
未安装 LeRobot；该可选测试已单独实际运行并通过（**1 passed**）。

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
- YAM + Piper 异构交接：seed 0，306 步成功，两臂均真实接触、抓取和抬升。
- Episode record、batch evaluation、自定义策略加载、轨迹回放、HDF5 往返。
- `failure_reasons` 失败原因统计，且不改变原有 `outcomes` 与结果结构。
- Handoff 空闲夹爪命令、Pick-and-Place 抓取偏移锁定、MJCF 无限关节与夹爪 ID 校验。
- 多尺寸 Renderer 缓存、human 渲染节流/关窗退出、控制台 Reset 复用与终止保护。
- 可选 LeRobot 导出。

LeRobot 0.7 已实际验证：Piper 124 步成功回合的 HDF5 导出到
`/tmp/piper_lerobot`，包含 `observation.state`、`action`、两路
`observation.images.*`、`simulation_time` 与 `meta/info.json`。可选 feature 固定
`datasets==4.8.0`、`pyarrow==21.0.0`、`pandas==2.3.3`、`fsspec==2026.2.0`。
在默认 Python 中加载 LeRobot site-packages 的单独可选测试已通过；直接在整个
LeRobot 环境运行完整 pytest 会触发本机 Torch/Triton 二进制 SIGSEGV，因此不作为
核心验收命令。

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
