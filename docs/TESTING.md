# 工程验证

这里记录如何检查平台能否正常工作。专家基线、训练配置、策略成功率、碰撞审计和回合录像统一见[实验日志](EXPERIMENTS.md)。

## 环境与回归

验证环境：Python 3.12（Pixi default/test）、MuJoCo 3.17.0、Gymnasium 1.3.0、NumPy 2.2.6、h5py 3.16.0、Pixi 0.73.0。

在仓库根目录运行：

```bash
MUJOCO_GL=egl pixi run pytest -q
pixi run ruff check src tests scripts examples
MUJOCO_GL=egl pixi run -e lerobot pytest -q
```

最近一次工程回归：默认环境 **86 passed, 1 skipped**（不安装 LeRobot，因此跳过可选集成测试模块）；LeRobot 环境 **89 passed**。具体断言以仓库中的 pytest 为准。

- **模型与场景：** 三种机器人及 Menagerie YAM 来源的编译和元数据；同型和异构多臂的命名空间、任务资产、相机及动作切片。
- **控制与任务：** 3×2 单臂组合的 `reset/step`，DLS IK、关节限位、夹爪绝对/增量适配、掉落终止及接触力。脚本专家端到端回归检查接触、抬升和放置；双臂交接还在每个物理子步检查跨臂接触。
- **执行与渲染：** 自定义策略加载、记录与非记录模式下的逐步观测更新、失败原因统计、回放；EGL RGB、多尺寸 Renderer 缓存、human 渲染节流和关窗退出、控制台 Reset 复用及终止保护。
- **数据与可选依赖：** 图像与时间戳的 HDF5 往返，LeRobot 状态、动作、双视角图像及 `simulation_time` 导出；本地 ACT checkpoint 的离线加载、动作反归一化，以及对错误状态维度和缺失视角的拒绝。

## Wheel 可移植性

```bash
uv build --wheel --out-dir dist
uv pip install --python .pixi/envs/default/bin/python \
  --target /tmp/mujoco_wheel_test --no-deps dist/mujoco_multiarm-*.whl
```

已从 `/tmp` 使用 wheel 隔离安装加载 Piper Pick-and-Place 和 YAM + Piper Handoff，完成 reset/step 并列出顶视/腕部相机。Wheel 内含 `configs/robots`、全部 `assets` 和 `visualization`，不依赖源码仓库当前目录。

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

以上命令已在工程验证中运行通过。

## GUI 边界

Tk 控制台已在无头环境的 Xvfb 中启动，检查了 Apply、单步、相机页签、状态文本、TCP 轨迹渲染和截图布局；未做人工桌面视觉验收。`scripts/run_expert.py --render` 已在 Xvfb 中运行并正常退出；`pixi run view` 的默认渲染路径已持续运行至验证超时。`--render` 使用 `mujoco.viewer.launch_passive()`，需要可用的 OpenGL/GLFW 会话。
