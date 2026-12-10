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

当前核心结果：**39 passed, 1 skipped**。跳过项是可选 LeRobot 导出测试，默认环境
未安装 LeRobot；使用已验证的 LeRobot 0.7 CPU 环境运行时为 **40 passed**。

覆盖内容：

- 3 个机器人 + Menagerie YAM 来源的独立编译与运行时元数据。
- 同型双 YAM、YAM/Piper 异构场景、命名空间、任务资产与相机。
- 3×2 机器人/任务组合的 reset/step。
- Peg 掉落终止、Pick-and-Place 状态量、接触力世界坐标系输出。
- Action delay、observation noise、domain randomization。
- EGL 无头 RGB 渲染。
- DLS IK、关节限位、夹爪绝对/增量适配。
- YAM 专家完整回合：seed 0，142 步成功。
- Franka 专家完整回合：seed 0，170 步成功。
- Episode record、batch evaluation、HDF5 往返。
- 可选 LeRobot 导出。

LeRobot 0.7 已使用隔离 CPU 环境实际验证：142 帧 YAM HDF5 成功导出到
`/tmp/lerobot_out3`，包含 `observation.state`、`action`、任务元数据与
`meta/info.json`。可选 feature 固定 `datasets==4.8.0`、`pyarrow==21.0.0`、
`pandas==2.3.3`、`fsspec==2026.2.0`。

## Wheel 可移植性

```bash
uv build --wheel --out-dir dist
uv pip install --python .pixi/envs/default/bin/python \
  --target /tmp/mujoco_wheel_test --no-deps dist/mujoco_multiarm-*.whl
```

已从 `/tmp` 使用 wheel 安装实际加载 YAM、Piper、Franka 三种机器人并完成
reset/step。Wheel 内含 `configs/robots` 与全部 `assets`，不依赖源码仓库当前目录。

## 命令行冒烟

```bash
pixi run python scripts/run_expert.py --robot yam --task peg_insert --episodes 1
pixi run python scripts/run_expert.py --robot franka --task pick_place --episodes 1
pixi run python scripts/simulate.py --robot piper --task peg_insert --max-steps 3
pixi run python scripts/evaluate.py --robot franka --task pick_place --policy expert
pixi run python scripts/collect_demos.py --robot yam --task peg_insert \
  --episodes 1 --output /tmp/yam_demo.hdf5
pixi run python scripts/replay_demo.py /tmp/yam_demo.hdf5 \
  --robot yam --task peg_insert
pixi run python examples/heterogeneous_scene.py
```

上述命令均已实际执行并通过。

## GUI 边界

当前工作环境为无头环境，因此验证了 EGL `rgb_array` 渲染，但没有进行人工 GUI
视觉验收。`--render` 路径使用 `mujoco.viewer.launch_passive()`，需要在有
OpenGL/GLFW 的桌面会话中运行。
