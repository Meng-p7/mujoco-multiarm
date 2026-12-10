# MuJoCo Multiarm

纯 Python、零 ROS 2 依赖的模块化多机械臂 MuJoCo 仿真平台。统一支持
**I2RT YAM、AgileX Piper、Franka Panda**，按
**N 种机械臂 × M 个任务 × 可插拔控制器/策略** 的方式组织。

平台保留并迁移了三个源项目中经过验证的模型、接触参数和脚本专家：

- YAM Peg-in-Hole：seed 0 在 **142 步**完成严格插入判定。
- Franka Pick-and-Place：seed 0 在 **170 步**完成抓取、抬升、搬运、释放和稳定放置。
- 三种机器人均可加载到同一 `MjSpec` 场景；同型多实例和异构双臂均已编译与步进验证。

## 五层架构

```text
mujoco_multiarm/
├── robots/       RobotSpec、YAML 加载、命名空间运行时接口
├── scenes/       MjSpec SceneBuilder、道具、工作台、相机、多实例
├── envs/         Gymnasium BaseManipulationEnv、任务、物理扰动 Wrapper
├── controllers/  阻尼伪逆 Jacobian IK、关节位置控制、夹爪适配
├── experts/      YAM 插销专家、Franka Pick-and-Place 专家
└── runners/      策略接口、回合运行、评测、HDF5/LeRobot 数据工具
```

详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 环境与安装

要求 Linux x86-64、Pixi 0.73+。默认环境使用 Python 3.12、MuJoCo 3.17、
Gymnasium 1.3，依赖与版本固定在 `pixi.lock` 中。

```bash
pixi install
pixi run test
pixi run lint
```

无头渲染使用 EGL：

```bash
MUJOCO_GL=egl pixi run python scripts/view_scene.py --robot yam --task peg_insert
```

有桌面时打开交互式 MuJoCo 窗口：

```bash
pixi run python scripts/view_scene.py --robot yam --task peg_insert --render
```

## 快速运行

```bash
# YAM 插销专家
pixi run python scripts/run_expert.py --robot yam --task peg_insert --episodes 3

# Franka 抓取放置专家
pixi run python scripts/run_expert.py --robot franka --task pick_place --episodes 3

# Piper 随机策略仿真
pixi run python scripts/simulate.py --robot piper --task peg_insert --episodes 3

# 批量评测
pixi run python scripts/evaluate.py --robot yam --task peg_insert \
  --policy expert --episodes 10 --output outputs/yam_eval.json
```

可运行 Python 示例：

```bash
pixi run python examples/run_yam_peg.py
pixi run python examples/run_franka_pick.py
pixi run python examples/heterogeneous_scene.py
```

## 支持矩阵

| 机器人 | 模型来源 | Peg-in-Hole | Pick-and-Place | 脚本专家 |
|---|---|---:|---:|---|
| I2RT YAM | 本地 Menagerie 资产 / Menagerie API | ✅ | ✅ 环境可运行 | ✅ Peg-in-Hole |
| AgileX Piper | 本地 MJCF + STL/OBJ | ✅ | ✅ 环境可运行 | 通用 IK 可用 |
| Franka Panda | 本地 Menagerie MJCF + 网格 | ✅ | ✅ | ✅ Pick-and-Place |

“环境可运行”表示三种机器人与两种任务均通过 reset/step 回归测试；脚本专家目前
针对 YAM 插销和 Franka 抓取放置完成端到端成功验证。

## 机器人配置

每个机器人对应 `configs/robots/*.yaml`，包含模型来源、关节、执行器、Home、
限位、夹爪、TCP 和物理覆盖。新增常规机械臂通常只需添加 MJCF/网格与一份 YAML。

```yaml
name: my_arm
source:
  type: local              # 或 type: menagerie
  path: assets/my_arm/robot.xml
joints: [joint1, joint2]
actuators: [actuator1, actuator2]
# home、joint_limits、gripper、tcp 见 configs/robots/ 的完整示例
```

YAM 默认使用仓库内 Menagerie 资产以保证离线可复现；将 `source.type` 改为
`menagerie` 并设置 `menagerie_id: i2rt_yam` 即可直接使用 Menagerie API。

## 多机械臂

通过重复 `--robot` 或 Python API 组合：

```bash
pixi run python scripts/simulate.py --robot yam --robot piper \
  --task peg_insert --episodes 1 --max-steps 10
```

```python
from mujoco_multiarm.runners import make_env

env = make_env(["yam", "piper"], "peg_insert", max_steps=10)
print(env.action_space.shape)   # 14 = 7 (YAM) + 7 (Piper)
print(list(env.robots))         # ['i2rt_yam_0', 'piper']
```

## 数据与策略接口

```bash
# HDF5 专家演示
pixi run python scripts/collect_demos.py --robot yam --task peg_insert \
  --episodes 10 --output data/yam_peg.hdf5

# 回放
pixi run python scripts/replay_demo.py data/yam_peg.hdf5 \
  --robot yam --task peg_insert
```

LeRobot 为可选 feature，不进入核心环境依赖：

```bash
pixi install -e lerobot
pixi run -e lerobot python scripts/export_lerobot.py data/yam_peg.hdf5 \
  --repo-id <user>/yam-peg --root data/lerobot/yam-peg --fps 25
```

策略只需实现 `reset(observation_space, action_space)` 与 `act(observation)`。
已提供随机、专家、可调用函数、ACT 风格 action-chunk 和延迟加载 Torch checkpoint
适配器；ACT/PPO 训练框架不会耦合进环境核心。详见 [docs/DATA.md](docs/DATA.md)。

## 测试

```bash
pixi run test                 # EGL 无头完整测试
pixi run lint                 # Ruff
```

测试覆盖模型编译、RobotSpec、同型/异构场景、3×2 机器人任务组合、Gymnasium
reset/step、接触力、动作延迟、观测噪声、域随机化、IK、夹爪映射、两个完整专家
回合、HDF5 往返和可选 LeRobot 导出。

## 目录

```text
configs/robots/       机器人 YAML
assets/               三种机器人模型与第三方许可证
src/mujoco_multiarm/ 五层平台代码
scripts/              专家、仿真、评测、采集、导出、回放、GUI
examples/             可运行 Python 示例
tests/                pytest 回归测试
docs/                 架构、迁移、数据与验证文档
```

## 当前验证边界

- 当前环境为无头环境，已验证 EGL RGB 渲染；GUI 路径已实现，但未做人工视觉验收。
- ACT/PPO 仅提供策略与数据接口，不包含训练循环或预训练权重。
- 完整专家成功回归覆盖 YAM Peg-in-Hole 与 Franka Pick-and-Place；其他组合保证
  环境、IK 与控制器可运行，不宣称同等专家成功率。
- LeRobot 为可选 feature，默认安装不下载 Torch/CUDA；可选环境固定了实际验证过的
  `datasets 4.8 / pyarrow 21 / pandas 2.3 / fsspec 2026.2` 组合。

## 第三方许可证

- YAM：MIT，见 `assets/licenses/I2RT_YAM_LICENSE`
- Piper：MIT，见 `assets/licenses/PIPER_MODEL_LICENSE`
- Franka Panda：Apache-2.0，见 `assets/licenses/FRANKA_PANDA_LICENSE`

源项目迁移映射与保留参数见 [docs/MIGRATION.md](docs/MIGRATION.md)。
