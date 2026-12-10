# 源项目迁移映射

## 总览

| 源项目/文件 | 新平台位置 | 迁移方式 |
|---|---|---|
| `yam-peg-insert/src/yam_peg_insert/scene.py` | `scenes/builder.py`, `envs/tasks/peg_in_hole.py` | 保留 MjSpec 道具几何、peg 摩擦/solref、socket 判距 |
| `yam-peg-insert/src/yam_peg_insert/env.py` | `envs/base.py`, `envs/tasks/peg_in_hole.py` | Gymnasium 化，机器人与任务解耦 |
| `yam-peg-insert/src/yam_peg_insert/oracle.py` | `controllers/ik.py`, `experts/peg_insert.py` | 提取 DLS/null-space IK，保留状态机与阈值 |
| `FrankaSim/models/franka_emika_panda/` | `assets/franka_panda/` | 原样保存 MJCF、网格、LICENSE |
| `FrankaSim/src/environment.py` | `envs/base.py`, `envs/tasks/pick_place.py` | 保留观测、抬升/释放/成功独立判定 |
| `FrankaSim/src/controller.py::IKController` | `controllers/ik.py` | 统一为 RobotInstance TCP Jacobian |
| `FrankaSim/src/controller.py::ScriptedExpert` | `experts/pick_place.py` | 迁移核心状态机与几何目标；去掉 Franka 硬编码 |
| `PiperSim/src/piper_mujoco/models/` | `assets/piper/` | 仅迁移纯 MJCF/STL/OBJ/LICENSE，不迁移 ROS 包 |
| `PiperSim/src/piper_description/urdf/*.xacro` | 未迁移 | 已有可编译 MJCF，避免重复维护 URDF/Xacro |

## 保留的物理与判据

### YAM

- 6 个关节、双指滑轨、`grasp_site` TCP。
- Home 关节角 `[0, 1.047, 1.047, 0, 0, 0]`。
- 夹爪张开使用原项目验证值 `0.0375 m`，避免 Home 指间穿透。
- 夹爪执行器 `kp=800`、对应 bias `-800`。
- Peg：半径 12 mm、半长 45 mm、质量 80 g、
  `friction=[1.0, 0.05, 0.001]`、`condim=4`、`solref=[0.01, 1.0]`。
- 成功判据：横向 `<5.5 mm`、纵向 `(-4, 6) mm`、竖直 `|z_axis|>0.92`。
- 专家相位阈值、slow gain、insert 下降速率限制均沿用原实现。

### Franka Panda

- 7 关节、 tendon 夹爪、`hand` TCP + 夹持中心偏移。
- Home 与 Menagerie keyframe 一致。
- 手指摩擦提升到 `3.0`。
- 原场景立方体摩擦 `5.0 0.01 0.001`。
- 地面 `solref=[0.001, 1.0]`、`solimp=[0.99,0.999,0.001,0.5,2.0]`、
  `noslip_iterations=10`。
- 成功判定要求实际抬升至少 10 cm、目标 xy 3.5 cm 内、z 3.5 cm 内、
  释放后稳定 5 步。

### Piper

- 保留 MJCF 的 6 关节、双指滑轨、位置执行器 kp/kv、Home keyframe。
- 保留 elliptic cone 与 `impratio=10`，在组合场景中提升为场景级设置。
- TCP 使用 `link6` 到夹持中点的固定偏移。
- 夹爪增益提升到 `kp=200`，确保闭合指令能克服连杆阻力并形成真实接触。

## 有意未迁移

- PiperSim 的 ROS 2、MoveIt、SocketCAN、相机、标定和 Docker 编排。
- FrankaSim 的 BC/DAgger/PPO 训练循环和预训练权重；平台只保留策略/数据接口。
- YAM 的 Colab notebook 与旧 `yam_peg_insert` 包名。
- 三个源仓库中的运行产物、缓存和与本平台无关的脚本。

## 兼容性说明

新平台没有假装逐字节复刻旧环境：统一动作接口会增加机器人适配层，观测改为
显式 schema，任务与机器人解耦。物理参数和两个核心专家的成功回归用于保证
行为等价的关键部分，而不是仅验证目录可以导入。
