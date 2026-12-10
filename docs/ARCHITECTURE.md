# 架构设计

## 1. Robots：资产与规格

`RobotSpec` 是机器人静态契约，`RobotInstance` 是编译后模型中的运行时视图。

- `configs/robots/*.yaml`：模型来源、关节/执行器顺序、Home、限位、夹爪、TCP、物理覆盖。
- `load_robot_spec()`：支持内置名称或显式 YAML 路径；本地路径相对 YAML/仓库根解析。
- `ModelSource`：支持 `local` 与 `menagerie`。
- `RobotInstance`：将 `name_` 命名空间映射到 joint/qpos/dof/actuator/gripper/TCP ID。

统一动作约定：

```text
[delta_joint_1, ..., delta_joint_N, gripper]
```

所有分量在 `[-1, 1]`。关节分量是位置目标增量；夹爪分量由适配器解释：

- `absolute`：`-1` 关闭、`+1` 打开，中间值线性映射。
- `delta`：按 `action_scale` 增量修改执行器目标，兼容 YAM 原专家语义。

观测由每个机器人的 `qpos/qvel/TCP pose/gripper opening` 与任务状态拼接，
并可通过 `observation_names()` 获取完整 schema。

## 2. Scenes：程序化构建

`SceneBuilder` 基于 `mujoco.MjSpec`：

- `add_robot()` 从本地或 Menagerie 加载机器人并 attach 到基座 frame。
- 每个实例使用独立前缀，支持同型多实例与异构双臂。
- `add_workbench()`、`add_box()`、`add_peg()`、`add_socket()`、
  `add_target()`、`add_camera()` 构建任务资产。
- 机器人 YAML 可声明场景级接触参数，例如 Piper 的 elliptic cone/impratio，
  Franka 的 noslip/地面 solref/solimp。
- `compile()` 返回 `MjModel`、`MjData` 和 `RobotInstance` 映射。

## 3. Envs：环境与任务

`BaseManipulationEnv` 实现标准 Gymnasium 5-tuple `step()` 与
`(observation, info)` `reset()`：

- 动作切片按机器人实例分配。
- 复位 Home、夹爪张开、任务随机化、可选物理 settle。
- 接触力通过 `mj_contactForce()` 转到世界坐标系。
- `rgb_array` 使用 `mujoco.Renderer`；`human` 使用 passive viewer。

任务独立实现：

- `PegInHoleTask`：严格横向/纵向/竖直插入判据、掉落/倾倒终止。
- `PickPlaceTask`：抬升、目标 xy/z、释放稳定步数独立判定成功。

Gymnasium Wrapper：

- `ActionDelayWrapper`：固定步数动作延迟。
- `ObservationNoiseWrapper`：可种子化高斯观测噪声。
- `DomainRandomizationWrapper`：摩擦、阻尼、质量/惯量随机化。

Wrapper 可按需要组合，例如：

```python
env = DomainRandomizationWrapper(env)
env = ActionDelayWrapper(env, delay_steps=2)
env = ObservationNoiseWrapper(env, noise_std=0.001)
```

## 4. Controllers：底层控制

- `DampedLeastSquaresIK`：通用 3/6-DoF DLS，支持 TCP 位置偏移、姿态误差、
  damping、null-space posture 和 reset-time joint target 求解。
- `JointPositionController`：归一化增量到执行器位置目标，并裁剪限位。
- `GripperController`：处理绝对/增量夹爪语义和执行器范围。
- `RobotActionAdapter`：组合关节与夹爪控制器。

控制器只依赖 `RobotInstance`，不导入具体任务或机器人类。

## 5. Runners：执行与数据

- `Policy` 协议：`reset()` + `act()`。
- `RandomPolicy`、`ExpertPolicy`、`CallablePolicy`、`ChunkedPolicy`、
  `TorchPolicy`、`PolicyRegistry`。
- `run_episode()`：统一回合循环与轨迹记录。
- `evaluate()`：成功率、成功步数、失败类型汇总。
- `HDF5Writer`/`read_episodes()`：增量写入与往返读取。
- `export_lerobot()`：延迟导入 LeRobot，写出 v3 数据集并调用 `finalize()`。

## 扩展新机器人

1. 将 MJCF 与网格放入 `assets/<robot>/`，保留许可证。
2. 复制 `configs/robots/piper.yaml`，修改模型路径、关节、执行器、Home、夹爪与 TCP。
3. 运行：

```bash
pixi run python - <<'PY'
from mujoco_multiarm.runners import make_env
env = make_env("my_arm", "peg_insert", max_steps=2)
print(env.reset(seed=0)[0].shape)
print(env.step(env.action_space.sample())[4])
env.close()
PY
```

特殊执行器只需在 `robots/spec.py` 的 `GripperSpec` 或
`controllers/mapping.py` 中增加适配，不应修改任务核心。

## 扩展新任务

1. 在 `envs/tasks/` 创建 `ManipulationTask` 子类。
2. 在构造函数中通过 `SceneBuilder` 添加道具并缓存 ID。
3. 实现 `reset()`、`begin_episode()`、`update()`、`observation()`。
4. 在 `runners/factory.py` 注册任务名称与默认步数。

## 明确边界

- 平台只做纯仿真，不连接 ROS 2、MoveIt、SocketCAN 或真实硬件。
- ACT/PPO 只定义策略与数据接口，不捆绑训练循环。
- 当前脚本专家对 YAM 插销和 Franka 抓取放置做了完整成功回归；其他机器人/任务
  组合保证环境、IK 与控制器可运行，但不宣称同等专家成功率。
