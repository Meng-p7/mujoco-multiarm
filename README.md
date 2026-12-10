<div align="center">
  <h1>MuJoCo Multiarm</h1>
  <p><strong>一个平台，轻松运行 YAM、Piper 和 Franka 的抓取、插销与双臂交接。</strong></p>
  <p>纯 Python · 零 ROS 2 · Gymnasium · HDF5 / LeRobot</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12">
    <img src="https://img.shields.io/badge/MuJoCo-3.17-FF6F00" alt="MuJoCo 3.17">
    <img src="https://img.shields.io/badge/Gymnasium-1.3-008080" alt="Gymnasium 1.3">
    <img src="https://img.shields.io/badge/ROS%202-Free-2E8B57" alt="ROS 2 Free">
  </p>
</div>

<p align="center">
  <img src="docs/assets/handoff.gif" width="720" alt="YAM 与 Piper 真实双臂交接仿真">
</p>

<p align="center"><em>真实运行：YAM + Piper 异构双臂交接，seed 0，306 步完成。</em></p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#项目能做什么">功能</a> ·
  <a href="#已验证成果">成果</a> ·
  <a href="#扩展与文档">文档</a>
</p>

---

## 快速开始

> 第一次使用？跟着下面四步即可。

### 1. 安装

需要 Linux x86-64、[Pixi](https://pixi.prefix.dev/latest/) 0.73+。打开可视化控制台需要桌面环境。

```bash
pixi install
```

默认环境使用 Python 3.12、MuJoCo 3.17 和 Gymnasium 1.3，依赖版本固定在 `pixi.lock` 中。

### 2. 运行第一个任务

```bash
pixi run demo
```

你会看到 Piper 接近红色方块、闭合夹爪、抬升、搬运并释放。终端会输出：

```text
episode 0: success, steps=124
```

### 3. 打开可视化控制台

```bash
pixi run console
```

选择 **Robot / Task / Policy**，点击 **Apply** 和 **Start**。你可以看到：

- 固定顶视与腕部相机画面；
- 两臂或单臂的关节位置、速度和 TCP 位姿；
- 夹爪开度、任务状态和 TCP 运动轨迹；
- 开始、暂停、单步、重置等控制。

![真实 Tk 控制台](docs/assets/console.png)

### 4. 体验双臂交接

```bash
pixi run handoff
```

YAM 先把物体送到中央交接区，Piper 再抓取并放置到另一侧。成功时会输出：

```text
episode 0: success, steps=306
```

> 无桌面服务器：使用 `MUJOCO_GL=egl pixi run demo`。控制台的无头冒烟命令见[验证记录](docs/TESTING.md)。

---

## 项目能做什么

| 你想做什么 | 平台提供 |
|---|---|
| 快速上手不同机械臂 | YAM、Piper、Franka 共用一套关节、夹爪和 TCP 接口 |
| 直接体验典型操作 | Pick-and-Place、Peg Insert、异构双臂交接 |
| 从多个视角观察 | 固定顶视相机和每个机器人的腕部 RGB 相机 |
| 采集自己的数据 | 图像、机器人状态、动作和时间戳同步记录，支持 HDF5 / LeRobot |
| 接入自己的算法 | 统一 Policy 接口，支持 ACT 风格动作块和 PPO 等自定义策略 |

### 单臂抓取，也能看清夹爪细节

下图左侧是顶视相机，右侧是 Piper 腕部相机，来自同一次真实成功回合。

![Piper 单臂抓取真实运行](docs/assets/piper-pick-place.gif)

### 采集第一份数据

```bash
MUJOCO_GL=egl pixi run python scripts/collect_demos.py \
  --robot piper --task pick_place --episodes 1 \
  --output data/piper_pick.hdf5 --record-images
```

生成的 HDF5 会同步保存观测、动作、奖励、时间戳以及顶视/腕部图像。回放时可以直接校验实际结果：

```bash
pixi run python scripts/replay_demo.py data/piper_pick.hdf5 \
  --robot piper --task pick_place --episode 0
```

LeRobot 是可选功能，安装与导出命令见[数据文档](docs/DATA.md)。

### 接入自己的算法

实现 `reset()` 和 `act()`，或提供 `module:factory(env)`，即可接入评测。先运行内置专家试试：

```bash
pixi run python scripts/evaluate.py --robot piper --task pick_place \
  --policy expert --episodes 3
```

平台内置随机、脚本专家、可调用函数、ACT 风格 `ChunkedPolicy` 和延迟加载 Torch checkpoint 的适配器，不会把训练框架耦合进环境核心。

---

## 已验证成果

以下结果均来自脚本专家的真实成功回合，种子为 0。

| 机器人 | 任务 | 验证结果 |
|---|---|---|
| I2RT YAM | Peg-in-Hole | 142 步成功 |
| AgileX Piper | Pick-and-Place | 124 步成功 |
| Franka Panda | Pick-and-Place | 147 步成功 |
| YAM + Piper | 异构双臂交接 | 306 步成功，两臂均真实接触、抓取和抬升 |

三种机器人的两种单臂任务都通过 Gymnasium `reset/step` 回归。其他机器人/任务组合保证环境、IK 与控制器可运行，但不宣称同等专家成功率。

---

## 扩展与文档

项目保持模块化，新增能力不需要修改核心环境：

- **新机器人**：准备 MJCF/网格和一份 YAML 配置。
- **新任务**：实现统一的 Task 接口。
- **新算法**：实现统一的 Policy 接口，或提供策略工厂。

| 文档 | 内容 |
|---|---|
| [架构与扩展](docs/ARCHITECTURE.md) | 机器人、场景、任务、控制器和策略的组织方式 |
| [数据采集与导出](docs/DATA.md) | HDF5 schema、LeRobot 导出和 Policy 接口 |
| [验证记录](docs/TESTING.md) | 测试结果、命令行冒烟、wheel 与 GUI 验证边界 |
| [迁移说明](docs/MIGRATION.md) | 三个源项目模型和参数的保留情况 |
| [可运行示例](examples/) | YAM 插销、Franka 抓取和异构场景示例 |

开发验证：

```bash
pixi run test
pixi run lint
```

---

## 验证边界

- 平台只做纯仿真，不连接 ROS 2、MoveIt、SocketCAN 或真实硬件。
- 完整专家成功只覆盖上表列出的组合。
- ACT/PPO 仅提供策略与数据接口，不包含训练循环或预训练权重。
- 默认测试环境验证 EGL RGB；Tk 控制台已通过 Xvfb 真实界面冒烟和截图检查，未进行人工桌面视觉验收。
- LeRobot 是可选 feature，不进入核心仿真依赖。

## 第三方许可证

- YAM：MIT，见 [I2RT_YAM_LICENSE](assets/licenses/I2RT_YAM_LICENSE)
- Piper：MIT，见 [PIPER_MODEL_LICENSE](assets/licenses/PIPER_MODEL_LICENSE)
- Franka Panda：Apache-2.0，见 [FRANKA_PANDA_LICENSE](assets/licenses/FRANKA_PANDA_LICENSE)

源项目迁移映射与保留参数见 [docs/MIGRATION.md](docs/MIGRATION.md)。
