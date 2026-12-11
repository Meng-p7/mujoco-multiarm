<div align="center">
  <h1>MuJoCo Multiarm</h1>
  <p><strong>一个平台，轻松运行 YAM、Piper 和 Franka 的抓取、插销与双臂交接。</strong></p>
  <p>纯 Python · MuJoCo · Gymnasium · HDF5 / LeRobot</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12">
    <img src="https://img.shields.io/badge/MuJoCo-3.17-FF6F00" alt="MuJoCo 3.17">
    <img src="https://img.shields.io/badge/Gymnasium-1.3-008080" alt="Gymnasium 1.3">
  </p>
</div>

<p align="center">
  <img src="docs/assets/handoff.gif" width="720" alt="YAM 与 Piper 真实双臂交接仿真">
</p>

<p align="center"><em>真实运行：YAM + Piper 异构双臂交接，seed 0，307 步完成。</em></p>

<p align="center">
  <a href="#项目介绍">项目介绍</a> ·
  <a href="#功能展示">功能</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#已验证成果">成果</a> ·
  <a href="#扩展与文档">文档</a>
</p>

---

## 项目介绍

MuJoCo Multiarm 是一个面向机器人学习入门的统一仿真平台。它把 YAM、Piper 和 Franka 放进同一套接口，让第一次接触机械臂仿真的人也能快速运行任务、观察机器人动作并采集数据。

你不需要为每个模型分别搭建环境。选择机器人、场景和任务，就可以开始抓取、插销或双臂交接；需要更深入时，再通过统一接口接入自己的任务和算法。

## 功能展示

| 你可以做什么 | 项目提供 |
|---|---|
| 体验不同机械臂 | YAM、Piper、Franka 共用一套控制接口 |
| 运行典型操作任务 | 抓取放置、插销、异构双臂交接 |
| 从多个视角观察 | 固定顶视相机和机器人腕部相机 |
| 采集自己的数据 | 图像、状态、动作和时间戳同步记录，支持 HDF5 / LeRobot |
| 接入自己的算法 | 统一策略接口，支持 ACT 风格动作块和 PPO 等自定义策略 |

### 看清抓取过程

下图是**脚本专家**的成功回合，左为顶视相机，右为腕部相机。

![Piper 单臂抓取真实运行](docs/assets/piper-pick-place.gif)

### 视觉 ACT 的实测结果

[50 条专家演示](https://huggingface.co/datasets/dream0906/pick_and_place)已用于 Kaggle T4 批训练。部署后的 ACT 每次预测只读顶视/腕部 RGB 和机器人本体状态。在采集之外的种子 50–69 上，开环动作块和逐步融合各运行 20 回合，均为 **0/20 成功**。

下图是融合模式的实际失败回合（种子 50）：夹爪没有抓住方块，500 步超时。[逐种子结果与复现命令](docs/TESTING.md#随机化闭环对照)。

![ACT 闭环失败录像：顶视与腕部，seed 50](docs/assets/piper-act-failure.gif)

### 用控制台观察和操作

控制台把相机画面、机器人状态和运行控制放在同一个窗口里。选择机器人和任务后，可以开始、暂停、单步或重置，并查看关节、夹爪、末端位置和运动轨迹。

![真实 Tk 控制台](docs/assets/console.png)

### 采集数据与接入算法

```bash
MUJOCO_GL=egl pixi run python scripts/collect_demos.py \
  --robot piper --task pick_place --randomize-objects \
  --observation-mode vision --successes 1 --max-attempts 10 \
  --output data/piper_pick.hdf5
```

生成的 HDF5 会同步保存观测、动作、奖励、时间戳以及顶视/腕部图像。自己的算法只需实现 `reset()` 和 `act()`，或提供 `module:factory(env)`，即可接入评测。详细命令见[数据文档](docs/DATA.md)。

---

## 快速开始

> 第一次使用？按照下面顺序即可。终端任务和可视化任务都已区分。

### 1. 安装

需要 Linux x86-64、[Pixi](https://pixi.prefix.dev/latest/) 0.73+。可视化窗口和控制台需要桌面环境。

```bash
pixi install
```

默认环境使用 Python 3.12、MuJoCo 3.17 和 Gymnasium 1.3，依赖版本固定在 `pixi.lock` 中。

### 2. 在终端运行第一个任务

```bash
pixi run demo
```

这个命令不打开窗口。Piper 会完成抓取、抬升、搬运和释放，终端输出：

```text
episode 0: success, steps=124
```

### 3. 打开 MuJoCo 可视化窗口

```bash
pixi run python scripts/run_expert.py \
  --robot piper --task pick_place --render
```

这个命令会打开 MuJoCo 窗口，直接观看 Piper 完成抓取放置。关闭窗口或任务结束后退出。

### 4. 打开交互控制台

```bash
pixi run console
```

选择 **Robot / Task / Policy**，点击 **Apply** 和 **Start**。你可以同时查看：

- 固定顶视与腕部相机画面；
- 关节位置、速度和末端位置；
- 夹爪开度、任务状态和 TCP 运动轨迹；
- 开始、暂停、单步、重置等控制。

### 5. 体验双臂交接

```bash
pixi run handoff
```

YAM 先把物体送到中央交接区，Piper 再抓取并放置到另一侧。成功时会输出：

```text
episode 0: success, steps=307
```

> 无桌面服务器：使用 `MUJOCO_GL=egl pixi run demo`。`--render` 和控制台需要可用的桌面/OpenGL 环境；控制台的无头冒烟命令见[验证记录](docs/TESTING.md)。

---

## 已验证成果

以下结果均来自脚本专家的真实成功回合，种子为 0。

| 机器人 | 任务 | 验证结果 |
|---|---|---|
| I2RT YAM | Peg-in-Hole | 142 步成功 |
| AgileX Piper | Pick-and-Place | 124 步成功 |
| Franka Panda | Pick-and-Place | 147 步成功 |
| YAM + Piper | 异构双臂交接 | 307 步成功，两臂均真实接触、抓取和抬升 |

三种机器人的两种单臂任务都通过 Gymnasium `reset/step` 回归。其他机器人/任务组合保证环境、IK 与控制器可运行，但不宣称同等专家成功率。

### 验证边界

- 平台只做纯仿真，不连接真实硬件。
- 完整专家成功只覆盖上表列出的组合。
- ACT 提供 Kaggle 批训练和可选 LeRobot 推理；模型权重不提交到 Git。PPO 仅提供策略接入接口。
- 默认测试环境验证 EGL RGB；Tk 控制台已通过 Xvfb 实际启动和截图检查，不同桌面环境的外观可能略有差异。
- LeRobot 是可选功能，不进入核心仿真依赖。

---

## 扩展与文档

项目保持模块化，新增能力不需要修改核心环境：

- **新机器人**：准备 MJCF/网格和一份 YAML 配置。
- **新任务**：实现统一的任务接口。
- **新算法**：实现统一的策略接口，或提供策略工厂。

| 文档 | 内容 |
|---|---|
| [架构与扩展](docs/ARCHITECTURE.md) | 机器人、场景、任务、控制器和策略的组织方式 |
| [数据采集与导出](docs/DATA.md) | HDF5 格式、LeRobot 导出和策略接口 |
| [验证记录](docs/TESTING.md) | 测试结果、命令行冒烟、wheel 与 GUI 验证边界 |
| [可运行示例](examples/) | YAM 插销、Franka 抓取和异构场景示例 |

开发验证：

```bash
pixi run test
pixi run lint
```

## 许可证

- YAM：MIT，见 [I2RT_YAM_LICENSE](assets/licenses/I2RT_YAM_LICENSE)
- Piper：MIT，见 [PIPER_MODEL_LICENSE](assets/licenses/PIPER_MODEL_LICENSE)
- Franka Panda：Apache-2.0，见 [FRANKA_PANDA_LICENSE](assets/licenses/FRANKA_PANDA_LICENSE)
