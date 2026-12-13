<div align="center">
  <h1>MuJoCo Multiarm</h1>
  <p><strong><a href="https://meng-p7.github.io/mujoco-multiarm/">在线试玩：进入 3D 交互展厅 →</a></strong> · 浏览器本地实时仿真，无需安装 Python</p>
  <p>在电脑上看机械臂抓方块、插销，或把同一个方块从一只机械臂交给另一只。</p>
  <img src="docs/assets/handoff.gif" width="720" alt="YAM 把方块放在工作台中间，Piper 接着把它搬到另一侧">
  <p><em>双臂交接不是空中递接：YAM 先放下方块并退开，Piper 再上前抓取。</em></p>
</div>

不需要真实机械臂，也不用先训练模型。演示里的 YAM、Piper 和 Franka 都按写好的步骤在仿真中操作。你也可以把动作和相机画面录下来，让模型从这些例子里学习，再看它能否独立完成同一任务。

网页版提供 Piper 抓放、YAM 插销、Franka 抓放和双臂交接。拖动旋转视角，点击桌面随机摆放任务物体，再点 **运行专家**。想本地构建或部署到自己的 GitHub Pages，请看[展厅说明](web/README.md)。

## 快速开始

以下命令都在仓库根目录运行。终端演示不需要桌面；看 3D 窗口和控制台时需要桌面。

**1. 安装。** 在 Linux x86-64 上先装好 Pixi（管理运行环境的工具，官网 `pixi.sh`），再用它安装本项目需要的软件：

```bash
pixi install
```

**2. 在终端跑一次抓取。** Piper 会抓起方块、搬到标记处并松手。看到 `success` 和步数就说明跑通了；这一步不弹窗。

```bash
pixi run demo
```

**3. 打开 3D 窗口。** 想亲眼看刚才的动作，运行：

```bash
pixi run python scripts/run_expert.py --robot piper --task pick_place --render
```

**4. 打开控制台。** 选好机械臂和任务，点 **Apply → Start** 开始；想看清夹爪闭合的一瞬间，可以先点 **Pause**，再点 **Step** 一步步看。

```bash
pixi run console
```

**5. 体验双臂交接。** 在桌面上运行下面的命令，重现页首的演示。只想在终端看结果则用 `pixi run handoff`。

```bash
pixi run python scripts/run_expert.py --robot yam --robot piper --task handoff --render
```

## 从两个角度看抓取

左边是工作台上方的相机，能看见方块要搬到哪里；右边的相机随手腕移动，能看清夹爪是否对准方块。这是按步骤控制的 Piper 演示，不是训练模型的成绩。

![Piper 抓取并放置方块：左为顶视，右为腕部视角](docs/assets/piper-pick-place.gif)

换成学出来的 ACT，它只看这两路画面和机械臂自己的状态，不知道方块坐标。v6 在 20 个新起点一次也没放好（0/20）；v7 换到另一批没用来训练、也没用来挑参数的起点，[独立测试的成功率是 11/20 = 55%](docs/EXPERIMENTS.md)。

控制台把相机画面、夹爪开度和运动轨迹放在一起：

![仿真控制台，含相机画面、机械臂状态和播放按钮](docs/assets/console.png)

想改动一个小例子，从[可运行示例](examples/)入手；想知道学出来的模型成功了几次、失败在哪里，看[实验记录](docs/EXPERIMENTS.md)。

<details>
<summary>进阶：采集数据、训练与测试</summary>

**录一条演示。** 下面的命令会随机摆放方块，不开窗口，把成功的一回合保存为 HDF5（一个同时装下画面、动作和时间的文件）。请使用新的输出文件名，以免覆盖旧数据。

```bash
MUJOCO_GL=egl pixi run python scripts/collect_demos.py --robot piper --task pick_place \
  --randomize-objects --observation-mode vision --output data/piper_demo.hdf5
```

每个动作都与**出手前**的画面和状态配对，最后多留一帧记录结果。Piper 每秒记录 50 步；模型能看见顶视、腕部两路画面，能读到机械臂自身状态，但不能直接读取方块坐标。

**转为训练数据。** LeRobot 是训练机器人模型的工具。下面只在本地转换，不会上传；`--root` 要选一个新的目录。

```bash
pixi install -e lerobot
pixi run -e lerobot python scripts/export_lerobot.py data/piper_demo.hdf5 \
  --repo-id local/piper-demo --root data/lerobot/piper-demo
```

**训练和试用模型。** ACT 是一种从演示中学习、一次预测接下来多步动作的模型。`kaggle/act/train_act.py` 默认用已发布的 `dream0906/pick_and_place` 数据训练，不会读取上面的本地样例。要在自己的 Kaggle 账号上训练，先在 `kaggle/act/kernel-metadata.json` 把 `id` 换成自己的项目，再用 `kaggle kernels push -p kaggle/act -t 14400` 提交；这会使用 GPU 配额。

训练完成后，从 Kaggle 的 **Output** 下载整个 `export/pretrained_model/`（训练好的模型权重和配套配置）。放到下面 `--checkpoint` 指定的位置，脚本会从相同的起点各跑一回：一种做完预测的一串动作再看新画面，另一种每步都看新画面，把对这一步的几次预测合起来。默认更信早先的预测，也可以改成更信最新的，并选用最近多少次预测。

```bash
MUJOCO_GL=egl pixi run -e lerobot python scripts/compare_act.py --robot piper --task pick_place \
  --randomize-objects --observation-mode vision --checkpoint checkpoints/mujoco_multiarm_act/pretrained_model \
  --output outputs/act_compare.json
```

**检查代码。** 用默认环境跑 `pixi run test` 和 `pixi run lint`，不要在 LeRobot 环境跑整套测试。

</details>

<details>
<summary>代码目录结构</summary>

| 想找什么 | 去哪里 |
|---|---|
| 机械臂的外形和参数 | `assets/` 放模型与原始许可证，`configs/robots/` 放关节、夹爪和起始姿势。添加机械臂可对照 `piper.yaml`。 |
| 工作台和任务的成功条件 | `src/mujoco_multiarm/scenes/` 搭场景，`envs/tasks/` 定义怎样算抓稳、放好或完成交接。 |
| 机械臂怎样动 | 同一包下的 `controllers/` 控制关节和夹爪，`experts/` 存放演示中使用的控制步骤。 |
| 运行、录制和回放 | `scripts/` 是命令入口，`src/mujoco_multiarm/runners/` 负责执行。接入自己的控制程序时，实现 `reset()` 开始新回合、`act()` 根据当前画面或状态给出动作。 |
| 控制台和测试 | `src/mujoco_multiarm/visualization/` 和 `tests/`。 |

</details>
