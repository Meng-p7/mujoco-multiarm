# 实验日志

本页是项目实验结果的统一入口，按最新实验在前排列。逐种子 JSON、录像和训练日志是证据，结论只在这里维护。运行工具的方法见[数据与策略指南](DATA.md)，软件回归见[工程验证](TESTING.md)。

## 2026-12-12 · Piper 视觉 ACT 训练与闭环评测

**问题：** 仅用机器人本体状态和顶视、腕部图像训练的 ACT，在新的物体初始位置能否完成抓取放置？逐步融合动作块是否比整块执行更好？

**训练。** 输入来自下文的 [Piper 演示数据](#piper-demos)：两路 `240×320` RGB 与 20 维本体状态，输出为 7 维动作。使用 LeRobot 0.7 和 Kaggle T4；下表区分启动、导出和模型表现，避免把作业报错当作策略失败。

| Kaggle 版本 | 设置或变更 | 实际结果 |
|---|---|---|
| v1 | 启动 ACT 训练 CLI | 解析配置时遇到预装 Transformers 不兼容；未开始训练。 |
| v2 | 尝试约束 `transformers<5` | `tokenizers` 在 Python 3.13 下构建失败；未开始训练。 |
| v3 | 移除 Transformers | 预装 PEFT 导入时仍依赖 Transformers；未开始训练。 |
| v4 | 固定 `transformers==5.22.0`；25,000 步，动作块 20，启用 VAE | 训练完成，导出脚本将 `last` 当作数字解析，未导出权重。 |
| v5 | 修复 checkpoint 选择，沿用 v4 训练设置 | 成功导出。主 loss 首末为 6.382 / 0.135。早期评测循环曾重复传入首帧，不能将该次冒烟结果作为闭环基准。 |
| [v6](https://www.kaggle.com/code/moon4413/mujoco-multiarm-act/version/6) | 30,000 步，`batch_size=8`，动作块 10，关闭 VAE 和 dropout，学习率 `1e-4` | 作业 `COMPLETE`。训练循环 **1:25:42**，含加载和保存的子进程 **1:27:02**。 |

v6 每 100 步记录一次主 `loss`：首末为 **0.404 / 0.095**，最低 **0.085**，前后各 10 条记录的均值为 **0.272 / 0.100**。训练 loss 不代表抓取成功率。

**闭环对照。** 修复首帧问题后，两个执行模式均使用同一 v6 checkpoint，在相同的 20 个未参与采集的种子 **50–69** 上运行。物体位置随机化，EGL/CPU 推理，50 Hz，每回合上限 500 步。开环模式每 10 步用最新观测预测下一块；Temporal Ensembling 每步用最新观测预测，按 `exp(-0.01 × lag)` 融合对当前动作的重叠预测。两种策略都不读取任务真值、奖励或专家动作。

| 执行方式 | 成功 | 抓取未中 `grasp_miss` | 抬升失败 `lift_miss` | 超时 |
|---|---:|---:|---:|---:|
| 开环执行动作块 | 0/20 | 15 | 5 | 20 |
| Temporal Ensembling | 0/20 | 17 | 3 | 20 |

**结论：** 从采集、训练到闭环推理的流程已跑通，但两种模式都没有完成放置；现有结果不能单独归因于数据量、动作分布或训练配置。另在已见种子 0–4 上尝试录制融合模式演示，0/5 成功；这 5 回合不计入上表。

**证据：** [逐种子对照报告](benchmarks/piper-act-v6.json)。本地推理目录为 `checkpoints/mujoco_multiarm_act/pretrained_model/`，含权重、配置和归一化统计，不含优化器。`model.safetensors` 的 SHA-256 为 `6d90f6457a5812f74949fb5c0c52fa8bcb0db8e6cb3a233aedb561df211caaf9`。训练日志为 `checkpoints/mujoco_multiarm_act/export/train.log`；日志和权重未提交到 Git。

下图是融合模式在种子 50 的**失败回合**：抓取未中，500 步超时，不是专家演示。

![Piper ACT 顶视与腕部录像：种子 50，抓取未中](assets/piper-act-failure.gif)

**复现评测与录像：** 在仓库根目录运行，使用上述 v6 权重。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
MODEL=checkpoints/mujoco_multiarm_act/pretrained_model
pixi run -e lerobot python scripts/compare_act.py \
  --robot piper --task pick_place --randomize-objects --observation-mode vision \
  --episodes 20 --seed 50 --max-steps 500 \
  --checkpoint "$MODEL" --output data/act_v6_seeds50-69.json
pixi run -e lerobot python scripts/render_demo_assets.py \
  --only act --act-checkpoint "$MODEL" --act-seed 50 --act-allow-failure --output-dir docs/assets
```

<a id="piper-demos"></a>

## 2026-12-11 · Piper 随机化专家与视觉数据采集

**问题：** 随机化物体初始位置后，脚本专家能否稳定产出可用于视觉模仿的成功轨迹？门槛是 20 个种子中至少成功 18 次。

**结果：** `Piper + Pick-and-Place` 专家在种子 0–19 上 **20/20 成功**，平均 **122.95 步**。随后在 EGL 下从种子 0 开始采集，允许最多 100 次尝试，实际 **50 次尝试得到 50 条成功轨迹**（种子 0–49，50 个不同物体初始位置）。评估种子与采集种子有重叠，这不是对学习策略的泛化测试。

**产物：** 单回合导出检查使用过 Piper 的 124 步演示；LeRobot 0.7 产物 `/tmp/piper_lerobot` 包含 `observation.state`、`action`、两路 `observation.images.*`、`simulation_time` 和 `meta/info.json`。正式发布的 [LeRobot 数据集](https://huggingface.co/datasets/dream0906/pick_and_place) 共 6143 个动作帧。本体状态为 20 维，动作为 7 维，顶视与腕部 RGB 均为 `240×320×3`；HDF5 时间轴与 LeRobot 标注均为 50 Hz。初始位置和种子是轨迹元数据，不是策略输入。导出回读未发现物体或目标真值特征。

```bash
pixi run python scripts/evaluate.py --robot piper --task pick_place \
  --randomize-objects --policy expert --episodes 20 --seed 0
MUJOCO_GL=egl pixi run python scripts/collect_demos.py --robot piper --task pick_place \
  --randomize-objects --observation-mode vision --seed 0 --successes 50 --max-attempts 100 \
  --output data/piper_pick_place_50.hdf5
pixi run -e lerobot python scripts/export_lerobot.py data/piper_pick_place_50.hdf5 \
  --repo-id dream0906/pick_and_place --root data/lerobot/pick_and_place
```

## 2026-12-11 · YAM–Piper 交接碰撞审计

**问题与方法：** 旧顶视录像中的两臂是投影重叠，还是真有接触？使用 `make_env(["yam", "piper"], "handoff", max_steps=500)` 和脚本专家，种子 0，`frame_skip=10`、`action_scale=0.05`、物理步长 0.002 s。每个 `mj_step` 后读取 `data.contact`，而不是只检查控制步末尾。录像使用 `overhead_cam`、stride 2、25 fps。

**修复前：** `2fb890a` 的旧录像对应 306 步回合。YAM 放置阶段，其 `link_4` 的碰撞胶囊（geom 18，半径 0.030 m、半长 0.015 m）与 Piper `link3` 的碰撞网格胶囊代理（geom 121）发生物理接触；两个 geom 在 MJCF 中均未命名。下表是该回合的跨臂接触，控制步从 0 开始。

| 控制步 | 物理子步 | 时间（s） | dist（m） | 法向力（N） |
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

另一次在修复前版本的同任务审计记录了 178 个跨臂接触子步、6 组接触对，最大法向力 57.61 N，最小 `dist` 为 -0.006233 m。YAM 的 37 个、Piper 的 11 个 group 3 碰撞 geom 的 `contype/conaffinity` 均为 `1/1`；94 个零掩码 geom 都是 group 2 视觉网格，场景无跨机器人 `contact/exclude`。

**修复后（`0fd769a`）：** 将交接区从 `(0.40, 0.00, 0.02)` 移到 `(0.42, 0.04, 0.02)`，没有关闭碰撞检测。两臂均完成真实抓取和抬升，跨臂接触子步为 **0**，碰撞代理的全程最小净距约 **18.3 mm**。见[修复后的专家录像](assets/handoff.gif)。该结论限于本次种子与场景。

## 基线 · 脚本专家演示

以下是在各自任务中以种子 0 运行脚本专家得到的单回合结果，不能当成跨种子成功率，也不是 ACT 的成绩。

| 机器人 | 任务 | 成功时的控制步数 |
|---|---|---:|
| I2RT YAM | Peg-in-Hole | 142 |
| AgileX Piper | [Pick-and-Place](assets/piper-pick-place.gif) | 124 |
| Franka Panda | Pick-and-Place | 147 |
| YAM + Piper | Handoff（修复后） | 307 |

## 新实验条目模板

复制以下条目到日志顶部。对照实验注明哪些条件不变；训练用过的种子、正式评测和额外演示要分开统计。

```markdown
## YYYY-MM-DD · 实验名称
- 问题：要验证什么？
- 设置：代码或 checkpoint 版本、数据、种子、执行模式、对照条件。
- 结果：分子/分母、指标、异常或失败原因；未测项明确标注。
- 结论：结果支持什么判断，还有哪些限制？
- 复现与证据：命令、原始报告和录像的链接。
```
