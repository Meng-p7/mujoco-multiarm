# 实验日志

脚本专家和训练模型的成绩分开报告。复现 v6 结果时请使用当时的代码（`dcc0c95`）、数据快照和权重；后续版本已改变闭爪时机和动作融合方式。

## 2026-12-13 · Piper ACT v7 时间融合消融与独立验证

**独立种子 100–119：35 步队列和最佳新 TE（最新预测优先、窗口 25、系数 0.05）均为 11/20（55%）。** 新 TE 在选参集上比队列多成功 3 次，但这一优势没有在独立集复现。若优先考虑放置成功率和推理开销，保留 35 步队列是合理的：队列每 35 步调用一次模型，TE 每步调用一次。这不是两种策略在总体上等效的证明。

| 种子与用途 | 35 步队列 | 新 TE：25 / 0.05 | 50 步队列（历史） | 旧 TE：50 / 0.01（历史） |
|---|---:|---:|---:|---:|
| [100–119，独立测试](benchmarks/piper-act-v7-finalists-seeds100-119.json) | 11/20（55%） | 11/20（55%） | 未测 | 未测 |
| [50–69，训练已见](benchmarks/piper-act-v7-finalists-seeds50-69.json) | 10/20（50%） | 15/20（75%） | 7/20（35%） | 10/20（50%） |
| 80–99，训练未见、用于选参 | 11/20（55%） | 14/20（70%） | 5/20（25%） | 9/20（45%） |

独立集逐种子配对：9 个两者都成功，只有队列成功的是 114、117，只有新 TE 成功的是 103、105，7 个都失败。两种方式各有 9 次超时，但失败分布不同：按 `grasp_miss / lift_miss / place_error / slip` 排列，队列为 **7 / 1 / 1 / 0**，新 TE 为 **2 / 3 / 4 / 0**。已见集只用于对齐[历史基线](benchmarks/piper-act-v7-seeds50-69.json)，不能当作泛化成绩。

### 80–99：选择 TE 配置

每个配置使用相同的 20 个初始位置。仅用下表选参：先比成功数，再比抓取和抬升失败总数（越少越好）；若仍并列，比成功回合平均步数，再取较小窗口、较小系数。窗口 15 和 25 在系数 0.05 时同为 14/20；前两类失败分别为 6 和 5，因此选窗口 25。在开始 50–69 和 100–119 评测之前已写入[冻结清单](benchmarks/piper-act-v7-te-selection.json)，之后未再调参。

| 模式与窗口 / 系数（逐种子报告） | 成功率 | `grasp_miss` | `lift_miss` | `place_error` | `slip` |
|---|---:|---:|---:|---:|---:|
| [35 步队列（基线）](benchmarks/piper-act-v7-queue35-seeds80-99.json) | 11/20（55%） | 4 | 3 | 2 | 0 |
| [旧预测优先 50 / 0.01（基线）](benchmarks/piper-act-v7-seeds80-99.json) | 9/20（45%） | 3 | 3 | 4 | 1 |
| [最新优先 50 / 0.01（只改方向）](benchmarks/piper-act-v7-te-newest-w50-c0.01-seeds80-99.json) | 11/20（55%） | 2 | 5 | 2 | 0 |
| [最新优先 15 / 0.05](benchmarks/piper-act-v7-te-newest-w15-c0.05-seeds80-99.json) | 14/20（70%） | 4 | 2 | 0 | 0 |
| [最新优先 15 / 0.1](benchmarks/piper-act-v7-te-newest-w15-c0.1-seeds80-99.json) | 13/20（65%） | 2 | 4 | 1 | 0 |
| [最新优先 25 / 0.05（入围）](benchmarks/piper-act-v7-te-newest-w25-c0.05-seeds80-99.json) | 14/20（70%） | 3 | 2 | 1 | 0 |
| [最新优先 25 / 0.1](benchmarks/piper-act-v7-te-newest-w25-c0.1-seeds80-99.json) | 13/20（65%） | 3 | 3 | 1 | 0 |
| [最新优先 50 / 0.05](benchmarks/piper-act-v7-te-newest-w50-c0.05-seeds80-99.json) | 13/20（65%） | 3 | 3 | 1 | 0 |
| [最新优先 50 / 0.1](benchmarks/piper-act-v7-te-newest-w50-c0.1-seeds80-99.json) | 11/20（55%） | 3 | 4 | 2 | 0 |

固定窗口 50 和系数 0.01 时，只反转方向便保留了旧 TE 的 9 次成功，并额外完成了种子 83、92。其余配置同时改变窗口或系数，不应把全部变化归因于方向。

### 复现 TE 实验

使用同一个本地 v7 checkpoint（权重 SHA-256 见冻结清单），不重训。输入仍为顶视和腕部 RGB 加本体状态，物体位置随机化，CPU/EGL、50 Hz，每回合最多 500 步。七组扫描共 140 个新回合，两名入围者在两批种子上共 80 个新回合；历史基线没有重跑。

每次都预测完整的 50 步动作块。TE 只取最近 `m` 个块（`m` 不超过窗口，回合开始时用已有的块）；距当前 `j` 步的预测取块内第 `j` 个动作（从 0 起）。`newest` 的权重为 `exp(-coeff × j)`，`oldest` 为 `exp(-coeff × (m-1-j))`，均除以权重和。每回合清空历史；不传新参数时仍为 `oldest`、完整窗口。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
base=(pixi run -e lerobot python scripts/compare_act.py
  --checkpoint checkpoints/mujoco_multiarm_act_v7/export/pretrained_model
  --robot piper --task pick_place --randomize-objects --observation-mode vision
  --policy-device cpu --episodes 20 --max-steps 500 --frame-skip 10 --action-scale 0.05)
for pair in '15 0.05' '15 0.1' '25 0.05' '25 0.1' '50 0.05' '50 0.1' '50 0.01'; do
  read -r w c <<< "$pair"
  "${base[@]}" --seed 80 --te-only --ensemble-direction newest \
    --ensemble-window "$w" --ensemble-coeff "$c" \
    --output "outputs/act_v7/te-newest-w${w}-c${c}-seeds80-99.json"
done
for seed in 50 100; do
  "${base[@]}" --seed "$seed" --n-action-steps 35 --ensemble-direction newest \
    --ensemble-window 25 --ensemble-coeff 0.05 \
    --output "outputs/act_v7/finalists-seeds${seed}-$((seed+19)).json"
done
```

## 2026-12-13 · Piper ACT v7 队列执行步数消融（未见种子 80–99）

**35 步队列在这组种子上成功最多：11/20（55%），比 50 步队列多 6 次，比逐步时间融合（TE）多 2 次。** 固定下节的本地 v7 权重，不重训。模型每次仍预测 50 步；队列只执行前 `n_action_steps` 个动作，然后用最新观测重新预测。四组各跑 20 回合（共 80 个新回合）；50 步和 TE（系数 `0.01`）直接引用原报告，本次未重跑。

| 执行方式（逐种子报告） | 成功率 | 抓取未中 `grasp_miss` | 抬升失败 `lift_miss` | 放置偏差 `place_error` | 未稳定放置 `slip` |
|---|---:|---:|---:|---:|---:|
| [队列 10 步](benchmarks/piper-act-v7-queue10-seeds80-99.json) | 5/20（25%） | 9 | 5 | 1 | 0 |
| [队列 15 步](benchmarks/piper-act-v7-queue15-seeds80-99.json) | 6/20（30%） | 6 | 6 | 2 | 0 |
| [队列 25 步](benchmarks/piper-act-v7-queue25-seeds80-99.json) | 10/20（50%） | 4 | 4 | 2 | 0 |
| [队列 35 步](benchmarks/piper-act-v7-queue35-seeds80-99.json) | 11/20（55%） | 4 | 3 | 2 | 0 |
| [队列 50 步（基线）](benchmarks/piper-act-v7-seeds80-99.json) | 5/20（25%） | 3 | 4 | 8 | 0 |
| [逐步 TE（基线）](benchmarks/piper-act-v7-seeds80-99.json) | 9/20（45%） | 3 | 3 | 4 | 1 |

四列失败数按回合结束时的环境判定统计，所有失败均为 500 步超时。缩短队列并非越短越好：10 步与 50 步同为 5 次成功，但前者有 9 次抓取未中，后者有 8 次放置偏差。按种子配对，25 步成功的 10 个种子在 35 步也都成功，后者仅多了 seed 84。种子 80–99 均未参与权重训练（训练为 0–79）；若据此选用 35 步，应在另一批未用于选参的种子上验证。

**复现四组新实验。** 与基线相同：Piper 抓取放置、物体位置随机化、双相机及本体状态、CPU/EGL，50 Hz（物理步长 0.002 s，`frame_skip=10`）。`--queue-only` 不运行 TE；不传 `--n-action-steps` 时队列沿用 checkpoint 配置。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
MODEL=checkpoints/mujoco_multiarm_act_v7/export/pretrained_model
for n in 10 15 25 35; do
  pixi run -e lerobot python scripts/compare_act.py \
    --robot piper --task pick_place --randomize-objects --observation-mode vision \
    --checkpoint "$MODEL" --policy-device cpu --queue-only --n-action-steps "$n" \
    --episodes 20 --seed 80 --max-steps 500 --frame-skip 10 --action-scale 0.05 \
    --output "outputs/act_v7/queue${n}-seeds80-99.json"
done
```

## 2026-12-13 · Piper ACT v7 模型闭环评测

**未见种子 80–99：逐步时间融合成功 9/20（45%），50 步动作队列成功 5/20（25%）。** 两种方式从相同的 20 个物体位置出发：3 个种子两者都成功，6 个仅融合成功，2 个仅队列成功，9 个都失败。这 20 对回合里融合净多成功 4 次；不能据此断定换一批种子也会提高 20 个百分点。

| 种子（逐回合报告） | 执行方式 | 成功 | 抓取未中 `grasp_miss` | 抬升失败 `lift_miss` | 放置偏差 `place_error` | 未稳定放置 `slip` |
|---|---|---:|---:|---:|---:|---:|
| [80–99，未见](benchmarks/piper-act-v7-seeds80-99.json) | 动作队列 | 5/20（25%） | 3 | 4 | 8 | 0 |
| 80–99，未见 | 时间融合 | 9/20（45%） | 3 | 3 | 4 | 1 |
| [50–69，已见](benchmarks/piper-act-v7-seeds50-69.json) | 动作队列 | 7/20（35%） | 5 | 2 | 6 | 0 |
| 50–69，已见 | 时间融合 | 10/20（50%） | 2 | 2 | 6 | 0 |

所有失败回合均达到 500 步上限；表中失败类型取自回合结束时的环境判定。v7 的[训练演示](benchmarks/piper-act-v7-data.json)覆盖种子 **0–79**。50–69 是为了复跑文档中的历史基准：[v6](benchmarks/piper-act-v6.json) 在这组上两种方式均为 0/20，但这些位置对 v6 未见、对 v7 已见，且动作块长度和融合实现也不同，不能当作同一留出集的版本提升。

**权重。** [Kaggle v7](https://www.kaggle.com/code/moon4413/mujoco-multiarm-act/version/7) 作业状态 `COMPLETE`，最终 checkpoint `last`。导出配置和训练摘要均指向数据快照 `a10aeeb9b0233bb7fe3e1d78f4d67b3373b3ba04`：30,000 步、batch 8、动作块 50。完整推理目录为 `checkpoints/mujoco_multiarm_act_v7/export/pretrained_model/`，含前后处理配置及归一化统计；`model.safetensors` 的 SHA-256 为 `621d53bcce6ee450a4935159bcc73b499d39c566cf2b26ce2b5180822d873fed`。权重只保存在本地，未覆盖 v6。

**复现。** 评测代码 `38eee67`，LeRobot 0.7.0 / Torch 2.15.0 / MuJoCo 3.17.0。两种方式都只看本体状态和顶视、腕部 RGB，50 Hz；队列每 50 步重规划，融合每步重规划（系数 `0.01`，较早预测权重更高）。只有抓住、抬起并在目标处稳定释放才计成功。以下命令分别输出两组报告：

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
MODEL=checkpoints/mujoco_multiarm_act_v7/export/pretrained_model
for seed in 80 50; do
  pixi run -e lerobot python scripts/compare_act.py \
    --robot piper --task pick_place --randomize-objects --observation-mode vision \
    --checkpoint "$MODEL" --policy-device cpu --ensemble-coeff 0.01 \
    --episodes 20 --seed "$seed" --max-steps 500 \
    --output "outputs/act_v7/seeds${seed}-$((seed+19)).json"
done
```

## 2026-12-12 · Piper v7 专家数据

闭爪改为等手指稳定后再抬升。在种子 0–19 上专家仍为 **20/20 成功**，平均步数从 **122.95 降到 73.30**，近静止帧从 **42.86% 降到 4.98%**。种子 0–79 共采集 **80/80 条成功演示、5,856 帧、50 Hz**，闭爪用时 **10–14 步**。这是专家表现，不是 v7 模型成功率。见[逐种子统计与文件校验](benchmarks/piper-act-v7-data.json)和[数据快照](https://huggingface.co/datasets/dream0906/pick_and_place/tree/a10aeeb9b0233bb7fe3e1d78f4d67b3373b3ba04)。

## 2026-12-12 · Piper ACT v6 已见种子诊断（0–4）

**结论：** 同一初始化下专家 **5/5** 成功；v6 逐帧融合和每 10 步重规划分别 **0/5**。seed 0 先在接近阶段横向抓偏；即使专家把它送到正确抓点，模型仍不能按时启动抬升。这不是相机错位或夹爪正负号反转。只做了本地推理和诊断，未修改权重或启动 v7。

**对照方法。** 权重为下节 v6（SHA-256 `6d90f645…211caaf9`），[HF 训练集快照 `39188a40`](https://huggingface.co/datasets/dream0906/pick_and_place/tree/39188a40e11315ba8843550050dc4e02ea51c0a4)，不是 smoke 数据。直接读取 episode 0–4，分别 115/126/125/133/119 帧。LeRobot 0.7.0、Torch 2.15.0、CPU FP32；MuJoCo 3.17.0/EGL、随机物体、50 Hz、`frame_skip=10`、`action_scale=0.05`。帧号从 0 开始，状态/图像在动作**之前**取；阶段取生成该动作时的专家状态，不给 ACT 阶段、物体真值或未来观测。

- 独立复跑专家，与 HF 内嵌的两路 `240×320` RGB PNG **逐像素一致**；618 帧的 20 维状态和 7 维动作全部相等。特征名称、关节顺序和采样频率一致；仿真时间与记录之差小于 `1.2e-7 s`。
- 原生路径使用 `LeRobotDataset` 张量 → checkpoint 预处理器 → `policy.select_action()` → 后处理器。封装路径则独立解 PNG，传入 `uint8 HWC` 与状态。RGB→CHW→`/255`→ImageNet mean/std、状态归一化以及动作反归一化均与手算一致（最大绝对差 0）。状态/动作 mean/std 与 HF 元数据一致。动作为 6 个关节**增量**和 1 个夹爪**绝对**指令，`+1` 张开、`-1` 闭合。
- **封装不是完全等价。** checkpoint 默认是 10 步队列；相同队列、相同 `[-1,1]` 裁剪后，618 帧输出最大差 **0**。不裁剪的原生队列有 477 帧至少一维越界，最大越界 0.09181。时间融合（TE）则不同：`act.py` 把权重 1 给最新块，LeRobot 把它给最老块；同为 `+0.01` 时裁剪后 MAE **0.000639**、最大差 **0.02663**，用原生 `−0.01` 融合同一组块后最大差降到 **3.58e-7**。原生 `+0.01` 在 seed 0 仍抓空，且首帧不存在可供融合的历史块。

**离线误差。** 每帧喂专家的真实观测；用反归一化、裁剪后的 7 维动作对同帧专家动作求均值（不是训练的归一化 L1）。下表是默认封装 TE；[完整分种子/分阶段/分执行模式指标](benchmarks/piper-act-v6-seen-offline.csv)另列 6 个关节和夹爪误差。

| 专家阶段 | seed 0 帧（含两端） | seed 0 MSE / MAE | seed 0–4 帧数 | seed 0–4 MSE / MAE |
|---|---:|---:|---:|---:|
| 接近 | 0–4 | 0.08968 / 0.13340 | 40 | 0.05590 / 0.09270 |
| 预抓 | 5–8 | 0.04735 / 0.09309 | 22 | 0.03799 / 0.07690 |
| 下降 | 9–19 | 0.01637 / 0.02623 | 54 | 0.00977 / 0.02018 |
| 闭爪等待 | 20–79 | 0.00007 / 0.00194 | 300 | 0.00022 / 0.00224 |
| 抬升 | 80–88 | 0.12928 / 0.19771 | 47 | 0.13349 / 0.19732 |
| 搬运 | 89–92 | 0.01955 / 0.09174 | 44 | 0.01778 / 0.05944 |
| 放置 | 93–108 | 0.00612 / 0.02341 | 74 | 0.00251 / 0.01411 |
| 释放 | 109–114 | 0.00052 / 0.00886 | 37 | 0.00817 / 0.01665 |
| **全部** | **0–114** | **0.01882 / 0.03494** | **618** | **0.01814 / 0.03351** |

原生 `+0.01` TE 在 seed 0 为 **0.01905 / 0.03518**，队列（原生和封装）为 **0.02971 / 0.04053**。等待占五条轨迹的 **48.5%**；抬升仅占 **7.6%**，却贡献 **56.0%** 的总平方误差，且主要错在关节而非夹爪。只看总体 loss 会漏掉这一点。

按 LeRobot 的训练数据加载方式重建了 `t+[0..9]` 的目标块：**5,955** 个有效动作与同一轨迹的 HF 标签完全一致，**225** 个末端 padding 均正确屏蔽。用 `eval()`、无梯度重算该样本集的归一化 L1 为 **0.09463**；批量训练前向与逐帧推理的整块输出反归一化后最大差 **1.20e-6 以内**。这是 CPU 的验证，不是重跑 Kaggle 训练；训练配置没有固定 HF revision，不能据此声称与历史 CUDA/AMP 作业逐比特相同。

**闭环，seed 0。** [500 步 ACT 与 115 步专家逐帧对照 CSV](benchmarks/piper-act-v6-seen-seed0.csv)：位姿为动作前的世界坐标（米），`post_*` 是执行该行指令后的接触/抬升标志；专家成功结束后不外推其轨迹。`teacher_forced_act_grip` 用真实训练帧，与闭环的 `act_a_grip` 区分。

| 帧 | 专家与自由闭环 TE 的对照 |
|---:|---|
| 0 | TCP 和方块完全同起点。方块在 `(0.45924, −0.06906, 0.01998)` m；专家 J1=`−1`，ACT=`+0.04444`。前 5 帧累计指令分别约 `−8.68°` 与 `+0.39°`。 |
| 1 / 3 | TCP 首次相差 >1 mm / >10 mm（分别 **1.14 / 13.42 mm**）；第 3 帧仍在接近。 |
| 20 | 两者 TCP 高度都约 31 mm。专家 TCP `(0.45724, −0.07219, 0.03114)`，距物体 XY **3.70 mm**、闭爪 `−1`；ACT `(0.46553, +0.00298, 0.03094)`，偏 **72.32 mm**、指令 **+0.399**。同帧若给真实专家观测，ACT 输出 **−0.841**。 |
| 80 / 90 | 专家在 80 开始抬升，90 帧动作后达成抓持上升 ≥100 mm。ACT 在 80 帧距物体 XY 仍为 **72.04 mm**、夹爪 `+0.974`。 |
| 155 / 499 | ACT 到 155 才首次给负夹爪指令；全程最强闭合也仅 `−0.647`。500 步无一次手指接触，物体最大抬高约 0 mm，`grasp_miss` 超时；专家第 114 帧动作后成功。 |

[逐种子与受控交接结果](benchmarks/piper-act-v6-seen-closed.json)：TE 和队列均在 seed 0–3 `grasp_miss`，seed 4 `lift_miss`（最大抬高分别 60.70 / 54.92 mm，未过 100 mm）。seed 0 改用原生 TE 或每帧只执行块首动作也都抓空。

**区分两个故障的干预。** 以下仅用于诊断，不计入自主成功率。① 只将 seed 0 前五帧的 **J1** 换成记录的专家值，其他维度和后续所有动作仍由 ACT 决定：第 20 帧横向偏差从 **72.32 降到 4.30 mm**，出现双指抓持，但最大抬升只有 **51.97 mm**。五个种子的初始本体状态完全相同；换入各自真实相机画面时，专家首帧 J1 覆盖 `−1…+1`，ACT 只给 `−0.164…+0.044`。J2 会随画面明显变化，不能说模型完全不看图。

② 让专家执行前缀、用最近 9 帧预热融合，仅从交接帧起执行 ACT：在 **20 / 80** 帧交接分别只抬起 **66.94 / 55.32 mm**，均 `lift_miss`；若专家完成抬升，到 **89** 帧才交接，ACT 能自行搬运放置，**115 步成功**。seed 0 从 79→80 帧，TCP 只移动 **0.007 mm**，顶视/腕视每颜色值平均仅变 **0.023 / 0.044**（0–255）；但专家 J2 从 `−0.00052` 跳到 `−1`，J3、J5 也跳到 `+1`。在该真实抬升首帧，融合/无需融合的块首 J2 仅 **−0.00690 / −0.00644**。五个种子均有此现象。专家依赖内部 60 步计数；v6 只看当前帧，**学会了保持闭合，不等于学会何时离开等待**。

**当时的 v7 建议（非实测结论）。**

1. 保留 50 Hz 连续动作块，多采横向接近、不同物体位置和 `close→lift` 转场，少采静止等待。用物理稳定信号决定何时抬升，或让模型看见从历史指令算出的闭爪时长，不泄漏专家阶段和物体坐标。LeRobot 0.7 的 ACT 不支持直接设 `n_obs_steps>1`。
2. 573 个共同有效起点中，第 0/9 个预测的 MAE 为 **0.02946/0.03981**。建议在相同执行步数下对照 `chunk_size=5` 与 10，再比较 `n_action_steps=1` 与短队列；单步重规划没能修复旧权重。融合权重方向也应与 LeRobot 对齐。
3. 建议先固定 `use_vae=false`、`lr=1e-4`、`batch_size=8`、上限 `30k` 步，每 2k–5k 步用闭环抓取、抬升和放置结果选模，再测独立种子。没有证据说明开启 VAE 或增加步数就能改善结果。

本机诊断脚本和原始记录在 `outputs/act_v6_seen/`：`offline.csv` 含裁剪前的原生动作，另有 `feature_checks.json`、`parity.json`、`lift_boundary.csv` 和 `trace_*.csv`。

## 2026-12-12 · Piper 视觉 ACT 训练与闭环评测

**问题：** 仅用机器人本体状态和顶视、腕部图像训练的 ACT，在新的物体初始位置能否完成抓取放置？逐步融合动作块是否比整块执行更好？

**训练。** Kaggle T4、LeRobot 0.7，输入为[Piper 演示](#piper-demos)的两路 `240×320` RGB 和 20 维本体状态，输出 7 维动作。v1–v3 均未开始训练：预装 Transformers 或 PEFT 不兼容，回退到 `transformers<5` 时 tokenizers 又无法在 Python 3.13 下构建。

| Kaggle 版本 | 设置或变更 | 实际结果 |
|---|---|---|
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

**产物：** 单回合导出检查使用过 Piper 的 124 步演示；LeRobot 0.7 产物 `/tmp/piper_lerobot` 包含 `observation.state`、`action`、两路 `observation.images.*`、`simulation_time` 和 `meta/info.json`。当时发布的 [LeRobot 数据快照](https://huggingface.co/datasets/dream0906/pick_and_place/tree/39188a40e11315ba8843550050dc4e02ea51c0a4) 共 6143 个动作帧。本体状态为 20 维，动作为 7 维，顶视与腕部 RGB 均为 `240×320×3`；HDF5 时间轴与 LeRobot 标注均为 50 Hz。初始位置和种子是轨迹元数据，不是策略输入。导出回读未发现物体或目标真值特征。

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
