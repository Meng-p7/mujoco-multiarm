# 实验日志：Piper 怎么学会抓放？

**先看答案（2026-12-13）：v6 在 20 个新起点一次也没放好；v7 在另一批独立起点放好了 11/20 次（55%）。** ACT 看顶视、腕部画面和机械臂自身状态，不知道方块坐标。只有抓住、抬起并在目标处稳定松手才算成功；演示脚本的成绩不算模型成绩。

```mermaid
flowchart LR
    A["v6：0/20"] --> B["诊断：抓偏，也错过抬升时机"] --> C["改演示：抓稳就抬"] --> D["调推理：多久再看一眼？"] --> E["换新起点：11/20"]
```

![v6 两种方式均为 0%；v7 基线队列 25%、融合 45%；v7 调优后两种方式在独立测试均为 55%](assets/act-versions.png)

每根柱子都是 20 回合，但三栏**不是同一批起点**：[v6 初测 50–69](benchmarks/piper-act-v6.json)，[v7 基线 80–99](benchmarks/piper-act-v7-seeds80-99.json)，[最终独立测试 100–119](benchmarks/piper-act-v7-finalists-seeds100-119.json)。不能把跨版本的变化全部归功于某一个改动。

## 1. v6 卡在哪？会闭爪，不等于知道何时抬手

种子 0 上，只帮模型纠正开头的横向动作，它抓到了，却没抬够高度；让专家先完成抬升再交手，模型反而能自己放好。旧专家闭爪后固定等 60 步：画面几乎没变，下一步的正确动作却突然从「等」变成「抬」。这是[受控交接](benchmarks/piper-act-v6-seen-closed.json)，不计入自主成功率。

![v6 的闭爪等待占 48.5% 的帧；抬升只占 7.6% 的帧，却贡献 56.0% 的动作平方误差](assets/act-v6-diagnosis.png)

分母不同：蓝色是 5 条已见专家轨迹中各阶段的**帧数**（共 618 帧），红色是给模型看同一帧时各阶段的**动作平方误差**，不是失败回合比例。[分阶段误差 CSV](benchmarks/piper-act-v6-seen-offline.csv) · [种子 0 逐帧记录](benchmarks/piper-act-v6-seen-seed0.csv) · [失败录像](assets/piper-act-failure.gif)

<a id="piper-demos"></a>

## 2. v7 先改演示，再调看画面的频率

**改数据。** 专家不再数够 60 步才抬，而是等手指稳定就抬。相同种子 0–19 上，专家仍为 20/20，平均步数从 123 降到 73，近静止帧从 42.9% 降到 5.0%。用这套脚本采了 [80 条成功演示、5,856 帧](benchmarks/piper-act-v7-data.json)（种子 0–79）。以下调推理的实验都用同一份 v7 权重，没有重训。

**调队列。** ACT 每次预测 50 步。队列只走前面若干步就重新看画面：走 10 步时常抓空（9 次），走满 50 步时常放偏（8 次）。在这 20 个用来挑参数的起点，中间的 25–35 步更好；35 步比 25 步只多成功一次。

![同一批种子 80–99 上，队列 10、15、25、35、50 步分别成功 25%、30%、50%、55%、25%；右侧为各组失败原因的回合数](assets/act-queue.png)

**调融合。** 另一种方法叫时间融合（TE）：每步都看新画面，把几次预测中针对当前动作的建议合起来。只改为更信最新预测，成功数就从 9/20 到 11/20。系数 0.05 时，回看 15 或 25 步都达到 14/20；后者抓取或抬升失败更少（5 次对 6 次），于是[锁定窗口 25，与 35 步队列一起复测](benchmarks/piper-act-v7-te-selection.json)。

## 3. 换一批起点，优势还在吗？

| 种子与用途 | 35 步队列 | 最新优先融合（窗口 25，系数 0.05） |
|---|---:|---:|
| [50–69：训练见过](benchmarks/piper-act-v7-finalists-seeds50-69.json) | 10/20 | 15/20 |
| 80–99：[队列](benchmarks/piper-act-v7-queue35-seeds80-99.json)和[融合](benchmarks/piper-act-v7-te-newest-w25-c0.05-seeds80-99.json)用来挑参数 | 11/20 | 14/20 |
| [100–119：定好参数才测](benchmarks/piper-act-v7-finalists-seeds100-119.json) | **11/20（55%）** | **11/20（55%）** |

独立测试里 9 个起点两者都成功，各有 2 个只成功一种，7 个都失败。**选参时融合领先的 3 次没有复现。** 如果在意推理开销，先用队列：它每 35 步调用一次模型，融合每步都要调用。20 个起点的平局并不证明两者处处一样好。

**双臂交接是另一项脚本实验。** 种子 0 上，挪动交接位置而不关闭碰撞检测后，YAM 与 Piper 的跨臂接触从 [11 个物理子步](benchmarks/handoff-2fb890a-seed0-contacts.csv)降为 0，最小净距约 18.3 mm。[修复后的演示](assets/handoff.gif)

## 浏览器展厅：脚本专家与渲染帧率

在 1080 × 768 视口下，从 `/mujoco-multiarm/` 加载生产构建，用无头 Chromium 148（ANGLE / AMD GFX1103_R1）各跑一次默认起点。Piper 和 Franka 分别完成抓放，YAM 销尖进入孔底，双臂场景中先后观测到 YAM 与 Piper 抬起同一方块并放到目标区。四次运行的面板采样中位数均为 **60 FPS**。这是该设备上的脚本演示，不是所有设备的最低帧率，也不是 ACT 策略成绩。[复现浏览器验收](../web/README.md#浏览器验收与部署)。

<details>
<summary>复现：重画图表、采集专家演示、重跑模型对照（Bash，从仓库根目录运行）</summary>

图表直接读取[原始 JSON 和 CSV](benchmarks/)，不用模型权重。绘图需要 Python 3.10+、Matplotlib 3.5+ 和中文字体（如 Noto Sans CJK 或文泉驿正黑）。诊断图只用种子 0–4 的 `wrap_te` 分阶段行；总误差占比按「阶段帧数 × 阶段 MSE」计算，不把 `all` 汇总行重复计入。

```bash
python3 scripts/plot_experiments.py
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# 可选：重采 v7 专家数据；使用新的输出路径，不会上传或启动训练。
pixi run python scripts/evaluate.py --robot piper --task pick_place --randomize-objects --policy expert --episodes 20 --seed 0
pixi run python scripts/collect_demos.py --robot piper --task pick_place --randomize-objects \
  --observation-mode vision --seed 0 --successes 80 --max-attempts 100 --output data/piper_v7_repro.hdf5
pixi run -e lerobot python scripts/export_lerobot.py data/piper_v7_repro.hdf5 \
  --repo-id local/piper-v7-repro --root data/lerobot/piper-v7-repro
```

v7 [训练脚本](../kaggle/act/train_act.py)使用[固定的数据快照](https://huggingface.co/datasets/dream0906/pick_and_place/tree/a10aeeb9b0233bb7fe3e1d78f4d67b3373b3ba04)。复测时只需本地完整推理目录（含归一化统计；权重 SHA-256 见[冻结清单](benchmarks/piper-act-v7-te-selection.json)）。条件与原报告一致：CPU/EGL、50 Hz、随机物体位置、每组 20 回合、每回合最多 500 步。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
out=outputs/act_v7_repro
base=(pixi run -e lerobot python scripts/compare_act.py
  --checkpoint checkpoints/mujoco_multiarm_act_v7/export/pretrained_model
  --robot piper --task pick_place --randomize-objects --observation-mode vision
  --policy-device cpu --episodes 20 --max-steps 500 --frame-skip 10 --action-scale 0.05)
# 原始基线：50 步队列及旧预测优先融合（完整窗口、系数 0.01）。
for seed in 50 80; do "${base[@]}" --seed "$seed" --output "$out/base-$seed.json"; done
for n in 10 15 25 35; do
  "${base[@]}" --seed 80 --queue-only --n-action-steps "$n" --output "$out/queue-$n.json"
done
for pair in '15 0.05' '15 0.1' '25 0.05' '25 0.1' '50 0.05' '50 0.1' '50 0.01'; do
  read -r w c <<< "$pair"
  "${base[@]}" --seed 80 --te-only --ensemble-direction newest --ensemble-window "$w" \
    --ensemble-coeff "$c" --output "$out/te-$w-$c.json"
done
# 冻结入围配置后才跑；同一份报告包含两种方式的逐种子结果。
for seed in 50 100; do
  "${base[@]}" --seed "$seed" --n-action-steps 35 --ensemble-direction newest \
    --ensemble-window 25 --ensemble-coeff 0.05 --output "$out/finalists-$seed.json"
done
```

历史 v6 须使用当时的代码 `dcc0c95`、[旧数据快照](https://huggingface.co/datasets/dream0906/pick_and_place/tree/39188a40e11315ba8843550050dc4e02ea51c0a4)和 v6 权重，不能用当前专家或当前融合默认值替代。[原版实验记录](https://github.com/Meng-p7/mujoco-multiarm/blob/c60c20993acab81379fd7057063a30b2109b53af/docs/EXPERIMENTS.md)保留了 v1–v6 训练经过、v6 评测与录像命令和完整诊断过程。

</details>
