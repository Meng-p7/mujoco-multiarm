# Agent 速查（从仓库根目录运行）

- 日常测试：`pixi run test`；代码检查：`pixi run lint`。都用默认环境。
- 仅 LeRobot 数据导出和 ACT 推理使用 `pixi run -e lerobot`；严禁在该环境跑全量 `pytest`（Torch/Triton 可触发 SIGSEGV）。

```bash
# 不开窗口，采集一条双相机演示（使用新的输出路径）
MUJOCO_GL=egl pixi run python scripts/collect_demos.py --robot piper --task pick_place --randomize-objects --observation-mode vision --output data/piper_demo.hdf5
# 导出 LeRobot 数据集（仅本地）
pixi run -e lerobot python scripts/export_lerobot.py data/piper_demo.hdf5 --repo-id local/piper-demo --root data/lerobot/piper-demo
# ACT 闭环评测：同一种子分别跑动作队列和时间融合，需要完整权重目录
MUJOCO_GL=egl pixi run -e lerobot python scripts/compare_act.py --robot piper --task pick_place --randomize-objects --observation-mode vision --checkpoint checkpoints/mujoco_multiarm_act/pretrained_model --output outputs/act_compare.json
# 渲染专家演示 GIF（需要 ffmpeg；不覆盖文档配图）
MUJOCO_GL=egl pixi run python scripts/render_demo_assets.py --output-dir outputs/gifs
```

- 不把 `checkpoints/` 和本地大数据集提交到 Git。
- 实验结果统一更新到 `docs/EXPERIMENTS.md`；逐种子评测数据放 `docs/benchmarks/`。
