# README assets

All visuals in this directory come from real runs of this repository.

- `handoff.gif`: YAM + Piper `handoff` expert episode, seed 0, 307 successful steps.
- `piper-pick-place.gif`: Piper `pick_place` expert episode, seed 0, 124 successful steps.
  The left half is the fixed overhead camera and the right half is the wrist camera.
- `piper-act-failure.gif`: ACT v6, seed 50, two-camera temporal ensembling. The learned policy misses the grasp and times out at 500 steps. This is not the expert rollout.
- `console.png`: the real Tk console showing the YAM + Piper handoff environment,
  overhead camera, robot state, and TCP trajectory.

Regenerate the GIFs from the current code with:

```bash
MUJOCO_GL=egl pixi run python scripts/render_demo_assets.py \
  --output-dir docs/assets --stride 2 --fps 25
```

The render script normally refuses failed episodes. To reproduce the explicitly labelled failure asset, run in the `lerobot` environment with `--only act --act-checkpoint checkpoints/mujoco_multiarm_act/pretrained_model --act-seed 50 --act-allow-failure`.
The console screenshot was captured from the running Tk application under Xvfb.
