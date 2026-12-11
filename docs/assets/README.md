# README assets

All visuals in this directory come from real runs of this repository.

- `handoff.gif`: YAM + Piper `handoff` expert episode, seed 0, 307 successful steps.
- `piper-pick-place.gif`: Piper `pick_place` expert episode, seed 0, 124 successful steps.
  The left half is the fixed overhead camera and the right half is the wrist camera.
- `console.png`: the real Tk console showing the YAM + Piper handoff environment,
  overhead camera, robot state, and TCP trajectory.

Regenerate the GIFs from the current code with:

```bash
MUJOCO_GL=egl pixi run python scripts/render_demo_assets.py \
  --output-dir docs/assets --stride 2 --fps 25
```

The render script fails if an episode does not reach its real success condition.
The console screenshot was captured from the running Tk application under Xvfb.
