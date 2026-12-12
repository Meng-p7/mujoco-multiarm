# Documentation assets

The project overview uses `handoff.gif` for the YAM–Piper handoff, `piper-pick-place.gif` for the scripted pick-and-place demo (overhead and wrist views), and `console.png` for the Tk console. All three were captured from the simulator.

To regenerate the two expert demo GIFs:

```bash
MUJOCO_GL=egl pixi run python scripts/render_demo_assets.py \
  --output-dir docs/assets --stride 2 --fps 25
```

Experiment-specific recordings, their context, and reproduction commands are indexed in the [experiment log](../EXPERIMENTS.md).
