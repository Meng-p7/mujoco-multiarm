#!/usr/bin/env python3
"""Render real simulation episodes as README GIF assets."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from mujoco_multiarm.experts import HandoffExpert, PickPlaceExpert
from mujoco_multiarm.runners import make_env
from mujoco_multiarm.runners.act import ACTPolicy
from mujoco_multiarm.runners.episode import run_episode


def _write_ppm(path: Path, image: np.ndarray) -> None:
    image = np.asarray(image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB image")
    height, width, _ = image.shape
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode("ascii") + image.tobytes())


def _encode_gif(
    frame_patterns: list[Path], output: Path, *, fps: int, composite: bool = False
) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode GIF assets")
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    for pattern in frame_patterns:
        command.extend(["-framerate", str(fps), "-i", str(pattern)])
    if composite:
        if len(frame_patterns) != 2:
            raise ValueError("composite rendering requires exactly two cameras")
        video_filter = (
            "[0:v]scale=480:360:flags=lanczos[left];"
            "[1:v]scale=480:360:flags=lanczos[right];"
            "[left][right]hstack=inputs=2,split[s0][s1];"
            "[s0]palettegen=max_colors=128:stats_mode=diff[palette];"
            "[s1][palette]paletteuse=dither=bayer:bayer_scale=3"
        )
    else:
        video_filter = (
            "scale=640:480:flags=lanczos,split[s0][s1];"
            "[s0]palettegen=max_colors=128:stats_mode=diff[palette];"
            "[s1][palette]paletteuse=dither=bayer:bayer_scale=3"
        )
    command.extend(["-filter_complex", video_filter, "-loop", "0", str(output)])
    subprocess.run(command, check=True)


def _render_handoff(output_dir: Path, stride: int, fps: int) -> None:
    env = make_env(["yam", "piper"], "handoff", max_steps=500)
    captured = 0
    last_step = -1
    try:
        env.reset(seed=0)
        expert = HandoffExpert(env)
        with tempfile.TemporaryDirectory(prefix="handoff_frames_") as temporary:
            frame_dir = Path(temporary)
            for step in range(env.max_steps):
                if step % stride == 0:
                    _write_ppm(
                        frame_dir / f"frame_{captured:04d}.ppm",
                        env.render_camera("overhead_cam", 480, 640),
                    )
                    captured += 1
                    last_step = step
                _, _, terminated, truncated, info = env.step(expert.predict(step))
                if terminated or truncated:
                    break
            if last_step != step:
                _write_ppm(
                    frame_dir / f"frame_{captured:04d}.ppm",
                    env.render_camera("overhead_cam", 480, 640),
                )
                captured += 1
            if not info.get("success"):
                raise RuntimeError(f"handoff episode did not succeed: {info}")
            output = output_dir / "handoff.gif"
            _encode_gif([frame_dir / "frame_%04d.ppm"], output, fps=fps)
            print(f"handoff: {step + 1} steps, {captured} frames -> {output}")
    finally:
        env.close()


def _render_piper(output_dir: Path, stride: int, fps: int) -> None:
    env = make_env("piper", "pick_place", max_steps=300)
    captured = 0
    last_step = -1
    try:
        env.reset(seed=0)
        expert = PickPlaceExpert(env)
        with tempfile.TemporaryDirectory(prefix="piper_frames_") as temporary:
            root = Path(temporary)
            overhead_dir = root / "overhead"
            wrist_dir = root / "wrist"
            overhead_dir.mkdir()
            wrist_dir.mkdir()
            for step in range(env.max_steps):
                if step % stride == 0:
                    _write_ppm(
                        overhead_dir / f"frame_{captured:04d}.ppm",
                        env.render_camera("overhead_cam", 360, 480),
                    )
                    _write_ppm(
                        wrist_dir / f"frame_{captured:04d}.ppm",
                        env.render_camera("piper_wrist_cam", 360, 480),
                    )
                    captured += 1
                    last_step = step
                _, _, terminated, truncated, info = env.step(expert.predict(step))
                if terminated or truncated:
                    break
            if last_step != step:
                _write_ppm(
                    overhead_dir / f"frame_{captured:04d}.ppm",
                    env.render_camera("overhead_cam", 360, 480),
                )
                _write_ppm(
                    wrist_dir / f"frame_{captured:04d}.ppm",
                    env.render_camera("piper_wrist_cam", 360, 480),
                )
                captured += 1
            if not info.get("success"):
                raise RuntimeError(f"Piper episode did not succeed: {info}")
            output = output_dir / "piper-pick-place.gif"
            _encode_gif(
                [
                    overhead_dir / "frame_%04d.ppm",
                    wrist_dir / "frame_%04d.ppm",
                ],
                output,
                fps=fps,
                composite=True,
            )
            print(f"piper: {step + 1} steps, {captured} frames -> {output}")
    finally:
        env.close()


def _render_act(
    output_dir: Path,
    checkpoint: Path,
    *,
    stride: int,
    fps: int,
    seed: int,
    open_loop: bool,
    allow_failure: bool,
) -> None:
    env = make_env(
        "piper",
        "pick_place",
        max_steps=500,
        randomize_objects=True,
        observation_mode="vision",
        image_size=(240, 320),
    )
    try:
        policy = ACTPolicy(
            checkpoint,
            device="cpu",
            temporal_ensemble=not open_loop,
        )
        record = run_episode(env, policy, seed=seed)
        if not record.success and not allow_failure:
            raise RuntimeError(f"ACT episode did not succeed: {record.final_info}")
        filename = "piper-act.gif" if record.success else "piper-act-failure.gif"
        with tempfile.TemporaryDirectory(prefix="piper_act_frames_") as temporary:
            root = Path(temporary)
            overhead_dir = root / "overhead"
            wrist_dir = root / "wrist"
            overhead_dir.mkdir()
            wrist_dir.mkdir()
            indices = list(range(0, len(record.actions) + 1, stride))
            if indices[-1] != len(record.actions):
                indices.append(len(record.actions))
            for captured, index in enumerate(indices):
                _write_ppm(
                    overhead_dir / f"frame_{captured:04d}.ppm",
                    record.images["overhead_cam"][index],
                )
                _write_ppm(
                    wrist_dir / f"frame_{captured:04d}.ppm",
                    record.images["piper_wrist_cam"][index],
                )
            output = output_dir / filename
            _encode_gif(
                [
                    overhead_dir / "frame_%04d.ppm",
                    wrist_dir / "frame_%04d.ppm",
                ],
                output,
                fps=fps,
                composite=True,
            )
            print(
                f"act: seed={seed}, {record.outcome}, reason={record.failure_reason}, "
                f"{record.steps} steps, {len(indices)} frames -> {output}"
            )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--only", choices=["handoff", "piper", "act", "all"], default="all"
    )
    parser.add_argument("--act-checkpoint", type=Path)
    parser.add_argument("--act-seed", type=int, default=0)
    parser.add_argument("--act-open-loop", action="store_true")
    parser.add_argument(
        "--act-allow-failure",
        action="store_true",
        help="save a failed ACT rollout as piper-act-failure.gif",
    )
    args = parser.parse_args()
    if args.stride <= 0 or args.fps <= 0:
        parser.error("--stride and --fps must be positive")
    if args.only == "act" and args.act_checkpoint is None:
        parser.error("--only act requires --act-checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.only in {"handoff", "all"}:
        _render_handoff(args.output_dir, args.stride, args.fps)
    if args.only in {"piper", "all"}:
        _render_piper(args.output_dir, args.stride, args.fps)
    if args.only == "act":
        _render_act(
            args.output_dir,
            args.act_checkpoint,
            stride=args.stride,
            fps=args.fps,
            seed=args.act_seed,
            open_loop=args.act_open_loop,
            allow_failure=args.act_allow_failure,
        )


if __name__ == "__main__":
    main()
