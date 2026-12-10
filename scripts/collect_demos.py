#!/usr/bin/env python3
"""Collect successful scripted demonstrations to HDF5."""

from __future__ import annotations

import argparse

from mujoco_multiarm.runners.cli import (
    add_common_arguments,
    env_from_args,
    expert_from_env,
)
from mujoco_multiarm.runners.data import HDF5Writer
from mujoco_multiarm.runners.episode import run_episode
from mujoco_multiarm.runners.policies import ExpertPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--output", required=True)
    parser.add_argument("--keep-failures", action="store_true")
    parser.add_argument(
        "--record-images",
        action="store_true",
        help="record RGB frames from all fixed and wrist cameras",
    )
    parser.add_argument(
        "--camera",
        action="append",
        help="camera to record; repeat this option (implies --record-images)",
    )
    parser.add_argument("--image-height", type=int, default=240)
    parser.add_argument("--image-width", type=int, default=320)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    env = env_from_args(args)
    cameras = args.camera or (env.camera_names() if args.record_images else None)
    kept = 0
    try:
        with HDF5Writer(
            args.output,
            observation_names=env.observation_names(),
            action_names=env.action_names(),
            metadata={"robot": args.robot, "task": args.task, "policy": "expert"},
        ) as writer:
            for episode in range(args.episodes):
                record = run_episode(
                    env,
                    ExpertPolicy(expert_from_env(env)),
                    seed=args.seed + episode,
                    metadata={
                        "episode": episode,
                        "control_dt": env.model.opt.timestep * env.frame_skip,
                    },
                    cameras=cameras,
                    image_size=(args.image_height, args.image_width),
                )
                print(f"episode {episode}: {record.outcome}, steps={record.steps}")
                if record.success or args.keep_failures:
                    writer.add_record(record)
                    kept += 1
    finally:
        env.close()
    print(f"wrote {kept}/{args.episodes} episodes to {args.output}")


if __name__ == "__main__":
    main()
