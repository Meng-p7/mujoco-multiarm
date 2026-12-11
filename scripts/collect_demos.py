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
    parser.add_argument(
        "--successes",
        type=int,
        help="stop after collecting this many successful episodes",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        help="maximum attempts in --successes mode (default: 10x successes)",
    )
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
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.successes is not None and args.successes <= 0:
        parser.error("--successes must be positive")
    if args.max_attempts is not None and args.successes is None:
        parser.error("--max-attempts requires --successes")
    if args.max_attempts is not None and args.max_attempts <= 0:
        parser.error("--max-attempts must be positive")
    if args.successes is not None:
        max_attempts = args.max_attempts or 10 * args.successes
        if max_attempts < args.successes:
            parser.error("--max-attempts must be at least --successes")
        attempts = max_attempts
    else:
        attempts = args.episodes

    env = env_from_args(args)
    cameras = args.camera or (env.camera_names() if args.record_images else None)
    kept = 0
    successes = 0
    attempted = 0
    try:
        control_dt = float(env.model.opt.timestep * env.frame_skip)
        with HDF5Writer(
            args.output,
            observation_names=env.observation_names(),
            action_names=env.action_names(),
            metadata={
                "robot": args.robot,
                "task": args.task,
                "policy": "expert",
                "randomize_objects": args.randomize_objects,
                "observation_mode": args.observation_mode,
                "control_dt": control_dt,
                "control_fps": 1.0 / control_dt,
                "target_successes": args.successes,
                "max_attempts": attempts if args.successes is not None else None,
            },
        ) as writer:
            for episode in range(attempts):
                attempted = episode + 1
                record = run_episode(
                    env,
                    ExpertPolicy(expert_from_env(env)),
                    seed=args.seed + episode,
                    metadata={"episode": episode},
                    cameras=cameras,
                    image_size=(args.image_height, args.image_width),
                )
                print(f"episode {episode}: {record.outcome}, steps={record.steps}")
                if record.success:
                    successes += 1
                if record.success or args.keep_failures:
                    writer.add_record(record)
                    kept += 1
                if args.successes is not None and successes >= args.successes:
                    break
    finally:
        env.close()
    print(f"wrote {kept} episodes from {attempted} attempts to {args.output}")
    if args.successes is not None and successes < args.successes:
        raise SystemExit(
            f"target not reached: collected {successes}/{args.successes} successes "
            f"in {attempted} attempts"
        )


if __name__ == "__main__":
    main()
