#!/usr/bin/env python3
"""Run a scripted expert for one or more episodes."""

from __future__ import annotations

import argparse
from contextlib import nullcontext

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
    parser.add_argument("--output", help="optional HDF5 episode file")
    parser.add_argument("--success-only", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    env = env_from_args(args)
    writer_context = (
        HDF5Writer(
            args.output,
            observation_names=env.observation_names(),
            action_names=env.action_names(),
            metadata={"robot": args.robot, "task": args.task},
        )
        if args.output
        else nullcontext(None)
    )
    try:
        with writer_context as writer:
            for episode in range(args.episodes):
                policy = ExpertPolicy(expert_from_env(env))
                record = run_episode(
                    env,
                    policy,
                    seed=args.seed + episode,
                    metadata={"episode": episode},
                )
                print(
                    f"episode {episode}: {record.outcome}, "
                    f"steps={record.steps}, reward={sum(record.rewards):.3f}"
                )
                if writer is not None and (record.success or not args.success_only):
                    writer.add_record(record)
                viewer = getattr(env, "_viewer", None)
                if env.render_mode == "human" and viewer is not None:
                    if not viewer.is_running():
                        break
    finally:
        env.close()


if __name__ == "__main__":
    main()
