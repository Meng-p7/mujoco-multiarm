#!/usr/bin/env python3
"""Run random-policy simulation smoke tests."""

from __future__ import annotations

import argparse
from contextlib import nullcontext

from mujoco_multiarm.runners.cli import add_common_arguments, env_from_args
from mujoco_multiarm.runners.data import HDF5Writer
from mujoco_multiarm.runners.episode import run_episode
from mujoco_multiarm.runners.policies import RandomPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    env = env_from_args(args)
    context = (
        HDF5Writer(
            args.output,
            observation_names=env.observation_names(),
            action_names=env.action_names(),
            metadata={"policy": "random"},
        )
        if args.output
        else nullcontext(None)
    )
    try:
        with context as writer:
            for episode in range(args.episodes):
                record = run_episode(
                    env,
                    RandomPolicy(seed=args.seed + episode),
                    seed=args.seed + episode,
                )
                print(
                    f"episode {episode}: {record.outcome}, steps={record.steps}, "
                    f"reward={sum(record.rewards):.3f}"
                )
                if writer is not None:
                    writer.add_record(record)
    finally:
        env.close()


if __name__ == "__main__":
    main()
