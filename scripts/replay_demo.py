#!/usr/bin/env python3
"""Replay actions from an HDF5 episode file in MuJoCo."""

from __future__ import annotations

import argparse

from mujoco_multiarm.runners.cli import add_common_arguments, env_from_args
from mujoco_multiarm.runners.data import read_episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("input")
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    episodes = read_episodes(args.input)
    if not 0 <= args.episode < len(episodes):
        parser.error(f"episode index must be in [0, {len(episodes)})")
    record = episodes[args.episode]
    env = env_from_args(args)
    try:
        env.reset(seed=args.seed)
        for index, action in enumerate(record.actions):
            env.step(action)
            if args.render:
                env.render()
        print(
            f"replayed episode {args.episode}: {record.outcome}, "
            f"steps={record.steps}, final_info={record.final_info or record.infos[-1]}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
