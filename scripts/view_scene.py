#!/usr/bin/env python3
"""Open an interactive MuJoCo scene viewer."""

from __future__ import annotations

import argparse
import time

import numpy as np

from mujoco_multiarm.runners.cli import add_common_arguments, env_from_args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--random", action="store_true", help="apply random actions")
    parser.set_defaults(render=True)
    args = parser.parse_args()
    env = env_from_args(args)
    try:
        env.reset(seed=args.seed)
        rng = np.random.default_rng(args.seed)
        while True:
            action = (
                rng.uniform(-1.0, 1.0, env.action_space.shape).astype(np.float32)
                if args.random
                else np.zeros(env.action_space.shape, dtype=np.float32)
            )
            _, _, terminated, truncated, _ = env.step(action)
            env.render()
            if terminated or truncated:
                env.reset(seed=args.seed)
            if env._viewer is not None and not env._viewer.is_running():
                break
            time.sleep(1.0 / env.metadata["render_fps"])
    finally:
        env.close()


if __name__ == "__main__":
    main()
