"""Build and step a heterogeneous YAM + Piper scene."""

import numpy as np

from mujoco_multiarm.runners import make_env


def main() -> None:
    env = make_env(["yam", "piper"], "peg_insert", max_steps=2, frame_skip=1)
    try:
        observation, _ = env.reset(seed=0)
        print("robots:", list(env.robots))
        print("action shape:", env.action_space.shape)
        print("observation shape:", observation.shape)
        result = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        print("step:", result[4]["step"], "reward:", result[1])
    finally:
        env.close()


if __name__ == "__main__":
    main()
