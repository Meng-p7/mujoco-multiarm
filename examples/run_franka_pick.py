"""Run the Franka pick-and-place expert and print the episode summary."""

from mujoco_multiarm.experts import PickPlaceExpert
from mujoco_multiarm.runners import ExpertPolicy, make_env, run_episode


def main() -> None:
    env = make_env("franka", "pick_place", max_steps=500)
    try:
        record = run_episode(env, ExpertPolicy(PickPlaceExpert(env)), seed=0)
        print(f"outcome={record.outcome} steps={record.steps} success={record.success}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
