"""Run the YAM peg-in-hole expert and print the episode summary."""

from mujoco_multiarm.experts import PegInsertExpert
from mujoco_multiarm.runners import ExpertPolicy, make_env, run_episode


def main() -> None:
    env = make_env("yam", "peg_insert", max_steps=250)
    try:
        record = run_episode(env, ExpertPolicy(PegInsertExpert(env)), seed=0)
        print(f"outcome={record.outcome} steps={record.steps} success={record.success}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
