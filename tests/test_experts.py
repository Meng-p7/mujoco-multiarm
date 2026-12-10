from mujoco_multiarm.envs import BaseManipulationEnv, PegInHoleTask, PickPlaceTask
from mujoco_multiarm.experts import PegInsertExpert, PickPlaceExpert
from mujoco_multiarm.robots import load_robot_spec
from mujoco_multiarm.scenes import SceneBuilder


def test_yam_peg_expert_completes_episode() -> None:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(load_robot_spec("i2rt_yam"))
    env = BaseManipulationEnv(
        builder,
        PegInHoleTask(builder),
        frame_skip=10,
        action_scale=0.05,
        max_steps=250,
    )
    env.reset(seed=0)
    expert = PegInsertExpert(env)
    for step in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(expert.predict(step))
        if terminated or truncated:
            break
    assert info["success"]
    assert step + 1 <= 180
    env.close()


def test_franka_pick_place_expert_completes_episode() -> None:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(load_robot_spec("franka_panda"))
    env = BaseManipulationEnv(
        builder,
        PickPlaceTask(builder),
        frame_skip=10,
        action_scale=0.05,
        max_steps=500,
        settle_steps=500,
    )
    env.reset(seed=0)
    expert = PickPlaceExpert(env)
    for step in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(expert.predict(step))
        if terminated or truncated:
            break
    assert info["success"]
    assert info["ever_lifted"]
    assert step + 1 <= 220
    env.close()
