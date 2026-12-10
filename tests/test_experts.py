from mujoco_multiarm.envs import BaseManipulationEnv, PegInHoleTask, PickPlaceTask
from mujoco_multiarm.experts import HandoffExpert, PegInsertExpert, PickPlaceExpert
from mujoco_multiarm.robots import load_robot_spec
from mujoco_multiarm.runners import make_env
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


def test_piper_pick_place_expert_completes_episode() -> None:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(load_robot_spec("piper"))
    env = BaseManipulationEnv(
        builder,
        PickPlaceTask(
            builder,
            object_pos=(0.4, 0.0, 0.04),
            target_pos=(0.5, -0.15, 0.02),
            object_size=(0.02, 0.02, 0.02),
        ),
        frame_skip=10,
        action_scale=0.05,
        max_steps=300,
        settle_steps=500,
    )
    try:
        env.reset(seed=0)
        expert = PickPlaceExpert(env)
        for step in range(env.max_steps):
            _, _, terminated, truncated, info = env.step(expert.predict(step))
            if terminated or truncated:
                break
        assert info["success"], info
        assert info["lifted_while_grasped"]
        assert step + 1 <= 180
    finally:
        env.close()


def test_heterogeneous_handoff_expert_completes_episode() -> None:
    env = make_env(["yam", "piper"], "handoff", max_steps=500)
    try:
        env.reset(seed=0)
        expert = HandoffExpert(env)
        for step in range(env.max_steps):
            _, _, terminated, truncated, info = env.step(expert.predict(step))
            if terminated or truncated:
                break
        assert info["success"], info
        assert set(info["grasped_robots"]) == {"i2rt_yam", "piper"}
        assert set(info["lifted_robots"]) == {"i2rt_yam", "piper"}
        assert info["handoff_reached"]
        assert step + 1 <= 400
    finally:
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
