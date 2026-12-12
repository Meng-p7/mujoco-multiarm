import mujoco
import numpy as np
import pytest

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


def test_piper_close_duration_depends_on_grasp() -> None:
    env = make_env("piper", "pick_place", randomize_objects=True)
    durations = []
    try:
        for seed in (0, 5):
            env.reset(seed=seed)
            expert = PickPlaceExpert(env)
            expert.reset()
            close_steps = 0
            for step in range(env.max_steps):
                close_steps += expert.PHASE_NAMES[expert._phase] == "close"
                _, _, terminated, truncated, info = env.step(expert.predict(step))
                if terminated or truncated:
                    break
            assert info["success"]
            assert 1 < close_steps < 25
            durations.append(close_steps)
        assert durations[0] != durations[1]
    finally:
        env.close()


def test_heterogeneous_handoff_expert_completes_episode() -> None:
    env = make_env(["yam", "piper"], "handoff", max_steps=500)
    original_step = mujoco.mj_step
    cross_contacts = []
    control_step = -1

    def checked_step(model, data):
        original_step(model, data)
        for contact in data.contact[: data.ncon]:
            first_body = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(model.geom_bodyid[contact.geom1]),
                )
                or ""
            )
            second_body = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(model.geom_bodyid[contact.geom2]),
                )
                or ""
            )
            yam_piper = (
                first_body.startswith("i2rt_yam_") and second_body.startswith("piper_")
            ) or (
                first_body.startswith("piper_") and second_body.startswith("i2rt_yam_")
            )
            if yam_piper:
                cross_contacts.append(
                    (control_step, first_body, second_body, float(contact.dist))
                )

    try:
        mujoco.mj_step = checked_step
        env.reset(seed=0)
        expert = HandoffExpert(env)
        for step in range(env.max_steps):
            control_step = step
            _, _, terminated, truncated, info = env.step(expert.predict(step))
            if terminated or truncated:
                break
        assert info["success"], info
        assert set(info["grasped_robots"]) == {"i2rt_yam", "piper"}
        assert set(info["lifted_robots"]) == {"i2rt_yam", "piper"}
        assert info["handoff_reached"]
        assert step + 1 <= 400
        assert not cross_contacts, cross_contacts[:5]
    finally:
        mujoco.mj_step = original_step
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


def test_handoff_idle_gripper_commands_follow_command_mode() -> None:
    env = make_env(["yam", "piper"], "handoff")
    try:
        env.reset(seed=0)
        expert = HandoffExpert(env)
        giver, receiver = expert.names

        action = expert.predict(0)
        assert env.robots[receiver].spec.gripper.command_mode == "absolute"
        assert action[env.action_slice(receiver)][-1] == 1.0

        expert._stage = 1
        action = expert.predict(1)
        assert env.robots[giver].spec.gripper.command_mode == "delta"
        assert action[env.action_slice(giver)][-1] == 0.0
    finally:
        env.close()


@pytest.mark.parametrize("phase", [5, 6])
def test_pick_place_keeps_grasp_offset_locked_after_close(phase: int) -> None:
    env = make_env("piper", "pick_place", max_steps=10)
    try:
        env.reset(seed=0)
        expert = PickPlaceExpert(env)
        expert.reset()
        expert._phase = phase
        locked = np.array([0.01, -0.02, 0.03])
        expert._grasp_offset = locked.copy()

        qadr = int(env.model.jnt_qposadr[env.task.object_joint_id])
        env.data.qpos[qadr : qadr + 3] += [0.05, -0.03, 0.02]
        mujoco.mj_forward(env.model, env.data)
        expert.predict(1)

        np.testing.assert_allclose(expert._grasp_offset, locked)
    finally:
        env.close()
