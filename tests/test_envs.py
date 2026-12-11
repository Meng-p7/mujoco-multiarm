from __future__ import annotations

import inspect

import mujoco
import numpy as np
import pytest

from mujoco_multiarm.envs import (
    BaseManipulationEnv,
    HandoffTask,
    PegInHoleTask,
    PickPlaceTask,
)
from mujoco_multiarm.envs.tasks import ManipulationTask, TaskResult
from mujoco_multiarm.robots import load_robot_spec
from mujoco_multiarm.scenes import SceneBuilder


class StrictSignatureTask(ManipulationTask):
    def cache_ids(self, model, data) -> None:
        self.model = model
        self.data = data

    def reset(self, np_random: np.random.Generator) -> None:
        pass

    def update(
        self,
        *,
        contact: bool,
        step_count: int,
        robots=None,
        contact_count: int | None = None,
    ) -> TaskResult:
        self.last_update = {
            "contact": contact,
            "step_count": step_count,
            "robots": robots,
            "contact_count": contact_count,
        }
        return TaskResult(reward=0.0, terminated=False)

    def observation(self) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    @property
    def observation_dim(self) -> int:
        return 0

    @property
    def object_geom_ids(self) -> set[int]:
        return set()


def make_yam_env(*, frame_skip: int = 2, **kwargs) -> BaseManipulationEnv:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(load_robot_spec("i2rt_yam"))
    builder.add_camera()
    task = PegInHoleTask(builder)
    return BaseManipulationEnv(
        builder, task, frame_skip=frame_skip, max_steps=10, **kwargs
    )


def make_franka_env(**kwargs) -> BaseManipulationEnv:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(load_robot_spec("franka_panda"))
    task = PickPlaceTask(builder)
    return BaseManipulationEnv(
        builder,
        task,
        frame_skip=2,
        max_steps=10,
        settle_steps=20,
        **kwargs,
    )


def test_metadata_is_isolated_between_instances() -> None:
    first = make_yam_env(frame_skip=1)
    second = make_yam_env(frame_skip=5)
    try:
        first_expected = round(1.0 / (first.model.opt.timestep * first.frame_skip))
        second_expected = round(1.0 / (second.model.opt.timestep * second.frame_skip))
        assert first.metadata is not second.metadata
        assert first.metadata is not BaseManipulationEnv.metadata
        assert second.metadata is not BaseManipulationEnv.metadata
        assert first.metadata["render_fps"] == first_expected
        assert second.metadata["render_fps"] == second_expected
        assert first.metadata["render_fps"] != second.metadata["render_fps"]
    finally:
        first.close()
        second.close()


def test_task_update_signatures_match_base() -> None:
    for task_type in (StrictSignatureTask, PegInHoleTask, PickPlaceTask, HandoffTask):
        assert inspect.signature(task_type.update) == inspect.signature(
            ManipulationTask.update
        )


def test_env_step_accepts_strict_task_update_signature() -> None:
    builder = SceneBuilder()
    builder.add_robot(load_robot_spec("i2rt_yam"))
    task = StrictSignatureTask()
    env = BaseManipulationEnv(builder, task, frame_skip=1, max_steps=2)
    try:
        env.reset(seed=0)
        _, reward, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        assert reward == 0.0
        assert not terminated and not truncated
        assert info["step"] == 1
        assert task.last_update["contact"] is False
        assert task.last_update["step_count"] == 1
        assert task.last_update["robots"] is env.robots
        assert task.last_update["contact_count"] == env._task_contact_count()
    finally:
        env.close()


def test_yam_env_reset_step_and_observation_schema() -> None:
    env = make_yam_env()
    observation, _ = env.reset(seed=0)
    assert observation.shape == env.observation_space.shape == (33,)
    assert len(env.observation_names()) == env.observation_dim
    assert np.all(np.isfinite(observation))

    next_observation, reward, terminated, truncated, info = env.step(
        np.zeros(env.action_space.shape, dtype=np.float32)
    )
    assert next_observation.shape == observation.shape
    assert isinstance(reward, float)
    assert not terminated and not truncated
    assert info["step"] == 1
    assert "tip_to_socket_dist" in info
    assert env.contact_forces().ndim == 2
    assert env.contact_forces().shape[1] == 6
    env.close()


def test_dropped_peg_terminates() -> None:
    env = make_yam_env()
    env.reset(seed=0)
    qadr = env.model.jnt_qposadr[env.task.peg_joint_id]
    env.data.qpos[qadr + 2] = -0.1
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, _, info = env.step(
        np.zeros(env.action_space.shape, dtype=np.float32)
    )
    assert terminated
    assert info["dropped"]
    assert not info["success"]
    env.close()


def test_franka_pick_place_env_runs() -> None:
    env = make_franka_env()
    observation, _ = env.reset(seed=1)
    assert observation.shape == env.observation_space.shape == (33,)
    result = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert np.all(np.isfinite(result[0]))
    assert result[4]["step"] == 1
    assert "object_target_xy_distance" in result[4]
    env.close()


def test_multiarm_env_splits_actions() -> None:
    builder = SceneBuilder()
    builder.add_robot(
        load_robot_spec("i2rt_yam"),
        name="left",
        base_pose=[0, 0.4, 0, 1, 0, 0, 0],
    )
    builder.add_robot(
        load_robot_spec("piper"),
        name="right",
        base_pose=[0, -0.4, 0, 1, 0, 0, 0],
    )
    task = PegInHoleTask(builder)
    env = BaseManipulationEnv(builder, task, frame_skip=1, max_steps=5)
    observation, _ = env.reset(seed=0)
    assert env.action_space.shape == (14,)
    assert observation.shape == env.observation_space.shape == (53,)

    before_left = env.robots["left"].ctrl.copy()
    before_right = env.robots["right"].ctrl.copy()
    env.step(np.ones(env.action_space.shape, dtype=np.float32))
    assert not np.allclose(env.robots["left"].ctrl, before_left)
    assert not np.allclose(env.robots["right"].ctrl, before_right)
    env.close()


def test_pick_place_requires_contact_lift_and_stable_release() -> None:
    env = make_franka_env()
    try:
        env.reset(seed=0)
        task = env.task
        robot = env.robots["franka_panda"]
        task.begin_episode()
        qadr = int(env.model.jnt_qposadr[task.object_joint_id])
        target = env.data.xpos[task.target_body_id].copy()

        env.data.qpos[qadr : qadr + 3] = target + [0.0, 0.0, 0.12]
        robot.set_gripper(1.0)
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        env.data.qpos[qadr : qadr + 3] = target
        for _ in range(task.release_grace_steps + 2):
            result = task.update(contact=False, step_count=1, robots=env.robots)
        assert not result.terminated
        assert not result.info["ever_contact"]

        mujoco.mj_forward(env.model, env.data)
        task.begin_episode()
        robot.set_gripper(-1.0)
        robot.data.qpos[robot.gripper_qpos_adr] = robot.spec.gripper.close_position
        env.data.qpos[qadr : qadr + 3] = target + [0.0, 0.0, 0.15]
        env.data.qvel[env.model.jnt_dofadr[task.object_joint_id] :][:6] = 0.0
        mujoco.mj_forward(env.model, env.data)
        grasped = task.update(contact=True, step_count=2, robots=env.robots)
        assert grasped.info["lifted_while_grasped"]
        env.data.qpos[qadr : qadr + 3] = target
        env.data.qvel[env.model.jnt_dofadr[task.object_joint_id] :][:6] = 0.0
        mujoco.mj_forward(env.model, env.data)
        robot.set_gripper(1.0)
        robot.data.qpos[robot.gripper_qpos_adr] = robot.spec.gripper.open_position
        mujoco.mj_forward(env.model, env.data)
        for step in range(task.release_grace_steps + 2):
            result = task.update(contact=False, step_count=step + 3, robots=env.robots)
        assert result.terminated and result.info["success"]
    finally:
        env.close()


def test_headless_rgb_rendering() -> None:
    env = make_yam_env(
        render_mode="rgb_array",
        camera_name="overhead_cam",
        render_size=(48, 64),
    )
    env.reset(seed=0)
    image = env.render()
    assert image.shape == (48, 64, 3)
    assert image.dtype == np.uint8
    assert np.all(np.isfinite(image))
    env.close()


@pytest.mark.parametrize("robot", ["i2rt_yam", "piper", "franka_panda"])
@pytest.mark.parametrize("task_type", ["peg", "pick"])
def test_all_robot_task_combinations_run(robot: str, task_type: str) -> None:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(load_robot_spec(robot))
    task = PegInHoleTask(builder) if task_type == "peg" else PickPlaceTask(builder)
    env = BaseManipulationEnv(
        builder,
        task,
        frame_skip=1,
        max_steps=2,
        settle_steps=2 if task_type == "pick" else 0,
    )
    observation, _ = env.reset(seed=0)
    result = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert observation.shape == env.observation_space.shape
    assert np.all(np.isfinite(result[0]))
    assert result[4]["step"] == 1
    env.close()


def test_renderers_are_cached_per_dimensions() -> None:
    env = make_yam_env()
    try:
        env.reset(seed=0)
        env.render_camera("overhead_cam", 32, 48)
        renderer = env._renderers[(32, 48)]
        env.render_camera("overhead_cam", 32, 48)
        assert env._renderers[(32, 48)] is renderer

        env.render_camera("overhead_cam", 40, 60)
        assert set(env._renderers) == {(32, 48), (40, 60)}
        assert env._renderers[(32, 48)] is renderer
    finally:
        env.close()
