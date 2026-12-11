from dataclasses import replace

import mujoco
import numpy as np
import pytest

from mujoco_multiarm.controllers import RobotActionAdapter
from mujoco_multiarm.robots import load_robot_spec
from mujoco_multiarm.scenes import SceneBuilder


@pytest.mark.parametrize(
    ("name", "dof"),
    [("i2rt_yam", 6), ("piper", 6), ("franka_panda", 7)],
)
def test_robot_spec_compiles_and_exposes_runtime(name: str, dof: int) -> None:
    spec = load_robot_spec(name)
    builder = SceneBuilder(add_ground=False)
    builder.add_light()
    builder.add_robot(spec)
    model, data, robots = builder.compile()
    robot = robots[name]

    assert robot.action_dim == dof + 1
    assert len(robot.joint_ids) == dof
    assert np.all(robot.joint_ids >= 0)
    assert np.all(robot.actuator_ids >= 0)
    assert robot.gripper_actuator_id >= 0
    assert robot.tcp_id >= 0

    robot.set_home()
    mujoco.mj_forward(model, data)
    assert np.all(robot.qpos >= robot.joint_limits[:, 0] - 1e-8)
    assert np.all(robot.qpos <= robot.joint_limits[:, 1] + 1e-8)
    assert np.isclose(robot.gripper_opening, 1.0)
    assert np.all(np.isfinite(robot.tcp_pose()[0]))


def test_yam_physics_override_and_menagerie_source() -> None:
    local = load_robot_spec("i2rt_yam")
    builder = SceneBuilder(add_ground=False)
    builder.add_robot(local)
    model, _, robots = builder.compile()
    robot = robots[local.name]
    assert model.actuator_gainprm[robot.gripper_actuator_id, 0] == 800.0
    assert model.actuator_biasprm[robot.gripper_actuator_id, 1] == -800.0

    menagerie = load_robot_spec("i2rt_yam_menagerie")
    assert menagerie.source.kind == "menagerie"
    builder = SceneBuilder(add_ground=False)
    builder.add_robot(menagerie)
    model, _, robots = builder.compile()
    assert robots[menagerie.name].action_dim == 7
    assert model.nu == 7


def test_two_instances_have_disjoint_namespaces() -> None:
    spec = load_robot_spec("i2rt_yam")
    builder = SceneBuilder()
    builder.add_robot(spec, name="left", base_pose=[0, 0.4, 0, 1, 0, 0, 0])
    builder.add_robot(spec, name="right", base_pose=[0, -0.4, 0, 1, 0, 0, 0])
    model, data, robots = builder.compile()

    assert set(robots) == {"left", "right"}
    assert not set(robots["left"].joint_ids) & set(robots["right"].joint_ids)
    assert not set(robots["left"].actuator_ids) & set(robots["right"].actuator_ids)
    for robot in robots.values():
        robot.set_home()
    mujoco.mj_forward(model, data)
    assert np.isclose(robots["left"].tcp_pose()[0][1], 0.4)
    assert np.isclose(robots["right"].tcp_pose()[0][1], -0.4)


def test_model_licenses_are_preserved() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "assets" / "licenses"
    assert (root / "I2RT_YAM_LICENSE").is_file()
    assert (root / "PIPER_MODEL_LICENSE").is_file()
    assert (root / "FRANKA_PANDA_LICENSE").is_file()


def test_unlimited_joint_uses_infinite_limits() -> None:
    spec = load_robot_spec("piper")
    builder = SceneBuilder(add_ground=False)
    builder.add_robot(spec)
    model, _, robots = builder.compile()
    robot = robots[spec.name]
    joint_id = int(robot.joint_ids[0])
    model.jnt_limited[joint_id] = 0
    model.jnt_range[joint_id] = [0.0, 0.0]

    limits = robot.joint_limits[0]
    assert np.isneginf(limits[0])
    assert np.isposinf(limits[1])
    assert np.allclose(
        robot.effective_joint_limits[0],
        model.actuator_ctrlrange[robot.actuator_ids[0]],
    )


def test_action_adapter_clips_to_physical_joint_limits() -> None:
    spec = load_robot_spec("franka_panda")
    builder = SceneBuilder()
    builder.add_robot(spec)
    model, data, robots = builder.compile()
    robot = robots[spec.name]
    robot.set_home()
    adapter = RobotActionAdapter(robot, action_scale=10.0)
    joint_index = spec.joints.index("joint2")
    actuator_id = int(robot.actuator_ids[joint_index])
    model.actuator_ctrlrange[actuator_id] = [-2.8973, 2.8973]
    low, high = robot.joint_limits[joint_index]

    for direction, expected in ((1.0, high), (-1.0, low)):
        action = np.zeros(robot.action_dim)
        action[joint_index] = direction
        for _ in range(3):
            adapter.apply(action)
            assert low <= data.ctrl[actuator_id] <= high
        assert np.isclose(data.ctrl[actuator_id], expected)


def test_non_overlapping_actuator_and_joint_limits_are_rejected() -> None:
    spec = load_robot_spec("piper")
    builder = SceneBuilder()
    builder.add_robot(spec)
    model, _, robots = builder.compile()
    robot = robots[spec.name]
    actuator_id = int(robot.actuator_ids[0])
    model.actuator_ctrlrange[actuator_id] = [5.0, 6.0]

    with pytest.raises(ValueError, match="limits do not overlap"):
        robot.effective_joint_limits


@pytest.mark.parametrize(
    ("joints", "message"),
    [
        ((), "non-empty"),
        (("gripper_joint", "gripper_joint"), "unique"),
        (("missing_joint",), "invalid joint ID"),
    ],
)
def test_gripper_joint_ids_are_validated(joints, message: str) -> None:
    spec = load_robot_spec("piper")
    spec = replace(spec, gripper=replace(spec.gripper, joints=joints))
    builder = SceneBuilder(add_ground=False)
    builder.add_robot(spec)

    with pytest.raises(ValueError, match=message):
        builder.compile()


def test_gripper_joint_id_above_model_range_is_rejected(monkeypatch) -> None:
    spec = load_robot_spec("piper")
    spec = replace(
        spec,
        gripper=replace(spec.gripper, joints=("gripper_joint", "bad_joint")),
    )
    builder = SceneBuilder(add_ground=False)
    builder.add_robot(spec)
    original = mujoco.mj_name2id

    def name_to_id(model, obj_type, name):
        if name == "piper_bad_joint":
            return 1_000_000
        return original(model, obj_type, name)

    monkeypatch.setattr(mujoco, "mj_name2id", name_to_id)
    with pytest.raises(ValueError, match="invalid joint ID"):
        builder.compile()
