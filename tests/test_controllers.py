import numpy as np

from mujoco_multiarm.controllers import (
    DampedLeastSquaresIK,
    GripperController,
    JointPositionController,
)
from mujoco_multiarm.robots import load_robot_spec
from mujoco_multiarm.scenes import SceneBuilder


def make_robot(name: str):
    builder = SceneBuilder()
    builder.add_robot(load_robot_spec(name))
    model, data, robots = builder.compile()
    return robots[name], model, data


def test_joint_controller_clips_to_actuator_range() -> None:
    robot, _, _ = make_robot("i2rt_yam")
    robot.set_home()
    controller = JointPositionController(robot, action_scale=10.0)
    target = controller.apply(np.ones(6))
    assert np.allclose(target, robot.model.actuator_ctrlrange[robot.actuator_ids, 1])
    assert np.all(np.isfinite(target))


def test_franka_joint_controller_clips_to_joint_limit() -> None:
    robot, model, data = make_robot("franka_panda")
    robot.set_home()
    controller = JointPositionController(robot, action_scale=10.0)
    joint_index = robot.spec.joints.index("joint2")
    actuator_id = int(robot.actuator_ids[joint_index])
    low, high = robot.joint_limits[joint_index]
    assert np.allclose([low, high], [-1.7628, 1.7628])
    # Some model sources retain the wider mechanical actuator range.
    model.actuator_ctrlrange[actuator_id] = [-2.8973, 2.8973]
    assert model.actuator_ctrlrange[actuator_id, 1] > high
    assert model.actuator_ctrlrange[actuator_id, 0] < low

    for direction, expected in ((1.0, high), (-1.0, low)):
        delta = np.zeros(len(robot.actuator_ids))
        delta[joint_index] = direction
        for _ in range(3):
            controller.apply(delta)
            assert low <= data.ctrl[actuator_id] <= high
        assert np.isclose(data.ctrl[actuator_id], expected)
        assert abs(data.ctrl[actuator_id]) < 2.8973


def test_gripper_controller_supports_delta_and_absolute_modes() -> None:
    yam, _, _ = make_robot("i2rt_yam")
    yam.set_home()
    before = yam.data.ctrl[yam.gripper_actuator_id]
    value = GripperController(yam, action_scale=0.05).apply(1.0)
    assert np.isclose(
        value,
        min(before + 0.05, yam.model.actuator_ctrlrange[yam.gripper_actuator_id, 1]),
    )

    franka, _, _ = make_robot("franka_panda")
    franka.set_home()
    controller = GripperController(franka)
    assert np.isclose(controller.apply(-1.0), 80.0)
    assert np.isclose(controller.apply(1.0), 255.0)


def test_dls_ik_is_finite_and_reduces_nearby_pose_error() -> None:
    robot, model, data = make_robot("i2rt_yam")
    robot.set_home()
    import mujoco

    mujoco.mj_forward(model, data)
    position, rotation, _ = robot.tcp_pose()
    target = position + np.array([0.005, 0.0, 0.005])
    ik = DampedLeastSquaresIK(robot, damping=0.05, posture_gain=0.02)
    before = ik.pose_residual(target, rotation)[0]
    dq = ik.solve(target, rotation, q_reference=robot.qpos)
    assert dq.shape == (6,)
    assert np.all(np.isfinite(dq))

    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qpos[robot.qpos_adr] = np.clip(robot.qpos + dq, *robot.joint_limits.T)
    mujoco.mj_forward(model, scratch)
    after = ik.pose_residual(target, rotation, data=scratch)[0]
    assert after < before
