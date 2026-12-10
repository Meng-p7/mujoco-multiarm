"""Damped-least-squares Jacobian inverse kinematics."""

from __future__ import annotations

import mujoco
import numpy as np


def rotation_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Axis-angle world-frame error rotating current onto desired."""

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (desired @ current.T).reshape(-1))
    if quat[0] < 0.0:
        quat = -quat
    w = float(np.clip(quat[0], -1.0, 1.0))
    sin_half = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if sin_half < 1e-6:
        return np.zeros(3)
    return (2.0 * np.arctan2(sin_half, w) / sin_half) * quat[1:]


class DampedLeastSquaresIK:
    """Generic 6-DoF DLS IK for any RobotInstance TCP definition."""

    def __init__(
        self,
        robot,
        *,
        damping: float = 0.05,
        posture_gain: float = 0.0,
        max_dq: float | None = None,
        position_offset: np.ndarray | None = None,
    ) -> None:
        if damping <= 0:
            raise ValueError("damping must be positive")
        self.robot = robot
        self.damping = float(damping)
        self.posture_gain = float(posture_gain)
        self.max_dq = max_dq
        self.position_offset = (
            np.zeros(3)
            if position_offset is None
            else np.asarray(position_offset, dtype=np.float64).copy()
        )

    def _pose_and_jacobian(self, data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        robot = self.robot
        model = robot.model
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        if robot.spec.tcp.frame_type == "site":
            frame_pos = data.site_xpos[robot.tcp_id]
            frame_rot = data.site_xmat[robot.tcp_id].reshape(3, 3)
            mujoco.mj_jacSite(model, data, jacp, jacr, robot.tcp_id)
        else:
            frame_pos = data.xpos[robot.tcp_id]
            frame_rot = data.xmat[robot.tcp_id].reshape(3, 3)
            mujoco.mj_jacBody(model, data, jacp, jacr, robot.tcp_id)
        offset = frame_rot @ (robot._tcp_offset + self.position_offset)
        x, y, z = offset
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        jacp_tcp = jacp - skew @ jacr
        position = frame_pos + offset
        rotation = frame_rot @ robot._tcp_offset_rot
        jacobian = np.vstack([jacp_tcp[:, robot.dof_adr], jacr[:, robot.dof_adr]])
        return position, rotation, jacobian

    def pose_residual(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        *,
        data=None,
    ) -> tuple[float, float]:
        data = self.robot.data if data is None else data
        mujoco.mj_forward(self.robot.model, data)
        position, rotation, _ = self._pose_and_jacobian(data)
        pos_error = float(np.linalg.norm(np.asarray(target_pos) - position))
        rot_error = (
            0.0
            if target_rot is None
            else float(np.linalg.norm(rotation_error(rotation, np.asarray(target_rot))))
        )
        return pos_error, rot_error

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        *,
        data=None,
        q_reference: np.ndarray | None = None,
        position_gain: float = 1.0,
        orientation_gain: float = 0.5,
    ) -> np.ndarray:
        data = self.robot.data if data is None else data
        mujoco.mj_forward(self.robot.model, data)
        position, rotation, jacobian = self._pose_and_jacobian(data)
        pos_error = np.asarray(target_pos, dtype=np.float64) - position
        if target_rot is None:
            error = position_gain * pos_error
            jac = jacobian[:3]
        else:
            ori_error = rotation_error(
                rotation, np.asarray(target_rot, dtype=np.float64)
            )
            error = np.concatenate(
                [position_gain * pos_error, orientation_gain * ori_error]
            )
            jac = jacobian
        damping = self.damping**2 * np.eye(jac.shape[0])
        jac_pinv = jac.T @ np.linalg.solve(jac @ jac.T + damping, np.eye(jac.shape[0]))
        dq = jac_pinv @ error
        if self.posture_gain and q_reference is not None:
            null_projector = np.eye(jac.shape[1]) - jac_pinv @ jac
            reference = np.asarray(q_reference, dtype=np.float64)
            current = data.qpos[self.robot.qpos_adr]
            dq = dq + null_projector @ (self.posture_gain * (reference - current))
        if self.max_dq is not None:
            dq = np.clip(dq, -self.max_dq, self.max_dq)
        return dq

    def solve_joint_target(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        *,
        initial_q: np.ndarray | None = None,
        iterations: int = 120,
        tolerance: float = 2e-3,
    ) -> np.ndarray | None:
        """Iteratively solve a reset-time joint target without mutating live data."""

        robot = self.robot
        scratch = mujoco.MjData(robot.model)
        scratch.qpos[:] = robot.data.qpos
        q = (
            robot.data.qpos[robot.qpos_adr].copy()
            if initial_q is None
            else np.asarray(initial_q, dtype=np.float64).copy()
        )
        lower, upper = robot.joint_limits.T
        q = np.clip(q, lower, upper)
        for _ in range(iterations):
            scratch.qpos[robot.qpos_adr] = q
            dq = self.solve(
                target_pos,
                target_rot,
                data=scratch,
                q_reference=q,
                position_gain=0.8,
                orientation_gain=0.4,
            )
            q = np.clip(q + np.clip(dq, -0.15, 0.15), lower, upper)
            pos_error, rot_error = self.pose_residual(
                target_pos, target_rot, data=scratch
            )
            if pos_error < tolerance and (target_rot is None or rot_error < 0.05):
                return q
        return None
