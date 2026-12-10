"""Generic scripted peg-in-hole expert migrated from yam-peg-insert."""

from __future__ import annotations

import mujoco
import numpy as np

from ..controllers import DampedLeastSquaresIK


class PegInsertExpert:
    """Pose-IK state machine: hover, descend, grasp, lift, transfer, insert."""

    PHASE_NAMES = ("hover", "descend", "close", "lift", "transfer", "insert")
    HOVER_HEIGHT = 0.10
    GRASP_HEIGHT = 0.030
    LIFT_HEIGHT = 0.12
    TRANSFER_HEIGHT = 0.165
    INSERT_HEIGHT = 0.077
    INSERT_TIP_DEPTH = 0.002
    POS_TOL = 0.008
    ROT_TOL = 0.15
    GRASP_SYNC_TOL = 0.012
    GRASP_SYNC_STEPS = 3
    GRIP_CLOSE_STEPS = 25
    MAX_PHASE_STEPS = 80

    def __init__(
        self,
        env,
        robot_name: str | None = None,
        *,
        damping: float = 0.05,
        gain: float = 0.8,
        slow_gain: float = 0.25,
    ) -> None:
        self.env = env
        self.robot = env.robots[robot_name or next(iter(env.robots))]
        self.task = env.task
        self._pinch_offset = self.robot.measure_pinch_offset()
        if self._pinch_offset is None:
            self._pinch_offset = np.zeros(3)
        self.ik = DampedLeastSquaresIK(
            self.robot,
            damping=damping,
            posture_gain=0.05,
            position_offset=self._pinch_offset,
        )
        self.gain = gain
        self.slow_gain = slow_gain
        self._scratch = mujoco.MjData(self.robot.model)
        self.last_status = "ok"
        self._desired_rot: np.ndarray | None = None

    def reset(self) -> None:
        mujoco.mj_forward(self.robot.model, self.robot.data)
        self._desired_rot = self.robot.tcp_pose()[1].copy()
        self._q_home = self.robot.qpos.copy()
        self._phase = 0
        self._phase_steps = 0
        self._settle_steps = 0
        self._peg_ref = self.robot.data.xpos[self.task.peg_body_id].copy()
        self._hold_target = np.zeros(3)
        self._insert_cmd = np.zeros(3)
        self.last_status = "ok"

    def _target_for_phase(self) -> tuple[np.ndarray, float]:
        socket = self.robot.data.site_xpos[self.task.socket_id]
        peg = self._peg_ref
        if self._phase == 0:
            return np.array([peg[0], peg[1], peg[2] + self.HOVER_HEIGHT]), 1.0
        if self._phase == 1:
            return np.array([peg[0], peg[1], peg[2] + self.GRASP_HEIGHT]), 1.0
        if self._phase == 2:
            return self._hold_target, -1.0
        if self._phase == 3:
            return np.array([peg[0], peg[1], peg[2] + self.LIFT_HEIGHT]), -1.0
        if self._phase == 4:
            return np.array(
                [socket[0], socket[1], socket[2] + self.TRANSFER_HEIGHT]
            ), -1.0

        target = np.array([socket[0], socket[1], socket[2] + self.INSERT_HEIGHT])
        tip = self.robot.data.site_xpos[self.task.peg_tip_id]
        target[2] += float(
            np.clip(0.5 * (socket[2] + self.INSERT_TIP_DEPTH - tip[2]), -0.003, 0.003)
        )
        target[:2] += np.clip(0.5 * (socket[:2] - tip[:2]), -0.003, 0.003)
        delta = target - self._insert_cmd
        norm = float(np.linalg.norm(delta))
        if norm > 0.0025:
            delta *= 0.0025 / norm
        self._insert_cmd += delta
        return self._insert_cmd, -1.0

    def _advance_phase(self) -> None:
        self._phase = min(self._phase + 1, len(self.PHASE_NAMES) - 1)
        self._phase_steps = 0
        self._settle_steps = 0
        if self._phase == 2:
            peg = self._peg_ref
            self._hold_target = np.array([peg[0], peg[1], peg[2] + self.GRASP_HEIGHT])
        if self._phase == 5:
            socket = self.robot.data.site_xpos[self.task.socket_id]
            pinch, _ = self._pinch_pose(self.robot.data)
            self._insert_cmd = np.array([socket[0], socket[1], pinch[2]])

    def _pinch_pose(self, data) -> tuple[np.ndarray, np.ndarray]:
        position, rotation, _ = self.ik._pose_and_jacobian(data)
        return position, rotation

    def predict(self, step_idx: int) -> np.ndarray:
        if step_idx == 0 or self._desired_rot is None:
            self.reset()
        assert self._desired_rot is not None
        target_pinch, gripper_command = self._target_for_phase()

        scratch = self._scratch
        scratch.qpos[:] = self.robot.data.qpos
        scratch.qpos[self.robot.qpos_adr] = self.robot.data.ctrl[
            self.robot.actuator_ids
        ]
        mujoco.mj_forward(self.robot.model, scratch)
        dq = self.ik.solve(
            target_pinch,
            self._desired_rot,
            data=scratch,
            q_reference=self._q_home,
            position_gain=1.0,
            orientation_gain=0.5,
        )

        pinch_cmd, rot_cmd = self._pinch_pose(scratch)
        pos_error = target_pinch - pinch_cmd
        from ..controllers import rotation_error

        rot_error = rotation_error(rot_cmd, self._desired_rot)
        pinch_actual, _ = self._pinch_pose(self.robot.data)
        actual_error = float(np.linalg.norm(target_pinch - pinch_actual))

        self._phase_steps += 1
        if self._phase == 2:
            if self._phase_steps >= self.GRIP_CLOSE_STEPS:
                self._advance_phase()
        elif self._phase == 1:
            if (
                float(np.linalg.norm(pos_error)) < self.POS_TOL
                and float(np.linalg.norm(rot_error)) < self.ROT_TOL
                and actual_error < self.GRASP_SYNC_TOL
            ):
                self._settle_steps += 1
                if self._settle_steps >= self.GRASP_SYNC_STEPS:
                    self._advance_phase()
            else:
                self._settle_steps = 0
        elif self._phase < 5:
            if (
                float(np.linalg.norm(pos_error)) < self.POS_TOL
                and float(np.linalg.norm(rot_error)) < self.ROT_TOL
            ):
                self._advance_phase()

        if self._phase_steps > self.MAX_PHASE_STEPS and self._phase < 5:
            self.last_status = (
                f"timeout in phase '{self.PHASE_NAMES[self._phase]}' "
                f"after {self._phase_steps} steps "
                f"(pos_err={np.linalg.norm(pos_error):.4f} m, "
                f"rot_err={np.linalg.norm(rot_error):.3f} rad)"
            )

        action = np.zeros(self.robot.action_dim, dtype=np.float32)
        gain = self.gain if self._phase < 3 else self.slow_gain
        action[:-1] = np.clip(gain * dq / max(self.env.action_scale, 1e-6), -1.0, 1.0)
        action[-1] = gripper_command
        return action
