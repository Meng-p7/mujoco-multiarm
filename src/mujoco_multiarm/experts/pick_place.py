"""Generic scripted pick-and-place expert for parallel-jaw robots."""

from __future__ import annotations

import mujoco
import numpy as np

from ..controllers import DampedLeastSquaresIK, rotation_error


class PickPlaceExpert:
    """Geometry-derived pick-and-place state machine with pose IK."""

    PHASE_NAMES = (
        "approach",
        "pre_grasp",
        "descend",
        "close",
        "lift",
        "transport",
        "place",
        "release",
        "retreat",
        "done",
    )
    APPROACH_HEIGHT = 0.18
    PRE_GRASP_HEIGHT = 0.09
    TRANSPORT_HEIGHT = 0.18
    POS_TOL = 0.012
    ROT_TOL = 0.15
    MAX_PHASE_STEPS = 100
    CLOSE_MIN_STEPS = 8
    CLOSE_STABLE_STEPS = 3
    CLOSE_SPEED_IN_STROKES_PER_SECOND = 0.5

    def __init__(
        self,
        env,
        robot_name: str | None = None,
        *,
        damping: float = 0.03,
        gain: float = 0.8,
        slow_gain: float = 0.30,
        position_only: bool | None = None,
        target_pos: tuple[float, float, float] | np.ndarray | None = None,
        retreat_pos: tuple[float, float, float] | np.ndarray | None = None,
    ) -> None:
        self.env = env
        self.robot = env.robots[robot_name or next(iter(env.robots))]
        self.task = env.task
        self._pinch_offset = self.robot.measure_pinch_offset()
        self.ik = DampedLeastSquaresIK(
            self.robot,
            damping=damping,
            posture_gain=0.02,
            position_offset=self._pinch_offset,
        )
        self.gain = gain
        self.slow_gain = slow_gain
        self.position_only = (
            bool(self.robot.spec.metadata.get("pick_place_position_only", False))
            if position_only is None
            else bool(position_only)
        )
        self._scratch = mujoco.MjData(self.robot.model)
        self.last_status = "ok"
        self._desired_rot: np.ndarray | None = None
        self._grasp_offset = np.zeros(3)
        self._target_pos = target_pos
        self._retreat_pos = retreat_pos

    def reset(self) -> None:
        mujoco.mj_forward(self.robot.model, self.robot.data)
        self._desired_rot = self.robot.tcp_pose()[1].copy()
        self._q_home = self.robot.qpos.copy()
        self._object_ref = self.robot.data.xpos[self.task.object_body_id].copy()
        self._target_ref = (
            self.robot.data.xpos[self.task.target_body_id].copy()
            if self._target_pos is None
            else np.asarray(self._target_pos, dtype=np.float64).copy()
        )
        self._grasp_offset = np.zeros(3)
        self._phase = 0
        self._phase_steps = 0
        self._settle_steps = 0
        self.last_status = "ok"

    def _target_for_phase(self) -> tuple[np.ndarray, float]:
        obj = self._object_ref
        grasp_offset = self.robot.tcp_pose()[1] @ self._grasp_offset
        target = self._target_ref - grasp_offset
        if self._phase == 0:
            return obj + np.array([0.0, 0.0, self.APPROACH_HEIGHT]), 1.0
        if self._phase == 1:
            return obj + np.array([0.0, 0.0, self.PRE_GRASP_HEIGHT]), 1.0
        if self._phase == 2:
            return obj.copy(), 1.0
        if self._phase == 3:
            return obj.copy(), -1.0
        if self._phase == 4:
            return (
                obj + np.array([0.0, 0.0, self.TRANSPORT_HEIGHT]) - grasp_offset,
                -1.0,
            )
        if self._phase == 5:
            return target + np.array([0.0, 0.0, self.TRANSPORT_HEIGHT]), -1.0
        if self._phase == 6:
            return target.copy(), -1.0
        if self._phase == 7:
            return target.copy(), 1.0
        retreat = (
            target + np.array([0.0, 0.0, self.TRANSPORT_HEIGHT])
            if self._retreat_pos is None
            else np.asarray(self._retreat_pos, dtype=np.float64)
        )
        if self._phase == 8:
            return retreat, 1.0
        return retreat, 1.0

    def _advance_phase(self) -> None:
        self._phase = min(self._phase + 1, len(self.PHASE_NAMES) - 1)
        self._phase_steps = 0
        self._settle_steps = 0

    def predict(self, step_idx: int) -> np.ndarray:
        if step_idx == 0 or self._desired_rot is None:
            self.reset()
        assert self._desired_rot is not None
        target, gripper_command = self._target_for_phase()

        scratch = self._scratch
        scratch.qpos[:] = self.robot.data.qpos
        scratch.qpos[self.robot.qpos_adr] = self.robot.data.ctrl[
            self.robot.actuator_ids
        ]
        mujoco.mj_forward(self.robot.model, scratch)
        target_rot = None if self.position_only else self._desired_rot
        dq = self.ik.solve(
            target,
            target_rot,
            data=scratch,
            q_reference=self._q_home,
            position_gain=1.0,
            orientation_gain=0.5,
        )

        scratch_pos, scratch_rot, _ = self.ik._pose_and_jacobian(scratch)
        actual_pos, actual_rot, _ = self.ik._pose_and_jacobian(self.robot.data)
        pos_error = float(np.linalg.norm(target - scratch_pos))
        rot_error = (
            0.0
            if self.position_only
            else float(np.linalg.norm(rotation_error(scratch_rot, self._desired_rot)))
        )
        actual_error = float(np.linalg.norm(target - actual_pos))

        self._phase_steps += 1
        if self._phase == 3:
            # The second finger may only contact the cube as it leaves the table.
            # Detect settled finger joints, not a required bilateral contact.
            dofs = self.robot.model.jnt_dofadr[self.robot.gripper_joint_ids]
            grip = self.robot.spec.gripper
            stroke = abs(grip.open_position - grip.close_position)
            speed = np.max(np.abs(self.robot.data.qvel[dofs]))
            if (
                self._phase_steps >= self.CLOSE_MIN_STEPS
                and speed <= self.CLOSE_SPEED_IN_STROKES_PER_SECOND * stroke
            ):
                self._settle_steps += 1
            else:
                self._settle_steps = 0
            if self._settle_steps >= self.CLOSE_STABLE_STEPS:
                object_pos = self.robot.data.xpos[self.task.object_body_id]
                # Store the locked offset in the TCP frame so it follows wrist rotation.
                self._grasp_offset = actual_rot.T @ (object_pos - actual_pos)
                self._advance_phase()
        elif self._phase == 7:
            if self._phase_steps >= 25:
                self._advance_phase()
        elif self._phase in (2, 6):
            if pos_error < self.POS_TOL and actual_error < 0.020:
                self._settle_steps += 1
                if self._settle_steps >= 3:
                    self._advance_phase()
            else:
                self._settle_steps = 0
        elif self._phase < 9:
            if pos_error < self.POS_TOL and rot_error < self.ROT_TOL:
                self._advance_phase()

        if self._phase_steps > self.MAX_PHASE_STEPS and self._phase < 9:
            self.last_status = (
                f"timeout in phase '{self.PHASE_NAMES[self._phase]}' "
                f"after {self._phase_steps} steps (pos_err={pos_error:.4f} m, "
                f"rot_err={rot_error:.3f} rad)"
            )

        action = np.zeros(self.robot.action_dim, dtype=np.float32)
        gain = self.slow_gain if self._phase in (2, 3, 6, 7) else self.gain
        action[:-1] = np.clip(gain * dq / max(self.env.action_scale, 1e-6), -1.0, 1.0)
        action[-1] = gripper_command
        return action
