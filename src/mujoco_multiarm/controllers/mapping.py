"""Robot-independent joint and gripper command mapping."""

from __future__ import annotations

import numpy as np


class GripperController:
    """Map a normalized [-1, 1] command to a robot's actuator range."""

    def __init__(self, robot, action_scale: float = 0.05) -> None:
        self.robot = robot
        self.action_scale = float(action_scale)

    def command_to_ctrl(self, command: float) -> float:
        command = float(np.clip(command, -1.0, 1.0))
        grip = self.robot.spec.gripper
        if grip.command_mode == "delta":
            value = (
                self.robot.data.ctrl[self.robot.gripper_actuator_id]
                + command * self.action_scale
            )
        else:
            ratio = 0.5 * (command + 1.0)
            value = grip.close_ctrl + ratio * (grip.open_ctrl - grip.close_ctrl)
        low, high = self.robot.model.actuator_ctrlrange[self.robot.gripper_actuator_id]
        return float(np.clip(value, low, high))

    def apply(self, command: float) -> float:
        value = self.command_to_ctrl(command)
        self.robot.data.ctrl[self.robot.gripper_actuator_id] = value
        return value


class JointPositionController:
    """Convert normalized joint deltas to bounded actuator position targets."""

    def __init__(self, robot, action_scale: float = 0.05) -> None:
        if action_scale <= 0:
            raise ValueError("action_scale must be positive")
        self.robot = robot
        self.action_scale = float(action_scale)

    def apply(self, normalized_delta: np.ndarray) -> np.ndarray:
        delta = np.asarray(normalized_delta, dtype=np.float64)
        if delta.shape != (len(self.robot.actuator_ids),):
            raise ValueError(
                f"expected {len(self.robot.actuator_ids)} joint deltas, "
                f"got {delta.shape}"
            )
        if not np.all(np.isfinite(delta)):
            raise ValueError("joint delta contains non-finite values")
        target = self.robot.data.ctrl[
            self.robot.actuator_ids
        ] + self.action_scale * np.clip(delta, -1.0, 1.0)
        low = self.robot.model.actuator_ctrlrange[self.robot.actuator_ids, 0]
        high = self.robot.model.actuator_ctrlrange[self.robot.actuator_ids, 1]
        target = np.clip(target, low, high)
        self.robot.data.ctrl[self.robot.actuator_ids] = target
        return target


class RobotActionAdapter:
    """Compose joint and gripper controllers behind one action interface."""

    def __init__(self, robot, action_scale: float = 0.05) -> None:
        self.robot = robot
        self.joints = JointPositionController(robot, action_scale)
        self.gripper = GripperController(robot, action_scale)

    def apply(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.robot.action_dim,):
            raise ValueError(
                f"{self.robot.name}: expected action shape {(self.robot.action_dim,)}, "
                f"got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError(f"{self.robot.name}: action contains non-finite values")
        self.joints.apply(action[:-1])
        self.gripper.apply(float(action[-1]))
