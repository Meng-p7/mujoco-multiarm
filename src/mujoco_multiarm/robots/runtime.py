"""Compiled-model view of one namespaced robot instance."""

from __future__ import annotations

import mujoco
import numpy as np


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class RobotInstance:
    """Uniform access to joints, actuators, gripper, and TCP in an MjModel."""

    def __init__(self, name: str, spec, model: mujoco.MjModel, data: mujoco.MjData):
        self.name = name
        self.spec = spec
        self.model = model
        self.data = data

        self.joint_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_JOINT, item) for item in spec.joints],
            dtype=np.int32,
        )
        self.actuator_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, item) for item in spec.actuators],
            dtype=np.int32,
        )
        self.gripper_joint_ids = np.array(
            [self._id(mujoco.mjtObj.mjOBJ_JOINT, item) for item in spec.gripper.joints],
            dtype=np.int32,
        )
        if len(self.gripper_joint_ids) == 0:
            raise ValueError(f"{name}: gripper_joint_ids must be non-empty")
        if len(np.unique(self.gripper_joint_ids)) != len(self.gripper_joint_ids):
            raise ValueError(f"{name}: gripper_joint_ids must be unique")
        if np.any(self.gripper_joint_ids < 0) or np.any(
            self.gripper_joint_ids >= model.njnt
        ):
            raise ValueError(f"{name}: gripper_joint_ids contain an invalid joint ID")
        self.gripper_actuator_id = self._id(
            mujoco.mjtObj.mjOBJ_ACTUATOR, spec.gripper.actuator
        )
        self.tcp_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE
            if spec.tcp.frame_type == "site"
            else mujoco.mjtObj.mjOBJ_BODY,
            spec.tcp.name,
        )
        if any(self.joint_ids < 0) or any(self.actuator_ids < 0):
            raise ValueError(
                f"{name}: robot joints/actuators were not attached correctly"
            )
        if self.gripper_actuator_id < 0 or self.tcp_id < 0:
            raise ValueError(f"{name}: gripper actuator or TCP frame is missing")
        self.effective_joint_limits  # Validate control/joint range intersections.

        self.qpos_adr = model.jnt_qposadr[self.joint_ids]
        self.dof_adr = model.jnt_dofadr[self.joint_ids]
        self.gripper_qpos_adr = model.jnt_qposadr[self.gripper_joint_ids]
        self.action_dim = len(self.joint_ids) + 1

        self._tcp_offset = np.asarray(spec.tcp.position, dtype=np.float64)
        self._tcp_offset_rot = np.zeros(9)
        mujoco.mju_quat2Mat(self._tcp_offset_rot, np.asarray(spec.tcp.quaternion))
        self._tcp_offset_rot = self._tcp_offset_rot.reshape(3, 3)

        if spec.gripper_kp is not None:
            model.actuator_gainprm[self.gripper_actuator_id, 0] = spec.gripper_kp
            model.actuator_biasprm[self.gripper_actuator_id, 1] = -spec.gripper_kp
        if spec.finger_friction is not None:
            body_ids = {
                int(model.geom_bodyid[geom_id])
                for joint_id in self.gripper_joint_ids
                for geom_id in range(model.ngeom)
                if model.geom_bodyid[geom_id] == self._body_for_joint(int(joint_id))
            }
            for geom_id in range(model.ngeom):
                if int(model.geom_bodyid[geom_id]) in body_ids:
                    model.geom_friction[geom_id, 0] = spec.finger_friction

    def _id(self, obj_type: int, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, obj_type, f"{self.name}_{name}"))

    def _body_for_joint(self, joint_id: int) -> int:
        return int(self.model.jnt_bodyid[joint_id])

    @property
    def qpos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_adr].copy()

    @property
    def qvel(self) -> np.ndarray:
        return self.data.qvel[self.dof_adr].copy()

    @property
    def ctrl(self) -> np.ndarray:
        return self.data.ctrl[self.actuator_ids].copy()

    @property
    def joint_limits(self) -> np.ndarray:
        limits = self.model.jnt_range[self.joint_ids].copy()
        limited = self.model.jnt_limited[self.joint_ids] != 0
        limits[~limited] = [-np.inf, np.inf]
        return limits

    @property
    def effective_joint_limits(self) -> np.ndarray:
        """Actuator control ranges intersected with physical joint limits."""

        ctrl_limits = self.model.actuator_ctrlrange[self.actuator_ids]
        low = np.maximum(ctrl_limits[:, 0], self.joint_limits[:, 0])
        high = np.minimum(ctrl_limits[:, 1], self.joint_limits[:, 1])
        if np.any(low > high):
            raise ValueError(f"{self.name}: actuator and joint limits do not overlap")
        return np.column_stack((low, high))

    @property
    def gripper_opening(self) -> float:
        if len(self.gripper_qpos_adr) == 0:
            return 0.0
        positions = np.abs(self.data.qpos[self.gripper_qpos_adr])
        denom = max(abs(self.spec.gripper.open_position), 1e-9)
        return float(np.clip(np.mean(positions) / denom, 0.0, 1.0))

    def set_home(self) -> None:
        self.data.qpos[self.qpos_adr] = np.asarray(self.spec.home_qpos)[
            : len(self.joint_ids)
        ]
        self.data.ctrl[self.actuator_ids] = np.asarray(self.spec.home_ctrl)[
            : len(self.joint_ids)
        ]
        for joint_id in self.gripper_joint_ids:
            qadr = int(self.model.jnt_qposadr[joint_id])
            low, high = self.model.jnt_range[joint_id]
            if self.model.jnt_limited[joint_id] == 0:
                low, high = -np.inf, np.inf
            opening = self.spec.gripper.open_position
            candidates = [
                value for value in (opening, -opening) if low <= value <= high
            ]
            if candidates:
                self.data.qpos[qadr] = candidates[0]
            elif np.isfinite(low) and np.isfinite(high):
                self.data.qpos[qadr] = 0.5 * (low + high)
            else:
                self.data.qpos[qadr] = 0.0
        self.set_gripper(1.0)

    def set_gripper(self, command: float) -> None:
        command = float(np.clip(command, -1.0, 1.0))
        ratio = 0.5 * (command + 1.0)
        grip = self.spec.gripper
        value = grip.close_ctrl + ratio * (grip.open_ctrl - grip.close_ctrl)
        low, high = self.model.actuator_ctrlrange[self.gripper_actuator_id]
        self.data.ctrl[self.gripper_actuator_id] = np.clip(value, low, high)

    def apply_action(self, action: np.ndarray, action_scale: float) -> None:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"{self.name}: expected action shape {(self.action_dim,)}, "
                f"got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError(f"{self.name}: action contains non-finite values")
        arm_action = np.clip(action[:-1], -1.0, 1.0)
        target = self.data.ctrl[self.actuator_ids] + action_scale * arm_action
        low, high = self.effective_joint_limits.T
        self.data.ctrl[self.actuator_ids] = np.clip(target, low, high)
        grip = self.spec.gripper
        if grip.command_mode == "delta":
            gripper_value = (
                self.data.ctrl[self.gripper_actuator_id]
                + float(action[-1]) * action_scale
            )
        else:
            ratio = 0.5 * (float(np.clip(action[-1], -1.0, 1.0)) + 1.0)
            gripper_value = grip.close_ctrl + ratio * (grip.open_ctrl - grip.close_ctrl)
        grip_low, grip_high = self.model.actuator_ctrlrange[self.gripper_actuator_id]
        self.data.ctrl[self.gripper_actuator_id] = np.clip(
            gripper_value, grip_low, grip_high
        )

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.spec.tcp.frame_type == "site":
            frame_pos = self.data.site_xpos[self.tcp_id]
            frame_rot = self.data.site_xmat[self.tcp_id].reshape(3, 3)
        else:
            frame_pos = self.data.xpos[self.tcp_id]
            frame_rot = self.data.xmat[self.tcp_id].reshape(3, 3)
        rotation = frame_rot @ self._tcp_offset_rot
        position = frame_pos + frame_rot @ self._tcp_offset
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
        return position, rotation, quat

    def tcp_jacobian(self) -> np.ndarray:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        if self.spec.tcp.frame_type == "site":
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp_id)
            frame_rot = self.data.site_xmat[self.tcp_id].reshape(3, 3)
        else:
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.tcp_id)
            frame_rot = self.data.xmat[self.tcp_id].reshape(3, 3)
        offset_world = frame_rot @ self._tcp_offset
        jacp_tcp = jacp - _skew(offset_world) @ jacr
        return np.vstack([jacp_tcp[:, self.dof_adr], jacr[:, self.dof_adr]])

    def finger_geom_ids(self) -> set[int]:
        roots = {
            self._body_for_joint(int(joint_id)) for joint_id in self.gripper_joint_ids
        }
        body_ids = set(roots)
        changed = True
        while changed:
            changed = False
            for body_id, parent_id in enumerate(self.model.body_parentid):
                if int(parent_id) in body_ids and body_id not in body_ids:
                    body_ids.add(body_id)
                    changed = True
        return {
            geom_id
            for geom_id in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom_id]) in body_ids
        }

    def measure_pinch_offset(self) -> np.ndarray | None:
        """Measure YAM's virtual pinch point from its tiny finger spheres."""

        position, rotation, _ = self.tcp_pose()
        tips: list[np.ndarray] = []
        for geom_id in self.finger_geom_ids():
            if (
                self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_SPHERE
                and self.model.geom_size[geom_id, 0] <= 1e-3
            ):
                tips.append(self.data.geom_xpos[geom_id])
        if not tips:
            return None
        return rotation.T @ (np.mean(tips, axis=0) - position)
