"""Pick-and-place task migrated from FrankaSim."""

from __future__ import annotations

import mujoco
import numpy as np

from .base import ManipulationTask, TaskResult


class PickPlaceTask(ManipulationTask):
    object_names = ("red_cube",)

    def __init__(
        self,
        builder,
        *,
        object_pos: tuple[float, float, float] = (0.4, 0.0, 0.08),
        target_pos: tuple[float, float, float] = (0.5, -0.15, 0.04),
        object_size: tuple[float, float, float] = (0.04, 0.04, 0.04),
        randomize_objects: bool = False,
        object_range_x: tuple[float, float] = (0.3, 0.55),
        object_range_y: tuple[float, float] = (-0.15, 0.15),
        success_threshold: float = 0.035,
        min_lift_height: float = 0.10,
        place_z_tolerance: float = 0.020,
        release_grace_steps: int = 5,
        placement_speed_tolerance: float = 0.03,
    ) -> None:
        self.builder = builder
        self.object_pos = object_pos
        self.target_pos = target_pos
        self.object_size = tuple(float(value) for value in object_size)
        if len(self.object_size) != 3 or min(self.object_size) <= 0.0:
            raise ValueError("object_size must contain three positive values")
        self.randomize_objects = randomize_objects
        self.object_range_x = object_range_x
        self.object_range_y = object_range_y
        self.success_threshold = success_threshold
        self.min_lift_height = min_lift_height
        self.place_z_tolerance = place_z_tolerance
        self.release_grace_steps = release_grace_steps
        self.placement_speed_tolerance = placement_speed_tolerance
        builder.add_workbench(
            center=(0.35, 0.0, -0.02),
            size=(0.45, 0.45, 0.02),
            friction=(2.0, 0.01, 0.001),
            condim=4,
            solref=[0.001, 1.0],
            solimp=[0.99, 0.999, 0.001, 0.5, 2.0],
        )
        builder.add_box(
            "red_cube",
            object_pos,
            size=self.object_size,
            friction=(5.0, 0.01, 0.001),
        )
        builder.add_target("target_red", target_pos)

    def cache_ids(self, model, data) -> None:
        self.model, self.data = model, data
        self.object_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "red_cube"
        )
        self.object_joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_freejoint"
        )
        self.object_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_geom"
        )
        self.target_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "target_red"
        )
        if min(self.object_body_id, self.object_joint_id, self.target_body_id) < 0:
            raise ValueError("pick-and-place task objects are missing")
        self._initial_z = 0.0
        self._max_z = 0.0
        self._ever_lifted = False
        self._lifted_while_grasped = False
        self._ever_contact = False
        self._release_contact_steps = 0

    @property
    def object_geom_ids(self) -> set[int]:
        return {self.object_geom_id}

    def reset(self, np_random: np.random.Generator) -> None:
        qadr = int(self.model.jnt_qposadr[self.object_joint_id])
        pos = np.asarray(self.object_pos, dtype=np.float64).copy()
        if self.randomize_objects:
            pos[0] = np_random.uniform(*self.object_range_x)
            pos[1] = np_random.uniform(*self.object_range_y)
        self.data.qpos[qadr : qadr + 3] = pos
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        dof_adr = int(self.model.jnt_dofadr[self.object_joint_id])
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0

    def begin_episode(self) -> None:
        self._initial_z = float(self.data.xpos[self.object_body_id, 2])
        self._max_z = self._initial_z
        self._ever_lifted = False
        self._lifted_while_grasped = False
        self._ever_contact = False
        self._release_contact_steps = 0

    def _gripper_open_enough(self, robots) -> bool:
        if not robots:
            return False
        robot = next(iter(robots.values()))
        grip = robot.spec.gripper
        ctrl = float(robot.data.ctrl[robot.gripper_actuator_id])
        span = grip.open_ctrl - grip.close_ctrl
        if abs(span) > 1e-12:
            command_ratio = (ctrl - grip.close_ctrl) / span
            return command_ratio > 0.8
        width = 2.0 * float(np.max(self.model.geom_size[self.object_geom_id, :2]))
        finger_body_ids = {
            int(self.model.jnt_bodyid[joint_id]) for joint_id in robot.gripper_joint_ids
        }
        finger_positions = [self.data.xpos[body_id] for body_id in finger_body_ids]
        if len(finger_positions) < 2:
            return False
        opening = float(np.linalg.norm(finger_positions[0] - finger_positions[1]))
        return opening > width + 5e-4

    def update(
        self,
        *,
        contact: bool,
        step_count: int,
        robots=None,
        contact_count: int | None = None,
    ) -> TaskResult:
        object_pos = self.data.xpos[self.object_body_id]
        target_pos = self.data.xpos[self.target_body_id]
        z = float(object_pos[2])
        self._max_z = max(self._max_z, z)
        lifted = z - self._initial_z >= self.min_lift_height
        self._ever_lifted = self._ever_lifted or lifted

        released = self._gripper_open_enough(robots)
        if contact_count is None:
            contact_count = 2 if contact else 0
        grasped_now = bool(contact_count >= 2 and not released)
        if grasped_now:
            self._ever_contact = True
            if lifted:
                self._lifted_while_grasped = True

        xy_distance = float(np.linalg.norm(object_pos[:2] - target_pos[:2]))
        z_distance = abs(z - float(target_pos[2]))
        dof_adr = int(self.model.jnt_dofadr[self.object_joint_id])
        object_speed = float(np.linalg.norm(self.data.qvel[dof_adr : dof_adr + 3]))
        near_placement = (
            xy_distance <= self.success_threshold
            and z_distance <= self.place_z_tolerance
            and object_speed <= self.placement_speed_tolerance
        )
        stable_release = bool(
            released
            and not grasped_now
            and self._lifted_while_grasped
            and near_placement
        )
        if stable_release:
            self._release_contact_steps += 1
        else:
            self._release_contact_steps = 0

        success = bool(
            self._ever_contact
            and self._lifted_while_grasped
            and self._release_contact_steps >= self.release_grace_steps
        )
        reward = -xy_distance - 0.25 * z_distance + (5.0 if success else 0.0)
        if self._lifted_while_grasped and xy_distance <= self.success_threshold:
            failure_reason = None if success else "slip"
        elif self._lifted_while_grasped:
            failure_reason = "place_error"
        elif self._ever_contact:
            failure_reason = "lift_miss"
        else:
            failure_reason = "grasp_miss"
        return TaskResult(
            reward=float(reward),
            terminated=success,
            info={
                "success": success,
                "is_success": success,
                "ever_lifted": self._ever_lifted,
                "lifted": self._lifted_while_grasped,
                "lifted_while_grasped": self._lifted_while_grasped,
                "grasped": self._ever_contact,
                "ever_contact": self._ever_contact,
                "contact": bool(contact),
                "contact_finger_bodies": int(contact_count),
                "grasped_now": grasped_now,
                "released": bool(released),
                "release_contact_steps": self._release_contact_steps,
                "object_target_xy_distance": xy_distance,
                "object_target_z_distance": z_distance,
                "object_speed": object_speed,
                "object_z": z,
                "max_lift_delta": self._max_z - self._initial_z,
                "failure_reason": failure_reason,
                "step": step_count,
            },
        )

    def episode_metadata(self) -> dict[str, object]:
        return {
            "object_initial_position": self.data.xpos[self.object_body_id].copy(),
        }

    def observation(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.xpos[self.object_body_id],
                self.data.xquat[self.object_body_id],
                self.data.xpos[self.target_body_id],
                [float(self.data.ncon)],
            ]
        ).astype(np.float32)

    @property
    def observation_dim(self) -> int:
        return 11
