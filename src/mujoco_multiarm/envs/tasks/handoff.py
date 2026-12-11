"""Heterogeneous two-arm handoff through a shared workspace."""

from __future__ import annotations

import mujoco
import numpy as np

from .base import ManipulationTask, TaskResult


class HandoffTask(ManipulationTask):
    """YAM delivers an object to a zone where Piper picks it up."""

    object_names = ("handoff_cube",)

    def __init__(
        self,
        builder,
        *,
        object_pos: tuple[float, float, float] = (0.38, 0.18, 0.02),
        handoff_pos: tuple[float, float, float] = (0.42, 0.04, 0.02),
        target_pos: tuple[float, float, float] = (0.38, -0.15, 0.02),
        object_size: float = 0.02,
        handoff_radius: float = 0.08,
        success_threshold: float = 0.035,
        release_grace_steps: int = 5,
    ) -> None:
        self.object_pos = object_pos
        self.handoff_pos = handoff_pos
        self.target_pos = target_pos
        self.handoff_radius = float(handoff_radius)
        self.success_threshold = float(success_threshold)
        self.release_grace_steps = int(release_grace_steps)
        builder.add_workbench(
            center=(0.35, 0.0, -0.02),
            size=(0.45, 0.60, 0.02),
            friction=(2.0, 0.01, 0.001),
            condim=4,
            solref=[0.001, 1.0],
            solimp=[0.99, 0.999, 0.001, 0.5, 2.0],
        )
        builder.add_box(
            "handoff_cube",
            object_pos,
            size=(object_size, object_size, object_size),
            mass=0.08,
            friction=(5.0, 0.01, 0.001),
        )
        builder.add_target("handoff_zone", handoff_pos, radius=handoff_radius)
        builder.add_target("handoff_goal", target_pos)

    def cache_ids(self, model, data) -> None:
        self.model, self.data = model, data
        self.object_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "handoff_cube"
        )
        self.object_joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "handoff_cube_freejoint"
        )
        self.object_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "handoff_cube_geom"
        )
        self.handoff_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "handoff_zone"
        )
        self.target_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "handoff_goal"
        )
        if min(
            self.object_body_id,
            self.object_joint_id,
            self.object_geom_id,
            self.handoff_body_id,
            self.target_body_id,
        ) < 0:
            raise ValueError("handoff task objects are missing")

    @property
    def object_geom_ids(self) -> set[int]:
        return {self.object_geom_id}

    def reset(self, np_random: np.random.Generator) -> None:
        qadr = int(self.model.jnt_qposadr[self.object_joint_id])
        self.data.qpos[qadr : qadr + 3] = self.object_pos
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        dof_adr = int(self.model.jnt_dofadr[self.object_joint_id])
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0

    def begin_episode(self) -> None:
        self._initial_z = float(self.data.xpos[self.object_body_id, 2])
        self._max_z = self._initial_z
        self._contact: dict[str, int] = {}
        self._grasped: set[str] = set()
        self._lifted: set[str] = set()
        self._handoff_reached = False
        self._release_steps = 0

    def _contacts_per_robot(self, robots) -> dict[str, int]:
        result: dict[str, int] = {}
        for name, robot in robots.items():
            finger_geoms = robot.finger_geom_ids()
            bodies = {
                int(self.model.geom_bodyid[geom_id]) for geom_id in finger_geoms
            }
            touching: set[int] = set()
            for contact in self.data.contact[: self.data.ncon]:
                first, second = int(contact.geom1), int(contact.geom2)
                if first == self.object_geom_id and second in finger_geoms:
                    touching.add(int(self.model.geom_bodyid[second]))
                elif second == self.object_geom_id and first in finger_geoms:
                    touching.add(int(self.model.geom_bodyid[first]))
            result[name] = len(touching & bodies)
        return result

    @staticmethod
    def _gripper_closed(robot) -> bool:
        grip = robot.spec.gripper
        ctrl = float(robot.data.ctrl[robot.gripper_actuator_id])
        span = grip.open_ctrl - grip.close_ctrl
        if abs(span) <= 1e-12:
            return False
        return (ctrl - grip.close_ctrl) / span < 0.2

    def update(
        self,
        *,
        contact: bool,
        step_count: int,
        robots=None,
        contact_count: int | None = None,
    ) -> TaskResult:
        robots = robots or {}
        object_pos = self.data.xpos[self.object_body_id]
        handoff_pos = self.data.xpos[self.handoff_body_id]
        target_pos = self.data.xpos[self.target_body_id]
        z = float(object_pos[2])
        self._max_z = max(self._max_z, z)
        lifted = z - self._initial_z >= 0.08
        handoff_distance = float(np.linalg.norm(object_pos[:2] - handoff_pos[:2]))
        if handoff_distance <= self.handoff_radius and abs(z - handoff_pos[2]) < 0.03:
            self._handoff_reached = True

        self._contact = self._contacts_per_robot(robots)
        for index, (name, robot) in enumerate(robots.items()):
            if self._contact.get(name, 0) >= 1 and self._gripper_closed(robot):
                if index == 0 or self._handoff_reached:
                    self._grasped.add(name)
                    if lifted:
                        self._lifted.add(name)

        target_distance = float(np.linalg.norm(object_pos[:2] - target_pos[:2]))
        z_distance = abs(z - float(target_pos[2]))
        dof_adr = int(self.model.jnt_dofadr[self.object_joint_id])
        speed = float(np.linalg.norm(self.data.qvel[dof_adr : dof_adr + 3]))
        released = bool(robots) and all(
            self._gripper_closed(robot) is False for robot in robots.values()
        )
        stable = (
            len(self._grasped) >= 2
            and len(self._lifted) >= 2
            and self._handoff_reached
            and released
            and target_distance <= self.success_threshold
            and z_distance <= 0.02
            and speed <= 0.03
        )
        self._release_steps = self._release_steps + 1 if stable else 0
        success = self._release_steps >= self.release_grace_steps
        reward = -target_distance - 0.25 * z_distance + (5.0 if success else 0.0)
        return TaskResult(
            reward=float(reward),
            terminated=success,
            info={
                "success": success,
                "is_success": success,
                "grasped_robots": sorted(self._grasped),
                "lifted_robots": sorted(self._lifted),
                "handoff_reached": self._handoff_reached,
                "contacts_per_robot": dict(self._contact),
                "object_target_distance": target_distance,
                "object_target_z_distance": z_distance,
                "object_speed": speed,
                "release_steps": self._release_steps,
                "step": step_count,
            },
        )

    def observation(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.xpos[self.object_body_id],
                self.data.xquat[self.object_body_id],
                self.data.xpos[self.handoff_body_id],
                self.data.xpos[self.target_body_id],
                [float(self.data.ncon)],
            ]
        ).astype(np.float32)

    @property
    def observation_dim(self) -> int:
        return 15
