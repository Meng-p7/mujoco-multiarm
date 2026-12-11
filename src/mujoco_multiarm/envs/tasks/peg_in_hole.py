"""Peg-in-hole task migrated from yam-peg-insert."""

from __future__ import annotations

import mujoco
import numpy as np

from .base import ManipulationTask, TaskResult


class PegInHoleTask(ManipulationTask):
    object_names = ("peg",)

    def __init__(
        self,
        builder,
        *,
        socket_pos: tuple[float, float, float] = (0.38, 0.0, 0.02),
        peg_pos: tuple[float, float, float] = (0.28, -0.14, 0.045),
        randomize_xy: float = 0.02,
        lateral_tolerance: float = 0.0055,
        z_range: tuple[float, float] = (-0.004, 0.006),
        upright_threshold: float = 0.92,
        table_center: tuple[float, float] = (0.35, 0.0),
        table_radius: float = 0.45,
    ) -> None:
        self.builder = builder
        self.socket_pos = socket_pos
        self.peg_pos = peg_pos
        self.randomize_xy = randomize_xy
        self.lateral_tolerance = lateral_tolerance
        self.z_range = z_range
        self.upright_threshold = upright_threshold
        self.table_center = np.asarray(table_center)
        self.table_radius = table_radius
        builder.add_workbench()
        builder.add_socket(pos=socket_pos)
        builder.add_peg(pos=peg_pos)

    def cache_ids(self, model, data) -> None:
        self.model, self.data = model, data
        self.peg_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self.peg_joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "peg_freejoint"
        )
        self.peg_tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
        self.socket_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "socket_fixture_bottom"
        )
        self.peg_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "peg_shaft"
        )
        if (
            min(self.peg_body_id, self.peg_joint_id, self.peg_tip_id, self.socket_id)
            < 0
        ):
            raise ValueError("peg-in-hole task objects are missing")

    @property
    def object_geom_ids(self) -> set[int]:
        return {self.peg_geom_id}

    def reset(self, np_random: np.random.Generator) -> None:
        qadr = int(self.model.jnt_qposadr[self.peg_joint_id])
        pos = np.asarray(self.peg_pos, dtype=np.float64).copy()
        if self.randomize_xy:
            pos[:2] += np_random.uniform(-self.randomize_xy, self.randomize_xy, 2)
        self.data.qpos[qadr : qadr + 3] = pos
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.model.jnt_dofadr[self.peg_joint_id] :][:6] = 0.0

    def update(
        self,
        *,
        contact: bool,
        step_count: int,
        robots=None,
        contact_count: int | None = None,
    ) -> TaskResult:
        peg_tip = self.data.site_xpos[self.peg_tip_id]
        socket = self.data.site_xpos[self.socket_id]
        peg_pos = self.data.xpos[self.peg_body_id]
        peg_z = self.data.xmat[self.peg_body_id].reshape(3, 3)[:, 2]
        rel = peg_tip - socket
        upright = abs(float(peg_z[2])) > self.upright_threshold
        inserted = bool(
            abs(float(rel[0])) < self.lateral_tolerance
            and abs(float(rel[1])) < self.lateral_tolerance
            and self.z_range[0] < float(rel[2]) < self.z_range[1]
            and upright
        )
        tipped = bool(abs(float(peg_z[2])) < 0.50 and float(peg_pos[2]) < 0.035)
        dropped = bool(
            float(peg_pos[2]) < -0.005
            or np.linalg.norm(peg_pos[:2] - self.table_center) > self.table_radius
            or tipped
        )
        distance = float(np.linalg.norm(socket - peg_tip))
        reward = -distance - 0.01 * float(np.sum(np.square(self.data.ctrl)))
        reward += 5.0 if inserted else 0.0
        reward -= 2.0 if dropped else 0.0
        return TaskResult(
            reward=float(reward),
            terminated=inserted or dropped,
            info={
                "success": inserted,
                "is_success": inserted,
                "dropped": dropped,
                "tipped": tipped,
                "peg_vertical": upright,
                "tip_to_socket_dist": distance,
                "step": step_count,
            },
        )

    def observation(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.xpos[self.peg_body_id],
                self.data.site_xpos[self.peg_tip_id],
                self.data.site_xpos[self.socket_id],
                self.data.xmat[self.peg_body_id].reshape(3, 3)[:, 2],
                [float(self.data.ncon)],
            ]
        ).astype(np.float32)

    @property
    def observation_dim(self) -> int:
        return 13
