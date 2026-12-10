"""Composable MuJoCo scenes built with MjSpec."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import mujoco

from ..robots import RobotInstance, RobotSpec


@dataclass(frozen=True)
class RobotPlacement:
    spec: RobotSpec
    name: str
    base_pose: tuple[float, ...]


class SceneBuilder:
    """Build a scene from robots, furniture, task objects, and cameras."""

    def __init__(
        self,
        *,
        timestep: float = 0.002,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        add_ground: bool = True,
        noslip_iterations: int = 0,
    ) -> None:
        gravity_text = f"{gravity[0]} {gravity[1]} {gravity[2]}"
        self.spec = mujoco.MjSpec.from_string(
            f"""
            <mujoco>
              <option timestep="{timestep}" gravity="{gravity_text}"
                      integrator="implicitfast"
                      noslip_iterations="{noslip_iterations}" impratio="1"/>
            </mujoco>
            """
        )
        self._placements: list[RobotPlacement] = []
        self._names: set[str] = set()
        self._ground_geom = None
        if add_ground:
            self.add_ground()

    def _unique(self, name: str) -> str:
        if name in self._names:
            raise ValueError(f"duplicate scene element name: {name}")
        self._names.add(name)
        return name

    def _load_robot_spec(self, robot: RobotSpec) -> mujoco.MjSpec:
        if robot.source.kind == "local":
            assert robot.source.path is not None
            return mujoco.MjSpec.from_file(robot.source.path)
        import mujoco_menagerie as mm

        assert robot.source.menagerie_id is not None
        return mm.get(robot.source.menagerie_id).spec(robot.source.entrypoint)

    def add_robot(
        self,
        robot: RobotSpec,
        *,
        name: str | None = None,
        base_pose: Iterable[float] | None = None,
    ) -> str:
        instance_name = self._unique(name or robot.name)
        pose = tuple(base_pose if base_pose is not None else robot.base_pose)
        if len(pose) != 7:
            raise ValueError("base_pose must be [x, y, z, qw, qx, qy, qz]")
        robot_spec = self._load_robot_spec(robot)
        if robot.metadata.get("contact_cone") == "elliptic":
            self.spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        if "impratio" in robot.metadata:
            self.spec.option.impratio = float(robot.metadata["impratio"])
        if "noslip_iterations" in robot.metadata:
            self.spec.option.noslip_iterations = int(
                robot.metadata["noslip_iterations"]
            )
        if self._ground_geom is not None:
            if "ground_solref" in robot.metadata:
                self._ground_geom.solref = list(robot.metadata["ground_solref"])
            if "ground_solimp" in robot.metadata:
                self._ground_geom.solimp = list(robot.metadata["ground_solimp"])
            if "ground_friction" in robot.metadata:
                self._ground_geom.friction = list(robot.metadata["ground_friction"])
            if "ground_condim" in robot.metadata:
                self._ground_geom.condim = int(robot.metadata["ground_condim"])
        frame = self.spec.worldbody.add_frame()
        frame.name = f"{instance_name}_base"
        frame.pos = list(pose[:3])
        frame.quat = list(pose[3:])
        self.spec.attach(robot_spec, frame=frame, prefix=f"{instance_name}_", suffix="")
        self._placements.append(RobotPlacement(robot, instance_name, pose))
        return instance_name

    def add_ground(
        self,
        *,
        name: str = "floor",
        size: float = 3.0,
        solref: list[float] | None = None,
        solimp: list[float] | None = None,
        friction: list[float] | None = None,
        condim: int | None = None,
    ) -> None:
        geom = self.spec.worldbody.add_geom()
        geom.name = self._unique(name)
        geom.type = mujoco.mjtGeom.mjGEOM_PLANE
        geom.size = [size, size, 0.1]
        geom.pos = [0.0, 0.0, -0.04]
        geom.rgba = [0.95, 0.96, 0.97, 1.0]
        if solref is not None:
            geom.solref = solref
        if solimp is not None:
            geom.solimp = solimp
        if friction is not None:
            geom.friction = friction
        if condim is not None:
            geom.condim = condim
        self._ground_geom = geom

    def add_light(
        self,
        name: str = "overhead_light",
        pos: tuple[float, float, float] = (0.35, 0.0, 1.5),
    ) -> None:
        light = self.spec.worldbody.add_light()
        light.name = self._unique(name)
        light.pos = list(pos)
        light.dir = [0.0, 0.0, -1.0]
        light.diffuse = [0.85, 0.85, 0.85]

    def add_workbench(
        self,
        *,
        name: str = "workbench_top",
        center: tuple[float, float, float] = (0.35, 0.0, -0.02),
        size: tuple[float, float, float] = (0.45, 0.45, 0.02),
        friction: tuple[float, float, float] = (1.0, 0.005, 0.0001),
        condim: int = 3,
        solref: list[float] | None = None,
        solimp: list[float] | None = None,
    ) -> None:
        geom = self.spec.worldbody.add_geom()
        geom.name = self._unique(name)
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(size)
        geom.pos = list(center)
        geom.rgba = [0.88, 0.90, 0.92, 1.0]
        geom.friction = list(friction)
        geom.condim = condim
        if solref is not None:
            geom.solref = solref
        if solimp is not None:
            geom.solimp = solimp

    def add_box(
        self,
        name: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float] = (0.04, 0.04, 0.04),
        *,
        mass: float = 0.15,
        friction: tuple[float, float, float] = (1.0, 0.05, 0.001),
        rgba: tuple[float, float, float, float] = (0.85, 0.15, 0.12, 1.0),
    ) -> str:
        self._unique(name)
        body = self.spec.worldbody.add_body()
        body.name = name
        body.pos = list(pos)
        body.add_freejoint().name = f"{name}_freejoint"
        geom = body.add_geom()
        geom.name = f"{name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(size)
        geom.mass = mass
        geom.friction = list(friction)
        geom.condim = 4
        geom.rgba = list(rgba)
        return name

    def add_peg(
        self,
        name: str = "peg",
        pos: tuple[float, float, float] = (0.28, -0.14, 0.045),
        *,
        radius: float = 0.012,
        half_length: float = 0.045,
        mass: float = 0.08,
    ) -> str:
        self._unique(name)
        body = self.spec.worldbody.add_body()
        body.name = name
        body.pos = list(pos)
        body.add_freejoint().name = f"{name}_freejoint"
        geom = body.add_geom()
        geom.name = f"{name}_shaft"
        geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        geom.size = [radius, half_length, 0.0]
        geom.mass = mass
        geom.friction = [1.0, 0.05, 0.001]
        geom.condim = 4
        geom.solref = [0.01, 1.0]
        geom.rgba = [0.85, 0.35, 0.18, 1.0]
        tip = body.add_site()
        tip.name = f"{name}_tip"
        tip.pos = [0.0, 0.0, -half_length]
        tip.size = [0.005, 0.005, 0.005]
        tip.rgba = [1.0, 0.8, 0.1, 0.9]
        return name

    def add_socket(
        self,
        name: str = "socket_fixture",
        pos: tuple[float, float, float] = (0.38, 0.0, 0.02),
        *,
        hole_half_width: float = 0.018,
        wall_thickness: float = 0.015,
        wall_height: float = 0.04,
    ) -> str:
        self._unique(name)
        body = self.spec.worldbody.add_body()
        body.name = name
        body.pos = list(pos)
        hw, wt = hole_half_width, wall_thickness
        hh = wall_height / 2.0
        span = hw + wt
        walls = (
            ("n", [span, wt / 2.0, hh], [0.0, hw + wt / 2.0, 0.0]),
            ("s", [span, wt / 2.0, hh], [0.0, -(hw + wt / 2.0), 0.0]),
            ("e", [wt / 2.0, hw, hh], [hw + wt / 2.0, 0.0, 0.0]),
            ("w", [wt / 2.0, hw, hh], [-(hw + wt / 2.0), 0.0, 0.0]),
        )
        for suffix, size, wall_pos in walls:
            geom = body.add_geom()
            geom.name = f"{name}_wall_{suffix}"
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = size
            geom.pos = wall_pos
            geom.rgba = [0.18, 0.36, 0.65, 1.0]
        site = body.add_site()
        site.name = f"{name}_bottom"
        site.pos = [0.0, 0.0, -hh + 0.005]
        site.size = [0.006, 0.006, 0.006]
        site.rgba = [0.1, 0.8, 0.3, 0.8]
        return name

    def add_target(
        self,
        name: str,
        pos: tuple[float, float, float],
        *,
        radius: float = 0.035,
    ) -> str:
        self._unique(name)
        body = self.spec.worldbody.add_body()
        body.name = name
        body.pos = list(pos)
        geom = body.add_geom()
        geom.name = f"{name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        geom.size = [radius, 0.002, 0.0]
        geom.rgba = [0.9, 0.15, 0.12, 0.3]
        geom.contype = 0
        geom.conaffinity = 0
        return name

    def add_camera(
        self,
        name: str = "overhead_cam",
        pos: tuple[float, float, float] = (0.35, 0.0, 0.75),
        quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        fovy: float = 45.0,
    ) -> str:
        camera = self.spec.worldbody.add_camera()
        camera.name = self._unique(name)
        camera.pos = list(pos)
        camera.quat = list(quat)
        camera.fovy = fovy
        return name

    def compile(self) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, RobotInstance]]:
        model = self.spec.compile()
        data = mujoco.MjData(model)
        robots = {
            placement.name: RobotInstance(placement.name, placement.spec, model, data)
            for placement in self._placements
        }
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        return model, data, robots
