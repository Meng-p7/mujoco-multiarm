"""Composable MuJoCo scenes built with MjSpec."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import mujoco
import numpy as np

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
        noslip_iterations: int | None = None,
        impratio: float | None = None,
        integrator: str = "implicitfast",
    ) -> None:
        if timestep <= 0.0:
            raise ValueError("timestep must be positive")
        if noslip_iterations is not None and noslip_iterations < 0:
            raise ValueError("noslip_iterations must be non-negative")
        if impratio is not None and impratio <= 0.0:
            raise ValueError("impratio must be positive")
        gravity_text = f"{gravity[0]} {gravity[1]} {gravity[2]}"
        noslip_text = (
            ""
            if noslip_iterations is None
            else f'noslip_iterations="{noslip_iterations}"'
        )
        impratio_text = "" if impratio is None else f'impratio="{impratio}"'
        self.spec = mujoco.MjSpec.from_string(
            f"""
            <mujoco>
              <option timestep="{timestep}" gravity="{gravity_text}"
                      integrator="{integrator}" {noslip_text} {impratio_text}/>
            </mujoco>
            """
        )
        self._scene_options = {
            "timestep": float(timestep),
            "gravity": tuple(float(value) for value in gravity),
            "integrator": integrator,
        }
        if noslip_iterations is not None:
            self._scene_options["noslip_iterations"] = int(noslip_iterations)
        if impratio is not None:
            self._scene_options["impratio"] = float(impratio)
        self._metadata_options: dict[str, object] = {}
        self._placements: list[RobotPlacement] = []
        self._names: set[str] = set()
        self._ground_geom = None
        self._ground_overrides: dict[str, object] = {}
        self._ground_explicit: set[str] = set()
        if add_ground:
            self.add_ground()

    def _apply_scene_options(self) -> None:
        """Reassert explicit scene settings after all MjSpec attachments."""

        option = self.spec.option
        option.timestep = float(self._scene_options["timestep"])
        option.gravity[:] = self._scene_options["gravity"]
        integrator_name = str(self._scene_options["integrator"]).upper()
        option.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{integrator_name}")
        for name in ("noslip_iterations", "impratio"):
            if name in self._scene_options:
                setattr(option, name, self._scene_options[name])
            elif name in self._metadata_options:
                setattr(option, name, self._metadata_options[name])
        if "cone" in self._metadata_options:
            option.cone = self._metadata_options["cone"]

    def _merge_metadata_option(self, name: str, value: object, robot_name: str) -> None:
        previous = self._metadata_options.get(name)
        if previous is not None and previous != value:
            raise ValueError(
                f"conflicting {name} metadata from {robot_name}; set it explicitly "
                "on SceneBuilder"
            )
        self._metadata_options[name] = value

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
        wrist_camera: bool = True,
    ) -> str:
        instance_name = self._unique(name or robot.name)
        pose = tuple(base_pose if base_pose is not None else robot.base_pose)
        if len(pose) != 7:
            raise ValueError("base_pose must be [x, y, z, qw, qx, qy, qz]")
        robot_spec = self._load_robot_spec(robot)
        if robot.metadata.get("contact_cone") == "elliptic":
            self._merge_metadata_option(
                "cone", mujoco.mjtCone.mjCONE_ELLIPTIC, instance_name
            )
        if "impratio" in robot.metadata:
            self._merge_metadata_option(
                "impratio", float(robot.metadata["impratio"]), instance_name
            )
        if "noslip_iterations" in robot.metadata:
            self._merge_metadata_option(
                "noslip_iterations",
                int(robot.metadata["noslip_iterations"]),
                instance_name,
            )
        if self._ground_geom is not None:
            ground_values = {
                "solref": robot.metadata.get("ground_solref"),
                "solimp": robot.metadata.get("ground_solimp"),
                "friction": robot.metadata.get("ground_friction"),
                "condim": robot.metadata.get("ground_condim"),
            }
            for attribute, value in ground_values.items():
                if value is None or attribute in self._ground_explicit:
                    continue
                previous = self._ground_overrides.get(attribute)
                normalized = int(value) if attribute == "condim" else list(value)
                if previous is not None and previous != normalized:
                    raise ValueError(
                        f"conflicting ground_{attribute} metadata from "
                        f"{instance_name}; set it explicitly with add_ground()"
                    )
                self._ground_overrides[attribute] = normalized
                setattr(self._ground_geom, attribute, normalized)
        self._apply_scene_options()
        for option_name in (
            "timestep",
            "gravity",
            "integrator",
            "noslip_iterations",
            "impratio",
            "cone",
        ):
            setattr(
                robot_spec.option,
                option_name,
                getattr(self.spec.option, option_name),
            )
        if wrist_camera:
            tcp = robot.tcp
            camera_config = robot.metadata.get("wrist_camera", {})
            if not isinstance(camera_config, dict):
                raise ValueError(
                    f"{robot.name}: wrist_camera metadata must be a mapping"
                )
            body_name = camera_config.get("body")
            if body_name:
                camera_body = robot_spec.body(str(body_name))
            elif tcp.frame_type == "site":
                site = next(item for item in robot_spec.sites if item.name == tcp.name)
                camera_body = site.parent
            else:
                camera_body = robot_spec.body(tcp.name)

            if "position" in camera_config or "target" in camera_config:
                if "position" not in camera_config or "target" not in camera_config:
                    raise ValueError(
                        f"{robot.name}: wrist_camera needs both position and target"
                    )
                camera_pos = np.asarray(camera_config["position"], dtype=np.float64)
                camera_target = np.asarray(camera_config["target"], dtype=np.float64)
                up_hint = np.asarray(
                    camera_config.get("up", [0.0, 1.0, 0.0]), dtype=np.float64
                )
            else:
                if tcp.frame_type == "site":
                    site = next(
                        item for item in robot_spec.sites if item.name == tcp.name
                    )
                    frame_quat = np.asarray(site.quat, dtype=np.float64)
                    frame_pos = np.asarray(site.pos, dtype=np.float64)
                else:
                    frame_quat = np.array([1.0, 0.0, 0.0, 0.0])
                    frame_pos = np.zeros(3)
                frame_rot = np.zeros(9)
                mujoco.mju_quat2Mat(frame_rot, frame_quat)
                frame_rot = frame_rot.reshape(3, 3)
                offset_rot = np.zeros(9)
                mujoco.mju_quat2Mat(offset_rot, np.asarray(tcp.quaternion))
                tcp_rot = frame_rot @ offset_rot.reshape(3, 3)
                tcp_pos = frame_pos + frame_rot @ np.asarray(tcp.position)
                camera_pos = tcp_pos + tcp_rot @ np.array([0.09, 0.07, -0.08])
                camera_target = tcp_pos + tcp_rot @ np.array([0.0, 0.0, 0.04])
                up_hint = tcp_rot @ np.array([0.0, 1.0, 0.0])
            if camera_pos.shape != (3,) or camera_target.shape != (3,):
                raise ValueError(f"{robot.name}: wrist_camera vectors need 3 values")
            forward = camera_target - camera_pos
            if np.linalg.norm(forward) <= 1e-9:
                raise ValueError(
                    f"{robot.name}: wrist_camera target must differ from position"
                )
            forward /= np.linalg.norm(forward)
            camera_z = -forward
            camera_x = np.cross(up_hint, camera_z)
            if np.linalg.norm(camera_x) <= 1e-9:
                raise ValueError(
                    f"{robot.name}: wrist_camera up vector is parallel to view"
                )
            camera_x /= np.linalg.norm(camera_x)
            camera_y = np.cross(camera_z, camera_x)
            camera_rot = np.column_stack([camera_x, camera_y, camera_z])
            camera_quat = np.zeros(4)
            mujoco.mju_mat2Quat(camera_quat, camera_rot.reshape(-1))
            camera_body.add_camera(
                name="wrist_cam",
                pos=camera_pos.tolist(),
                quat=camera_quat.tolist(),
                fovy=float(camera_config.get("fovy", 65.0)),
            )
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
        explicit = {
            "solref": solref,
            "solimp": solimp,
            "friction": friction,
            "condim": condim,
        }
        for attribute, value in explicit.items():
            if value is None:
                continue
            normalized = int(value) if attribute == "condim" else list(value)
            setattr(geom, attribute, normalized)
            self._ground_overrides[attribute] = normalized
            self._ground_explicit.add(attribute)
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
        self._apply_scene_options()
        model = self.spec.compile()
        data = mujoco.MjData(model)
        robots = {
            placement.name: RobotInstance(placement.name, placement.spec, model, data)
            for placement in self._placements
        }
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        return model, data, robots
