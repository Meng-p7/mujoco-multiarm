"""Validated robot configuration schema and YAML loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True)
class ModelSource:
    """Where a robot MJCF comes from."""

    kind: Literal["local", "menagerie"]
    path: str | None = None
    menagerie_id: str | None = None
    entrypoint: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "local" and not self.path:
            raise ValueError("local model source requires path")
        if self.kind == "menagerie" and not self.menagerie_id:
            raise ValueError("menagerie model source requires menagerie_id")


@dataclass(frozen=True)
class GripperSpec:
    actuator: str
    joints: tuple[str, ...]
    open_ctrl: float
    close_ctrl: float
    open_position: float
    close_position: float
    mode: Literal["position", "tendon"] = "position"
    command_mode: Literal["absolute", "delta"] = "absolute"


@dataclass(frozen=True)
class TcpSpec:
    frame_type: Literal["site", "body"]
    name: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class RobotSpec:
    name: str
    display_name: str
    source: ModelSource
    joints: tuple[str, ...]
    actuators: tuple[str, ...]
    home_qpos: tuple[float, ...]
    home_ctrl: tuple[float, ...]
    gripper: GripperSpec
    tcp: TcpSpec
    joint_limits: tuple[tuple[float, float], ...]
    base_pose: tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    )
    home_keyframe: str | None = "home"
    gripper_kp: float | None = None
    finger_friction: float | None = None
    license: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.joints or len(self.joints) != len(set(self.joints)):
            raise ValueError(f"{self.name}: joints must be non-empty and unique")
        if len(self.actuators) != len(self.joints):
            raise ValueError(f"{self.name}: one actuator is required per arm joint")
        if len(self.joint_limits) != len(self.joints):
            raise ValueError(f"{self.name}: joint_limits must match joints")
        if len(self.home_qpos) < len(self.joints) or len(self.home_ctrl) < len(
            self.joints
        ):
            raise ValueError(f"{self.name}: incomplete home pose")
        if any(low >= high for low, high in self.joint_limits):
            raise ValueError(f"{self.name}: invalid joint limits")


def _tuple_of_floats(value: Any, length: int | None = None) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"expected a numeric sequence, got {type(value).__name__}")
    result = tuple(float(item) for item in value)
    if length is not None and len(result) != length:
        raise ValueError(f"expected {length} values, got {len(result)}")
    return result


def _resolve_path(raw: str, config_path: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = [
        config_path.parent / path,
        config_path.parents[2] / path if len(config_path.parents) >= 3 else path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def load_robot_spec(
    robot: str | Path, *, config_dir: str | Path | None = None
) -> RobotSpec:
    """Load a built-in robot name or an explicit YAML file.

    Local model paths are resolved relative to the YAML file first, then the
    repository root. This keeps custom robot configs usable outside Pixi.
    """

    requested = Path(robot).expanduser()
    if requested.suffix in {".yaml", ".yml"} or requested.exists():
        config_path = requested.resolve()
    else:
        roots = (
            [Path(config_dir)]
            if config_dir is not None
            else [
                Path.cwd() / "configs" / "robots",
                Path(__file__).resolve().parents[1] / "configs" / "robots",
                Path(__file__).resolve().parents[3] / "configs" / "robots",
            ]
        )
        matches: list[Path] = []
        for root in roots:
            for suffix in (".yaml", ".yml"):
                candidate = root / f"{robot}{suffix}"
                if candidate.exists():
                    matches.append(candidate.resolve())
        if not matches:
            raise FileNotFoundError(f"unknown robot {robot!r}; tried {roots}")
        config_path = matches[0]

    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: robot config must be a mapping")

    source_raw = raw["source"]
    source = ModelSource(
        kind=source_raw["type"],
        path=source_raw.get("path"),
        menagerie_id=source_raw.get("menagerie_id"),
        entrypoint=source_raw.get("entrypoint"),
    )
    if source.kind == "local" and source.path:
        source = ModelSource(
            kind="local",
            path=str(_resolve_path(source.path, config_path)),
        )

    joints = tuple(str(item) for item in raw["joints"])
    actuators = tuple(str(item) for item in raw["actuators"])
    home = raw.get("home", {})
    qpos = _tuple_of_floats(home.get("qpos", []))
    ctrl = _tuple_of_floats(home.get("ctrl", []))
    limits = tuple(_tuple_of_floats(item, 2) for item in raw.get("joint_limits", []))
    if not limits:
        raise ValueError(f"{config_path}: joint_limits are required")

    grip_raw = raw["gripper"]
    gripper = GripperSpec(
        actuator=str(grip_raw["actuator"]),
        joints=tuple(str(item) for item in grip_raw.get("joints", [])),
        open_ctrl=float(grip_raw["open_ctrl"]),
        close_ctrl=float(grip_raw["close_ctrl"]),
        open_position=float(grip_raw["open_position"]),
        close_position=float(grip_raw["close_position"]),
        mode=grip_raw.get("mode", "position"),
        command_mode=grip_raw.get("command_mode", "absolute"),
    )
    tcp_raw = raw["tcp"]
    tcp = TcpSpec(
        frame_type=tcp_raw["type"],
        name=str(tcp_raw["name"]),
        position=_tuple_of_floats(tcp_raw.get("position", [0, 0, 0]), 3),
        quaternion=_tuple_of_floats(tcp_raw.get("quaternion", [1, 0, 0, 0]), 4),
    )
    base_pose = _tuple_of_floats(raw.get("base_pose", [0, 0, 0, 1, 0, 0, 0]), 7)

    return RobotSpec(
        name=str(raw["name"]),
        display_name=str(raw.get("display_name", raw["name"])),
        source=source,
        joints=joints,
        actuators=actuators,
        home_qpos=qpos,
        home_ctrl=ctrl,
        gripper=gripper,
        tcp=tcp,
        joint_limits=limits,  # type: ignore[arg-type]
        base_pose=base_pose,  # type: ignore[arg-type]
        home_keyframe=home.get("keyframe", "home"),
        gripper_kp=raw.get("physics", {}).get("gripper_kp"),
        finger_friction=raw.get("physics", {}).get("finger_friction"),
        license=str(raw.get("license", "")),
        metadata=dict(raw.get("metadata", {})),
    )
