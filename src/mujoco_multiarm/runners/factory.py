"""Environment factories shared by scripts and programmatic runners."""

from __future__ import annotations

from collections.abc import Sequence

from ..envs import BaseManipulationEnv, HandoffTask, PegInHoleTask, PickPlaceTask
from ..robots import load_robot_spec
from ..scenes import SceneBuilder

_ROBOT_ALIASES = {
    "yam": "i2rt_yam",
    "i2rt": "i2rt_yam",
    "franka": "franka_panda",
    "panda": "franka_panda",
}
_TASK_ALIASES = {
    "peg": "peg_insert",
    "peg_in_hole": "peg_insert",
    "pick": "pick_place",
    "pick_and_place": "pick_place",
    "handoff": "handoff",
    "bimanual_handoff": "handoff",
}


def canonical_robot(name: str) -> str:
    return _ROBOT_ALIASES.get(name, name)


def canonical_task(name: str) -> str:
    return _TASK_ALIASES.get(name, name)


def make_env(
    robot: str | Sequence[str] = "yam",
    task: str = "peg_insert",
    *,
    render_mode: str | None = None,
    frame_skip: int = 10,
    action_scale: float = 0.05,
    max_steps: int | None = None,
    randomize_objects: bool = False,
    add_camera: bool = True,
    observation_mode: str = "full",
    image_size: tuple[int, int] = (240, 320),
    observation_cameras: list[str] | None = None,
) -> BaseManipulationEnv:
    """Create a single- or multi-arm environment from robot/task names."""

    task_name = canonical_task(task)
    robot_names = [robot] if isinstance(robot, str) else list(robot)
    if not robot_names:
        raise ValueError("at least one robot is required")
    builder = SceneBuilder()
    builder.add_light()
    for index, raw_name in enumerate(robot_names):
        name = canonical_robot(raw_name)
        spec = load_robot_spec(name)
        if task_name == "handoff":
            instance_name = name
            base_pose = list(spec.base_pose)
            if index == 0:
                base_pose[1] += 0.35
        elif len(robot_names) == 1:
            instance_name = name
            base_pose = None
        else:
            instance_name = name if robot_names.count(name) == 1 else f"{name}_{index}"
            base_pose = list(spec.base_pose)
            base_pose[1] += (index - (len(robot_names) - 1) / 2.0) * 0.7
        builder.add_robot(spec, name=instance_name, base_pose=base_pose)
    if add_camera:
        builder.add_camera(
            pos=(0.35, 0.0, 0.80) if task_name == "handoff" else (0.35, 0.0, 0.75)
        )

    if task_name == "handoff":
        if len(robot_names) != 2:
            raise ValueError("handoff requires exactly two robots")
        manipulation = HandoffTask(builder)
        default_steps = 700
        default_settle = 500
    elif task_name == "peg_insert":
        manipulation = PegInHoleTask(builder)
        default_steps = 250
        default_settle = 0
    elif task_name == "pick_place":
        object_size = (
            (0.02, 0.02, 0.02)
            if len(robot_names) == 1 and canonical_robot(robot_names[0]) == "piper"
            else (0.04, 0.04, 0.04)
        )
        manipulation = PickPlaceTask(
            builder,
            object_pos=(0.4, 0.0, 2.0 * object_size[2]),
            target_pos=(0.5, -0.15, object_size[2]),
            object_size=object_size,
            randomize_objects=randomize_objects,
        )
        default_steps = 500
        default_settle = 500
    else:
        raise ValueError(
            f"unknown task {task!r}; choose peg_insert, pick_place, or handoff"
        )

    return BaseManipulationEnv(
        builder,
        manipulation,
        frame_skip=frame_skip,
        action_scale=action_scale,
        max_steps=default_steps if max_steps is None else max_steps,
        render_mode=render_mode,
        camera_name="overhead_cam" if add_camera else None,
        settle_steps=default_settle,
        observation_mode=observation_mode,
        image_size=image_size,
        observation_cameras=observation_cameras,
    )
