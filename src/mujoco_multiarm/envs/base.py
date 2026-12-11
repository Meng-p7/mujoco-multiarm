"""Standard Gymnasium manipulation environment."""

from __future__ import annotations

import time
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..controllers import RobotActionAdapter
from ..robots import RobotInstance
from ..scenes import SceneBuilder
from .tasks import ManipulationTask


class BaseManipulationEnv(gym.Env[np.ndarray | dict[str, object], np.ndarray]):
    """Robot-agnostic MuJoCo environment with a pluggable task."""

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 50,
    }

    def __init__(
        self,
        builder: SceneBuilder,
        task: ManipulationTask,
        *,
        robot_names: list[str] | None = None,
        frame_skip: int = 10,
        action_scale: float = 0.05,
        max_steps: int = 250,
        render_mode: str | None = None,
        camera_name: str | None = None,
        render_size: tuple[int, int] = (360, 480),
        settle_steps: int = 0,
        observation_mode: str = "full",
        image_size: tuple[int, int] = (240, 320),
        observation_cameras: list[str] | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError(f"unsupported render mode: {render_mode}")
        if observation_mode not in ("full", "proprioceptive", "vision"):
            raise ValueError(
                "observation_mode must be 'full', 'proprioceptive', or 'vision'"
            )
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("image_size must contain two positive values")
        self.builder = builder
        self.task = task
        self.model, self.data, all_robots = builder.compile()
        self.robots: dict[str, RobotInstance] = (
            all_robots
            if robot_names is None
            else {name: all_robots[name] for name in robot_names}
        )
        if not self.robots:
            raise ValueError("environment requires at least one robot")
        self.frame_skip = int(frame_skip)
        self.action_scale = float(action_scale)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.render_size = render_size
        self.settle_steps = int(settle_steps)
        self.observation_mode = observation_mode
        self.image_size = tuple(int(value) for value in image_size)
        self._step_count = 0
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._viewer = None
        self.task.cache_ids(self.model, self.data)

        self._action_slices: dict[str, slice] = {}
        self.action_adapters: dict[str, RobotActionAdapter] = {}
        offset = 0
        for name, robot in self.robots.items():
            self._action_slices[name] = slice(offset, offset + robot.action_dim)
            self.action_adapters[name] = RobotActionAdapter(robot, self.action_scale)
            offset += robot.action_dim
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(offset,), dtype=np.float32
        )
        self.observation_cameras = (
            self.camera_names()
            if observation_cameras is None
            else list(observation_cameras)
        )
        if len(set(self.observation_cameras)) != len(self.observation_cameras):
            raise ValueError("observation_cameras must be unique")
        unknown_cameras = set(self.observation_cameras) - set(self.camera_names())
        if unknown_cameras:
            raise ValueError(f"unknown observation cameras: {sorted(unknown_cameras)}")
        if observation_mode == "vision" and not self.observation_cameras:
            raise ValueError("vision observation mode requires at least one camera")
        state_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.state_dim,),
            dtype=np.float32,
        )
        self.observation_space = (
            spaces.Dict(
                {
                    "state": state_space,
                    "images": spaces.Dict(
                        {
                            name: spaces.Box(
                                low=0,
                                high=255,
                                shape=(*self.image_size, 3),
                                dtype=np.uint8,
                            )
                            for name in self.observation_cameras
                        }
                    ),
                }
            )
            if observation_mode == "vision"
            else state_space
        )
        self.metadata = dict(type(self).metadata)
        self.metadata["render_fps"] = int(
            round(1.0 / (self.model.opt.timestep * self.frame_skip))
        )

    @property
    def robot_state_dim(self) -> int:
        return sum(2 * len(robot.joint_ids) + 8 for robot in self.robots.values())

    @property
    def state_dim(self) -> int:
        if self.observation_mode == "full":
            return self.robot_state_dim + self.task.observation_dim
        return self.robot_state_dim

    @property
    def observation_dim(self) -> int:
        return self.state_dim

    def observation_names(self) -> list[str]:
        names: list[str] = []
        for name, robot in self.robots.items():
            names.extend(f"{name}.qpos.{joint}" for joint in robot.spec.joints)
            names.extend(f"{name}.qvel.{joint}" for joint in robot.spec.joints)
            names.extend(f"{name}.tcp.position.{axis}" for axis in "xyz")
            names.extend(f"{name}.tcp.quaternion.{axis}" for axis in "wxyz")
            names.append(f"{name}.gripper.opening")
        if self.observation_mode == "full":
            names.extend(f"task.{index}" for index in range(self.task.observation_dim))
        return names

    def action_names(self) -> list[str]:
        names: list[str] = []
        for name, robot in self.robots.items():
            names.extend(f"{name}.delta.{joint}" for joint in robot.spec.joints)
            names.append(f"{name}.gripper")
        return names

    def action_slice(self, robot_name: str) -> slice:
        """Return the action slice for one robot instance."""

        return self._action_slices[robot_name]

    def _get_obs(self) -> np.ndarray | dict[str, object]:
        parts: list[np.ndarray] = []
        for robot in self.robots.values():
            position, _, quaternion = robot.tcp_pose()
            parts.extend(
                [
                    robot.qpos,
                    robot.qvel,
                    position,
                    quaternion,
                    np.array([robot.gripper_opening]),
                ]
            )
        if self.observation_mode == "full":
            parts.append(self.task.observation())
        state = np.concatenate(parts).astype(np.float32)
        if self.observation_mode != "vision":
            return state
        return {
            "state": state,
            "images": {
                name: self.render_camera(name, *self.image_size).copy()
                for name in self.observation_cameras
            },
        }

    def _task_contact_count(self) -> int:
        """Count distinct finger bodies touching a task object."""

        object_geoms = self.task.object_geom_ids
        finger_geoms = set().union(
            *(robot.finger_geom_ids() for robot in self.robots.values())
        )
        contacting: set[int] = set()
        for contact in self.data.contact[: self.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first in object_geoms and second in finger_geoms:
                contacting.add(int(self.model.geom_bodyid[second]))
            elif second in object_geoms and first in finger_geoms:
                contacting.add(int(self.model.geom_bodyid[first]))
        return len(contacting)

    def _has_task_contact(self) -> bool:
        return self._task_contact_count() > 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray | dict[str, object], dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        for robot in self.robots.values():
            robot.set_home()
        self.task.reset(self.np_random)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)
        self.task.begin_episode()
        self._step_count = 0
        return self._get_obs(), {"step": 0}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray | dict[str, object], float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"expected action shape {self.action_space.shape}, got {action.shape}"
            )
        if not self.action_space.contains(action):
            raise ValueError("action must be finite and lie in [-1, 1]")
        for name, robot in self.robots.items():
            self.action_adapters[name].apply(action[self._action_slices[name]])
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        contact_count = self._task_contact_count()
        result = self.task.update(
            contact=contact_count > 0,
            contact_count=contact_count,
            step_count=self._step_count,
            robots=self.robots,
        )
        truncated = self._step_count >= self.max_steps and not result.terminated
        info = dict(result.info)
        info.setdefault("step", self._step_count)
        return (
            self._get_obs(),
            float(result.reward),
            bool(result.terminated),
            bool(truncated),
            info,
        )

    def contact_forces(self) -> np.ndarray:
        """Return per-contact world-frame force/torque vectors, shape (ncon, 6)."""

        result = np.zeros((self.data.ncon, 6), dtype=np.float64)
        for index, contact in enumerate(self.data.contact[: self.data.ncon]):
            frame = contact.frame.reshape(3, 3)
            local_force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, local_force)
            result[index, :3] = frame.T @ local_force[:3]
            result[index, 3:] = frame.T @ local_force[3:]
        return result

    def camera_names(self) -> list[str]:
        """Return all fixed and robot-mounted camera names."""

        return [
            self.model.camera(index).name
            for index in range(self.model.ncam)
        ]

    def render_camera(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
    ) -> np.ndarray:
        """Render a named camera, independently of ``render_mode``."""

        if camera_name not in self.camera_names():
            raise ValueError(
                f"unknown camera {camera_name!r}; choose from {self.camera_names()}"
            )
        height = self.render_size[0] if height is None else int(height)
        width = self.render_size[1] if width is None else int(width)
        if height <= 0 or width <= 0:
            raise ValueError("render dimensions must be positive")
        renderer = self._renderers.get((height, width))
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderers[(height, width)] = renderer
        renderer.update_scene(self.data, camera=camera_name)
        return renderer.render()

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self.camera_name is None:
                height, width = self.render_size
                renderer = self._renderers.get((height, width))
                if renderer is None:
                    renderer = mujoco.Renderer(
                        self.model, height=height, width=width
                    )
                    self._renderers[(height, width)] = renderer
                renderer.update_scene(self.data)
                return renderer.render()
            return self.render_camera(self.camera_name)
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer

                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        return None

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        if self._viewer is not None:
            self._viewer.close()
            # Let MuJoCo's GLFW thread finish native teardown before shutdown.
            time.sleep(0.05)
            self._viewer = None
