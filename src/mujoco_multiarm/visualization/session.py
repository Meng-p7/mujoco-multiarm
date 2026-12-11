"""GUI-independent simulation session used by the visual console."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..runners import load_policy, make_env


class ConsoleSession:
    """Own one environment/policy pair and expose simple controls."""

    def __init__(
        self,
        robot: str | Sequence[str],
        task: str,
        *,
        policy: str = "expert",
        seed: int = 0,
        max_steps: int | None = None,
        image_size: tuple[int, int] = (240, 320),
    ) -> None:
        self.robot = robot
        self.task = task
        self.policy_name = policy
        self.seed = int(seed)
        self.max_steps = max_steps
        self.image_size = image_size
        self.env = None
        self.policy = None
        self.observation = None
        self.running = False
        self.episode_done = False
        self.step_count = 0
        self.last_info: dict = {}
        self.tcp_trajectory: dict[str, list[np.ndarray]] = {}
        self._active_robot: str | Sequence[str] | None = None
        self._active_task: str | None = None
        self.reset()

    def reset(self) -> None:
        rebuild = (
            self.env is None
            or self._active_robot != self.robot
            or self._active_task != self.task
        )
        if rebuild:
            self.close()
            self.env = make_env(
                self.robot,
                self.task,
                max_steps=self.max_steps,
                render_mode="rgb_array",
            )
            try:
                self.policy = load_policy(
                    self.policy_name, self.env, seed=self.seed
                )
            except Exception:
                self.env.close()
                self.env = None
                raise
            self._active_robot = self.robot
            self._active_task = self.task
        assert self.env is not None and self.policy is not None
        self.observation, self.last_info = self.env.reset(seed=self.seed)
        self.policy.reset(self.env.observation_space, self.env.action_space)
        self.running = False
        self.episode_done = False
        self.step_count = 0
        self.tcp_trajectory = {name: [] for name in self.env.robots}
        self._record_tcp()

    def start(self) -> None:
        if self.episode_done:
            raise RuntimeError("episode finished; reset before stepping")
        self.running = True

    def pause(self) -> None:
        self.running = False

    def toggle(self) -> None:
        if self.episode_done:
            raise RuntimeError("episode finished; reset before stepping")
        self.running = not self.running

    def _record_tcp(self) -> None:
        for name, robot in self.env.robots.items():
            self.tcp_trajectory[name].append(robot.tcp_pose()[0].copy())

    def step(self) -> bool:
        """Advance one control step; return False when the episode is done."""

        if self.env is None or self.observation is None:
            raise RuntimeError("session has not been reset")
        if self.episode_done:
            raise RuntimeError("episode finished; reset before stepping")
        action = np.asarray(self.policy.act(self.observation), dtype=np.float32)
        (
            self.observation,
            _,
            terminated,
            truncated,
            self.last_info,
        ) = self.env.step(action)
        self.step_count += 1
        self._record_tcp()
        if terminated or truncated:
            self.running = False
            self.episode_done = True
            return False
        return True

    def camera_names(self) -> list[str]:
        return self.env.camera_names()

    def render_camera(
        self,
        name: str,
        height: int | None = None,
        width: int | None = None,
    ) -> np.ndarray:
        height = self.image_size[0] if height is None else int(height)
        width = self.image_size[1] if width is None else int(width)
        return self.env.render_camera(name, height, width)

    def robot_state(self) -> list[dict]:
        states = []
        for name, robot in self.env.robots.items():
            position, _, quaternion = robot.tcp_pose()
            states.append(
                {
                    "name": name,
                    "joint_names": list(robot.spec.joints),
                    "qpos": robot.qpos,
                    "qvel": robot.qvel,
                    "tcp_position": position,
                    "tcp_quaternion": quaternion,
                    "gripper_opening": robot.gripper_opening,
                }
            )
        return states

    def close(self) -> None:
        self.running = False
        if self.env is not None:
            self.env.close()
            self.env = None
        self.policy = None
        self.observation = None
        self.episode_done = False
        self._active_robot = None
        self._active_task = None
