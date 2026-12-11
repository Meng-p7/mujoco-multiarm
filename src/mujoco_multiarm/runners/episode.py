"""Episode rollout and result records."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .policies import Policy


@dataclass
class EpisodeRecord:
    observations: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    terminated: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)
    infos: list[dict[str, Any]] = field(default_factory=list)
    observation_names: list[str] = field(default_factory=list)
    action_names: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    images: dict[str, list[np.ndarray]] = field(default_factory=dict)
    timestamps: list[float] = field(default_factory=list)
    total_steps: int = 0
    final_info: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        info = self.final_info or (self.infos[-1] if self.infos else {})
        return bool(info.get("success", False))

    @property
    def steps(self) -> int:
        return self.total_steps or len(self.actions)

    @property
    def outcome(self) -> str:
        info = self.final_info or (self.infos[-1] if self.infos else {})
        if info.get("success", False):
            return "success"
        if info.get("dropped", False):
            return "dropped"
        return "timeout"

    @property
    def failure_reason(self) -> str | None:
        info = self.final_info or (self.infos[-1] if self.infos else {})
        reason = info.get("failure_reason")
        return None if reason is None else str(reason)


def run_episode(
    env,
    policy: Policy,
    *,
    seed: int = 0,
    record: bool = True,
    metadata: dict[str, Any] | None = None,
    cameras: list[str] | None = None,
    image_size: tuple[int, int] = (240, 320),
) -> EpisodeRecord:
    observation, info = env.reset(seed=seed)
    policy.reset(env.observation_space, env.action_space)
    result = EpisodeRecord(
        observation_names=env.observation_names(),
        action_names=env.action_names(),
        metadata=dict(metadata or {}),
    )
    if cameras:
        unknown = set(cameras) - set(env.camera_names())
        if unknown:
            raise ValueError(f"unknown cameras: {sorted(unknown)}")
        result.images = {name: [] for name in cameras}
    render_human = env.render_mode == "human"
    render_period = 1.0 / float(env.metadata.get("render_fps", 60))

    def capture() -> None:
        if not record:
            return
        result.timestamps.append(float(env.data.time))
        for name in result.images:
            result.images[name].append(
                env.render_camera(name, image_size[0], image_size[1]).copy()
            )

    if record:
        result.observations.append(np.asarray(observation, dtype=np.float32).copy())
        capture()
    while True:
        action = np.asarray(policy.act(observation), dtype=np.float32)
        next_observation, reward, terminated, truncated, info = env.step(action)
        result.total_steps += 1
        result.final_info = dict(info)
        if record:
            result.observations.append(
                np.asarray(next_observation, dtype=np.float32).copy()
            )
            result.actions.append(action.copy())
            result.rewards.append(float(reward))
            result.terminated.append(bool(terminated))
            result.truncated.append(bool(truncated))
            result.infos.append(dict(info))
            capture()
        if render_human:
            env.render()
            viewer = getattr(env, "_viewer", None)
            if viewer is not None and not viewer.is_running():
                break
            time.sleep(render_period)
        if terminated or truncated:
            break
    return result


def replay_episode(
    env,
    record: EpisodeRecord,
    *,
    render: bool = False,
    seed: int | None = None,
    cameras: list[str] | None = None,
    image_size: tuple[int, int] = (240, 320),
) -> EpisodeRecord:
    """Replay recorded actions and return the trajectory actually produced."""

    observation, _ = env.reset(seed=seed)
    result = EpisodeRecord(
        observation_names=env.observation_names(),
        action_names=env.action_names(),
        metadata={"replay_of": dict(record.metadata)},
        images={name: [] for name in cameras or []},
    )

    def capture() -> None:
        result.timestamps.append(float(env.data.time))
        for name in result.images:
            result.images[name].append(
                env.render_camera(name, image_size[0], image_size[1]).copy()
            )

    result.observations.append(np.asarray(observation, dtype=np.float32).copy())
    capture()
    for action in record.actions:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != env.action_space.shape:
            raise ValueError(
                f"recorded action shape {action.shape} does not match "
                f"environment action shape {env.action_space.shape}"
            )
        next_observation, reward, terminated, truncated, info = env.step(action)
        result.observations.append(
            np.asarray(next_observation, dtype=np.float32).copy()
        )
        result.actions.append(action.copy())
        result.rewards.append(float(reward))
        result.terminated.append(bool(terminated))
        result.truncated.append(bool(truncated))
        result.infos.append(dict(info))
        result.final_info = dict(info)
        result.total_steps += 1
        capture()
        if render:
            env.render()
        if terminated or truncated:
            break
    return result
