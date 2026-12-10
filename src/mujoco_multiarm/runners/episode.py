"""Episode rollout and result records."""

from __future__ import annotations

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


def run_episode(
    env,
    policy: Policy,
    *,
    seed: int = 0,
    record: bool = True,
    metadata: dict[str, Any] | None = None,
) -> EpisodeRecord:
    observation, info = env.reset(seed=seed)
    policy.reset(env.observation_space, env.action_space)
    result = EpisodeRecord(
        observation_names=env.observation_names(),
        action_names=env.action_names(),
        metadata=dict(metadata or {}),
    )
    if record:
        result.observations.append(np.asarray(observation, dtype=np.float32).copy())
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
        if terminated or truncated:
            break
    return result
