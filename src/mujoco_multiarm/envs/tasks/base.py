"""Task interfaces and shared result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TaskResult:
    reward: float
    terminated: bool
    info: dict[str, Any] = field(default_factory=dict)


class ManipulationTask:
    """Base class for task-specific objects, rewards, and success criteria."""

    object_names: tuple[str, ...] = ()

    def cache_ids(self, model, data) -> None:
        raise NotImplementedError

    def reset(self, np_random: np.random.Generator) -> None:
        raise NotImplementedError

    def begin_episode(self) -> None:
        """Called after reset settling and before the first policy action."""

    def update(
        self,
        *,
        contact: bool,
        step_count: int,
        robots=None,
        contact_count: int | None = None,
    ) -> TaskResult:
        raise NotImplementedError

    def observation(self) -> np.ndarray:
        raise NotImplementedError

    def episode_metadata(self) -> dict[str, Any]:
        """Return non-observation details to persist with a trajectory."""

        return {}

    @property
    def observation_dim(self) -> int:
        raise NotImplementedError
