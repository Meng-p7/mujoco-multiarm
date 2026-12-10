"""Gymnasium wrappers for delay, noise, and domain randomization."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np


class ActionDelayWrapper(gym.Wrapper):
    """Delay policy actions by a fixed number of environment steps."""

    def __init__(self, env: gym.Env, delay_steps: int = 1) -> None:
        super().__init__(env)
        if delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")
        self.delay_steps = int(delay_steps)
        self._actions: deque[np.ndarray] = deque()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._actions.clear()
        for _ in range(self.delay_steps):
            self._actions.append(np.zeros(self.action_space.shape, dtype=np.float32))
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        self._actions.append(np.asarray(action, dtype=np.float32).copy())
        delayed = self._actions.popleft()
        return self.env.step(delayed)


class ObservationNoiseWrapper(gym.ObservationWrapper):
    """Add zero-mean Gaussian noise to vector observations."""

    def __init__(
        self,
        env: gym.Env,
        noise_std: float | np.ndarray = 0.0,
        clip: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(env)
        self.noise_std = np.asarray(noise_std, dtype=np.float64)
        if np.any(self.noise_std < 0):
            raise ValueError("noise_std must be non-negative")
        self.clip = clip

    def _noisy(self, observation: np.ndarray) -> np.ndarray:
        noise = self.np_random.normal(size=observation.shape) * self.noise_std
        result = np.asarray(observation, dtype=np.float64) + noise
        if self.clip is not None:
            result = np.clip(result, self.clip[0], self.clip[1])
        return result.astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        return self._noisy(observation), info

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return self._noisy(observation)


class DomainRandomizationWrapper(gym.Wrapper):
    """Randomize a bounded set of MuJoCo physics parameters on every reset."""

    def __init__(
        self,
        env: gym.Env,
        *,
        friction_range: tuple[float, float] = (0.6, 1.4),
        damping_range: tuple[float, float] = (0.8, 1.2),
        mass_range: tuple[float, float] = (0.9, 1.1),
    ) -> None:
        super().__init__(env)
        for name, value in (
            ("friction_range", friction_range),
            ("damping_range", damping_range),
            ("mass_range", mass_range),
        ):
            if len(value) != 2 or value[0] <= 0 or value[1] < value[0]:
                raise ValueError(f"{name} must be an increasing positive pair")
        self.friction_range = friction_range
        self.damping_range = damping_range
        self.mass_range = mass_range
        model = self.unwrapped.model
        self._base_friction = model.geom_friction.copy()
        self._base_damping = model.dof_damping.copy()
        self._base_mass = model.body_mass.copy()
        self._base_inertia = model.body_inertia.copy()

    def _randomize(self) -> None:
        model = self.unwrapped.model
        friction_scale = self.np_random.uniform(*self.friction_range)
        damping_scale = self.np_random.uniform(*self.damping_range)
        mass_scale = self.np_random.uniform(*self.mass_range)
        model.geom_friction[:] = self._base_friction
        model.geom_friction[:, 0] *= friction_scale
        model.dof_damping[:] = self._base_damping * damping_scale
        model.body_mass[:] = self._base_mass * mass_scale
        model.body_inertia[:] = self._base_inertia * mass_scale

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self._randomize()
        return self.env.reset(seed=seed, options=options)
