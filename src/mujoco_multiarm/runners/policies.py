"""Loose policy interfaces; torch and training frameworks remain optional."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any, Protocol, runtime_checkable

import numpy as np

Observation = np.ndarray | Mapping[str, Any]


@runtime_checkable
class Policy(Protocol):
    def reset(self, observation_space, action_space) -> None: ...

    def act(self, observation: Observation) -> np.ndarray: ...


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.action_space = None

    def reset(self, observation_space, action_space) -> None:
        self.action_space = action_space
        self._rng = np.random.default_rng(self.seed)

    def act(self, observation: Observation) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=self.action_space.shape).astype(
            np.float32
        )


class ExpertPolicy:
    """Adapt a step-indexed scripted expert to the stateless Policy protocol."""

    def __init__(self, expert) -> None:
        self.expert = expert
        self._step = 0

    def reset(self, observation_space, action_space) -> None:
        self._step = 0
        self.expert.reset()

    def act(self, observation: Observation) -> np.ndarray:
        action = self.expert.predict(self._step)
        self._step += 1
        return action


class CallablePolicy:
    def __init__(self, fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.fn = fn

    def reset(self, observation_space, action_space) -> None:
        self.observation_space = observation_space
        self.action_space = action_space

    def act(self, observation: Observation) -> np.ndarray:
        action = np.asarray(self.fn(observation), dtype=np.float32)
        return np.clip(action, self.action_space.low, self.action_space.high)


class ChunkedPolicy:
    """Execute an ACT-style policy that returns an action chunk."""

    def __init__(self, policy: Callable[[np.ndarray], np.ndarray]) -> None:
        self.policy = policy
        self._actions: deque[np.ndarray] = deque()

    def reset(self, observation_space, action_space) -> None:
        self.action_space = action_space
        self._actions.clear()

    def act(self, observation: Observation) -> np.ndarray:
        if not self._actions:
            chunk = np.asarray(self.policy(observation), dtype=np.float32)
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.ndim != 2 or chunk.shape[1] != self.action_space.shape[0]:
                raise ValueError(
                    "action chunk must have shape (chunk, action_dim) or (action_dim,)"
                )
            self._actions.extend(chunk)
        return np.clip(
            self._actions.popleft(), self.action_space.low, self.action_space.high
        )


class TorchPolicy:
    """Load a caller-provided torch policy with a lazy torch import."""

    def __init__(
        self,
        checkpoint: str,
        model_factory: Callable[[int, int], object],
        *,
        device: str = "cpu",
    ) -> None:
        self.checkpoint = checkpoint
        self.model_factory = model_factory
        self.device = device
        self.model = None

    def reset(self, observation_space, action_space) -> None:
        import torch

        self.torch = torch
        self.action_space = action_space
        self.model = self.model_factory(
            observation_space.shape[0], action_space.shape[0]
        )
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def act(self, observation: Observation) -> np.ndarray:
        import torch

        with torch.no_grad():
            tensor = torch.as_tensor(
                observation, dtype=torch.float32, device=self.device
            )
            action = self.model(tensor)
            if isinstance(action, tuple):
                action = action[0]
            action = action.detach().cpu().numpy()
        return np.clip(action, self.action_space.low, self.action_space.high).astype(
            np.float32
        )


class PolicyRegistry:
    """Named policy factories for ACT, PPO, or custom user policies."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., Policy]] = {}

    def register(self, name: str, factory: Callable[..., Policy]) -> None:
        self._factories[name] = factory

    def create(self, name: str, **kwargs) -> Policy:
        if name not in self._factories:
            raise KeyError(f"policy {name!r} is not registered")
        return self._factories[name](**kwargs)


def load_policy(
    name: str,
    env,
    *,
    seed: int = 0,
    device: str = "cpu",
    temporal_ensemble: bool = True,
    ensemble_coeff: float = 0.01,
    n_action_steps: int | None = None,
) -> Policy:
    """Create a built-in policy or load ``module:factory(env)``."""

    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "expert":
        from .cli import expert_from_env

        return ExpertPolicy(expert_from_env(env))
    if name.startswith("act:"):
        from .act import ACTPolicy

        checkpoint = name.split(":", 1)[1]
        if not checkpoint:
            raise ValueError("act: policy requires a checkpoint path")
        return ACTPolicy(
            checkpoint,
            device=device,
            temporal_ensemble=temporal_ensemble,
            ensemble_coeff=ensemble_coeff,
            n_action_steps=n_action_steps,
        )
    if ":" not in name:
        raise ValueError(
            f"unknown policy {name!r}; use random, expert, act:<checkpoint>, "
            "or module:factory"
        )
    module_name, factory_name = name.split(":", 1)
    factory = getattr(import_module(module_name), factory_name)
    policy = factory(env)
    if not isinstance(policy, Policy):
        raise TypeError("policy factory must return an object with reset() and act()")
    return policy
