"""Optional LeRobot ACT inference with visual observations and temporal ensembling."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .policies import Observation

ENSEMBLE_DIRECTIONS = ("oldest", "newest")


class TemporalEnsembler:
    """Fuse predictions for the current action from the last window of chunks."""

    def __init__(
        self,
        chunk_size: int,
        action_dim: int,
        coeff: float = 0.01,
        *,
        direction: str = "oldest",
        window_size: int | None = None,
    ) -> None:
        if chunk_size <= 0 or action_dim <= 0:
            raise ValueError("chunk_size and action_dim must be positive")
        if not np.isfinite(coeff) or coeff < 0.0:
            raise ValueError("coeff must be finite and non-negative")
        if direction not in ENSEMBLE_DIRECTIONS:
            raise ValueError(f"direction must be one of {ENSEMBLE_DIRECTIONS}")
        window = chunk_size if window_size is None else window_size
        if not 1 <= window <= chunk_size:
            raise ValueError("window_size must be in [1, chunk_size]")
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.coeff = float(coeff)
        self.direction = direction
        self.weights = np.exp(-self.coeff * np.arange(window))
        self._chunks: deque[np.ndarray] = deque(maxlen=window)

    def reset(self) -> None:
        self._chunks.clear()

    def update(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.shape != (self.chunk_size, self.action_dim):
            raise ValueError(
                f"expected chunk shape {(self.chunk_size, self.action_dim)}, "
                f"got {chunk.shape}"
            )
        self._chunks.append(chunk.copy())
        weighted = np.zeros(self.action_dim, dtype=np.float32)
        weight_sum = 0.0
        for index, previous in enumerate(self._chunks):
            lag = len(self._chunks) - 1 - index
            rank = index if self.direction == "oldest" else lag
            weight = float(self.weights[rank])
            weighted += weight * previous[lag]
            weight_sum += weight
        return weighted / weight_sum


class ACTPolicy:
    """Load an ACT checkpoint without importing Torch/LeRobot at module import."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cpu",
        temporal_ensemble: bool = True,
        ensemble_coeff: float = 0.01,
        ensemble_direction: str = "oldest",
        ensemble_window: int | None = None,
        n_action_steps: int | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = str(device)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.ensemble_coeff = float(ensemble_coeff)
        self.ensemble_direction = ensemble_direction
        self.ensemble_window = ensemble_window
        self.n_action_steps = n_action_steps
        self.action_space = None
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None
        self.torch = None
        self.input_features: set[str] = set()
        self._queue: deque[np.ndarray] = deque()
        self._ensembler: TemporalEnsembler | None = None
        # Load the optional native stack before the first EGL render, not in act().
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        try:
            import torch
            from lerobot.policies.act.configuration_act import ACTConfig
            from lerobot.policies.act.modeling_act import ACTPolicy as LeRobotACTPolicy
            from lerobot.policies.factory import make_pre_post_processors
        except ImportError as exc:
            raise ImportError(
                "ACTPolicy requires the optional LeRobot environment: "
                "`pixi install -e lerobot`"
            ) from exc

        self.torch = torch
        if not self.checkpoint.is_dir():
            raise FileNotFoundError(
                f"ACT checkpoint directory not found: {self.checkpoint}"
            )
        config = ACTConfig.from_pretrained(self.checkpoint, local_files_only=True)
        config.device = self.device
        if self.temporal_ensemble and self.ensemble_window is None:
            self.ensemble_window = config.chunk_size
        # The checkpoint contains the backbone; inference needs no ImageNet download.
        config.pretrained_backbone_weights = None
        if self.n_action_steps is not None:
            if not 0 < self.n_action_steps <= config.chunk_size:
                raise ValueError("n_action_steps must be in [1, chunk_size]")
            config.n_action_steps = int(self.n_action_steps)
        self.policy = LeRobotACTPolicy.from_pretrained(
            self.checkpoint, config=config, local_files_only=True, strict=True
        )
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=self.checkpoint,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        expected = set(config.input_features or {})
        allowed = {
            "observation.state",
            "observation.images.overhead_cam",
            "observation.images.piper_wrist_cam",
        }
        if expected != allowed:
            raise ValueError(
                f"ACT checkpoint requires state and both cameras: {expected}"
            )
        self.input_features = expected

    def reset(self, observation_space, action_space) -> None:
        config = self.policy.config
        if action_space.shape != tuple(config.output_features["action"].shape):
            raise ValueError("action space does not match ACT checkpoint")
        self.action_space = action_space
        self._queue.clear()
        self._ensembler = (
            TemporalEnsembler(
                config.chunk_size,
                action_space.shape[0],
                self.ensemble_coeff,
                direction=self.ensemble_direction,
                window_size=self.ensemble_window,
            )
            if self.temporal_ensemble
            else None
        )
        self.policy.reset()

    def _model_batch(self, observation: Observation) -> dict[str, Any]:
        if not isinstance(observation, Mapping):
            raise ValueError("ACTPolicy requires a vision observation mapping")
        if "state" not in observation or "images" not in observation:
            raise ValueError("vision observation must contain 'state' and 'images'")
        torch = self.torch
        assert torch is not None
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != tuple(
            self.policy.config.input_features["observation.state"].shape
        ):
            raise ValueError("robot state has the wrong shape for this ACT checkpoint")
        batch: dict[str, Any] = {"observation.state": torch.as_tensor(state)}
        images = observation["images"]
        if not isinstance(images, Mapping):
            raise ValueError("observation['images'] must be a camera mapping")
        expected_images = {
            key.removeprefix("observation.images.")
            for key in self.input_features
            if key.startswith("observation.images.")
        }
        if set(images) != expected_images:
            raise ValueError(
                f"expected cameras {sorted(expected_images)}, got {sorted(images)}"
            )
        for camera, image in images.items():
            array = np.asarray(image)
            if array.ndim != 3 or array.shape[-1] != 3:
                raise ValueError(f"camera {camera!r} must have shape (H, W, 3)")
            if array.dtype != np.uint8:
                raise ValueError(f"camera {camera!r} must have dtype uint8")
            key = f"observation.images.{camera}"
            chw = np.transpose(array, (2, 0, 1))
            if chw.shape != tuple(self.policy.config.input_features[key].shape):
                raise ValueError(
                    f"camera {camera!r} has the wrong checkpoint resolution"
                )
            batch[key] = torch.from_numpy(chw.copy()).to(dtype=torch.float32) / 255.0
        return batch

    def _postprocess_action(self, action: np.ndarray) -> np.ndarray:
        torch = self.torch
        assert torch is not None and self.postprocessor is not None
        tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        processed = self.postprocessor(tensor.unsqueeze(0))
        return processed.detach().cpu().numpy()[0]

    def act(self, observation: Observation) -> np.ndarray:
        if self.action_space is None:
            raise RuntimeError("reset() must be called before act()")
        torch = self.torch
        assert torch is not None
        if self._ensembler is None and self._queue:
            normalized = self._queue.popleft()
        else:
            batch = self.preprocessor(self._model_batch(observation))
            with torch.inference_mode():
                chunk = self.policy.predict_action_chunk(batch)
            normalized = chunk.detach().cpu().numpy()[0]
            if self._ensembler is not None:
                normalized = self._ensembler.update(normalized)
            else:
                steps = int(self.policy.config.n_action_steps)
                self._queue.extend(normalized[index] for index in range(steps))
                normalized = self._queue.popleft()
        action = self._postprocess_action(normalized)
        return np.clip(action, self.action_space.low, self.action_space.high).astype(
            np.float32
        )
