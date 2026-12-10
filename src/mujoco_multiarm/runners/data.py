"""HDF5 episode storage with a stable, inspectable schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .episode import EpisodeRecord


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _dumps(value: Any) -> str:
    return json.dumps(value, default=_json_default, sort_keys=True)


class HDF5Writer:
    """Incrementally write variable-length episodes to one HDF5 file."""

    def __init__(
        self,
        path: str | Path,
        *,
        observation_names: list[str] | None = None,
        action_names: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.observation_names = observation_names
        self.action_names = action_names
        self.metadata = dict(metadata or {})
        self._file: h5py.File | None = None
        self._group: h5py.Group | None = None
        self._datasets: dict[str, h5py.Dataset] = {}
        self._image_datasets: dict[str, h5py.Dataset] = {}
        self._episode_index = 0
        self._steps = 0

    def __enter__(self) -> HDF5Writer:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.path, "w")
        self._file.attrs["format_version"] = 2
        self._file.attrs["metadata"] = _dumps(self.metadata)
        if self.observation_names is not None:
            self._file.attrs["observation_names"] = _dumps(self.observation_names)
        if self.action_names is not None:
            self._file.attrs["action_names"] = _dumps(self.action_names)
        return self

    def start_episode(
        self,
        observation_dim: int,
        action_dim: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._file is None:
            raise RuntimeError("HDF5Writer must be used as a context manager")
        self._group = self._file.create_group(
            f"episodes/episode_{self._episode_index:05d}"
        )
        self._group.attrs["metadata"] = _dumps(dict(metadata or {}))
        self._steps = 0
        self._datasets = {}
        self._image_datasets = {}
        for name, dim in (("observations", observation_dim), ("actions", action_dim)):
            self._datasets[name] = self._group.create_dataset(
                name,
                shape=(0, dim),
                maxshape=(None, dim),
                dtype=np.float32,
                chunks=(1, dim),
            )
        for name in ("rewards", "terminated", "truncated"):
            self._datasets[name] = self._group.create_dataset(
                name,
                shape=(0,),
                maxshape=(None,),
                dtype=np.float32 if name == "rewards" else bool,
                chunks=(1024,),
            )
        self._datasets["infos"] = self._group.create_dataset(
            "infos",
            shape=(0,),
            maxshape=(None,),
            dtype=h5py.string_dtype("utf-8"),
            chunks=(1024,),
        )
        self._datasets["timestamps"] = self._group.create_dataset(
            "timestamps",
            shape=(0,),
            maxshape=(None,),
            dtype=np.float64,
            chunks=(1024,),
        )

    def _append(self, name: str, value: Any) -> None:
        dataset = self._datasets[name]
        index = dataset.shape[0]
        dataset.resize(index + 1, axis=0)
        dataset[index] = value

    def _append_images(self, images: dict[str, np.ndarray] | None) -> None:
        if not images:
            return
        if self._group is None:
            raise RuntimeError("no active episode")
        if self._image_datasets and set(images) != set(self._image_datasets):
            raise ValueError("camera set must remain constant within an episode")
        for name, image in images.items():
            image = np.asarray(image, dtype=np.uint8)
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"camera {name!r} image must have shape (H, W, 3)")
            if name not in self._image_datasets:
                group = self._group.require_group("images")
                self._image_datasets[name] = group.create_dataset(
                    name,
                    shape=(0, *image.shape),
                    maxshape=(None, *image.shape),
                    dtype=np.uint8,
                    chunks=(1, *image.shape),
                    compression="gzip",
                    compression_opts=1,
                )
            dataset = self._image_datasets[name]
            if tuple(image.shape) != dataset.shape[1:]:
                raise ValueError(f"camera {name!r} image shape changed")
            index = dataset.shape[0]
            dataset.resize(index + 1, axis=0)
            dataset[index] = image

    def add_initial(
        self,
        observation: np.ndarray,
        *,
        timestamp: float | None = None,
        images: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Append the reset observation aligned with the first action."""

        if self._group is None:
            raise RuntimeError("start_episode() must be called before add_initial()")
        if self._datasets["observations"].shape[0] != 0:
            raise ValueError("initial observation has already been added")
        self._append("observations", np.asarray(observation, dtype=np.float32))
        self._append("timestamps", float(timestamp or 0.0))
        self._append_images(images)

    def add_step(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
        *,
        timestamp: float | None = None,
        images: dict[str, np.ndarray] | None = None,
    ) -> None:
        if self._group is None:
            raise RuntimeError("start_episode() must be called before add_step()")
        expected = self._steps + 1
        if self._datasets["observations"].shape[0] != expected:
            raise ValueError(
                "observations must contain the reset state followed by one state "
                "per action; call add_initial() first"
            )
        for name, value in (
            ("observations", np.asarray(observation, dtype=np.float32)),
            ("actions", np.asarray(action, dtype=np.float32)),
            ("rewards", np.float32(reward)),
            ("terminated", bool(terminated)),
            ("truncated", bool(truncated)),
            ("infos", _dumps(info)),
            ("timestamps", float(timestamp or 0.0)),
        ):
            self._append(name, value)
        self._append_images(images)
        self._steps += 1

    def end_episode(self) -> None:
        if self._group is None:
            raise RuntimeError("no active episode")
        self._group.attrs["steps"] = self._steps
        self._episode_index += 1
        self._group = None
        self._datasets = {}
        self._image_datasets = {}

    def add_record(self, record: EpisodeRecord) -> None:
        if not record.actions:
            raise ValueError("cannot write an empty episode")
        if len(record.observations) != len(record.actions) + 1:
            raise ValueError("episode must contain one more observation than actions")
        self.start_episode(
            len(record.observations[0]),
            len(record.actions[0]),
            metadata=record.metadata,
        )
        timestamps = record.timestamps or [
            index * float(record.metadata.get("control_dt", 0.02))
            for index in range(len(record.observations))
        ]
        if len(timestamps) != len(record.observations):
            raise ValueError("timestamps must align with observations")
        for name, frames in record.images.items():
            if len(frames) != len(record.observations):
                raise ValueError(f"camera {name!r} frames must align with observations")

        def images_at(index: int) -> dict[str, np.ndarray] | None:
            frames_by_camera = {
                name: frames[index] for name, frames in record.images.items()
            }
            return frames_by_camera or None

        self.add_initial(
            record.observations[0],
            timestamp=timestamps[0],
            images=images_at(0),
        )
        for index, action in enumerate(record.actions):
            self.add_step(
                record.observations[index + 1],
                action,
                record.rewards[index],
                record.terminated[index],
                record.truncated[index],
                record.infos[index],
                timestamp=timestamps[index + 1],
                images=images_at(index + 1),
            )
        self._group.attrs["success"] = record.success
        self._group.attrs["outcome"] = record.outcome
        self._group.attrs["final_info"] = _dumps(record.final_info)
        self.end_episode()

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def write_episodes(path: str | Path, records: list[EpisodeRecord]) -> None:
    if not records:
        raise ValueError("records must not be empty")
    with HDF5Writer(
        path,
        observation_names=records[0].observation_names,
        action_names=records[0].action_names,
    ) as writer:
        for record in records:
            writer.add_record(record)


def read_episodes(path: str | Path) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    with h5py.File(path, "r") as file:
        observation_names = json.loads(file.attrs.get("observation_names", "[]"))
        action_names = json.loads(file.attrs.get("action_names", "[]"))
        root_metadata = json.loads(file.attrs.get("metadata", "{}"))
        episode_root = file.get("episodes")
        if episode_root is None:
            return records
        for key in sorted(episode_root):
            group = episode_root[key]
            infos = [json.loads(value) for value in group["infos"].asstr()[:]]
            images = {
                name: [np.asarray(frame, dtype=np.uint8) for frame in dataset[:]]
                for name, dataset in group.get("images", {}).items()
            }
            timestamps = (
                [float(value) for value in group["timestamps"][:]]
                if "timestamps" in group
                else []
            )
            records.append(
                EpisodeRecord(
                    observations=[
                        np.asarray(value, dtype=np.float32)
                        for value in group["observations"][:]
                    ],
                    actions=[
                        np.asarray(value, dtype=np.float32)
                        for value in group["actions"][:]
                    ],
                    rewards=[float(value) for value in group["rewards"][:]],
                    terminated=[bool(value) for value in group["terminated"][:]],
                    truncated=[bool(value) for value in group["truncated"][:]],
                    infos=infos,
                    observation_names=observation_names,
                    action_names=action_names,
                    metadata={
                        **root_metadata,
                        **json.loads(group.attrs.get("metadata", "{}")),
                    },
                    images=images,
                    timestamps=timestamps,
                    total_steps=int(group.attrs.get("steps", len(infos))),
                    final_info=json.loads(group.attrs.get("final_info", "{}")),
                )
            )
    return records
