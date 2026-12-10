"""Optional LeRobot dataset export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import read_episodes


def export_lerobot(
    source: str | Path,
    *,
    repo_id: str,
    root: str | Path | None = None,
    fps: int = 25,
    push_to_hub: bool = False,
):
    """Convert an HDF5 episode file to LeRobotDataset v3 format.

    LeRobot is imported only when this function is called, keeping torch and
    dataset dependencies out of the core simulation environment.
    """

    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise ImportError(
            "LeRobot export requires the optional dependency: `pixi install -e lerobot`"
        ) from exc

    records = read_episodes(source)
    if not records:
        raise ValueError("source dataset contains no episodes")
    observation_dim = len(records[0].observations[0])
    action_dim = len(records[0].actions[0])
    camera_shapes = {
        name: tuple(frames[0].shape) for name, frames in records[0].images.items()
    }
    for record in records[1:]:
        if len(record.observations[0]) != observation_dim:
            raise ValueError("all episodes must have the same observation dimension")
        if len(record.actions[0]) != action_dim:
            raise ValueError("all episodes must have the same action dimension")
        shapes = {
            name: tuple(frames[0].shape) for name, frames in record.images.items()
        }
        if shapes != camera_shapes:
            raise ValueError("all episodes must have the same cameras and image shapes")
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (observation_dim,),
            "names": records[0].observation_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": records[0].action_names,
        },
    }
    for name, shape in camera_shapes.items():
        features[f"observation.images.{name}"] = {
            "dtype": "image",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }
    if all(len(record.timestamps) == len(record.observations) for record in records):
        features["simulation_time"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["seconds"],
        }
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=str(root) if root is not None else None,
        features=features,
        use_videos=False,
    )
    for record in records:
        for index, action in enumerate(record.actions):
            frame = {
                "observation.state": record.observations[index],
                "action": action,
                "task": str(record.metadata.get("task", "manipulation")),
            }
            for name in camera_shapes:
                frame[f"observation.images.{name}"] = record.images[name][index]
            if "simulation_time" in features:
                frame["simulation_time"] = np.asarray(
                    [record.timestamps[index]], dtype=np.float32
                )
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()
    if push_to_hub:
        dataset.push_to_hub()
    return dataset
