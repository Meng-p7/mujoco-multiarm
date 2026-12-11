"""Optional LeRobot dataset export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import read_episodes


def infer_control_fps(records) -> float:
    """Infer and validate the control rate from episode timestamps/metadata."""

    declared = [
        float(record.metadata["control_fps"])
        for record in records
        if "control_fps" in record.metadata
    ]
    if declared:
        fps = declared[0]
        if fps <= 0.0 or not np.allclose(declared, fps, rtol=1e-9, atol=1e-9):
            raise ValueError("episodes declare inconsistent control_fps values")
    else:
        deltas = []
        for record in records:
            if len(record.timestamps) != len(record.observations):
                raise ValueError("timestamps must align with observations")
            deltas.extend(np.diff(np.asarray(record.timestamps, dtype=np.float64)))
        if not deltas:
            raise ValueError("cannot infer FPS from episodes without time deltas")
        dt = float(np.median(deltas))
        if dt <= 0.0:
            raise ValueError("timestamps must be strictly increasing")
        fps = 1.0 / dt

    expected_dt = 1.0 / fps
    for record in records:
        if len(record.timestamps) != len(record.observations):
            raise ValueError("timestamps must align with observations")
        timestamps = np.asarray(record.timestamps, dtype=np.float64)
        if len(timestamps) > 1 and not np.allclose(
            np.diff(timestamps), expected_dt, rtol=1e-6, atol=1e-9
        ):
            raise ValueError(f"timestamp cadence does not match control_fps={fps:g}")
    return fps


def export_lerobot(
    source: str | Path,
    *,
    repo_id: str,
    root: str | Path | None = None,
    fps: int | None = None,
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
    source_fps = infer_control_fps(records)
    if fps is None:
        rounded_fps = round(source_fps)
        if rounded_fps <= 0 or not np.isclose(source_fps, rounded_fps):
            raise ValueError(
                f"inferred control FPS {source_fps:g} is not an integer; "
                "pass an explicit integer --fps"
            )
        export_fps = int(rounded_fps)
    else:
        if int(fps) != fps or fps <= 0:
            raise ValueError("fps must be a positive integer")
        export_fps = int(fps)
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
        fps=export_fps,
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
