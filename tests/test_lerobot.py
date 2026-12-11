import numpy as np
import pytest

from mujoco_multiarm.runners import make_env
from mujoco_multiarm.runners.data import write_episodes
from mujoco_multiarm.runners.episode import run_episode
from mujoco_multiarm.runners.lerobot import export_lerobot
from mujoco_multiarm.runners.policies import RandomPolicy

pytest.importorskip("lerobot.datasets")


def test_lerobot_export_writes_dataset(tmp_path) -> None:
    env = make_env("yam", "peg_insert", max_steps=3, frame_skip=1)
    try:
        record = run_episode(
            env,
            RandomPolicy(seed=7),
            seed=7,
            cameras=env.camera_names(),
            image_size=(32, 48),
        )
    finally:
        env.close()
    source = tmp_path / "episodes.hdf5"
    write_episodes(source, [record])
    root = tmp_path / "lerobot"
    dataset = export_lerobot(
        source,
        repo_id="test/mujoco_multiarm",
        root=root,
    )
    assert dataset.num_episodes == 1
    assert dataset.meta.info.fps == 500
    assert (root / "meta" / "info.json").is_file()
    features = dataset.meta.features
    assert "observation.images.overhead_cam" in features
    assert "observation.images.i2rt_yam_wrist_cam" in features
    assert "simulation_time" in features

    overridden = export_lerobot(
        source,
        repo_id="test/mujoco_multiarm_override",
        root=tmp_path / "lerobot_override",
        fps=25,
    )
    assert overridden.meta.info.fps == 25


def test_lerobot_visual_export_has_only_proprioceptive_state(tmp_path) -> None:
    env = make_env(
        "piper",
        "pick_place",
        max_steps=2,
        frame_skip=1,
        observation_mode="vision",
        image_size=(16, 24),
    )
    try:
        record = run_episode(env, RandomPolicy(seed=2), seed=2)
    finally:
        env.close()
    source = tmp_path / "vision.hdf5"
    write_episodes(source, [record])
    dataset = export_lerobot(
        source,
        repo_id="test/mujoco_multiarm_vision",
        root=tmp_path / "lerobot_vision",
    )

    assert dataset.num_episodes == 1
    assert dataset.num_frames == 2
    assert dataset.meta.info.fps == 500
    features = dataset.meta.features
    assert features["observation.state"]["shape"] == (20,)
    assert features["action"]["shape"] == (7,)
    assert features["observation.images.overhead_cam"]["shape"] == (16, 24, 3)
    assert features["observation.images.piper_wrist_cam"]["shape"] == (16, 24, 3)
    assert not any("object" in key or "target" in key for key in features)
    assert np.asarray(record.observations).shape == (3, 20)
