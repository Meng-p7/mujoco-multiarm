import numpy as np
import pytest
from gymnasium.spaces import Box

from mujoco_multiarm.runners import make_env
from mujoco_multiarm.runners.data import read_episodes, write_episodes
from mujoco_multiarm.runners.episode import replay_episode, run_episode
from mujoco_multiarm.runners.evaluation import evaluate
from mujoco_multiarm.runners.policies import (
    ChunkedPolicy,
    PolicyRegistry,
    RandomPolicy,
    load_policy,
)


def make_short_env():
    return make_env("yam", "peg_insert", max_steps=3, frame_skip=1)


def test_episode_record_has_aligned_trajectory() -> None:
    env = make_short_env()
    try:
        record = run_episode(env, RandomPolicy(seed=4), seed=4)
        assert record.steps == 3
        assert len(record.observations) == 4
        assert len(record.actions) == 3
        assert len(record.rewards) == 3
        assert len(record.infos) == 3
        assert record.final_info["step"] == 3
        assert record.outcome == "timeout"
    finally:
        env.close()


def test_hdf5_roundtrip(tmp_path) -> None:
    env = make_short_env()
    try:
        record = run_episode(env, RandomPolicy(seed=5), seed=5)
    finally:
        env.close()
    path = tmp_path / "episodes.hdf5"
    write_episodes(path, [record])
    loaded = read_episodes(path)
    assert len(loaded) == 1
    assert loaded[0].steps == 3
    assert loaded[0].observation_names == record.observation_names
    assert loaded[0].action_names == record.action_names
    assert np.allclose(loaded[0].actions, np.stack(record.actions))
    assert np.allclose(loaded[0].rewards, record.rewards)
    assert loaded[0].infos[-1]["step"] == 3


def test_synchronized_images_and_timestamps_roundtrip(tmp_path) -> None:
    env = make_env("piper", "peg_insert", max_steps=2, frame_skip=1)
    try:
        record = run_episode(
            env,
            RandomPolicy(seed=8),
            seed=8,
            cameras=env.camera_names(),
            image_size=(32, 48),
        )
    finally:
        env.close()
    assert set(record.images) == {"overhead_cam", "piper_wrist_cam"}
    assert len(record.timestamps) == len(record.observations) == 3
    assert record.timestamps[1] > record.timestamps[0]
    for frames in record.images.values():
        assert len(frames) == 3
        assert frames[0].shape == (32, 48, 3)
        assert frames[0].dtype == np.uint8

    path = tmp_path / "images.hdf5"
    write_episodes(path, [record])
    loaded = read_episodes(path)[0]
    assert len(loaded.observations) == len(loaded.actions) + 1
    assert np.allclose(loaded.timestamps, record.timestamps)
    assert np.array_equal(
        loaded.images["overhead_cam"][0], record.images["overhead_cam"][0]
    )
    assert loaded.final_info["step"] == 2


def test_replay_reproduces_recorded_actions() -> None:
    env = make_short_env()
    try:
        record = run_episode(env, RandomPolicy(seed=9), seed=9)
    finally:
        env.close()
    replay_env = make_short_env()
    try:
        replayed = replay_episode(replay_env, record, seed=9)
    finally:
        replay_env.close()
    assert replayed.steps == record.steps
    assert np.allclose(replayed.actions, np.stack(record.actions))
    assert np.allclose(replayed.observations, np.stack(record.observations))
    assert replayed.outcome == record.outcome


def test_load_policy_supports_builtin_and_custom_factory(tmp_path, monkeypatch) -> None:
    env = make_short_env()
    try:
        assert isinstance(load_policy("random", env, seed=1), RandomPolicy)
        module_path = tmp_path / "custom_policy.py"
        module_path.write_text(
            "from mujoco_multiarm.runners.policies import RandomPolicy\n"
            "def create(env):\n"
            "    return RandomPolicy(seed=3)\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        policy = load_policy("custom_policy:create", env)
        policy.reset(env.observation_space, env.action_space)
        assert policy.act(env.reset(seed=0)[0]).shape == env.action_space.shape
    finally:
        env.close()


def test_evaluate_summary_with_random_policy() -> None:
    report = evaluate(
        make_short_env,
        lambda env: RandomPolicy(seed=1),
        episodes=2,
        seed_start=10,
    )
    assert report["episodes"] == 2
    assert report["successes"] == 0
    assert report["success_rate"] == 0.0
    assert report["outcomes"] == {"timeout": 2}
    assert all(item["steps"] == 3 for item in report["results"])


def test_chunked_policy_replays_action_chunk() -> None:
    policy = ChunkedPolicy(
        lambda observation: np.stack(
            [np.full(3, 0.1), np.full(3, 0.2), np.full(3, 0.3)]
        )
    )
    policy.reset(None, Box(-1.0, 1.0, (3,)))
    actions = [policy.act(np.zeros(3)) for _ in range(3)]
    assert np.allclose(actions, [[0.1] * 3, [0.2] * 3, [0.3] * 3])


def test_policy_registry_creates_named_policy() -> None:
    registry = PolicyRegistry()
    registry.register("random", RandomPolicy)
    policy = registry.create("random", seed=2)
    policy.reset(None, Box(-1.0, 1.0, (2,)))
    assert policy.act(np.zeros(2)).shape == (2,)


def test_lerobot_export_writes_dataset(tmp_path) -> None:
    pytest.importorskip("lerobot.datasets")
    from mujoco_multiarm.runners.lerobot import export_lerobot

    env = make_short_env()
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
        fps=25,
    )
    assert dataset.num_episodes == 1
    assert (root / "meta" / "info.json").is_file()
    features = dataset.meta.features
    assert "observation.images.overhead_cam" in features
    assert "observation.images.i2rt_yam_wrist_cam" in features
    assert "simulation_time" in features
