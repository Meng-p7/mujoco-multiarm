import numpy as np
import pytest
from gymnasium.spaces import Box

from mujoco_multiarm.runners import make_env
from mujoco_multiarm.runners.data import read_episodes, write_episodes
from mujoco_multiarm.runners.episode import run_episode
from mujoco_multiarm.runners.evaluation import evaluate
from mujoco_multiarm.runners.policies import (
    ChunkedPolicy,
    PolicyRegistry,
    RandomPolicy,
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
        record = run_episode(env, RandomPolicy(seed=7), seed=7)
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
