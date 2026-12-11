import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium.spaces import Box

import mujoco_multiarm.runners.evaluation as evaluation_module
from mujoco_multiarm.runners import make_env
from mujoco_multiarm.runners.data import read_episodes, write_episodes
from mujoco_multiarm.runners.episode import EpisodeRecord, replay_episode, run_episode
from mujoco_multiarm.runners.evaluation import evaluate
from mujoco_multiarm.runners.lerobot import infer_control_fps
from mujoco_multiarm.runners.policies import (
    ChunkedPolicy,
    PolicyRegistry,
    RandomPolicy,
    load_policy,
)


def make_short_env():
    return make_env("yam", "peg_insert", max_steps=3, frame_skip=1)


def test_proprioceptive_mode_excludes_task_state() -> None:
    full_env = make_env("piper", "pick_place", max_steps=1, frame_skip=1)
    proprio_env = make_env(
        "piper",
        "pick_place",
        max_steps=1,
        frame_skip=1,
        observation_mode="proprioceptive",
    )
    try:
        full_observation, _ = full_env.reset(seed=7)
        proprio_observation, _ = proprio_env.reset(seed=7)
        assert proprio_observation.shape == (20,)
        np.testing.assert_allclose(
            proprio_observation, full_observation[:20], rtol=0.0, atol=1e-7
        )
        assert not any(
            name.startswith("task.") for name in proprio_env.observation_names()
        )
    finally:
        full_env.close()
        proprio_env.close()


def test_vision_episode_records_only_state_and_images(tmp_path) -> None:
    env = make_env(
        "piper",
        "pick_place",
        max_steps=2,
        frame_skip=1,
        observation_mode="vision",
        image_size=(32, 48),
    )
    seen = []

    class RecordingPolicy(RandomPolicy):
        def act(self, observation):
            seen.append(observation)
            return super().act(observation["state"])

    try:
        record = run_episode(env, RecordingPolicy(seed=3), seed=3)
    finally:
        env.close()

    assert set(seen[0]) == {"state", "images"}
    assert seen[0]["state"].shape == (20,)
    assert set(seen[0]["images"]) == {"overhead_cam", "piper_wrist_cam"}
    assert np.asarray(record.observations).shape == (3, 20)
    assert set(record.images) == {"overhead_cam", "piper_wrist_cam"}
    assert all(len(frames) == 3 for frames in record.images.values())
    assert all(frames[0].shape == (32, 48, 3) for frames in record.images.values())
    assert record.metadata["seed"] == 3
    assert record.metadata["control_fps"] == 500.0
    assert len(record.metadata["object_initial_position"]) == 3
    assert not any(name.startswith("task.") for name in record.observation_names)
    assert set(record.final_info) <= {
        "success",
        "is_success",
        "step",
        "failure_reason",
        "dropped",
    }

    path = tmp_path / "vision.hdf5"
    write_episodes(path, [record])
    loaded = read_episodes(path)[0]
    assert np.asarray(loaded.observations).shape == (3, 20)
    assert loaded.metadata["control_fps"] == 500.0
    np.testing.assert_allclose(
        loaded.metadata["object_initial_position"],
        record.metadata["object_initial_position"],
    )


def test_evaluate_passes_multimodal_observation_to_policy() -> None:
    def policy_factory(env):
        class MultimodalRandomPolicy(RandomPolicy):
            def act(self, observation):
                assert set(observation) == {"state", "images"}
                return super().act(observation["state"])

        return MultimodalRandomPolicy(seed=0)

    report = evaluate(
        lambda: make_env(
            "piper",
            "peg_insert",
            max_steps=1,
            frame_skip=1,
            observation_mode="vision",
            image_size=(16, 24),
        ),
        policy_factory,
        episodes=1,
    )
    assert report["episodes"] == 1
    assert report["results"][0]["steps"] == 1


@pytest.mark.parametrize("record", [False, True])
def test_policy_receives_latest_step_observation(record, monkeypatch) -> None:
    env = make_env(
        "piper",
        "pick_place",
        max_steps=2,
        observation_mode="vision",
        image_size=(16, 24),
    )
    step = env.step
    returned = []

    def track_step(action):
        result = step(action)
        returned.append(result[0])
        return result

    class FeedbackPolicy(RandomPolicy):
        def act(self, observation):
            if returned:
                assert observation is returned[-1], (
                    "policy received a stale camera/state pair"
                )
            return super().act(observation)

    monkeypatch.setattr(env, "step", track_step)
    try:
        assert run_episode(env, FeedbackPolicy(), record=record).steps == 2
    finally:
        env.close()


def test_infer_control_fps_validates_timestamp_cadence() -> None:
    record = EpisodeRecord(
        observations=[np.zeros(1) for _ in range(3)],
        timestamps=[0.0, 0.02, 0.04],
        metadata={"control_fps": 50.0},
    )
    assert infer_control_fps([record]) == 50.0
    record.metadata = {}
    assert infer_control_fps([record]) == 50.0
    record.timestamps = [0.0, 0.01, 0.03]
    with pytest.raises(ValueError, match="timestamp cadence"):
        infer_control_fps([record])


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


def test_run_episode_renders_human_mode_at_metadata_fps(monkeypatch) -> None:
    class Viewer:
        def __init__(self) -> None:
            self.running = True

        def is_running(self) -> bool:
            return self.running

        def close(self) -> None:
            self.running = False

    env = make_short_env()
    render_calls = []
    sleep_calls = []
    try:
        env.render_mode = "human"
        env._viewer = Viewer()
        monkeypatch.setattr(env, "render", lambda: render_calls.append(True))
        monkeypatch.setattr(
            "mujoco_multiarm.runners.episode.time",
            SimpleNamespace(sleep=sleep_calls.append),
        )

        record = run_episode(env, RandomPolicy(seed=1), record=False)

        assert record.steps == 3
        assert len(render_calls) == 3
        assert sleep_calls == [1.0 / env.metadata["render_fps"]] * 3
    finally:
        env.close()


def test_run_episode_stops_when_human_viewer_closes(monkeypatch) -> None:
    class Viewer:
        running = True

        def is_running(self) -> bool:
            return self.running

        def close(self) -> None:
            self.running = False

    env = make_short_env()
    try:
        env.render_mode = "human"
        env._viewer = Viewer()

        def render() -> None:
            env._viewer.running = False

        monkeypatch.setattr(env, "render", render)
        monkeypatch.setattr(
            "mujoco_multiarm.runners.episode.time",
            SimpleNamespace(
                sleep=lambda _: pytest.fail("closed viewer should not sleep")
            ),
        )

        record = run_episode(env, RandomPolicy(seed=1), record=False)

        assert record.steps == 1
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


def test_collect_demos_success_target_writes_visual_metadata(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import collect_demos

    output = tmp_path / "demos.hdf5"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_demos.py",
            "--robot",
            "piper",
            "--task",
            "pick_place",
            "--seed",
            "7",
            "--randomize-objects",
            "--observation-mode",
            "vision",
            "--successes",
            "1",
            "--max-attempts",
            "1",
            "--image-height",
            "16",
            "--image-width",
            "24",
            "--output",
            str(output),
        ],
    )
    collect_demos.main()

    records = read_episodes(output)
    assert len(records) == 1
    record = records[0]
    assert record.success
    assert record.metadata["seed"] == 7
    assert record.metadata["randomize_objects"] is True
    assert record.metadata["target_successes"] == 1
    assert record.metadata["max_attempts"] == 1
    assert record.metadata["control_fps"] == 50.0
    assert len(record.metadata["object_initial_position"]) == 3
    assert np.asarray(record.observations).shape[1] == 20
    assert set(record.images) == {"overhead_cam", "piper_wrist_cam"}


def test_collect_demos_stops_at_max_attempts(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import collect_demos

    class FakeEnv:
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
        frame_skip = 10

        def camera_names(self):
            return []

        def observation_names(self):
            return ["state"]

        def action_names(self):
            return ["action"]

        def close(self):
            pass

    class FakeWriter:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            pass

        def add_record(self, record):
            pytest.fail("failed episodes should not be written by default")

    seeds = []

    def fake_run_episode(env, policy, *, seed, **kwargs):
        seeds.append(seed)
        return EpisodeRecord(total_steps=1, final_info={"success": False})

    monkeypatch.setattr(collect_demos, "env_from_args", lambda args: FakeEnv())
    monkeypatch.setattr(collect_demos, "HDF5Writer", FakeWriter)
    monkeypatch.setattr(collect_demos, "expert_from_env", lambda env: object())
    monkeypatch.setattr(collect_demos, "ExpertPolicy", lambda expert: object())
    monkeypatch.setattr(collect_demos, "run_episode", fake_run_episode)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_demos.py",
            "--successes",
            "1",
            "--max-attempts",
            "2",
            "--output",
            str(tmp_path / "unused.hdf5"),
        ],
    )
    with pytest.raises(SystemExit, match="target not reached"):
        collect_demos.main()
    assert seeds == [0, 1]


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
    assert report["failure_reasons"] == {}
    assert all(item["steps"] == 3 for item in report["results"])


def test_evaluate_preserves_outcomes_and_counts_failure_reasons(monkeypatch) -> None:
    records = [
        EpisodeRecord(
            total_steps=2,
            final_info={"success": True, "failure_reason": "slip"},
        ),
        EpisodeRecord(
            total_steps=3,
            final_info={
                "success": False,
                "dropped": True,
                "failure_reason": "grasp_miss",
            },
        ),
        EpisodeRecord(
            total_steps=4,
            final_info={"success": False, "failure_reason": "place_error"},
        ),
        EpisodeRecord(
            total_steps=5,
            final_info={"success": False, "failure_reason": "grasp_miss"},
        ),
    ]

    class FakeEnv:
        def close(self) -> None:
            pass

    def fake_run_episode(env, policy, *, seed: int, record: bool):
        assert record is False
        return records[seed]

    monkeypatch.setattr(evaluation_module, "run_episode", fake_run_episode)
    report = evaluate(
        lambda: FakeEnv(),
        lambda env: object(),
        episodes=len(records),
    )

    assert report["outcomes"] == {"success": 1, "dropped": 1, "timeout": 2}
    assert report["failure_reasons"] == {"grasp_miss": 2, "place_error": 1}
    assert report["success_rate"] == 0.25
    assert report["mean_success_steps"] == 2.0
    assert report["results"] == [
        {"success": True, "steps": 2, "outcome": "success"},
        {"success": False, "steps": 3, "outcome": "dropped"},
        {"success": False, "steps": 4, "outcome": "timeout"},
        {"success": False, "steps": 5, "outcome": "timeout"},
    ]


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
