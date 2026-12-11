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


def test_act_policy_loads_local_checkpoint_and_returns_action(tmp_path) -> None:
    from gymnasium.spaces import Box
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy as LeRobotACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    from mujoco_multiarm.runners.act import ACTPolicy

    config = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(20,)),
            "observation.images.overhead_cam": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 32, 48)
            ),
            "observation.images.piper_wrist_cam": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 32, 48)
            ),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        device="cpu",
        chunk_size=2,
        n_action_steps=2,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
    )
    checkpoint = tmp_path / "act"
    LeRobotACTPolicy(config).save_pretrained(checkpoint)
    preprocessor, postprocessor = make_act_pre_post_processors(
        config,
        dataset_stats={"action": {"mean": np.full(7, 0.25), "std": np.ones(7)}},
    )
    preprocessor.save_pretrained(
        checkpoint, config_filename="policy_preprocessor.json"
    )
    postprocessor.save_pretrained(
        checkpoint, config_filename="policy_postprocessor.json"
    )

    policy = ACTPolicy(checkpoint, device="cpu", temporal_ensemble=True)
    policy.reset(
        {"state": Box(-np.inf, np.inf, shape=(20,), dtype=np.float32)},
        Box(-1.0, 1.0, shape=(7,), dtype=np.float32),
    )
    observation = {
        "state": np.zeros(20, dtype=np.float32),
        "images": {
            "overhead_cam": np.zeros((32, 48, 3), dtype=np.uint8),
            "piper_wrist_cam": np.zeros((32, 48, 3), dtype=np.uint8),
        },
    }
    np.testing.assert_allclose(policy._postprocess_action(np.zeros(7)), 0.25)
    with pytest.raises(ValueError, match="robot state"):
        policy.act({**observation, "state": np.zeros(31, dtype=np.float32)})
    with pytest.raises(ValueError, match="expected cameras"):
        policy.act({**observation, "images": {}})
    action = policy.act(observation)
    assert action.shape == (7,)
    assert action.dtype == np.float32
    assert np.all(np.isfinite(action))
    assert np.all(action >= -1.0) and np.all(action <= 1.0)
