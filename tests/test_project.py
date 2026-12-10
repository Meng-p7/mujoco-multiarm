from pathlib import Path

import pytest

from mujoco_multiarm.robots import load_robot_spec

ROOT = Path(__file__).resolve().parents[1]


def test_manifests_are_ros_free() -> None:
    for name in ("pyproject.toml", "pixi.toml"):
        text = (ROOT / name).read_text(encoding="utf-8").lower()
        for forbidden in ("rclpy", "ros2", "moveit", "launch_ros", "ament_"):
            assert forbidden not in text


def test_pixi_lock_and_tasks_exist() -> None:
    assert (ROOT / "pixi.lock").is_file()
    text = (ROOT / "pixi.toml").read_text(encoding="utf-8")
    for task in ("test", "view", "smoke", "collect", "evaluate"):
        assert f"{task} =" in text


@pytest.mark.parametrize(
    "name",
    ["i2rt_yam", "i2rt_yam_menagerie", "piper", "franka_panda"],
)
def test_builtin_robot_configs_load(name: str) -> None:
    spec = load_robot_spec(name)
    assert spec.joints
    assert spec.gripper.actuator
    assert spec.tcp.name
    assert spec.license
