import mujoco
import numpy as np
import pytest

from mujoco_multiarm.envs import PegInHoleTask, PickPlaceTask
from mujoco_multiarm.robots import load_robot_spec
from mujoco_multiarm.scenes import SceneBuilder


def test_heterogeneous_scene_with_task_assets_and_camera() -> None:
    builder = SceneBuilder()
    builder.add_light()
    builder.add_robot(
        load_robot_spec("i2rt_yam"), name="left", base_pose=[0, 0.4, 0, 1, 0, 0, 0]
    )
    builder.add_robot(
        load_robot_spec("piper"), name="right", base_pose=[0, -0.4, 0, 1, 0, 0, 0]
    )
    builder.add_camera("task_cam", pos=(0.35, 0.0, 0.75))
    PegInHoleTask(builder)
    model, data, robots = builder.compile()

    assert set(robots) == {"left", "right"}
    assert model.nu == 14
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert model.opt.impratio == 10.0
    expected_ids = {
        "workbench_top": mujoco.mjtObj.mjOBJ_GEOM,
        "socket_fixture": mujoco.mjtObj.mjOBJ_BODY,
        "peg": mujoco.mjtObj.mjOBJ_BODY,
        "peg_tip": mujoco.mjtObj.mjOBJ_SITE,
        "socket_fixture_bottom": mujoco.mjtObj.mjOBJ_SITE,
        "task_cam": mujoco.mjtObj.mjOBJ_CAMERA,
    }
    for name, obj_type in expected_ids.items():
        assert mujoco.mj_name2id(model, obj_type, name) >= 0
    assert np.all(np.isfinite(data.qpos))


def test_pick_place_scene_assets_are_namespaced_and_compile() -> None:
    builder = SceneBuilder()
    builder.add_robot(load_robot_spec("franka_panda"), name="panda")
    PickPlaceTask(builder)
    model, _, robots = builder.compile()
    assert robots["panda"].action_dim == 8
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_red") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_geom") >= 0


def test_explicit_scene_physics_overrides_robot_metadata() -> None:
    builder = SceneBuilder(
        timestep=0.001,
        gravity=(0.0, 0.0, -3.5),
        noslip_iterations=2,
        impratio=2.0,
        add_ground=False,
    )
    builder.add_ground(
        solref=[0.003, 1.2],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        friction=[0.7, 0.01, 0.001],
        condim=3,
    )
    builder.add_robot(load_robot_spec("franka_panda"))
    model, _, _ = builder.compile()

    assert np.isclose(model.opt.timestep, 0.001)
    assert np.allclose(model.opt.gravity, [0.0, 0.0, -3.5])
    assert model.opt.noslip_iterations == 2
    assert np.isclose(model.opt.impratio, 2.0)
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert np.allclose(model.geom_solref[floor_id], [0.003, 1.2])
    assert np.allclose(model.geom_solimp[floor_id], [0.95, 0.99, 0.001, 0.5, 2.0])
    assert np.allclose(model.geom_friction[floor_id], [0.7, 0.01, 0.001])
    assert model.geom_condim[floor_id] == 3


def test_duplicate_scene_names_are_rejected() -> None:
    builder = SceneBuilder()
    builder.add_box("cube", (0.0, 0.0, 0.1))
    with pytest.raises(ValueError, match="duplicate"):
        builder.add_box("cube", (0.1, 0.0, 0.1))
