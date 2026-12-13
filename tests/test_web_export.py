"""The showroom must remain a portable export of the native environments."""

import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from mujoco_multiarm.runners.factory import make_env

ROOT = Path(__file__).resolve().parents[1]


def test_showroom_round_trip(tmp_path):
    subprocess.run(
        [sys.executable, ROOT / "scripts/export_web_scenes.py", "--output", tmp_path],
        check=True,
    )
    scenes = json.loads((tmp_path / "manifest.json").read_text())
    robots = {
        "piper-pick": "piper",
        "yam-peg": "yam",
        "franka-pick": "franka",
        "handoff": ["yam", "piper"],
    }
    assert [s["id"] for s in scenes] == list(robots)
    for s in scenes:
        assert all(
            (tmp_path / f).resolve().is_relative_to(tmp_path) for f in s["files"]
        )
        exported = mujoco.MjModel.from_xml_path(str(tmp_path / s["xml"]))
        native = make_env(robots[s["id"]], s["task"])
        try:
            native.reset(seed=0)
            assert exported.nq == native.model.nq
            assert exported.nmeshface < native.model.nmeshface
            key = exported.key("showroom_home")
            np.testing.assert_allclose(key.qpos, native.data.qpos, atol=1e-10)
            np.testing.assert_allclose(key.ctrl, native.data.ctrl)
            for field in (
                "body_mass",
                "body_inertia",
                "actuator_gainprm",
                "geom_friction",
            ):
                np.testing.assert_allclose(
                    getattr(exported, field), getattr(native.model, field), rtol=1e-5
                )
            for arm in s["arms"]:
                assert exported.site(arm["site"]).id >= 0
            assert len(s["files"]) == exported.nmesh
        finally:
            native.close()
    for license_file in (ROOT / "assets/licenses").glob("*LICENSE"):
        assert (tmp_path / "licenses" / license_file.name).read_bytes() == (
            license_file.read_bytes()
        )
