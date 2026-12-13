"""Export portable SceneBuilder MJCFs and their shared meshes for the web showroom."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from mujoco_multiarm.runners.factory import make_env

ROOT = Path(__file__).resolve().parents[1]
SCENES = (
    ("piper-pick", "Piper 抓放", "piper", "pick_place"),
    ("yam-peg", "YAM 插销", "yam", "peg_insert"),
    ("franka-pick", "Franka 抓放", "franka", "pick_place"),
    ("handoff", "YAM + Piper 交接", ["yam", "piper"], "handoff"),
)


def numbers(values):
    return " ".join(format(float(x), ".16g") for x in values)


def visual_mesh(model, i):
    """Undo MuJoCo's inertial-frame transform, then cluster display-only vertices."""
    v, f = int(model.mesh_vertadr[i]), int(model.mesh_faceadr[i])
    vertices = model.mesh_vert[v : v + model.mesh_vertnum[i]]
    faces = model.mesh_face[f : f + model.mesh_facenum[i]]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.mesh_quat[i])
    vertices = vertices @ rotation.reshape(3, 3).T + model.mesh_pos[i]
    if len(faces) > 400:
        # Keep thin features even when they are narrower than the 5 mm display LOD.
        cell = np.clip(np.ptp(vertices, axis=0) / 6, 1e-9, 0.005)
        grid = np.floor((vertices - vertices.min(axis=0)) / cell).astype(int)
        _, remap = np.unique(grid, axis=0, return_inverse=True)
        remap = remap.ravel()
        merged = (
            np.column_stack([np.bincount(remap, weights=axis) for axis in vertices.T])
            / np.bincount(remap)[:, None]
        )
        triangles = remap[faces]
        a, b, c = triangles.T
        triangles = triangles[(a != b) & (b != c) & (a != c)]
        if len(triangles) >= 4 and len(merged) >= 4:
            vertices, faces = merged, triangles
    return (
        struct.pack("<4i", len(vertices), 0, 0, len(faces))
        + vertices.astype("<f4").tobytes()
        + faces.astype("<i4").tobytes()
    )


def export_meshes(env, xml, destination):
    model = env.model
    physical = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    collision = set(
        model.geom_dataid[physical & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)]
    )
    directory = destination / "meshes"
    directory.mkdir(exist_ok=True, parents=True)
    files = []
    for node in xml.findall("./asset/mesh"):
        name = node.attrib["name"]
        mesh = env.builder.spec.mesh(name)
        robot = next(r for r in env.robots.values() if name.startswith(r.name + "_"))
        index = model.mesh(name).id
        if index in collision:
            # Keep collision geometry byte-for-byte, even when also used for display.
            base = Path(robot.spec.source.path).parent / mesh.compiler.meshdir
            source = base / mesh.file
            path = directory / (name + source.suffix)
            shutil.copyfile(source, path)
        else:
            path = directory / (name + ".msh")
            path.write_bytes(visual_mesh(model, index))
            node.attrib.pop("content_type", None)
            node.set("inertia", "shell")  # Display surfaces need not enclose a volume.
            for key in ("scale", "refpos", "refquat"):
                node.attrib.pop(key, None)  # Already applied to compiled vertices.
        node.set("file", path.relative_to(destination).as_posix())
        files.append(node.attrib["file"])
    return files


def arm_config(xml, arm):
    # A named site lets WASM use mj_jacSite at the actual midpoint of the fingers.
    position, rotation, _ = arm.tcp_pose()
    pinch = arm.measure_pinch_offset()
    if pinch is not None:
        position += rotation @ pinch
    model, data = arm.model, arm.data
    body = arm.tcp_id
    if arm.spec.tcp.frame_type == "site":
        body = int(model.site_bodyid[arm.tcp_id])
    parent = xml.find(f".//body[@name='{model.body(body).name}']")
    body_rot = data.xmat[body].reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (body_rot.T @ rotation).ravel())
    site = arm.name + "_showroom_pinch"
    ET.SubElement(
        parent,
        "site",
        name=site,
        size="0.001",
        group="4",
        pos=numbers(body_rot.T @ (position - data.xpos[body])),
        quat=numbers(quat),
    )
    grip = arm.spec.gripper
    return {
        "name": arm.name,
        "site": site,
        "motors": arm.actuator_ids.tolist(),
        "qpos": arm.qpos_adr.tolist(),
        "dofs": arm.dof_adr.tolist(),
        "limits": arm.effective_joint_limits.tolist(),
        "positionOnly": bool(arm.spec.metadata.get("pick_place_position_only")),
        "grip": {
            "motor": arm.gripper_actuator_id,
            "open": grip.open_ctrl,
            "close": grip.close_ctrl,
            "delta": grip.command_mode == "delta",
            "stroke": abs(grip.open_position - grip.close_position),
            "dofs": model.jnt_dofadr[arm.gripper_joint_ids].tolist(),
        },
    }


def export_scene(destination, scene_id, label, robots, task):
    env = make_env(robots, task)
    try:
        env.reset(seed=0)
        spec = env.builder.spec
        spec.copy_back(env.model)  # Includes RobotInstance's grip gains/friction.
        xml = ET.fromstring(spec.to_xml())
        files = export_meshes(env, xml, destination)
        arms = [arm_config(xml, arm) for arm in env.robots.values()]
        ET.SubElement(
            xml.find("keyframe"),
            "key",
            name="showroom_home",
            qpos=numbers(env.data.qpos),
            ctrl=numbers(env.data.ctrl),
        )
        path = destination / f"{scene_id}.xml"
        ET.indent(xml)
        ET.ElementTree(xml).write(path, encoding="utf-8", xml_declaration=True)
        # Fail the build on missing assets or an invalid simplified mesh.
        mujoco.MjModel.from_xml_path(str(path))
        goal = (
            env.model.site(env.task.socket_id).name
            if task == "peg_insert"
            else env.model.body(env.task.target_body_id).name
        )
        return {
            "id": scene_id,
            "label": label,
            "task": task,
            "xml": path.name,
            "files": files,
            "arms": arms,
            "frameSkip": env.frame_skip,
            "actionScale": env.action_scale,
            "object": env.task.object_names[0],
            "goal": goal,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "web/public/scenes")
    destination = parser.parse_args().output
    scenes = []
    for scene in SCENES:
        scenes.append(export_scene(destination, *scene))
        print(f"Exported {scene[0]} ({len(scenes[-1]['files'])} mesh assets)")
    shutil.copytree(
        ROOT / "assets/licenses", destination / "licenses", dirs_exist_ok=True
    )
    (destination / "manifest.json").write_text(
        json.dumps(scenes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
