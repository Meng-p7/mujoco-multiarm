#!/usr/bin/env python3
"""Export an HDF5 episode file to LeRobotDataset format."""

from __future__ import annotations

import argparse

from mujoco_multiarm.runners.lerobot import export_lerobot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="HDF5 file produced by collect_demos.py")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", help="local LeRobot dataset root")
    parser.add_argument(
        "--fps",
        type=int,
        help="override the FPS inferred from HDF5 control timestamps",
    )
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()
    dataset = export_lerobot(
        args.input,
        repo_id=args.repo_id,
        root=args.root,
        fps=args.fps,
        push_to_hub=args.push_to_hub,
    )
    print(f"LeRobot dataset written to {dataset.root} at {dataset.meta.info.fps} FPS")


if __name__ == "__main__":
    main()
