#!/usr/bin/env python3
"""Compare open-loop ACT execution with temporal ensembling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mujoco_multiarm.runners.act import ACTPolicy
from mujoco_multiarm.runners.cli import add_common_arguments, env_from_args
from mujoco_multiarm.runners.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--ensemble-coeff", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.observation_mode != "vision":
        parser.error("ACT comparison requires --observation-mode vision")

    def run(open_loop: bool) -> dict:
        policy = ACTPolicy(
            args.checkpoint,
            device=args.policy_device,
            temporal_ensemble=not open_loop,
            ensemble_coeff=args.ensemble_coeff,
        )
        report = evaluate(
            lambda: env_from_args(args),
            lambda _: policy,
            episodes=args.episodes,
            seed_start=args.seed,
        )
        report["execution"] = "open_loop" if open_loop else "temporal_ensemble"
        for seed, episode in enumerate(report["results"], start=args.seed):
            episode["seed"] = seed
        return report

    result = {
        "checkpoint": args.checkpoint,
        "robot": args.robot or ["yam"],
        "task": args.task,
        "randomize_objects": args.randomize_objects,
        "observation_mode": args.observation_mode,
        "episodes_per_mode": args.episodes,
        "seed_start": args.seed,
        "ensemble_coeff": args.ensemble_coeff,
        "open_loop": run(True),
        "temporal_ensemble": run(False),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
