#!/usr/bin/env python3
"""Compare open-loop ACT execution with temporal ensembling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mujoco_multiarm.runners.act import ENSEMBLE_DIRECTIONS, ACTPolicy
from mujoco_multiarm.runners.cli import add_common_arguments, env_from_args
from mujoco_multiarm.runners.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument("--ensemble-coeff", type=float, default=0.01)
    parser.add_argument(
        "--ensemble-direction",
        choices=ENSEMBLE_DIRECTIONS,
        default="oldest",
        help="Which prediction in the TE window receives the highest weight.",
    )
    parser.add_argument(
        "--ensemble-window",
        type=int,
        help="Number of recent chunks to fuse (default: checkpoint chunk size).",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        help="Queue steps before replanning (default: checkpoint n_action_steps).",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--queue-only", action="store_true", help="Skip temporal ensembling."
    )
    modes.add_argument("--te-only", action="store_true", help="Skip queue execution.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.n_action_steps is not None and args.n_action_steps <= 0:
        parser.error("--n-action-steps must be positive")
    if args.ensemble_window is not None and args.ensemble_window <= 0:
        parser.error("--ensemble-window must be positive")
    if args.observation_mode != "vision":
        parser.error("ACT comparison requires --observation-mode vision")

    def run(open_loop: bool) -> dict:
        steps = args.n_action_steps if open_loop else None
        policy = ACTPolicy(
            args.checkpoint,
            device=args.policy_device,
            temporal_ensemble=not open_loop,
            ensemble_coeff=args.ensemble_coeff,
            ensemble_direction=args.ensemble_direction,
            ensemble_window=args.ensemble_window,
            n_action_steps=steps,
        )
        report = evaluate(
            lambda: env_from_args(args),
            lambda _: policy,
            episodes=args.episodes,
            seed_start=args.seed,
        )
        report["execution"] = "open_loop" if open_loop else "temporal_ensemble"
        if not open_loop:
            report["ensemble_direction"] = policy.ensemble_direction
            report["ensemble_window"] = policy.ensemble_window
        if steps is not None:
            report["n_action_steps"] = steps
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
    }
    if not args.te_only:
        result["open_loop"] = run(open_loop=True)
    if not args.queue_only:
        result["ensemble_coeff"] = args.ensemble_coeff
        result["temporal_ensemble"] = run(open_loop=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
