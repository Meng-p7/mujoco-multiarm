#!/usr/bin/env python3
"""Batch-evaluate random or scripted policies."""

from __future__ import annotations

import argparse
import json

from mujoco_multiarm.runners.cli import add_common_arguments, env_from_args
from mujoco_multiarm.runners.evaluation import evaluate
from mujoco_multiarm.runners.policies import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--policy",
        default="expert",
        help="random, expert, act:<checkpoint>, or a custom module:factory(env)",
    )
    parser.add_argument("--policy-device", default="cpu")
    parser.add_argument(
        "--open-loop",
        action="store_true",
        help="execute ACT chunks without temporal ensembling",
    )
    parser.add_argument("--ensemble-coeff", type=float, default=0.01)
    parser.add_argument("--action-steps", type=int)
    parser.add_argument("--output", help="optional JSON report")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.policy.startswith("act:") and args.observation_mode != "vision":
        parser.error("act: policies require --observation-mode vision")

    def policy_factory(env):
        return load_policy(
            args.policy,
            env,
            seed=args.seed,
            device=args.policy_device,
            temporal_ensemble=not args.open_loop,
            ensemble_coeff=args.ensemble_coeff,
            n_action_steps=args.action_steps,
        )

    report = evaluate(
        lambda: env_from_args(args),
        policy_factory,
        episodes=args.episodes,
        seed_start=args.seed,
    )
    report["policy"] = args.policy
    report["robot"] = args.robot or ["yam"]
    report["task"] = args.task
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")


if __name__ == "__main__":
    main()
