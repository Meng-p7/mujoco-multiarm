#!/usr/bin/env python3
"""Batch-evaluate random or scripted policies."""

from __future__ import annotations

import argparse
import json

from mujoco_multiarm.runners.cli import (
    add_common_arguments,
    env_from_args,
    expert_from_env,
)
from mujoco_multiarm.runners.evaluation import evaluate
from mujoco_multiarm.runners.policies import ExpertPolicy, RandomPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--policy", choices=["random", "expert"], default="expert")
    parser.add_argument("--output", help="optional JSON report")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    def policy_factory(env):
        if args.policy == "random":
            return RandomPolicy(seed=args.seed)
        return ExpertPolicy(expert_from_env(env))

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
