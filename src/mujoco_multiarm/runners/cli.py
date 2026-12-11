"""Shared command-line helpers."""

from __future__ import annotations

import argparse

from ..envs import HandoffTask, PegInHoleTask
from ..experts import HandoffExpert, PegInsertExpert, PickPlaceExpert
from .factory import make_env


class PolicyCompatibilityError(ValueError):
    """Raised when a policy cannot control the selected environment."""


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--robot",
        action="append",
        help="robot name or alias; repeat for multi-arm scenes (default: yam)",
    )
    parser.add_argument(
        "--task",
        default="peg_insert",
        help="peg_insert, pick_place, or handoff (two robots)",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame-skip", type=int, default=10)
    parser.add_argument("--action-scale", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int)
    render = parser.add_mutually_exclusive_group()
    render.add_argument("--render", action="store_true", help="open the MuJoCo GUI")
    render.add_argument("--no-render", action="store_false", dest="render")
    parser.set_defaults(render=False)


def env_from_args(args: argparse.Namespace):
    return make_env(
        args.robot or ["yam"],
        args.task,
        render_mode="human" if args.render else None,
        frame_skip=args.frame_skip,
        action_scale=args.action_scale,
        max_steps=args.max_steps,
    )


def expert_from_env(env):
    if isinstance(env.task, HandoffTask):
        return HandoffExpert(env)
    if len(env.robots) != 1:
        raise PolicyCompatibilityError(
            "expert policy supports single-robot peg_insert/pick_place tasks; "
            "use random for other multi-arm combinations"
        )
    if isinstance(env.task, PegInHoleTask):
        return PegInsertExpert(env)
    return PickPlaceExpert(env)
