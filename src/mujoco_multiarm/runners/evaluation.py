"""Batch evaluation with JSON-serializable summaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .episode import run_episode

EnvFactory = Callable[[], object]
PolicyFactory = Callable[[object], object]


def evaluate(
    env_factory: EnvFactory,
    policy_factory: PolicyFactory,
    *,
    episodes: int = 10,
    seed_start: int = 0,
) -> dict[str, Any]:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    records = []
    failure_reasons: dict[str, int] = {}
    for index in range(episodes):
        env = env_factory()
        try:
            record = run_episode(
                env,
                policy_factory(env),
                seed=seed_start + index,
                record=False,
            )
            records.append(
                {
                    "success": record.success,
                    "steps": record.steps,
                    "outcome": record.outcome,
                }
            )
            if not record.success and record.failure_reason is not None:
                reason = record.failure_reason
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        finally:
            env.close()
    successes = [item for item in records if item["success"]]
    outcomes: dict[str, int] = {}
    for item in records:
        outcomes[item["outcome"]] = outcomes.get(item["outcome"], 0) + 1
    return {
        "episodes": episodes,
        "successes": len(successes),
        "success_rate": len(successes) / episodes,
        "mean_success_steps": (
            sum(item["steps"] for item in successes) / len(successes)
            if successes
            else None
        ),
        "outcomes": outcomes,
        "failure_reasons": failure_reasons,
        "results": records,
    }
