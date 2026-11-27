"""Optimizer-neutral results consumed by local and remote telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from src.core.run.naming import name_component as metric_component


@dataclass(frozen=True)
class ProfileResult:
    document: Mapping[str, Any]
    metrics: Mapping[str, Any]


@dataclass(frozen=True)
class IterationResult:
    """One completed optimizer step, independent of how that step was produced."""

    iteration: int
    metrics: Mapping[str, float]
    details: Mapping[str, Any] = field(default_factory=dict)
    profile: Optional[ProfileResult] = None
    headline_metrics: Tuple[str, ...] = ()
    distributions: Mapping[
        str, Sequence[float] | Mapping[str, Sequence[float | int]]
    ] = field(default_factory=dict)
    tables: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def evaluation_metrics(metrics: Mapping[str, Any], scope: str) -> Dict[str, float]:
    rollouts = float(metrics.get("evaluation_rollout_count", 0))
    failures = float(metrics.get("evaluation_failure_count", 0))
    output = {
        f"{scope}/reward_mean": float(metrics.get("avg_reward", 0.0)),
        f"{scope}/avg_length": float(metrics.get("avg_length", 0.0)),
        f"{scope}/samples": float(metrics.get("evaluation_sample_count", 0)),
        f"{scope}/failure_rate": failures / rollouts if rollouts else 0.0,
        f"{scope}/errors": float(metrics.get("evaluation_error_count", 0)),
        f"{scope}/timeout_rate": float(metrics.get("global_timeout_rate", 0.0)),
        f"{scope}/duration_s": float(metrics.get("duration_s", 0.0)),
    }
    for name, component in metrics.get("components_telemetry", {}).items():
        normalized = metric_component(name)
        output[f"{scope}/components/{normalized}/reward_mean"] = float(
            component.get("avg_reward", 0.0)
        )
    return output
