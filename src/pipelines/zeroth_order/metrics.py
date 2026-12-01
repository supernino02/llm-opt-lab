"""Adapt ZO population output to the optimizer-neutral iteration record."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from src.core.run.metrics import (
    IterationResult,
    ProfileResult,
    evaluation_metrics,
    metric_component,
)


def zo_iteration_result(
    *,
    iteration: int,
    population: Mapping[Any, Mapping[str, Any]],
    advantages: Optional[Mapping[int, float]] = None,
    state_statistics: Optional[Mapping[str, Any]] = None,
    step_statistics: Optional[Mapping[str, Any]] = None,
    training_batch: Optional[Mapping[str, Any]] = None,
    validation: Optional[Mapping[str, Any]] = None,
    profile: Optional[ProfileResult] = None,
) -> IterationResult:
    scalars = _population_metrics(population)
    details: Dict[str, Any] = {}
    distributions: Dict[str, Any] = {}
    tables: Dict[str, Any] = {}
    # A pre-training evaluation has no population; omitting the scope entirely keeps an
    # empty population report file out of the run directory.
    if population:
        details["perturbations"] = {
            key: dict(metrics) for key, metrics in population.items()
        }
        distributions["perturbations/reward_distribution"] = [
            float(metrics.get("avg_reward", 0.0)) for metrics in population.values()
        ]
    if advantages is not None:
        advantages = {int(key): float(value) for key, value in advantages.items()}
        if set(advantages) != {int(key) for key in population}:
            raise ValueError("Strategy advantages and population must have identical keys.")
        if population:
            for key, metrics in details["perturbations"].items():
                metrics["advantage"] = advantages[int(key)]
            values = list(advantages.values())
            scalars.update({
                "advantages/mean": float(np.mean(values)),
                "advantages/std": float(np.std(values)),
                "advantages/min": float(np.min(values)),
                "advantages/max": float(np.max(values)),
            })
            distributions["advantages/distribution"] = [
                advantages[int(key)] for key in population
            ]
            tables["perturbations/population"] = {
                "columns": ["iteration", "population_index", "key", "raw_reward", "advantage"],
                "data": [
                    [
                        int(iteration),
                        index,
                        int(key),
                        float(metrics.get("avg_reward", 0.0)),
                        advantages[int(key)],
                    ]
                    for index, (key, metrics) in enumerate(population.items())
                ],
            }
    if state_statistics is not None:
        variables = state_statistics["variables"]
        for name, value in state_statistics["settings"].items():
            if name not in variables:
                scalars[f"state/{name}"] = float(value)
        for name, value in variables.items():
            if isinstance(value, Mapping) and "distribution" in value:
                _tensor_metrics(f"state/{name}", value, scalars, distributions)
            elif isinstance(value, Mapping):
                for key, entry in value.items():
                    if isinstance(entry, (int, float)):
                        scalars[f"state/{name}/{key}"] = entry
            else:
                scalars[f"state/{name}"] = float(value)
        if "parameters" in state_statistics:
            _tensor_metrics("trained_parameters", state_statistics["parameters"], scalars, distributions)
    if step_statistics is not None:
        _tensor_metrics("step", step_statistics, scalars, distributions)
    if training_batch is not None:
        scalars.update(evaluation_metrics(training_batch, "training_batch"))
        details["training_batch"] = dict(training_batch)
    if validation is not None:
        scalars.update(evaluation_metrics(validation, "validation"))
        details["validation"] = dict(validation)
    if profile is not None:
        scalars.update(profile.metrics)
    return IterationResult(
        iteration=int(iteration),
        metrics=scalars,
        details=details,
        profile=profile,
        distributions=distributions,
        tables=tables,
        headline_metrics=(
            "perturbations/mean",
            "perturbations/std",
            "perturbations/min",
            "perturbations/max",
            "perturbations/failure_rate",
            "training_batch/reward_mean",
            "validation/reward_mean",
        ),
    )


def _tensor_metrics(
    prefix: str,
    statistics: Mapping[str, Any],
    scalars: Dict[str, Any],
    distributions: Dict[str, Any],
) -> None:
    """Use the same summaries and precomputed histograms for state and weights."""
    for statistic in ("min", "mean", "max"):
        if statistics[statistic] is not None:
            scalars[f"{prefix}/{statistic}"] = statistics[statistic]
    if "count" in statistics:
        scalars[f"{prefix}/total_count"] = statistics["count"]
    distributions[f"{prefix}/distribution"] = statistics["distribution"]
    for family, values in statistics.get("families", {}).items():
        _tensor_metrics(f"{prefix}/{family}", values, scalars, distributions)


def _population_metrics(
    population: Mapping[Any, Mapping[str, Any]],
) -> Dict[str, float]:
    if not population:
        return {}
    rewards = [metrics.get("avg_reward", 0.0) for metrics in population.values()]
    result = {
        "perturbations/mean": float(np.mean(rewards)),
        "perturbations/std": float(np.std(rewards)),
        "perturbations/min": float(np.min(rewards)),
        "perturbations/max": float(np.max(rewards)),
    }
    failed = sum(value.get("evaluation_failure_count", 0) for value in population.values())
    rollouts = sum(value.get("evaluation_rollout_count", 0) for value in population.values())
    result.update({
        "perturbations/failure_rate": float(failed / rollouts) if rollouts else 0.0,
        "perturbations/errors_total": float(sum(
            value.get("evaluation_error_count", 0) for value in population.values()
        )),
        "perturbations/timeout_rate_mean": float(np.mean([
            value.get("global_timeout_rate", 0.0) for value in population.values()
        ])),
        "perturbations/avg_length_mean": float(np.mean([
            value.get("avg_length", 0.0) for value in population.values()
        ])),
    })

    components: Dict[str, Dict[str, float]] = {}
    for value in population.values():
        for name, component in value.get("components_telemetry", {}).items():
            count = float(component.get(
                "rollout_count",
                value.get("evaluation_rollout_count", 0),
            ))
            totals = components.setdefault(
                str(name),
                {"reward": 0.0, "count": 0.0},
            )
            totals["reward"] += float(component.get("avg_reward", 0.0)) * count
            totals["count"] += count
    for name, totals in components.items():
        normalized = metric_component(name)
        count = totals["count"]
        result[f"perturbations/components/{normalized}/reward_mean"] = (
            totals["reward"] / count if count else 0.0
        )
    return result
