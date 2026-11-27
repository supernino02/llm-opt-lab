"""Construction of evaluator trees over the shared catalog."""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

from src.core.catalog import EVALUATOR_REGISTRY, REWARD_REGISTRY, REWARD_PROFILE_REGISTRY, load_plugins
from functools import partial
from src.core.errors import CLIArgumentError
from src.core.configuration import EvaluatorRuntimeConfig, scorer_entries
from src.core.evaluation.evaluator import (
    CompositeEvaluator,
    PluginEvaluator,
    Evaluator,
    EvaluatorSandbox,
)


def build_evaluator_tree(
    evaluations: Sequence[tuple[str, float]],
    *,
    verbose: bool = False,
    timeout_seconds: int = 10,
    max_workers: int = 16,
    evaluator_registry: Optional[Mapping] = None,
) -> Evaluator:
    """Build one evaluator tree with a single shared sandbox budget."""
    if evaluator_registry is None:
        load_plugins('src.tasks')
        registry = {**EVALUATOR_REGISTRY, **{
            name: partial(PluginEvaluator, plugin) for name, plugin in REWARD_REGISTRY.items()
            if name not in REWARD_PROFILE_REGISTRY
        }, **{
            name: partial(_build_profile_evaluator, name)
            for name in REWARD_PROFILE_REGISTRY
        }}
    else:
        registry = evaluator_registry
    sandbox = EvaluatorSandbox(max_processes=max_workers)
    specifications: list[tuple[str, float]] = []
    for entry in evaluations:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            sandbox.close()
            raise TypeError("Each evaluator specification must be a (name, weight) pair.")
        name = str(entry[0]).strip().lower()
        weight = float(entry[1])
        if not name or not math.isfinite(weight) or (weight < 0 and weight != -1):
            sandbox.close()
            raise CLIArgumentError(
                f"Evaluator {name!r} requires a finite non-negative weight or -1."
            )
        specifications.append((name, weight))
    if not specifications:
        sandbox.close()
        raise CLIArgumentError("At least one evaluator must be configured.")
    total_weight = sum(max(w, 0) for _, w in specifications)
    if total_weight <= 0:
        sandbox.close()
        raise CLIArgumentError("Total weight of all configured evaluators must be strictly positive.")
    try:
        config = EvaluatorRuntimeConfig(scorers=[
            {'name': name, 'weight': weight} for name, weight in specifications])
        specifications = [(item.name, item.weight) for item in config.scorers]
    except BaseException:
        sandbox.close()
        raise
    workers_per_evaluator, remainder = divmod(max_workers, len(specifications))
    parsed = []
    total_weight = 0.0
    try:
        for evaluator_index, (name, weight) in enumerate(specifications):
            if name not in registry:
                raise CLIArgumentError(
                    f"Unknown evaluator {name!r}; available: {sorted(registry)}"
                )
            evaluator_workers = workers_per_evaluator + int(
                evaluator_index < remainder
            )
            parsed.append((
                name,
                registry[name](
                    verbose=verbose,
                    timeout_seconds=timeout_seconds,
                    max_workers=evaluator_workers,
                    sandbox=sandbox,
                ),
                weight,
            ))
            total_weight += max(weight, 0)

        final = [
            (name, evaluator, weight)
            for name, evaluator, weight in parsed
        ]
        if len(final) == 1 and final[0][2] == 1.0:
            evaluator = final[0][1]
            evaluator._take_sandbox_ownership(sandbox)
            return evaluator
        return CompositeEvaluator(
            sub_evaluators=final,
            verbose=verbose,
            timeout_seconds=timeout_seconds,
            max_workers=max_workers,
            sandbox=sandbox,
            owns_sandbox=True,
        )
    except BaseException:
        for _, evaluator, _ in parsed:
            try:
                evaluator.close()
            except Exception:
                pass
        sandbox.close()
        raise


def build_evaluator_from_config(
    config: EvaluatorRuntimeConfig,
    *,
    verbose: bool = False,
    max_workers: int = 16,
    evaluator_registry: Optional[Mapping] = None,
) -> Evaluator:
    """Build an evaluator directly from the shared validated section."""
    return build_evaluator_tree(
        scorer_entries(config.scorers),
        verbose=verbose,
        timeout_seconds=config.timeout_seconds,
        max_workers=max_workers,
        evaluator_registry=evaluator_registry,
    )


def _build_profile_evaluator(name, *, verbose=False, timeout_seconds=10,
                             max_workers=16, sandbox=None):
    """Expand a named reward profile inside the native shared sandbox budget."""
    specification, scale = REWARD_PROFILE_REGISTRY[name]
    from src.core.evaluation.compose import RewardComposer
    composer = RewardComposer(specification)
    owns_sandbox = sandbox is None
    sandbox = sandbox or EvaluatorSandbox(max_processes=max_workers)
    leaves = []
    try:
        for scorer in composer.plan(scope='evaluation'):
            if scorer.name in REWARD_PROFILE_REGISTRY:
                evaluator = _build_profile_evaluator(
                    scorer.name, verbose=verbose, timeout_seconds=timeout_seconds,
                    max_workers=max_workers, sandbox=sandbox)
            else:
                evaluator = PluginEvaluator(
                    scorer.plugin, verbose=verbose, timeout_seconds=timeout_seconds,
                    max_workers=max_workers, sandbox=sandbox)
            leaves.append((scorer.name, evaluator, scorer.weight * scale))
        evaluator = CompositeEvaluator(
            leaves, verbose=verbose, timeout_seconds=timeout_seconds,
            max_workers=max_workers, sandbox=sandbox, owns_sandbox=owns_sandbox)
        evaluator.evaluator_name = name
        return evaluator
    except BaseException:
        if owns_sandbox:
            sandbox.close()
        raise
