"""Evaluation loop, engine slicing, and concurrent grid traversal."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from src.pipelines.zeroth_order.model_tree import ExperimentModelTree
from src.pipelines.zeroth_order.analysis.evaluation import EngineSlice
from run.grid import GridPoint, partition_grid_points
from run.perturbation import (
    point_terms,
    point_transaction,
    return_to_anchor_transaction,
)


class _SuppressFailedRolloutsFilter(logging.Filter):
    """Filter out per-point failed rollout warnings during grid exploration."""

    def filter(self, record: logging.LogRecord) -> bool:
        if "failed prompt-rollouts" in str(record.msg):
            return False
        try:
            return "failed prompt-rollouts" not in record.getMessage()
        except Exception:
            return True


def suppress_rollout_failure_warnings() -> None:
    """Attach the failed rollout warning suppressor to optimizer_platform logger & handlers."""
    filter_obj = _SuppressFailedRolloutsFilter()
    opt_logger = logging.getLogger("optimizer_platform")
    if not any(isinstance(f, _SuppressFailedRolloutsFilter) for f in opt_logger.filters):
        opt_logger.addFilter(filter_obj)
    for handler in opt_logger.handlers:
        if not any(isinstance(f, _SuppressFailedRolloutsFilter) for f in handler.filters):
            handler.addFilter(filter_obj)


def _evaluate_grid(
    grid_points: Sequence[GridPoint],
    batches,
    *,
    basis_seeds: Sequence[int],
    basis_scales: Sequence[float],
    split: str,
    seed: int,
    inference_engine,
    perturbation,
    data_handler,
    evaluator,
    evaluation_runner_type=None,
    global_pbar=None,
    basis_index: int = 0,
    total_bases: int = 1,
) -> list[dict[str, Any]]:
    """Evaluate balanced contiguous grid slices concurrently."""
    if evaluation_runner_type is None:
        from src.pipelines.zeroth_order.evaluation_runner import EvaluationRunner

        evaluation_runner_type = EvaluationRunner

    suppress_rollout_failure_warnings()

    batches = tuple(batches)
    queues = partition_grid_points(grid_points, len(inference_engine.engines))

    def evaluate_slice(engine_index):
        engine = inference_engine.engines[engine_index]
        evaluation_runner = evaluation_runner_type(
            data_handler,
            evaluator,
            EngineSlice(inference_engine, engine),
        )
        current_node = ExperimentModelTree.anchor_id(0)
        current_coords = tuple(0.0 for _ in basis_seeds)
        results = []
        for point in queues[engine_index]:
            if inference_engine.anchor_model:
                perturbation.restore_anchor(engine, ExperimentModelTree.anchor_id(0))
                current_node = ExperimentModelTree.anchor_id(0)
                current_coords = tuple(0.0 for _ in basis_seeds)
            transaction = point_transaction(
                current_node,
                current_coords,
                point,
                basis_seeds,
                basis_scales,
            )
            perturbation.load_transaction(engine, transaction)
            current_node = transaction.target
            current_coords = point.coordinates if point.coordinates else (point.x, point.y)
            metrics = evaluation_runner.run_batches(
                batches,
                split=split,
                seed=seed,
                phase_prefix="landscape_",
            )
            results.append({
                "point": point.document(),
                "basis_terms": [
                    {"seed": basis_seed, "coefficient": coefficient}
                    for basis_seed, coefficient in point_terms(
                        point,
                        basis_seeds,
                        basis_scales,
                    )
                ],
                "duration_s": float(metrics["duration_s"]),
                "metrics": metrics,
            })
            if global_pbar is not None:
                global_pbar.update(1)
                global_pbar.set_postfix({
                    "basis": f"{basis_index + 1}/{total_bases}",
                    "reward": f"{float(metrics.get('avg_reward', 0.0)):.4g}",
                })

        # At the end of each basis slice, restore this engine to the anchor model:
        if inference_engine.anchor_model:
            perturbation.restore_anchor(engine, ExperimentModelTree.anchor_id(0))
        elif current_node != ExperimentModelTree.anchor_id(0):
            reset_tx = return_to_anchor_transaction(
                current_node,
                current_coords,
                basis_seeds,
                basis_scales,
            )
            perturbation.load_transaction(engine, reset_tx)
            current_node = ExperimentModelTree.anchor_id(0)

        return results

    with ThreadPoolExecutor(max_workers=len(queues)) as executor:
        slices = executor.map(evaluate_slice, range(len(queues)))
        return [result for results in slices for result in results]
