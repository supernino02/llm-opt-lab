"""Perturbation transactions, anchor restoration, and engine verification."""

from __future__ import annotations

from typing import Any, Sequence

from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order.model_tree import (
    IDENTITY_TENSOR,
    ExperimentModelTree,
    ModelTransaction,
    PerturbationEdge,
    TransactionStep,
)
from run.grid import GridPoint


def point_terms(
    point: GridPoint,
    basis_seeds: Sequence[int],
    basis_scales: Sequence[float],
) -> tuple[tuple[int, float], ...]:
    coords = point.coordinates if point.coordinates else (point.x, point.y)
    return tuple(
        (int(seed), float(coord) * float(scale))
        for seed, coord, scale in zip(basis_seeds, coords, basis_scales)
    )


def point_transaction(
    source_node: str,
    source_x_or_coords: Any,
    source_y_or_target: Any,
    target: Any = None,
    basis_seeds: Sequence[int] = (),
    basis_scales: Sequence[float] = (),
) -> ModelTransaction:
    if isinstance(source_y_or_target, (int, float)):
        src_coords = (float(source_x_or_coords), float(source_y_or_target))
        actual_target: GridPoint = target
        actual_seeds = basis_seeds
        actual_scales = basis_scales
    else:
        if isinstance(source_x_or_coords, (int, float)):
            src_coords = (float(source_x_or_coords),)
        else:
            src_coords = tuple(float(c) for c in source_x_or_coords)
        actual_target = source_y_or_target
        actual_seeds = target
        actual_scales = basis_seeds

    target_node = f"landscape/{actual_target.point_id}"
    tgt_coords = actual_target.coordinates if actual_target.coordinates else (actual_target.x, actual_target.y)
    edges = tuple(
        PerturbationEdge(
            int(seed),
            (float(tgt) - float(src)) * float(scale),
            IDENTITY_TENSOR,
        )
        for seed, src, tgt, scale in zip(
            actual_seeds, src_coords, tgt_coords, actual_scales
        )
    )
    return ModelTransaction(
        source_node,
        target_node,
        (TransactionStep(target_node, edges),),
    )


def return_to_anchor_transaction(
    source_node: str,
    source_coords: Sequence[float],
    basis_seeds: Sequence[int],
    basis_scales: Sequence[float],
) -> ModelTransaction:
    """Construct transaction moving from an engine's current position back to anchor/0."""
    target_node = ExperimentModelTree.anchor_id(0)
    edges = tuple(
        PerturbationEdge(
            int(seed),
            (0.0 - float(coord)) * float(scale),
            IDENTITY_TENSOR,
        )
        for seed, coord, scale in zip(basis_seeds, source_coords, basis_scales)
    )
    return ModelTransaction(
        source_node,
        target_node,
        (TransactionStep(target_node, edges),),
    )


def _reload_anchor_model(inference_engine, perturbation) -> None:
    """Verify that the anchor model is reloaded across all inference engine workers."""
    anchor = ExperimentModelTree.anchor_id(0)
    for engine_idx, engine in enumerate(inference_engine.engines):
        if hasattr(perturbation, "get_current_model_node"):
            current = perturbation.get_current_model_node(engine)
            if current != anchor:
                raise RuntimeError(
                    f"Engine {engine_idx} failed to reload anchor model; currently at {current!r}."
                )
    Logger.info(
        "Anchor model confirmed loaded on main engine (and %d total engine(s)).",
        len(inference_engine.engines),
    )
