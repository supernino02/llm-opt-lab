"""Small optimizer-neutral bridge from generated text to typed rewards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence

from src.core.evaluation.evaluator import (
    Evaluator,
    RewardResult,
    RewardStatus,
    resolve_reward_result,
)


@dataclass(frozen=True)
class EvaluationContext:
    """Aligned model outputs and task metadata for one scoring request."""

    grouped_outputs: Sequence[Sequence[str]]
    targets: Sequence[Any]
    indices: Sequence[int]
    prompts: Sequence[str] = ()
    runtime_features: Mapping[str, Any] = field(default_factory=dict)
    data_source: str = ""
    extra_infos: Sequence[Mapping[str, Any] | None] = ()

    def validate(self) -> None:
        size = len(self.grouped_outputs)
        if len(self.targets) != size or len(self.indices) != size:
            raise ValueError("Evaluation outputs, targets, and indices are not aligned.")
        if self.prompts and len(self.prompts) != size:
            raise ValueError("Evaluation prompts are not aligned with outputs.")
        if self.extra_infos and len(self.extra_infos) != size:
            raise ValueError("Evaluation extra_infos are not aligned with outputs.")


class EvaluationSession:
    """Dispatch and resolve rewards identically for every optimization pipeline."""

    def __init__(self, evaluator: Evaluator) -> None:
        self.evaluator = evaluator

    def dispatch(self, context: EvaluationContext) -> Dict[Any, Dict[str, Any]]:
        context.validate()
        prompts = list(context.prompts) if context.prompts else [None] * len(context.indices)
        return self.evaluator.evaluate_async(
            grouped_outputs=[list(outputs) for outputs in context.grouped_outputs],
            targets=list(context.targets),
            indices=[int(index) for index in context.indices],
            prompts=prompts,
            data_source=context.data_source,
            extra_infos=list(context.extra_infos),
            **dict(context.runtime_features),
        )

    def rewards(self, context: EvaluationContext) -> List[List[RewardResult]]:
        """Return a matrix aligned with ``grouped_outputs``.

        Every per-rollout failure remains a typed zero-reward result. Configuration and
        alignment errors outside reward execution still raise before or during dispatch.
        """
        handles = self.dispatch(context)
        positions = {
            int(sample_index): row
            for row, sample_index in enumerate(context.indices)
        }
        matrix: List[List[RewardResult | None]] = [
            [None] * len(outputs) for outputs in context.grouped_outputs
        ]
        for future, metadata in handles.items():
            sample_index = int(metadata["sample_idx"])
            rollout_index = int(metadata["rollout_idx"])
            result = resolve_reward_result(
                self.evaluator,
                future,
                sample_index=sample_index,
            )
            if result.status is not RewardStatus.OK:
                result = RewardResult(
                    reward=0.0,
                    components=dict(result.components),
                    status=result.status,
                    diagnostics=result.diagnostics,
                    timed_out_components=result.timed_out_components,
                )
            matrix[positions[sample_index]][rollout_index] = result

        if any(result is None for row in matrix for result in row):
            raise RuntimeError("Evaluator did not return one result per prompt rollout.")
        return [[result for result in row if result is not None] for row in matrix]
