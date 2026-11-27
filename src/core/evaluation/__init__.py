"""Optimizer-independent reward contracts and evaluation coordination."""

from src.core.evaluation.evaluator import (
    CompositeEvaluator,
    Evaluator,
    EvaluatorSandbox,
    InvalidEvaluatorOutput,
    RewardResult,
    RewardStatus,
    TextualEvaluator,
)
from src.core.evaluation.session import EvaluationContext, EvaluationSession
from src.core.evaluation.factory import (
    build_evaluator_from_config,
    build_evaluator_tree,
)

__all__ = [
    "CompositeEvaluator",
    "build_evaluator_from_config",
    "build_evaluator_tree",
    "EvaluationContext",
    "EvaluationSession",
    "Evaluator",
    "EvaluatorSandbox",
    "InvalidEvaluatorOutput",
    "RewardResult",
    "RewardStatus",
    "TextualEvaluator",
]
