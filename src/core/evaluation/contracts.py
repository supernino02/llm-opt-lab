"""Runtime-independent reward plugin contracts."""
from dataclasses import dataclass
from typing import Callable, Literal, Mapping
import math


class InvalidEvaluatorOutput(ValueError):
    """A malformed model answer that should receive zero reward."""


@dataclass(frozen=True)
class RewardPlugin:
    name: str
    fn: Callable
    execution: Literal['direct', 'sandbox_required', 'external'] = 'direct'


def extract_score(result):
    score = float(result['score'] if isinstance(result, Mapping) else result)
    if not math.isfinite(score):
        raise ValueError('Reward must be finite.')
    return score
