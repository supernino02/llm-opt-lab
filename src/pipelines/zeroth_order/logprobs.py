"""Reference scoring for evaluators that need log-probabilities.

The counterpart of ``src/pipelines/first_order/runtime/logprobs.py``. ZO asks vLLM
for prompt logprobs and extracts the reference scores on the inference actor.
Both pipelines produce plain per-token floats, so the evaluator stays engine-neutral.

Deliberately free of ray and vLLM imports so the conversion can be exercised anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, List


#: Runtime feature the log-probability evaluators declare.
REFERENCE_LOGPROBS = "reference_logprobs"

@dataclass
class ReferenceBatchResult:
    """Compact actor result; full prompt-logprob dictionaries stay on the actor."""

    generation_outputs: list
    reference_logprobs: List[List[float]]
    # Phase name, profiler-compatible token counts, actor duration.
    phases: list


def reference_logprobs_from_vllm(
    logprob_outputs: Iterable[Any],
    prefix_lengths: Iterable[int],
) -> List[List[float]]:
    """Extracts one per-token log-probability list per prompt from vLLM prompt logprobs."""
    outputs, starts = list(logprob_outputs), list(prefix_lengths)
    if len(outputs) != len(starts):
        raise ValueError("Reference outputs and prefix lengths are not aligned.")
    reference_logprobs: List[List[float]] = []
    for output, start_index in zip(outputs, starts):
        prompt_ids = output.prompt_token_ids
        prompt_logprobs = output.prompt_logprobs
        if not 1 <= start_index < len(prompt_ids):
            raise ValueError("Reference boundary must follow a nonempty prompt and precede reference tokens.")
        if prompt_logprobs is None or len(prompt_logprobs) != len(prompt_ids):
            raise ValueError("Missing or misaligned prompt log-probabilities.")
        token_logprobs: List[float] = []
        for index in range(start_index, len(prompt_ids)):
            token_id = prompt_ids[index]
            logprob_map = prompt_logprobs[index]
            if logprob_map is None or token_id not in logprob_map:
                raise ValueError(f"Missing observed-token logprob at reference position {index}.")
            value = float(logprob_map[token_id].logprob)
            if not math.isfinite(value):
                raise ValueError(f"Non-finite reference logprob at position {index}.")
            token_logprobs.append(value)
        reference_logprobs.append(token_logprobs)
    return reference_logprobs
