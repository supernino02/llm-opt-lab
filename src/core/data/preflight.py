"""Dataset-only structural and token-capacity preflight."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable

from src.core.data.contracts import (
    PROMPT_TOKEN_LENGTH_FIELD,
    DatasetCapabilities,
)
from src.core.data.records import record_prompt, record_ground_truth

if TYPE_CHECKING:
    from src.core.data.batching import NativeDatasetView


def preflight_dataset(
    handler: "NativeDatasetView",
    evaluator: Any,
    *,
    split: str = "train",
) -> DatasetCapabilities:
    """Validate normalized rows and measure token limits.

    Evaluator target-key compatibility is intentionally not predicted here. Reward
    functions execute against the normalized target and fail normally if their data
    contract is wrong. The only evaluator-dependent check retained is the runtime
    feature needed to compute the optional reference-logprob diagnostic.
    """
    if handler.tokenizer is None:
        raise ValueError("A tokenizer is required for dataset preflight.")
    eos_token_id = getattr(handler.tokenizer, "eos_token_id", None)
    if eos_token_id is None and "reference_logprobs" in evaluator.required_runtime_features:
        raise ValueError("Log-probability scoring requires a tokenizer EOS token.")
    max_response_tokens = getattr(handler, "max_response_tokens", None)
    if (
        not isinstance(max_response_tokens, int)
        or isinstance(max_response_tokens, bool)
        or max_response_tokens <= 0
    ):
        raise ValueError(
            "evaluation.generation.max_response_length must be a positive integer."
        )

    dataset = handler.get_dataset(split)
    malformed_indices = []
    prompt_lengths = []
    missing_references = []
    max_logprob_prompt_tokens = 0
    max_reference_tokens = 0

    for index, item in enumerate(dataset):
        try:
            prompt = record_prompt(item)
            target = record_ground_truth(item)
        except (KeyError, TypeError, ValueError, AttributeError):
            malformed_indices.append(index)
            continue

        prompt_token_length = item.get(PROMPT_TOKEN_LENGTH_FIELD)
        if not isinstance(prompt_token_length, int) or prompt_token_length <= 0:
            prompt_ids = handler.tokenizer.encode(
                prompt,
                add_special_tokens=True,
            )
            prompt_token_length = len(prompt_ids)
            item[PROMPT_TOKEN_LENGTH_FIELD] = prompt_token_length
        if prompt_token_length <= 0:
            malformed_indices.append(index)
            continue
        prompt_lengths.append(prompt_token_length)

        reference = target.get("reference_text") if isinstance(target, dict) else None
        if reference is None or not str(reference).strip():
            missing_references.append(index)
            continue
        reference_ids = handler.tokenizer.encode(
            str(reference),
            add_special_tokens=False,
        )
        if not reference_ids:
            missing_references.append(index)
            continue
        reference_length = len(reference_ids) + int(
            eos_token_id is not None and reference_ids[-1] != eos_token_id
        )
        max_logprob_prompt_tokens = max(
            max_logprob_prompt_tokens,
            prompt_token_length + reference_length,
        )
        max_reference_tokens = max(max_reference_tokens, reference_length)

    if malformed_indices:
        raise ValueError(
            f"Dataset {handler.dataset_name} has {len(malformed_indices)} malformed "
            f"normalized samples (first indices: {malformed_indices[:10]}); each "
            "sample needs a rendered prompt and a valid prepared ground_truth."
        )

    supports_prompt_logprobs = not missing_references
    requires_logprobs = (
        "reference_logprobs" in evaluator.required_runtime_features
    )
    if requires_logprobs and not supports_prompt_logprobs:
        raise ValueError(
            f"Dataset {handler.dataset_name} lacks a nonempty tokenizable "
            "target.reference_text for prompt-logprob scoring in "
            f"{len(missing_references)} samples "
            f"(first indices: {missing_references[:10]})."
        )

    return DatasetCapabilities(
        dataset_name=handler.dataset_name,
        sample_count=len(dataset),
        supports_prompt_logprobs=supports_prompt_logprobs,
        max_prompt_tokens=max(prompt_lengths),
        max_logprob_prompt_tokens=max_logprob_prompt_tokens,
        max_response_tokens=max_response_tokens,
        max_reference_tokens=max_reference_tokens,
    )


def preflight_splits(
    handler: "NativeDatasetView",
    evaluator: Any,
    splits: Iterable[str],
) -> dict[str, DatasetCapabilities]:
    """Preflight each requested split through the same dataset contract."""
    return {
        str(split): handler.preflight(evaluator, split=str(split))
        for split in splits
    }
