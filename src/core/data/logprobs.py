"""Token-exact reference-continuation inputs shared by ES and FO."""

from __future__ import annotations

from typing import Any


def build_logprob_inputs(
    tokenizer: Any,
    prompts: list[str],
    targets: list[dict[str, Any]],
    dataset_name: str = "",
) -> tuple[list[dict[str, list[int]]], list[int]]:
    """Build concatenated reference inputs and their prompt boundaries."""
    if tokenizer is None:
        raise ValueError("A tokenizer is required for log-probability evaluation.")
    if len(prompts) != len(targets):
        raise ValueError("Log-probability prompts and targets must be aligned.")

    full_sequences = []
    prefix_lengths = []
    for prompt, target in zip(prompts, targets):
        if not isinstance(target, dict) or "reference_text" not in target:
            raise ValueError(
                f"Dataset {dataset_name} does not provide "
                "target.reference_text required by log_prob."
            )
        reference_text = str(target["reference_text"])
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if not prompt_ids:
            raise ValueError("Log-probability scoring requires a nonempty prompt.")
        reference_ids = tokenizer.encode(reference_text, add_special_tokens=False)
        if not reference_ids:
            raise ValueError(
                "Log-probability reference text must produce at least one token."
            )
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if eos_token_id is None:
            raise ValueError("Log-probability scoring requires a tokenizer EOS token.")
        if reference_ids[-1] != eos_token_id:
            reference_ids.append(eos_token_id)
        full_sequences.append({"prompt_token_ids": [*prompt_ids, *reference_ids]})
        prefix_lengths.append(len(prompt_ids))
    return full_sequences, prefix_lengths
