"""Reference scoring for evaluators that need log-probabilities.

The ES pipeline has to ask vLLM for prompt logprobs in a second request because its
engine is inference-only. Here the model is in-process, so the same quantity is one
forward pass over ``[prompt][reference]``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from src.core.data.logprobs import build_logprob_inputs


#: Runtime feature the log-probability evaluators declare.
REFERENCE_LOGPROBS = "reference_logprobs"


def requires_reference_logprobs(evaluator: Any) -> bool:
    return REFERENCE_LOGPROBS in getattr(evaluator, "required_runtime_features", ())


def reference_logprobs(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[Mapping[str, Any]],
    accelerator: Any,
) -> list[list[float]]:
    """Returns one per-token log-probability list per prompt, over its reference text.

    The sequences are built by the same shared helper the ES workers use, so both
    pipelines score exactly the same tokens.
    """
    sequences, prefix_lengths = build_logprob_inputs(tokenizer, list(prompts), list(targets))
    token_ids = [sequence["prompt_token_ids"] for sequence in sequences]
    if not token_ids:
        return []

    device = accelerator.device
    width = max(len(ids) for ids in token_ids)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("Log-probability scoring requires a pad or eos token id.")

    # Padding goes on the right: a causal forward assigns positions from the left, so
    # every real token keeps the position it would have had unpadded, and the padding is
    # masked out and never read back.
    input_ids = torch.full((len(token_ids), width), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((len(token_ids), width), dtype=torch.long)
    for row, ids in enumerate(token_ids):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, : len(ids)] = 1
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    scoring_model = accelerator.unwrap_model(model)
    was_training = scoring_model.training
    scoring_model.eval()
    try:
        with torch.no_grad():
            logits = scoring_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits
            # Position i predicts token i + 1, so drop the final logit and the first token.
            realized = torch.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(
                dim=-1,
                index=input_ids[:, 1:].unsqueeze(-1),
            ).squeeze(-1)
    finally:
        scoring_model.train(was_training)

    scored = []
    for row, (ids, prefix) in enumerate(zip(token_ids, prefix_lengths)):
        start = max(int(prefix) - 1, 0)
        scored.append([float(value) for value in realized[row, start : len(ids) - 1]])
    return scored
