"""Deterministic first-order model evaluation using shared task evaluators.

The metrics dictionary returned here has the same shape the ZO pipeline's
``aggregate_minibatch_futures`` produces, so both pipelines feed the same
``evaluation_metrics()`` and therefore emit identical ``training_batch/`` and
``validation/`` series.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from src.core.evaluation import EvaluationContext, EvaluationSession, Evaluator
from src.core.evaluation.evaluator import (
    INFRASTRUCTURE_FAILURE_STATUSES,
    RewardStatus,
)
from src.pipelines.first_order.runtime.logprobs import (
    REFERENCE_LOGPROBS,
    reference_logprobs,
    requires_reference_logprobs,
)


def _component_names(evaluator: Evaluator) -> tuple[str, ...]:
    """Returns rank-stable metric columns from the configured evaluator tree.

    Taken from the configured tree rather than from observed results, so every rank
    reduces the same columns in the same order even when a shard scores nothing.
    """
    sub_evaluators = getattr(evaluator, "sub_evaluators", None)
    if sub_evaluators is not None:
        return tuple(sorted({str(name) for name, _, _ in sub_evaluators}))
    return (str(evaluator.get_name()),)


def evaluate_model(
    model: torch.nn.Module,
    tokenizer: Any,
    dataloader: Any,
    accelerator: Any,
    evaluator: Evaluator,
    max_new_tokens: int,
    data_source: str = "",
    verbose: bool | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    was_training = model.training
    verbose = evaluator.verbose if verbose is None else verbose
    model.eval()
    component_names = _component_names(evaluator)
    # One column per gathered quantity. Evaluation here is greedy and single-response,
    # so one rollout per sample, which is why rollouts and samples coincide.
    columns: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "reward",
            "length",
            "failure",
            "error",
            "timeout",
            *(f"status/{status.value}" for status in RewardStatus),
            *(f"component/{name}" for name in component_names),
            *(f"timeout/{name}" for name in component_names),
        )
    }
    rollout_data: list[dict[str, Any]] = []
    session = EvaluationSession(evaluator)
    generation_model = accelerator.unwrap_model(model)

    def gather(values: list[float]) -> torch.Tensor:
        local = torch.tensor(values, dtype=torch.float32, device=accelerator.device)
        return accelerator.gather_for_metrics(local).cpu()

    try:
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(accelerator.device)
                attention_mask = batch["attention_mask"].to(accelerator.device)
                prompt_length = input_ids.shape[1]
                full_responses = generation_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                decoded = tokenizer.batch_decode(
                    full_responses[:, prompt_length:],
                    skip_special_tokens=True,
                )
                runtime_features = {}
                if requires_reference_logprobs(evaluator):
                    runtime_features[REFERENCE_LOGPROBS] = reference_logprobs(
                        model,
                        tokenizer,
                        batch["prompts"],
                        batch["targets"],
                        accelerator,
                    )
                results = session.rewards(
                    EvaluationContext(
                        data_source=data_source,
                        grouped_outputs=[[response] for response in decoded],
                        targets=batch["targets"],
                        indices=batch["indices"],
                        prompts=batch["prompts"],
                        runtime_features=runtime_features,
                    )
                )
                scored = [group[0] for group in results]
                columns["reward"].append(gather([float(r.reward) for r in scored]))
                columns["length"].append(gather([float(len(text)) for text in decoded]))
                columns["failure"].append(
                    gather([float(r.status is not RewardStatus.OK) for r in scored])
                )
                columns["error"].append(
                    gather([
                        float(r.status in INFRASTRUCTURE_FAILURE_STATUSES)
                        for r in scored
                    ])
                )
                columns["timeout"].append(
                    gather([float(r.status is RewardStatus.TIMEOUT) for r in scored])
                )
                for status in RewardStatus:
                    columns[f"status/{status.value}"].append(
                        gather([float(r.status is status) for r in scored])
                    )
                for name in component_names:
                    columns[f"component/{name}"].append(
                        gather([float(r.components.get(name, 0.0)) for r in scored])
                    )
                    columns[f"timeout/{name}"].append(
                        gather([
                            float(name in r.timed_out_components) for r in scored
                        ])
                    )
                if verbose:
                    local_rollout_data = []
                    for sample_idx, prompt, target, text, result in zip(
                        batch["indices"],
                        batch["prompts"],
                        batch["targets"],
                        decoded,
                        scored,
                    ):
                        components = {
                            str(name): float(value)
                            for name, value in result.components.items()
                        }
                        rollout = {
                            "reward": float(result.reward),
                            "length": len(text),
                            "components": components,
                            "status": result.status.value,
                            "timed_out_components": list(result.timed_out_components),
                            "evaluation_failed": result.status is not RewardStatus.OK,
                            "text": text,
                        }
                        if result.diagnostics:
                            rollout["evaluation_diagnostics"] = list(
                                result.diagnostics
                            )
                        local_rollout_data.append({
                            "sample_idx": int(sample_idx),
                            "prompt": prompt,
                            "target": target,
                            "mean_prompt_reward": float(result.reward),
                            "mean_components": components,
                            "rollouts": [rollout],
                        })
                    if int(getattr(accelerator, "num_processes", 1)) > 1:
                        local_rollout_data = accelerator.gather_for_metrics(
                            local_rollout_data,
                            use_gather_object=True,
                        )
                    rollout_data.extend(local_rollout_data)
    finally:
        if was_training:
            model.train()

    if not columns["reward"]:
        raise RuntimeError("The evaluation dataloader produced no examples.")
    totals = {name: torch.cat(values) for name, values in columns.items()}
    rollouts = int(totals["reward"].numel())
    output = {
        "avg_reward": float(totals["reward"].mean().item()),
        "reward_std": float(totals["reward"].std(unbiased=False).item()),
        "avg_length": float(totals["length"].mean().item()),
        "global_timeout_rate": float(totals["timeout"].mean().item()),
        "evaluation_sample_count": rollouts,
        "evaluation_rollout_count": rollouts,
        "evaluation_failure_count": int(totals["failure"].sum().item()),
        "evaluation_error_count": int(totals["error"].sum().item()),
        "evaluation_status_counts": {
            status.value: int(totals[f"status/{status.value}"].sum().item())
            for status in RewardStatus
        },
        "components_telemetry": {
            name: {
                "avg_reward": float(totals[f"component/{name}"].mean().item()),
                "timeout_rate": float(totals[f"timeout/{name}"].mean().item()),
                "rollout_count": rollouts,
            }
            for name in component_names
        },
        "duration_s": time.perf_counter() - started,
        # Validation decoding is always greedy, independent of the training temperature.
        "temperature": 0.0,
    }
    if verbose:
        output["rollout_data"] = rollout_data
    return output
