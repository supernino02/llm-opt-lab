"""Thin adapters around the pinned TRL SFTTrainer and GRPOTrainer.

There is intentionally no local optimizer, scheduler, log-probability, advantage, KL,
or clipped-loss implementation in this module. Those semantics belong to TRL 0.18.0.
"""

from __future__ import annotations

import importlib.metadata
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from src.core.evaluation import EvaluationContext, EvaluationSession, Evaluator
from src.core.evaluation.evaluator import DISABLED_EVALUATORS_RUNTIME_FEATURE
from src.core.run.metrics import evaluation_metrics
from src.core.run.telemetry import Logger
from src.pipelines.first_order.config import (
    DIAGNOSTIC_ONLY_EVALUATORS,
    PINNED_TRL_VERSION,
)
from src.pipelines.first_order.evaluation import evaluate_model
from src.pipelines.first_order.runtime.batching import (
    DynamicPromptCollator,
    PromptDataset,
)


def require_fo_dependencies() -> SimpleNamespace:
    """Import the runtime lazily and enforce the algorithm-bearing TRL pin."""
    try:
        installed_trl = importlib.metadata.version("trl")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "The FO pipeline requires trl==0.18.0. Install requirements.txt."
        ) from exc
    if installed_trl != PINNED_TRL_VERSION:
        raise RuntimeError(
            f"FO requires trl=={PINNED_TRL_VERSION}; found trl=={installed_trl}."
        )

    from datasets import Dataset
    from datasets.utils import logging as datasets_logging
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from transformers.trainer_callback import PrinterCallback, ProgressCallback
    from transformers.utils import logging as transformers_logging
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    return SimpleNamespace(
        Dataset=Dataset,
        DatasetsLogging=datasets_logging,
        LoraConfig=LoraConfig,
        PeftModel=PeftModel,
        TaskType=TaskType,
        AutoModelForCausalLM=AutoModelForCausalLM,
        AutoTokenizer=AutoTokenizer,
        TrainerCallback=TrainerCallback,
        PrinterCallback=PrinterCallback,
        ProgressCallback=ProgressCallback,
        TransformersLogging=transformers_logging,
        GRPOConfig=GRPOConfig,
        GRPOTrainer=GRPOTrainer,
        SFTConfig=SFTConfig,
        SFTTrainer=SFTTrainer,
    )


def configure_fo_library_output(runtime: SimpleNamespace, *, enabled: bool) -> None:
    """Apply FO's console policy after the libraries have been imported.

    ``Logger.prepare_output`` sets environment variables before the lazy FO imports,
    but Transformers and Datasets may already have initialized child loggers in an
    Accelerate worker. Their public logging APIs make the requested policy effective
    for those existing loggers as well.
    """
    if enabled:
        runtime.TransformersLogging.set_verbosity_warning()
        runtime.DatasetsLogging.set_verbosity_warning()
        return
    runtime.TransformersLogging.set_verbosity_error()
    runtime.DatasetsLogging.set_verbosity_error()
    runtime.DatasetsLogging.disable_progress_bar()


def remove_default_trainer_output_callbacks(
    trainer: Any,
    runtime: SimpleNamespace,
    *,
    enabled: bool,
) -> None:
    """Remove native terminal callbacks when FO library output is disabled.

    Transformers substitutes ``PrinterCallback`` when tqdm is disabled. That
    callback calls ``print(logs)`` and therefore bypasses the platform Logger. FO's
    telemetry callback remains installed and owns both local/W&B metrics and the
    concise terminal headline.
    """
    if enabled:
        return
    callbacks = tuple(getattr(trainer.callback_handler, "callbacks", ()))
    for callback_type in (runtime.PrinterCallback, runtime.ProgressCallback):
        if any(isinstance(callback, callback_type) for callback in callbacks):
            trainer.remove_callback(callback_type)


class EvaluatorReward:
    """Adapt one shared Evaluator tree to TRL's custom reward-function contract."""

    __name__ = "data_handler_evaluator"

    def __init__(self, evaluator: Evaluator, data_source: str = "") -> None:
        self.evaluator = evaluator.for_optimization()
        self.data_source = data_source
        self.session = EvaluationSession(self.evaluator)

    def __call__(
        self,
        prompts: Sequence[str],
        completions: Sequence[str],
        *,
        target: Sequence[Mapping[str, Any]],
        sample_index: Sequence[int],
        **_: Any,
    ) -> list[float]:
        """Score local completions while preserving prompt groups and row order.

        TRL may split a generation group across ranks. Each rank scores its local
        portion, then TRL gathers the scalar rewards before computing global group
        advantages. Grouping here is only for EvaluationSession's typed alignment.
        """
        size = len(completions)
        if not (len(prompts) == len(target) == len(sample_index) == size):
            raise ValueError("TRL reward inputs are not aligned.")

        group_rows: list[dict[str, Any]] = []
        group_by_index: dict[int, int] = {}
        positions: list[tuple[int, int]] = []
        for prompt, completion, row_target, raw_index in zip(
            prompts,
            completions,
            target,
            sample_index,
        ):
            index = int(raw_index)
            group_index = group_by_index.get(index)
            if group_index is None:
                group_index = len(group_rows)
                group_by_index[index] = group_index
                group_rows.append({
                    "index": index,
                    "prompt": str(prompt),
                    "target": row_target,
                    "outputs": [],
                })
            group = group_rows[group_index]
            if group["prompt"] != str(prompt) or group["target"] != row_target:
                raise ValueError(
                    f"Dataset sample_index {index} refers to inconsistent records."
                )
            rollout_index = len(group["outputs"])
            group["outputs"].append(str(completion))
            positions.append((group_index, rollout_index))

        matrix = self.session.rewards(
            EvaluationContext(
                data_source=self.data_source,
                grouped_outputs=[row["outputs"] for row in group_rows],
                targets=[row["target"] for row in group_rows],
                indices=[row["index"] for row in group_rows],
                prompts=[row["prompt"] for row in group_rows],
                runtime_features={
                    DISABLED_EVALUATORS_RUNTIME_FEATURE:
                        DIAGNOSTIC_ONLY_EVALUATORS,
                },
            )
        )
        return [float(matrix[group][rollout].reward) for group, rollout in positions]


def build_evaluation_dataloader(
    records: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    batch_size: int,
    max_prompt_length: int,
    pad_to_multiple_of: int | None,
    num_workers: int,
    sample_indices: Sequence[int] | None = None,
) -> Any:
    import torch
    from torch.utils.data import DataLoader

    dataset = PromptDataset(records)
    if sample_indices is not None:
        if len(sample_indices) != len(dataset):
            raise ValueError("Evaluation records and sample indices must align.")
        for row, index in zip(dataset.records, sample_indices):
            row["sample_index"] = int(index)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=DynamicPromptCollator(
            tokenizer=tokenizer,
            max_prompt_length=max_prompt_length,
            pad_to_multiple_of=pad_to_multiple_of,
        ),
    )


class TrainingBatchCollator:
    """Keep provenance out of TRL's collator and model keyword arguments."""

    def __init__(self, collator: Any) -> None:
        self.collator = collator

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        import torch

        indices = [int(row["_training_sample_index"]) for row in features]
        batch = self.collator([
            {key: value for key, value in row.items() if key != "_training_sample_index"}
            for row in features
        ])
        batch["_training_sample_index"] = torch.tensor(indices)
        return batch


def tracked_trainer_class(base: type, algorithm: str) -> type:
    """Track consumed rows without changing upstream optimization or sampling."""

    class TrackedTrainer(base):
        def _set_signature_columns_if_needed(self):
            super()._set_signature_columns_if_needed()
            if "_training_sample_index" not in self._signature_columns:
                self._signature_columns.append("_training_sample_index")

        def _generate_and_score_completions(self, inputs):
            import torch

            outputs = super()._generate_and_score_completions(inputs)
            # TRL shuffles, splits and reuses this tensor with its completion buffer.
            outputs["_training_sample_index"] = torch.tensor(
                [int(row["sample_index"]) for row in inputs],
                device=self.accelerator.device,
            )
            return outputs

        def _prepare_inputs(self, inputs):
            prepared = super()._prepare_inputs(inputs)
            if algorithm == "grpo" and self.model.training:
                prepared = dict(prepared)
                indices = prepared.pop("_training_sample_index")
                self.training_batch_indices.extend(indices.detach().cpu().tolist())
            return prepared

        def training_step(self, model, inputs, *args, **kwargs):
            if algorithm == "sft":
                inputs = dict(inputs)
                indices = inputs.pop("_training_sample_index")
                self.training_batch_indices.extend(indices.detach().cpu().tolist())
            return super().training_step(model, inputs, *args, **kwargs)

    return TrackedTrainer


def make_callbacks(
    runtime: SimpleNamespace,
    *,
    evaluator: Evaluator,
    tokenizer: Any,
    config: Any,
    is_main_process: bool,
    run_store: Any,
) -> tuple[list[Any], Any | None, Any]:
    """Create local telemetry and optional deterministic evaluator callbacks."""

    pending_trainer_rows: list[dict[str, Any]] = []
    training_batch_interval = getattr(config, "training_batch_interval", 0)

    class LocalTelemetryCallback(runtime.TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            del args, kwargs
            if not is_main_process or not logs:
                return control
            metrics = {}
            for name, value in logs.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    metrics[f"trainer/{name}"] = float(value)
            if metrics:
                pending_trainer_rows.append({
                    "iteration": int(state.global_step),
                    "event": "trainer_log",
                    **metrics,
                })
                headlines = []
                for name in ("loss", "reward", "kl", "learning_rate"):
                    metric_name = f"trainer/{name}"
                    if metric_name not in metrics:
                        continue
                    value = metrics[metric_name]
                    rendered = (
                        f"{value:.3e}" if name == "learning_rate"
                        else f"{value:.4f}"
                    )
                    headlines.append(f"{metric_name}: {rendered}")
                if headlines:
                    Logger.info(
                        "Iteration %d | %s",
                        int(state.global_step),
                        " | ".join(headlines),
                    )
            return control

    class DeterministicEvaluationCallback(runtime.TrainerCallback):
        def __init__(self) -> None:
            self.trainer = None
            self.loaders: dict[str, Any] = {}
            self.last_evaluated_step = -1

        def bind(self, trainer: Any, loaders: Mapping[str, Any]) -> None:
            self.trainer = trainer
            self.loaders = dict(loaders)

        def _run(self, step: int, scopes: Sequence[str], model: Any) -> None:
            if self.trainer is None or step == self.last_evaluated_step:
                return
            accelerator = self.trainer.accelerator
            accelerator.wait_for_everyone()
            metrics: dict[str, float] = {}
            details = {}
            for scope in scopes:
                values = evaluate_model(
                    model=model,
                    tokenizer=tokenizer,
                    dataloader=self.loaders[scope],
                    accelerator=accelerator,
                    evaluator=evaluator,
                    max_new_tokens=config.max_new_tokens,
                    data_source=config.dataset,
                    verbose=(
                        getattr(config, "training_batch_verbose", False)
                        if scope == "training_batch"
                        else getattr(config, "validation_verbose", False)
                    ),
                )
                values["split"] = scope
                metrics.update(evaluation_metrics(values, scope))
                details[scope] = values
            if is_main_process:
                Logger.add(
                    "evaluation_metrics",
                    {"iteration": int(step), **metrics},
                )
                for scope, values in details.items():
                    Logger.add(
                        f"evaluations/{scope}",
                        {
                            "scope": scope,
                            "iteration": int(step),
                            "data": values,
                        },
                    )
                headlines = [
                    f"{name}: {float(metrics[name]):.4f}"
                    for name in ("training_batch/reward_mean", "validation/reward_mean")
                    if name in metrics
                ]
                if headlines:
                    Logger.info("Iteration %d | %s", step, " | ".join(headlines))
            self.last_evaluated_step = step
            accelerator.wait_for_everyone()

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            del args, kwargs
            if config.validation_interval:
                self._run(
                    int(state.global_step), ("validation", "training_batch"), model
                )
            return control

        def on_step_end(self, args, state, control, model=None, **kwargs):
            del args, kwargs
            step = int(state.global_step)
            scopes = []
            if training_batch_interval:
                indices = self.trainer.training_batch_indices
                self.trainer.training_batch_indices = []
                if step and step % training_batch_interval == 0:
                    if self.trainer.accelerator.num_processes > 1:
                        from accelerate.utils import gather_object

                        indices = gather_object(indices)
                    # One deterministic rollout per tuple, including GRPO tuples
                    # repeated for multiple sampled completions.
                    indices = list(dict.fromkeys(indices))
                    records = [self.trainer.training_batch_records[i] for i in indices]
                    # A small union must not be padded by repeating the same
                    # sample inside one local scoring batch: scorer identities
                    # are unique within a batch.
                    local_batch_size = min(
                        config.per_device_eval_batch_size,
                        max(1, math.ceil(
                            len(records) / self.trainer.accelerator.num_processes
                        )),
                    )
                    loader = build_evaluation_dataloader(
                        records,
                        tokenizer=tokenizer,
                        batch_size=local_batch_size,
                        max_prompt_length=config.max_prompt_length,
                        pad_to_multiple_of=config.pad_to_multiple_of,
                        num_workers=0,
                        sample_indices=indices,
                    )
                    # All ranks have the same union; Accelerate shards it once and
                    # removes padding duplicates when gathering evaluation metrics.
                    self.loaders["training_batch"] = (
                        self.trainer.accelerator.prepare_data_loader(loader)
                    )
                    scopes.append("training_batch")
            if (
                config.validation_interval
                and step
                and step % config.validation_interval == 0
            ):
                scopes.append("validation")
            if scopes:
                self._run(step, scopes, model)
            return control

    class NativeCheckpointLinkCallback(runtime.TrainerCallback):
        """Expose native Trainer checkpoints through the canonical iteration tree."""

        def on_save(self, args, state, control, **kwargs):
            del kwargs
            if not is_main_process:
                return control
            step = int(state.global_step)
            checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
            if not checkpoint.is_dir():
                raise RuntimeError(
                    f"Trainer reported checkpoint {step}, but {checkpoint} is absent."
                )
            iteration = run_store.iteration_name(step)
            run_store.replace_relative_link(
                Path("iterations") / iteration / "checkpoint",
                checkpoint,
            )
            run_store.replace_link(
                "last_iteration",
                run_store.iteration_path(step),
            )
            return control

    class TelemetryFlushCallback(runtime.TrainerCallback):
        """Flush after producer callbacks, and only on the shared-output rank."""

        @staticmethod
        def _flush_live(step: int) -> None:
            if is_main_process and Logger.has_bins():
                Logger.flush(step)

        @staticmethod
        def _flush_pending() -> None:
            if not is_main_process or not pending_trainer_rows:
                return
            grouped: dict[int, list[dict[str, Any]]] = {}
            for row in pending_trainer_rows:
                grouped.setdefault(int(row["iteration"]), []).append(row)
            pending_trainer_rows.clear()
            for step in sorted(grouped):
                Logger.add("metrics", {"events": grouped[step]})
                Logger.flush(step)

        def on_train_begin(self, args, state, control, **kwargs):
            del args, kwargs
            # A requested pre-training evaluation is produced by the preceding callback
            # at step zero and must not be filed under the first optimizer step.
            self._flush_live(int(state.global_step))
            return control

        def on_step_end(self, args, state, control, **kwargs):
            del args, kwargs
            # Transformers emits the step's Trainer.log()/on_log after on_step_end.
            # Flush evaluation bins for this step first, then trainer rows queued by the
            # preceding logging cadence under the iteration each row actually records.
            self._flush_live(int(state.global_step))
            self._flush_pending()
            return control

        def finish(self, step: int, completion: Mapping[str, Any]) -> None:
            """Drain final Trainer logs together with the controller completion row."""
            if not is_main_process:
                return
            pending_trainer_rows.append(dict(completion))
            self._flush_live(int(step))
            self._flush_pending()

    callbacks = [LocalTelemetryCallback()]
    evaluation_callback = None
    if config.validation_interval or training_batch_interval:
        evaluation_callback = DeterministicEvaluationCallback()
        callbacks.append(evaluation_callback)
    if config.ckpt_interval:
        callbacks.append(NativeCheckpointLinkCallback())
    telemetry_callback = TelemetryFlushCallback()
    callbacks.append(telemetry_callback)
    return callbacks, evaluation_callback, telemetry_callback
