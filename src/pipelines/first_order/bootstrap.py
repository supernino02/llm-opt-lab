"""Compose dataset/evaluator services around pinned upstream TRL trainers."""

from __future__ import annotations

import os
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.core.catalog import load_plugins
from src.core.data.factory import create_native_dataset_view as create_registered_view
from src.core.evaluation import build_evaluator_tree
from src.core.evaluation.factory import build_evaluator_from_config
from src.core.model_assets import load_tokenizer
from src.core.run.store import RunStore
from src.core.run.telemetry import Logger
from src.pipelines.first_order.catalog import load_algorithms
from src.pipelines.first_order.config import (
    DIAGNOSTIC_ONLY_EVALUATORS,
    OPEN_R1_REFERENCE_COMMIT,
    PINNED_TRL_VERSION,
    TRL_REFERENCE_COMMIT,
    FirstOrderConfig,
    resolve_token_limits,
)


def requires_validation_split(config: FirstOrderConfig) -> bool:
    return bool(config.validation_interval)


def create_native_dataset_view(
    config: FirstOrderConfig,
    tokenizer: Any,
    *,
    load_validation: bool = True,
):
    """Load normalized records without imposing native batch order on FO."""
    splits = ("train", "validation") if load_validation else ("train",)
    return create_registered_view(
        config.dataset,
        tokenizer,
        data=config.spec.data,
        max_response_length=config.spec.evaluation.generation.max_response_length,
        max_train_samples=config.max_samples,
        max_validation_samples=config.validation_max_samples,
        # Native Trainer owns first-order train/evaluation batching.
        load_splits=splits,
    )


def create_evaluator(
    config: FirstOrderConfig,
    *,
    max_workers: int | None = None,
):
    return build_evaluator_from_config(
        config.spec.evaluation,
        verbose=config.validation_verbose,
        max_workers=config.max_workers if max_workers is None else max_workers,
    )


def create_training_evaluator(
    config: FirstOrderConfig,
    *,
    max_workers: int | None = None,
):
    """Build the response-only GRPO reward tree.

    Diagnostic evaluators remain in deterministic evaluation, but excluding them
    before weight normalization guarantees that they cannot rescale advantages.
    """
    response_evaluators = [
        (name, weight)
        for name, weight in config.evaluation
        if name not in DIAGNOSTIC_ONLY_EVALUATORS and weight != -1
    ]
    if not response_evaluators:
        raise ValueError("GRPO requires a nonzero response-dependent evaluator.")
    return build_evaluator_tree(
        response_evaluators,
        verbose=config.validation_verbose,
        timeout_seconds=config.timeout_seconds,
        max_workers=config.max_workers if max_workers is None else max_workers,
    )


def _requires_distinct_training_evaluator(config: FirstOrderConfig) -> bool:
    """Return whether GRPO's reward tree differs from deterministic evaluation."""
    return any(
        name in DIAGNOSTIC_ONLY_EVALUATORS or weight == -1
        for name, weight in config.evaluation
    )


def _local_evaluator_worker_budget(
    *,
    job_workers: int,
    world_size: int,
    evaluator_trees_per_rank: int,
) -> int:
    """Divide the FO job-wide process budget across ranks and owned trees."""
    if min(job_workers, world_size, evaluator_trees_per_rank) <= 0:
        raise ValueError("Evaluator worker-budget inputs must be greater than zero.")
    return max(1, job_workers // (world_size * evaluator_trees_per_rank))


def _configure_main_run(
    config: FirstOrderConfig,
    evaluator: Any,
    algorithm_type: type,
) -> RunStore:
    del evaluator, algorithm_type
    payload = config.serialized_config()
    store = RunStore.open(
        config.runs_dir,
        config=payload,
        experiment_name=config.run_name,
        num_iterations=config.num_iterations,
    )
    store.update_manifest(
        implementation={
            "open_r1_commit": OPEN_R1_REFERENCE_COMMIT,
            "trl_version": PINNED_TRL_VERSION,
            "trl_commit": TRL_REFERENCE_COMMIT,
        }
    )
    Logger.configure(
        store,
        enable_stdout=not config.disable_stdout,
        enable_library_output=config.enable_library_output,
        wandb_sync_online=config.wandb_sync,
        wandb_project=config.project_name,
        wandb_run_name=config.run_name,
        wandb_config=payload,
        scope_verbose={
            "training_batch": config.training_batch_verbose,
            "validation": config.validation_verbose,
        },
    )
    return store


def _broadcast_run_store(
    state: Any,
    store: RunStore | None,
    *,
    num_iterations: int,
) -> RunStore:
    from accelerate.utils import broadcast_object_list

    value = [str(store.path) if store is not None else None]
    if state.num_processes > 1:
        broadcast_object_list(value, from_process=0)
    if value[0] is None:
        raise RuntimeError("Rank zero did not publish an FO run directory.")
    return (
        store
        if store is not None
        else RunStore(Path(value[0]), num_iterations=num_iterations)
    )


def _model_dtype(model: Any) -> Any:
    import torch

    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        return dtype
    for parameter in model.parameters():
        if parameter.is_floating_point():
            return parameter.dtype
    return torch.float32


def _load_model_and_peft(
    runtime: Any,
    config: FirstOrderConfig,
) -> tuple[Any, Any | None]:
    import torch

    dtype = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[config.model_dtype]
    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": config.trust_remote_code,
    }
    if config.model_revision is not None:
        model_kwargs["revision"] = config.model_revision
    if config.attn_implementation is not None:
        model_kwargs["attn_implementation"] = config.attn_implementation
    model = runtime.AutoModelForCausalLM.from_pretrained(
        config.model_name,
        **model_kwargs,
    )

    peft_config = None
    if config.lora_adapter_path is not None:
        adapter_path = Path(config.lora_adapter_path).expanduser().resolve()
        if not adapter_path.is_dir():
            raise FileNotFoundError(
                f"LoRA adapter directory does not exist: {adapter_path}"
            )
        model = runtime.PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=True,
        )
        saved = model.peft_config.get("default")
        if (
            saved is not None
            and config.lora_rank is not None
            and saved.r != config.lora_rank
        ):
            raise ValueError(
                f"model.lora.rank={config.lora_rank} does not match saved adapter "
                f"rank {saved.r}."
            )
        if (
            saved is not None
            and config.lora is not None
            and saved.lora_alpha != config.lora
        ):
            Logger.warning(
                "Existing adapter alpha %s is authoritative; model.lora.alpha=%s is ignored.",
                saved.lora_alpha,
                config.lora,
            )
    elif config.lora is not None:
        placement = getattr(config.spec.model.lora, "placement", None)
        from src.core.lora.selection import plan_lora_selection
        targets = list(plan_lora_selection(model.config.to_dict(), placement,
                                           rank=config.lora_rank).target_modules)
        peft_config = runtime.LoraConfig(
            r=int(config.lora_rank),
            lora_alpha=int(config.lora),
            target_modules=targets,
            bias="none",
            task_type=runtime.TaskType.CAUSAL_LM,
        )
    return model, peft_config


def _common_training_args(
    config: FirstOrderConfig,
    *,
    output_dir: Path,
    model_dtype: Any,
) -> dict[str, Any]:
    import torch

    return {
        "output_dir": str(output_dir),
        "run_name": config.run_name,
        "seed": config.seed,
        "data_seed": config.seed,
        "full_determinism": config.spec.runtime.deterministic,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "max_steps": config.num_iterations,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "max_grad_norm": config.gradient_clip_norm,
        "warmup_ratio": config.warmup_ratio,
        "lr_scheduler_type": config.lr_scheduler_type,
        "optim": config.optim,
        "bf16": model_dtype == torch.bfloat16,
        "fp16": model_dtype == torch.float16,
        "gradient_checkpointing": config.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": config.data_loader_workers,
        "logging_strategy": "steps",
        "logging_steps": config.logging_steps,
        "save_strategy": "steps" if config.ckpt_interval else "no",
        "save_steps": max(1, config.ckpt_interval),
        "save_total_limit": config.save_total_limit,
        "eval_strategy": "no",
        "report_to": [],
        "disable_tqdm": not config.enable_library_output,
        # GRPO maps the shared setting to its purpose-built fused loss below. SFT
        # rejects it because TRL 0.18 would drop completion_mask.
        "use_liger_kernel": False,
    }


def _build_trainer(
    runtime: Any,
    *,
    config: FirstOrderConfig,
    model: Any,
    peft_config: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    callbacks: list[Any],
    evaluator: Any,
) -> Any:
    from src.pipelines.first_order.runtime.batching import grpo_records, sft_records
    from src.pipelines.first_order.trainer import (
        EvaluatorReward, TrainingBatchCollator, tracked_trainer_class,
    )

    track_batch = bool(getattr(config, "training_batch_interval", 0))

    common = _common_training_args(
        config,
        output_dir=output_dir,
        model_dtype=_model_dtype(model),
    )
    if config.algorithm == "sft":
        args = runtime.SFTConfig(
            **common,
            max_length=config.max_prompt_length + config.max_target_length,
            completion_only_loss=True,
            packing=config.packing,
            padding_free=config.padding_free,
            pad_to_multiple_of=config.pad_to_multiple_of,
            dataset_num_proc=(config.data_loader_workers or None),
        )
        rows = sft_records(records)
        if track_batch:
            for index, row in enumerate(rows):
                row["_training_sample_index"] = index
        dataset = runtime.Dataset.from_list(rows)
        trainer_type = (
            tracked_trainer_class(runtime.SFTTrainer, "sft")
            if track_batch else runtime.SFTTrainer
        )
        trainer = trainer_type(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
            callbacks=callbacks,
        )
        if track_batch:
            trainer.data_collator = TrainingBatchCollator(trainer.data_collator)
            trainer.training_batch_indices = []
            trainer.training_batch_records = records
        return trainer

    # Required by vLLM V1 colocated external_launcher + in-process weight sync.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    args = runtime.GRPOConfig(
        **common,
        remove_unused_columns=False,
        max_prompt_length=config.max_prompt_length,
        max_completion_length=config.max_new_tokens,
        num_generations=config.n_rollouts,
        generation_batch_size=config.generation_batch_size,
        steps_per_generation=config.steps_per_generation,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        min_p=config.min_p,
        repetition_penalty=config.repetition_penalty,
        beta=config.kl_coef,
        num_iterations=config.policy_iterations,
        epsilon=config.clip_eps,
        epsilon_high=config.epsilon_high,
        scale_rewards=config.scale_rewards,
        loss_type=config.loss_type,
        mask_truncated_completions=config.mask_truncated_completions,
        disable_dropout=config.disable_dropout,
        use_liger_loss=config.use_liger_kernel,
        use_vllm=True,
        vllm_mode="colocate",
    )
    dataset = runtime.Dataset.from_list(grpo_records(records))
    trainer_type = (
        tracked_trainer_class(runtime.GRPOTrainer, "grpo")
        if track_batch else runtime.GRPOTrainer
    )
    trainer = trainer_type(
        model=model,
        reward_funcs=EvaluatorReward(evaluator, data_source=config.dataset),
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    if track_batch:
        trainer.training_batch_indices = []
        trainer.training_batch_records = records
    return trainer


def run_pipeline(config: FirstOrderConfig) -> Any:
    """Run exact TRL training while retaining platform data/evaluation services."""
    if config.algorithm == "grpo":
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from src.pipelines.first_order.trainer import (
        build_evaluation_dataloader,
        configure_fo_library_output,
        make_callbacks,
        remove_default_trainer_output_callbacks,
        require_fo_dependencies,
    )

    runtime = require_fo_dependencies()
    configure_fo_library_output(
        runtime,
        enabled=Logger.is_library_output_enabled(),
    )
    from accelerate import PartialState

    load_plugins("src.tasks")
    algorithms = load_algorithms()
    algorithm_type = algorithms[config.algorithm]
    state = PartialState()

    with state.main_process_first():
        tokenizer = load_tokenizer(
            config.spec.model,
            padding_side="left" if config.algorithm == "grpo" else "right",
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError(
                    "The model tokenizer defines neither pad nor EOS token."
                )
            tokenizer.pad_token = tokenizer.eos_token
        handler = create_native_dataset_view(
            config,
            tokenizer,
            load_validation=requires_validation_split(config),
        )

    # ``runtime.cpus`` is a job-wide FO evaluator budget. Most GRPO runs reuse
    # the response evaluator for deterministic passes. A diagnostic-only evaluator
    # (currently log_prob) requires a separate response-only reward tree, so its
    # process allowance is divided again. ZO construction remains unchanged.
    distinct_training_evaluator = (
        config.algorithm == "grpo"
        and _requires_distinct_training_evaluator(config)
    )
    evaluator_trees_per_rank = 2 if distinct_training_evaluator else 1
    local_evaluator_workers = _local_evaluator_worker_budget(
        job_workers=config.max_workers,
        world_size=state.num_processes,
        evaluator_trees_per_rank=evaluator_trees_per_rank,
    )
    evaluator = create_evaluator(
        config,
        max_workers=local_evaluator_workers,
    )
    try:
        training_evaluator = (
            create_training_evaluator(
                config,
                max_workers=local_evaluator_workers,
            )
            if distinct_training_evaluator
            else evaluator
        )
    except BaseException:
        evaluator.close()
        raise
    capability_records = [
        handler.preflight(evaluator, split="train")
    ]
    if requires_validation_split(config):
        capability_records.append(
            handler.preflight(evaluator, split="validation")
        )
    config = replace(config, dataset=handler.dataset_name)
    config = resolve_token_limits(config, capability_records)
    batch_plan = config.batch_plan(world_size=state.num_processes)

    main_store = None
    if state.is_main_process:
        main_store = _configure_main_run(
            config,
            evaluator,
            algorithm_type,
        )
    run_store = _broadcast_run_store(
        state,
        main_store,
        num_iterations=config.num_iterations,
    )
    trainer_output = run_store.directory("trainer")
    if state.is_main_process:
        Logger.info(
            "FO batch plan: world=%d, per-device train=%d, accumulation=%d, "
            "effective global=%d, per-device eval=%d%s; evaluator workers=%d "
            "job-wide (%d per tree, %d tree(s) per rank).",
            batch_plan.world_size,
            batch_plan.per_device_train_batch_size,
            batch_plan.gradient_accumulation_steps,
            batch_plan.effective_global_batch_size,
            config.per_device_eval_batch_size,
            (
                ", generation global=%d, generation local=%d, "
                "steps/generation=%d, unique prompts/generation=%d"
                % (
                    batch_plan.generation_batch_size,
                    batch_plan.local_generation_batch_size,
                    batch_plan.steps_per_generation,
                    batch_plan.unique_prompts_per_generation_batch,
                )
                if config.algorithm == "grpo"
                else ""
            ),
            config.max_workers,
            local_evaluator_workers,
            evaluator_trees_per_rank,
        )

    with state.main_process_first():
        model, peft_config = _load_model_and_peft(runtime, config)

    callbacks, evaluation_callback, telemetry_callback = make_callbacks(
        runtime,
        evaluator=evaluator,
        tokenizer=tokenizer,
        config=config,
        is_main_process=state.is_main_process,
        run_store=run_store,
    )
    trainer = _build_trainer(
        runtime,
        config=config,
        model=model,
        peft_config=peft_config,
        tokenizer=tokenizer,
        records=handler.get_dataset("train"),
        output_dir=trainer_output,
        callbacks=callbacks,
        evaluator=training_evaluator,
    )
    remove_default_trainer_output_callbacks(
        trainer,
        runtime,
        enabled=Logger.is_library_output_enabled(),
    )

    if evaluation_callback is not None:
        loaders = {}
        scopes = ["validation", "training_batch"] if config.validation_interval else []
        for scope in scopes:
            sample_indices = None
            if scope == "training_batch":
                # Match ZO's independent iteration-zero train sample without
                # consuming or changing the native Trainer's sampling state.
                records = handler.get_dataset("train")
                sample_indices = random.Random(config.validation_seed).sample(
                    range(len(records)),
                    min(len(records), len(handler.get_dataset("validation"))),
                )
                records = [records[index] for index in sample_indices]
            else:
                records = handler.get_dataset(scope)
            loader = build_evaluation_dataloader(
                records,
                tokenizer=tokenizer,
                batch_size=config.per_device_eval_batch_size,
                max_prompt_length=config.max_prompt_length,
                pad_to_multiple_of=config.pad_to_multiple_of,
                num_workers=config.data_loader_workers,
                sample_indices=sample_indices,
            )
            loaders[scope] = trainer.accelerator.prepare_data_loader(loader)
        evaluation_callback.bind(trainer, loaders)

    preload_started = time.perf_counter()
    preloaded_workers = evaluator.preload()
    if training_evaluator is not evaluator:
        preloaded_workers += training_evaluator.preload()
    trainer.accelerator.wait_for_everyone()
    if trainer.accelerator.is_main_process:
        Logger.info(
            "(%.2fs) Preloaded %d evaluator worker process(es) per FO rank "
            "before Trainer timing.",
            time.perf_counter() - preload_started,
            preloaded_workers,
        )
    try:
        output = trainer.train()
        final_dir = trainer_output / "final"
        trainer.save_model(str(final_dir))
        if trainer.accelerator.is_main_process:
            tokenizer.save_pretrained(final_dir)
            completion = {
                "event": "train_complete",
                "iteration": int(trainer.state.global_step),
                "effective_global_batch_size": (
                    batch_plan.effective_global_batch_size
                ),
                "generation_batch_size": batch_plan.generation_batch_size,
                "local_generation_batch_size": (
                    batch_plan.local_generation_batch_size
                ),
                "unique_prompts_per_generation_batch": (
                    batch_plan.unique_prompts_per_generation_batch
                ),
            }
            telemetry_callback.finish(int(trainer.state.global_step), completion)
            run_store.update_manifest(
                status="completed",
                completed_iteration=int(trainer.state.global_step),
            )
        trainer.accelerator.wait_for_everyone()
        return output
    except BaseException:
        if trainer.accelerator.is_main_process:
            run_store.update_manifest(
                status="failed",
                completed_iteration=int(trainer.state.global_step),
            )
        raise
    finally:
        if training_evaluator is not evaluator:
            training_evaluator.close()
        evaluator.close()
