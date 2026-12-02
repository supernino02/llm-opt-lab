"""YAML-only entrypoint for the zeroth-order pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from src.core.catalog import load_plugins
from src.core.configuration import (
    add_config_arguments,
    load_pipeline_config,
    smoke_progress,
)
from src.core.errors import (
    CLIArgumentError,
    TEMPORARY_FAILURE_EXIT_CODE,
    TransientRuntimeError,
)
from src.core.zo_checkpoint_export import (
    checkpoint_base_model,
    is_zo_checkpoint_directory,
)
from src.configuration_schema import zo_config_schema
from src.core.evaluation.factory import build_evaluator_from_config
from src.core.model_assets import load_tokenizer, resolve_model_snapshot
from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order import bootstrap as _zo_bootstrap
from src.pipelines.zeroth_order.bootstrap import (
    build_inference_engine,
    configure_logging,
    configure_vllm_runtime,
    prepare_cuda_runtime,
    validate_vllm_environment,
)
from src.pipelines.zeroth_order.catalog import load_evolution_strategies
from src.pipelines.zeroth_order.config import ZOConfig, ZOExperimentSpec
from src.pipelines.zeroth_order.runtime.capacity import read_model_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zeroth-order optimization from a strict YAML configuration.",
        allow_abbrev=False,
    )
    add_config_arguments(parser, normalize_layer=ZOExperimentSpec.normalize_layer)
    return parser


def parse_global_arguments(argv: Sequence[str] | None = None) -> tuple[ZOConfig, argparse.Namespace]:
    namespace = build_parser().parse_intermixed_args(argv)
    if namespace.help_config:
        print(json.dumps(zo_config_schema(), indent=2))
        sys.exit(0)
    load_plugins("src.tasks")
    load_evolution_strategies()
    spec = load_pipeline_config(
        ZOExperimentSpec,
        default_name="zo.yaml",
        config=namespace.config,
        config_yaml=namespace.config_yaml,
    )
    config = ZOConfig.from_spec(spec)
    config.resolve_run_name()
    config.ray_temp_dir = os.environ.get("LLM_OPT_RAY_TEMP_DIR")
    return config, namespace


def validate_arguments(config: ZOConfig, prepare_runs_dir: bool = True) -> None:
    config.validate()
    validate_vllm_environment()
    if prepare_runs_dir:
        config.runs_dir.mkdir(parents=True, exist_ok=True)
        if not config.runs_dir.is_dir():
            raise CLIArgumentError(f"artifact_root is not a directory: {config.runs_dir}")
    if config.model_dtype != "float32" and not config.anchor_model:
        Logger.warning(
            "Candidate reversal is inexact in %s and its error accumulates across "
            "iterations. Enable tensors.anchor_model for exact committed-model restoration.",
            config.model_dtype,
        )


def _build_evaluator(config: ZOConfig):
    verbose = (
        config.training_batch_verbose
        or config.validation_verbose
        or config.perturbations_verbose
    )
    return build_evaluator_from_config(
        config.spec.evaluation,
        verbose=verbose,
        max_workers=config.max_workers,
    )


def _smoke_run(config: ZOConfig, output_format: str) -> int:
    """Preload required assets and validate CPU-visible runtime contracts."""
    local_model_path = Path(config.model_name).expanduser()
    if is_zo_checkpoint_directory(local_model_path):
        smoke_progress("ZO", "inspecting the local checkpoint")
        snapshot_path = local_model_path.resolve()
        tokenizer_model = checkpoint_base_model(snapshot_path)
        smoke_progress("ZO", "loading the source tokenizer")
        tokenizer = load_tokenizer(tokenizer_model)
    else:
        if local_model_path.exists():
            smoke_progress("ZO", "using the local model path")
        else:
            smoke_progress("ZO", "downloading the model snapshot")
        snapshot_path = resolve_model_snapshot(config.spec.model)
        smoke_progress("ZO", "loading the tokenizer")
        tokenizer = load_tokenizer(config.spec.model, model_path=snapshot_path)
    smoke_progress("ZO", "validating task data")
    evaluator = _build_evaluator(config)
    try:
        data_handler = _zo_bootstrap.create_native_dataset_view(config, tokenizer)
        train = _zo_bootstrap.preflight_dataset(config, evaluator, data_handler)
    finally:
        evaluator.close()
    preflight_vram_gib = os.environ.get("LLM_OPT_PREFLIGHT_VRAM_GB")
    if preflight_vram_gib is not None:
        try:
            assumed_vram_gib = int(preflight_vram_gib)
        except ValueError as exc:
            raise CLIArgumentError(
                "LLM_OPT_PREFLIGHT_VRAM_GB must be a positive integer."
            ) from exc
        if assumed_vram_gib <= 0:
            raise CLIArgumentError(
                "LLM_OPT_PREFLIGHT_VRAM_GB must be a positive integer."
            )
        smoke_progress(
            "ZO",
            f"previewing vLLM memory capacity for {assumed_vram_gib} GiB VRAM",
        )
        capacity_config = config
        if is_zo_checkpoint_directory(local_model_path):
            capacity_config = replace(
                config,
                model_name=tokenizer_model.id,
                model_revision=None,
            )
        _zo_bootstrap.resolve_zo_chunk_size(capacity_config)
        _zo_bootstrap.resolve_gpu_memory_utilization(
            capacity_config,
            assumed_vram_bytes=assumed_vram_gib * (1024 ** 3),
        )
    model_config_path = snapshot_path / "config.json"
    if model_config_path.is_file():
        smoke_progress("ZO", "checking model context length")
        model_config = read_model_config(
            str(snapshot_path),
            revision=config.model_revision,
        )
        max_position_embeddings = model_config.get("max_position_embeddings")
        if (
            isinstance(max_position_embeddings, int)
            and not isinstance(max_position_embeddings, bool)
            and max_position_embeddings < config.max_model_len
        ):
            raise CLIArgumentError(
                f"Model context length is too small for dataset {config.dataset!r}: "
                f"requires {config.max_model_len} tokens, but config.json sets "
                f"max_position_embeddings={max_position_embeddings}."
            )
    smoke_progress("ZO", "checking the artifact directory")
    config.runs_dir.mkdir(parents=True, exist_ok=True)
    probe = config.runs_dir / ".llm-opt-write-probe"
    probe.touch(exist_ok=False)
    probe.unlink()
    report = {
        "status": "ok",
        "pipeline": "zo",
        "experiment": config.run_name,
        "model": config.model_name,
        "model_snapshot": str(snapshot_path),
        "task": config.dataset,
        "train_samples": train.sample_count,
        "runtime": {
            "effective_cpus": config.num_physical_cpus,
            "gpus": config.num_physical_gpus,
            "model_dtype": config.model_dtype,
            "state_dtype": config.state_dtype,
            "buffer_dtype": config.buffer_dtype,
            "noise_dtype": config.noise_dtype,
            "anchor_model": config.anchor_model,
        },
        "artifact_root": str(config.runs_dir),
        "config": config.serialized_config(),
    }
    if output_format == "json":
        print(json.dumps(report, sort_keys=True))
    else:
        print("ZO smoke run: PASS")
        for key, value in report.items():
            if key != "status":
                print(f"  {key}: {value}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args, operational = parse_global_arguments(argv)
    validate_arguments(args, prepare_runs_dir=not operational.smoke_run)
    if operational.smoke_run:
        return _smoke_run(args, operational.output_format)

    EnvManager = prepare_cuda_runtime(args)
    evaluator = _build_evaluator(args)
    output_prepared = False
    environment_initialized = False
    engine = None
    run_store = None
    try:
        Logger.prepare_output(
            enable_stdout=not args.disable_stdout,
            enable_library_output=args.enable_library_output,
        )
        output_prepared = True
        initialization_started = time.perf_counter()
        configured_model_path = Path(args.model_name).expanduser()
        resolved_model_path = resolve_model_snapshot(args.spec.model)
        selected_layout = (not args.spec.tensors.selection.unrestricted or args.spec.tensors.indexing != "identity"
                           or args.spec.model.lora is not None)
        if selected_layout or (
            configured_model_path.is_dir()
            and not (configured_model_path / "config.json").is_file()
        ):
            args.model_name = str(resolved_model_path)
        if selected_layout:
            args.model_revision = None
        Logger.info("Loading tokenizer for %s.", args.model_name)
        tokenizer_started = time.perf_counter()
        tokenizer = load_tokenizer(args.spec.model, model_path=resolved_model_path)
        Logger.info(
            "(%.2fs) Tokenizer for %s initialized.",
            time.perf_counter() - tokenizer_started,
            args.model_name,
        )
        data_started = time.perf_counter()
        data_handler = _zo_bootstrap.create_native_dataset_view(args, tokenizer)
        _zo_bootstrap.preflight_dataset(args, evaluator, data_handler)
        Logger.info(
            "(%.2fs) Dataset setup and preflight completed.",
            time.perf_counter() - data_started,
        )
        configure_vllm_runtime(args, evaluator)
        _zo_bootstrap.resolve_zo_chunk_size(args)
        _zo_bootstrap.resolve_gpu_memory_utilization(args)
        run_store = configure_logging(evaluator, args)
        lora_started = time.perf_counter()
        lora_config = _zo_bootstrap.resolve_lora(args, run_store)
        if lora_config is not None:
            Logger.info(
                "(%.2fs) LoRA adapter resolved.",
                time.perf_counter() - lora_started,
            )

        placement_groups = EnvManager.initialize_cluster(
            global_seed=args.global_seed,
            num_physical_cpus=args.num_physical_cpus,
            num_physical_gpus=args.num_physical_gpus,
            physical_gpus=args.physical_gpus,
            ray_temp_dir=args.ray_temp_dir,
            ray_object_store_memory=args.ray_object_store_memory,
            deterministic=args.deterministic,
        )
        environment_initialized = True
        engine = build_inference_engine(args, placement_groups, lora_config=lora_config)
        trainer = _zo_bootstrap.build_trainer(
            args,
            data_handler,
            evaluator,
            engine,
            run_store,
            env_manager=EnvManager,
            base_model_path=resolved_model_path,
        )
        Logger.info(
            "(%.2fs) ZO initialization completed; starting training.",
            time.perf_counter() - initialization_started,
        )
        trainer.train(args.num_iterations)
        run_store.update_manifest(
            status="completed",
            completed_iteration=args.num_iterations,
        )
        return 0
    except BaseException:
        if run_store is not None:
            run_store.update_manifest(status="failed")
        raise
    finally:
        try:
            evaluator.close()
        except Exception:
            Logger.exception("Evaluator resources did not close cleanly.")
        if engine is not None:
            try:
                engine.cleanup()
            except Exception:
                Logger.exception("Inference resources did not close cleanly.")
        if environment_initialized:
            try:
                EnvManager.shutdown_cluster()
            except Exception:
                Logger.exception("Ray resources did not close cleanly.")
        if output_prepared:
            Logger.close()


def cli(argv: Sequence[str] | None = None) -> int:
    try:
        return main(argv)
    except TransientRuntimeError as exc:
        sys.stderr.write(f"{Path(sys.argv[0]).name}: temporary runtime error: {exc}\n")
        return TEMPORARY_FAILURE_EXIT_CODE
    except (CLIArgumentError, ValidationError, ValueError, OSError, RuntimeError) as exc:
        sys.stderr.write(f"{Path(sys.argv[0]).name}: configuration error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())
