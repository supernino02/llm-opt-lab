"""Data pipeline, tokenizer setup, capability preflight, and evaluator construction."""

from __future__ import annotations

import time

from src.core.catalog import load_plugins
from src.core.errors import CLIArgumentError
from src.core.evaluation.factory import build_evaluator_from_config
from src.core.lora import read_adapter_config
from src.pipelines.zeroth_order.analysis.evaluation import prepare_data, fixed_batches
from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order.bootstrap import (
    _require_homogeneous_gpu_models,
    build_inference_engine,
    configure_tensor_layout,
    configure_vllm_runtime,
    create_perturbation_executor,
    measure_subspace_basis,
    prepare_cuda_runtime,
    prepare_lora_selection,
    resolve_chunk_size,
    resolve_lora,
    tensor_layout_options,
)
from run.landscape_configuration import LandscapeExperimentSpec


def resolve_gpu_memory_utilization_for_workload(
    args,
    *,
    persistent_model_copies: int,
    workspace_buffers: int,
    assumed_vram_bytes: int | None = None,
):
    """Plan vLLM memory while charging explicit external model and chunk buffers."""
    from src.pipelines.zeroth_order.runtime.capacity import CapacityError, plan_gpu_memory

    prepare_lora_selection(args)
    if args.gpu_memory_utilization is not None:
        Logger.warning(
            "Using explicit runtime.gpu_memory_utilization %.6f; VRAM admission for the "
            "landscape workload was not planned and is only checked after vLLM starts.",
            args.gpu_memory_utilization,
        )
        return None

    physical_gpu_ids = (
        args.physical_gpus
        if args.physical_gpus is not None
        else list(range(args.num_physical_gpus))
    )
    tensors = getattr(getattr(args, "spec", None), "tensors", None)
    selection, indexing = tensor_layout_options(args)
    try:
        plan = plan_gpu_memory(
            model_path=args.model_name,
            model_revision=args.model_revision,
            dtype=args.model_dtype,
            state_dtype=args.state_dtype,
            buffer_dtype=args.buffer_dtype,
            noise_dtype=getattr(args, "noise_dtype", None),
            anchor_model=getattr(args, "anchor_model", False),
            physical_gpu_ids=physical_gpu_ids,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            requires_prompt_logprobs=args.requires_prompt_logprobs,
            persistent_model_copies=int(persistent_model_copies),
            zo_chunk_size=args.zo_chunk_size,
            zo_chunk_buffer_count=int(workspace_buffers),
            runtime_reserve_bytes=int(args.vram_reserve_gib * (1024 ** 3)),
            lora_enabled=args.lora is not None or args.lora_adapter_path is not None,
            assumed_vram_bytes=assumed_vram_bytes,
            tensor_selection=selection,
            tensor_indexing=indexing,
            tensor_noise_sharing=getattr(tensors, "noise_sharing", "shared"),
            lora_rank=(
                read_adapter_config(args.lora_adapter_path).get("r")
                if args.lora_adapter_path
                else args.lora_rank
            ),
            adapter_scope=getattr(args, "lora_tensor_scope", None),
            strategy=None,
        )
    except CapacityError as exc:
        raise CLIArgumentError(str(exc)) from exc
    plan.log()
    args.gpu_memory_utilization = plan.utilization
    return plan


def verify_memory_headroom(
    args,
    inference_engine,
    *,
    persistent_model_copies: int,
    workspace_buffers: int,
    workload_name: str,
) -> None:
    """Measure post-vLLM headroom for the strategy-free landscape workload."""
    import ray
    from src.pipelines.zeroth_order.runtime.capacity import GIB

    configure_tensor_layout(args, inference_engine)
    copies = int(persistent_model_copies)
    reports = ray.get([
        engine.zo_memory_report.remote(
            copies,
            args.zo_chunk_size,
            workspace_buffers,
            None,
        )
        for engine in inference_engine.engines
    ])
    if args.noise_generation == "device":
        _require_homogeneous_gpu_models(reports)
    for engine_index, report in enumerate(reports):
        free_bytes = report.get("free_bytes")
        required_bytes = int(report.get("required_bytes", 0))
        if free_bytes is None:
            Logger.warning(
                "Engine %d is not on a CUDA device; skipping the VRAM headroom check.",
                engine_index,
            )
            continue
        Logger.info(
            "Engine %d headroom after vLLM: %.2f GiB free, %s needs %.2f GiB "
            "(%d x %.2f GiB state tensors, %.2f GiB anchor, plus bounded chunk workspace).",
            engine_index,
            free_bytes / GIB,
            workload_name,
            required_bytes / GIB,
            copies,
            int(report.get("state_copy_bytes", report.get("evolved_bytes", 0))) / GIB,
            int(report.get("anchor_bytes", 0)) / GIB,
        )
        if free_bytes < required_bytes:
            raise CLIArgumentError(
                f"Engine {engine_index} cannot hold its external perturbation workload.\n"
                f"  free after vLLM   {free_bytes / GIB:.2f} GiB\n"
                f"  {workload_name} requires "
                f"{required_bytes / GIB:.2f} GiB "
                f"({copies} x "
                f"{int(report.get('state_copy_bytes', report.get('evolved_bytes', 0))) / GIB:.2f} GiB "
                f"state tensors + anchor {int(report.get('anchor_bytes', 0))} bytes + chunk workspace)\n"
                f"  short by          {(required_bytes - free_bytes) / GIB:.2f} GiB\n"
                "vLLM was given more memory than the plan intended. Lower "
                "runtime.gpu_memory_utilization, raise runtime.vram_reserve_gib, or "
                "reduce the inference mini-batch size or number of rollouts."
            )


def _request_width(sample_count: int, mini_batch_size: int) -> int:
    return min(sample_count if mini_batch_size == -1 else mini_batch_size, sample_count)


def _fixed_batches(data_handler, spec: LandscapeExperimentSpec):
    return fixed_batches(data_handler, split=spec.task.split,
                         max_samples=spec.task.max_samples, seed=spec.experiment.seed)


def _prepare_data(spec: LandscapeExperimentSpec, evaluator):
    _, handler, capabilities = prepare_data(
        spec.model,
        spec.task.name,
        data_config=spec.data,
        max_response_length=spec.evaluation.max_response_length,
        split=spec.task.split,
        max_samples=spec.task.max_samples,
        mini_batch_size=spec.evaluation.mini_batch_size,
        evaluator=evaluator,
    )
    return handler, capabilities


def _build_evaluator(spec: LandscapeExperimentSpec):
    """Load task plugins before resolving the configured scorer names."""
    plugins_started = time.perf_counter()
    load_plugins("src.tasks")
    Logger.info(
        "(%.2fs) Task plugins loaded.",
        time.perf_counter() - plugins_started,
    )
    return build_evaluator_from_config(
        spec.evaluation,
        max_workers=spec.runtime.cpus,
    )
