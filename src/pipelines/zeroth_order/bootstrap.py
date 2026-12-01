"""Shared entry-point composition helpers.

This module deliberately keeps CUDA-, transformers-, and vLLM-sensitive imports
inside the functions that need them.  Callers can therefore configure the process
environment before those libraries initialize a CUDA context.
"""

import gc
import math
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from src.core.data.contracts import DatasetCapabilities
from src.core.errors import CLIArgumentError
from src.core.evaluation.evaluator import Evaluator
from src.core.lora import (
    GENERATED_ADAPTER_DIRNAME,
    lora_enabled,
    read_adapter_config,
    require_adapter_weights,
    resolve_adapter_alpha,
    resolve_adapter_rank,
    save_generated_peft_lora_adapter,
)
from src.core.run.store import RunStore
from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order import ZO_CUDA_ALLOC_CONF
from src.pipelines.zeroth_order.config import ZOConfig


def configure_cuda_environment(
    deterministic: bool,
    physical_gpus: Optional[list] = None,
) -> None:
    """Sets CUDA requirements before any library can initialize a CUDA context."""
    # The supported PyTorch/vLLM stack can route MATH-500 through FlexAttention,
    # whose CUDA graph capture is incompatible with expandable allocator segments.
    # Assignment is intentional: the ZO runtime has a tested allocator policy that
    # differs from FO's shared default.
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ZO_CUDA_ALLOC_CONF
    if physical_gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in physical_gpus)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def prepare_cuda_runtime(args: ZOConfig):
    """Configures CUDA visibility before importing and validating the runtime."""
    requested_gpu_ids = (
        args.physical_gpus
        if args.physical_gpus is not None
        else list(range(args.num_physical_gpus))
    )
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in requested_gpu_ids)
    configure_cuda_environment(args.deterministic, args.physical_gpus)
    from src.pipelines.zeroth_order.runtime.environment import EnvManager
    try:
        EnvManager.preflight_physical_gpus(requested_gpu_ids)
    except (RuntimeError, ValueError) as exc:
        raise CLIArgumentError(str(exc)) from exc
    return EnvManager


def validate_vllm_environment() -> None:
    """Reject an environment that explicitly requests the deleted V0 runtime."""
    configured_mode = os.environ.get("VLLM_USE_V1")
    if configured_mode is not None and configured_mode.strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        raise CLIArgumentError(
            "This pipeline requires vLLM V1. Unset VLLM_USE_V1 or set it to 1."
        )


def configure_vllm_runtime(args: ZOConfig, evaluator: Evaluator) -> None:
    """Select the single runtime's evaluator and attention requirements."""
    requires_logprobs = "reference_logprobs" in evaluator.required_runtime_features
    args.requires_prompt_logprobs = requires_logprobs
    configured_backend = os.environ.get("VLLM_ATTENTION_BACKEND")
    if configured_backend:
        Logger.info("Using configured vLLM attention backend %s.", configured_backend)
    else:
        # Import only after configure_cuda_environment has run.
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            if args.model_dtype == "float32":
                os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
                Logger.info(
                    "Selected TRITON_ATTN because float32 inference is not "
                    "supported by the preferred FlashAttention backend."
                )
            else:
                try:
                    capabilities = [
                        torch.cuda.get_device_capability(index)
                        for index in range(torch.cuda.device_count())
                    ]
                except Exception as exc:
                    Logger.warning(
                        "Could not inspect CUDA capability; vLLM will select the "
                        "attention backend: %s",
                        exc,
                    )
                else:
                    pre_ampere = [item for item in capabilities if item[0] < 8]
                    if args.model_dtype == "bfloat16" and pre_ampere:
                        labels = ", ".join(f"{major}.{minor}" for major, minor in pre_ampere)
                        raise CLIArgumentError(
                            f"bfloat16 inference requires native hardware support (Ampere 8.0 or newer). "
                            f"Found unsupported pre-Ampere CUDA capability {labels}."
                        )
                    if pre_ampere:
                        labels = ", ".join(f"{major}.{minor}" for major, minor in pre_ampere)
                        os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
                        Logger.info(
                            "Selected TRITON_ATTN for pre-Ampere CUDA capability %s.",
                            labels,
                        )
        else:
            Logger.info(
                "CUDA capability is unavailable in the controller; "
                "vLLM workers will select their attention backend."
            )


def configure_logging(
    evaluator: Evaluator,
    args: ZOConfig,
) -> RunStore:
    """Creates local run storage and attaches optional remote telemetry."""
    payload = args.serialized_config()
    run_store = RunStore.open(
        args.runs_dir,
        config=payload,
        experiment_name=args.run_name,
        num_iterations=args.num_iterations,
    )
    Logger.configure(
        run_store,
        enable_stdout=not args.disable_stdout,
        enable_library_output=args.enable_library_output,
        wandb_sync_online=args.wandb_sync,
        wandb_project=args.project_name,
        wandb_run_name=args.run_name,
        wandb_config=payload,
        scope_verbose={
            "training_batch": args.training_batch_verbose,
            "validation": args.validation_verbose,
            "perturbations": args.perturbations_verbose,
        },
        profile_mode=args.profile_mode,
    )
    return run_store


def persistent_model_copies(strategy_class) -> int:
    """Report tensor-owned field count; actual admission uses factory allocation estimates."""
    return strategy_class.per_tensor_slot_count()


def _strategy_class(args: ZOConfig):
    from src.pipelines.zeroth_order.catalog import EVOLUTION_STRATEGY_REGISTRY

    return EVOLUTION_STRATEGY_REGISTRY[args.evolution_strategy.lower()]


def zo_workspace_buffer_count(args: ZOConfig) -> int:
    """Resolve the chunk workspace from sampling geometry and strategy needs."""
    from src.pipelines.zeroth_order.runtime.capacity import zo_chunk_buffer_count

    return zo_chunk_buffer_count(
        subspace_basis_size=args.subspace_dimension,
        requires_memberwise_noise=bool(
            getattr(_strategy_class(args), "requires_memberwise_noise", False)
        ),
    )


def resolve_zo_chunk_size(args: ZOConfig) -> int:
    """Converts the ZO chunk byte budget into an element count for the model dtype.

    Sets ``args.zo_chunk_size``, which is what every worker-facing component consumes:
    the chunking loop genuinely counts elements, and only the operator-facing knob is
    expressed in bytes. Must run before the VRAM plan, which charges for the workspace.
    """
    return resolve_chunk_size(
        args,
        workspace_buffers=zo_workspace_buffer_count(args),
    )


def resolve_chunk_size(args, *, workspace_buffers: int) -> int:
    """Resolve an explicit perturbation workspace byte budget into elements."""
    from src.pipelines.zeroth_order.runtime.capacity import (
        CapacityError,
        human_bytes,
        resolve_dtype_bytes,
        resolve_runtime_dtype_bytes,
    )

    explicit = getattr(args, "chunk_max_entries", None)
    if explicit is not None:
        if type(explicit) is not int or explicit <= 0:
            raise CLIArgumentError("tensors.chunk_max_entries must be a positive integer")
        args.zo_chunk_size = explicit
        Logger.info("ZO block width explicitly set to %s entries.", f"{explicit:,}")
        return explicit
    try:
        dtype_bytes = resolve_runtime_dtype_bytes(
            args.model_name,
            args.model_dtype,
            revision=args.model_revision,
        )
    except CapacityError as exc:
        raise CLIArgumentError(str(exc)) from exc

    budget_bytes = int(args.chunk_bytes)
    elements = budget_bytes // dtype_bytes
    if elements < 1:
        raise CLIArgumentError(
            f"tensors.chunk_bytes={human_bytes(budget_bytes)} is smaller than one "
            f"{dtype_bytes}-byte model element."
        )
    args.zo_chunk_size = elements
    Logger.info(
        "ZO chunk budget %s at %s (%d bytes/element): %s elements per chunk, "
        "%s of model slice. Peak ZO scratch is about %s per engine.",
        human_bytes(budget_bytes),
        args.model_dtype,
        dtype_bytes,
        f"{elements:,}",
        human_bytes(elements * dtype_bytes),
        human_bytes(
            elements
            * ((workspace_buffers - 3)
               * resolve_dtype_bytes(getattr(args, "noise_dtype", None) or args.buffer_dtype, {})
               + 3 * resolve_dtype_bytes(args.buffer_dtype, {}))
        ),
    )
    return elements


def resolve_gpu_memory_utilization(
    args: ZOConfig,
    *,
    assumed_vram_bytes: int | None = None,
):
    """Resolves the vLLM utilization fraction before any CUDA context exists.

    Sets ``args.gpu_memory_utilization`` and returns the plan, or ``None`` when the
    caller supplied an explicit fraction. Must run after ``preflight_dataset`` (which
    derives the token and request limits) and before Ray initialization.
    """
    return resolve_gpu_memory_utilization_for_workload(
        args,
        persistent_model_copies=persistent_model_copies(_strategy_class(args)),
        workspace_buffers=zo_workspace_buffer_count(args),
        assumed_vram_bytes=assumed_vram_bytes,
    )


def prepare_lora_selection(args, *, adapter_path=None):
    """Resolve logical adapter coverage before memory admission."""
    model = getattr(getattr(args, "spec", None), "model", None)
    lora = getattr(model, "lora", None)
    if lora is None:
        return None
    previous_scope = getattr(args, "lora_tensor_scope", None)
    if previous_scope is not None and adapter_path is None:
        return previous_scope
    from src.core.lora.selection import plan_lora_selection, read_adapter_scope
    from src.core.tensor_layout import estimated_catalog, resolve_layout
    from src.pipelines.zeroth_order.runtime.capacity import read_model_config
    model_config = read_model_config(args.model_name, revision=args.model_revision)
    selection, indexing = tensor_layout_options(args)
    adapter_path = adapter_path or args.lora_adapter_path
    if adapter_path:
        metadata = read_adapter_config(adapter_path)
        scope = read_adapter_scope(adapter_path, model_config)
        catalog = estimated_catalog(model_config, args.model_dtype, lora_rank=metadata["r"])
        resolve_layout(catalog, selection, indexing,
                       num_layers=model_config.get("num_hidden_layers"), adapter_scope=scope)
    else:
        plan = plan_lora_selection(model_config, selection, rank=args.lora_rank,
                                   placement=getattr(lora, "placement", None))
        args.lora_planned_modules = plan.target_modules
        scope = plan.adapter_scope
        # Validate coordinate sharing against the same eligible catalog too.
        resolve_layout(estimated_catalog(model_config, args.model_dtype, lora_rank=args.lora_rank),
                       selection, indexing, num_layers=model_config.get("num_hidden_layers"), adapter_scope=scope)
    if previous_scope is not None and scope != previous_scope:
        raise ValueError("Loaded LoRA adapter coverage differs from the resolved selection plan")
    args.lora_tensor_scope = scope
    return scope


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
            "evolution state was not planned and is only checked after vLLM starts.",
            args.gpu_memory_utilization,
        )
        return None

    physical_gpu_ids = (
        args.physical_gpus
        if args.physical_gpus is not None
        else list(range(args.num_physical_gpus))
    )
    tensors = getattr(getattr(args, "spec", None), "tensors", None)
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
            tensor_selection=tensor_layout_options(args)[0],
            tensor_indexing=tensor_layout_options(args)[1],
            tensor_noise_sharing=getattr(tensors, "noise_sharing", "shared"),
            lora_rank=(read_adapter_config(args.lora_adapter_path).get("r")
                       if args.lora_adapter_path else args.lora_rank),
            adapter_scope=getattr(args, "lora_tensor_scope", None),
            strategy=build_evolution_strategy(_strategy_class(args), args),
        )
    except CapacityError as exc:
        raise CLIArgumentError(str(exc)) from exc
    plan.log()
    args.gpu_memory_utilization = plan.utilization
    return plan


def _require_homogeneous_gpu_models(reports) -> None:
    """Rejects noise regeneration across device RNG implementations."""
    device_names = {
        str(report["device_name"])
        for report in reports
        if report.get("device_name")
    }
    if len(device_names) > 1:
        raise CLIArgumentError(
            "ZO noise regeneration requires every engine to use the same GPU model; "
            f"found {', '.join(sorted(device_names))}. Select a homogeneous GPU set."
        )


def tensor_layout_options(args):
    from src.pipelines.zeroth_order.tensor_layout import TensorSelectionConfig
    tensors = getattr(getattr(args, "spec", None), "tensors", None)
    selection = getattr(tensors, "selection", TensorSelectionConfig())
    return selection.model_dump(mode="json"), getattr(tensors, "indexing", "identity")


def configure_tensor_layout(args, inference_engine):
    """Agree on physical and independent coordinates before state or collectives."""
    if getattr(inference_engine, "zo_tensor_layout", None) is not None:
        return inference_engine.zo_tensor_layout
    import ray
    selection, indexing = tensor_layout_options(args)
    scope = getattr(args, "lora_tensor_scope", None)
    tensors = getattr(getattr(args, "spec", None), "tensors", None)
    layout_args = (selection, indexing, scope, getattr(args, "zo_chunk_size", 0) or None,
                   getattr(tensors, "noise_sharing", "shared"))
    responses = ray.get([
        engine.collective_rpc.remote("configure_tensor_layout", args=layout_args)
        for engine in inference_engine.engines
    ])
    if not responses or any(not isinstance(result, list) or len(result) != 1 for result in responses):
        raise CLIArgumentError("Every ZO engine must report exactly one tensor layout")
    layout = responses[0][0]
    if any(result[0] != layout for result in responses[1:]):
        raise CLIArgumentError("ZO engines resolved different ordered tensor selections/indexing groups")
    inference_engine.zo_tensor_layout = layout
    return layout


def verify_zo_memory_headroom(args: ZOConfig, inference_engine) -> None:
    """Measures real post-vLLM headroom before any SIGMA or anchor is allocated.

    The pre-allocation plan estimates the runtime reserve; this does not estimate
    anything. It fails at startup rather than letting the first training step OOM.
    """
    return verify_memory_headroom(
        args,
        inference_engine,
        persistent_model_copies=persistent_model_copies(_strategy_class(args)),
        workspace_buffers=zo_workspace_buffer_count(args),
        workload_name=args.evolution_strategy,
    )


def verify_memory_headroom(
    args,
    inference_engine,
    *,
    persistent_model_copies: int,
    workspace_buffers: int,
    workload_name: str,
) -> None:
    """Measure post-vLLM headroom for an explicitly described perturbation workload."""
    import ray

    from src.pipelines.zeroth_order.runtime.capacity import GIB

    configure_tensor_layout(args, inference_engine)
    copies = int(persistent_model_copies)
    reports = ray.get([
        engine.zo_memory_report.remote(
            copies,
            args.zo_chunk_size,
            workspace_buffers,
            build_evolution_strategy(_strategy_class(args), args),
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


def create_native_dataset_view(
    args: ZOConfig,
    tokenizer,
):
    """Constructs the selected dataset handler for an entry point."""
    from src.core.data.factory import create_native_batched_dataset as create_registered_view

    view = create_registered_view(
        args.dataset,
        tokenizer,
        data=args.spec.data,
        max_response_length=args.spec.evaluation.generation.max_response_length,
        max_train_samples=args.max_samples,
        max_validation_samples=args.validation_max_samples,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        epoch_aware_batching=args.epoch_aware_batching,
    )
    args.dataset = view.dataset_name
    return view


def create_perturbation_executor(
    args: ZOConfig,
    inference_engine,
):
    """Constructs the strategy-agnostic worker mutation executor."""
    from src.pipelines.zeroth_order.perturbation import PerturbationExecutor

    return PerturbationExecutor(
        engines=inference_engine.engines,
        chunk_size=args.zo_chunk_size,
    )


def build_evolution_strategy(strategy_class: type, args: ZOConfig):
    """Constructs the selected strategy from the hyperparameters it declares.

    There is no common hyperparameter set to pass down: a strategy declares the ones it
    takes as facade settings, and this passes exactly those. A value left unset
    is omitted, so the strategy's own default stands rather than one number being forced
    on every strategy that happens to accept the keyword.
    """
    try:
        return strategy_class(**args.strategy_settings)
    except ValueError as exc:
        # A missing or impossible hyperparameter is an operator error, not a defect.
        raise CLIArgumentError(
            f"algorithm.name "
            f"{getattr(strategy_class, 'strategy_name', strategy_class.__name__)}: {exc}"
        ) from exc


def build_sampler(args: ZOConfig, basis_scales=()):
    """Construct the single sampler from orthogonal pairing/subspace settings."""
    from src.pipelines.zeroth_order.sampling import PopulationSampler

    try:
        return PopulationSampler(
            pairing=args.sampling_pairing,
            basis_size=args.subspace_basis_size,
            basis_seeds=args.subspace_basis_seeds,
            basis_scales=basis_scales,
            global_seed=args.global_seed,
        )
    except (TypeError, ValueError) as exc:
        raise CLIArgumentError(f"algorithm.sampling: {exc}") from exc


def prepare_subspace_basis(
    args: ZOConfig,
    perturbation_executor,
    run_store: RunStore,
) -> tuple[float, ...]:
    """Measure and persist the fixed basis normalization used by the sampler."""
    from src.pipelines.zeroth_order.sampling import resolve_subspace_basis_seeds

    seeds = resolve_subspace_basis_seeds(
        basis_size=args.subspace_basis_size,
        basis_seeds=args.subspace_basis_seeds,
        global_seed=args.global_seed,
    )
    if not seeds:
        return ()

    document = measure_subspace_basis(
        seeds,
        perturbation_executor,
        run_store=run_store,
    )
    return tuple(float(value) for value in document["basis_scales"])


def measure_subspace_basis(
    seeds: Sequence[int],
    perturbation_executor,
    *,
    run_store: RunStore | None = None,
) -> dict[str, Any]:
    """Measure fixed seeded directions and optionally persist their basis record."""
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds:
        return {
            "normalization_version": 1,
            "basis_seeds": [],
            "basis_norms": [],
            "basis_scales": [],
            "dimension": 0,
            "evolved_parameter_count": 0,
            "layout_fingerprint": None,
            "buffer_dtype": None,
        }

    reports = perturbation_executor.measure_subspace_basis(seeds)
    reference = reports[0]
    parameter_count = int(reference["evolved_parameter_count"])
    norms = tuple(float(value) for value in reference["basis_norms"])
    measured_seeds = tuple(int(seed) for seed in reference["basis_seeds"])
    if measured_seeds != seeds or len(norms) != len(seeds):
        raise CLIArgumentError(
            "The worker subspace measurement does not match the configured basis."
        )
    identity = (
        measured_seeds,
        parameter_count,
        str(reference["layout_fingerprint"]),
        str(reference["buffer_dtype"]),
        str(reference.get("noise_dtype", reference["buffer_dtype"])),
    )
    for engine_index, report in enumerate(reports[1:], start=1):
        current_identity = (
            tuple(int(seed) for seed in report["basis_seeds"]),
            int(report["evolved_parameter_count"]),
            str(report["layout_fingerprint"]),
            str(report["buffer_dtype"]),
            str(report.get("noise_dtype", report["buffer_dtype"])),
        )
        current_norms = tuple(float(value) for value in report["basis_norms"])
        if current_identity != identity or len(current_norms) != len(norms):
            raise CLIArgumentError(
                f"Engine {engine_index} realized a different subspace tensor layout."
            )
        if any(
            not math.isclose(left, right, rel_tol=1e-6, abs_tol=0.0)
            for left, right in zip(norms, current_norms)
        ):
            raise CLIArgumentError(
                f"Engine {engine_index} realized different subspace basis norms."
            )

    common_scale = math.sqrt(parameter_count / len(seeds))
    scales = tuple(common_scale / norm for norm in norms)
    document = {
        "normalization_version": 1,
        "basis_seeds": list(seeds),
        "basis_norms": list(norms),
        "basis_scales": list(scales),
        "dimension": len(seeds),
        "evolved_parameter_count": parameter_count,
        "layout_fingerprint": identity[2],
        "buffer_dtype": identity[3],
        "noise_dtype": identity[4],
    }
    if run_store is not None:
        run_store.write_json(
            Path("assets") / "subspace_basis.json",
            document,
        )
    Logger.info(
        "Normalized %d fixed subspace direction(s) over %d evolved parameters.",
        len(seeds),
        parameter_count,
    )
    return document


def warn_if_subspace_geometry_changes(sampler, strategy) -> None:
    """Warn when an adaptive model-sized scale moves the physical subspace."""
    if not sampler.uses_subspace or not strategy.requires_memberwise_noise:
        return
    scale_name = strategy.model_scale
    if scale_name is None:
        return
    from src.pipelines.zeroth_order.operators import OperatorReference
    scale_name = OperatorReference.parse(scale_name).name

    from src.pipelines.zeroth_order.strategies import StateScope

    if strategy.declared_variable(scale_name).scope is StateScope.PER_TENSOR:
        Logger.warning(
            "Fixed-subspace sampling is active, but evolution strategy %r applies "
            "an adaptive tensor-owned model scale %r. The basis seeds remain fixed, "
            "but the physical model-space search subspace generally changes when "
            "that scale is updated.",
            strategy.strategy_name,
            scale_name,
        )


def build_trainer(
    args: ZOConfig,
    data_handler,
    evaluator: Evaluator,
    inference_engine,
    run_store: RunStore,
    *,
    env_manager,
    base_model_path=None,
) -> Any:
    """Builds the optimizer trainer over allocated inference engines."""
    # Runs before the exchange policy, the first component to allocate model-shaped state.
    verify_zo_memory_headroom(args, inference_engine)
    adapter_path = str(Path(args.lora_adapter_path).expanduser().resolve()) if args.lora_adapter_path else None
    if adapter_path is None and args.lora is not None:
        # Generated initialization travels with a run when Slurm copies it back.
        adapter_path = str(Path("assets") / GENERATED_ADAPTER_DIRNAME)
    run_store.write_json(Path("assets") / "tensor_layout.json", {
        "layout": inference_engine.zo_tensor_layout,
        "base_model": {"path": str(base_model_path or args.model_name),
                       "revision": args.model_revision, "adapter_path": adapter_path},
    })
    perturbation_executor = create_perturbation_executor(args, inference_engine)
    perturbation_executor.initialize_synchronization(
        master_address=env_manager.get_ip(),
        master_port=env_manager.get_open_port(),
    )

    from src.pipelines.zeroth_order.catalog import EVOLUTION_STRATEGY_REGISTRY

    strategy_class = EVOLUTION_STRATEGY_REGISTRY[args.evolution_strategy.lower()]
    evolution_strategy = build_evolution_strategy(strategy_class, args)
    basis_scales = prepare_subspace_basis(
        args,
        perturbation_executor,
        run_store,
    )
    sampler = build_sampler(args, basis_scales=basis_scales)
    warn_if_subspace_geometry_changes(sampler, evolution_strategy)
    perturbation_executor.adopt_strategy(evolution_strategy)

    from src.core.run.checkpointing import CheckpointManager

    checkpoint_manager = CheckpointManager(
        run_store=run_store,
        interval=args.ckpt_interval,
        retention=args.ckpt_strategy,
        save_model=args.save_checkpoint_model,
        save_optimizer=args.save_checkpoint_optimizer,
        monitor=args.checkpoint_monitor,
    )
    perturbation_executor.initialize_state()

    from src.pipelines.zeroth_order.model_tree import ExperimentModelTree
    from src.pipelines.zeroth_order.trainer import ZOTrainer

    model_tree = ExperimentModelTree.create(
        tuple(variable.name for variable in evolution_strategy.state_spec),
        run_store=run_store,
        state_schema=evolution_strategy.state_schema(),
    )
    trainer = ZOTrainer(
        global_seed=args.global_seed,
        data_handler=data_handler,
        evaluator=evaluator,
        inference_engine=inference_engine,
        perturbation_executor=perturbation_executor,
        evolution_strategy=evolution_strategy,
        sampler=sampler,
        model_tree=model_tree,
        ckpt_manager=checkpoint_manager,
        population_size=args.population_size,
        deterministic=args.deterministic,
        profile_mode=args.profile_mode,
        training_batch_interval=args.training_batch_interval,
        trained_parameters_interval=args.trained_parameters_interval,
        step_interval=args.step_interval,
        state_histogram_interval=args.state_histogram_interval,
        state_histogram_intervals=args.state_histogram_intervals,
        validation_interval=args.validation_interval,
        validation_max_samples=args.validation_max_samples,
        validation_seed=args.validation_seed,
        env_manager=env_manager,
    )
    return trainer


def create_generated_lora_adapter(
    model_name: str,
    model_revision: str | None,
    adapter_path: Path,
    rank: int,
    alpha: int,
    target_modules: Sequence[str],
    *,
    model_dtype: str,
    trust_remote_code: bool,
) -> None:
    """Creates a PEFT adapter whose initial delta leaves the base model unchanged."""
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Generating a LoRA adapter requires the 'transformers' and 'torch' packages."
        ) from exc

    Logger.info(
        "Creating a rank-%d LoRA adapter with alpha=%d for %s.",
        rank,
        alpha,
        model_name,
    )
    base_model = None
    peft_model = None
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=model_revision,
            torch_dtype={
                "auto": "auto",
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }[model_dtype],
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        peft_model = save_generated_peft_lora_adapter(
            base_model,
            adapter_path,
            rank=rank,
            alpha=alpha,
            target_modules=target_modules,
        )
    finally:
        del peft_model
        del base_model
        gc.collect()

    Logger.info("Generated LoRA adapter at %s.", adapter_path)


def resolve_lora(
    args: ZOConfig,
    run_store: RunStore,
) -> Optional[tuple]:
    """Resolves or generates the LoRA adapter used by an inference engine."""
    if not lora_enabled(args.lora, args.lora_adapter_path):
        return None
    prepare_lora_selection(args)

    if args.lora_adapter_path is not None:
        adapter_path = Path(args.lora_adapter_path).expanduser().resolve()
    else:
        if args.lora is None or args.lora_rank is None:
            raise CLIArgumentError(
                "model.lora.alpha and model.lora.rank are required for a generated adapter."
            )
        adapter_path = (
            run_store.artifacts / GENERATED_ADAPTER_DIRNAME
        ).expanduser().resolve()
        generated_config = adapter_path / "adapter_config.json"
        if generated_config.is_file():
            Logger.info("Reusing generated LoRA adapter at %s.", adapter_path)
        elif adapter_path.exists():
            raise FileExistsError(
                f"Generated LoRA directory exists without adapter_config.json: {adapter_path}"
            )
        else:
            create_generated_lora_adapter(
                model_name=args.model_name,
                model_revision=args.model_revision,
                adapter_path=adapter_path,
                rank=args.lora_rank,
                alpha=args.lora,
                target_modules=args.lora_planned_modules,
                model_dtype=args.model_dtype,
                trust_remote_code=False,
            )

    config = read_adapter_config(adapter_path)
    require_adapter_weights(adapter_path)
    expected_scope = getattr(args, "lora_tensor_scope", None)
    if expected_scope is not None:
        from src.core.lora.selection import read_adapter_scope
        from src.pipelines.zeroth_order.runtime.capacity import read_model_config
        model_config = read_model_config(args.model_name, revision=args.model_revision)
        if read_adapter_scope(adapter_path, model_config) != expected_scope:
            raise ValueError("Generated/resident LoRA adapter coverage differs from the resolved selection plan")
    rank = resolve_adapter_rank(config, args.lora_rank)
    saved_alpha, alpha_mismatch = resolve_adapter_alpha(config, args.lora)
    if alpha_mismatch:
        Logger.warning(
            "model.lora.alpha=%s does not override adapter alpha %s; the saved adapter configuration is authoritative.",
            args.lora,
            saved_alpha,
        )
    return str(adapter_path), rank


def build_inference_engine(
    args: ZOConfig, placement_groups: list, lora_config=None, *,
    engine_class=None, lora_engine_class=None, engine_options=None,
):
    """Construct an ZO controller, optionally specializing analysis workers."""
    from src.pipelines.zeroth_order.runtime.inference import InferenceEngine, LoRaInferenceEngine

    kwargs = dict(
        global_seed=args.global_seed, model_path=args.model_name,
        model_revision=args.model_revision, placement_groups=placement_groups,
        num_rollouts=args.num_rollouts, temperature=args.temperature,
        max_response_len=args.max_response_len, max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
        num_engines=args.num_engines, gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.model_dtype, state_dtype=args.state_dtype, buffer_dtype=args.buffer_dtype,
        noise_dtype=getattr(args, "noise_dtype", None),
        anchor_model=getattr(args, "anchor_model", False),
        deterministic=args.deterministic, noise_generation=args.noise_generation,
        profile=args.profile_mode != "no", requires_prompt_logprobs=args.requires_prompt_logprobs,
    )
    kwargs.update(engine_options or {})
    if lora_config is None:
        return (engine_class or InferenceEngine)(**kwargs)
    from vllm.lora.request import LoRARequest

    adapter_path, rank = lora_config
    prepare_lora_selection(args, adapter_path=adapter_path)
    return (lora_engine_class or LoRaInferenceEngine)(
        **kwargs, lora_request=LoRARequest("zo_adapter", 1, adapter_path), lora_rank=rank,
    )


def preflight_dataset(
    args: ZOConfig,
    evaluator: Evaluator,
    data_handler,
) -> DatasetCapabilities:
    """Validate dataset structure and derive vLLM token limits."""
    capabilities = data_handler.preflight(evaluator, split="train")
    if (
        args.epoch_aware_batching
        and args.batch_size
        and args.batch_size > capabilities.sample_count
    ):
        raise ValueError(
            "algorithm.common.batch_size cannot exceed the loaded training dataset when "
            "epoch-aware batching is enabled."
        )
    requires_logprobs = "reference_logprobs" in evaluator.required_runtime_features
    validation_capabilities = None
    if args.validation_interval or args.num_iterations == 0:
        validation_capabilities = data_handler.preflight(
            evaluator,
            split="validation",
        )

    all_capabilities = [capabilities]
    if validation_capabilities is not None:
        all_capabilities.append(validation_capabilities)
    def request_width(sample_count: int, batch_size: int, mini_batch_size: int) -> int:
        batch_width = min(sample_count if batch_size == -1 else batch_size, sample_count)
        return min(batch_width if mini_batch_size == -1 else mini_batch_size, batch_width)

    # Both splits share a configured cap, but training clips it to batch_size.
    # Validation may issue wider requests; plan capacity for the maximum width.
    configured_mini_batch = int(getattr(args, "mini_batch_size", -1))
    train_request_width = request_width(
        capabilities.sample_count,
        int(getattr(args, "batch_size", -1)),
        configured_mini_batch,
    )
    validation_request_width = 0
    if validation_capabilities is not None:
        validation_request_width = request_width(
            validation_capabilities.sample_count,
            validation_capabilities.sample_count,
            configured_mini_batch,
        )
    # vLLM's max_num_seqs is the concurrent request width, not a context
    # length. Derive it explicitly so short-context datasets can still submit
    # wider minibatches (for example 128 prompts with max_model_len=124).
    from src.pipelines.zeroth_order.runtime.capacity import derive_inference_capacity

    request_widths = [train_request_width]
    if validation_capabilities is not None:
        request_widths.append(validation_request_width)
    capacity = derive_inference_capacity(
        all_capabilities,
        request_widths=request_widths,
        num_rollouts=int(getattr(args, "num_rollouts", 1) or 1),
        requires_prompt_logprobs=requires_logprobs,
    )
    args.requires_prompt_logprobs = capacity.requires_prompt_logprobs
    args.max_response_len = capacity.max_response_len
    args.max_model_len = capacity.max_model_len
    args.dataset_max_prompt_tokens = capacity.max_prompt_tokens
    args.dataset_max_logprob_prompt_tokens = capacity.max_logprob_prompt_tokens
    args.dataset_supports_prompt_logprobs = capacity.supports_prompt_logprobs
    args.max_num_seqs = capacity.max_num_seqs
    args.max_num_batched_tokens = capacity.max_num_batched_tokens

    Logger.info(
        "Dataset preflight passed for %s: %d samples, max prompt=%d tokens, "
        "max response=%d tokens, max model length=%d, prompt logprobs=%s.",
        capabilities.dataset_name,
        capabilities.sample_count,
        capabilities.max_prompt_tokens,
        capabilities.max_response_tokens,
        args.max_model_len,
        "supported" if capabilities.supports_prompt_logprobs else "unsupported",
    )
    if validation_capabilities is not None:
        Logger.info(
            "Validation preflight passed: %d loaded validation samples, max prompt=%d tokens.",
            validation_capabilities.sample_count,
            validation_capabilities.max_prompt_tokens,
        )
    Logger.info(
        "Inference capacity: max sequence=%d tokens, max concurrent sequences=%d, "
        "scheduler token budget=%d.",
        args.max_model_len,
        args.max_num_seqs,
        args.max_num_batched_tokens,
    )
    return capabilities
