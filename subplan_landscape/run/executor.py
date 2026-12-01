"""Landscape execution pipeline, argument parsing, and output management."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.core.configuration import add_config_arguments
from src.core.run.store import RunStore
from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order.runtime.capacity import (
    ZO_CHUNK_BUFFER_COUNT,
    derive_inference_capacity,
)
from run import bootstrap
from run.bootstrap import (
    _build_evaluator,
    _fixed_batches,
    _prepare_data,
    _request_width,
)
from run.evaluation import (
    _evaluate_grid,
    suppress_rollout_failure_warnings,
)
from run.cache import GridCache
from run.grid import assemble_grid, build_grid, select_block
from run.landscape_configuration import (
    LandscapeExperimentSpec,
    LandscapeRuntime,
    load_landscape_spec,
)
from run.perturbation import _reload_anchor_model


def _basis_grid(spec: LandscapeExperimentSpec, basis_seeds):
    """The grid axis of one basis and the points this run evaluates: the whole grid, or one block of it."""
    axis, grid_points = build_grid(
        spec.landscape.total_length,
        spec.landscape.points_per_side,
        dimension=len(basis_seeds),
        geometry=spec.landscape.geometry,
    )
    block = spec.landscape.block
    if block is not None:
        grid_points = select_block(grid_points, block.index, block.count)
    return axis, grid_points


def _block_document(spec: LandscapeExperimentSpec) -> dict | None:
    block = spec.landscape.block
    return None if block is None else {"index": block.index, "count": block.count}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate configured seeded-noise landscapes of arbitrary dimensionality.",
        allow_abbrev=False,
    )
    add_config_arguments(parser, include_smoke=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--artifacts-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--available-gpus", type=int, help=argparse.SUPPRESS)
    return parser


def _output_directory(namespace: argparse.Namespace) -> Path:
    if namespace.artifacts_dir is not None:
        return namespace.artifacts_dir.expanduser().resolve() / "subplan_landscape"
    if namespace.output_dir is not None:
        return namespace.output_dir.expanduser().resolve()
    raise ValueError("--output-dir is required outside the SLURM launcher.")


def _smoke_run(
    namespace: argparse.Namespace,
    spec: LandscapeExperimentSpec,
    runtime: LandscapeRuntime,
    build_evaluator_fn,
    prepare_data_fn,
    fixed_batches_fn,
) -> int:
    output_format = getattr(namespace, "output_format", "text")

    # Grid calculations preflight
    basis_specs = []
    total_grid_points = 0
    cached_points = {}
    for basis_index, basis_seeds in enumerate(spec.landscape.bases):
        axis, grid_points = _basis_grid(spec, basis_seeds)
        basis_specs.append((basis_index, basis_seeds, axis, grid_points))
        total_grid_points += len(grid_points)
        # Check the cached landscapes (configuration and axis) before any job is submitted.
        cache = GridCache.load(spec.landscape.cache, basis_seeds, axis, runtime.serialized_config())
        cached_points[basis_index] = len(cache.split(grid_points)[0])

    # Preload and validate assets
    evaluator = build_evaluator_fn(spec)
    try:
        data_handler, capabilities = prepare_data_fn(spec, evaluator)
        batches = fixed_batches_fn(data_handler, spec)
        requires_logprobs = (
            "reference_logprobs" in evaluator.required_runtime_features
        )
        derive_inference_capacity(
            (capabilities,),
            request_widths=(
                _request_width(
                    capabilities.sample_count,
                    spec.evaluation.mini_batch_size,
                ),
            ),
            num_rollouts=spec.evaluation.num_rollouts,
            requires_prompt_logprobs=requires_logprobs,
        )
    finally:
        if evaluator is not None and hasattr(evaluator, "close"):
            try:
                evaluator.close()
            except Exception:
                pass

    # Destination directory writable check
    if namespace.artifacts_dir is not None or namespace.output_dir is not None:
        output_dir = _output_directory(namespace)
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / ".llm-opt-write-probe"
        probe.touch(exist_ok=False)
        probe.unlink()
    elif os.environ.get("LLM_OPT_ARTIFACT_ROOT"):
        artifact_root = Path(os.environ["LLM_OPT_ARTIFACT_ROOT"]).expanduser().resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        probe = artifact_root / ".llm-opt-write-probe"
        probe.touch(exist_ok=False)
        probe.unlink()

    report = {
        "status": "ok",
        "pipeline": "subplan_landscape",
        "experiment": f"seed_{spec.experiment.seed}",
        "model": spec.model.id,
        "task": spec.task.name,
        "task_split": spec.task.split,
        "sample_count": capabilities.sample_count,
        "batches_count": len(batches),
        "geometry": spec.landscape.geometry,
        "total_length": spec.landscape.total_length,
        "points_per_side": spec.landscape.points_per_side,
        "block": _block_document(spec),
        "total_grid_points": total_grid_points,
        "bases": [
            {
                "basis_index": b_idx,
                "seeds": list(b_seeds),
                "dimension": len(b_seeds),
                "points": len(b_pts),
                "cached_points": cached_points[b_idx],
            }
            for b_idx, b_seeds, _, b_pts in basis_specs
        ],
        "runtime": {
            "effective_cpus": spec.runtime.cpus,
            "gpus": spec.runtime.gpus,
            "model_dtype": spec.tensors.model_dtype,
            "buffer_dtype": spec.tensors.buffer_dtype,
            "noise_dtype": runtime.noise_dtype,
            "anchor_model": runtime.anchor_model,
        },
        "config": runtime.serialized_config(),
    }

    if output_format == "json":
        print(json.dumps(report))
    else:
        print("Subplan Landscape smoke run: PASS")
        print(f"  Model: {report['model']}")
        print(f"  Task: {report['task']} ({report['task_split']}, {report['sample_count']} samples)")
        print(f"  Geometry: {report['geometry']}")
        print(f"  Points per side: {report['points_per_side']}")
        if report["block"] is not None:
            print(f"  Block: {report['block']['index']} of {report['block']['count']} (with the center)")
        print(f"  Total grid points: {report['total_grid_points']}")
        print(f"  Bases count: {len(report['bases'])}")
        for b in report["bases"]:
            print(
                f"    Basis {b['basis_index']}: dim={b['dimension']}, seeds={b['seeds']}, points={b['points']}, "
                f"from cache={b['cached_points']}"
            )
        print(f"  Runtime: CPUs={report['runtime']['effective_cpus']}, GPUs={report['runtime']['gpus']}")
    return 0


def run(namespace: argparse.Namespace) -> int:
    if namespace.help_config:
        print(json.dumps(LandscapeExperimentSpec.model_json_schema(), indent=2))
        return 0


    active_logger = Logger
    zo_bootstrap = bootstrap
    build_evaluator_fn = _build_evaluator
    prepare_data_fn = _prepare_data
    fixed_batches_fn = _fixed_batches
    evaluate_grid_fn = _evaluate_grid
    reload_anchor_fn = _reload_anchor_model

    spec = load_landscape_spec(
        config=namespace.config,
        config_yaml=namespace.config_yaml,
    )
    if (
        namespace.available_gpus is not None
        and namespace.available_gpus != spec.runtime.gpus
    ):
        raise ValueError(
            "The landscape allocation must match runtime.gpus: "
            f"allocated {namespace.available_gpus}, configured {spec.runtime.gpus}."
        )
    runtime = LandscapeRuntime.from_spec(spec)
    if getattr(namespace, "smoke_run", False):
        return _smoke_run(
            namespace,
            spec,
            runtime,
            build_evaluator_fn,
            prepare_data_fn,
            fixed_batches_fn,
        )
    bases = spec.landscape.bases
    total_length = spec.landscape.total_length
    pps = spec.landscape.points_per_side

    basis_specs = []
    total_grid_points = 0
    for basis_index, basis_seeds in enumerate(bases):
        axis, grid_points = _basis_grid(spec, basis_seeds)
        basis_specs.append((basis_index, basis_seeds, axis, grid_points))
        total_grid_points += len(grid_points)

    output_dir = _output_directory(namespace)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_store = RunStore(output_dir, num_iterations=total_grid_points)
    # Only 1 config.yaml saved at root
    run_store.write_yaml("config.yaml", runtime.serialized_config())

    initialization_started = time.perf_counter()
    evaluator = None
    environment_initialized = False
    inference_engine = None
    logger_configured = False
    global_pbar = None
    try:
        active_logger.configure(
            run_store,
            enable_stdout=True,
            enable_library_output=False,
            wandb_sync_online=False,
            scope_verbose={},
            profile_mode="no",
        )
        logger_configured = True
        suppress_rollout_failure_warnings()

        evaluator_started = time.perf_counter()
        evaluator = build_evaluator_fn(spec)
        active_logger.info(
            "(%.2fs) Evaluator initialized with %d worker process(es).",
            time.perf_counter() - evaluator_started,
            spec.runtime.cpus,
        )

        cuda_prep_started = time.perf_counter()
        EnvManager = zo_bootstrap.prepare_cuda_runtime(runtime)
        active_logger.info(
            "(%.2fs) CUDA runtime prepared.",
            time.perf_counter() - cuda_prep_started,
        )

        data_handler, capabilities = prepare_data_fn(spec, evaluator)
        requires_logprobs = (
            "reference_logprobs" in evaluator.required_runtime_features
        )
        capacity_started = time.perf_counter()
        capacity = derive_inference_capacity(
            (capabilities,),
            request_widths=(
                _request_width(
                    capabilities.sample_count,
                    spec.evaluation.mini_batch_size,
                ),
            ),
            num_rollouts=spec.evaluation.num_rollouts,
            requires_prompt_logprobs=requires_logprobs,
        )
        runtime.requires_prompt_logprobs = capacity.requires_prompt_logprobs
        runtime.max_response_len = capacity.max_response_len
        runtime.max_model_len = capacity.max_model_len
        runtime.max_num_seqs = capacity.max_num_seqs
        runtime.max_num_batched_tokens = capacity.max_num_batched_tokens

        zo_bootstrap.configure_vllm_runtime(runtime, evaluator)
        zo_bootstrap.resolve_chunk_size(
            runtime,
            workspace_buffers=ZO_CHUNK_BUFFER_COUNT,
        )
        zo_bootstrap.resolve_gpu_memory_utilization_for_workload(
            runtime,
            persistent_model_copies=0,
            workspace_buffers=ZO_CHUNK_BUFFER_COUNT,
        )
        active_logger.info(
            "(%.2fs) Inference capacity and VRAM budget resolved (gpu_memory_utilization=%.3f).",
            time.perf_counter() - capacity_started,
            runtime.gpu_memory_utilization or 0.0,
        )

        lora_started = time.perf_counter()
        lora_config = zo_bootstrap.resolve_lora(runtime, run_store)
        if lora_config is not None:
            active_logger.info(
                "(%.2fs) LoRA adapter resolved.",
                time.perf_counter() - lora_started,
            )

        cluster_started = time.perf_counter()
        active_logger.info(
            "Initializing Ray cluster environment for %d GPU(s).",
            runtime.num_physical_gpus,
        )
        placement_groups = EnvManager.initialize_cluster(
            global_seed=runtime.global_seed,
            num_physical_cpus=runtime.num_physical_cpus,
            num_physical_gpus=runtime.num_physical_gpus,
            physical_gpus=runtime.physical_gpus,
            ray_temp_dir=runtime.ray_temp_dir,
            ray_object_store_memory=runtime.ray_object_store_memory,
            deterministic=runtime.deterministic,
        )
        environment_initialized = True
        active_logger.info(
            "(%.2fs) Ray cluster and %d placement group(s) ready.",
            time.perf_counter() - cluster_started,
            len(placement_groups),
        )

        engine_started = time.perf_counter()
        active_logger.info(
            "Building inference engine across %d placement group(s).",
            len(placement_groups),
        )
        inference_engine = zo_bootstrap.build_inference_engine(
            runtime,
            placement_groups,
            lora_config=lora_config,
        )
        active_logger.info(
            "(%.2fs) Inference engine constructed (%d actor(s)).",
            time.perf_counter() - engine_started,
            len(inference_engine.engines),
        )

        headroom_started = time.perf_counter()
        zo_bootstrap.verify_memory_headroom(
            runtime,
            inference_engine,
            persistent_model_copies=0,
            workspace_buffers=ZO_CHUNK_BUFFER_COUNT,
            workload_name="landscape perturbations",
        )
        active_logger.info(
            "(%.2fs) Memory headroom verified.",
            time.perf_counter() - headroom_started,
        )

        perturbation_started = time.perf_counter()
        perturbation = zo_bootstrap.create_perturbation_executor(
            runtime,
            inference_engine,
        )
        if runtime.anchor_model:
            perturbation.refresh_anchors("anchor/0")
        active_logger.info(
            "(%.2fs) Perturbation executor initialized.",
            time.perf_counter() - perturbation_started,
        )

        batches_started = time.perf_counter()
        batches = fixed_batches_fn(data_handler, spec)
        active_logger.info(
            "(%.2fs) Fixed evaluation batches prepared (%d batch(es)).",
            time.perf_counter() - batches_started,
            len(batches),
        )

        if callable(getattr(evaluator, "preload", None)):
            preload_started = time.perf_counter()
            preloaded_workers = evaluator.preload()
            active_logger.info(
                "(%.2fs) Preloaded %d evaluator worker process(es).",
                time.perf_counter() - preload_started,
                preloaded_workers,
            )

        active_logger.info(
            "(%.2fs) Landscape bootstrap completed; starting exploration.",
            time.perf_counter() - initialization_started,
        )

        global_pbar = tqdm(
            total=total_grid_points,
            desc="Landscape Exploration",
            unit="point",
            leave=True,
        )

        completed_bases_summary = []
        for basis_index, basis_seeds, axis, grid_points in basis_specs:
            basis_dir = output_dir / f"basis_{basis_index}"
            basis_dir.mkdir(parents=True, exist_ok=True)

            basis_meas_started = time.perf_counter()
            active_logger.info(
                "Measuring subspace basis %d/%d (seeds: %s, dimension: %d).",
                basis_index + 1,
                len(basis_specs),
                " ".join(str(s) for s in basis_seeds),
                len(basis_seeds),
            )
            basis_info = zo_bootstrap.measure_subspace_basis(
                basis_seeds,
                perturbation,
                run_store=None,
            )
            active_logger.info(
                "(%.2fs) Subspace basis %d measured.",
                time.perf_counter() - basis_meas_started,
                basis_index + 1,
            )
            basis_seeds_tuple = tuple(int(value) for value in basis_info["basis_seeds"])
            basis_scales = tuple(float(value) for value in basis_info["basis_scales"])

            # Points already evaluated by the landscapes in landscape.cache are copied, not evaluated again.
            cache = GridCache.load(spec.landscape.cache, basis_seeds_tuple, axis, runtime.serialized_config())
            cache.check_basis(basis_info)
            cached, missing = cache.split(grid_points)
            if cached:
                active_logger.info(
                    "Copying %d of %d points from %d cached landscape(s); evaluating %d.",
                    len(cached),
                    len(grid_points),
                    len(cache.landscapes),
                    len(missing),
                )
                if global_pbar is not None:
                    global_pbar.update(len(cached))

            eval_started = time.perf_counter()
            results = evaluate_grid_fn(
                missing,
                batches,
                basis_seeds=basis_seeds_tuple,
                basis_scales=basis_scales,
                split=spec.task.split,
                seed=spec.experiment.seed,
                inference_engine=inference_engine,
                perturbation=perturbation,
                data_handler=data_handler,
                evaluator=evaluator,
                global_pbar=global_pbar,
                basis_index=basis_index,
                total_bases=len(basis_specs),
            )
            active_logger.info(
                "(%.2fs) Evaluated basis %d (%d points).",
                time.perf_counter() - eval_started,
                basis_index + 1,
                len(missing),
            )
            cache_summary = None
            if cache.landscapes:
                results = cache.merge(grid_points, cached, results, basis_seeds_tuple, basis_scales)
                cache_summary = cache.summary(results)
                check = cache_summary["center_check"]
                if check is not None and not check["consistent"]:
                    active_logger.warning(
                        "Center evaluated again: %.6g, cached: %.6g. The cached points may not match the new ones.",
                        check["evaluated"],
                        check["cached"],
                    )

            # At the end of each basis exploration, load anchor model again on the main engine
            reload_started = time.perf_counter()
            reload_anchor_fn(inference_engine, perturbation)
            active_logger.info(
                "(%.2fs) Reloaded anchor model on all engines.",
                time.perf_counter() - reload_started,
            )

            # Save this basis subfolder immediately upon completion
            save_started = time.perf_counter()
            with open(basis_dir / "subspace_basis.json", "w", encoding="utf-8") as f:
                json.dump(basis_info, f, indent=2)

            with open(basis_dir / "metadata.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "basis_index": basis_index,
                        "basis_seeds": list(basis_seeds_tuple),
                        "dimension": len(basis_seeds_tuple),
                        "points_per_side": spec.landscape.points_per_side,
                        "geometry": spec.landscape.geometry,
                        "completed_points": len(grid_points),
                        "basis": basis_info,
                        **({"cache": cache_summary} if cache_summary is not None else {}),
                        **({"block": _block_document(spec)} if spec.landscape.block is not None else {}),
                    },
                    f,
                    indent=2,
                )

            with open(basis_dir / "points.json", "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

            assembled_arrays = assemble_grid(results, spec.landscape.points_per_side)
            if len(basis_seeds_tuple) == 2:
                np.savez_compressed(
                    basis_dir / "grid.npz",
                    x=axis,
                    y=axis,
                    axis=axis,
                    **assembled_arrays,
                )
                # One block is a partial grid: only the merged landscape is plotted.
                if spec.landscape.block is None:
                    try:
                        from scripts.plot_landscape import render_landscape_plot

                        scorer_names = "+".join(s.name for s in spec.evaluation.scorers)
                        plot_title = (
                            f"{spec.task.name} ({spec.task.split}, n={spec.task.max_samples}) | "
                            f"{scorer_names} | lato={spec.landscape.total_length:g}"
                        )
                        render_landscape_plot(
                            basis_dir / "grid.npz",
                            basis_dir / "landscape.png",
                            title=plot_title,
                        )
                    except Exception:
                        active_logger.exception(
                            "Failed to render 2D landscape plot for basis %d.",
                            basis_index,
                        )
            else:
                np.savez_compressed(
                    basis_dir / "grid.npz",
                    axis=axis,
                    x=axis,
                    **assembled_arrays,
                )

            active_logger.info(
                "(%.2fs) Saved basis %d artifacts to %s.",
                time.perf_counter() - save_started,
                basis_index + 1,
                basis_dir,
            )

            completed_bases_summary.append({
                "basis_index": basis_index,
                "basis_seeds": list(basis_seeds_tuple),
                "dimension": len(basis_seeds_tuple),
                "subfolder": str(basis_dir),
                "grid": str(basis_dir / "grid.npz"),
                "completed_points": len(grid_points),
            })

        if global_pbar is not None:
            global_pbar.close()

        print(json.dumps({
            "status": "completed",
            "output_dir": str(output_dir),
            "bases": completed_bases_summary,
            "total_completed_points": total_grid_points,
        }))
        return 0
    finally:
        if global_pbar is not None:
            try:
                global_pbar.close()
            except Exception:
                pass
        if evaluator is not None:
            try:
                evaluator.close()
            except Exception:
                active_logger.exception("Evaluator resources did not close cleanly.")
        if inference_engine is not None:
            try:
                inference_engine.cleanup()
            except Exception:
                active_logger.exception("Inference resources did not close cleanly.")
        if environment_initialized:
            try:
                EnvManager.shutdown_cluster()
            except Exception:
                active_logger.exception("Ray resources did not close cleanly.")
        if logger_configured:
            active_logger.close()
