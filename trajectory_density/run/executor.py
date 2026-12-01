"""Standalone orchestration; no optimizer training loop or density postprocessing."""
import argparse
from pathlib import Path
import json
import os
from tqdm import tqdm

from src.core.configuration import add_config_arguments
from src.core.run.telemetry import Logger
from trajectory_density.run.configuration import load_collection, schema_text
from trajectory_density.run.source import inspect_source, make_runtime
from trajectory_density.run.storage import CollectionStore, output_lock


def build_parser():
    parser = argparse.ArgumentParser(description="Collect Gaussian neighborhood evaluations along a recorded ES trajectory.", allow_abbrev=False)
    add_config_arguments(parser, include_smoke=True)
    parser._option_string_actions["--smoke-run"].help = (
        "Run a bounded collection on the selected GPU (<=4 points/examples, <=2 anchors)."
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--artifacts-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--available-gpus", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--inspect", action="store_true", help="Inspect the source run and prepared task identity without starting GPU workers or writing output.")
    return parser


def prepare_data(config, source, runtime):
    from src.core.catalog import load_plugins
    from src.core.evaluation.factory import build_evaluator_from_config
    from src.pipelines.zeroth_order.analysis.evaluation import prepare_data as prepare_split, fixed_batches
    load_plugins("src.tasks")
    evaluator = build_evaluator_from_config(
        config.evaluation, max_workers=config.runtime.cpus, verbose=False,
    )
    try:
        snapshot, data, capabilities = prepare_split(
            source.spec.model, config.task.name, data_config=config.data, split=config.task.split,
            max_response_length=config.evaluation.max_response_length,
            max_samples=config.task.max_samples, mini_batch_size=config.evaluation.mini_batch_size,
            evaluator=evaluator,
        )
        runtime.model_name = str(snapshot)
        batches = fixed_batches(data, split=config.task.split,
                                max_samples=config.task.max_samples, seed=config.experiment.seed)
        return evaluator, data, capabilities, batches
    except BaseException:
        evaluator.close()
        raise


def _host_memory_check(runtime, parameter_bytes):
    """Reserve snapshots plus one model/state checkpoint load on the replay actor."""
    import psutil
    from src.pipelines.zeroth_order.catalog import load_evolution_strategies
    slots = load_evolution_strategies()[runtime.evolution_strategy].per_tensor_slot_count()
    # GPU anchors need no host snapshot; only engine 0 loads checkpoint payloads.
    host_copies = 0 if runtime.anchor_model else runtime.num_engines
    dtype_bytes = {"float16": 2, "bfloat16": 2, "float32": 4}
    state_ratio = dtype_bytes[runtime.state_dtype] / dtype_bytes.get(runtime.model_dtype, 2)
    required = int(parameter_bytes * (host_copies + 2 + slots * state_ratio))
    available = psutil.virtual_memory().available
    for root in (Path("/sys/fs/cgroup"),):
        try:
            limit = (root / "memory.max").read_text().strip()
            if limit != "max":
                available = min(available, int(limit) - int((root / "memory.current").read_text()))
        except OSError:
            pass
    if required > available:
        raise ValueError(f"host snapshot/checkpoint budget needs {required} bytes, only {available} available; request more SLURM memory")


def run(args):
    if args.help_config:
        print(schema_text())
        return 0
    config, source = inspect_source(load_collection(args.config, args.config_yaml))
    if args.available_gpus is not None and args.available_gpus != config.runtime.gpus:
        raise ValueError("allocated GPU count differs from runtime.gpus")
    if args.inspect:
        print(json.dumps({"status": "ok", "source": str(source.root), "anchors": source.selected, "runtime": config.runtime.model_dump(), "config": config.model_dump(mode="json")}))
        return 0
    output = args.output_dir or (args.artifacts_dir / "trajectory_density" if args.artifacts_dir else config.storage.artifact_root / config.experiment.name)
    output = output.expanduser().resolve()
    if (output == source.root or source.root in output.parents) and (
        source.root / ".trajectory_density" not in output.parents
    ):
        raise ValueError("collection output inside the source run must be beneath .trajectory_density/")
    if args.smoke_run:
        # A smoke is a real bounded collection, always on compute; caller supplies micro config.
        if config.sampling.points > 4 or len(source.selected) > 2 or config.task.max_samples not in range(1, 5):
            raise ValueError("--smoke-run requires <=4 points, <=2 anchors and 1..4 dataset examples")
    with output_lock(output):
        return execute(config, source, output)


def execute(config, source, output):
    from src.pipelines.zeroth_order import bootstrap
    from src.pipelines.zeroth_order.runtime.capacity import derive_inference_capacity
    from src.pipelines.zeroth_order.catalog import load_evolution_strategies
    from trajectory_density.run.evaluation import collect_anchor
    runtime = make_runtime(source, config)
    runtime.ray_temp_dir = os.environ.get("LLM_OPT_RAY_TEMP_DIR")
    store = CollectionStore(output, config, source)
    evaluator = engine = env = None
    initialized = False
    Logger.configure(store.store, enable_stdout=config.telemetry.stdout,
                     enable_library_output=config.telemetry.library_output,
                     wandb_sync_online=False, scope_verbose={}, profile_mode="no")
    try:
        store.initialize()
        # CUDA environment is fixed before importing inference or initializing torch CUDA.
        env = bootstrap.prepare_cuda_runtime(runtime)
        evaluator, data, caps, batches = prepare_data(config, source, runtime)
        store.manifest["sample_count"] = sum(len(batch[0]) for batch in batches)
        store.manifest["status"] = "running"
        store.flush()
        caps = derive_inference_capacity(
            (caps,), request_widths=(max(len(b[0]) for b in batches),),
            num_rollouts=config.evaluation.num_rollouts,
            requires_prompt_logprobs="reference_logprobs" in evaluator.required_runtime_features,
        )
        for name in ("requires_prompt_logprobs", "max_response_len", "max_model_len", "max_num_seqs", "max_num_batched_tokens"):
            setattr(runtime, name, getattr(caps, name))
        bootstrap.configure_vllm_runtime(runtime, evaluator)
        bootstrap.resolve_zo_chunk_size(runtime)
        bootstrap.resolve_gpu_memory_utilization(runtime)
        # Read-only reuse of original adapter; never create adapter assets in output.
        lora = bootstrap.resolve_lora(runtime, store.store) if source.adapter else None
        groups = env.initialize_cluster(global_seed=runtime.global_seed,
            num_physical_cpus=runtime.num_physical_cpus, num_physical_gpus=runtime.num_physical_gpus,
            physical_gpus=runtime.physical_gpus, ray_temp_dir=runtime.ray_temp_dir,
            ray_object_store_memory=runtime.ray_object_store_memory, deterministic=runtime.deterministic)
        initialized = True
        from src.pipelines.zeroth_order.analysis.inference import AnalysisEngine, AnalysisLoRaEngine
        engine = bootstrap.build_inference_engine(runtime, groups, lora,
            engine_class=AnalysisEngine, lora_engine_class=AnalysisLoRaEngine)
        bootstrap.verify_zo_memory_headroom(runtime, engine)
        perturbation = bootstrap.create_perturbation_executor(runtime, engine)
        parameter_bytes = perturbation._worker_call(engine.engines[0], "collection_parameter_bytes")
        _host_memory_check(runtime, parameter_bytes)
        perturbation.initialize_synchronization(env.get_ip(), env.get_open_port())
        strategy_class = load_evolution_strategies()[runtime.evolution_strategy]
        perturbation.adopt_strategy(bootstrap.build_evolution_strategy(strategy_class, runtime))
        perturbation.initialize_state()
        # Synchronize initialization as well as transitions, including generated adapters.
        perturbation.broadcast_all_weights(0, 0, "anchor/0", dict(source.tree.node("anchor/0").state_refs))
        if runtime.anchor_model:
            perturbation.refresh_anchors("anchor/0")
        evaluator.preload()
        with tqdm(total=len(source.selected), desc="Anchors", unit="anchor", position=0, disable=not config.telemetry.stdout) as progress:
            for iteration in source.selected:
                from src.pipelines.zeroth_order.analysis.replay import reconstruct
                engine.reset_prefix_caches()
                replay = reconstruct(source, f"anchor/{iteration}", perturbation, engine.engines[0],
                            mode=config.replay.mode, reuse_resident_anchor=config.replay.reuse_resident_anchor)
                state_refs = dict(source.tree.node(f"anchor/{iteration}").state_refs)
                perturbation.broadcast_all_weights(0, iteration, f"anchor/{iteration}", state_refs)
                if runtime.anchor_model:
                    perturbation.refresh_anchors(f"anchor/{iteration}")
                for actor in engine.engines:
                    perturbation._worker_call(actor, "collection_snapshot")
                collect_anchor(iteration, config, store, engine, perturbation, data, evaluator, batches)
                store.manifest["anchors"][str(iteration)] = replay
                store.flush()
                for actor in engine.engines:
                    perturbation._worker_call(actor, "collection_release_snapshot")
                progress.update(1)
        store.manifest["status"] = "completed"
        store.flush()
        Logger.info("Collection saved to %s", output)
        return 0
    except BaseException:
        if store.manifest is not None:
            store.manifest["status"] = "interrupted"
            store.flush()
        raise
    finally:
        try:
            if engine is not None:
                engine.cleanup()
        finally:
            try:
                if initialized:
                    env.shutdown_cluster()
            finally:
                try:
                    if evaluator is not None:
                        evaluator.close()
                finally:
                    Logger.close()
