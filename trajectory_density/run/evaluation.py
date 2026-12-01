"""Evaluate sampled models through the shared inference-to-score runner."""
from concurrent.futures import ThreadPoolExecutor
from trajectory_density.run.sampling import noise_seeds, seed_for
from threading import Lock
from tqdm import tqdm


def collect_anchor(iteration, config, store, engine, perturbation, data, evaluator, batches):
    from src.pipelines.zeroth_order.evaluation_runner import EvaluationRunner
    from src.pipelines.zeroth_order.analysis.evaluation import EngineSlice
    root = store.anchor_path(iteration)
    actors = engine.engines
    # Generate a complete deterministic sample plan before assigning work.
    seeds = noise_seeds(config, iteration)
    generation_seed = seed_for(config.experiment.seed, "generation")
    baseline = root / "anchor"

    def evaluate(actor):
        runner = EvaluationRunner(data, evaluator, EngineSlice(engine, actor))
        return runner.run_batches(batches, split=config.task.split, seed=generation_seed, phase_prefix="collection_")

    metrics = evaluate(actors[0])
    store.save_evaluation(baseline, metrics)
    if metrics["evaluation_error_count"]:
        raise RuntimeError("anchor evaluation has infrastructure errors; saved diagnostics")
    progress_lock = Lock()

    def collect_slice(index):
        actor = actors[index]
        for sample in range(index, len(seeds), len(actors)):
            path = root / "perturbations" / f"p_{sample:06d}"
            engine.reset_prefix_caches([actor])
            perturbation._worker_call(actor, "collection_sample", (seeds[sample], config.sampling.scale.sigma, perturbation.chunk_size))
            metrics = evaluate(actor)
            store.save_evaluation(path, metrics, source={
                "anchor": iteration, "population_index": sample, "noise_seed": seeds[sample],
            })
            if metrics["evaluation_error_count"]:
                raise RuntimeError(f"anchor {iteration} sample {sample} has infrastructure errors; saved diagnostics")
            with progress_lock:
                progress.update(1)
        engine.reset_prefix_caches([actor])
        perturbation._worker_call(actor, "collection_restore")

    with tqdm(total=len(seeds), desc=f"Anchor {iteration} perturbations", unit="point", position=1, leave=False, disable=not config.telemetry.stdout) as progress:
        with ThreadPoolExecutor(max_workers=len(actors)) as pool:
            list(pool.map(collect_slice, range(len(actors))))
