import time
from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import ray

from src.core.data.batching import BatchedDataset
from src.core.data.records import validate_sample_limit
from src.core.evaluation.evaluator import Evaluator
from src.core.evaluation.session import EvaluationContext, EvaluationSession
from src.core.run.telemetry import Logger
from src.core.seeding import draw_seed
from src.pipelines.zeroth_order.logprobs import (
    REFERENCE_LOGPROBS,
    ReferenceBatchResult,
)
from src.pipelines.zeroth_order.runtime.inference import InferenceEngine


Batch = Tuple[List[int], List[str], List[Dict[str, Any]]]
InferenceCallback = Callable[[Optional[int], str, list, Optional[float]], None]


def _gpu_balanced_batches(batches: Iterable[Batch], num_engines: int) -> Iterable[Batch]:
    """Balance evaluations that fit in one wave of GPU requests.

    Look ahead by at most one batch per engine plus one, preserving streaming and
    existing boundaries for larger evaluations. Otherwise distribute the selected
    samples evenly without exceeding the largest incoming request or changing their
    order. Population inference bypasses this helper.
    """
    batches = iter(batches)
    if num_engines <= 1:
        yield from batches
        return

    initial = list(islice(batches, num_engines + 1))
    if len(initial) > num_engines:
        yield from initial
        yield from batches
        return

    widths = [len(batch[0]) for batch in initial]
    sample_count = sum(widths)
    active_engines = min(num_engines, sample_count)
    if not sample_count or (
        len(initial) == active_engines and max(widths) - min(widths) <= 1
    ):
        yield from initial
        return

    indices = [index for batch in initial for index in batch[0]]
    prompts = [prompt for batch in initial for prompt in batch[1]]
    targets = [target for batch in initial for target in batch[2]]
    size, remainder = divmod(sample_count, active_engines)
    offset = 0
    for engine_index in range(active_engines):
        end = offset + size + (engine_index < remainder)
        yield indices[offset:end], prompts[offset:end], targets[offset:end]
        offset = end


@dataclass
class DispatchedEvaluationBatch:
    """All immutable context needed to finish one inference/evaluation batch."""

    engine: Any
    model_seed: int
    indices: List[int]
    prompts: List[str]
    targets: List[Dict[str, Any]]
    generation_future: Any
    engine_index: Optional[int] = None
    phase_prefix: str = ""
    reference_scoring: bool = False
    evaluator: Optional[Evaluator] = None


class EvaluationRunner:
    """Shared inference-to-reward pipeline for training and validation.

    The trainer remains responsible for perturbations, scheduling population
    members, and optimization. This class owns the common batch contract:
    generation, optional reference log-probability inference, evaluator dispatch,
    and aggregation.
    """

    def __init__(
        self,
        data_handler: BatchedDataset,
        evaluator: Evaluator,
        inference_engine: InferenceEngine,
        inference_callback: Optional[InferenceCallback] = None,
    ) -> None:
        self.data = data_handler
        self.evaluator = evaluator
        self.optimization_evaluator = (
            evaluator.for_optimization()
            if isinstance(evaluator, Evaluator) else evaluator
        )
        self.session = EvaluationSession(evaluator)
        self.engine = inference_engine
        self.inference_callback = inference_callback
        self._reference_input_cache = OrderedDict()

    def _reference_inputs(self, prompts, targets):
        """Cache immutable tokenizations, never scores or weight-dependent KV state."""
        if len(prompts) != len(targets):
            raise ValueError("Evaluation prompts and targets are not aligned.")
        sequences, prefixes = [], []
        for prompt, target in zip(prompts, targets):
            if not isinstance(target, dict) or "reference_text" not in target:
                raise ValueError("log_prob requires target.reference_text.")
            key = (prompt, str(target["reference_text"]))
            cached = self._reference_input_cache.get(key)
            if cached is None:
                inputs, boundaries = self.data.build_logprob_inputs([prompt], [target])
                cached = (tuple(inputs[0]["prompt_token_ids"]), boundaries[0])
                self._reference_input_cache[key] = cached
                if len(self._reference_input_cache) > 4096:
                    self._reference_input_cache.popitem(last=False)
            self._reference_input_cache.move_to_end(key)
            tokens, prefix = cached
            sequences.append({"prompt_token_ids": list(tokens)})
            prefixes.append(prefix)
        return sequences, prefixes

    def dispatch_batch(
        self,
        engine: Any,
        model_seed: int,
        batch: Batch,
        engine_index: Optional[int] = None,
        phase_prefix: str = "",
        optimization: bool = True,
    ) -> DispatchedEvaluationBatch:
        """Starts all inference for this batch; collection never dispatches GPU work."""
        indices, prompts, targets = batch
        evaluator = self.optimization_evaluator if optimization else self.evaluator
        reference_scoring = REFERENCE_LOGPROBS in evaluator.required_runtime_features
        if reference_scoring:
            sequences, prefixes = self._reference_inputs(prompts, targets)
            generation_future, _ = self.engine.dispatch_reference_batch(
                engine, model_seed, sequences, prefixes,
                requires_generation=getattr(evaluator, "requires_generation", True),
            )
        else:
            generation_future, _ = self.engine.dispatch(engine, model_seed, prompts)
        return DispatchedEvaluationBatch(
            engine=engine,
            engine_index=engine_index,
            model_seed=int(model_seed),
            indices=indices,
            prompts=prompts,
            targets=targets,
            generation_future=generation_future,
            phase_prefix=phase_prefix,
            reference_scoring=reference_scoring,
            evaluator=evaluator,
        )

    def _collect(self, future: Any, runtime: DispatchedEvaluationBatch, phase: str):
        try:
            result = ray.get(future)
        finally:
            self.engine.finish_dispatch(future)
        outputs, actor_duration = self.engine.unpack_generation_result(result)
        if self.inference_callback is not None:
            self.inference_callback(
                runtime.engine_index,
                phase,
                outputs,
                actor_duration,
            )
        return outputs

    def evaluate_dispatched(
        self,
        runtime: DispatchedEvaluationBatch,
    ) -> Dict[Any, Dict[str, Any]]:
        """Finishes one dispatched batch and starts its CPU reward work."""
        evaluator = runtime.evaluator if runtime.evaluator is not None else self.evaluator
        evaluator_kwargs: Dict[str, Any] = {}
        if runtime.reference_scoring:
            try:
                result = ray.get(runtime.generation_future)
            finally:
                self.engine.finish_dispatch(runtime.generation_future)
            if not isinstance(result, ReferenceBatchResult):
                raise TypeError("Expected a compact reference-scoring result.")
            if len(result.reference_logprobs) != len(runtime.prompts):
                raise ValueError("Reference scores are not aligned with the batch.")
            if self.inference_callback is not None:
                for phase, summaries, duration in result.phases:
                    self.inference_callback(
                        runtime.engine_index, f"{runtime.phase_prefix}{phase}",
                        summaries, duration,
                    )
            outputs = result.generation_outputs
            evaluator_kwargs[REFERENCE_LOGPROBS] = result.reference_logprobs
        else:
            outputs = self._collect(
                runtime.generation_future, runtime,
                f"{runtime.phase_prefix}generation",
            )
        if runtime.reference_scoring and not getattr(evaluator, "requires_generation", True):
            # Keep the configured rollout-shaped reporting contract without any
            # sampled responses. No textual evaluator receives these placeholders.
            grouped_outputs = [
                [""] * self.engine.num_rollouts for _ in runtime.prompts
            ]
        else:
            if len(outputs) != len(runtime.prompts):
                raise ValueError("Generation outputs are not aligned with the batch.")
            grouped_outputs = [
                [completion.text for completion in prompt_output.outputs]
                for prompt_output in outputs
            ]
        return EvaluationSession(evaluator).dispatch(
            EvaluationContext(
                grouped_outputs=grouped_outputs,
                targets=runtime.targets,
                indices=runtime.indices,
                prompts=runtime.prompts,
                runtime_features=evaluator_kwargs,
                data_source=getattr(self.data, "dataset_name", ""),
            )
        )

    def aggregate(
        self,
        minibatch_handles: Iterable[Dict[Any, Dict[str, Any]]],
        model_seed: int,
        iteration_seed: int,
    ) -> Dict[str, Any]:
        """Aggregates evaluator futures using the evaluator's canonical logic."""
        return self.evaluator.aggregate_minibatch_futures(
            minibatch_handles=list(minibatch_handles),
            model_seed=model_seed,
            iteration_seed=iteration_seed,
        )

    def run(
        self,
        split: str = "validation",
        max_samples: int = -1,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Evaluates the unchanged baseline over a deterministic dataset split.

        The configured ``mini_batch_size`` caps request width. Evaluation may use
        smaller requests to occupy the available GPUs.
        """
        validate_sample_limit(max_samples)
        batches = self.data.get_evaluation_batches(
            split=split,
            max_samples=max_samples,
            seed=seed,
        )
        return self.run_batches(batches, split=split, seed=seed)

    def run_batches(
        self,
        batches: Iterable[Batch],
        split: str,
        seed: int,
        phase_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluates selected samples, balancing requests that fit in one GPU wave."""
        started = time.perf_counter()
        batches = iter(_gpu_balanced_batches(batches, len(self.engine.engines)))
        rng = np.random.default_rng(seed)
        inflight: Dict[Any, DispatchedEvaluationBatch] = {}
        handles = []
        sample_count = 0
        effective_phase_prefix = (
            f"{split}_"
            if phase_prefix is None
            else str(phase_prefix)
        )

        for engine_index, engine in enumerate(self.engine.engines):
            try:
                batch = next(batches)
            except StopIteration:
                break
            runtime = self.dispatch_batch(
                engine,
                draw_seed(rng),
                batch,
                engine_index=engine_index,
                phase_prefix=effective_phase_prefix,
                optimization=False,
            )
            inflight[runtime.generation_future] = runtime

        if not inflight:
            raise ValueError(f"The selected {split} split is empty.")

        while inflight:
            completed, _ = ray.wait(list(inflight), num_returns=1)
            runtime = inflight.pop(completed[0])
            handles.append(self.evaluate_dispatched(runtime))
            sample_count += len(runtime.indices)
            try:
                batch = next(batches)
            except StopIteration:
                continue
            next_runtime = self.dispatch_batch(
                runtime.engine,
                draw_seed(rng),
                batch,
                engine_index=runtime.engine_index,
                phase_prefix=effective_phase_prefix,
                optimization=False,
            )
            inflight[next_runtime.generation_future] = next_runtime

        # Committed-model evaluation is another fixed-weight cache scope. Close it
        # after its final batch so a later ZO transition cannot inherit stale KVs.
        self.engine.reset_prefix_caches()
        metrics = self.aggregate(handles, model_seed=seed, iteration_seed=seed)
        metrics["evaluation_sample_count"] = sample_count
        metrics["duration_s"] = time.perf_counter() - started
        metrics["split"] = split
        failures = metrics.get("evaluation_failure_count", 0)
        if failures:
            Logger.warning(
                "%s evaluation produced %d failed prompt-rollouts; each received reward 0.",
                split.capitalize(),
                failures,
            )
        return metrics
