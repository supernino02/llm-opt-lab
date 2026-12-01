from __future__ import annotations

import math
import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Iterator, Optional, Union

from src.core.run.metrics import ProfileResult
from src.core.run.profiling import NullPipelineProfiler, PipelineProfiler
from src.pipelines.zeroth_order.profiling_protocol import PHASE_METRICS_ATTRIBUTE


class Profiler(PipelineProfiler):
    """Process-level profiler for the single iteration driven by the trainer."""

    # Removed unused phases to avoid confusion in profiler output.
    _CRITICAL_PHASES = (
        "inference_pipeline",
        "evaluation_wait",
        "model_update",
        "broadcast",
        "state_statistics",
        "checkpoint",
        "train_evaluation",
        "validation_evaluation",
    )
    _PHASES = _CRITICAL_PHASES
    _PIPELINE_ENGINE_PHASES = (
        "generation",
        "logprob",
        "parameter_prepare",
        "anchor_restore",
    )
    _ENGINE_PHASES = (
        *_PIPELINE_ENGINE_PHASES,
        "train_generation",
        "train_logprob",
        "validation_generation",
        "validation_logprob",
    )
    _WORKLOAD_COUNTERS = (
        "prompts",
        "rollouts",
        "prompt_tokens",
        "generated_tokens",
        "prefill_tokens",
        "decode_tokens",
    )

    @classmethod
    def _new_generation_workload(cls) -> dict[str, int | float]:
        return {
            **{name: 0 for name in cls._WORKLOAD_COUNTERS},
            "prefill_time_s": 0.0,
            "decode_time_s": 0.0,
        }

    def start_iteration(
        self,
        iteration: int,
        iteration_seed: int,
        num_engines: int,
    ) -> None:
        state = self._start_profile(
            iteration=int(iteration),
            iteration_seed=int(iteration_seed),
            num_engines=int(num_engines),
        )
        state["engines"] = {
            index: {
                "time_s": {name: 0.0 for name in self._ENGINE_PHASES},
                "workload": {
                    "optimizer_units": 0,
                    **self._new_generation_workload(),
                },
                "train_workload": self._new_generation_workload(),
                "validation_workload": self._new_generation_workload(),
            }
            for index in range(int(num_engines))
        }

    @contextmanager
    def engine_phase(self, engine_idx: int, name: str) -> Iterator[None]:
        state = self._state
        if state is None:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            engine_times = state["engines"][engine_idx]["time_s"]
            engine_times[name] = engine_times.get(name, 0.0) + time.perf_counter() - started

    def record_engine_duration(
        self,
        engine_idx: int,
        name: str,
        duration_s: Optional[float],
    ) -> None:
        state = self._state
        if state is None or duration_s is None:
            return
        engine_times = state["engines"][engine_idx]["time_s"]
        engine_times[name] = engine_times.get(name, 0.0) + max(
            0.0,
            float(duration_s),
        )

    def record_optimizer_unit(self, engine_idx: int) -> None:
        if self._state is not None:
            self._state["engines"][engine_idx]["workload"]["optimizer_units"] += 1

    def record_generation(
        self,
        engine_idx: int,
        outputs: list,
        scope: str = "perturbations",
    ) -> None:
        if self._state is None:
            return
        workload_keys = {
            "perturbations": "workload",
            "training_batch": "train_workload",
            "validation": "validation_workload",
        }
        if scope not in workload_keys:
            raise ValueError(
                "Generation profiling scope must be perturbations, training_batch, "
                "or validation."
            )
        workload_key = workload_keys[scope]
        workload = self._state["engines"][engine_idx][workload_key]
        workload["prompts"] += len(outputs)
        actor_phase_metrics = (
            getattr(outputs[0], PHASE_METRICS_ATTRIBUTE, None)
            if outputs
            else None
        )
        if not isinstance(actor_phase_metrics, dict):
            actor_phase_metrics = None
        prefill_times = []
        decode_times = []
        for prompt_output in outputs:
            prompt_ids = getattr(prompt_output, "prompt_token_ids", None) or ()
            workload["prompt_tokens"] += len(prompt_ids)
            completions = getattr(prompt_output, "outputs", None) or ()
            workload["rollouts"] += len(completions)
            decoded_after_first = 0
            for completion in completions:
                token_ids = getattr(completion, "token_ids", None) or ()
                workload["generated_tokens"] += len(token_ids)
                decoded_after_first += max(0, len(token_ids) - 1)

            if actor_phase_metrics is None:
                metrics = getattr(prompt_output, "metrics", None)
                first_scheduled = getattr(metrics, "first_scheduled_time", None)
                first_token = getattr(metrics, "first_token_time", None)
                finished = getattr(metrics, "finished_time", None)
                if self._valid_interval(first_scheduled, first_token):
                    prefill_times.append(float(first_token) - float(first_scheduled))
                    workload["prefill_tokens"] += len(prompt_ids)
                if self._valid_interval(first_token, finished):
                    decode_times.append(float(finished) - float(first_token))
                    workload["decode_tokens"] += decoded_after_first
        if actor_phase_metrics is not None:
            workload["prefill_tokens"] += max(
                0,
                int(actor_phase_metrics.get("prefill_tokens", 0)),
            )
            workload["decode_tokens"] += max(
                0,
                int(actor_phase_metrics.get("decode_tokens", 0)),
            )
            for name in ("prefill_time_s", "decode_time_s"):
                value = float(actor_phase_metrics.get(name, 0.0))
                if math.isfinite(value) and value > 0.0:
                    workload[name] += value
        if prefill_times:
            workload["prefill_time_s"] += max(prefill_times)
        if decode_times:
            workload["decode_time_s"] += max(decode_times)

    @staticmethod
    def _valid_interval(start, end) -> bool:
        if start is None or end is None:
            return False
        try:
            start_value, end_value = float(start), float(end)
        except (TypeError, ValueError):
            return False
        return (
            math.isfinite(start_value)
            and math.isfinite(end_value)
            and end_value > start_value
        )

    def _aggregate_workload(self, state: dict, key: str) -> dict:
        engines = tuple(state["engines"].values())
        result = {
            "num_engines": state["num_engines"],
            **{
                name: int(sum(engine[key][name] for engine in engines))
                for name in self._WORKLOAD_COUNTERS
            },
            "prefill_time_s": float(max(
                (engine[key]["prefill_time_s"] for engine in engines),
                default=0.0,
            )),
            "decode_time_s": float(max(
                (engine[key]["decode_time_s"] for engine in engines),
                default=0.0,
            )),
        }
        if key == "workload":
            result["optimizer_units"] = int(sum(
                engine[key]["optimizer_units"] for engine in engines
            ))
        return result

    @staticmethod
    def _phase_rates(workload: dict) -> dict[str, float]:
        prefill_time = float(workload["prefill_time_s"])
        decode_time = float(workload["decode_time_s"])
        return {
            "prefill_tokens_per_s": (
                workload["prefill_tokens"] / prefill_time if prefill_time else 0.0
            ),
            "decode_tokens_per_s": (
                workload["decode_tokens"] / decode_time if decode_time else 0.0
            ),
        }

    def finalize(self) -> Optional[ProfileResult]:
        state, duration = self._finish_profile()
        if state is None:
            return None

        critical = {name: float(state["phase_times"][name]) for name in self._CRITICAL_PHASES}
        critical["other"] = max(0.0, duration - sum(critical.values()))
        pipeline_duration = critical["inference_pipeline"]
        capacity = pipeline_duration * state["num_engines"]

        totals = {
            name: sum(engine["time_s"][name] for engine in state["engines"].values())
            for name in self._ENGINE_PHASES
        }
        validation_generation_time = totals["validation_generation"]
        validation_logprob_time = totals["validation_logprob"]
        train_generation_time = totals["train_generation"]
        train_logprob_time = totals["train_logprob"]
        weight_time = totals["parameter_prepare"]
        anchor_time = totals["anchor_restore"]
        attributed_time = totals["generation"] + totals["logprob"] + weight_time + anchor_time
        if capacity > 0:
            pipeline_capacity = {
                "generation_fraction": min(1.0, totals["generation"] / capacity),
                "logprob_fraction": min(1.0, totals["logprob"] / capacity),
                "parameter_prepare_fraction": min(1.0, weight_time / capacity),
                "anchor_restore_fraction": min(1.0, anchor_time / capacity),
                "idle_or_overhead_fraction": max(0.0, 1.0 - attributed_time / capacity),
            }
        else:
            pipeline_capacity = {
                "generation_fraction": 0.0,
                "logprob_fraction": 0.0,
                "parameter_prepare_fraction": 0.0,
                "anchor_restore_fraction": 0.0,
                "idle_or_overhead_fraction": 0.0,
            }

        engine_busy_times = []
        verbose_engines = []
        for engine_idx, engine in state["engines"].items():
            engine_time = engine["time_s"]
            # Validation inference happens outside inference_pipeline and must not
            # consume that phase's capacity or create a negative idle estimate.
            busy_time = sum(
                engine_time.get(name, 0.0)
                for name in self._PIPELINE_ENGINE_PHASES
            )
            engine_busy_times.append(busy_time)
            idle_time = max(0.0, pipeline_duration - busy_time)
            verbose_engines.append({
                "engine_id": engine_idx,
                "workload": dict(engine["workload"]),
                "train_workload": dict(engine["train_workload"]),
                "validation_workload": dict(engine["validation_workload"]),
                "time_s": {
                    **{name: float(value) for name, value in engine_time.items()},
                    "idle_or_overhead": float(idle_time),
                },
                "busy_fraction": min(1.0, busy_time / pipeline_duration) if pipeline_duration else 0.0,
            })

        mean_busy = sum(engine_busy_times) / len(engine_busy_times) if engine_busy_times else 0.0
        imbalance = (
            (max(engine_busy_times) - min(engine_busy_times)) / mean_busy
            if mean_busy > 0 and len(engine_busy_times) > 1
            else 0.0
        )
        pipeline_capacity["engine_imbalance"] = float(imbalance)

        workload = self._aggregate_workload(state, "workload")
        validation_workload = self._aggregate_workload(state, "validation_workload")
        train_workload = self._aggregate_workload(state, "train_workload")
        throughput = {
            "generated_tokens_per_iteration_s": workload["generated_tokens"] / duration if duration else 0.0,
            "optimizer_units_per_iteration_s": workload["optimizer_units"] / duration if duration else 0.0,
            **self._phase_rates(workload),
        }
        validation_duration = critical["validation_evaluation"]
        validation = {
            "executed": validation_duration > 0.0,
            "duration_s": validation_duration,
            "generation_engine_s": float(validation_generation_time),
            "logprob_engine_s": float(validation_logprob_time),
            "workload": validation_workload,
            "generated_tokens_per_s": (
                validation_workload["generated_tokens"] / validation_duration
                if validation_duration
                else 0.0
            ),
            **self._phase_rates(validation_workload),
        }
        post_update_train_duration = critical["train_evaluation"]
        post_update_train = {
            "executed": post_update_train_duration > 0.0,
            "duration_s": post_update_train_duration,
            "generation_engine_s": float(train_generation_time),
            "logprob_engine_s": float(train_logprob_time),
            "workload": train_workload,
            "generated_tokens_per_s": (
                train_workload["generated_tokens"] / post_update_train_duration
                if post_update_train_duration
                else 0.0
            ),
            **self._phase_rates(train_workload),
        }

        primary_stage = max(critical, key=critical.get)
        primary = primary_stage
        if primary_stage == "inference_pipeline":
            pipeline_candidates = {
                "generation": pipeline_capacity["generation_fraction"],
                "logprob": pipeline_capacity["logprob_fraction"],
                "parameter_prepare": pipeline_capacity["parameter_prepare_fraction"],
                "anchor_restore": pipeline_capacity["anchor_restore_fraction"],
                "idle_or_overhead": pipeline_capacity["idle_or_overhead_fraction"],
            }
            primary = max(pipeline_candidates, key=pipeline_candidates.get)

        document = {
            "iteration": {
                "index": state["iteration"],
                "seed": state["iteration_seed"],
                "status": "completed",
                "duration_s": float(duration),
            },
            "workload": workload,
            "critical_path_s": critical,
            "pipeline_capacity": pipeline_capacity,
            "throughput": throughput,
            "training_batch": post_update_train,
            "validation": validation,
            "bottleneck": {
                "primary": primary,
                "iteration_fraction": critical[primary_stage] / duration if duration else 0.0,
            },
        }
        if self.verbose:
            document["engines"] = verbose_engines

        metrics = {
            "profile/time/iteration_s": duration,
            **{
                f"profile/time/{name}_s": value
                for name, value in critical.items()
                if value > 0.0
            },
            **{f"profile/pipeline/{name}": value for name, value in pipeline_capacity.items()},
            "profile/throughput/generated_tokens_per_s": throughput["generated_tokens_per_iteration_s"],
            "profile/throughput/optimizer_units_per_s": throughput["optimizer_units_per_iteration_s"],
            "profile/throughput/prefill_tokens_per_s": throughput["prefill_tokens_per_s"],
            "profile/throughput/decode_tokens_per_s": throughput["decode_tokens_per_s"],
        }
        if post_update_train["executed"]:
            metrics.update({
                "profile/training_batch/executed": 1.0,
                "profile/training_batch/generation_engine_s": post_update_train["generation_engine_s"],
                "profile/training_batch/logprob_engine_s": post_update_train["logprob_engine_s"],
                "profile/training_batch/prompts": float(train_workload["prompts"]),
                "profile/training_batch/prompt_tokens": float(train_workload["prompt_tokens"]),
                "profile/training_batch/generated_tokens": float(train_workload["generated_tokens"]),
                "profile/training_batch/generated_tokens_per_s": post_update_train["generated_tokens_per_s"],
                "profile/training_batch/prefill_tokens_per_s": post_update_train["prefill_tokens_per_s"],
                "profile/training_batch/decode_tokens_per_s": post_update_train["decode_tokens_per_s"],
            })
        if validation["executed"]:
            metrics.update({
                "profile/validation/generation_engine_s": validation["generation_engine_s"],
                "profile/validation/logprob_engine_s": validation["logprob_engine_s"],
                "profile/validation/prompts": float(validation_workload["prompts"]),
                "profile/validation/prompt_tokens": float(
                    validation_workload["prompt_tokens"]
                ),
                "profile/validation/generated_tokens": float(
                    validation_workload["generated_tokens"]
                ),
                "profile/validation/generated_tokens_per_s": validation[
                    "generated_tokens_per_s"
                ],
                "profile/validation/prefill_tokens_per_s": validation[
                    "prefill_tokens_per_s"
                ],
                "profile/validation/decode_tokens_per_s": validation[
                    "decode_tokens_per_s"
                ],
            })
        return ProfileResult(document=document, metrics=metrics)


class NullProfiler(NullPipelineProfiler):
    """Inert stand-in carrying the ZO profiler's recording surface."""

    def engine_phase(
        self,
        engine_idx: int,
        name: str,
    ) -> AbstractContextManager[None]:
        del engine_idx, name
        return nullcontext()

    def record_engine_duration(
        self,
        engine_idx: int,
        name: str,
        duration_s: Optional[float],
    ) -> None:
        del engine_idx, name, duration_s

    def record_optimizer_unit(self, engine_idx: int) -> None:
        del engine_idx

    def record_generation(
        self,
        engine_idx: int,
        outputs: list,
        scope: str = "perturbations",
    ) -> None:
        del engine_idx, outputs, scope


def create_profiler(
    *,
    enabled: bool,
    verbose: bool = False,
) -> Union[Profiler, NullProfiler]:
    """Build the profiler the trainer will call for every iteration.

    A run that did not ask for profiling gets the inert object rather than
    ``None``, so the trainer never guards a profiling call.
    """
    if not enabled:
        return NullProfiler()
    return Profiler(verbose=verbose)
