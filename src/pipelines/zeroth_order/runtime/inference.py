

import math
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order import ZO_CUDA_ALLOC_CONF
from src.pipelines.zeroth_order.profiling_protocol import PHASE_METRICS_ATTRIBUTE
from src.pipelines.zeroth_order.logprobs import ReferenceBatchResult, reference_logprobs_from_vllm
from src.pipelines.zeroth_order.runtime.environment import EnvManager


class _PhaseStatsCapture:
    """Collect vLLM V1's finished-request phase statistics for one generate call."""

    def __init__(self, *args, **kwargs):
        del args, kwargs
        self.reset()

    def reset(self) -> None:
        self._finished = []

    def record(self, scheduler_stats, iteration_stats, engine_idx=0) -> None:
        del scheduler_stats, engine_idx
        if iteration_stats is None:
            return
        self._finished.extend(iteration_stats.finished_requests)

    def snapshot(self) -> Dict[str, float | int]:
        def duration(item, name: str) -> float:
            value = float(getattr(item, name, 0.0) or 0.0)
            return value if math.isfinite(value) and value > 0.0 else 0.0

        return {
            "prefill_tokens": sum(
                max(0, int(getattr(item, "num_prompt_tokens", 0) or 0))
                for item in self._finished
            ),
            "decode_tokens": sum(
                max(0, int(getattr(item, "num_generation_tokens", 0) or 0) - 1)
                for item in self._finished
            ),
            "prefill_time_s": max(
                (duration(item, "prefill_time") for item in self._finished),
                default=0.0,
            ),
            "decode_time_s": max(
                (duration(item, "decode_time") for item in self._finished),
                default=0.0,
            ),
        }

    def log(self) -> None:
        pass

    def log_engine_initialized(self) -> None:
        pass


class ZONcclLLM(LLM):
    """GPU-resident actor whose expensive vLLM initialization is wave-scheduled."""

    def __init__(
        self,
        global_seed: int,
        deterministic: bool,
        noise_generation: str,
        state_dtype: str = "float32",
        buffer_dtype: str = "float32",
        noise_dtype: str | None = None,
        anchor_model: bool = False,
    ):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        self._global_seed = int(global_seed)
        self._deterministic = bool(deterministic)
        self._noise_generation = str(noise_generation)
        self._state_dtype = str(state_dtype)
        self._buffer_dtype = str(buffer_dtype)
        self._noise_dtype = noise_dtype or buffer_dtype
        self._anchor_model = bool(anchor_model)
        self._zo_initialized = False
        self._zo_shutdown_complete = False

    def zo_initialize(self, engine_kwargs: Dict[str, Any]) -> bool:
        """Loads vLLM after the controller assigns this actor to a safe startup wave."""
        if self._zo_initialized:
            raise RuntimeError("The vLLM actor is already initialized.")
        EnvManager.set_global_determinism(
            self._global_seed,
            deterministic=self._deterministic,
        )
        super().__init__(**dict(engine_kwargs))
        self._phase_stats_capture = None
        if engine_kwargs.get("disable_log_stats") is False:
            manager = getattr(self.llm_engine, "logger_manager", None)
            if manager is None:
                raise RuntimeError(
                    "Profiling requested, but vLLM did not initialize its statistics manager."
                )
            capture = _PhaseStatsCapture()
            for loggers in manager.per_engine_logger_dict.values():
                loggers.append(capture)
            self._phase_stats_capture = capture
        configured = self.collective_rpc(
            "configure_noise_generation",
            args=(
                self._noise_generation,
                self._state_dtype,
                self._buffer_dtype,
                self._noise_dtype,
                self._anchor_model,
            ),
        )
        if not configured or not all(configured):
            raise RuntimeError("At least one worker rejected noise-source configuration.")
        self._zo_initialized = True
        return True

    def generate_profiled(self, *args, **kwargs):
        """Return outputs with actor time and vLLM V1's exact phase statistics."""
        capture = self._phase_stats_capture
        if capture is None:
            raise RuntimeError("Profiled generation requires vLLM statistics capture.")
        capture.reset()
        started = time.perf_counter()
        outputs = super().generate(*args, **kwargs)
        if outputs:
            setattr(outputs[0], PHASE_METRICS_ATTRIBUTE, capture.snapshot())
        return outputs, time.perf_counter() - started

    def score_reference_batch(
        self,
        sequences,
        prefix_lengths,
        scoring_params,
        generation_params=None,
        profile=False,
        generation_first=False,
        **kwargs,
    ):
        """Complete one fixed-weight batch without a driver-side scoring barrier.

        Greedy generation can reuse scored KV blocks. Stochastic generation keeps
        the original order: changing prefill/cache use can change seeded samples.
        """
        if len(sequences) != len(prefix_lengths):
            raise ValueError("Scoring inputs and boundaries are not aligned.")
        phases = []

        def generate(inputs, params, phase):
            if profile:
                outputs, duration = self.generate_profiled(
                    inputs, params, use_tqdm=False, **kwargs
                )
                # The profiler only consumes lengths and timing metadata. Ranges
                # preserve that protocol without serializing token ID arrays.
                summaries = [
                    SimpleNamespace(
                        prompt_token_ids=range(len(output.prompt_token_ids)),
                        outputs=[
                            SimpleNamespace(token_ids=range(len(completion.token_ids)))
                            for completion in output.outputs
                        ],
                    )
                    for output in outputs
                ]
                if summaries:
                    setattr(summaries[0], PHASE_METRICS_ATTRIBUTE,
                            getattr(outputs[0], PHASE_METRICS_ATTRIBUTE))
                phases.append((phase, summaries, duration))
            else:
                outputs = super(ZONcclLLM, self).generate(
                    inputs, params, use_tqdm=False, **kwargs
                )
            if len(outputs) != len(inputs):
                raise RuntimeError(f"Incomplete {phase} batch (possibly cancelled).")
            if any(list(output.prompt_token_ids) != list(prompt["prompt_token_ids"])
                   for output, prompt in zip(outputs, inputs)):
                raise ValueError(f"Misordered or changed {phase} prompt tokens.")
            return outputs

        def generate_responses():
            if ray.get_runtime_context().is_canceled():
                raise RuntimeError("Reference batch cancelled before generation.")
            prompts = [
                {"prompt_token_ids": sequence["prompt_token_ids"][:prefix]}
                for sequence, prefix in zip(sequences, prefix_lengths)
            ]
            return generate(prompts, generation_params, "generation")

        generation_outputs = []
        if generation_params is not None and generation_first:
            generation_outputs = generate_responses()
        scoring_outputs = generate(sequences, scoring_params, "logprob")
        scores = reference_logprobs_from_vllm(scoring_outputs, prefix_lengths)
        del scoring_outputs
        if generation_params is not None and not generation_first:
            generation_outputs = generate_responses()
        return ReferenceBatchResult(generation_outputs, scores, phases)

    def _run_engine(self, *, use_tqdm=True):
        """Run requests while allowing cooperative cancellation of this Ray actor task."""
        if use_tqdm:
            return super()._run_engine(use_tqdm=use_tqdm)
        outputs = []
        while self.llm_engine.has_unfinished_requests():
            if ray.get_runtime_context().is_canceled():
                request_ids = list(
                    self.llm_engine.output_processor.request_states
                )
                self.llm_engine.abort_request(request_ids)
                break
            outputs.extend(
                output
                for output in self.llm_engine.step()
                if output.finished
            )
        return sorted(outputs, key=lambda output: int(output.request_id))

    def zo_reset_prefix_cache(self) -> bool:
        """Drops every KV block before this actor's resident weights can change."""
        if not self._zo_initialized:
            raise RuntimeError("Cannot reset prefix caching before vLLM is initialized.")

        if self.llm_engine.has_unfinished_requests():
            raise RuntimeError(
                "Cannot reset the vLLM prefix cache while requests are unfinished."
            )

        super().reset_prefix_cache()
        return True

    def zo_topology(self) -> Dict[str, Any]:
        """Returns the physical Ray allocation used to group colocated engines."""
        context = ray.get_runtime_context()
        accelerator_ids = context.get_accelerator_ids()
        gpu_ids = [str(value) for value in accelerator_ids.get("GPU", [])]
        if not gpu_ids:
            gpu_ids = [
                value.strip()
                for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                if value.strip()
            ]
        if not gpu_ids:
            raise RuntimeError("Ray did not report a GPU allocation for a vLLM inference actor.")

        get_node_id = getattr(context, "get_node_id", None)
        node_id = str(get_node_id()) if callable(get_node_id) else ray.util.get_node_ip_address()
        return {"node_id": node_id, "gpu_ids": gpu_ids}

    def zo_memory_report(
        self,
        persistent_model_copies: int,
        chunk_size: int,
        chunk_buffer_count: int,
        strategy=None,
    ) -> dict:
        """Returns this engine's measured post-vLLM headroom and exact ZO requirement."""
        reports = self.collective_rpc(
            "zo_memory_report",
            args=(persistent_model_copies, chunk_size, chunk_buffer_count, strategy),
        )
        if len(reports) != 1:
            raise RuntimeError("An inference engine must own exactly one vLLM worker.")
        return reports[0]

    def zo_shutdown(self) -> bool:
        """Closes worker collectives while the actor can still coordinate all ranks."""
        if self._zo_shutdown_complete:
            return True
        if not self._zo_initialized:
            self._zo_shutdown_complete = True
            return True
        results = self.collective_rpc("shutdown_zo_worker")
        if not results or not all(results):
            raise RuntimeError("At least one vLLM worker rejected graceful shutdown.")
        self._zo_shutdown_complete = True
        return True


class InferenceEngine:
    """Owns vLLM actors placed in the GPU partitions created by EnvManager."""

    _SHUTDOWN_TIMEOUT_SECONDS = 15
    _PROMPT_LOGPROBS_CANDIDATES = 0

    def __init__(
        self,
        global_seed: int,
        model_path: str,
        placement_groups: list,
        model_revision: Optional[str] = None,
        num_rollouts: int = 1,
        temperature: float = 0.0,
        max_response_len: int = 400,
        max_model_len: int = 1424,
        max_num_seqs: Optional[int] = None,
        max_num_batched_tokens: Optional[int] = None,
        num_engines: int = 1,
        gpu_memory_utilization: float = 0.5,
        dtype: str = "float16",
        state_dtype: str = "float32",
        buffer_dtype: str = "float32",
        deterministic: bool = True,
        noise_generation: str = "device",
        profile: bool = False,
        requires_prompt_logprobs: bool = False,
        noise_dtype: str | None = None,
        anchor_model: bool = False,
    ):
        self.model_path = model_path
        self.model_revision = model_revision
        self.pgs = placement_groups
        self.num_engines = num_engines
        # Each engine owns one whole GPU, so every engine receives the same fraction.
        # It is resolved by src.pipelines.zeroth_order.runtime.capacity before Ray starts: the remaining
        # (1 - fraction) must absorb the exchange policy's persistent SIGMA/anchor
        # tensors, which are allocated after vLLM has finished profiling.
        self.vram_utilization = float(gpu_memory_utilization)
        if not 0.0 < self.vram_utilization < 1.0:
            raise ValueError("gpu_memory_utilization must lie strictly between 0 and 1.")

        self.max_response_len = max_response_len
        self.max_model_len = int(max_model_len)
        self.max_num_seqs = (
            None if max_num_seqs is None else int(max_num_seqs)
        )
        self.max_num_batched_tokens = (
            None
            if max_num_batched_tokens is None
            else int(max_num_batched_tokens)
        )
        if self.max_num_seqs is not None and self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be greater than zero.")
        if (
            self.max_num_batched_tokens is not None
            and self.max_num_batched_tokens <= 0
        ):
            raise ValueError("max_num_batched_tokens must be greater than zero.")
        if (
            self.max_num_seqs is not None
            and self.max_num_batched_tokens is not None
            and self.max_num_batched_tokens < self.max_num_seqs
        ):
            raise ValueError(
                "max_num_batched_tokens cannot be smaller than max_num_seqs."
            )
        self.global_seed = global_seed
        self.dtype = dtype
        self.state_dtype = state_dtype
        self.buffer_dtype = buffer_dtype
        self.noise_dtype = noise_dtype or buffer_dtype
        self.anchor_model = bool(anchor_model)
        self.requires_prompt_logprobs = bool(requires_prompt_logprobs)
        self.temperature = temperature
        self.num_rollouts = num_rollouts
        self.deterministic = deterministic
        self.noise_generation = str(noise_generation)
        Logger.info(
            "ZO perturbation noise source: %s.",
            self.noise_generation,
        )
        self.profile = bool(profile)
        self.engines = []
        self.engine_topology = []
        self._cleaned_up = False
        self._setup_ray_workers()
        self._generation_futures = set()

    def cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        engines = list(self.engines)
        self.engines.clear()
        self.engine_topology.clear()

        shutdown_refs = []
        for engine in engines:
            try:
                shutdown_refs.append(engine.zo_shutdown.remote())
            except Exception as exc:
                Logger.warning("Could not request graceful inference shutdown: %s", exc)
        if shutdown_refs:
            try:
                ray.get(shutdown_refs, timeout=self._SHUTDOWN_TIMEOUT_SECONDS)
            except Exception as exc:
                Logger.warning("Graceful inference shutdown did not complete: %s", exc)

        for engine in engines:
            try:
                ray.kill(engine)
            except Exception as exc:
                Logger.warning("Could not stop an inference actor: %s", exc)
        self._cleaned_up = True
        Logger.info("Inference actors stopped.")

    def cancel_pending_generations(self) -> None:
        """Request cooperative cancellation without destroying inference actors."""
        pending = tuple(getattr(self, "_generation_futures", ()))
        self._generation_futures = set()
        for future in pending:
            try:
                ray.cancel(future, force=False)
            except Exception as exc:
                Logger.warning("Could not cancel an active generation: %s", exc)

    def finish_dispatch(self, future) -> None:
        getattr(self, "_generation_futures", set()).discard(future)

    def _get_engine_kwargs(self) -> Dict[str, Any]:
        kwargs = {
            "model": self.model_path,
            "revision": getattr(self, "model_revision", None),
            "seed": self.global_seed,
            "tensor_parallel_size": 1,
            "dtype": self.dtype,
            "enable_prefix_caching": True,
            "enforce_eager": True,
            "gpu_memory_utilization": self.vram_utilization,
            "worker_extension_cls": "src.pipelines.zeroth_order.runtime.gpu_worker.WorkerExtension",
            "max_model_len": self.max_model_len,
            # vLLM V1 creates FinishedRequestStats only when log stats are enabled.
            # The actor replaces interval logging with a tiny in-memory capture.
            "disable_log_stats": not getattr(self, "profile", False),
        }
        max_num_seqs = getattr(self, "max_num_seqs", None)
        max_num_batched_tokens = getattr(self, "max_num_batched_tokens", None)
        if max_num_seqs is not None:
            kwargs["max_num_seqs"] = max_num_seqs
        if max_num_batched_tokens is not None:
            kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        return kwargs

    def _actor_runtime_environment(self) -> Dict[str, Dict[str, str]]:
        """Carries import-time engine and library-output policy into every actor."""
        env_vars = Logger.worker_environment()
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = ZO_CUDA_ALLOC_CONF
        attention_backend = os.environ.get("VLLM_ATTENTION_BACKEND")
        if attention_backend:
            env_vars["VLLM_ATTENTION_BACKEND"] = attention_backend
        return {"env_vars": env_vars}

    def _setup_ray_workers(self) -> None:
        setup_started = time.perf_counter()
        if len(self.pgs) != self.num_engines:
            raise ValueError(
                f"Expected {self.num_engines} placement groups, received {len(self.pgs)}."
            )
        strategies = [
            PlacementGroupSchedulingStrategy(
                placement_group=group,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=0,
            )
            for group in self.pgs
        ]
        engine_kwargs = self._get_engine_kwargs()
        remote_llm = ray.remote(num_cpus=0, num_gpus=1)(ZONcclLLM)
        self.engines = []
        Logger.info("Initializing %d vLLM inference actor(s).", len(strategies))
        try:
            # Reserve every actor first without touching CUDA, so their GPU assignments
            # are stable and verifiable before expensive vLLM initialization begins.
            for strategy in strategies:
                engine = remote_llm.options(
                    scheduling_strategy=strategy,
                    runtime_env=self._actor_runtime_environment(),
                ).remote(
                    self.global_seed,
                    self.deterministic,
                    self.noise_generation,
                    self.state_dtype,
                    self.buffer_dtype,
                    self.noise_dtype,
                    self.anchor_model,
                )
                self.engines.append(engine)

            self.engine_topology = ray.get([
                engine.zo_topology.remote() for engine in self.engines
            ])
            self._require_exclusive_gpus(self.engine_topology)
            # Allocations are disjoint by construction, so every colocated vLLM memory
            # profiler runs on its own device and all actors can start concurrently.
            ray.get([
                engine.zo_initialize.remote(engine_kwargs)
                for engine in self.engines
            ])
        except Exception:
            for engine in self.engines:
                try:
                    ray.kill(engine)
                except Exception:
                    pass
            self.engines.clear()
            self.engine_topology.clear()
            raise

        Logger.info(
            "(%.2fs) Initialized %d vLLM inference actor(s).",
            time.perf_counter() - setup_started,
            len(self.engines),
        )

    def reset_prefix_caches(
        self,
        engines: Optional[List[ray.actor.ActorHandle]] = None,
    ) -> None:
        """Closes a fixed-weight batch cache scope before any weight transition."""
        selected = self.engines if engines is None else list(engines)
        if not selected:
            return
        results = ray.get([
            engine.zo_reset_prefix_cache.remote()
            for engine in selected
        ])
        if len(results) != len(selected) or not all(result is True for result in results):
            raise RuntimeError("At least one vLLM actor failed to reset its prefix cache.")

    @staticmethod
    def _require_exclusive_gpus(engine_topology: List[Dict[str, Any]]) -> None:
        """Asserts that Ray gave every engine exactly one GPU that no sibling shares."""
        claimed = {}
        for engine_index, topology in enumerate(engine_topology):
            if not isinstance(topology, dict):
                raise TypeError(f"Engine {engine_index} topology must be a dictionary.")
            node_id = str(topology.get("node_id", "")).strip()
            gpu_ids = tuple(str(value).strip() for value in topology.get("gpu_ids", ()))
            if not node_id or not gpu_ids or any(not gpu_id for gpu_id in gpu_ids):
                raise ValueError(
                    f"Engine {engine_index} has incomplete Ray GPU topology data."
                )
            if len(gpu_ids) != 1:
                raise RuntimeError(
                    f"Engine {engine_index} was placed on {len(gpu_ids)} GPUs; this "
                    "program allocates exactly one GPU per inference engine."
                )
            allocation = (node_id, gpu_ids[0])
            previous = claimed.get(allocation)
            if previous is not None:
                raise RuntimeError(
                    f"Engines {previous} and {engine_index} were both placed on GPU "
                    f"{gpu_ids[0]} of node {node_id}; engines must not share a device."
                )
            claimed[allocation] = engine_index

    def dispatch(
        self,
        engine_handle: ray.actor.ActorHandle,
        generation_seed: int,
        sequences: List[Any],
        return_logprobs: bool = False,
        **kwargs,
    ) -> Tuple[ray.ObjectRef, float]:
        sampling_params = self._sampling_params(generation_seed, return_logprobs)
        generate_method = engine_handle.generate_profiled if self.profile else engine_handle.generate
        handle = generate_method.remote(
            sequences,
            sampling_params,
            use_tqdm=False,
            **kwargs,
        )
        return self._track_dispatch(handle)

    def _sampling_params(self, generation_seed: int, return_logprobs: bool = False):
        return SamplingParams(
            n=1 if return_logprobs else self.num_rollouts,
            temperature=0.0 if return_logprobs else self.temperature,
            seed=int(generation_seed),
            max_tokens=1 if return_logprobs else self.max_response_len,
            detokenize=not return_logprobs,
            # stop=None if return_logprobs else ["\n\n"], #some models start with empty lines
            # vLLM 0.11 separately gathers the observed token even with top-k=0.
            prompt_logprobs=(
                self._PROMPT_LOGPROBS_CANDIDATES if return_logprobs else None
            ),
        )

    def dispatch_reference_batch(
        self, engine_handle, generation_seed, sequences, prefix_lengths,
        requires_generation=True,
    ):
        kwargs = {}
        if hasattr(self, "lora_request"):
            kwargs["lora_request"] = self.lora_request
        handle = engine_handle.score_reference_batch.remote(
            sequences,
            prefix_lengths,
            self._sampling_params(generation_seed, True),
            self._sampling_params(generation_seed) if requires_generation else None,
            profile=self.profile,
            generation_first=requires_generation and self.temperature > 0,
            **kwargs,
        )
        return self._track_dispatch(handle)

    def _track_dispatch(self, handle):
        if not hasattr(self, "_generation_futures"):
            self._generation_futures = set()
        self._generation_futures.add(handle)
        return handle, time.time()

    def unpack_generation_result(self, result: Any) -> Tuple[list, Optional[float]]:
        if not self.profile:
            return result, None
        outputs, actor_duration_s = result
        return outputs, float(actor_duration_s)


class LoRaInferenceEngine(InferenceEngine):
    """Inference engine with one materialized vLLM LoRA adapter per actor."""

    def __init__(
        self,
        global_seed: int,
        model_path: str,
        placement_groups: list,
        lora_request: LoRARequest,
        lora_rank: int,
        model_revision: Optional[str] = None,
        num_rollouts: int = 1,
        temperature: float = 0.0,
        max_response_len: int = 400,
        max_model_len: int = 1424,
        max_num_seqs: Optional[int] = None,
        max_num_batched_tokens: Optional[int] = None,
        num_engines: int = 1,
        gpu_memory_utilization: float = 0.5,
        dtype: str = "float16",
        state_dtype: str = "float32",
        buffer_dtype: str = "float32",
        deterministic: bool = True,
        noise_generation: str = "device",
        profile: bool = False,
        requires_prompt_logprobs: bool = False,
        noise_dtype: str | None = None,
        anchor_model: bool = False,
    ):
        self.lora_rank = lora_rank
        self.lora_request = lora_request
        super().__init__(
            global_seed=global_seed,
            model_path=model_path,
            model_revision=model_revision,
            placement_groups=placement_groups,
            num_rollouts=num_rollouts,
            temperature=temperature,
            max_response_len=max_response_len,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            num_engines=num_engines,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            state_dtype=state_dtype,
            buffer_dtype=buffer_dtype,
            noise_dtype=noise_dtype,
            anchor_model=anchor_model,
            deterministic=deterministic,
            noise_generation=noise_generation,
            profile=profile,
            requires_prompt_logprobs=requires_prompt_logprobs,
        )

    def _get_engine_kwargs(self) -> Dict[str, Any]:
        kwargs = super()._get_engine_kwargs()
        kwargs.update({
            "enable_lora": True,
            "max_loras": 1,
            "max_lora_rank": self.lora_rank,
            "worker_extension_cls": "src.pipelines.zeroth_order.runtime.gpu_worker.LoRaWorkerExtension",
        })
        return kwargs

    def _setup_ray_workers(self) -> None:
        super()._setup_ray_workers()
        Logger.info("Materializing LoRA tensors on inference workers.")
        dummy_sampling = SamplingParams(temperature=0.0, max_tokens=1)
        calls = [
            engine.generate.remote(
                ["test"],
                dummy_sampling,
                lora_request=self.lora_request,
                use_tqdm=False,
            )
            for engine in self.engines
        ]
        ray.get(calls)
        # The materialization request used the unperturbed adapter. It must not leave
        # reusable KV blocks behind for the first population member.
        self.reset_prefix_caches()
        Logger.info("LoRA tensors materialized.")

    def dispatch(
        self,
        engine_handle: ray.actor.ActorHandle,
        generation_seed: int,
        sequences: List[str],
        return_logprobs: bool = False,
        **kwargs,
    ) -> Tuple[ray.ObjectRef, float]:
        kwargs["lora_request"] = self.lora_request
        return super().dispatch(
            engine_handle,
            generation_seed,
            sequences,
            return_logprobs=return_logprobs,
            **kwargs,
        )
