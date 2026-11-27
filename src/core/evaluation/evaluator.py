import concurrent.futures
import copy
import math
import multiprocessing
import pickle
import threading
import time
from functools import partial
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from src.core.catalog import register_evaluator, register_reward
from src.core.evaluation.contracts import InvalidEvaluatorOutput, extract_score
from src.core.evaluation.compose import combine_scores


_EVALUATOR_WORKER_READY = ("evaluator_worker", "ready")
_EVALUATOR_WORKER_STARTUP_TIMEOUT_SECONDS = 60.0
DISABLED_EVALUATORS_RUNTIME_FEATURE = "_disabled_evaluators"


class RewardStatus(str, Enum):
    OK = "ok"
    INVALID_ANSWER = "invalid_answer"
    TIMEOUT = "timeout"
    PLUGIN_ERROR = "plugin_error"
    WORKER_CRASH = "worker_crash"


@dataclass(frozen=True)
class RewardResult:
    """Optimizer-neutral result returned by every evaluator implementation."""

    reward: float
    components: Dict[str, float]
    status: RewardStatus = RewardStatus.OK
    diagnostics: Tuple[str, ...] = ()
    timed_out_components: Tuple[str, ...] = ()

    @classmethod
    def failed(
        cls,
        name: str,
        status: RewardStatus,
        diagnostic: str,
    ) -> "RewardResult":
        timed_out = (name,) if status is RewardStatus.TIMEOUT else ()
        return cls(
            reward=0.0,
            components={name: 0.0},
            status=status,
            diagnostics=(diagnostic,),
            timed_out_components=timed_out,
        )


def _validate_reward_result(value: Any, fallback_name: str) -> RewardResult:
    """Reject plugin outputs that do not implement the result contract."""
    if isinstance(value, RewardResult):
        return value
    return RewardResult.failed(
        fallback_name,
        RewardStatus.PLUGIN_ERROR,
        "Evaluator must return RewardResult, received "
        f"{type(value).__name__}.",
    )


def resolve_reward_result(
    evaluator: "Evaluator",
    future: Any,
    *,
    sample_index: int,
) -> RewardResult:
    """Resolve one evaluator handle into a typed result without stopping the run."""
    try:
        raw_result = future.result(timeout=evaluator.timeout)
    except concurrent.futures.TimeoutError:
        future.cancel()
        return RewardResult.failed(
            evaluator.get_name(),
            RewardStatus.TIMEOUT,
            f"Evaluator exceeded {evaluator.timeout:g} seconds.",
        )
    except Exception as exc:
        future.cancel()
        return RewardResult.failed(
            evaluator.get_name(),
            RewardStatus.WORKER_CRASH,
            f"Evaluator handle failed for sample {sample_index}: {exc!r}",
        )

    result = _validate_reward_result(raw_result, evaluator.get_name())
    try:
        finite = math.isfinite(float(result.reward)) and all(
            math.isfinite(float(value)) for value in result.components.values()
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return RewardResult.failed(
            evaluator.get_name(),
            RewardStatus.PLUGIN_ERROR,
            f"Evaluator produced invalid result data: {exc!r}",
        )
    if not finite:
        return RewardResult.failed(
            evaluator.get_name(),
            RewardStatus.PLUGIN_ERROR,
            f"Evaluator {evaluator.get_name()} produced non-finite result data.",
        )
    return result


def _compute_isolated_reward(
    func: Callable[[str, dict], float],
    name: str,
    output: str,
    target: dict,
) -> RewardResult:
    """Run one plugin and preserve the evaluator failure boundary.

    ``InvalidEvaluatorOutput`` describes malformed model output. Every other evaluator
    exception is returned as ``PLUGIN_ERROR`` with zero reward and diagnostics, allowing
    collection to continue. Interpreter control-flow exceptions are never converted.
    """
    try:
        raw_reward = func(solution_str=output, ground_truth=target)
    except InvalidEvaluatorOutput as exc:
        # The deliberate signal: worth its plain message rather than a repr.
        return RewardResult.failed(
            name,
            RewardStatus.INVALID_ANSWER,
            str(exc),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    #TODO: now the evalutors do not raise a custom exceptions, so we  consider tham as format error
    except BaseException as exc:
        return RewardResult.failed(
            name,
            RewardStatus.PLUGIN_ERROR,
            repr(exc),
        )

    try:
        reward = extract_score(raw_reward)
    except (TypeError, ValueError):
        return RewardResult.failed(
            name,
            RewardStatus.PLUGIN_ERROR,
            f"Evaluator {name} returned {raw_reward!r}, which is not a reward.",
        )
    if not math.isfinite(reward):
        return RewardResult.failed(
            name,
            RewardStatus.PLUGIN_ERROR,
            f"Evaluator {name} returned non-finite reward {reward!r}.",
        )
    return RewardResult(reward=reward, components={name: reward})


def _isolated_evaluation_worker(connection) -> None:
    """Executes arbitrary textual evaluator jobs inside one reusable child process."""
    try:
        connection.send(_EVALUATOR_WORKER_READY)
        while True:
            try:
                job = connection.recv()
            except EOFError:
                return
            if job is None:
                return
            func, name, output, target = job
            connection.send(_compute_isolated_reward(func, name, output, target))
    finally:
        connection.close()


class _EvaluatorSerializationError(RuntimeError):
    pass


class _SandboxWorker:
    """One generic spawned worker process with at most one active reward."""

    def __init__(self, mp_context):
        self._lock = threading.Lock()
        self._connection, child_connection = mp_context.Pipe(duplex=True)
        self._process = mp_context.Process(
            target=_isolated_evaluation_worker,
            args=(child_connection,),
        )
        self._process.start()
        child_connection.close()
        self._closed = False
        try:
            self._wait_until_ready()
        except BaseException:
            self.terminate()
            raise

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + _EVALUATOR_WORKER_STARTUP_TIMEOUT_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    "Evaluator worker did not become ready within "
                    f"{_EVALUATOR_WORKER_STARTUP_TIMEOUT_SECONDS:g} seconds."
                )
            if self._connection.poll(min(0.05, remaining)):
                try:
                    message = self._connection.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(
                        "Evaluator worker exited before reporting readiness "
                        f"(exit code {self.exitcode})."
                    ) from exc
                if message != _EVALUATOR_WORKER_READY:
                    raise RuntimeError(
                        f"Evaluator worker sent an invalid readiness message: {message!r}."
                    )
                return
            if not self.is_alive():
                raise RuntimeError(
                    "Evaluator worker exited before reporting readiness "
                    f"(exit code {self.exitcode})."
                )

    @property
    def exitcode(self):
        self._process.join(timeout=0.5)
        return self._process.exitcode

    def is_alive(self) -> bool:
        try:
            return not self._closed and self._process.is_alive()
        except ValueError:
            return False

    def evaluate(
        self,
        func: Callable[[str, dict], float],
        name: str,
        output: str,
        target: dict,
        task,
    ) -> RewardResult:
        try:
            self._connection.send((func, name, output, target))
        except (AttributeError, TypeError, pickle.PicklingError) as exc:
            raise _EvaluatorSerializationError(
                f"Evaluator {name} is not spawn-picklable: {exc}."
            ) from exc
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise RuntimeError(
                f"Evaluator worker exited before accepting a job (exit code {self.exitcode})."
            ) from exc

        while not self._connection.poll(0.05):
            if task.cancelled:
                raise concurrent.futures.CancelledError()
            if not self.is_alive():
                raise RuntimeError(
                    f"Evaluator worker exited without a result (exit code {self.exitcode})."
                )
        try:
            return self._connection.recv()
        except (EOFError, OSError) as exc:
            if task.cancelled:
                raise concurrent.futures.CancelledError() from exc
            raise RuntimeError(
                f"Evaluator worker exited without a result (exit code {self.exitcode})."
            ) from exc

    def terminate(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            process = self._process
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=1.0)
        self._connection.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            process = self._process
            try:
                self._connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        process.join(timeout=1.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        self._connection.close()


class _SandboxTask:
    """Binds one reward to one killable worker and records execution start."""

    def __init__(
        self,
        sandbox,
        evaluator_name: str,
        func: Callable[[str, dict], float],
        output: str,
        target: dict,
    ):
        self._sandbox = sandbox
        self._evaluator_name = evaluator_name
        self._func = func
        self._output = output
        self._target = target
        self._lock = threading.Lock()
        self._cancelled = False
        self._worker = None
        self.started = threading.Event()
        self.started_at = None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def run(self) -> RewardResult:
        with self._lock:
            if self._cancelled:
                raise concurrent.futures.CancelledError()
        try:
            worker = self._sandbox._worker_for_current_thread()
        except Exception as exc:
            return RewardResult.failed(
                self._evaluator_name,
                RewardStatus.WORKER_CRASH,
                f"Could not start evaluator worker: {exc!r}",
            )

        with self._lock:
            if self._cancelled:
                raise concurrent.futures.CancelledError()
            self._worker = worker
            self.started_at = time.monotonic()
            self.started.set()

        try:
            return worker.evaluate(
                self._func,
                self._evaluator_name,
                self._output,
                self._target,
                self,
            )
        except _EvaluatorSerializationError as exc:
            return RewardResult.failed(
                self._evaluator_name,
                RewardStatus.PLUGIN_ERROR,
                str(exc),
            )
        except concurrent.futures.CancelledError:
            raise
        except Exception as exc:
            self._sandbox._retire_worker(worker)
            return RewardResult.failed(
                self._evaluator_name,
                RewardStatus.WORKER_CRASH,
                repr(exc),
            )

    def cancel(self) -> bool:
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            worker = self._worker
        if worker is not None:
            worker.terminate()
        return True


class EvaluationHandle:
    """Future-like handle whose timeout starts when sandbox execution starts."""

    def __init__(self, future, task: _SandboxTask):
        self._future = future
        self._task = task

    def result(self, timeout=None):
        while not self._task.started.wait(timeout=0.01):
            if self._future.done():
                return self._future.result()
        remaining = timeout
        if timeout is not None and self._task.started_at is not None:
            remaining = max(0.0, timeout - (time.monotonic() - self._task.started_at))
            if remaining == 0.0 and not self._future.done():
                raise concurrent.futures.TimeoutError()
        return self._future.result(timeout=remaining)

    def cancel(self) -> bool:
        task_cancelled = self._task.cancel()
        future_cancelled = self._future.cancel()
        return task_cancelled or future_cancelled

    def done(self) -> bool:
        return self._future.done()


class EvaluatorSandbox:
    """Run-scoped, optimizer-neutral supervisor for arbitrary reward plugins."""

    def __init__(self, max_processes: int = 16):
        if isinstance(max_processes, bool) or int(max_processes) <= 0:
            raise ValueError("max_processes must be a positive integer.")
        self.max_processes = int(max_processes)
        self._mp_context = multiprocessing.get_context("spawn")
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_processes,
            thread_name_prefix="evaluator-sandbox",
        )
        self._thread_state = threading.local()
        self._workers = set()
        self._workers_lock = threading.Lock()
        self._tasks = set()
        self._tasks_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._closed = False
        self._preloaded = False

    @property
    def start_method(self) -> str:
        return self._mp_context.get_start_method()

    @property
    def worker_count(self) -> int:
        with self._workers_lock:
            return len(self._workers)

    def start(self) -> None:
        """Validates lifecycle without eagerly starting child interpreters."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Evaluator sandbox is closed.")

    def preload(self) -> int:
        """Start one reusable child process for every executor thread.

        The barrier keeps each preload task resident on its executor thread until all
        threads have created their thread-local worker. This prevents the executor from
        satisfying several fast preload tasks on only one thread.
        """
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Evaluator sandbox is closed.")
            with self._workers_lock:
                pool_is_ready = (
                    len(self._workers) == self.max_processes
                    and all(worker.is_alive() for worker in self._workers)
                )
            if self._preloaded and pool_is_ready:
                return self.worker_count

            barrier = threading.Barrier(self.max_processes + 1)

            def preload_current_thread() -> None:
                try:
                    self._worker_for_current_thread()
                    barrier.wait()
                except BaseException:
                    barrier.abort()
                    raise

            futures = []
            try:
                for _ in range(self.max_processes):
                    futures.append(
                        self._executor.submit(preload_current_thread)
                    )
            except BaseException:
                barrier.abort()
                for future in futures:
                    future.cancel()
                raise
            try:
                barrier.wait(
                    timeout=_EVALUATOR_WORKER_STARTUP_TIMEOUT_SECONDS + 5.0
                )
            except threading.BrokenBarrierError as exc:
                failures = []
                for future in futures:
                    try:
                        future.result()
                    except BaseException as failure:
                        if not isinstance(failure, threading.BrokenBarrierError):
                            failures.append(failure)
                cause = failures[0] if failures else exc
                raise RuntimeError(
                    "Evaluator worker pool could not be preloaded."
                ) from cause

            for future in futures:
                future.result()
            self._preloaded = True
            return self.worker_count

    def submit(
        self,
        evaluator_name: str,
        func: Callable[[str, dict], float],
        output: str,
        target: dict,
    ) -> EvaluationHandle:
        self.start()
        task = _SandboxTask(
            self,
            evaluator_name=evaluator_name,
            func=func,
            output=output,
            target=target,
        )
        with self._tasks_lock:
            self._tasks.add(task)
        raw_future = self._executor.submit(task.run)
        raw_future.add_done_callback(lambda _, owned=task: self._discard_task(owned))
        return EvaluationHandle(raw_future, task)

    def _worker_for_current_thread(self) -> _SandboxWorker:
        worker = getattr(self._thread_state, "worker", None)
        if worker is not None and worker.is_alive():
            return worker
        if worker is not None:
            with self._workers_lock:
                self._workers.discard(worker)
            worker.terminate()
        worker = _SandboxWorker(self._mp_context)
        self._thread_state.worker = worker
        with self._workers_lock:
            self._workers.add(worker)
        return worker

    def _retire_worker(self, worker: _SandboxWorker) -> None:
        if getattr(self._thread_state, "worker", None) is worker:
            self._thread_state.worker = None
        with self._workers_lock:
            self._workers.discard(worker)
        worker.terminate()

    def _discard_task(self, task: _SandboxTask) -> None:
        with self._tasks_lock:
            self._tasks.discard(task)

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
        with self._tasks_lock:
            tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._workers_lock:
            workers = list(self._workers)
            self._workers.clear()
        for worker in workers:
            worker.close()


class Evaluator(ABC):
    """Optimizer-neutral contract for asynchronous scoring and aggregation."""

    requires_generation = True
    evaluator_name: str
    required_runtime_features = set()
    uses_sandbox = False

    def __init__(
        self,
        verbose: bool = False,
        timeout_seconds: float = 10,
        max_workers: int = 16,
        sandbox: EvaluatorSandbox | None = None,
        *,
        owns_sandbox: bool = False,
    ):
        self.verbose = verbose
        self.timeout = float(timeout_seconds)
        self.max_workers = int(max_workers)
        self._sandbox = sandbox
        self._owns_sandbox = bool(owns_sandbox)

    def get_name(self) -> str:
        return getattr(self, "evaluator_name", self.__class__.__name__)

    def for_optimization(self) -> "Evaluator":
        """Borrow a scorer view without evaluation-only diagnostics."""
        return self

    def _take_sandbox_ownership(self, sandbox: EvaluatorSandbox) -> None:
        if self._sandbox not in (None, sandbox):
            raise RuntimeError("Evaluator already belongs to a different sandbox.")
        self._sandbox = sandbox
        self._owns_sandbox = True

    @abstractmethod
    def evaluate_async(
        self,
        grouped_outputs: List[List[str]],
        targets: List[Dict[str, Any]],
        indices: List[int],
        **kwargs,
    ) -> Dict:
        pass

    def aggregate_minibatch_futures(
        self,
        minibatch_handles: List[Dict],
        model_seed: int,
        iteration_seed: int,
    ) -> Dict[str, Any]:
        return _aggregate_futures(
            self,
            minibatch_handles,
            model_seed=model_seed,
            iteration_seed=iteration_seed,
        )

    def start(self) -> None:
        if self._sandbox is not None:
            self._sandbox.start()

    def preload(self) -> int:
        """Prepare reusable reward workers without evaluating any model output."""
        self.start()
        if not self.uses_sandbox or self._sandbox is None:
            return 0
        return self._sandbox.preload()

    def close(self) -> None:
        if self._owns_sandbox and self._sandbox is not None:
            self._sandbox.close()
            self._owns_sandbox = False


#: Statuses whose zero reward is the evaluation machinery's fault rather than the model's.
#: Their count is reported separately from the total failure count, so an invalid model
#: answer is never confused with a broken reward or a dead sandbox worker.
INFRASTRUCTURE_FAILURE_STATUSES = frozenset({
    RewardStatus.TIMEOUT,
    RewardStatus.PLUGIN_ERROR,
    RewardStatus.WORKER_CRASH,
})


def _aggregate_futures(
    evaluator: Evaluator,
    minibatch_handles: List[Dict],
    model_seed: int,
    iteration_seed: int,
) -> Dict[str, Any]:
    total_reward = 0.0
    total_length = 0.0
    total_rollouts = 0
    evaluation_failures = 0
    evaluation_errors = 0
    component_stats: Dict[str, Dict[str, float]] = {}
    status_counts = {status.value: 0 for status in RewardStatus}
    prompts_data: Dict[int, Dict[str, Any]] = {}

    for futures_map in minibatch_handles:
        for future, metadata in futures_map.items():
            sample_idx = metadata["sample_idx"]
            target = metadata["target"]
            response = metadata["response"]
            prompts_data.setdefault(sample_idx, {
                "prompt": metadata.get("prompt"),
                "target": target,
                "rollouts": [],
            })
            total_rollouts += 1
            length = len(str(response))
            total_length += length

            result = resolve_reward_result(
                evaluator,
                future,
                sample_index=sample_idx,
            )

            reward = float(result.reward)
            components = {
                str(name): float(value)
                for name, value in result.components.items()
            }

            status_counts[result.status.value] += 1
            failed = result.status is not RewardStatus.OK
            if failed:
                evaluation_failures += 1
                if result.status in INFRASTRUCTURE_FAILURE_STATUSES:
                    evaluation_errors += 1
                reward = 0.0
            total_reward += reward

            for component_name, component_reward in components.items():
                stats = component_stats.setdefault(
                    component_name,
                    {"sum_reward": 0.0, "timeouts": 0.0, "count": 0.0},
                )
                stats["sum_reward"] += float(component_reward)
                stats["count"] += 1
            for component_name in result.timed_out_components:
                stats = component_stats.setdefault(
                    component_name,
                    {"sum_reward": 0.0, "timeouts": 0.0, "count": 0.0},
                )
                stats["timeouts"] += 1
                if component_name not in components:
                    stats["count"] += 1

            rollout_payload = {
                "reward": reward,
                "length": length,
                "components": components,
                "status": result.status.value,
                "timed_out_components": list(result.timed_out_components),
                "evaluation_failed": failed,
            }
            if result.diagnostics:
                rollout_payload["evaluation_diagnostics"] = list(result.diagnostics)
            if evaluator.verbose:
                rollout_payload["text"] = response
            prompts_data[sample_idx]["rollouts"].append(rollout_payload)

    components_telemetry = {}
    for component_name, stats in component_stats.items():
        count = stats["count"]
        components_telemetry[component_name] = {
            "avg_reward": stats["sum_reward"] / count if count else 0.0,
            "timeout_rate": stats["timeouts"] / count if count else 0.0,
            "rollout_count": int(count),
        }

    timeout_count = status_counts[RewardStatus.TIMEOUT.value]
    output = {
        "avg_reward": total_reward / total_rollouts if total_rollouts else 0.0,
        "avg_length": total_length / total_rollouts if total_rollouts else 0.0,
        "global_timeout_rate": timeout_count / total_rollouts if total_rollouts else 0.0,
        "iteration_seed": int(iteration_seed),
        "model_seed": int(model_seed),
        "components_telemetry": components_telemetry,
        "evaluation_error_count": evaluation_errors,
        "evaluation_failure_count": evaluation_failures,
        "evaluation_rollout_count": total_rollouts,
        "evaluation_status_counts": status_counts,
        # Optimizers such as HELENE need E[g_b^2], which cannot be recovered
        # from an aggregate reward. Preserve sample identities without requiring
        # verbose text/rollout telemetry.
        "sample_rewards": [
            {"sample_idx": int(sample_idx),
             "reward": math.fsum(r["reward"] for r in data["rollouts"]) / len(data["rollouts"])}
            for sample_idx, data in sorted(prompts_data.items())
        ],
    }
    if evaluator.verbose:
        rollout_data = []
        for sample_idx, prompt_data in prompts_data.items():
            rewards = [rollout["reward"] for rollout in prompt_data["rollouts"]]
            component_sums: Dict[str, float] = {}
            component_counts: Dict[str, int] = {}
            for rollout in prompt_data["rollouts"]:
                for component_name, value in rollout["components"].items():
                    component_sums[component_name] = component_sums.get(component_name, 0.0) + value
                    component_counts[component_name] = component_counts.get(component_name, 0) + 1
            mean_components = {
                name: component_sums[name] / component_counts[name]
                for name in component_sums
            }
            rollout_data.append({
                "sample_idx": sample_idx,
                "prompt": prompt_data.get("prompt"),
                "target": prompt_data["target"],
                "mean_prompt_reward": float(np.mean(rewards)) if rewards else 0.0,
                "mean_components": mean_components,
                "rollouts": prompt_data["rollouts"],
            })
        output["rollout_data"] = rollout_data
    return output


class TextualEvaluator(Evaluator):
    """Submits pure textual rewards to a shared killable sandbox."""

    uses_sandbox = True

    def __init__(
        self,
        verbose: bool = False,
        timeout_seconds: float = 10,
        max_workers: int = 16,
        sandbox: EvaluatorSandbox | None = None,
    ):
        owns_sandbox = sandbox is None
        resolved_sandbox = sandbox or EvaluatorSandbox(max_processes=max_workers)
        super().__init__(
            verbose=verbose,
            timeout_seconds=timeout_seconds,
            max_workers=max_workers,
            sandbox=resolved_sandbox,
            owns_sandbox=owns_sandbox,
        )

    @property
    def sandbox(self) -> EvaluatorSandbox:
        return self._sandbox

    def evaluate_async(
        self,
        grouped_outputs: List[List[str]],
        targets: List[Dict[str, Any]],
        indices: List[int],
        **kwargs,
    ) -> Dict:
        self.start()
        prompts = kwargs.get("prompts") or [None] * len(indices)
        futures_map = {}
        extra_infos = kwargs.get("extra_infos") or [None] * len(indices)
        for responses, target, sample_idx, prompt, extra_info in zip(
            grouped_outputs,
            targets,
            indices,
            prompts,
            extra_infos,
        ):
            for rollout_idx, response in enumerate(responses):
                future = self._sandbox.submit(
                    self.evaluator_name,
                    partial(
                        self.compute_score,
                        data_source=kwargs.get("data_source", ""),
                        extra_info=extra_info,
                    ),
                    response,
                    target,
                )
                futures_map[future] = {
                    "sample_idx": sample_idx,
                    "rollout_idx": rollout_idx,
                    "target": target,
                    "response": response,
                    "prompt": prompt,
                }
        return futures_map

    @staticmethod
    @abstractmethod
    def compute_score(
        data_source: str,
        solution_str: str,
        ground_truth: Dict[str, Any],
        extra_info: Dict[str, Any] | None = None,
    ) -> float:
        pass


@register_reward("exact_match")
def exact_match(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    output_val = str(solution_str).strip().casefold()
    accepted_responses = {
        str(value).strip().casefold()
        for value in ground_truth["accepted_responses"]
    }
    if output_val not in accepted_responses:
        raise InvalidEvaluatorOutput(
            f'Output "{solution_str!r}" is not one of the accepted labels.'
        )
    target_val = str(ground_truth["reference_text"]).strip().casefold()
    return float(output_val == target_val)


_STATUS_PRIORITY = {
    RewardStatus.OK: 0,
    RewardStatus.INVALID_ANSWER: 1,
    RewardStatus.TIMEOUT: 2,
    RewardStatus.WORKER_CRASH: 3,
    RewardStatus.PLUGIN_ERROR: 4,
}


class CompositeFuture:
    """Combines aligned leaf handles into one typed weighted result."""

    def __init__(self, entries: List[Tuple[str, Any, float]]):
        self.entries = entries

    def result(self, timeout=None) -> RewardResult:
        total_reward = 0.0
        components = {}
        timed_out = []
        diagnostics = []
        overall_status = RewardStatus.OK
        for name, future, weight in self.entries:
            try:
                # Each leaf handle measures from actual sandbox execution start, so
                # time spent queued behind the shared global process budget is excluded.
                raw_result = future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                future.cancel()
                result = RewardResult.failed(
                    name,
                    RewardStatus.TIMEOUT,
                    f"Evaluator component {name} timed out.",
                )
            except Exception as exc:
                result = RewardResult.failed(
                    name,
                    RewardStatus.WORKER_CRASH,
                    repr(exc),
                )
            else:
                result = _validate_reward_result(raw_result, name)

            component_score = (
                float(result.reward)
                if result.status is RewardStatus.OK
                else 0.0
            )
            components[name] = component_score

            timed_out.extend(result.timed_out_components)
            diagnostics.extend(f"{name}: {item}" for item in result.diagnostics)
            # Zero-weight components still run and expose diagnostics, but cannot
            # invalidate the objective supplied by positively weighted components.
            if weight > 0 and _STATUS_PRIORITY[result.status] > _STATUS_PRIORITY[overall_status]:
                overall_status = result.status

        total_reward = combine_scores(
            [(name, weight) for name, _, weight in self.entries], components
        )["score"]
        return RewardResult(
            reward=total_reward if overall_status is RewardStatus.OK else 0.0,
            components=components,
            status=overall_status,
            diagnostics=tuple(diagnostics),
            timed_out_components=tuple(timed_out),
        )

    def cancel(self) -> bool:
        cancelled = [future.cancel() for _, future, _ in self.entries]
        return any(cancelled)


class CompositeEvaluator(Evaluator):
    """Combines aligned evaluator results while sharing one sandbox budget."""

    def __init__(
        self,
        sub_evaluators: List[Tuple[str, Evaluator, float]],
        verbose: bool = False,
        timeout_seconds: float = 10,
        max_workers: int = 16,
        sandbox: EvaluatorSandbox | None = None,
        *,
        owns_sandbox: bool = False,
    ):
        super().__init__(
            verbose=verbose,
            timeout_seconds=timeout_seconds,
            max_workers=max_workers,
            sandbox=sandbox,
            owns_sandbox=owns_sandbox,
        )
        self.sub_evaluators = sub_evaluators
        # Zero-weight components still produce diagnostics and must retain their
        # runtime requirements.
        self.requires_generation = any(
            getattr(evaluator, "requires_generation", True)
            for _, evaluator, _ in sub_evaluators
        )
        if sub_evaluators:
            workers_per_evaluator, remainder = divmod(
                self.max_workers,
                len(sub_evaluators),
            )
            for evaluator_index, (_, evaluator, _) in enumerate(sub_evaluators):
                evaluator.max_workers = workers_per_evaluator + int(
                    evaluator_index < remainder
                )
        self.required_runtime_features = set()
        self.uses_sandbox = False
        for _, evaluator, _ in sub_evaluators:
            self.required_runtime_features.update(evaluator.required_runtime_features)
            self.uses_sandbox = self.uses_sandbox or evaluator.uses_sandbox

    def for_optimization(self) -> Evaluator:
        # Reuse existing leaves and their sandbox without reassigning worker budgets
        # or changing the full tree used by scheduled evaluations.
        view = copy.copy(self)
        view._owns_sandbox = False
        view._borrowed = True
        view.sub_evaluators = [
            (name, evaluator.for_optimization(), weight)
            for name, evaluator, weight in self.sub_evaluators
            if weight != -1
        ]
        view.required_runtime_features = set().union(*(
            evaluator.required_runtime_features
            for _, evaluator, _ in view.sub_evaluators
        ))
        view.requires_generation = any(
            evaluator.requires_generation for _, evaluator, _ in view.sub_evaluators
        )
        view.uses_sandbox = any(
            evaluator.uses_sandbox for _, evaluator, _ in view.sub_evaluators
        )
        return view

    def get_name(self) -> str:
        explicit_name = getattr(self, "evaluator_name", None)
        if explicit_name:
            return explicit_name
        parts = [f"{name}*{weight:g}" for name, _, weight in self.sub_evaluators]
        return "composite(" + " + ".join(parts) + ")"

    def start(self) -> None:
        super().start()
        for _, evaluator, _ in self.sub_evaluators:
            evaluator.start()

    def evaluate_async(
        self,
        grouped_outputs: List[List[str]],
        targets: List[Dict[str, Any]],
        indices: List[int],
        **kwargs,
    ) -> Dict:
        self.start()
        aligned: Dict[Tuple[int, int], List[Tuple[str, Any, float, dict]]] = {}
        disabled = set(kwargs.get(DISABLED_EVALUATORS_RUNTIME_FEATURE, ()))
        prompts = kwargs.get("prompts") or [None] * len(indices)
        for name, evaluator, weight in self.sub_evaluators:
            if name in disabled:
                leaf_map = {}
                for responses, target, sample_idx, prompt in zip(
                    grouped_outputs,
                    targets,
                    indices,
                    prompts,
                ):
                    for rollout_idx, response in enumerate(responses):
                        future = concurrent.futures.Future()
                        future.set_result(RewardResult(
                            reward=0.0,
                            components={name: 0.0},
                        ))
                        leaf_map[future] = {
                            "sample_idx": sample_idx,
                            "rollout_idx": rollout_idx,
                            "target": target,
                            "response": response,
                            "prompt": prompt,
                        }
            else:
                leaf_map = evaluator.evaluate_async(
                    grouped_outputs,
                    targets,
                    indices,
                    **kwargs,
                )
            for future, metadata in leaf_map.items():
                key = (metadata["sample_idx"], metadata["rollout_idx"])
                aligned.setdefault(key, []).append((name, future, weight, metadata))

        expected_components = len(self.sub_evaluators)
        futures_map = {}
        for key, entries in aligned.items():
            if len(entries) != expected_components:
                raise RuntimeError(f"Composite evaluators produced unaligned result {key}.")
            metadata = entries[0][3]
            combined = CompositeFuture([
                (name, future, weight)
                for name, future, weight, _ in entries
            ])
            futures_map[combined] = metadata
        return futures_map

    def close(self) -> None:
        if getattr(self, "_borrowed", False):
            return
        try:
            for _, evaluator, _ in self.sub_evaluators:
                evaluator.close()
        finally:
            super().close()


@register_evaluator("log_prob")
class LogProbEvaluator(Evaluator):
    """Scores the reference continuation, not the generated response.

    The runtime feature is engine-neutral on purpose: it is one already-sliced list of
    per-token log-probabilities per prompt. A vLLM pipeline extracts them from prompt
    logprobs, an in-process pipeline reads them off its own logits, and neither shape
    leaks into this evaluator.

    Because the score depends only on the reference, every rollout of one prompt receives
    the same reward. That makes it a diagnostic, not a training signal, for any optimizer
    that compares rollouts of the same prompt.
    """

    required_runtime_features = {"reference_logprobs"}
    requires_generation = False

    def evaluate_async(
        self,
        grouped_outputs: List[List[str]],
        targets: List[Dict[str, Any]],
        indices: List[int],
        **kwargs,
    ) -> Dict:
        reference_logprobs = kwargs.get("reference_logprobs")
        if reference_logprobs is None:
            raise ValueError(
                "log_prob requires the reference_logprobs runtime feature; the pipeline "
                "must score the reference continuation before calling the evaluator."
            )
        if len(reference_logprobs) != len(grouped_outputs):
            raise ValueError("Log-probability features are not aligned with generated prompts.")

        prompts = kwargs.get("prompts") or [None] * len(indices)
        futures_map = {}
        for prompt_idx, (responses, target, sample_idx, prompt) in enumerate(zip(
            grouped_outputs,
            targets,
            indices,
            prompts,
        )):
            reward = self._mean_token_logprob(reference_logprobs[prompt_idx])
            for rollout_idx, response in enumerate(responses):
                future = concurrent.futures.Future()
                future.set_result(RewardResult(
                    reward=reward,
                    components={self.evaluator_name: reward},
                ))
                futures_map[future] = {
                    "sample_idx": sample_idx,
                    "rollout_idx": rollout_idx,
                    "target": target,
                    "response": response,
                    "prompt": prompt,
                }
        return futures_map

    @staticmethod
    def _mean_token_logprob(token_logprobs: Any) -> float:
        """Averages one prompt's reference-token log-probabilities."""
        values = [float(value) for value in token_logprobs if value is not None]
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError("log_prob requires nonempty, finite reference-token scores.")
        return sum(values) / len(values) 


class PluginEvaluator(TextualEvaluator):
    """Generic native sandbox wrapper around one shared reward plugin."""
    def __init__(self, plugin, **kwargs):
        if plugin.execution == 'external':
            raise ValueError(f'Reward {plugin.name!r} requires an external backend.')
        self.evaluator_name = plugin.name
        self.compute_score = plugin.fn
        super().__init__(**kwargs)

    def compute_score(self, data_source, solution_str, ground_truth, extra_info=None):
        raise AssertionError('The plugin callable is bound during construction.')
