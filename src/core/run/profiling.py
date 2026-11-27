"""Shared lifecycle for pipeline-specific step profilers.

Profiling is decided once, when the profiler object is built. An enabled run
gets a ``PipelineProfiler`` subclass that measures; a disabled run gets a
``NullPipelineProfiler`` subclass that accepts exactly the same calls and does
nothing with them. Callers therefore hold a profiler unconditionally and never
branch on whether profiling is on.
"""

from __future__ import annotations

import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Iterator, Optional, Union


class NullPipelineProfiler:
    """Inert half of the profiler protocol: same calls, no measurement.

    Pipelines subclass this to absorb the recording methods their own profiler
    adds. Every method must stay a no-op that returns what the measuring
    profiler returns when no iteration is in flight, so a disabled run behaves
    exactly like a run whose profiler was never called.
    """

    def is_enabled(self) -> bool:
        return False

    def start_iteration(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def phase(self, name: str) -> AbstractContextManager[None]:
        del name
        return nullcontext()

    def finalize(self) -> None:
        return None

    def reset(self) -> None:
        pass


class PipelineProfiler:
    """Minimal state/timing superclass used by concrete pipeline profilers.

    Subclasses declare their own phases and build their own profile document.
    The shared layer only owns clocks, phase accumulation, and one-shot state
    cleanup. State is per iteration rather than per run: calls made outside an
    iteration are ignored, which is what lets a pre-training evaluation reuse
    the same code path as a profiled iteration.
    """

    _PHASES: tuple[str, ...] = ()

    def __init__(self, *, verbose: bool = False) -> None:
        self.verbose = bool(verbose)
        self._state: Optional[dict[str, Any]] = None

    def _start_profile(self, **metadata: Any) -> dict[str, Any]:
        self._state = {
            "started_at": time.perf_counter(),
            "phase_times": {name: 0.0 for name in self._PHASES},
            **metadata,
        }
        return self._state

    def is_enabled(self) -> bool:
        return True

    def reset(self) -> None:
        self._state = None

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        state = self._state
        if state is None:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = max(0.0, time.perf_counter() - started)
            phase_times = state["phase_times"]
            phase_times[name] = phase_times.get(name, 0.0) + elapsed

    def _finish_profile(self) -> tuple[Optional[dict[str, Any]], float]:
        state = self._state
        self._state = None
        if state is None:
            return None, 0.0
        return state, max(0.0, time.perf_counter() - state["started_at"])


#: Either half of the protocol, for code that only holds a profiler and calls it.
ProfilerLike = Union[PipelineProfiler, NullPipelineProfiler]
