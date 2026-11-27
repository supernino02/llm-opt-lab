"""Process-level facade delegating to one swappable telemetry instance."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Mapping, Optional

from src.core.run.metrics import IterationResult
from src.core.run.store import RunStore
from src.core.run.telemetry.bins import BinStore
from src.core.run.telemetry.console import Console
from src.core.run.telemetry.debug_charts import (
    ITERATION_WALLTIME_METRIC,
)
from src.core.run.telemetry.policy import LibraryOutputPolicy
from src.core.run.telemetry.profile_chart import PHASE_TABLE, phase_time_table
from src.core.run.telemetry.sinks import LocalBinSink, WandbSink
from src.core.run.telemetry.slug import name_component


class Telemetry:
    """Stateful implementation behind the process-wide facade."""

    def __init__(self) -> None:
        self.configured = False
        self.output_prepared = False
        self.enable_stdout = True
        self.enable_library_output = False
        self.scope_verbose: dict[str, bool] = {}
        self.profile_mode = "no"
        self.console = Console()
        self.library_policy = LibraryOutputPolicy()
        self.bins = BinStore()
        self.local_sink: Optional[LocalBinSink] = None
        self.wandb_sink: Optional[WandbSink] = None

    def configure(
        self,
        run_store: RunStore,
        *,
        enable_stdout: bool = True,
        enable_library_output: bool = False,
        wandb_sync_online: bool = False,
        wandb_project: Optional[str] = None,
        wandb_run_name: Optional[str] = None,
        wandb_config: Optional[dict] = None,
        scope_verbose: Mapping[str, bool] | None = None,
        profile_mode: str = "no",
    ) -> None:
        if self.configured:
            raise RuntimeError(
                "Logger is already configured; call Logger.close() before another run."
            )
        resolved_stdout = bool(enable_stdout)
        resolved_library_output = bool(resolved_stdout and enable_library_output)
        if self.output_prepared:
            if (
                self.enable_stdout != resolved_stdout
                or self.enable_library_output != resolved_library_output
            ):
                raise RuntimeError(
                    "Logger output was prepared with a different console policy."
                )
        else:
            self.prepare_output(resolved_stdout, resolved_library_output)

        self.scope_verbose = {
            str(scope): bool(enabled)
            for scope, enabled in (scope_verbose or {}).items()
        }
        self.profile_mode = str(profile_mode)
        self.local_sink = LocalBinSink(
            run_store,
            scope_verbose=self.scope_verbose,
            profile_mode=self.profile_mode,
        )
        self.configured = True

        if not wandb_sync_online:
            self.info("Local run initialized at %s.", run_store.path)
            return

        config = dict(wandb_config or {})
        wandb_started = time.perf_counter()
        try:
            self.wandb_sink = WandbSink.initialize(
                run_store,
                project=wandb_project,
                run_name=wandb_run_name,
                config=config,
            )
        except Exception:
            self.close()
            raise
        self.info(
            "(%.2fs) W&B telemetry initialized in %s mode.",
            time.perf_counter() - wandb_started,
            self.wandb_sink.mode,
        )

    def prepare_output(
        self,
        enable_stdout: bool = True,
        enable_library_output: bool = False,
    ) -> None:
        if self.configured or self.output_prepared:
            raise RuntimeError(
                "Logger output is already prepared; call Logger.close() before another run."
            )
        self.enable_stdout = bool(enable_stdout)
        self.enable_library_output = bool(
            self.enable_stdout and enable_library_output
        )
        self.library_policy.configure(self.enable_library_output)
        self.console.configure(self.enable_stdout)
        self.output_prepared = True

    def debug(self, message: str, *args: Any, component: Optional[str] = None) -> None:
        self.console.emit(logging.DEBUG, message, *args, component=component)

    def info(self, message: str, *args: Any, component: Optional[str] = None) -> None:
        self.console.emit(logging.INFO, message, *args, component=component)

    def warning(self, message: str, *args: Any, component: Optional[str] = None) -> None:
        self.console.emit(logging.WARNING, message, *args, component=component)

    def error(self, message: str, *args: Any, component: Optional[str] = None) -> None:
        self.console.emit(logging.ERROR, message, *args, component=component)
        self._remote_event({"error": message % args if args else message})

    def exception(self, message: str, *args: Any, component: Optional[str] = None) -> None:
        self.console.emit(
            logging.ERROR,
            message,
            *args,
            component=component,
            exc_info=True,
        )
        self._remote_event({"fatal_error": message % args if args else message})

    def is_stdout_enabled(self) -> bool:
        return self.enable_stdout

    def is_library_output_enabled(self) -> bool:
        return self.enable_library_output

    def is_enabled_for(self, level: int) -> bool:
        return self.console.is_enabled_for(level)

    def worker_environment(self) -> Dict[str, str]:
        return self.library_policy.worker_environment()

    def ray_init_options(self) -> Dict[str, Any]:
        return self.library_policy.ray_init_options()

    def add(self, bin_name: str, payload: Mapping[str, Any]) -> None:
        if not self.configured:
            return
        self.bins.add(bin_name, payload)

    def has_bins(self) -> bool:
        return bool(self.bins)

    def discard(self) -> None:
        self.bins.discard()

    def flush(self, iteration: int) -> None:
        self._require_configured()
        if not self.bins:
            return
        snapshot = self.bins.snapshot()
        sanitized = self.local_sink.write(
            int(iteration),
            snapshot,
            lambda path: self.warning(
                "Dropping non-finite telemetry value at %s.",
                path,
                component="telemetry",
            ),
        )
        if self.wandb_sink is not None:
            # The ordinary metrics bin remains W&B's training source. FO's
            # deterministic evaluator intentionally uses a distinct local bin to
            # avoid duplicate-key collisions, but its pre-existing remote curves
            # must remain visible too.
            for bin_name in ("metrics", "evaluation_metrics"):
                if bin_name not in sanitized:
                    continue
                document = sanitized[bin_name]
                events = document.get("events")
                if isinstance(events, list):
                    for event in events:
                        if isinstance(event, Mapping):
                            self._remote_event(event)
                else:
                    self._remote_event(
                        document,
                        distributions=sanitized.get("distributions", {}),
                        tables=sanitized.get("tables", {}),
                    )
        self.bins.discard()

    def log_iteration(self, result: IterationResult) -> None:
        """Adapt one optimizer-neutral result into ordinary runtime bins."""
        self._require_configured()
        if not isinstance(result, IterationResult):
            raise TypeError("log_iteration expects an IterationResult.")
        payload = self._with_debug_metrics(
            {"iteration": int(result.iteration), **dict(result.metrics)}
        )
        self.add("metrics", payload)
        if result.distributions:
            self.add("distributions", result.distributions)
        if result.tables:
            self.add("tables", result.tables)

        if result.profile is not None:
            self.add("profiles", result.profile.document)
            if self.profile_mode == "verbose":
                phase_table = phase_time_table(result.iteration, result.profile.document)
                if phase_table is not None:
                    self.add("tables", {PHASE_TABLE: phase_table})
        for scope, details in result.details.items():
            self.add(
                f"evaluations/{scope}",
                {
                    "scope": scope,
                    "iteration": int(result.iteration),
                    "data": details,
                },
            )

        readable = " | ".join(
            f"{name}: {float(payload[name]):.4f}"
            for name in result.headline_metrics
            if name in payload
        )
        if readable:
            self.info("Iteration %d | %s", result.iteration, readable)

    def log_data(self, payload: Dict[str, Any]) -> None:
        self._require_configured()
        self.add("metrics", self._with_debug_metrics(payload))

    def log_live(self, payload: Mapping[str, Any]) -> None:
        """Send a transient scalar event to W&B without flushing local bins."""
        self._remote_event(self._with_debug_metrics(payload))

    def _with_debug_metrics(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        event = dict(payload)
        if "iteration" in event:
            event[ITERATION_WALLTIME_METRIC] = int(event["iteration"])
        return event

    def close(self) -> None:
        try:
            if self.wandb_sink is not None:
                self.wandb_sink.finish()
        except Exception as exc:
            self.console.emit(
                logging.ERROR,
                "Failed to finish W&B cleanly: %s",
                exc,
                component="telemetry",
            )
        finally:
            self.bins.discard()
            self.configured = False
            self.output_prepared = False
            self.local_sink = None
            self.wandb_sink = None
            self.enable_stdout = True
            self.enable_library_output = False
            self.scope_verbose = {}
            self.profile_mode = "no"
            self.library_policy.restore()
            self.console.configure(True)

    def _remote_event(
        self,
        payload: Mapping[str, Any],
        *,
        distributions: Mapping[str, Any] | None = None,
        tables: Mapping[str, Any] | None = None,
    ) -> None:
        if self.wandb_sink is None:
            return
        try:
            self.wandb_sink.log(
                payload,
                distributions=distributions,
                tables=tables,
            )
        except Exception as exc:
            self.console.emit(
                logging.WARNING,
                "Remote telemetry rejected an event; local run data is intact: %s",
                exc,
                component="telemetry",
            )

    def _require_configured(self) -> None:
        if not self.configured or self.local_sink is None:
            raise RuntimeError(
                "Logger.configure() must be called before telemetry is recorded."
            )


class Logger:
    """Classmethod facade backed by a single swappable implementation slot."""

    _instance = Telemetry()

    @classmethod
    def configure(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.configure(*args, **kwargs)

    @classmethod
    def prepare_output(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.prepare_output(*args, **kwargs)

    @classmethod
    def debug(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.debug(*args, **kwargs)

    @classmethod
    def info(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.info(*args, **kwargs)

    @classmethod
    def warning(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.warning(*args, **kwargs)

    @classmethod
    def error(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.error(*args, **kwargs)

    @classmethod
    def exception(cls, *args: Any, **kwargs: Any) -> None:
        cls._instance.exception(*args, **kwargs)

    @classmethod
    def is_stdout_enabled(cls) -> bool:
        return cls._instance.is_stdout_enabled()

    @classmethod
    def is_library_output_enabled(cls) -> bool:
        return cls._instance.is_library_output_enabled()

    @classmethod
    def is_enabled_for(cls, level: int) -> bool:
        return cls._instance.is_enabled_for(level)

    @classmethod
    def worker_environment(cls) -> Dict[str, str]:
        return cls._instance.worker_environment()

    @classmethod
    def ray_init_options(cls) -> Dict[str, Any]:
        return cls._instance.ray_init_options()

    @classmethod
    def add(cls, bin_name: str, payload: Mapping[str, Any]) -> None:
        cls._instance.add(bin_name, payload)

    @classmethod
    def has_bins(cls) -> bool:
        return cls._instance.has_bins()

    @classmethod
    def discard(cls) -> None:
        cls._instance.discard()

    @classmethod
    def flush(cls, iteration: int) -> None:
        cls._instance.flush(iteration)

    @classmethod
    def log_iteration(cls, result: IterationResult) -> None:
        cls._instance.log_iteration(result)

    @classmethod
    def log_data(cls, payload: Dict[str, Any]) -> None:
        cls._instance.log_data(payload)

    @classmethod
    def log_live(cls, payload: Mapping[str, Any]) -> None:
        cls._instance.log_live(payload)

    @classmethod
    def close(cls) -> None:
        cls._instance.close()

    @staticmethod
    def name_component(value: Any) -> str:
        return name_component(value)
