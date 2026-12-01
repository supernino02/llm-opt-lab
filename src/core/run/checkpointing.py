"""ZO binary checkpoint cadence, retention, and symbolic run pointers."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.core.run.store import RunStore
from src.core.run.telemetry import Logger


class CheckpointManager:
    """Retain split binary payloads without duplicating best/last files."""

    def __init__(
        self,
        run_store: RunStore,
        *,
        interval: int,
        retention: str | None,
        save_model: bool,
        save_optimizer: bool,
        monitor: str | None,
    ) -> None:
        self.run_store = run_store
        self.interval = int(interval)
        self.retention = retention
        self.save_model = bool(save_model)
        self.save_optimizer = bool(save_optimizer)
        self.monitor = monitor
        self.best_score = float("-inf")
        self.best_iteration: int | None = None
        self.last_iteration: int | None = None
        self._saved_iterations: set[int] = set()

    @property
    def enabled(self) -> bool:
        return self.save_model or self.save_optimizer

    def write_cached_state(self, iteration: int, state: dict) -> Path:
        return self.run_store.write_json(
            self.run_store.iteration_path(iteration).relative_to(self.run_store.path)
            / "checkpoint"
            / "cached_state.json",
            state,
        )

    def write_model_perturbation(self, iteration: int, document: list) -> Path:
        """Persist the always-on symbolic transition independently of binary cadence."""
        if not isinstance(document, list) or len(document) != 1:
            raise ValueError(
                "A training iteration must persist exactly one perturbation step."
            )
        if not isinstance(document[0], dict) or "version" in document[0]:
            raise ValueError(
                "A model perturbation step must be a versionless JSON object."
            )
        return self.run_store.write_json(
            self.run_store.iteration_path(iteration).relative_to(self.run_store.path)
            / "checkpoint"
            / "perturbation_model.json",
            document,
        )

    def should_save(self, iteration: int, *, final: bool = False) -> bool:
        return self.enabled and (final or int(iteration) % self.interval == 0)

    def process_iteration(
        self,
        *,
        iteration: int,
        score: float | None,
        save_payload: Callable[[Path | None, Path | None], None],
        final: bool = False,
    ) -> bool:
        iteration = int(iteration)
        if not self.should_save(iteration, final=final):
            return False
        if iteration in self._saved_iterations:
            return False
        if self.monitor is not None and score is None:
            raise ValueError(f"checkpoint monitor {self.monitor!r} produced no score")
        checkpoint = self.run_store.iteration_path(iteration) / "checkpoint"
        checkpoint.mkdir(parents=True, exist_ok=True)
        model_path = checkpoint / "model.pt" if self.save_model else None
        optimizer_path = checkpoint / "optimizer.pt" if self.save_optimizer else None
        save_payload(model_path, optimizer_path)
        self._saved_iterations.add(iteration)
        self.last_iteration = iteration

        is_best = False
        if self.monitor is not None:
            assert score is not None
            is_best = float(score) > self.best_score
            if is_best:
                self.best_score = float(score)
                self.best_iteration = iteration

        retained: set[int]
        if self.retention == "all":
            retained = set(self._saved_iterations)
        elif self.retention == "last":
            retained = {iteration}
        elif self.retention == "best":
            retained = {self.best_iteration} if self.best_iteration is not None else set()
        elif self.retention == "last_and_best":
            retained = {iteration}
            if self.best_iteration is not None:
                retained.add(self.best_iteration)
        else:
            raise ValueError(f"unknown checkpoint retention {self.retention!r}")

        for candidate in sorted(self._saved_iterations - retained):
            self._delete_binary_payload(candidate)
            self._saved_iterations.remove(candidate)

        if self.retention in {"all", "last", "last_and_best"}:
            self.run_store.replace_link(
                "last_iteration", self.run_store.iteration_path(iteration)
            )
        if self.retention in {"all", "best", "last_and_best"}:
            best_path = (
                self.run_store.iteration_path(self.best_iteration)
                if self.best_iteration is not None
                else None
            )
            self.run_store.replace_link("best_iteration", best_path)
        Logger.info(
            "Checkpoint saved at iteration %d%s.",
            iteration,
            " (new best)" if is_best else "",
        )
        return True

    def process_emergency(
        self,
        *,
        iteration: int,
        reason: str,
        save_payload: Callable[[Path | None, Path | None], None],
    ) -> bool:
        """Preserve a committed anchor during abnormal unwind without inventing a score."""
        if not self.enabled:
            return False
        iteration = int(iteration)
        checkpoint = self.run_store.iteration_path(iteration) / "checkpoint"
        already_saved = iteration in self._saved_iterations
        if not already_saved:
            checkpoint.mkdir(parents=True, exist_ok=True)
            model_path = checkpoint / "model.pt" if self.save_model else None
            optimizer_path = checkpoint / "optimizer.pt" if self.save_optimizer else None
            save_payload(model_path, optimizer_path)
            self._saved_iterations.add(iteration)

        self.last_iteration = iteration
        if self.retention == "all":
            retained = set(self._saved_iterations)
        elif self.retention == "last":
            retained = {iteration}
        elif self.retention == "best":
            retained = {iteration}
            if self.best_iteration is not None:
                retained.add(self.best_iteration)
        elif self.retention == "last_and_best":
            retained = {iteration}
            if self.best_iteration is not None:
                retained.add(self.best_iteration)
        else:
            raise ValueError(f"unknown checkpoint retention {self.retention!r}")

        for candidate in sorted(self._saved_iterations - retained):
            self._delete_binary_payload(candidate)
            self._saved_iterations.remove(candidate)

        target = self.run_store.iteration_path(iteration)
        self.run_store.replace_link("emergency_iteration", target)
        if self.retention in {"all", "last", "last_and_best"}:
            self.run_store.replace_link("last_iteration", target)
        self.run_store.write_json(
            checkpoint.relative_to(self.run_store.path) / "emergency.json",
            {
                "reason": str(reason),
                "iteration": iteration,
                "reused_existing_payload": already_saved,
            },
        )
        Logger.info(
            "Emergency checkpoint %s at committed anchor iteration %d.",
            "reused" if already_saved else "saved",
            iteration,
        )
        return not already_saved

    def _delete_binary_payload(self, iteration: int) -> None:
        checkpoint = self.run_store.iteration_path(iteration) / "checkpoint"
        for name in ("model.pt", "optimizer.pt"):
            (checkpoint / name).unlink(missing_ok=True)
