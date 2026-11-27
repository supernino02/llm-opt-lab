"""Durable local and optional remote telemetry sinks."""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Optional

from src.core.run.store import RunStore
from src.core.run.telemetry.debug_charts import (
    ITERATION_WALLTIME_METRIC,
    REWARD_CHART,
    REWARD_COLUMNS,
    REWARD_FIELDS,
    REWARD_METRICS,
    WALLTIME_AXIS,
    ensure_parameter_chart,
    ensure_reward_chart,
)
from src.core.run.telemetry.profile_chart import (
    PHASE_CHART,
    PHASE_FIELDS,
    PHASE_TABLE,
    ensure_phase_chart,
)
from src.core.run.telemetry.workspace_defaults import (
    ensure_workspace_run_defaults,
    with_chart_run_defaults,
)


_DROP = object()


def _sanitized(value: Any, path: str, warn: Callable[[str], None]) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Real):
        if not math.isfinite(float(value)):
            warn(path)
            return _DROP
        return value.item() if hasattr(value, "item") else value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        output = {}
        for key, entry in value.items():
            cleaned = _sanitized(entry, f"{path}.{key}", warn)
            if cleaned is not _DROP:
                output[key] = cleaned
        return output
    if isinstance(value, (list, tuple, set, frozenset)):
        output = []
        for index, entry in enumerate(value):
            cleaned = _sanitized(entry, f"{path}[{index}]", warn)
            if cleaned is not _DROP:
                output.append(cleaned)
        return output
    if hasattr(value, "item"):
        try:
            scalar = value.item()
        except (TypeError, ValueError):
            pass
        else:
            if scalar is not value:
                return _sanitized(scalar, path, warn)
    if hasattr(value, "tolist"):
        return _sanitized(value.tolist(), path, warn)
    return value


def _sanitized_tables(
    tables: Mapping[str, Any], warn: Callable[[str], None]
) -> dict[str, Any]:
    """Keep table columns aligned when a non-finite cell is discarded."""
    output = {}
    for name, table in tables.items():
        columns = list(table["columns"])
        rows = []
        for index, row in enumerate(table["data"]):
            if len(row) != len(columns):
                raise ValueError(f"Telemetry table {name!r} has an invalid row width.")
            cleaned_row = []
            for column, value in zip(columns, row):
                cleaned = _sanitized(value, f"tables.{name}[{index}].{column}", warn)
                cleaned_row.append(None if cleaned is _DROP else cleaned)
            rows.append(cleaned_row)
        output[name] = {"columns": columns, "data": rows}
    return output


class LocalBinSink:
    def __init__(
        self,
        run_store: RunStore,
        *,
        scope_verbose: Mapping[str, bool] | None = None,
        profile_mode: str = "no",
    ) -> None:
        self.run_store = run_store
        self.scope_verbose = dict(scope_verbose or {})
        self.profile_mode = str(profile_mode)

    def write(
        self,
        iteration: int,
        bins: Mapping[str, Mapping[str, Any]],
        warn: Callable[[str], None],
    ) -> dict[str, dict[str, Any]]:
        sanitized: dict[str, dict[str, Any]] = {}
        for bin_name in sorted(bins):
            document = (
                _sanitized_tables(bins[bin_name], warn)
                if bin_name == "tables"
                else _sanitized(dict(bins[bin_name]), bin_name, warn)
            )
            sanitized[bin_name] = document
        iteration_root = (
            Path("iterations") / self.run_store.iteration_name(iteration)
        )
        summary = self._summary(sanitized)
        if summary:
            summary_path = self.run_store.path / iteration_root / "summary.json"
            if summary_path.is_file():
                with summary_path.open("r", encoding="utf-8") as stream:
                    existing = json.load(stream)
                summary = self._merge_documents(existing, summary)
            self.run_store.write_json(iteration_root / "summary.json", summary)
        self._write_evaluations(iteration_root, sanitized)
        self._write_profile(iteration_root, sanitized)
        return sanitized

    @staticmethod
    def _insert_nested(target: dict[str, Any], key: str, value: Any) -> None:
        parts = str(key).split("/")
        cursor = target
        for part in parts[:-1]:
            existing = cursor.get(part)
            if existing is None:
                existing = {}
                cursor[part] = existing
            if not isinstance(existing, dict):
                raise ValueError(f"Telemetry key collision at {key!r}.")
            cursor = existing
        leaf = parts[-1]
        if leaf in cursor and cursor[leaf] != value:
            raise ValueError(f"Duplicate telemetry key {key!r} has conflicting values.")
        cursor[leaf] = value

    @classmethod
    def _merge_documents(cls, existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
        """Merge repeated flushes for one iteration without losing earlier scopes."""
        merged = dict(existing)
        for key, value in incoming.items():
            previous = merged.get(key, _DROP)
            if previous is _DROP:
                merged[key] = value
            elif key == "events" and isinstance(previous, list) and isinstance(value, list):
                merged[key] = [*previous, *value]
            elif isinstance(previous, Mapping) and isinstance(value, Mapping):
                merged[key] = cls._merge_documents(previous, value)
            elif previous != value:
                raise ValueError(
                    f"Repeated telemetry flush has conflicting value at {key!r}."
                )
        return merged

    @classmethod
    def _nested_document(cls, document: Mapping[str, Any]) -> dict[str, Any]:
        nested: dict[str, Any] = {}
        for key, value in document.items():
            cls._insert_nested(nested, str(key), value)
        return nested

    @classmethod
    def _summary(cls, bins: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        for bin_name in ("metrics", "evaluation_metrics"):
            document = bins.get(bin_name)
            if document is None:
                continue
            raw_events = document.get("events")
            if isinstance(raw_events, list):
                events.extend(
                    cls._nested_document(event)
                    for event in raw_events
                    if isinstance(event, Mapping)
                )
                document = {
                    key: value for key, value in document.items() if key != "events"
                }
            for key, value in document.items():
                cls._insert_nested(summary, str(key), value)
        if events:
            summary["events"] = events
        for bin_name in ("distributions", "tables"):
            for key, value in bins.get(bin_name, {}).items():
                cls._insert_nested(summary, str(key), value)
        return summary

    @staticmethod
    def _recap(document: Mapping[str, Any]) -> dict[str, Any]:
        return {
            str(key): value
            for key, value in document.items()
            if key != "rollout_data"
        }

    @staticmethod
    def _perturbation_verbose(document: Mapping[str, Any]) -> dict[str, Any]:
        verbose = dict(document)
        rollout_data = verbose.get("rollout_data")
        if isinstance(rollout_data, list):
            verbose["rollout_data"] = [
                {
                    key: value
                    for key, value in entry.items()
                    if key not in {"prompt", "target"}
                }
                for entry in rollout_data
            ]
        return verbose

    def _write_evaluations(
        self,
        iteration_root: Path,
        bins: Mapping[str, Mapping[str, Any]],
    ) -> None:
        for scope in ("training_batch", "validation"):
            payload = bins.get(f"evaluations/{scope}")
            if payload is None:
                continue
            data = payload.get("data", {})
            if not isinstance(data, Mapping):
                raise TypeError(f"Evaluation scope {scope!r} must be a mapping.")
            scope_root = iteration_root / scope
            self.run_store.write_json(scope_root / "recap.json", self._recap(data))
            if self.scope_verbose.get(scope, False):
                self.run_store.write_json(scope_root / "verbose.json", dict(data))

        payload = bins.get("evaluations/perturbations")
        if payload is None:
            return
        data = payload.get("data", {})
        sources = bins.get("perturbation_sources", {}).get("population", [])
        if not isinstance(data, Mapping) or not isinstance(sources, list):
            raise TypeError("Perturbation telemetry must contain mappings and sources.")
        width = max(3, len(str(max(0, len(sources) - 1))))
        for index, source in enumerate(sources):
            if not isinstance(source, Mapping):
                raise TypeError("Each perturbation source must be a mapping.")
            key = source.get("key")
            values = data.get(key, data.get(str(key)))
            if not isinstance(values, Mapping):
                raise RuntimeError(f"Missing evaluation telemetry for perturbation {key!r}.")
            root = iteration_root / "perturbations" / f"p_{index:0{width}d}"
            self.run_store.write_json(root / "source.json", dict(source))
            self.run_store.write_json(root / "recap.json", self._recap(values))
            if self.scope_verbose.get("perturbations", False):
                self.run_store.write_json(
                    root / "verbose.json",
                    self._perturbation_verbose(values),
                )

    def _write_profile(
        self,
        iteration_root: Path,
        bins: Mapping[str, Mapping[str, Any]],
    ) -> None:
        document = bins.get("profiles")
        if document is None or self.profile_mode == "no":
            return
        root = iteration_root / "profile"
        recap = {key: value for key, value in document.items() if key != "engines"}
        self.run_store.write_json(root / "recap.json", recap)
        if self.profile_mode == "verbose":
            self.run_store.write_json(root / "verbose.json", dict(document))


class WandbSink:
    """Lazy optional W&B adapter; construction is the only import site."""

    def __init__(self, module: Any, run: Any, mode: str) -> None:
        self.module = module
        self.run = run
        self.mode = mode
        self._phase_rows: dict[int, list[list[Any]]] = {}
        self._phase_chart_id: str | None = None
        # Offline logging must not make an API call to register a remote preset.
        self._phase_chart_unavailable = mode == "offline"
        self._reward_chart_unavailable = mode == "offline"
        self._reward_chart_id: str | None = None
        self._reward_rows: dict[int, list[Any]] = {}
        self._parameter_rows: dict[str, dict[int, list[Any]]] = {}
        self._parameter_chart_id: str | None = None
        self._parameter_chart_unavailable = mode == "offline"
        self.module.define_metric("iteration", hidden=True)
        self.module.define_metric("*", step_metric="iteration", step_sync=True)
        self.module.define_metric(
            ITERATION_WALLTIME_METRIC, step_metric=WALLTIME_AXIS, step_sync=False,
        )

    @classmethod
    def initialize(
        cls,
        run_store: RunStore,
        *,
        project: Optional[str],
        run_name: Optional[str],
        config: dict,
    ) -> "WandbSink":
        try:
            module = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError(
                "The 'wandb' package is required when telemetry.wandb.enabled is true."
            ) from exc
        force_offline = os.environ.get("CODE_FORCE_WANDB_OFFLINE", "").lower() in {
            "1", "true", "yes", "on",
        }
        wandb_dir = Path(
            os.environ.get("WANDB_DIR") or run_store.path / "execution" / "wandb"
        ).expanduser().resolve()
        wandb_dir.mkdir(parents=True, exist_ok=True)
        mode = "offline" if force_offline else "online"
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        run = module.init(
            project=project,
            name=run_name,
            id=run_store.run_id,
            resume="never",
            config=config,
            mode=mode,
            dir=str(wandb_dir),
        )
        sink = cls(module, run, mode)
        if mode == "online":
            try:
                ensure_workspace_run_defaults(module, run.entity, run.project)
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "W&B workspace run defaults unavailable; telemetry continues "
                    "to be logged: %s", exc,
                )
        return sink

    def log(
        self,
        payload: Mapping[str, Any],
        *,
        distributions: Mapping[str, Any] | None = None,
        tables: Mapping[str, Any] | None = None,
    ) -> None:
        event = dict(payload)
        if all(name in event for name in REWARD_METRICS):
            self._add_reward_chart(event)
        self._add_parameter_charts(event)
        for name, values in (distributions or {}).items():
            if isinstance(values, Mapping):
                event[name] = self.module.Histogram(
                    np_histogram=(values["counts"], values["bin_edges"]),
                )
            elif values:
                event[name] = self.module.Histogram(values)
        for name, table in (tables or {}).items():
            event[name] = self.module.Table(
                columns=list(table["columns"]),
                data=table["data"],
            )
            if name == PHASE_TABLE:
                self._add_phase_chart(event, table)
        self.module.log(event)

    def _add_parameter_charts(self, event: dict[str, Any]) -> None:
        """Combine min/mean/max within each parameter or model-step subsection."""
        statistics = ("min", "mean", "max")
        for name in tuple(event):
            if not name.startswith(("trained_parameters/", "step/")) or not name.endswith("/mean"):
                continue
            prefix = name.removesuffix("/mean")
            metrics = [f"{prefix}/{statistic}" for statistic in statistics]
            if "iteration" not in event or not all(metric in event for metric in metrics):
                continue
            if prefix not in self._parameter_rows:
                for metric in metrics:
                    self.module.define_metric(metric, step_metric="iteration", hidden=True)
                self._parameter_rows[prefix] = {}
            rows = self._parameter_rows[prefix]
            rows[int(event["iteration"])] = [event[metric] for metric in metrics]
            iterations = sorted(rows)
            chart = self.module.plot.line_series(
                xs=iterations,
                ys=[[rows[iteration][index] for iteration in iterations]
                    for index in range(len(statistics))],
                keys=list(statistics), title=prefix, xname="iteration",
            )
            if not self._parameter_chart_unavailable:
                try:
                    if self._parameter_chart_id is None:
                        self._parameter_chart_id = ensure_parameter_chart(
                            self.module, self.run.entity,
                        )
                except Exception as exc:
                    self._parameter_chart_unavailable = True
                    logging.getLogger(__name__).warning(
                        "W&B parameter chart preset unavailable; native line-series "
                        "logging continues: %s", exc,
                    )
            if self._parameter_chart_id is not None:
                chart.spec.spec_name = self._parameter_chart_id
            event[f"{prefix}/min_mean_max"] = with_chart_run_defaults(chart)

    def _add_reward_chart(self, event: dict[str, Any]) -> None:
        """Log all iteration bands through the SDK's native table transform."""
        if self._reward_chart_unavailable:
            return
        try:
            if self._reward_chart_id is None:
                self._reward_chart_id = ensure_reward_chart(self.module, self.run.entity)
            iteration = int(event["iteration"])
            self._reward_rows[iteration] = [
                iteration,
                event["perturbations/min"],
                event["perturbations/mean"],
                event["perturbations/max"],
                self.run.id,
            ]
            accumulated = self.module.Table(
                columns=list(REWARD_COLUMNS),
                data=[self._reward_rows[index] for index in sorted(self._reward_rows)],
            )
            event[REWARD_CHART] = with_chart_run_defaults(self.module.plot_table(
                vega_spec_name=self._reward_chart_id,
                data_table=accumulated,
                fields=REWARD_FIELDS,
            ))
        except Exception as exc:
            self._reward_chart_unavailable = True
            logging.getLogger(__name__).warning(
                "W&B perturbation min-max chart unavailable; reward history "
                "continues to be logged: %s", exc,
            )

    def _add_phase_chart(self, event: dict[str, Any], table: Mapping[str, Any]) -> None:
        """Keep one bar per completed iteration in a native W&B custom chart."""
        if self._phase_chart_unavailable:
            return
        try:
            if self._phase_chart_id is None:
                self._phase_chart_id = ensure_phase_chart(self.module, self.run.entity)
            # Replace repeated iterations rather than counting a flush twice.
            for iteration in {int(row[0]) for row in table["data"]}:
                self._phase_rows[iteration] = [
                    list(row) for row in table["data"] if int(row[0]) == iteration
                ]
            accumulated = self.module.Table(
                columns=list(table["columns"]),
                data=[
                    row
                    for iteration in sorted(self._phase_rows)
                    for row in self._phase_rows[iteration]
                ],
            )
            event[PHASE_CHART] = with_chart_run_defaults(self.module.plot_table(
                vega_spec_name=self._phase_chart_id,
                data_table=accumulated,
                fields=PHASE_FIELDS,
            ))
        except Exception as exc:
            # An optional visualization must not discard ordinary metrics or
            # prevent the next optimizer iteration.
            self._phase_chart_unavailable = True
            logging.getLogger(__name__).warning(
                "W&B phase chart unavailable; phase_times still records exact "
                "durations and percentages: %s", exc,
            )

    def finish(self) -> None:
        self.module.finish()
