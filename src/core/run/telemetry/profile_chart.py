"""Normalized phase timings derived from a completed profiler document."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any


PHASE_TABLE = "profile/phase_times"
PHASE_CHART = "profile/phase_time_share"
PHASE_CHART_PRESET = "llm-opt-profiler-phase-time-share-v2"
PHASE_COLUMNS = ("iteration", "phase", "seconds", "percent", "phase_order")
PHASE_FIELDS = {name: name for name in PHASE_COLUMNS}
PHASE_CHART_SPEC = {
    "$schema": "https://vega.github.io/schema/vega-lite/v2.json",
    "title": "Iteration time by profiler phase",
    "data": {"name": "wandb"},
    "mark": "bar",
    "encoding": {
        "x": {
            "field": "${field:iteration}",
            "type": "ordinal",
            "sort": "ascending",
            "axis": None,
        },
        "y": {
            "aggregate": "sum",
            "field": "${field:seconds}",
            "type": "quantitative",
            "stack": "normalize",
            "axis": None,
            "scale": {"domain": [0, 1]},
        },
        "color": {
            "field": "${field:phase}",
            "type": "nominal",
            "legend": None,
        },
        "order": {
            "field": "${field:phase_order}",
            "type": "quantitative",
            "sort": "ascending",
        },
        "tooltip": [
            {"field": "${field:iteration}", "type": "ordinal", "title": "Iteration"},
            {"field": "${field:phase}", "type": "nominal", "title": "Phase"},
            {
                "field": "${field:seconds}", "type": "quantitative",
                "title": "Seconds", "format": ".6f",
            },
            {
                "field": "${field:percent}", "type": "quantitative",
                "title": "Percent", "format": ".2f",
            },
        ],
    },
}


def ensure_chart_preset(
    module: Any, entity: str, *, name: str, display_name: str, spec: Mapping[str, Any],
) -> str:
    """Create a versioned private preset once and reuse it across runs."""
    api = module.Api()
    # W&B documents preset IDs as entity/name. Read the actual ID and definition
    # from the backend before creating; create_custom_chart is not an upsert.
    query = """
        query TelemetryChartPreset($id: ID!) {
            customChart(id: $id) { id spec }
        }
    """
    variables = {"id": f"{entity}/{name}"}

    def lookup() -> str | None:
        chart = api._service_api.execute_graphql(
            query, variables=variables, timeout=10,
        ).get("customChart")
        if chart is None:
            return None
        stored_spec = chart["spec"]
        if isinstance(stored_spec, str):
            stored_spec = json.loads(stored_spec)
        if stored_spec != spec:
            raise ValueError(f"The versioned chart preset {name!r} has a different definition.")
        return chart["id"]

    existing = lookup()
    if existing is not None:
        return existing
    try:
        return api.create_custom_chart(
            entity=entity,
            name=name,
            display_name=display_name,
            spec_type="vega2",
            access="private",
            spec=spec,
        )
    except Exception:
        # Another run may have registered the same preset since our lookup.
        existing = lookup()
        if existing is not None:
            return existing
        raise


def ensure_phase_chart(module: Any, entity: str) -> str:
    return ensure_chart_preset(
        module, entity,
        name=PHASE_CHART_PRESET,
        display_name="Iteration time by profiler phase",
        spec=PHASE_CHART_SPEC,
    )


def phase_time_table(iteration: int, document: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read disjoint critical-path phases, including other, without engine times."""
    phases = document.get("critical_path_s")
    if not isinstance(phases, Mapping) or not phases:
        return None
    try:
        values = [(str(name), float(seconds)) for name, seconds in phases.items()]
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not math.isfinite(seconds) or seconds < 0 for _, seconds in values):
        return None
    try:
        total = math.fsum(seconds for _, seconds in values)
    except OverflowError:
        return None
    if total <= 0:
        return None
    return {
        "columns": list(PHASE_COLUMNS),
        "data": [
            [int(iteration), name, seconds, 100 * (seconds / total), order]
            for order, (name, seconds) in enumerate(values)
        ],
    }
