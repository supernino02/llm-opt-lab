"""Always-on debug plot definitions, independent of profiler detail."""

from __future__ import annotations

from typing import Any

from src.core.run.telemetry.profile_chart import ensure_chart_preset


# W&B's native Relative Time (Wall), rather than Relative Time (Process).
WALLTIME_AXIS = "_absolute_runtime"
ITERATION_WALLTIME_METRIC = "debug/iteration_by_walltime"
REWARD_CHART = "debug/perturbation_min_max"
REWARD_PRESET = "llm-opt-perturbation-min-max-v3"
REWARD_METRICS = (
    "perturbations/max", "perturbations/min", "perturbations/mean", "iteration",
)
REWARD_COLUMNS = ("iteration", "min", "mean", "max", "run_id")
REWARD_FIELDS = {
    "iteration": "iteration", "min": "min", "mean": "mean", "max": "max",
    "run": "run_id",
}

# Explicit table fields keep the mean line and min/max band on the same rows.
REWARD_CHART_SPEC = {
    "$schema": "https://vega.github.io/schema/vega-lite/v4.json",
    "title": "Perturbation min-max",
    "description": "Mean line with Min-Max area, no legend, shared line and area hover highlighting",
    "data": {"name": "wandb"},
    "layer": [
        {
            "description": "Transparent wide lines used as hover targets",
            "selection": {
                "hover": {
                    "type": "single", "fields": ["${field:run}"], "on": "mouseover",
                    "clear": "mouseout", "empty": "all",
                },
            },
            "mark": {"type": "line", "stroke": "transparent", "strokeWidth": 10},
            "encoding": {
                "x": {"field": "${field:iteration}", "type": "quantitative", "axis": None},
                "y": {
                    "field": "${field:mean}", "type": "quantitative",
                    "scale": {"zero": False}, "axis": None,
                },
                "detail": {"field": "${field:run}", "type": "nominal"},
            },
        },
        {
            "mark": {"type": "area"},
            "encoding": {
                "x": {"field": "${field:iteration}", "type": "quantitative", "axis": None},
                "y": {
                    "field": "${field:min}", "type": "quantitative",
                    "scale": {"zero": False}, "axis": None,
                },
                "y2": {"field": "${field:max}"},
                "color": {
                    "field": "${field:run}", "type": "nominal", "legend": None,
                },
                "detail": {"field": "${field:run}", "type": "nominal"},
                "opacity": {
                    "condition": {"selection": "hover", "value": 0.2}, "value": 0.04,
                },
            },
        },
        {
            "mark": {"type": "line"},
            "encoding": {
                "x": {"field": "${field:iteration}", "type": "quantitative", "axis": None},
                "y": {
                    "field": "${field:mean}", "type": "quantitative",
                    "scale": {"zero": False}, "axis": None,
                },
                "color": {
                    "field": "${field:run}", "type": "nominal", "legend": None,
                },
                "detail": {"field": "${field:run}", "type": "nominal"},
                "opacity": {
                    "condition": {"selection": "hover", "value": 1}, "value": 0.12,
                },
                "strokeWidth": {
                    "condition": {"selection": "hover", "value": 3}, "value": 1,
                },
            },
        },
    ],
    "resolve": {"scale": {"y": "shared"}},
}

PARAMETER_PRESET = "llm-opt-min-mean-max-v1"
PARAMETER_CHART_SPEC = {
    "$schema": "https://vega.github.io/schema/vega-lite/v4.json",
    "description": "Native line-series data with only a plot rectangle and title.",
    "data": {"name": "wandb"},
    "transform": [
        {"filter": {"field": "${field:lineVal}", "valid": True}},
        {"filter": {"field": "${field:step}", "valid": True}},
    ],
    "title": "${string:title}",
    "layer": [{
        "selection": {"grid": {"type": "interval", "bind": "scales"}},
        "mark": {"type": "line", "interpolate": "linear"},
        "encoding": {
            "x": {"field": "${field:step}", "type": "quantitative", "axis": None},
            "y": {"field": "${field:lineVal}", "type": "quantitative", "axis": None},
            "color": {
                "type": "nominal", "field": "name",
                "scale": {"range": {"field": "color"}}, "legend": None,
            },
            "strokeDash": {
                "type": "nominal", "field": "${field:lineKey}", "legend": None,
            },
        },
    }],
}


def ensure_parameter_chart(module: Any, entity: str) -> str:
    return ensure_chart_preset(
        module, entity, name=PARAMETER_PRESET,
        display_name="Trained parameter min/mean/max", spec=PARAMETER_CHART_SPEC,
    )


def ensure_reward_chart(module: Any, entity: str) -> str:
    return ensure_chart_preset(
        module, entity,
        name=REWARD_PRESET, display_name="Perturbation min-max", spec=REWARD_CHART_SPEC,
    )
