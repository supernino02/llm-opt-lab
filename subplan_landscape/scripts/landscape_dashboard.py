# Interactive explorer for subplan_landscape runs.
#
#   marimo run subplan_landscape/scripts/landscape_dashboard.py
#
# Indexing, caching and stats live in landscape_runs.py (also a CLI). Only
# config.yaml / metadata.json / grid.npz are read; points.json is never loaded.

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="Subplan landscapes")


@app.cell
def _imports():
    import functools
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import landscape_runs as lr

    @functools.lru_cache(maxsize=512)
    def load_grid(path: str) -> dict:
        with np.load(path, allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files}

    def basis_values(basis, metric):
        """(axis, values) with points outside the evaluated region set to NaN."""
        grid = load_grid(str(basis.grid_path))
        if metric not in grid:
            return None, None
        return lr.grid_axis(grid), lr._masked(grid[metric], grid["reward"])

    return Path, go, lr, make_subplots, mo, np, pd, basis_values


@app.cell
def _controls(lr, mo):
    roots_input = mo.ui.text_area(
        value="\n".join(str(p) for p in lr.DEFAULT_ROOTS),
        label="Run roots (one per line: a run directory or a directory of runs)",
        rows=2,
        full_width=True,
    )
    refresh = mo.ui.run_button(label="Rescan")
    mo.vstack([
        mo.md("# Subplan landscapes"),
        mo.hstack([roots_input, refresh], align="end", widths=[8, 1]),
    ])
    return refresh, roots_input


@app.cell
def _discover(Path, lr, mo, pd, refresh, roots_input):
    refresh.value  # rescan on click
    _roots = [Path(line.strip()) for line in roots_input.value.splitlines() if line.strip()]
    with mo.status.spinner(title="Indexing runs..."):
        runs = lr.discover_runs(_roots)
    runs_by_name = {r.name: r for r in runs}
    _columns = ["run", "status", "task", "n", "scorers", "length", "geometry", "pps", "dims",
                "bases", "expected_bases", "center", "spread", "min", "max", "gain", "fail%", "dtype", "job"]
    def _fmt(v):
        return "-" if v is None or v != v else f"{v:.4g}"

    _df = pd.DataFrame([r.summary() for r in runs], columns=_columns + ["path"])
    runs_table = mo.ui.table(
        _df[_columns],
        selection="multi",
        page_size=15,
        label="Select runs (spread = drift of the center value across bases; fail% = failed rollouts)",
        format_mapping={c: _fmt for c in ("center", "spread", "min", "max", "gain", "fail%")},
    )
    runs_table
    return runs_by_name, runs_table


@app.cell
def _selection(lr, mo, runs_by_name, runs_table):
    selected = [runs_by_name[n] for n in runs_table.value["run"].tolist() if runs_by_name[n].bases]
    _metrics = lr.sort_metrics(m for r in selected for m in r.metrics) or ["reward"]
    metric_picker = mo.ui.dropdown(
        options={lr.short_metric(m): m for m in _metrics}, value="reward", label="Metric"
    )
    delta_switch = mo.ui.switch(label="Δ from each curve's center value")
    norm_switch = mo.ui.switch(label="x as fraction of the radius (L/2)")
    mo.hstack([metric_picker, delta_switch, norm_switch], justify="start", gap=2)
    return delta_switch, metric_picker, norm_switch, selected


@app.cell
def _figures(basis_values, go, lr, make_subplots, np):
    def _center_value(values):
        c = values.shape[0] // 2
        return values[(c,) * values.ndim]

    def overview_figure(run, metric):
        """1D: all curves + median band and bases heatmap; 2D: heatmaps; ND: center slices."""
        bases = [b for b in run.bases if metric in b.metrics]
        dims = sorted({b.dimension for b in bases})
        title = lr.run_title(run).replace("\n", "<br>")
        if dims == [1]:
            axis, curves = lr.stack_1d(bases, metric)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.04)
            opacity = max(0.08, min(0.8, 4.0 / len(bases)))
            for b, curve in zip(bases, curves):
                fig.add_trace(go.Scatter(x=axis, y=curve, mode="lines", name=b.label(), opacity=opacity,
                                         line=dict(width=1, color="#4c78a8"), showlegend=False), 1, 1)
            if len(bases) >= 3:
                lo, med, hi = np.nanpercentile(curves, [10, 50, 90], axis=0)
                fig.add_trace(go.Scatter(x=axis, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
                fig.add_trace(go.Scatter(x=axis, y=lo, fill="tonexty", line=dict(width=0), name="10-90%",
                                         fillcolor="rgba(245,133,24,0.25)"), 1, 1)
                fig.add_trace(go.Scatter(x=axis, y=med, name="median", line=dict(width=2.5, color="#f58518")), 1, 1)
            fig.add_trace(go.Heatmap(x=axis, y=[b.label() for b in bases], z=curves, colorscale="Viridis",
                                     colorbar=dict(title=lr.short_metric(metric), len=0.4, y=0.2)), 2, 1)
            fig.add_vline(x=0.0, line=dict(color="red", dash="dash", width=1))
            fig.update_yaxes(autorange="reversed", row=2, col=1)
            fig.update_layout(height=750, title=title)
            return fig
        if dims == [2]:
            shown = bases[:9]
            cols = min(3, len(shown))
            rows = -(-len(shown) // cols)
            fig = make_subplots(rows=rows, cols=cols, subplot_titles=[b.label() for b in shown])
            planes = [basis_values(b, metric) for b in shown]
            finite = np.concatenate([v[np.isfinite(v)] for _, v in planes])
            for i, (axis, values) in enumerate(planes):
                fig.add_trace(go.Heatmap(x=axis, y=axis, z=values.T, colorscale="Viridis", zmin=finite.min(),
                                         zmax=finite.max(), showscale=i == 0,
                                         colorbar=dict(title=lr.short_metric(metric))), i // cols + 1, i % cols + 1)
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
            fig.update_layout(height=520 * rows, title=title)
            return fig
        fig = go.Figure()
        for b in bases[:8]:
            axis, values = basis_values(b, metric)
            for d, line in enumerate(lr.center_slices(values)):
                fig.add_trace(go.Scatter(x=axis, y=line, mode="lines+markers", name=f"{b.label()} dir {d + 1}"))
        fig.add_vline(x=0.0, line=dict(color="red", dash="dash", width=1))
        fig.update_layout(height=520, title=title + "<br>center slices (other directions at 0)",
                          xaxis_title="coefficient", yaxis_title=lr.short_metric(metric))
        return fig

    def basis_figure(basis, metric, x_dim=0, y_dim=1):
        axis, values = basis_values(basis, metric)
        label = lr.short_metric(metric)
        if values.ndim == 1:
            fig = go.Figure(go.Scatter(x=axis, y=values, mode="lines"))
            fig.add_vline(x=0.0, line=dict(color="red", dash="dash", width=1))
            fig.update_layout(xaxis_title="coefficient", yaxis_title=label)
        else:
            plane = values if values.ndim == 2 else lr.center_plane(values, x_dim, y_dim)
            fig = go.Figure(go.Heatmap(x=axis, y=axis, z=plane.T, colorscale="Viridis",
                                       colorbar=dict(title=label)))
            fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(symbol="cross", color="red", size=10),
                                     name="center", showlegend=False))
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
            fig.update_layout(xaxis_title=f"direction {x_dim + 1}", yaxis_title=f"direction {y_dim + 1}")
        fig.update_layout(height=600, title=basis.label())
        return fig

    def run_profiles(run, metric, delta, normalize):
        """Center slices of every basis along every direction, as comparable 1D curves."""
        curves, axis_ref = [], None
        for b in run.bases:
            if metric not in b.metrics:
                continue
            axis, values = basis_values(b, metric)
            if axis_ref is None:
                axis_ref = axis
            if axis.shape != axis_ref.shape:
                continue
            center = _center_value(values)
            for line in lr.center_slices(values):
                curves.append(line - center if delta else line)
        if axis_ref is None:
            return None, None
        length = run.cfg("landscape.total_length")
        x = axis_ref / (length / 2.0) if normalize and length else axis_ref
        return x, np.vstack(curves)

    def compare_figure(runs, metric, delta, normalize):
        fig = go.Figure()
        palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#ff9da6", "#9d755d",
                   "#bab0ac", "#eeca3b"]
        for i, run in enumerate(runs):
            x, curves = run_profiles(run, metric, delta, normalize)
            if x is None:
                continue
            color = palette[i % len(palette)]
            if len(curves) <= 4:
                for j, curve in enumerate(curves):
                    fig.add_trace(go.Scatter(x=x, y=curve, name=f"{run.name} #{j + 1}", legendgroup=run.name,
                                             line=dict(color=color, width=1.5, dash=None if j == 0 else "dot")))
            else:
                lo, med, hi = np.nanpercentile(curves, [10, 50, 90], axis=0)
                fig.add_trace(go.Scatter(x=x, y=hi, line=dict(width=0), legendgroup=run.name, showlegend=False,
                                         hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=x, y=lo, fill="tonexty", line=dict(width=0), legendgroup=run.name,
                                         showlegend=False, fillcolor=color, opacity=0.2, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=x, y=med, name=f"{run.name} (median of {len(curves)})",
                                         legendgroup=run.name, line=dict(color=color, width=2.5)))
        fig.add_vline(x=0.0, line=dict(color="red", dash="dash", width=1))
        fig.update_layout(
            height=650,
            xaxis_title="coefficient / (L/2)" if normalize else "coefficient",
            yaxis_title=("Δ " if delta else "") + lr.short_metric(metric),
            title="Center slices through every basis direction (median and 10-90% band when more than 4)",
            legend=dict(orientation="h", y=-0.15),
        )
        return fig

    return basis_figure, compare_figure, overview_figure


@app.cell
def _basis_picker(mo, selected):
    _options = {f"{r.name} / {b.label()}": (r.name, b.index) for r in selected for b in r.bases}
    basis_picker = mo.ui.dropdown(options=_options, value=next(iter(_options), None), label="Basis",
                                  searchable=True)
    _dim = max((b.dimension for r in selected for b in r.bases), default=1)
    _dims = {f"direction {d + 1}": d for d in range(_dim)}
    x_dim_picker = mo.ui.dropdown(options=_dims, value=next(iter(_dims)), label="x")
    y_dim_picker = mo.ui.dropdown(options=_dims, value=list(_dims)[1] if _dim > 1 else next(iter(_dims)),
                                  label="y")
    return basis_picker, x_dim_picker, y_dim_picker


@app.cell
def _tabs(basis_figure, basis_picker, compare_figure, delta_switch, lr, metric_picker, mo, norm_switch,
          overview_figure, pd, runs_by_name, selected, x_dim_picker, y_dim_picker):
    _metric = metric_picker.value

    def _guard(fn):
        try:
            return fn()
        except Exception as exc:  # show the problem instead of breaking the app
            return mo.callout(mo.md(f"`{type(exc).__name__}`: {exc}"), kind="danger")

    if not selected:
        _content = mo.callout(mo.md("Select one or more runs **with results** in the table above."), kind="info")
    else:
        _overview = mo.vstack([
            _guard(lambda r=r: overview_figure(r, lr.resolve_metric(_metric, r.metrics))) for r in selected[:6]
        ] + ([mo.md(f"_showing the first 6 of {len(selected)} selected runs_")] if len(selected) > 6 else []))

        def _basis_view():
            if basis_picker.value is None:
                return mo.md("no basis")
            _run_name, _index = basis_picker.value
            _run = runs_by_name[_run_name]
            _basis = next(b for b in _run.bases if b.index == _index)
            _stats = _basis.stats.get(lr.resolve_metric(_metric, _basis.metrics), {})
            _info = mo.md(
                f"**{_run.name} / {_basis.label()}** — {_basis.dimension}D, {_basis.completed_points} points, "
                f"`{_basis.path}`  \ncenter={_stats.get('center')}, min={_stats.get('min')}, "
                f"max={_stats.get('max')} at {_stats.get('argmax')}, fail%="
                f"{None if _basis.failure_fraction is None else round(100 * _basis.failure_fraction, 3)}"
            )
            _pickers = mo.hstack([basis_picker, x_dim_picker, y_dim_picker], justify="start") \
                if _basis.dimension > 2 else basis_picker
            _fig = basis_figure(_basis, lr.resolve_metric(_metric, _basis.metrics),
                                x_dim_picker.value, y_dim_picker.value)
            return mo.vstack([_pickers, _info, _fig])

        def _bases_table():
            _rows = []
            for _run in selected:
                for _b in _run.bases:
                    _s = _b.stats.get(lr.resolve_metric(_metric, _b.metrics), {})
                    _rows.append({
                        "run": _run.name, "basis": _b.index, "seeds": ",".join(map(str, _b.seeds)),
                        "dim": _b.dimension, "points": _b.completed_points, "center": _s.get("center"),
                        "min": _s.get("min"), "max": _s.get("max"), "mean": _s.get("mean"),
                        "gain": None if _s.get("max") is None or _s.get("center") is None
                        else _s["max"] - _s["center"],
                        "fail%": None if _b.failure_fraction is None else 100 * _b.failure_fraction,
                        "path": str(_b.path),
                    })
            return mo.ui.table(pd.DataFrame(_rows), page_size=25, selection=None)

        _content = mo.ui.tabs({
            "Overview": _overview,
            "Basis": _guard(_basis_view),
            "Compare": _guard(lambda: compare_figure(selected, _metric, delta_switch.value, norm_switch.value)),
            "Bases": _guard(_bases_table),
        })
    _content
    return


if __name__ == "__main__":
    app.run()
