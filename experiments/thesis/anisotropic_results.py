"""Reproduce the seed-123 tables and figures for adaptive and anisotropic perturbations."""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import yaml

from run import HERE, OUTPUT, ROOT, catalog, render, result_directory

sys.path.insert(0, str(ROOT))
from src.pipelines.zeroth_order.catalog import canonical_strategy_name

SCORES = {
    "sst5": "exact_match",
    "rte": "rte",
    "snli": "snli",
    "trec": "trec",
    "copa": "copa_correctness",
}
COLUMNS = [
    "case",
    "iteration",
    "train_ce",
    "val_ce",
    "accuracy_pct",
    "scale_mean",
    "scale_std",
    "scale_logstd",
    "scale_q001",
    "scale_q999",
    "curvature",
    "effective_lr",
]
RATES = (0.001, 0.01, 0.1, 1.0)


def histogram(node):
    """Reduce the logged bin centres with their observed coordinate counts."""
    result = {"scale_mean": node.get("mean")}
    if not node.get("distribution"):
        return result
    dist = node["distribution"]
    edges = np.asarray(dist["bin_edges"])
    weights = np.asarray(dist["counts"])
    centres = (edges[1:] + edges[:-1]) / 2
    keep = weights > 0
    x, w = centres[keep], weights[keep]
    if not len(w):
        return result

    def std(values, weights):
        return np.sqrt(
            np.average(
                (values - np.average(values, weights=weights)) ** 2, weights=weights
            )
        )

    result["scale_std"] = std(x, w)
    if np.any(x > 0):
        result["scale_logstd"] = std(np.log(x[x > 0]), w[x > 0])
    result["scale_q001"], result["scale_q999"] = x[
        np.searchsorted(w.cumsum(), np.array([0.001, 0.999]) * w.sum())
    ]
    return result


def read_run(name, task, cfg, root):
    frozen = yaml.safe_load((root / "config.yaml").read_text())
    if (
        frozen["experiment"]["seed"] != 123
        or canonical_strategy_name(frozen["algorithm"]["name"]) != cfg["algorithm"]["name"]
    ):
        raise ValueError(f"Unexpected seed or optimizer in {root}")
    scalar = cfg["algorithm"]["name"] == "s-hizoo"
    sigma0 = cfg["algorithm"]["configs"][cfg["algorithm"]["name"]]["sigma"]
    for path in (root / "iterations").glob("iteration_*/summary.json"):
        doc = json.loads(path.read_text())
        row = {"case": name, "iteration": int(path.parent.name.split("_")[-1])}
        for scope, col in [("training_batch", "train_ce"), ("validation", "val_ce")]:
            evaluation = doc.get(scope) or {}
            scores = evaluation.get("components", {})
            log_prob = scores.get("log_prob", {}).get(
                "reward_mean", evaluation.get("reward_mean")
            )
            if log_prob is not None:
                row[col] = -log_prob
            accuracy = scores.get(SCORES[task], {}).get("reward_mean")
            if scope == "validation" and accuracy is not None:
                row["accuracy_pct"] = 100 * accuracy
        state = doc.get("state", {})
        sigma = state.get("sigma")
        if isinstance(sigma, dict):
            row.update(histogram(sigma))
        elif sigma is not None:
            # The archive stored h for s-HiZOO. Today's strategy stores sigma0 / sqrt(h).
            row["scale_mean"] = (sigma0 / sigma) ** 2 if scalar else sigma
        row["curvature"] = state.get("curvature")
        row["effective_lr"] = state.get("mean_effective_learning_rate")
        yield row


def collect(reference):
    cases = catalog("6.4")
    metadata, points = [], []
    for name, case in cases.items():
        cfg = render(name, case)
        entry = case[2]
        a = cfg["algorithm"]
        p = a["configs"][a["name"]]
        metadata.append(
            dict(
                case=name,
                family=entry["family"],
                task=entry["task"],
                model=cfg["model"]["id"].split("-")[1],
                arm=entry["arm"],
                seed=123,
                steps=a["common"]["num_steps"],
                population=a["common"]["population_size"],
                lr=p["learning_rate"],
                sigma=p["sigma"],
                decay=p.get("learning_rate_decay", 1.0),
                eta=p.get("sigma_update_rate"),
                bound=p.get("maximum_sigma"),
                smoothing=p.get("hessian_smoothing"),
                anisotropy_smoothing=p.get(
                    "anisotropy_smoothing", p.get("hessian_smoothing")
                ),
            )
        )
        if not reference:
            root = result_directory(name, case[0])
            if root:
                points.extend(read_run(name, entry["task"], cfg, root))
    metadata = pd.DataFrame(metadata).set_index("case")
    if reference:
        curves = pd.read_csv(HERE / "reference/anisotropic-curves.csv.gz")
        endpoints = pd.read_csv(
            HERE / "reference/6.4-rte-curvature-seed123.csv", dtype={"rate": str}
        )
        for row in endpoints.itertuples():
            if row.rate == "1e-8":
                continue
            arm = "rescaled" if row.arm == "diag" else "rescaled-permuted"
            name = f"s64-rte-05b-hizoo-{arm}-{row.rate}"
            curves.loc[len(curves)] = {
                "case": name,
                "iteration": metadata.at[name, "steps"],
                "val_ce": -row.validation_log_prob,
                "train_ce": -row.training_log_prob,
                "accuracy_pct": 100 * row.validation_accuracy,
                "effective_lr": row.mean_effective_learning_rate,
            }
    else:
        curves = pd.DataFrame(points, columns=COLUMNS)
    numeric_types = {column: float for column in COLUMNS[2:]}
    curves = curves.astype({"iteration": int, **numeric_types}).sort_values(
        ["case", "iteration"]
    )
    if (
        curves.duplicated(["case", "iteration"]).any()
        or not curves.case.isin(cases).all()
    ):
        raise ValueError("Unexpected or duplicate rows in the section 6.4 measurements")
    return metadata, curves


def endpoints(meta, curves):
    rows = []
    for name, cfg in meta.iterrows():
        g = curves[curves.case == name]
        val = g.dropna(subset=["val_ce"])
        acc = g.dropna(subset=["accuracy_pct"])
        train = g.dropna(subset=["train_ce"])
        rate = g.dropna(subset=["effective_lr"])
        initial = val[val.iteration == 0]
        row = dict(
            case=name,
            **cfg.to_dict(),
            last_step=g.iteration.max(),
            val_step=val.iteration.max(),
            val_ce=np.nan,
            train_ce=np.nan,
            accuracy_pct=np.nan,
            best_accuracy_pct=acc.accuracy_pct.max(),
            initial_ce=np.nan,
            initial_accuracy_pct=np.nan,
            step_factor=np.nan,
            status="missing validation",
        )
        if not train.empty:
            row["train_ce"] = train.iloc[-1].train_ce
        if not initial.empty:
            row.update(
                initial_ce=initial.iloc[0].val_ce,
                initial_accuracy_pct=initial.iloc[0].accuracy_pct,
            )
        if not val.empty:
            end = val.iloc[-1]
            row.update(
                val_ce=end.val_ce,
                accuracy_pct=end.accuracy_pct,
                status="complete" if end.iteration == cfg.steps else "partial",
            )
            if cfg.arm == "mezo_constant":
                row["step_factor"] = 1.0
            elif not rate.empty:
                row["step_factor"] = rate.iloc[-1].effective_lr / cfg.lr
        rows.append(row)
    return pd.DataFrame(rows).set_index("case")


def sweep_table(results):
    sweep = results[results.family == "snes-sweep"].copy()
    sweep.loc[sweep.status != "complete", "val_ce"] = np.nan
    snes = sweep[(sweep.arm == "snes") & (sweep.sigma <= sweep.bound)]
    grid = snes.pivot(
        index=["bound", "lr", "sigma"], columns="eta", values="val_ce"
    ).sort_index()
    grid.columns = [f"eta_{x:g}" for x in grid.columns]
    es = (
        sweep[sweep.arm == "es_isotropic"]
        .set_index(["lr", "sigma"])
        .val_ce.rename("es")
    )
    return grid.reset_index().merge(es, on=["lr", "sigma"], how="left")[
        ["bound", "lr", "sigma", "es", *grid.columns]
    ]


def zscore_table(results):
    block = results[results.family == "snes-zscore"].copy()
    baseline = block[block.arm == "es"].reset_index().set_index(["task", "model"])
    snes = (
        block[block.arm == "z-snes"]
        .reset_index()
        .join(
            baseline[["case", "status", "accuracy_pct", "val_ce"]].add_prefix("es_"),
            on=["task", "model"],
        )
    )
    complete = (snes.status == "complete") & (snes.es_status == "complete")
    snes["delta_accuracy_pp"] = (snes.accuracy_pct - snes.es_accuracy_pct).where(
        complete
    )
    return snes[
        [
            "case",
            "task",
            "model",
            "eta",
            "es_case",
            "status",
            "es_status",
            "val_step",
            "val_ce",
            "es_val_ce",
            "accuracy_pct",
            "es_accuracy_pct",
            "delta_accuracy_pp",
        ]
    ]


def diffusion(g, smoothing):
    """Accumulate the random walk at every update and compare at the recorded histograms."""
    g = g.set_index("iteration").copy()
    k = g.index
    c = g.curvature.fillna(0.0).where(k > 0, 0.0)
    g["walk_std"] = np.sqrt(2 * smoothing**2 * (c**2).cumsum())
    g["walk_center"] = np.log1p(smoothing * (c.abs() - 1)).where(k > 0, 0.0).cumsum()
    g["trace"] = g.curvature.abs() * g.scale_mean.interpolate(method="index")
    return g


def diffusion_table(results, curves, reference):
    rows = []
    for name, r in results[
        (results.arm == "hizoo") & results.family.isin(["hizoo-sst5", "hizoo-rte"])
    ].iterrows():
        row = dict(
            case=name,
            task=r.task,
            model=r.model,
            histogram_step=np.nan,
            observed_log_std=np.nan,
            walk_log_std=np.nan,
            first_trace_median=np.nan,
            last_trace_median=np.nan,
            missing_curvature_steps=np.nan,
            status="missing histogram",
        )
        g = diffusion(curves[curves.case == name], r.smoothing)
        h = g[(g.index > 0) & g.scale_logstd.notna()]
        if reference and r.task == "sst5" and r.model == "3B":
            row["status"] = "diverged, excluded in thesis"
        elif not h.empty:
            n = max(len(g) // 10, 5)
            end = h.iloc[-1]
            missing = int((g.curvature.isna() & (g.index > 0)).sum())
            row.update(
                histogram_step=h.index[-1],
                observed_log_std=end.scale_logstd,
                walk_log_std=end.walk_std,
                first_trace_median=g.trace.iloc[1 : n + 1].median(),
                last_trace_median=g.trace.iloc[-n:].median(),
                missing_curvature_steps=missing,
                status="observed",
            )
        rows.append(row)
    return pd.DataFrame(rows)


def figures(results, curves, zscores, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    dest.mkdir(parents=True, exist_ok=True)

    def canvas(n, title, width):
        fig, axes = plt.subplots(1, n, figsize=(width, 3.5), layout="constrained")
        fig.suptitle(title)
        return fig, axes

    def save(fig, name):
        fig.savefig(dest / f"{name}.png", dpi=170)
        plt.close(fig)

    def series(name):
        return curves[curves.case == name].set_index("iteration")

    def line(ax, name, col, label, **kwargs):
        data = series(name)[col].dropna()
        ax.plot(
            data.index,
            data,
            label=label if len(data) else f"{label} (missing)",
            **kwargs,
        )

    def style(ax, title, ylabel, xlabel="Iteration"):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)

    def legend(ax):
        ax.legend(fontsize=7, frameon=False)

    fig, axes = canvas(5, "SNES and ES on SST-5 · Qwen2.5-0.5B · seed 123", 16)
    names = [
        "s64-matched-" + arm for arm in ("es", "snes", "snes-frozen", "snes-permuted")
    ]
    labels = ["ES", "SNES", "Frozen", "p-SNES"]
    for ax, name, label in zip(axes, names[1:], labels[1:]):
        line(ax, names[0], "train_ce", "ES", color="0.55")
        line(ax, name, "train_ce", label, color="#9c4760")
        style(ax, label, "Training CE")
        legend(ax)
    ax = axes[3]
    for name, label in zip(names, labels):
        r = results.loc[name]
        if r.status == "complete":
            ax.scatter(r.train_ce, r.val_ce, label=label)
    style(ax, "Final fit", "Validation CE", "Training CE")
    if ax.collections:
        legend(ax)
    ax = axes[4]
    r = results.loc[names[1]]
    p = int(r.population)
    k = np.arange(1, int(r.steps) + 1)
    u = np.maximum(0.0, np.log(p / 2 + 1) - np.log(np.arange(1, p + 1)))
    w = 1 - p * u / u.sum()
    v = k * r.eta**2 * np.sum(w**2) / (2 * p**2)
    std = series(names[1]).scale_std.dropna()
    std = std[std.index > 0]
    ax.plot(std.index, std, label="SNES")
    ax.plot(k, r.sigma * np.sqrt(np.expm1(v) * np.exp(v)), "--", label="Random walk")
    ax.set_yscale("log")
    style(ax, "Spread of the scales", "Coordinate std of σ")
    legend(ax)
    save(fig, "snes-vs-es")

    fig, axes = canvas(2, "z-SNES relative to ES · seed 123", 10)
    colors = {
        "snli": "#3668a3",
        "sst5": "#845898",
        "trec": "#208678",
        "copa": "#be7226",
    }
    markers = {"0.5B": "o", "1.5B": "s", "3B": "^"}
    for ax in axes:
        ax.axhline(0, color="0.55", lw=0.8)
        ax.axhspan(-1, 1, color="0.92", zorder=0)
        for i, rate in enumerate(RATES):
            group = (
                zscores[zscores.eta == rate]
                .dropna(subset=["delta_accuracy_pp"])
                .sort_values(["delta_accuracy_pp", "task", "model"])
            )
            offsets = np.linspace(-0.24, 0.24, len(group)) if len(group) > 1 else [0.0]
            for offset, row in zip(offsets, group.itertuples()):
                ax.scatter(
                    i + offset,
                    row.delta_accuracy_pp,
                    c=colors[row.task],
                    marker=markers[row.model],
                    s=26,
                )
        ax.set_xticks(range(len(RATES)), [f"{x:g}" for x in RATES])
        style(
            ax,
            "Full range" if ax is axes[0] else "Within one point",
            "Accuracy difference (pp)",
            "Scale learning rate η",
        )
    axes[1].set_ylim(-1, 1)
    handles = [
        Line2D(
            [], [], ls="", marker="o", color=c, label=t.upper().replace("SST5", "SST-5")
        )
        for t, c in colors.items()
    ] + [
        Line2D([], [], ls="", marker=m, color="0.3", label=s)
        for s, m in markers.items()
    ]
    axes[0].legend(handles=handles, fontsize=7, ncol=2, frameon=False)
    save(fig, "snes-zscore-rates")

    fig, axes = canvas(3, "HiZOO on RTE · Qwen2.5-3B · seed 123", 11)
    name = "s64-rte-3b-hizoo"
    g = diffusion(curves[curves.case == name], results.loc[name, "smoothing"])
    h = g[g.scale_logstd.notna()]
    ax = axes[0]
    if not h.empty:
        ax.fill_between(
            h.index,
            h.scale_q001.to_numpy(),
            h.scale_q999.to_numpy(),
            alpha=0.25,
            label="0.1–99.9%",
        )
        ax.plot(h.index, h.scale_mean, label="Mean")
        for z in (-3.090232, 0.0, 3.090232):
            ax.plot(
                h.index,
                np.exp(h.walk_center + z * h.walk_std),
                "k--",
                lw=0.8,
                label="Random walk" if z == 0 else None,
            )
        legend(ax)
    style(ax, "Diagonal distribution", "Diagonal h")
    ax = axes[1]
    line(ax, name, "val_ce", "HiZOO")
    line(ax, name + "-permuted", "val_ce", "p-HiZOO", linestyle="--")
    style(ax, "Permuting the diagonal", "Validation CE")
    legend(ax)
    ax = axes[2]
    ax.plot(g.index, g.trace.rolling(50, center=True, min_periods=10).median())
    style(ax, "Curvature · 50-step median", "|c| × mean(h)")
    save(fig, "hizoo-diagonal-diffusion")

    fig, axes = canvas(5, "HiZOO and MeZO on SST-5 · Qwen2.5-0.5B · seed 123", 16)
    prefix = "s64-sst5-05b-"
    ax = axes[0]
    h = series(prefix + "hizoo-scalar").scale_mean.loc[:670].dropna()
    k = np.arange(671)
    ax.plot(
        h.index, 1 / h, label="s-HiZOO" if len(h) else "s-HiZOO (missing)"
    )
    ax.plot(
        k,
        results.loc[prefix + "mezo-scheduled", "decay"] ** k,
        "--",
        label="MeZO schedule",
    )
    style(ax, "Schedule", "Step factor")
    legend(ax)
    for ax, arm, title in zip(
        axes[1:],
        ["hizoo-scalar", "mezo-scheduled", "mezo-lr5e-6", "mezo-lr1e-6"],
        ["s-HiZOO", "Fitted decay", "Same rate", "Smaller rate"],
    ):
        for arm_name, label, color in [
            ("hizoo", "HiZOO", "0.55"),
            (arm, title, "#bb6e26"),
        ]:
            v = series(prefix + arm_name).val_ce.loc[:670].dropna()
            ax.plot(
                v.index, v, label=label if len(v) else f"{label} (missing)", color=color
            )
        style(ax, title, "Validation CE")
        ax.set_xlim(0, 670)
        legend(ax)
    save(fig, "hizoo-scale-decay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", action="store_true", help="read the bundled measurements"
    )
    parser.add_argument("--no-plots", action="store_true", help="write CSV tables only")
    args = parser.parse_args()
    meta, curves = collect(args.reference)
    results = endpoints(meta, curves)
    z = zscore_table(results)
    prefix = "reference-" if args.reference else ""
    dest = OUTPUT / (prefix + "tables")
    dest.mkdir(parents=True, exist_ok=True)
    tables = {
        "cases": results.reset_index(),
        "snes-sweep": sweep_table(results),
        "snes-zscore": z,
        "hizoo-diffusion": diffusion_table(results, curves, args.reference),
    }
    fields = [
        "model",
        "arm",
        "lr",
        "decay",
        "steps",
        "last_step",
        "val_step",
        "status",
        "initial_accuracy_pct",
        "accuracy_pct",
        "best_accuracy_pct",
        "val_ce",
    ]
    tables["hizoo-large"] = results[
        (results.family == "hizoo-sst5") & (results.model != "0.5B")
    ][fields].reset_index()
    tables["hizoo-rte"] = results[results.family == "hizoo-rte"][
        [
            "model",
            "arm",
            "anisotropy_smoothing",
            "steps",
            "last_step",
            "val_step",
            "status",
            "initial_ce",
            "initial_accuracy_pct",
            "val_ce",
            "accuracy_pct",
            "step_factor",
        ]
    ].reset_index()
    for suffix, table in tables.items():
        table.to_csv(dest / f"6.4-{suffix}.csv", index=False)
    if not args.no_plots:
        figures(results, curves, z, OUTPUT / (prefix + "figures"))
    print(
        f"{results.val_ce.notna().sum()}/{len(results)} cases with validation. Tables in {dest}"
    )


if __name__ == "__main__":
    main()
