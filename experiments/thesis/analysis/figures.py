"""Plot the §6.1 and §6.2 measurements, from local output or the archived data."""

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ..run import OUTPUT, reference_path
from .training_results import population_rows, write


def read(path):
    if not path.exists():
        return []
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def training(section, curves, endpoints, folder):
    if not curves:
        return
    by_case = {}
    for row in curves:
        by_case.setdefault(row["case"], []).append(row)
    if section == "6.2":
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
        for ax, obj in zip(axes, ("ce", "acc")):
            for p in (2, 4, 8, 16, 32, 64, 128):
                points = by_case.get(f"s62-05b-{obj}-fixed-p{p}", [])
                if points:
                    ax.plot(
                        [int(r["candidates"]) for r in points],
                        [float(r["percent"]) for r in points],
                        label=str(p),
                    )
            ax.set(title=f"0.5B · {obj.upper()}", xlabel="Candidate evaluations")
            ax.legend(title="Population", fontsize=8, ncol=2)
        axes[0].set_ylabel("TREC validation accuracy (%)")
        finish(fig, folder / "population-sweep.png")
        table = population_rows(endpoints)
        write(folder / "population.csv", table)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for ax, obj in zip(axes, ("ce", "acc")):
            for rule in ("fixed", "sqrt", "linear"):
                ax.plot(
                    [r["population"] for r in table],
                    [float(r[f"05b_{obj}_{rule}"] or "nan") for r in table],
                    ".-",
                    label=rule,
                )
            ax.set_xscale("log", base=2)
            ax.set(title=f"0.5B · {obj.upper()}", xlabel="Population")
            ax.legend()
        axes[0].set_ylabel("Accuracy at 3,200 evaluations (%)")
        finish(fig, folder / "population-scaling.png")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, task in zip(axes, ("trec", "gsm8k")):
        for arm in (
            ("all256", "fixed64", "resampled64")
            if task == "trec"
            else ("all200", "all256", "fixed64", "resampled64")
        ):
            points = by_case.get(f"s61-{task}-{arm}", [])
            if points:
                ax.plot(
                    [int(r["prompts"]) for r in points],
                    [float(r["percent"]) for r in points],
                    label=arm,
                )
        ax.set(
            title=task.upper(),
            xlabel="Training prompts evaluated",
            ylabel="Validation accuracy (%)",
        )
        if ax.lines:
            ax.legend()
    finish(fig, folder / "minibatch.png")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, task in zip(axes, ("trec", "gsm8k")):
        for case, points in by_case.items():
            if case != "s61-trec-mezo-ce" and not case.startswith("s61-gsm8k-ce-"):
                continue
            if case.split("-")[1] != task:
                continue
            points = [r for r in points if r["log_prob"] not in ("", None)]
            if not points or int(points[0]["iteration"]) != 0:
                continue
            x = np.array([float(r["log_prob"]) for r in points])
            y = np.array([float(r["percent"]) for r in points])
            ax.plot(x - x[0], y - y[0], lw=1, label=case.removeprefix(f"s61-{task}-"))
        ax.set(
            title=task.upper(),
            xlabel="Change in token log probability",
            ylabel="Change in validation metric (pp)",
        )
        if ax.lines:
            ax.legend(fontsize=7)
    finish(fig, folder / "training-proxy.png")


def geometry(source, folder):
    plane_paths = sorted(source.glob("plane-*-*.npz"))
    if plane_paths:
        fig, axes = plt.subplots(
            2, 6, figsize=(15, 5), layout="constrained", squeeze=False
        )
        for i, obj in enumerate(("ce", "acc")):
            for j, task in enumerate(("trec", "copa", "gsm8k")):
                path = source / f"plane-{task}-{obj}.npz"
                if path not in plane_paths:
                    continue
                with np.load(path) as z:
                    axis = z["axis"]
                    limit = [axis[0], axis[-1]] * 2
                    for k, key in enumerate(("first16", "all_prompts")):
                        ax = axes[i, 2 * j + k]
                        image = ax.imshow(z[key].T, extent=limit, origin="lower")
                        ax.set_title(f"{task} {obj} · {('16', 'all')[k]}")
                        ax.set_xticks([])
                        ax.set_yticks([])
                        fig.colorbar(image, ax=ax, shrink=0.65)
        finish(fig, folder / "landscapes.png")
    pairs = read(source / "proxy-directions.csv")
    if pairs:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
        for ax, task in zip(axes, ("trec", "copa", "gsm8k")):
            rows = [r for r in pairs if r["task"] == task]
            ax.scatter(
                [float(r["delta_log_prob"]) for r in rows],
                [float(r["delta_accuracy_pp"]) for r in rows],
                s=8,
                alpha=0.5,
            )
            ax.set(
                title=f"{task} · {len(rows)} directions",
                xlabel="Δ token log probability",
            )
        axes[0].set_ylabel("Δ accuracy (pp)")
        finish(fig, folder / "direction-proxy.png")
    rows = (
        read(source / "probe-minibatches.csv")
        + read(source / "plane-copa-ce-pairs.csv")
        + read(source / "plane-copa-acc-pairs.csv")
    )
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for ax, metric in zip(axes, ("same_sign_share", "tied_share")):
            for task in ("trec", "copa", "gsm8k"):
                for obj in ("ce", "acc"):
                    group = sorted(
                        (r for r in rows if (r["task"], r["objective"]) == (task, obj)),
                        key=lambda r: int(r["prompts"]),
                    )
                    if group:
                        ax.plot(
                            [int(r["prompts"]) for r in group],
                            [100 * float(r[metric]) for r in group],
                            ".-",
                            label=f"{task} {obj}",
                        )
            ax.set_xscale("log", base=2)
            ax.set(xlabel="Prompts", ylabel=metric.replace("_", " ") + " (%)")
            ax.legend(fontsize=7)
        finish(fig, folder / "pairs.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("6.1", "6.2"))
    parser.add_argument(
        "--reference",
        action="store_true",
        help="use the published archive measurements",
    )
    args = parser.parse_args()
    ref = args.reference
    section = args.section
    source = reference_path() if ref else OUTPUT / "tables"
    folder = OUTPUT / ("reference-figures" if ref else "figures")
    folder.mkdir(parents=True, exist_ok=True)
    if ref:
        curves = read(source / "curves.csv.gz")
        endpoints = read(source / "training.csv")
    else:
        tag = section if (source / f"{section}-training.csv").exists() else "all"
        curves = read(source / f"{tag}-curves.csv")
        endpoints = read(source / f"{tag}-training.csv")
    if section == "6.1":
        geometry(reference_path("6.1") if ref else source, folder)
    if not any(
        r["case"].startswith("s" + section.replace(".", "") + "-") for r in curves
    ):
        print(
            f"No training curves for §{section}; run training_results.py {section} first, or use --reference."
        )
    else:
        training(section, curves, endpoints, folder)
    print(folder)


if __name__ == "__main__":
    main()
