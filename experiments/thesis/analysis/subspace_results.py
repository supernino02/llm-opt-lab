"""Build the §6.3 tables and figures from archived measurements or new runs."""

import argparse
import csv
import gzip
import re
from statistics import mean, median

import yaml
from ..run import OUTPUT, reference_path, catalog, render, result_directory
from .training_results import read, write

SELECTION = {"depth", "type", "random"}
MODELS = {"05b": "0.5B", "3b": "3B", "14b": "14B", "countdown": "1.5B"}
COUNTDOWN_ARMS = ("es", "es-lora", "grpo", "grpo-lora")


def component(scope, name, scale=1):
    value = (scope.get("components") or {}).get(name, {}).get("reward_mean")
    return None if value is None else scale * value


def trainer_runtime(directory):
    for log in (directory.parent / "logs/slurm.out", directory.parent / "trainer.log"):
        if log.is_file():
            matches = re.findall(
                r"[\"']train_runtime[\"']:\s*([0-9.]+)", log.read_text(errors="replace")
            )
            if matches:
                return float(matches[-1])
    return None


def read_run(name, case, directory, hardware=None):
    pipeline, _, metadata = case
    cfg = render(name, case)
    family = metadata["family"]
    scorer = (
        "countdown_correctness"
        if family == "countdown"
        else "exact_match"
        if name.startswith("s63-14b-")
        else "trec"
    )
    common = cfg["algorithm"]["common"]
    planned = common["num_steps"]
    status = "no run"
    observed_steps = None
    curve = []
    rates = []
    monitoring = []
    hardware = hardware or {}
    fo_wall_s = hardware.get("train_runtime_s")
    if directory:
        frozen = yaml.safe_load((directory / "config.yaml").read_text())
        if frozen["experiment"]["seed"] != 123:
            raise ValueError(f"{directory}: expected experiment seed 123")
        status = "unknown"
        if (directory / "manifest.json").is_file():
            manifest = read(directory / "manifest.json")
            status = manifest["status"]
            observed_steps = manifest.get("completed_iteration")
        for path in sorted(
            (directory / "iterations").glob("*/summary.json"),
            key=lambda p: int(p.parent.name.rsplit("_", 1)[-1]),
        ):
            summary = read(path)
            step = int(summary["iteration"])
            if observed_steps is None or step > observed_steps:
                observed_steps = step
            train, val = (
                summary.get(k) or {} for k in ("training_batch", "validation")
            )
            accuracy = component(val, scorer, 100)
            if accuracy is not None:
                curve.append(
                    dict(
                        case=name,
                        iteration=step,
                        accuracy_pct=accuracy,
                        validation_ce=component(val, "log_prob", -1),
                        train_accuracy_pct=component(train, scorer, 100),
                        train_ce=component(train, "log_prob", -1),
                    )
                )
            if pipeline == "fo":
                monitoring.append(
                    sum(scope.get("duration_s", 0) for scope in (train, val))
                )
                continue
            times = (summary.get("profile") or {}).get("time") or {}
            if step > 0 and "iteration_s" in times:
                opt_s = times["iteration_s"] - sum(
                    times.get(key, 0)
                    for key in ("train_evaluation_s", "validation_evaluation_s")
                )
                rates.append((opt_s, times.get("inference_pipeline_s")))
        if pipeline == "fo" and fo_wall_s is None:
            fo_wall_s = trainer_runtime(directory)
    # The original 3B MeZO/LOZO cost analysis takes every fifth step.
    profile = rates[::5] if family == "low-rank" else rates
    gpu_count = cfg["runtime"]["gpus"]
    mean_opt_s = None
    if observed_steps and pipeline == "fo" and fo_wall_s is not None:
        mean_opt_s = (float(fo_wall_s) - sum(monitoring)) / observed_steps
    elif rates:
        mean_opt_s = mean(t[0] for t in rates)
    inf = [inf for _, inf in profile if inf is not None]
    memory = hardware.get("wandb_gpu_mem_alloc_max_mb")
    duration = hardware.get("elapsed_s")
    metrics = dict(
        case=name,
        status=status,
        planned_steps=planned,
        observed_steps=observed_steps,
        gpus=gpu_count,
        elapsed_h=float(duration) / 3600 if duration else None,
        peak_gpu_gib=float(memory) / 1024 if memory else None,
        mean_opt_s=mean_opt_s,
        median_gpu_opt_s=gpu_count * median(t[0] for t in profile) if profile else None,
        median_gpu_inference_s=gpu_count * median(inf) if inf else None,
        outcome=f"collapsed at step {metadata['archived_collapse']}"
        if metadata.get("archived_collapse") and hardware.get("archive")
        else None,
    )
    return metrics, curve


def describe(cases, metrics, curves):
    by_case = {r["case"]: [] for r in metrics}
    for point in curves:
        by_case[point["case"]].append(point)
    for points in by_case.values():
        points.sort(key=lambda r: r["iteration"])
    rows = []
    for r in metrics:
        name = r["case"]
        case = cases[name]
        meta = case[2]
        cfg = render(name, case)
        algo = cfg["algorithm"]
        strategy = algo.get("configs", {}).get(algo["name"], {})
        points = by_case[name]
        compared = [
            p
            for p in points
            if p["iteration"] <= meta.get("compare_through", r["planned_steps"])
        ]
        best = max(compared, key=lambda p: p["accuracy_pct"], default={})
        first = points[0] if points and points[0]["iteration"] == 0 else {}
        last = points[-1] if points else {}
        completed = (
            r["status"] == "completed" and last.get("iteration") == r["planned_steps"]
        )
        final = last if completed else {}
        last10 = [
            p["accuracy_pct"]
            for p in points
            if r["planned_steps"] - 10 < p["iteration"] <= r["planned_steps"]
        ]
        rows.append(
            dict(
                **r,
                model=MODELS[name.split("-")[1]],
                family=meta["family"],
                arm=meta["arm"],
                seed=123,
                job=meta["job"],
                selected=meta.get("selected", False),
                sigma=strategy.get("sigma"),
                rate=strategy.get("learning_rate", algo["common"].get("learning_rate")),
                compared_through=meta.get("compare_through", r["planned_steps"]),
                baseline_pct=first.get("accuracy_pct"),
                baseline_ce=first.get("validation_ce"),
                baseline_train_pct=first.get("train_accuracy_pct"),
                baseline_train_ce=first.get("train_ce"),
                peak_step=best.get("iteration"),
                peak_pct=best.get("accuracy_pct"),
                last_pct=last.get("accuracy_pct"),
                final_pct=final.get("accuracy_pct"),
                final_ce=final.get("validation_ce"),
                final_train_pct=final.get("train_accuracy_pct"),
                final_train_ce=final.get("train_ce"),
                last10_pct=mean(last10) if completed and len(last10) == 10 else None,
            )
        )
    return rows, by_case


def compute_cost(rows):
    refs = {
        "type": "s63-3b-type-all-tensors",
        "depth": "s63-3b-depth-all-blocks",
        "random": "s63-3b-depth-all-blocks",
        "trec-lora": "s63-3b-type-all-tensors",
        "low-rank": "s63-3b-mezo-high",
    }
    candidates = {
        r["case"]: r
        for r in rows
        if r["model"] == "3B"
        and r["median_gpu_opt_s"] is not None
        and r["peak_pct"] is not None
    }
    result = []
    for name, row in candidates.items():
        ref = candidates.get(refs[row["family"]])
        if ref is None:
            continue
        result.append(
            dict(
                case=name,
                family=row["family"],
                arm=row["arm"],
                reference=ref["case"],
                gpu_seconds_per_step=row["median_gpu_opt_s"],
                speedup=ref["median_gpu_opt_s"] / row["median_gpu_opt_s"],
                peak_pct=row["peak_pct"],
                delta_accuracy_pp=row["peak_pct"] - ref["peak_pct"],
            )
        )
    return result


def read_reference():
    metrics_path = reference_path("6.3") / "subspace-runs.csv"
    with metrics_path.open() as stream:
        metrics = list(csv.DictReader(stream))
    numeric_fields = (
        "elapsed_h",
        "peak_gpu_gib",
        "mean_opt_s",
        "median_gpu_opt_s",
        "median_gpu_inference_s",
    )
    for row in metrics:
        for k in ("planned_steps", "observed_steps", "gpus"):
            row[k] = int(row[k]) if row[k] else None
        for k in numeric_fields:
            row[k] = float(row[k]) if row[k] else None
    with gzip.open(reference_path("6.3") / "subspace-curves.csv.gz", "rt") as stream:
        curves = list(csv.DictReader(stream))
    for row in curves:
        row["iteration"] = int(row["iteration"])
        for k in ("accuracy_pct", "validation_ce", "train_accuracy_pct", "train_ce"):
            row[k] = float(row[k]) if row[k] else None
    return metrics, curves


def parameter_shares_3b():
    # Qwen2.5-3B shape and tied output head, matching the selection analysis.
    hidden, mlp, blocks, vocab, kv_width = 2048, 11008, 36, 151936, 256
    counts = {
        "attention.qkv": blocks * (hidden + 2 * kv_width) * (hidden + 1),
        "attention.out": blocks * hidden**2,
        "mlp.gate_up": blocks * 2 * hidden * mlp,
        "mlp.down": blocks * hidden * mlp,
        "norm.*": (2 * blocks + 1) * hidden,
        "embedding.token": vocab * hidden,
    }
    total = sum(counts.values())
    return {kind: 100 * count / total for kind, count in counts.items()}


def plot(rows, curves, cost, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.savefig(dest / f"{name}.png", dpi=160)
        plt.close(fig)

    def trace(ax, row, y="accuracy_pct"):
        points = [p for p in curves[row["case"]] if p[y] is not None]
        if points:
            ax.plot(
                [p["iteration"] for p in points],
                [p[y] for p in points],
                label=row["arm"],
                lw=1.2,
            )

    chosen = [
        r
        for r in rows
        if r["model"] == "3B"
        and r["family"] in ("type", "depth")
        and r["peak_pct"] is not None
    ]
    if chosen:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        shares = parameter_shares_3b()
        markers = {
            "embedding.token": ("D", "Embeddings"),
            "attention.qkv": ("^", "QKV"),
            "attention.out": ("v", "Attention output"),
            "mlp.gate_up": ("o", "MLP gate/up"),
            "mlp.down": ("s", "MLP down"),
            "norm.*": ("P", "Normalizations"),
        }
        labelled = set()
        for r in chosen:
            if r["family"] == "depth":
                trace(ax[1], r)
                continue
            condition, _, kind = r["arm"].partition("_")
            size = (
                100
                if r["arm"] == "all_tensors"
                else shares[kind]
                if condition == "only"
                else 100 - shares[kind]
            )
            if condition == "all":
                ax[0].scatter(
                    size, r["peak_pct"], color="black", marker="*", label="All tensors"
                )
                continue
            marker, label = markers[kind]
            face = "white" if condition == "only" else "tab:blue"
            ax[0].scatter(
                size,
                r["peak_pct"],
                marker=marker,
                facecolor=face,
                edgecolor="tab:blue",
                label=label if kind not in labelled else None,
            )
            labelled.add(kind)
        ax[0].set(
            xscale="log",
            xlabel="Perturbed parameters (%)",
            ylabel="Best validation accuracy (%)",
            title="Qwen2.5-3B · by type (open = trained alone, filled = frozen)",
        )
        if ax[0].collections:
            ax[0].legend(loc="upper left", fontsize=7, ncol=2)
        ax[1].set(
            xlabel="Iteration",
            ylabel="Validation accuracy (%)",
            title="Qwen2.5-3B · selection by depth",
        )
        if ax[1].lines:
            ax[1].legend(fontsize=7, ncol=2)
        save(fig, "selective-methods")
    chosen = [
        r
        for r in rows
        if r["model"] == "0.5B"
        and r["family"] in ("depth", "random")
        and r["peak_pct"] is not None
    ]
    if chosen:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
        by_arm = {row["arm"]: row["peak_pct"] for row in chosen}
        for panel, fraction in zip(ax, (25, 75)):
            prefix = "only" if fraction == 25 else "freeze"
            arms = [f"{prefix}_q{i}" for i in range(1, 5)]
            arms.extend(f"random_p{fraction}_k{k}" for k in (100, 1))
            labels = ["Q1", "Q2", "Q3", "Q4", "Random\nonce", "Random\nredrawn"]
            for arm, label in zip(arms, labels):
                if arm in by_arm:
                    panel.scatter(
                        label,
                        by_arm[arm],
                        color="tab:orange" if arm.startswith("random") else "tab:blue",
                    )
            if "all_blocks" in by_arm:
                panel.axhline(
                    by_arm["all_blocks"], color="0.4", ls=":", label="All blocks"
                )
                panel.legend(fontsize=8)
            panel.set_title(f"{fraction}% of coordinates")
        ax[0].set_ylabel("Best validation accuracy (%)")
        save(fig, "random-support")
    chosen = [
        r
        for r in rows
        if r["model"] == "3B"
        and r["family"] == "low-rank"
        and r["peak_pct"] is not None
    ]
    if chosen:
        fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
        for j, level in enumerate(("low", "high")):
            for row in chosen:
                if row["arm"].endswith(level):
                    trace(ax[0, j], row)
                    trace(ax[1, j], row, "validation_ce")
            ax[0, j].set_title(f"{level.title()} perturbation scale")
            if ax[0, j].lines:
                ax[0, j].legend(fontsize=8)
            ax[1, j].set_xlabel("Iteration")
        ax[0, 0].set_ylabel("Validation accuracy (%)")
        ax[1, 0].set_ylabel("Validation cross-entropy")
        save(fig, "low-rank-perturbations")
    winners = [
        next(
            r
            for r in rows
            if r["family"] == "countdown" and r["selected"] and r["arm"] == arm
        )
        for arm in COUNTDOWN_ARMS
    ]
    if any(r["peak_pct"] is not None for r in winners):
        fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for panel, key, label in zip(
            ax,
            ("final_pct", "peak_gpu_gib", "mean_opt_s"),
            (
                "Final validation accuracy (%)",
                "Peak allocated GPU memory (GiB)",
                "Optimization step (seconds)",
            ),
        ):
            present = [r for r in winners if r[key] is not None]
            if key == "final_pct":
                for row in present:
                    if row["baseline_pct"] is not None:
                        panel.plot(
                            [row["arm"]] * 2,
                            [row["baseline_pct"], row[key]],
                            color="tab:blue",
                        )
                        panel.scatter(
                            row["arm"],
                            row["baseline_pct"],
                            facecolor="white",
                            edgecolor="tab:blue",
                            zorder=3,
                        )
                    panel.scatter(row["arm"], row[key], color="tab:blue", zorder=3)
            else:
                panel.bar([r["arm"] for r in present], [r[key] for r in present])
            panel.set_ylabel(label)
            panel.tick_params(axis="x", labelrotation=25)
        save(fig, "countdown-lora")
    if cost:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.axhline(0, color="0.8", lw=0.8)
        ax.axvline(1, color="0.8", lw=0.8)
        for family in ("type", "depth", "random", "trec-lora", "low-rank"):
            g = [r for r in cost if r["family"] == family]
            if g:
                ax.scatter(
                    [r["speedup"] for r in g],
                    [r["delta_accuracy_pp"] for r in g],
                    label=family,
                )
        ax.set(
            xscale="log",
            xlabel="Optimization speedup vs. matched baseline",
            ylabel="Change in best accuracy (pp)",
        )
        ax.legend()
        save(fig, "subspace-cost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", action="store_true", help="use the bundled archive measurements"
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="write the appendix CSVs only"
    )
    args = parser.parse_args()
    cases = catalog("6.3")
    if args.reference:
        metrics, curves = read_reference()
    else:
        metrics, curves = [], []
        for name, case in cases.items():
            row, points = read_run(name, case, result_directory(name, case[0]))
            metrics.append(row)
            curves.extend(points)
    rows, by_case = describe(cases, metrics, curves)
    dest = OUTPUT / ("reference-tables" if args.reference else "tables")
    dest.mkdir(parents=True, exist_ok=True)
    for suffix, families in (
        ("selective", SELECTION),
        ("low-rank", {"low-rank"}),
        ("countdown", {"countdown"}),
    ):
        write(dest / f"6.3-{suffix}.csv", [r for r in rows if r["family"] in families])
    write(dest / "6.3-curves.csv", curves)
    cost = compute_cost(rows)
    write(dest / "6.3-compute.csv", cost)
    if not args.no_plots:
        folder = OUTPUT / ("reference-figures" if args.reference else "figures")
        folder.mkdir(parents=True, exist_ok=True)
        plot(rows, by_case, cost, folder)
    print(
        f"{sum(r['peak_pct'] is not None for r in rows)}/{len(rows)} §6.3 cases with validation; tables: {dest}"
    )


if __name__ == "__main__":
    main()
