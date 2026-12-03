"""Reduce the plane and probe outputs for §6.1 without loading a full JSON file."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from ..run import OUTPUT, catalog, result_directory
from .training_results import write

COUNTS = {"trec": 1024, "copa": 1000, "gsm8k": 256}
SIZES = {
    "trec": (1, 4, 16, 64, 256, 1024),
    "gsm8k": (1, 4, 16, 64, 128, 256),
    "copa": (1, 4, 16, 64, 256),
}


def records(path):
    # points.json is an indented array; parse one top-level point at a time.
    with path.open() as stream:
        if stream.readline().strip() != "[":
            raise ValueError(f"Unexpected points format: {path}")
        lines = []
        for line in stream:
            if line.startswith("  }"):
                yield json.loads("".join([*lines, "}"]))
                lines = []
            elif lines or line.startswith("  {"):
                lines.append(line)
        if lines:
            raise ValueError(f"Truncated point: {path}")


def values(record, task, objective):
    samples = record["metrics"]["sample_rewards"]
    result = np.full(COUNTS[task], np.nan)
    result[[r["sample_idx"] for r in samples]] = [r["reward"] for r in samples]
    if not np.isfinite(result).all():
        raise ValueError("Missing or nonfinite prompt reward")
    if objective == "acc" and task in ("gsm8k", "copa"):
        result = (result >= (1.5 if task == "copa" else 1.0)).astype(float)
    return result


def tie_stats(diff, b, draws, rng):
    full = diff.mean(axis=1)
    moving = np.abs(full) > 1e-12
    ties, same = [], []
    for _ in range(draws if b < diff.shape[1] else 1):
        sample = rng.choice(diff.shape[1], b, replace=False)
        estimate = diff[:, sample].mean(axis=1)
        ties.append(np.mean(np.abs(estimate) < 1e-12))
        if moving.any():
            same.append(np.mean(np.sign(estimate[moving]) == np.sign(full[moving])))
    return float(np.mean(ties)), float(np.mean(same)) if same else None


def probes(entries, dest):
    rng = np.random.default_rng(
        20261117
    )  # thesis minibatch draws, independent of training
    ties, pairs, table = [], [], []
    proxies = defaultdict(dict)
    for task in ("trec", "gsm8k"):
        for obj in ("ce", "acc"):
            subset = [
                (name, meta)
                for name, (_, _, meta) in entries.items()
                if name.startswith(f"s61-probe-{task}-{obj}-")
            ]
            directions = {}
            absent = []
            for name, meta in subset:
                directory = result_directory(name, "landscape")
                if directory is None:
                    absent.append(name)
                    continue
                lo, hi = meta["directions"]
                for offset, seed in enumerate(range(lo, hi + 1)):
                    basis = directory / f"basis_{offset}"
                    if json.loads((basis / "metadata.json").read_text())[
                        "basis_seeds"
                    ] != [seed]:
                        raise ValueError(f"Unexpected direction at {basis}")
                    with np.load(basis / "grid.npz") as grid:
                        axis = grid["axis"]
                    data = np.full((len(axis), COUNTS[task]), np.nan)
                    for rec in records(basis / "points.json"):
                        data[rec["point"]["indices"][0]] = values(rec, task, obj)
                    if not np.isfinite(data).all() or not np.allclose(
                        axis[[0, -1]], [-0.001, 0.001]
                    ):
                        raise ValueError(f"Incomplete or unexpected grid: {basis}")
                    directions[seed] = data
            if absent:
                print(f"Skipping {task}/{obj}: {len(absent)} probe chunks missing")
                continue
            ids = sorted(directions)
            arr = np.stack([directions[i] for i in ids])
            mid = arr.shape[1] // 2
            diff = arr[:, -1] - arr[:, 0]
            mean_change = diff.mean(axis=1)
            baseline = arr[:, mid].mean(axis=1)
            better = np.mean(arr[:, [0, -1]].mean(axis=2) > baseline[:, None] + 1e-12)
            table_row = dict(
                task=task, objective=obj, directions=len(ids), better_share=better
            )
            # The original analysis consumed its draws for half-sigma first where available.
            for step in range(1, mid + 1):
                d = arr[:, mid + step] - arr[:, mid - step]
                for b in SIZES[task]:
                    tied, agree = tie_stats(d, b, 100, rng)
                    if step == mid:
                        ties.append(
                            dict(
                                task=task,
                                objective=obj,
                                prompts=b,
                                tied_share=tied,
                                same_sign_share=agree,
                            )
                        )
                        if b in (1, 16, 64):
                            table_row[f"ties_b{b}"] = tied
            table.append(table_row)
            proxies[task][obj] = dict(zip(ids, mean_change))
    for task, data in proxies.items():
        if set(data) != {"ce", "acc"}:
            continue
        for i in sorted(data["ce"].keys() & data["acc"].keys()):
            pairs.append(
                dict(
                    task=task,
                    direction=i,
                    delta_log_prob=data["ce"][i],
                    delta_accuracy_pp=100 * data["acc"][i],
                )
            )
    write(dest / "random-directions.csv", table)
    write(dest / "probe-minibatches.csv", ties)
    if (dest / "copa-directions.csv").exists():
        with (dest / "copa-directions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if [int(r["direction"]) for r in rows] != list(range(1, 17)):
            raise ValueError(
                "COPA directions file does not contain the 16 measured directions"
            )
        pairs.extend(dict(task="copa", **r) for r in rows)
    write(dest / "proxy-directions.csv", pairs)
    stats = []
    for task in ("trec", "gsm8k", "copa"):
        points = [
            (float(r["delta_log_prob"]), float(r["delta_accuracy_pp"]))
            for r in pairs
            if r["task"] == task
        ]
        if not points:
            continue
        x, y = np.array(points).T
        boot = []
        rng_ci = np.random.default_rng(123)
        for _ in range(10000 if task == "copa" else 1000):
            draw = rng_ci.integers(0, len(x), len(x))
            if np.std(x[draw]) and np.std(y[draw]):
                boot.append(np.corrcoef(x[draw], y[draw])[0, 1])
        if np.std(x) and np.std(y) and boot:
            low, high = np.quantile(boot, [0.05, 0.95])
            stats.append(
                dict(
                    task=task,
                    directions=len(x),
                    r=np.corrcoef(x, y)[0, 1],
                    low90=low,
                    high90=high,
                )
            )
    write(dest / "proxy-correlations.csv", stats)


def planes(entries, dest, plot):
    groups = defaultdict(list)
    for name in entries:
        if name.startswith("s61-plane-"):
            _, _, task, obj, *_ = name.split("-")
            groups[task, obj].append(name)
    for (task, obj), names in groups.items():
        dirs = [result_directory(name, "landscape") for name in names]
        if None in dirs:
            print(f"Skipping {task}/{obj}: {dirs.count(None)} plane chunks missing")
            continue
        fields = {}
        per_prompt = {}
        axis = None
        for directory in dirs:
            basis = directory / "basis_0"
            with np.load(basis / "grid.npz") as grid:
                coords = grid["axis"]
            if axis is not None and not np.array_equal(axis, coords):
                raise ValueError("Incompatible plane axes")
            axis = coords
            mid = len(axis) // 2
            for rec in records(basis / "points.json"):
                key = tuple(rec["point"]["indices"])
                v = values(rec, task, obj)
                if key in fields and key != (mid, mid):
                    raise ValueError(f"Duplicate grid point {key}")
                if key not in fields:
                    fields[key] = (v[:16].mean(), v.mean())
                    if task == "copa":
                        per_prompt[key] = v
        if len(fields) != len(axis) ** 2:
            raise ValueError(f"Incomplete {task} {obj} plane")
        surface = np.empty((len(axis), len(axis), 2))
        for key, v in fields.items():
            surface[key] = v
        np.savez(
            dest / f"plane-{task}-{obj}.npz",
            axis=axis,
            first16=surface[:, :, 0],
            all_prompts=surface[:, :, 1],
        )
        if plot:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(7.4, 3), layout="constrained")
            for i, ax in enumerate(axes):
                image = ax.imshow(
                    surface[:, :, i].T,
                    origin="lower",
                    extent=[axis[0], axis[-1]] * 2,
                    cmap="viridis",
                )
                ax.set_title(f"{task} {obj}: {(16, COUNTS[task])[i]} prompts")
                fig.colorbar(image, ax=ax)
            fig.savefig(dest / f"plane-{task}-{obj}.png", dpi=180)
            plt.close(fig)
        if task == "copa":
            diff = [
                v - per_prompt[len(axis) - 1 - i, len(axis) - 1 - j]
                for (i, j), v in per_prompt.items()
                if (i, j) < (len(axis) - 1 - i, len(axis) - 1 - j)
                and 2**-0.5 + 1e-9
                < np.hypot(axis[i], axis[j]) / (axis[-1] * 2**0.5)
                <= 1 + 1e-9
            ]
            diff = np.stack(diff)
            rows = []
            rng = np.random.default_rng(20261122)
            for b in SIZES["copa"]:
                tied, agree = tie_stats(diff, b, 1000, rng)
                rows.append(
                    dict(
                        task=task,
                        objective=obj,
                        pairs=len(diff),
                        prompts=b,
                        tied_share=tied,
                        same_sign_share=agree,
                    )
                )
            write(dest / f"plane-copa-{obj}-pairs.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("planes", "probes"))
    parser.add_argument("--plot", action="store_true", help="also write plane heatmaps")
    args = parser.parse_args()
    dest = OUTPUT / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    entries = catalog("6.1")
    if args.kind == "planes":
        planes(entries, dest, args.plot)
    else:
        probes(entries, dest)


if __name__ == "__main__":
    main()
