"""Write seed-123 validation curves, endpoints and the population table as CSV."""

import argparse
import csv
import gzip
import json
import math
import re
from statistics import mean

import yaml
from ..run import OUTPUT, reference_path, catalog, render, result_directory


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif path.exists():
        # A partial rerun must not inherit rows from a previous report.
        path.write_text("")


def strict_text(validation):
    # Older and current scorers differ on responses without ####. Re-score text
    # using the strict extraction rule; keep the historical score separate.
    path = validation / "verbose.json"
    if not path.exists():
        return None
    doc = read(path)
    answers = []
    for sample in doc["rollout_data"]:
        target = str(sample["target"]["answer"])
        for response in sample["rollouts"]:
            hits = re.findall(r"#### (\-?[0-9\.,]+)", response["text"])
            answers.append(bool(hits) and hits[-1].replace(",", "") == target)
    if len(answers) != doc["evaluation_rollout_count"]:
        raise ValueError(f"Incomplete validation text: {path}")
    return mean(answers)


def read_case(name, cfg, directory):
    algo = cfg["algorithm"]
    common = algo["common"]
    planned = common["num_steps"]
    if name.startswith("s61-gsm8k-legacy-"):
        metric = "strict_answer"
    elif name.startswith("s61-gsm8k-ce-"):
        metric = "gsm8k_score"
    elif name.startswith("s61-gsm8k-"):
        metric = "reward_1.1_share"
    else:
        metric = "trec_accuracy"
    curve = []
    manifest = {}
    if directory:
        frozen = yaml.safe_load((directory / "config.yaml").read_text())
        if frozen["experiment"]["seed"] != 123:
            raise ValueError(f"{directory}: expected run seed 123")
        if (directory / "manifest.json").exists():
            manifest = read(directory / "manifest.json")
        # Revisit validation steps only. Iteration folders may have different padding.
        for path in sorted(
            (directory / "iterations").glob("*/validation/recap.json"),
            key=lambda p: int(p.parents[1].name.split("_")[-1]),
        ):
            i = int(path.parents[1].name.split("_")[-1])
            recap = read(path)
            comps = {
                k: v["avg_reward"] for k, v in recap["components_telemetry"].items()
            }
            if metric == "strict_answer":
                # The archived pre-data-schema pipeline already logged its own strict
                # diagnostic. In the current pipeline the same name includes fallback.
                value = (
                    comps["gsm8k_correctness"]
                    if "task" in frozen
                    else strict_text(path.parent)
                )
            elif metric == "reward_1.1_share":
                samples = recap["sample_rewards"]
                if len(samples) != recap["evaluation_rollout_count"]:
                    raise ValueError(f"Incomplete prompt rewards: {path}")
                value = mean(
                    math.isclose(s["reward"], 1.1, abs_tol=1e-6) for s in samples
                )
            elif metric == "gsm8k_score":
                value = comps.get("gsm8k")
                if value is None:
                    value = comps["gsm8k_correctness"] + 0.1 * comps["gsm8k_format"]
            else:
                value = comps["trec"]
            if value is None:
                raise ValueError(f"Missing {metric}: {path}")
            evals = i * common["population_size"]
            curve.append(
                dict(
                    case=name,
                    iteration=i,
                    candidates=evals,
                    prompts=evals * common["batch_size"],
                    metric=metric,
                    percent=100 * value,
                    log_prob=comps.get("log_prob"),
                )
            )
    first = curve[0] if curve else {}
    last = curve[-1] if curve else {}
    status = manifest.get("status", "no run" if not directory else "unknown")
    complete = status == "completed" and last.get("iteration") == planned
    row = dict(
        case=name,
        seed=123,
        metric=metric,
        status=status,
        planned_steps=planned,
        last_validation=last.get("iteration"),
        initial_percent=first.get("percent") if first.get("iteration") == 0 else None,
        last_percent=last.get("percent"),
        best_observed_percent=max((r["percent"] for r in curve), default=None),
        end_percent=last.get("percent") if complete else None,
        initial_log_prob=first.get("log_prob") if first.get("iteration") == 0 else None,
        last_log_prob=last.get("log_prob"),
    )
    return row, curve


def population_rows(rows):
    records = {r["case"]: r for r in rows}
    result = []
    for p in (2, 4, 8, 16, 32, 64, 128):
        row = {"population": p}
        for size in ("05b", "3b"):
            for objective in ("ce", "acc"):
                for rule in (
                    ("fixed", "sqrt", "linear") if size == "05b" else ("fixed",)
                ):
                    name = f"s62-{size}-{objective}-{'fixed' if p == 32 else rule}-p{p}"
                    row[f"{size}_{objective}_{rule}"] = records.get(name, {}).get(
                        "end_percent"
                    )
        result.append(row)
    return result


def objective_tables(rows, cases, dest):
    minibatch, gsm = [], []
    for row in rows:
        name = row["case"]
        if name in ("s61-trec-all256", "s61-trec-fixed64", "s61-trec-resampled64"):
            minibatch.append(
                dict(
                    arm=name.removeprefix("s61-trec-"),
                    end_percent=row["end_percent"],
                    best_observed_percent=row["best_observed_percent"],
                )
            )
        if name.startswith("s61-gsm8k-ce-"):
            algo = render(name, cases[name])["algorithm"]
            strategy = algo["configs"][algo["name"]]
            gsm.append(
                dict(
                    sigma=strategy["sigma"],
                    rate=strategy["learning_rate"],
                    end_log_prob=row["last_log_prob"]
                    if row["end_percent"] not in ("", None)
                    else None,
                    end_score_percent=row["end_percent"],
                    best_score_percent=row["best_observed_percent"],
                )
            )
    write(dest / "6.1-trec-minibatch.csv", minibatch)
    write(dest / "6.1-gsm8k-ce.csv", sorted(gsm, key=lambda r: (r["sigma"], r["rate"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", choices=("6.1", "6.2"))
    parser.add_argument(
        "--reference", action="store_true", help="use the bundled archive measurements"
    )
    args = parser.parse_args()
    rows = []
    curves = []
    cases = (
        catalog(args.section) if args.section else {**catalog("6.1"), **catalog("6.2")}
    )
    if args.reference:
        with (reference_path() / "training.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["case"] in cases]
        with gzip.open(reference_path() / "curves.csv.gz", "rt") as stream:
            curves = [r for r in csv.DictReader(stream) if r["case"] in cases]
    else:
        for name, case in cases.items():
            if case[0] == "zo":
                row, points = read_case(
                    name, render(name, case), result_directory(name, "zo")
                )
                rows.append(row)
                curves.extend(points)
    dest = OUTPUT / ("reference-tables" if args.reference else "tables")
    dest.mkdir(parents=True, exist_ok=True)
    tag = args.section or "all"
    write(dest / f"{tag}-training.csv", rows)
    write(dest / f"{tag}-curves.csv", curves)
    if tag != "6.2":
        objective_tables(rows, cases, dest)
    if tag != "6.1":
        write(dest / "6.2-population.csv", population_rows(rows))
    print(
        f"{sum(r['last_validation'] not in (None, '') for r in rows)}/{len(rows)} cases with validation; outputs: {dest}"
    )


if __name__ == "__main__":
    main()
