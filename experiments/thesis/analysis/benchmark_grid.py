"""Expand the thesis benchmark grid and bind SNES and greedy search to the selected ES trial."""

from copy import deepcopy
from itertools import product
import json

from yaml import safe_load


LABELS = {"sigma": "s", "learning_rate": "lr", "sigma_update_rate": "eta"}


def case_id(cell, method, settings):
    suffix = "".join(f"-{LABELS[key]}{value:g}" for key, value in settings.items())
    return f"s65-{cell}-{method}{suffix}"


def benchmark_cases(spec):
    cases = {}
    for (task, dataset), (size, model) in product(
        spec["tasks"].items(), spec["models"].items()
    ):
        cell = f"{task}-{size}"
        budget = "sst5" if task == "sst5" else ("small" if size == "05b" else "large")
        es_grid = spec["methods"]["es"]["grid"]
        candidates = {}
        for sigma, rate in product(es_grid["sigma"], es_grid["learning_rate"]):
            params = {"sigma": sigma, "learning_rate": rate}
            candidates[case_id(cell, "es", params)] = params
        for method, definition in spec["methods"].items():
            strategy = definition["strategy"]
            pipeline = "fo" if method == "sft" else "zo"
            cfg = deepcopy(spec[pipeline])
            algorithm = cfg["algorithm"]
            cfg["model"]["id"] = f"Qwen/Qwen2.5-{model}-Instruct"
            cfg["data"] = {
                split: {
                    "file": f"data/{dataset['data']}/{split}.parquet",
                    "max_samples": limit,
                }
                for split, limit in [
                    ("train", 256),
                    ("validation", dataset["validation"]),
                ]
            }
            scorers = [
                {"name": "log_prob", "weight": 1.0},
                {"name": dataset["score"], "weight": -1.0},
            ]
            if task == "copa":
                scorers.append({"name": "copa_format", "weight": -1.0})
            cfg["evaluation"]["scorers"] = scorers
            cfg["evaluation"]["generation"]["max_response_length"] = dataset["tokens"]
            common = algorithm["common"]
            common["num_steps"] = spec["steps"][budget][definition["budget"]]
            if pipeline == "zo":
                pop = definition["population"]
                gpus = min(pop, 4)
                if task == "sst5" and size == "3b" and pop == 3:
                    gpus = 2
                cfg["runtime"].update(gpus=gpus, cpus=2 * gpus)
                algorithm["name"] = strategy
                algorithm["sampling"]["pairing"] = definition["pairing"]
                common["population_size"] = pop
                common["mini_batch_size"] = dataset["mini_batch"][size]
                algorithm["configs"] = {strategy: dict(definition.get("fixed", {}))}
                cfg["tensors"]["anchor_model"] = size == "05b" or (
                    cell == "snli-15b" and method == "hizoo-scalar"
                )
                if task == "sst5" and size != "05b":
                    cfg["tensors"]["state_dtype"] = "float16"
                    cfg["runtime"]["vram_reserve_gib"] = 0.0
                interval = 10 if definition["budget"] == "pair" else 1
                for scope in ("training_batch", "validation"):
                    cfg["telemetry"][scope]["interval"] = interval
            grid = definition["grid"]
            prefix = (
                "algorithm.common."
                if pipeline == "fo"
                else f"algorithm.configs.{strategy}."
            )
            for values in product(*grid.values()):
                params = dict(zip(grid, values))
                name = case_id(cell, method, params)
                entry = {
                    "origin": "Table B.1",
                    "set": {prefix + k: v for k, v in params.items()},
                }
                if definition.get("inherit_es"):
                    entry["es_grid"] = candidates
                    entry["recorded_es"] = spec["best_es"].get(cell)
                    entry["accuracy_scorer"] = dataset["score"]
                    entry["es_steps"] = spec["steps"][budget]["population"]
                cases[name] = (pipeline, cfg, entry)
    return cases


def select_es(entry, requested, result_directory):
    candidates = entry["es_grid"]
    if requested is not None:
        if requested not in candidates:
            raise ValueError(
                f"--best-es must identify an ES trial in this benchmark cell, e.g. {next(iter(candidates))}"
            )
        return candidates[requested]
    # A full local ES grid takes precedence over the historical choice. Use the
    # final validation of every candidate, with lower CE breaking accuracy ties.
    scores = {}
    last = entry["es_steps"]
    for name in candidates:
        directory = result_directory(name, "zo")
        if directory is None:
            break
        iteration_dir = directory / "iterations" / f"iteration_{last:03d}"
        summary = iteration_dir / "summary.json"
        recap = iteration_dir / "validation" / "recap.json"
        if summary.is_file():
            validation = json.loads(summary.read_text()).get("validation")
            if validation is None:
                break
            components = validation["components"]
            field = "reward_mean"
        elif recap.is_file():
            components = json.loads(recap.read_text())["components_telemetry"]
            field = "avg_reward"
        else:
            break
        if (
            safe_load((directory / "config.yaml").read_text())["experiment"]["seed"]
            != 123
        ):
            raise ValueError(f"Expected seed 123 for {name}")
        scores[name] = (
            components[entry["accuracy_scorer"]][field],
            components["log_prob"][field],
        )
    if len(scores) == len(candidates):
        return candidates[max(scores, key=scores.get)]
    if entry["recorded_es"] is not None:
        return entry["recorded_es"]
    raise ValueError(
        "This recipe inherits the best ES setting for its task and model. Supply --best-es CASE from its B.1 grid or provide the nine final ES validations under THESIS_OUTPUT."
    )
