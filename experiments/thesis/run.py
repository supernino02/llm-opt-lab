"""List, render or launch one thesis experiment using the repository launchers."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

if __package__:
    from .analysis.benchmark_grid import benchmark_cases, select_es
else:
    from analysis.benchmark_grid import benchmark_cases, select_es

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = (
    Path(os.environ.get("THESIS_OUTPUT", ROOT / "artifacts/thesis"))
    .expanduser()
    .resolve()
)


SECTION_DIRS = {
    "6.1": "6.1-objectives",
    "6.2": "6.2-population",
    "6.3": "6.3-subspaces",
    "6.4": "6.4-adaptation",
    "6.5": "6.5-benchmark",
    "precision": "numerical-precision",
    "heldout": "6.5-benchmark",
}


def reference_path(section=None):
    folder = HERE if section is None else HERE / SECTION_DIRS[section]
    return folder / "reference"


def catalog(section=None):
    cases = {}
    sections = (section,) if section else SECTION_DIRS
    paths = sorted(
        (
            path
            for key in sections
            for path in (HERE / SECTION_DIRS[key]).glob(f"{key}*.yaml")
        ),
        key=lambda path: path.name,
    )
    for path in paths:
        group = yaml.safe_load(path.read_text())
        if path.name == "6.5-benchmark.yaml":
            cases.update(benchmark_cases(group))
            continue
        for name, entry in group["cases"].items():
            if name in cases:
                raise ValueError(f"Duplicate case: {name}")
            fields = {}
            for preset in entry.get("use", []):
                fields.update(group["presets"][preset])
            entry = {**entry, "set": {**fields, **entry.get("set", {})}}
            cases[name] = (group["pipeline"], group["base"], entry)
    return cases


def render(name, case, best_es=None, *, model=None, save_final=False):
    pipeline, base, entry = case
    cfg = deepcopy(base)
    for field, value in entry.get("set", {}).items():
        dest = cfg
        *parents, field = field.split(".")
        for parent in parents:
            dest = dest.setdefault(parent, {})
        dest[field] = value
    if "directions" in entry:
        first, last = entry["directions"]
        cfg["landscape"]["basis_seeds"] = [str(n) for n in range(first, last + 1)]
    if "es_grid" in entry:
        es = select_es(entry, best_es, result_directory)
        strategy = cfg["algorithm"]["name"]
        settings = cfg["algorithm"]["configs"][strategy]
        settings["sigma"] = es["sigma"]
        if strategy == "z-snes":
            # es_yulu uses a direct rate; the SNES mean step already includes sigma.
            settings["learning_rate"] = es["learning_rate"] / es["sigma"]
    elif best_es is not None:
        raise ValueError("--best-es applies to the §6.5 SNES and greedy recipes.")
    if entry.get("requires_model"):
        if model is None:
            raise ValueError(
                "Pass --model DIR with the final ZO checkpoint or exported model for this case."
            )
        model_path = Path(model).expanduser().resolve()
        if not model_path.is_dir():
            raise ValueError(f"Model directory does not exist: {model_path}")
        cfg["model"]["id"] = str(model_path)
    elif model is not None:
        raise ValueError("--model applies to held-out cases for fine-tuned models.")
    if save_final:
        steps = cfg.get("algorithm", {}).get("common", {}).get("num_steps", 0)
        if pipeline != "zo" or steps <= 0:
            raise ValueError("--save-final applies to ZO training cases.")
        cfg["checkpoint"].update(
            interval=steps, save_model=True, retention="last", monitor=None
        )
    for split in cfg["data"].values():
        split["file"] = str(ROOT / split["file"])
    if pipeline in ("zo", "fo"):
        cfg["experiment"]["name"] = name
        cfg["storage"] = {"artifact_root": str(OUTPUT)}
    return cfg


def result_directory(name, pipeline):
    """Read either the local layout or the native Slurm copy-back layout."""
    base = OUTPUT / "runs" / name
    suffix = "run" if pipeline in ("zo", "fo") else "artifacts/subplan_landscape"
    choices = [base / suffix, *sorted(base.glob(f"{name}_*/{suffix}"))]
    choices = [p for p in choices if (p / "config.yaml").is_file()]
    if len(choices) > 1:
        raise ValueError(
            f"Multiple runs for {name}; select one in a separate THESIS_OUTPUT tree."
        )
    return choices[0] if choices else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list").add_argument(
        "section",
        choices=tuple(SECTION_DIRS),
        nargs="?",
    )
    for action in ("show", "local", "slurm"):
        sub = actions.add_parser(action)
        sub.add_argument(
            "--best-es",
            metavar="CASE",
            help="use this Table B.1 ES trial for SNES or greedy search",
        )
        sub.add_argument(
            "--model", metavar="DIR", help="final model for a held-out evaluation"
        )
        sub.add_argument(
            "--save-final",
            action="store_true",
            help="save the final ZO model checkpoint",
        )
        sub.add_argument("case")
        if action == "slurm":
            sub.add_argument(
                "options",
                nargs=argparse.REMAINDER,
                help="native Slurm launcher options",
            )
    args = parser.parse_args()
    cases = catalog(getattr(args, "section", None))
    if args.action == "list":
        for name, (pipeline, _, entry) in cases.items():
            print(
                f"{name:<39} {pipeline:<10} {entry.get('origin', 'archived configuration')}"
            )
        return
    if args.case not in cases:
        parser.error(f"unknown case {args.case!r}; use list to see case IDs")
    case = cases[args.case]
    try:
        rendered = render(
            args.case, case, args.best_es, model=args.model, save_final=args.save_final
        )
    except ValueError as error:
        parser.error(str(error))
    document = yaml.safe_dump(rendered, sort_keys=False)
    if args.action == "show":
        print(document, end="")
        return
    dest = OUTPUT / "runs" / args.case
    configs = OUTPUT / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    # A durable config also makes the scheduler's replay command usable later.
    config = configs / f"{args.case}.yaml"
    with tempfile.NamedTemporaryFile(mode="w", dir=configs, delete=False) as handle:
        handle.write(document)
    os.replace(handle.name, config)
    pipeline = case[0]
    training = pipeline in ("zo", "fo")
    env = os.environ.copy()
    if args.action == "local":
        work = dest / ("run" if training else "artifacts/subplan_landscape")
        work.mkdir(parents=True, exist_ok=False)
        if training:
            env["LLM_OPT_RUN_DIR"] = str(work)
        if pipeline == "zo":
            cmd = ["bash", "scripts/launch.sh", "zo"]
        elif pipeline == "fo":
            gpus = rendered["runtime"]["gpus"]
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(gpus),
                "--module",
                "src.pipelines.first_order",
            ]
        else:
            cmd = [sys.executable, "subplan_landscape/run", "--output-dir", str(work)]
        cmd += ["--config", str(config)]
    else:
        native = (
            ["scripts/slurm/submit.sh", "--pipeline", pipeline]
            if training
            else ["subplan_landscape/scripts/submit.sh"]
        )
        options = args.options[1:] if args.options[:1] == ["--"] else args.options
        cmd = [
            "bash",
            *native,
            *options,
            "--job-name",
            args.case,
            "--copy-back-dir",
            str(dest),
        ]
        cmd += (["--"] if training else []) + ["--config", str(config)]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
