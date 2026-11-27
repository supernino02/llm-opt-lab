"""YAML-only entrypoint for pinned TRL SFT and GRPO training."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from src.core.catalog import load_plugins
from src.core.configuration import (
    add_config_arguments,
    load_pipeline_config,
    smoke_progress,
)
from src.core.errors import CLIArgumentError
from src.configuration_schema import fo_config_schema
from src.core.evaluation.factory import build_evaluator_from_config
from src.core.model_assets import load_tokenizer, resolve_model_snapshot
from src.core.run.telemetry import Logger
from src.pipelines.first_order.bootstrap import create_native_dataset_view, run_pipeline
from src.pipelines.first_order.catalog import load_algorithms
from src.pipelines.first_order.config import (
    FOExperimentSpec,
    PINNED_TRL_VERSION,
    FirstOrderConfig,
    resolve_first_order_run_name,
)


def _is_primary_process_environment() -> bool:
    for name in ("RANK", "ACCELERATE_PROCESS_INDEX", "LOCAL_RANK"):
        value = os.environ.get(name)
        if value is None:
            continue
        try:
            return int(value) <= 0
        except ValueError:
            continue
    return True


@contextmanager
def _nccl_output_policy(*, enabled: bool):
    injected_sink = not enabled and "NCCL_DEBUG_FILE" not in os.environ
    if injected_sink:
        os.environ["NCCL_DEBUG_FILE"] = os.devnull
    try:
        yield
    finally:
        if injected_sink:
            os.environ.pop("NCCL_DEBUG_FILE", None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run pinned TRL SFT or GRPO from a strict YAML configuration.",
        allow_abbrev=False,
    )
    add_config_arguments(parser)
    return parser


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> tuple[FirstOrderConfig, argparse.Namespace]:
    namespace = build_parser().parse_intermixed_args(argv)
    if namespace.help_config:
        print(json.dumps(fo_config_schema(), indent=2))
        sys.exit(0)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if "-" in (namespace.config or ()) and world_size > 1:
        raise CLIArgumentError(
            "--config - is unsafe with multiple FO ranks; use --config FILE or "
            "KEY=VALUE overrides"
        )
    load_plugins("src.tasks")
    algorithms = load_algorithms()
    spec = load_pipeline_config(
        FOExperimentSpec,
        default_name="fo.yaml",
        config=namespace.config,
        config_yaml=namespace.config_yaml,
    )
    resolved = FirstOrderConfig.from_spec(spec)
    return resolve_first_order_run_name(
        resolved,
        algorithms[resolved.algorithm],
    ), namespace


def _build_evaluator(config: FirstOrderConfig):
    return build_evaluator_from_config(
        config.spec.evaluation,
        verbose=config.validation_verbose,
        max_workers=config.max_workers,
    )


def _smoke_run(config: FirstOrderConfig, output_format: str) -> int:
    smoke_progress("FO", "checking the pinned TRL version")
    installed = importlib.metadata.version("trl")
    if installed != PINNED_TRL_VERSION:
        raise RuntimeError(
            f"FO requires trl=={PINNED_TRL_VERSION}; found trl=={installed}."
        )
    smoke_progress("FO", "downloading the model snapshot")
    snapshot = resolve_model_snapshot(config.spec.model)
    smoke_progress("FO", "loading the tokenizer")
    tokenizer = load_tokenizer(config.spec.model)
    smoke_progress("FO", "validating task data")
    evaluator = _build_evaluator(config)
    try:
        handler = create_native_dataset_view(
            config,
            tokenizer,
            load_validation=bool(config.validation_interval),
        )
        train = handler.preflight(evaluator, split="train")
        validation = (
            handler.preflight(evaluator, split="validation")
            if config.validation_interval
            else None
        )
    finally:
        evaluator.close()
    smoke_progress("FO", "checking the artifact directory")
    config.runs_dir.mkdir(parents=True, exist_ok=True)
    probe = config.runs_dir / ".reallms-write-probe"
    probe.touch(exist_ok=False)
    probe.unlink()
    report = {
        "status": "ok",
        "pipeline": "fo",
        "experiment": config.run_name,
        "model": config.model_name,
        "model_snapshot": str(snapshot),
        "task": handler.dataset_name,
        "train_samples": train.sample_count,
        "validation_samples": validation.sample_count if validation else 0,
        "runtime": {
            "effective_cpus": config.spec.runtime.cpus,
            "gpus": config.spec.runtime.gpus,
            "model_dtype": config.model_dtype,
        },
        "artifact_root": str(config.runs_dir),
        "config": config.serialized_config(),
    }
    if output_format == "json":
        print(json.dumps(report, sort_keys=True))
    else:
        print("FO smoke run: PASS")
        for key, value in report.items():
            if key != "status":
                print(f"  {key}: {value}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    config, operational = parse_arguments(argv)
    if operational.smoke_run:
        return _smoke_run(config, operational.output_format)
    is_primary = _is_primary_process_environment()
    enable_stdout = not config.disable_stdout and is_primary
    enable_library_output = config.enable_library_output and enable_stdout
    with _nccl_output_policy(enabled=enable_library_output):
        Logger.prepare_output(
            enable_stdout=enable_stdout,
            enable_library_output=enable_library_output,
        )
        try:
            run_pipeline(config)
        finally:
            Logger.close()
    return 0


def cli(argv: Sequence[str] | None = None) -> int:
    try:
        return main(argv)
    except (
        CLIArgumentError,
        ValidationError,
        ValueError,
        FileNotFoundError,
        OSError,
        RuntimeError,
    ) as exc:
        sys.stderr.write(f"{Path(sys.argv[0]).name}: configuration error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())
