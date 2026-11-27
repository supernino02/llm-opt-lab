"""Modular 2D and arbitrary-dimensional landscape exploration package."""

from __future__ import annotations

import sys
from pathlib import Path

SUBPLAN_ROOT = Path(__file__).resolve().parent.parent
REPOSITORY_ROOT = SUBPLAN_ROOT.parent
for path in (REPOSITORY_ROOT, SUBPLAN_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.core.catalog import load_plugins
from src.core.run.telemetry import Logger
from run import bootstrap
from run.landscape_configuration import (
    BasisSeed,
    DEFAULT_CONFIG_PATH,
    LandscapeEvaluationConfig,
    LandscapeExperimentConfig,
    LandscapeExperimentSpec,
    LandscapeGridConfig,
    LandscapeRuntime,
    LandscapeRuntimeConfig,
    LandscapeTaskConfig,
    LandscapeTensorConfig,
    SUBPLAN_ROOT,
    load_landscape_spec,
    normalize_basis_seeds,
    parse_seeds_from_basis,
)
from run.grid import (
    GridPoint,
    assemble_grid,
    build_grid,
    generate_snake_indices,
    partition_grid_points,
    select_block,
)
from run.perturbation import (
    point_terms,
    point_transaction,
    return_to_anchor_transaction,
    _reload_anchor_model,
)
from run.bootstrap import (
    _build_evaluator,
    _fixed_batches,
    _prepare_data,
    _request_width,
)
from run.evaluation import (
    _evaluate_grid,
    suppress_rollout_failure_warnings,
)
from run.executor import (
    build_parser,
    _output_directory,
    _smoke_run,
    run,
)
from run.__main__ import (
    cli,
    main,
)

__all__ = [
    "BasisSeed",
    "DEFAULT_CONFIG_PATH",
    "GridPoint",
    "LandscapeEvaluationConfig",
    "LandscapeExperimentConfig",
    "LandscapeExperimentSpec",
    "LandscapeGridConfig",
    "LandscapeRuntime",
    "LandscapeRuntimeConfig",
    "LandscapeTaskConfig",
    "LandscapeTensorConfig",
    "Logger",
    "SUBPLAN_ROOT",
    "_build_evaluator",
    "_evaluate_grid",
    "_fixed_batches",
    "_output_directory",
    "_prepare_data",
    "_reload_anchor_model",
    "_request_width",
    "assemble_grid",
    "bootstrap",
    "build_grid",
    "build_parser",
    "cli",
    "generate_snake_indices",
    "load_landscape_spec",
    "load_plugins",
    "main",
    "normalize_basis_seeds",
    "parse_seeds_from_basis",
    "partition_grid_points",
    "point_terms",
    "point_transaction",
    "return_to_anchor_transaction",
    "run",
    "select_block",
    "suppress_rollout_failure_warnings",
]
