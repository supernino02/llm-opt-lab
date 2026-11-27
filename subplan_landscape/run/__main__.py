"""Command-line entry points for the landscape exploration pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

SUBPLAN_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SUBPLAN_ROOT.parent
for path in (REPOSITORY_ROOT, SUBPLAN_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pydantic import ValidationError

from src.core.errors import (
    TEMPORARY_FAILURE_EXIT_CODE,
    TransientRuntimeError,
)
from run.executor import build_parser, run


def main(argv=None) -> int:
    return run(build_parser().parse_intermixed_args(argv))


def cli(argv=None) -> int:
    try:
        return main(argv)
    except TransientRuntimeError as exc:
        sys.stderr.write(f"{Path(sys.argv[0]).name}: temporary runtime error: {exc}\n")
        return TEMPORARY_FAILURE_EXIT_CODE
    except (ValidationError, ValueError, OSError, RuntimeError) as exc:
        sys.stderr.write(f"{Path(sys.argv[0]).name}: configuration error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())
