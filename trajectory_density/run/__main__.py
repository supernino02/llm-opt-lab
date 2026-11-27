"""python trajectory_density/run or python -m trajectory_density.run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pydantic import ValidationError
from trajectory_density.run.executor import build_parser, run


def main(argv=None):
    try:
        return run(build_parser().parse_intermixed_args(argv))
    except (ValidationError, ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"trajectory_density: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
