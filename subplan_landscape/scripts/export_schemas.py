#!/usr/bin/env python3
"""Write or verify the tracked landscape JSON Schema artifact.

This utility lives beside the configuration dashboard, while its output is kept
in configurations/schemas so consumers can inspect the public configuration
surface without importing or starting a pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def repository_root(start: Path) -> Path:
    """Locate the root of subplan_landscape."""
    for candidate in (start, *start.parents):
        if (candidate / "run" / "landscape_configuration.py").is_file():
            return candidate
    raise RuntimeError(f"could not locate repository root from {start}")


ROOT = repository_root(Path(__file__).resolve())
CODE_REFACTORED_ROOT = ROOT.parent
for path in (ROOT, CODE_REFACTORED_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run.landscape_configuration import LandscapeExperimentSpec



SCHEMA_ROOT = ROOT / "configurations" / "schemas"


def rendered(value: dict) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    mismatches = []
    
    schemas = {"landscape": LandscapeExperimentSpec.model_json_schema()}
    
    for name, schema in schemas.items():
        target = SCHEMA_ROOT / f"{name}.schema.json"
        expected = rendered(schema)
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != expected:
                mismatches.append(str(target.relative_to(ROOT)))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(expected, encoding="utf-8")
        print(target.relative_to(ROOT))
    if mismatches:
        parser.error("schema artifacts are stale: " + ", ".join(mismatches))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
