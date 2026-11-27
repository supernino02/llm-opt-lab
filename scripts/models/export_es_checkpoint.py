#!/usr/bin/env python3
"""Export a native ES iteration checkpoint as a local Hugging Face model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.core.es_checkpoint_export import export_es_checkpoint  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Materialize a native ES checkpoint as a Hugging Face model."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    namespace = parser.parse_args(argv)
    output = export_es_checkpoint(namespace.checkpoint, namespace.output)
    print(json.dumps({"status": "ok", "model": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
