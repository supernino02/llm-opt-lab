"""Shared LoRA arguments and a standalone adapter-inspection CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from src.core.lora.adapters import (
    read_adapter_config,
    require_adapter_weights,
    validate_adapter_config,
)
from src.core.lora.fingerprint import (
    adapter_config_fingerprint,
    canonical_adapter_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and inspect an existing PEFT LoRA adapter.",
    )
    parser.add_argument("adapter", type=Path, help="Adapter directory.")
    parser.add_argument(
        "--canonical",
        action="store_true",
        help="Print the canonical checkpoint-compatibility representation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = read_adapter_config(args.adapter)
    validate_adapter_config(config)
    weights = require_adapter_weights(args.adapter)
    output = {
        "adapter": str(args.adapter.expanduser().resolve()),
        "weights": str(weights),
        "fingerprint": adapter_config_fingerprint(config),
        "config": canonical_adapter_config(config) if args.canonical else config,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
