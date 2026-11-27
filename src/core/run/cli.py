"""Standalone inspection CLI for local run artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print a run manifest, resolved configuration, or recent summaries.",
    )
    parser.add_argument("run", type=Path, help="Run directory.")
    parser.add_argument(
        "--section",
        choices=("manifest", "config", "summaries"),
        default="manifest",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=10,
        help="Iteration summaries to print.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run = args.run.expanduser().resolve()
    if args.section == "summaries":
        iterations = run / "iterations"
        if not iterations.is_dir():
            raise FileNotFoundError(f"Iterations directory does not exist: {iterations}")
        paths = sorted(iterations.glob("iteration_*/summary.json"))
        for path in paths[-args.tail :]:
            value = json.loads(path.read_text(encoding="utf-8"))
            print(json.dumps(value, sort_keys=True))
        return 0
    path = run / ("config.yaml" if args.section == "config" else "manifest.json")
    if args.section == "config":
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(value, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
