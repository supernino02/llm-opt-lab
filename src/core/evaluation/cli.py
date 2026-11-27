"""Evaluator selection arguments shared by every optimization pipeline."""

from __future__ import annotations

import argparse
from typing import Sequence

from src.core.catalog import EVALUATOR_REGISTRY, REWARD_REGISTRY, load_plugins


def registered_evaluator_names() -> str:
    return ", ".join(sorted(EVALUATOR_REGISTRY.keys() | REWARD_REGISTRY.keys())) or "none loaded"


def build_parser() -> argparse.ArgumentParser:
    load_plugins("src.tasks")
    parser = argparse.ArgumentParser(
        description="List registered evaluator plugins and runtime requirements.",
    )
    parser.add_argument(
        "evaluator",
        nargs="?",
        choices=sorted(EVALUATOR_REGISTRY.keys() | REWARD_REGISTRY.keys()),
        help="Show one evaluator; omit to list all.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    names = [args.evaluator] if args.evaluator else sorted(EVALUATOR_REGISTRY.keys() | REWARD_REGISTRY.keys())
    for name in names:
        if name in REWARD_REGISTRY:
            plugin = REWARD_REGISTRY[name]
            print(f'{name}: reward execution={plugin.execution}')
            continue
        evaluator_type = EVALUATOR_REGISTRY[name]
        features = sorted(evaluator_type.required_runtime_features)
        print(
            f"{name}: class={evaluator_type.__module__}.{evaluator_type.__name__} "
            f"runtime_features={','.join(features) or 'none'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
