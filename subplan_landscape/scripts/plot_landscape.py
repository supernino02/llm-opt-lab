#!/usr/bin/env python3
"""Plot the reward grid(s) of a subplan_landscape run (any dimension).

Thin wrapper around ``landscape_runs.py``; ``render_landscape_plot`` is kept
for ``run/executor.py``, which calls it after each 2D basis. For indexing,
overviews and multi-basis runs prefer::

    python subplan_landscape/scripts/landscape_runs.py plot RUN [--per-basis]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from landscape_runs import plot_grid  # noqa: E402


def resolve_grid_paths(target: Path) -> list[Path]:
    """grid.npz files for a run dir, artifacts dir, basis dir or grid file."""
    target = target.expanduser().resolve()
    if target.is_file() and target.name.endswith(".npz"):
        return [target]
    for root in (target, target / "artifacts" / "subplan_landscape"):
        if not root.is_dir():
            continue
        candidates = [root / "grid.npz"] if (root / "grid.npz").is_file() else []
        candidates += sorted(
            root.glob("basis_*/grid.npz"),
            key=lambda p: int(p.parent.name.rpartition("_")[2] or 0),
        )
        if candidates:
            return candidates
    raise FileNotFoundError(f"Could not locate grid.npz under {target}")


def render_landscape_plot(
    grid_path: Path,
    output_path: Path | None = None,
    *,
    metric: str = "reward",
    title: str | None = None,
    cmap: str = "viridis",
) -> Path:
    import numpy as np

    grid_path = Path(grid_path)
    with np.load(grid_path, allow_pickle=False) as npz:
        grid = {key: npz[key] for key in npz.files}
    output = Path(output_path) if output_path else grid_path.with_name("landscape.png")
    return plot_grid(grid, output, metric=metric, title=title, cmap=cmap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="run directory, basis directory, or grid.npz")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metric", type=str, default="reward")
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--cmap", type=str, default="viridis")
    args = parser.parse_args()

    grid_paths = resolve_grid_paths(args.run_dir)
    for grid_path in grid_paths:
        out = args.output
        if out is not None and len(grid_paths) > 1:
            out = out.with_name(f"{out.stem}_{grid_path.parent.name}{out.suffix}")
        print(render_landscape_plot(grid_path, out, metric=args.metric, title=args.title, cmap=args.cmap))


if __name__ == "__main__":
    main()
