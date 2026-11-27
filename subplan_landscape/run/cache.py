"""Reuse of the points of earlier landscapes, read from their dense grids (grid.npz).

`landscape.cache` lists earlier landscapes of the same configuration: run directories, basis directories, or
grid.npz files. Before a basis is evaluated, every grid point that one of them already holds is copied from its
grid.npz instead of being evaluated again. Typical uses: complete a hypersphere landscape into a hypercube one, which
evaluates only the corners, and merge the blocks of a landscape split over several jobs (landscape.block), which
evaluates only the center.

A cached landscape is used only if its configuration matches the current one, apart from the keys in IGNORED, if it
has the same grid axis, and if its basis has the same measured scales and parameter layout. The center is always
evaluated again, as a check, and its cached and new values are written to the basis metadata.
A copied point carries only what grid.npz stores: reward, duration, failure and error counts, component rewards.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from run.grid import GridPoint
from run.perturbation import point_terms

COMPONENT_PREFIX = "component_reward__"
# Dotted configuration keys (and their children) that may differ from those of the cached landscapes.
IGNORED = ("landscape.geometry", "landscape.cache", "landscape.basis_seeds", "landscape.block", "runtime")


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}{key}."))
        return flat
    return {prefix[:-1]: value}


def _comparable(config: Mapping[str, Any]) -> dict[str, Any]:
    flat = _flatten(json.loads(json.dumps(config)))
    return {key: value for key, value in flat.items()
            if not any(key == ignored or key.startswith(ignored + ".") for ignored in IGNORED)}


def _basis_directories(entry: Path) -> list[Path]:
    """Basis directories (holding grid.npz, metadata.json, subspace_basis.json) of a cache entry."""
    if entry.is_file():
        return [entry.parent]
    if (entry / "grid.npz").is_file():
        return [entry]
    for root in (entry / "artifacts" / "subplan_landscape", entry):
        found = sorted(path for path in root.glob("basis_*") if (path / "grid.npz").is_file())
        if found:
            return found
    raise ValueError(f"landscape.cache entry {entry} contains no grid.npz")


def _is_center(point: GridPoint) -> bool:
    return not any(float(value) != 0.0 for value in point.coordinates)


@dataclass
class CachedLandscape:
    directory: Path
    arrays: dict[str, np.ndarray]
    basis: dict[str, Any]

    def holds(self, indices: tuple[int, ...]) -> bool:
        return bool(np.isfinite(self.arrays["reward"][indices]))


@dataclass
class GridCache:
    landscapes: list[CachedLandscape] = field(default_factory=list)

    @classmethod
    def load(
        cls,
        entries: Sequence[str],
        basis_seeds: Sequence[int],
        axis: np.ndarray,
        config: Mapping[str, Any],
    ) -> "GridCache":
        """Read the cached landscapes of one basis, after checking their configuration and grid axis."""
        current = _comparable(config)
        landscapes = []
        for entry in entries:
            for directory in _basis_directories(Path(entry).expanduser().resolve()):
                metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
                if [int(seed) for seed in metadata["basis_seeds"]] != [int(seed) for seed in basis_seeds]:
                    continue
                cached = _comparable(yaml.safe_load((directory.parent / "config.yaml").read_text(encoding="utf-8")))
                differences = sorted(key for key in current.keys() | cached.keys() if current.get(key) != cached.get(key))
                if differences:
                    raise ValueError(
                        f"landscape.cache entry {directory} has a different configuration: "
                        + "; ".join(f"{key}: {cached.get(key)!r} cached, {current.get(key)!r} now" for key in differences)
                    )
                with np.load(directory / "grid.npz") as grid:
                    arrays = {name: grid[name] for name in grid.files}
                if arrays["axis"].shape != axis.shape or not np.allclose(arrays["axis"], axis, rtol=1e-12, atol=0.0):
                    raise ValueError(f"landscape.cache entry {directory} has a different grid axis.")
                basis = json.loads((directory / "subspace_basis.json").read_text(encoding="utf-8"))
                landscapes.append(CachedLandscape(directory, arrays, basis))
        return cls(landscapes)

    def check_basis(self, basis_info: Mapping[str, Any]) -> None:
        """The measured basis must be the one of the cached landscapes, or their points are elsewhere."""
        for landscape in self.landscapes:
            same = (
                [int(seed) for seed in landscape.basis["basis_seeds"]] == [int(seed) for seed in basis_info["basis_seeds"]]
                and landscape.basis.get("layout_fingerprint") == basis_info.get("layout_fingerprint")
                and np.allclose(landscape.basis["basis_scales"], basis_info["basis_scales"], rtol=1e-5, atol=0.0)
            )
            if not same:
                raise ValueError(f"landscape.cache entry {landscape.directory} was measured on a different basis.")

    def find(self, indices: tuple[int, ...]) -> CachedLandscape | None:
        return next((landscape for landscape in self.landscapes if landscape.holds(indices)), None)

    def split(self, grid_points: Sequence[GridPoint]) -> tuple[dict[int, CachedLandscape], list[GridPoint]]:
        """Points to copy (point_id -> cached landscape) and points to evaluate; the center is always evaluated."""
        cached: dict[int, CachedLandscape] = {}
        missing: list[GridPoint] = []
        for point in grid_points:
            landscape = None if _is_center(point) else self.find(tuple(point.indices))
            if landscape is None:
                missing.append(point)
            else:
                cached[point.point_id] = landscape
        return cached, missing

    @staticmethod
    def record(
        point: GridPoint,
        landscape: CachedLandscape,
        basis_seeds: Sequence[int],
        basis_scales: Sequence[float],
    ) -> dict[str, Any]:
        """A point of the cache, in the layout of the evaluated ones (with only the metrics that grid.npz keeps)."""
        indices = tuple(point.indices)
        arrays = landscape.arrays
        components = {
            name[len(COMPONENT_PREFIX):]: {"avg_reward": float(values[indices])}
            for name, values in arrays.items()
            if name.startswith(COMPONENT_PREFIX) and np.isfinite(values[indices])
        }
        return {
            "point": point.document(),
            "basis_terms": [
                {"seed": seed, "coefficient": coefficient}
                for seed, coefficient in point_terms(point, basis_seeds, basis_scales)
            ],
            "duration_s": float(arrays["duration_s"][indices]),
            "metrics": {
                "avg_reward": float(arrays["reward"][indices]),
                "components_telemetry": components,
                "evaluation_failure_count": int(arrays["evaluation_failure_count"][indices]),
                "evaluation_error_count": int(arrays["evaluation_error_count"][indices]),
            },
            "cached_from": str(landscape.directory),
        }

    def merge(
        self,
        grid_points: Sequence[GridPoint],
        cached: Mapping[int, CachedLandscape],
        evaluated: Sequence[Mapping[str, Any]],
        basis_seeds: Sequence[int],
        basis_scales: Sequence[float],
    ) -> list[dict[str, Any]]:
        """Copied and evaluated points, in the order of the grid."""
        by_id = {result["point"]["point_id"]: result for result in evaluated}
        return [
            self.record(point, cached[point.point_id], basis_seeds, basis_scales)
            if point.point_id in cached else by_id[point.point_id]
            for point in grid_points
        ]

    def summary(self, results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Provenance for the basis metadata, with the center evaluated again against its cached value."""
        check = None
        for result in results:
            point = result["point"]
            if any(float(value) != 0.0 for value in point["coordinates"]):
                continue
            indices = tuple(int(index) for index in point["indices"])
            landscape = self.find(indices)
            if landscape is not None:
                cached = float(landscape.arrays["reward"][indices])
                evaluated = float(result["metrics"]["avg_reward"])
                check = {
                    "cached": cached,
                    "evaluated": evaluated,
                    "difference": evaluated - cached,
                    "consistent": math.isclose(evaluated, cached, rel_tol=1e-4, abs_tol=1e-6),
                }
            break
        reused = sum("cached_from" in result for result in results)
        return {
            "sources": [str(landscape.directory) for landscape in self.landscapes],
            "reused_points": reused,
            "evaluated_points": len(results) - reused,
            "center_check": check,
        }
