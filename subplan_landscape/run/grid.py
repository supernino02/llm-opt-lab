"""Grid generation, continuous snake traversal, and lattice assembly."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class GridPoint:
    point_id: int
    row: int = 0
    column: int = 0
    x: float = 0.0
    y: float = 0.0
    indices: tuple[int, ...] = ()
    coordinates: tuple[float, ...] = ()

    def __post_init__(self):
        if not self.coordinates and (self.x != 0.0 or self.y != 0.0 or self.row != 0 or self.column != 0 or not self.indices):
            object.__setattr__(self, "coordinates", (self.x, self.y))
            object.__setattr__(self, "indices", (self.row, self.column))
        elif self.coordinates and not self.indices:
            object.__setattr__(self, "indices", (self.row, self.column))
        elif self.coordinates and self.indices:
            if len(self.coordinates) >= 1 and self.x == 0.0:
                object.__setattr__(self, "x", float(self.coordinates[0]))
            if len(self.coordinates) >= 2 and self.y == 0.0:
                object.__setattr__(self, "y", float(self.coordinates[1]))
            if len(self.indices) >= 1 and self.row == 0:
                object.__setattr__(self, "row", int(self.indices[0]))
            if len(self.indices) >= 2 and self.column == 0:
                object.__setattr__(self, "column", int(self.indices[1]))

    def document(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "row": self.row,
            "column": self.column,
            "x": self.x,
            "y": self.y,
            "indices": list(self.indices),
            "coordinates": list(self.coordinates),
        }


def generate_snake_indices(dimension: int, points_per_side: int) -> list[tuple[int, ...]]:
    """Generate lattice indices with consecutive Manhattan distance equal to one."""
    if dimension <= 0:
        return [()]
    if dimension == 1:
        return [(i,) for i in range(points_per_side)]
    if dimension == 2:
        res = []
        for row in range(points_per_side):
            columns = range(points_per_side) if row % 2 == 0 else range(points_per_side - 1, -1, -1)
            for col in columns:
                res.append((row, col))
        return res
    prev = generate_snake_indices(dimension - 1, points_per_side)
    res = []
    for step_idx, sub_idx in enumerate(prev):
        coords = range(points_per_side) if step_idx % 2 == 0 else range(points_per_side - 1, -1, -1)
        for c in coords:
            res.append(sub_idx + (c,))
    return res


def build_grid(
    total_length: float,
    points_per_side: int,
    dimension: int = 2,
    geometry: str = "hypersphere",
) -> tuple[np.ndarray, tuple[GridPoint, ...]]:
    if not math.isfinite(total_length) or total_length <= 0.0:
        raise ValueError("total_length must be positive and finite.")
    if points_per_side < 3 or points_per_side % 2 == 0:
        raise ValueError("points_per_side must be an odd integer of at least three.")
    if dimension <= 0:
        raise ValueError("dimension must be a positive integer.")
    if geometry not in ("hypersphere", "hypercube"):
        raise ValueError(f"Unknown geometry {geometry!r}; must be 'hypersphere' or 'hypercube'.")

    axis = np.linspace(
        -total_length / 2.0,
        total_length / 2.0,
        points_per_side,
        dtype=np.float64,
    )
    axis[points_per_side // 2] = 0.0
    radius_sq = (total_length / 2.0) ** 2 * (1.0 + 1e-7)

    snake_indices = generate_snake_indices(dimension, points_per_side)
    points = []
    point_id = 0
    for idx_tuple in snake_indices:
        coords = tuple(float(axis[i]) for i in idx_tuple)
        if geometry == "hypersphere" and sum(c * c for c in coords) > radius_sq:
            continue
        points.append(
            GridPoint(
                point_id=point_id,
                row=idx_tuple[0] if len(idx_tuple) > 0 else 0,
                column=idx_tuple[1] if len(idx_tuple) > 1 else (idx_tuple[0] if idx_tuple else 0),
                x=coords[0] if len(coords) > 0 else 0.0,
                y=coords[1] if len(coords) > 1 else 0.0,
                indices=idx_tuple,
                coordinates=coords,
            )
        )
        point_id += 1
    return axis, tuple(points)


def partition_grid_points(
    points: Sequence[GridPoint],
    num_engines: int,
) -> tuple[tuple[GridPoint, ...], ...]:
    """Split the continuous snake into balanced contiguous engine-local slices."""
    if num_engines <= 0:
        raise ValueError("num_engines must be greater than zero.")
    packed = tuple(points)
    base_size, remainder = divmod(len(packed), num_engines)
    slices = []
    start = 0
    for engine_index in range(num_engines):
        size = base_size + (engine_index < remainder)
        stop = start + size
        slices.append(packed[start:stop])
        start = stop
    return tuple(slices)


def select_block(
    points: Sequence[GridPoint],
    index: int,
    count: int,
) -> tuple[GridPoint, ...]:
    """Block `index` of `count` balanced contiguous slices of the snake, preceded by the center if it lies elsewhere.

    The blocks of a grid are disjoint and cover it exactly once, apart from the center, which every block evaluates
    so that the separate jobs of one landscape can be checked against each other.
    """
    if count <= 0 or not 0 <= index < count:
        raise ValueError(f"block index {index} must lie in [0, {count}).")
    block = partition_grid_points(points, count)[index]
    center = next((point for point in points if not any(float(value) != 0.0 for value in point.coordinates)), None)
    if center is not None and center not in block:
        block = (center,) + block
    return block


def assemble_grid(
    points: Sequence[Mapping[str, Any]],
    points_per_side: int,
) -> dict[str, np.ndarray]:
    if not points:
        raise ValueError("Cannot assemble grid from empty points.")
    sample_pt = points[0]["point"]
    if "indices" in sample_pt and sample_pt["indices"]:
        dimension = len(sample_pt["indices"])
    elif "coordinates" in sample_pt and sample_pt["coordinates"]:
        dimension = len(sample_pt["coordinates"])
    else:
        dimension = 2

    shape = (points_per_side,) * dimension
    reward = np.full(shape, np.nan, dtype=np.float64)
    duration = np.full(shape, np.nan, dtype=np.float64)
    failures = np.zeros(shape, dtype=np.int64)
    errors = np.zeros(shape, dtype=np.int64)
    component_names = sorted({
        name
        for result in points
        for name in result["metrics"].get("components_telemetry", {})
    })
    components = {
        name: np.full(shape, np.nan, dtype=np.float64)
        for name in component_names
    }

    for result in points:
        point = result["point"]
        if "indices" in point and point["indices"]:
            idx = tuple(int(i) for i in point["indices"])
        else:
            idx = (int(point["row"]), int(point["column"]))
        metrics = result["metrics"]
        reward[idx] = float(metrics.get("avg_reward", 0.0))
        duration[idx] = float(result["duration_s"])
        failures[idx] = int(metrics.get("evaluation_failure_count", 0))
        errors[idx] = int(metrics.get("evaluation_error_count", 0))
        for name, output in metrics.get("components_telemetry", {}).items():
            components[name][idx] = float(output.get("avg_reward", 0.0))

    arrays = {
        "reward": reward,
        "duration_s": duration,
        "evaluation_failure_count": failures,
        "evaluation_error_count": errors,
    }
    for name, values in components.items():
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        arrays[f"component_reward__{safe_name}"] = values
    return arrays
