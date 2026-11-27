"""Bounded seeds shared by repository-owned random streams."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


MAX_SEED_VALUE = 1_000_000


def draw_seed(rng: Any) -> int:
    """Draw one seed from the inclusive public seed domain."""
    return int(rng.integers(0, MAX_SEED_VALUE + 1))


def draw_unique_seeds(
    rng: Any,
    count: int,
    *,
    exclude: Iterable[int] = (),
) -> list[int]:
    """Draw distinct seeds outside an existing reserved set."""
    count = int(count)
    if count < 0:
        raise ValueError("seed count cannot be negative")
    seen = {int(seed) for seed in exclude}
    if any(seed < 0 or seed > MAX_SEED_VALUE for seed in seen):
        raise ValueError(f"excluded seeds must be in 0..{MAX_SEED_VALUE}")
    if count > MAX_SEED_VALUE + 1 - len(seen):
        raise ValueError(
            f"cannot draw {count} additional unique seeds from 0..{MAX_SEED_VALUE}"
        )
    seeds: list[int] = []
    while len(seeds) < count:
        seed = draw_seed(rng)
        if seed not in seen:
            seen.add(seed)
            seeds.append(seed)
    return seeds
