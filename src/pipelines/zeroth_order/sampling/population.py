"""One population sampler composing pairing with an optional fixed subspace."""

from __future__ import annotations

import math

import numpy as np

from src.core.seeding import MAX_SEED_VALUE, draw_unique_seeds
from src.pipelines.zeroth_order.sampling.base import PopulationMember, Sampler, singleton_groups


_SUBSPACE_BASIS_STREAM = 0x53554253


def sampled_population_size(pairing: str, population_size: int) -> int:
    """Validate evaluation count and return the number of random member keys."""
    if pairing not in {"none", "mirrored", "mirrored_with_anchor"}:
        raise ValueError("pairing must be 'none', 'mirrored', or 'mirrored_with_anchor'")
    if type(population_size) is not int or population_size <= 0:
        raise ValueError("population_size must be a positive integer")
    if pairing == "mirrored_with_anchor":
        if population_size < 3 or population_size % 2 != 1:
            raise ValueError("mirrored_with_anchor requires an odd population_size >= 3")
        return population_size - 1
    if pairing == "mirrored" and population_size % 2:
        raise ValueError("Mirrored sampling requires an even population size.")
    return population_size


def resolve_subspace_basis_seeds(
    *,
    basis_size: int = 0,
    basis_seeds=(),
    global_seed: int = 0,
) -> tuple[int, ...]:
    """Resolve the fixed basis seed set without consuming the population RNG."""
    if isinstance(basis_size, bool) or not isinstance(basis_size, int):
        raise TypeError("Subspace basis size must be an integer.")
    if basis_size < 0 or basis_size > MAX_SEED_VALUE + 1:
        raise ValueError(
            f"Subspace basis size must be in 0..{MAX_SEED_VALUE + 1}."
        )
    raw_basis_seeds = tuple(basis_seeds)
    if any(
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
        for seed in raw_basis_seeds
    ):
        raise TypeError("Subspace basis seeds must contain only integers.")
    explicit = tuple(sorted(int(seed) for seed in raw_basis_seeds))
    if len(explicit) != len(set(explicit)):
        raise ValueError("Subspace basis seeds must be unique.")
    if any(seed < 0 or seed > MAX_SEED_VALUE for seed in explicit):
        raise ValueError(
            f"Subspace basis seeds must be in 0..{MAX_SEED_VALUE}."
        )
    if basis_size and explicit:
        raise ValueError(
            "Subspace basis size and explicit basis seeds are mutually exclusive."
        )
    if basis_size:
        basis_rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(global_seed), _SUBSPACE_BASIS_STREAM]
            )
        )
        explicit = tuple(sorted(draw_unique_seeds(basis_rng, basis_size)))
    return explicit


class PopulationSampler(Sampler):
    """Samples full-space or subspace members, optionally in mirrored pairs."""

    def __init__(
        self,
        *,
        pairing: str = "none",
        basis_size: int = 0,
        basis_seeds=(),
        basis_scales=(),
        global_seed: int = 0,
    ):
        super().__init__()
        pairing = str(pairing).strip().lower()
        sampled_population_size(pairing, {
            "none": 1, "mirrored": 2, "mirrored_with_anchor": 3,
        }.get(pairing, 1))
        explicit = resolve_subspace_basis_seeds(
            basis_size=basis_size,
            basis_seeds=basis_seeds,
            global_seed=global_seed,
        )
        scales = tuple(float(scale) for scale in basis_scales)
        if len(scales) != len(explicit):
            raise ValueError(
                "Subspace basis scales must align one-for-one with basis seeds."
            )
        if any(not math.isfinite(scale) or scale <= 0.0 for scale in scales):
            raise ValueError("Subspace basis scales must be positive and finite.")
        self._pairing = pairing
        self._basis_seeds = explicit
        self._basis_scales = scales
        if pairing == "mirrored_with_anchor":
            self._used_seeds.add(0)

    @property
    def pairing(self) -> str:
        return self._pairing

    @property
    def basis_seeds(self) -> tuple[int, ...]:
        return self._basis_seeds

    @property
    def basis_scales(self) -> tuple[float, ...]:
        return self._basis_scales

    @property
    def uses_subspace(self) -> bool:
        return bool(self._basis_seeds)

    def _subspace_member(self, key: int) -> PopulationMember:
        coefficients = np.random.default_rng(key).standard_normal(
            len(self._basis_seeds)
        )
        coefficients *= np.asarray(self._basis_scales)
        return PopulationMember(key, zip(self._basis_seeds, coefficients))

    def sample(self, rng, iteration, population_size):
        del iteration
        count = sampled_population_size(self._pairing, population_size)
        keys = sorted(self._unique_seeds(rng, count))
        population = [PopulationMember.anchor()] if self._pairing == "mirrored_with_anchor" else []
        stride = 1 if self._pairing == "none" else 2
        for index in range(0, len(keys), stride):
            primary_key = keys[index]
            primary = (
                self._subspace_member(primary_key)
                if self.uses_subspace
                else PopulationMember(primary_key, {primary_key: 1.0})
            )
            population.append(primary)
            if self._pairing != "none":
                population.append(PopulationMember(keys[index + 1], -primary.noise))
        return tuple(population)

    def groups(self, population):
        if self._pairing == "none":
            return singleton_groups(population)
        sampled_population_size(self._pairing, len(population))
        anchor_group = ()
        if self._pairing == "mirrored_with_anchor":
            if population[0] != PopulationMember.anchor():
                raise ValueError("mirrored_with_anchor requires the zero-noise anchor first")
            anchor_group = ((population[0],),)
            population = population[1:]
        return anchor_group + tuple(
            tuple(population[index:index + 2])
            for index in range(0, len(population), 2)
        )

    def basis_size(self, population_size):
        count = sampled_population_size(self._pairing, population_size)
        if self.uses_subspace:
            return len(self._basis_seeds)
        return count if self._pairing == "none" else count // 2
