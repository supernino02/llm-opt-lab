"""Seeded-noise algebra and the sampler contract shared by all ZO samplers.

The names in this module deliberately separate three different ideas:

* :class:`NoiseCombination` is only seed/coefficient algebra;
* :class:`PopulationMember` gives one sampled combination an evaluation key;
* :class:`Perturbation` is an ordered, persistable sequence of committed model steps.

That separation is what makes a checkpoint readable: a committed model is the previous
model plus the linear combination recorded by one :class:`PerturbationStep`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from src.pipelines.zeroth_order.operators import OperatorReference

from src.core.seeding import draw_unique_seeds


ZERO_COEFFICIENT_THRESHOLD = 1e-12


class FrozenTerms(Mapping[int, float]):
    """Small immutable, hashable, and picklable mapping of basis coefficients."""

    __slots__ = ("_items",)

    def __init__(self, terms=()):
        source = terms.items() if isinstance(terms, Mapping) else terms
        merged: dict[int, float] = {}
        for raw_seed, raw_coefficient in source:
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, (int, np.integer)):
                raise TypeError("Noise basis seeds must be integers.")
            seed = int(raw_seed)
            coefficient = float(raw_coefficient)
            if not math.isfinite(coefficient):
                raise ValueError("Noise coefficients must be finite.")
            merged[seed] = merged.get(seed, 0.0) + coefficient
        object.__setattr__(
            self,
            "_items",
            tuple(
                (seed, coefficient)
                for seed, coefficient in sorted(merged.items())
                if abs(coefficient) > ZERO_COEFFICIENT_THRESHOLD
            ),
        )

    def __setattr__(self, name, value) -> None:
        del name, value
        raise AttributeError("Noise terms are immutable.")

    def __getitem__(self, key: int) -> float:
        key = int(key)
        for seed, coefficient in self._items:
            if seed == key:
                return coefficient
        raise KeyError(key)

    def __iter__(self) -> Iterator[int]:
        return (seed for seed, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(self._items)

    def __reduce__(self):
        return type(self), (self._items,)

    def items(self):
        return self._items

    def __repr__(self) -> str:
        return repr(dict(self._items))


@dataclass(frozen=True)
class NoiseCombination:
    """A linear combination of deterministic seeded Gaussian vectors."""

    terms: Mapping[int, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", FrozenTerms(self.terms))

    @classmethod
    def zero(cls) -> "NoiseCombination":
        return cls({})

    def __bool__(self) -> bool:
        return bool(self.terms)

    def __neg__(self) -> "NoiseCombination":
        return NoiseCombination((seed, -value) for seed, value in self.terms.items())

    def __add__(self, other: "NoiseCombination") -> "NoiseCombination":
        if not isinstance(other, NoiseCombination):
            return NotImplemented
        return NoiseCombination(tuple(self.terms.items()) + tuple(other.terms.items()))

    def __sub__(self, other: "NoiseCombination") -> "NoiseCombination":
        if not isinstance(other, NoiseCombination):
            return NotImplemented
        return self + (-other)

    def __mul__(self, coefficient: float) -> "NoiseCombination":
        coefficient = float(coefficient)
        if not math.isfinite(coefficient):
            raise ValueError("Noise coefficients must be finite.")
        return NoiseCombination(
            (seed, coefficient * value) for seed, value in self.terms.items()
        )

    def __rmul__(self, coefficient: float) -> "NoiseCombination":
        return self * coefficient


@dataclass(frozen=True)
class PopulationMember:
    """One population identity and its seeded-noise combination."""

    key: int
    noise: NoiseCombination | Mapping[int, float]

    def __post_init__(self) -> None:
        if isinstance(self.key, bool) or not isinstance(self.key, (int, np.integer)):
            raise TypeError("Population member keys must be integers.")
        noise = (
            self.noise
            if isinstance(self.noise, NoiseCombination)
            else NoiseCombination(self.noise)
        )
        object.__setattr__(self, "key", 0 if not noise else int(self.key))
        object.__setattr__(self, "noise", noise)

    @property
    def terms(self) -> FrozenTerms:
        """The compact source form used by telemetry and worker RPC payloads."""
        return self.noise.terms

    @classmethod
    def anchor(cls) -> "PopulationMember":
        return cls(0, NoiseCombination.zero())

    def __neg__(self) -> "PopulationMember":
        return PopulationMember(self.key, -self.noise)

    def __add__(self, other: "PopulationMember") -> "PopulationMember":
        if not isinstance(other, PopulationMember):
            return NotImplemented
        key = other.key if not self.noise else self.key
        return PopulationMember(key, self.noise + other.noise)

    def __sub__(self, other: "PopulationMember") -> "PopulationMember":
        if not isinstance(other, PopulationMember):
            return NotImplemented
        return self + (-other)


@dataclass(frozen=True)
class PerturbationStep:
    """An additive transition scaled by a state variable or its reciprocal."""

    source_iteration: int
    terms: NoiseCombination | Mapping[int, float]
    scale: str | None = None
    state_timing: str = field(kw_only=True)
    state_coefficient: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if (
            isinstance(self.source_iteration, bool)
            or not isinstance(self.source_iteration, (int, np.integer))
            or int(self.source_iteration) < 0
        ):
            raise ValueError("source_iteration must be a non-negative integer.")
        OperatorReference.parse(self.scale)
        if self.state_timing not in ("before", "after"):
            raise ValueError("state_timing must be 'before' or 'after'")
        if self.state_timing == "after" and self.scale is None:
            raise ValueError("An after-state step requires a named model operator")
        terms = (
            self.terms.terms
            if isinstance(self.terms, NoiseCombination)
            else self.terms
        )
        object.__setattr__(self, "source_iteration", int(self.source_iteration))
        object.__setattr__(self, "terms", FrozenTerms(terms))
        if self.state_coefficient is not None:
            if self.terms or self.scale is None or OperatorReference.parse(self.scale).inverse:
                raise ValueError("A state direction needs a direct named operator and no noise terms")
            if not math.isfinite(self.state_coefficient):
                raise ValueError("State direction coefficient must be finite")

    @property
    def scale_variable(self) -> str | None:
        """Persistent state used by either direct or inverse scaling."""
        return OperatorReference.parse(self.scale).name

    @property
    def noise(self) -> NoiseCombination:
        return NoiseCombination(self.terms)

    @property
    def target_iteration(self) -> int:
        return self.source_iteration + 1

    def to_document(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "source_iteration": self.source_iteration,
            "scale": self.scale,
            "state_timing": self.state_timing,
            "state_coefficient": self.state_coefficient,
            "terms": {
                str(seed): coefficient for seed, coefficient in self.terms.items()
            },
        }
        return document

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "PerturbationStep":
        if not isinstance(document, Mapping):
            raise TypeError("Each perturbation step must be a JSON object.")
        allowed = {"source_iteration", "scale", "terms", "state_timing", "state_coefficient"}
        unknown = sorted(set(document) - allowed)
        if unknown:
            raise ValueError(f"Unknown perturbation step field(s): {', '.join(unknown)}.")
        missing = allowed - set(document)
        if missing:
            raise ValueError(f"Missing perturbation step field(s): {', '.join(sorted(missing))}.")
        terms = document["terms"]
        if not isinstance(terms, Mapping):
            raise TypeError("Perturbation step terms must be a JSON object.")
        parsed_terms = []
        for seed, coefficient in terms.items():
            if isinstance(seed, str):
                try:
                    seed = int(seed)
                except ValueError as exc:
                    raise ValueError(f"Noise seed {seed!r} is not an integer.") from exc
            parsed_terms.append((seed, coefficient))
        return cls(
            source_iteration=document["source_iteration"],
            scale=document["scale"],
            terms=parsed_terms,
            state_timing=document["state_timing"],
            state_coefficient=document["state_coefficient"],
        )


@dataclass(frozen=True)
class Perturbation:
    """One or more ordered, contiguous committed model transitions."""

    steps: Sequence[PerturbationStep]

    def __post_init__(self) -> None:
        steps = tuple(self.steps)
        if not steps:
            raise ValueError("A perturbation must contain at least one step.")
        if not all(isinstance(step, PerturbationStep) for step in steps):
            raise TypeError("Perturbation steps must be PerturbationStep values.")
        for previous, current in zip(steps, steps[1:]):
            if current.source_iteration != previous.target_iteration:
                raise ValueError(
                    "Perturbation steps must be ordered and contiguous: "
                    f"iteration {previous.source_iteration} must be followed by "
                    f"{previous.target_iteration}, not {current.source_iteration}."
                )
        object.__setattr__(self, "steps", steps)

    @classmethod
    def single(cls, step: PerturbationStep) -> "Perturbation":
        return cls((step,))

    @property
    def source_iteration(self) -> int:
        return self.steps[0].source_iteration

    @property
    def target_iteration(self) -> int:
        return self.steps[-1].target_iteration

    def __iter__(self):
        return iter(self.steps)

    def __len__(self) -> int:
        return len(self.steps)

    def then(self, other: "Perturbation") -> "Perturbation":
        if not isinstance(other, Perturbation):
            raise TypeError("Can only compose another Perturbation.")
        return Perturbation(self.steps + other.steps)

    def __add__(self, other: "Perturbation") -> "Perturbation":
        return self.then(other)

    def to_document(self) -> list[dict[str, Any]]:
        """Returns the intentionally versionless top-level JSON array."""
        return [step.to_document() for step in self.steps]

    @classmethod
    def from_document(cls, document: Any) -> "Perturbation":
        if not isinstance(document, list):
            raise TypeError("A perturbation document must be a top-level JSON array.")
        return cls(tuple(PerturbationStep.from_document(item) for item in document))


class Sampler(ABC):
    """Creates population members without consuming data-seed RNG draws."""

    group_size = 1

    def __init__(self) -> None:
        self._used_seeds: set[int] = set()

    def _unique_seeds(self, rng: np.random.Generator, count: int) -> list[int]:
        seeds = draw_unique_seeds(rng, count, exclude=self._used_seeds)
        self._used_seeds.update(seeds)
        return seeds

    @abstractmethod
    def sample(
        self,
        rng: np.random.Generator,
        iteration: int,
        population_size: int,
    ) -> tuple[PopulationMember, ...]:
        """Samples members; ``iteration`` is the actual per-iteration seed."""

    @abstractmethod
    def groups(
        self,
        population: tuple[PopulationMember, ...],
    ) -> tuple[tuple[PopulationMember, ...], ...]:
        """Returns consecutive, indivisible scheduling groups."""

    @abstractmethod
    def basis_size(self, population_size: int) -> int:
        """Returns the number of distinct basis streams used by a population."""


def singleton_groups(
    population: tuple[PopulationMember, ...],
) -> tuple[tuple[PopulationMember, ...], ...]:
    return tuple((member,) for member in population)
