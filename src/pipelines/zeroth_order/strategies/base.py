"""Small, explicit facade shared by all evolution strategies.

A strategy now describes an iteration in controller-friendly terms:

``prepare -> weigh -> update``

The resulting :class:`EvolutionUpdate` says two independent things. ``model`` is the
linear seeded-noise perturbation that is sufficient to reconstruct the next model;
``optimizer`` is an optional streaming state transition; ``global_replacements``
commits Python objects or tensors once after the iteration. Workers execute both during
the same seeded-noise traversal, so adaptive strategies do not regenerate noise twice.

For one model coordinate, let ``theta`` be its current value, ``sigma`` its
exploration scale, and ``epsilon_j`` member ``j``'s realized seeded noise. Exploration
forms ``theta_j = theta + sigma * epsilon_j``. The strategy then commits
``theta' = theta + a * sum_j(w_j * epsilon_j)``. The stored scalar seed coefficients
``w_j`` contain normalization and learning-rate factors. ``model_scale = name``
applies that variable's declared operator; ``model_scale = "inv(name)"`` applies its
inverse. Dense operators use a linear solve without allocating an inverse matrix. ``None`` leaves the
direction unscaled. The step explicitly selects before- or after-update state,
which must be nonzero for inverse scaling. Adaptive strategies update state
during that same pass.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
from types import MappingProxyType
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from src.pipelines.zeroth_order.operators import OperatorReference
from src.pipelines.zeroth_order.state_values import encode_value

from src.pipelines.zeroth_order.sampling import (
    NoiseCombination,
    PerturbationStep,
    PopulationMember,
)


def _constant_direction(direction: NoiseCombination, iteration: int) -> NoiseCombination:
    return direction


def _decayed_direction(
    direction: NoiseCombination, iteration: int, *, decay: float
) -> NoiseCombination:
    return direction * decay**iteration


def learning_rate_schedule(decay: float):
    """Choose once; constant learning rates do no coefficient multiplication."""
    if not np.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError("learning_rate_decay must be finite and in (0, 1].")
    return (
        _constant_direction
        if decay == 1
        else partial(_decayed_direction, decay=decay)
    )


class StateScope(Enum):
    """How one persistent optimizer variable relates to the evolved tensors."""

    GLOBAL = "global"
    PER_TENSOR = "per_tensor"


@dataclass(frozen=True)
class StateVariable:
    """One persistent value required to explore or advance the ZO optimizer.

    ``setting`` names the positive configured value used for ordinary initialization.
    ``initializer`` constructs arbitrary structured values. Set ``model_derived``
    when initialization reads model values rather than only their metadata.
    ``initial_value`` declares a model-independent scalar, including sentinel values.
    ``dtype`` optionally preserves a slot's precision independently of state_dtype.
    """

    name: str
    scope: StateScope
    setting: str | None = None
    initializer: Callable[["Birth"], Any] | None = None
    initial_value: float | None = None
    dtype: torch.dtype | None = None
    operator: Any = None
    model_derived: bool = False
    estimate_bytes: Callable[["Birth"], int] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"State variable name {self.name!r} must be an identifier.")
        if not isinstance(self.scope, StateScope):
            raise TypeError("State variable scope must be a StateScope.")
        if self.setting is not None and not self.setting.isidentifier():
            raise ValueError("A state initializer setting must be an identifier.")
        if self.initializer is not None and not callable(self.initializer):
            raise TypeError("A state variable initializer must be callable.")
        if sum(value is not None for value in (
            self.setting, self.initializer, self.initial_value,
        )) != 1:
            raise ValueError(
                "A state variable must declare exactly one setting, initializer, or initial_value."
            )
        if self.initial_value is not None:
            if self.scope is not StateScope.GLOBAL or np.isnan(float(self.initial_value)):
                raise ValueError("initial_value must be a non-NaN scalar.")
        if self.dtype is not None and (
            not isinstance(self.dtype, torch.dtype) or not self.dtype.is_floating_point
        ):
            raise TypeError("A state variable dtype must be a floating torch dtype.")
        if self.operator is not None and (
            not isinstance(getattr(self.operator, "name", None), str)
            or not callable(getattr(self.operator, "apply", None))
        ):
            raise TypeError("An operator adapter needs a stable name and apply method")


@dataclass(frozen=True)
class Birth:
    """Context supplied once when a persistent state value is born."""

    theta: torch.Tensor
    tensor_index: int
    settings: Mapping[str, float] | None = None
    block_widths: tuple[int, ...] = ()
    state_dtype: torch.dtype = torch.float32
    owner: int | None = None
    tensor_indices: tuple[int, ...] = ()
    logical_shapes: tuple[tuple[int, ...], ...] = ()

    def setting(self, name: str) -> float:
        if self.settings is None:
            raise RuntimeError("This birth context has no strategy settings.")
        try:
            return float(self.settings[name])
        except KeyError as exc:
            raise ValueError(f"No strategy setting named {name!r}.") from exc


@dataclass(frozen=True)
class EvolutionStateSnapshot:
    """Resident, transferable values for every stored optimizer variable."""

    slots: Dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.slots, dict):
            raise TypeError("An evolution state snapshot must map names to values.")
        encode_value(self.slots)

    def value_for(self, name: str) -> Any:
        try:
            return self.slots[name]
        except KeyError as exc:
            raise KeyError(f"This state snapshot has no value named {name!r}.") from exc


class EvolutionState:
    """One model chunk's state views, exposed by attribute (for example ``state.sigma``)."""

    __slots__ = ("_values",)

    def __init__(self, values: Dict[str, Any]):
        object.__setattr__(self, "_values", values)

    def __getattr__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, "_values")[name]
        except KeyError as exc:
            raise AttributeError(f"No state variable named {name!r} is declared.") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        del name, value
        raise AttributeError("Update state contents in place instead of replacing them.")


@dataclass(frozen=True)
class Population:
    """The sampled population and sparse scalar influences; omitted members weigh zero."""

    members: Sequence[PopulationMember]
    weights: Mapping[int, float]

    def __post_init__(self) -> None:
        members = tuple(self.members)
        if not all(isinstance(member, PopulationMember) for member in members):
            raise TypeError("Population entries must be PopulationMember values.")
        keys = tuple(member.key for member in members)
        if len(keys) != len(set(keys)):
            raise ValueError("Population member keys must be unique.")
        normalized = {int(key): float(value) for key, value in self.weights.items()}
        if not set(normalized).issubset(keys):
            raise ValueError("Population weights must refer to sampled member keys.")
        if any(not np.isfinite(value) for value in normalized.values()):
            raise ValueError("Population weights must be finite.")
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "weights", normalized)

    def direction(self) -> NoiseCombination:
        direction = NoiseCombination.zero()
        for member in self.members:
            weight = self.weight_for(member)
            if weight:
                direction += member.noise * weight
        return direction

    def weight_for(self, member: PopulationMember) -> float:
        return self.weights.get(member.key, 0.0)


@dataclass(frozen=True)
class OptimizerChunkContext:
    """Views and coordinates available to each optimizer hook for one model chunk."""

    theta: torch.Tensor
    state: EvolutionState
    tensor_index: int
    start: int
    buffer_dtype: torch.dtype = torch.float32
    owner: int = 0
    block_index: int = 0
    counts: torch.Tensor | None = None

    def aligned(self, name):
        """Explicit parameter-coordinate view of a tensor-owned value."""
        return getattr(self.state, name).reshape(-1).narrow(
            0, self.start, self.theta.numel()).view(self.theta.shape)


class OptimizerUpdate(ABC):
    """Streaming optimizer transition sharing the model perturbation's noise pass."""

    supports_coordinate_sharing = False
    requires_memberwise_noise = True
    updated_state_variables: Tuple[str, ...] = ()
    update_boundary = "block"

    def begin_owner(self, context):
        """Owner-boundary strategies may allocate a compact cross-block accumulator."""
        return self.begin_chunk(context)

    def end_owner(self, context, scratch):
        self.end_chunk(context, scratch)

    def __init__(self, weights: Mapping[int, float]):
        normalized = {int(key): float(value) for key, value in weights.items()}
        if any(not np.isfinite(value) for value in normalized.values()):
            raise ValueError("Optimizer weights must be finite.")
        updated = tuple(self.updated_state_variables)
        if len(updated) != len(set(updated)) or any(
            not isinstance(name, str) or not name.isidentifier()
            for name in updated
        ):
            raise TypeError(
                "Optimizer updated_state_variables must contain unique identifiers."
            )
        self.weights = normalized

    def weight_for(self, member: PopulationMember) -> float:
        try:
            return self.weights[member.key]
        except KeyError as exc:
            raise ValueError(
                f"Optimizer update has no weight for population key {member.key}."
            ) from exc

    @abstractmethod
    def begin_chunk(self, context: OptimizerChunkContext) -> Any:
        """Creates bounded scratch state before members are observed."""

    @abstractmethod
    def observe_member(
        self,
        context: OptimizerChunkContext,
        scratch: Any,
        member: PopulationMember,
        weight: float,
        epsilon: torch.Tensor,
    ) -> None:
        """Consumes one *realized member* noise tensor (including subspace terms)."""

    @abstractmethod
    def end_chunk(self, context: OptimizerChunkContext, scratch: Any) -> None:
        """Commits the persistent-state transition after every member was observed."""


@dataclass(frozen=True)
class EvolutionUpdate:
    """The model transition and optional same-pass optimizer transition for one step."""

    model: PerturbationStep
    optimizer: OptimizerUpdate | None = None
    global_replacements: Mapping[str, Any] = field(default_factory=dict)

    @property
    def updated_state_variables(self):
        return tuple(dict.fromkeys((
            *(() if self.optimizer is None else self.optimizer.updated_state_variables),
            *self.global_replacements,
        )))

    def __post_init__(self) -> None:
        if not isinstance(self.model, PerturbationStep):
            raise TypeError("EvolutionUpdate.model must be a PerturbationStep.")
        if self.optimizer is not None and not isinstance(self.optimizer, OptimizerUpdate):
            raise TypeError("EvolutionUpdate.optimizer must be an OptimizerUpdate or None.")
        if not isinstance(self.global_replacements, Mapping):
            raise TypeError("EvolutionUpdate.global_replacements must be a mapping.")
        encode_value(dict(self.global_replacements))


class EvolutionStrategy(ABC):
    """Readable strategy facade; workers own all tensor traversal and storage mechanics."""

    strategy_name = None
    requires_memberwise_noise = False
    state_spec: Tuple[StateVariable, ...] = ()
    setting_defaults: Mapping[str, Optional[float]] = {}
    exploration_scale: str | None = "sigma"
    model_scale: str | None = None
    model_state_timing = "before"
    # Whole-parameter reductions reserve their workspace independently of chunk_size.
    full_tensor_execution = False

    def validate_configuration(self, spec) -> None:
        """Reject incompatible run settings before allocating model workers."""

    def validate_layout(self, layout) -> None:
        """Reject incompatible tensor geometry before allocating strategy state."""

    def block_width(self, shape, budget):
        """Resolve an execution width within the memory budget."""
        return budget

    def validate_gaussian_pair(self, spec, *, pairing, population_size) -> None:
        """Common configuration contract for one-direction paper strategies."""
        sampling = spec.algorithm.sampling
        if sampling.pairing != pairing or spec.algorithm.common.population_size != population_size:
            raise ValueError(
                f"{self.strategy_name} requires pairing={pairing} and population_size={population_size}")
        if sampling.subspace.dimension:
            raise ValueError(f"{self.strategy_name} requires full-space Gaussian sampling")
        if spec.runtime.noise_generation not in ("cpu", "device"):
            raise ValueError(f"{self.strategy_name} requires native Gaussian noise (cpu or device)")
        if spec.tensors.indexing != "identity":
            raise ValueError(f"{self.strategy_name} requires identity tensor indexing")

    def extra_workspace_bytes(self, births) -> int:
        """Additional scratch for custom block/owner accumulators, beyond standard buffers."""
        return 0

    def __init__(self, **configured: float):
        declared = dict(self.setting_defaults)
        unknown = sorted(set(configured) - set(declared))
        if unknown:
            raise ValueError(
                f"{type(self).__name__} declares no setting named "
                f"{', '.join(unknown)}; it takes {', '.join(declared) or 'none'}."
            )
        settings = {}
        for name, default in declared.items():
            value = configured.get(name, default)
            if value is None:
                raise ValueError(f"{type(self).__name__} requires a value for {name}.")
            value = float(value)
            #NB this was <= but it made no sense
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be greater than zero and finite.")
            settings[name] = value
        self._configured_settings = dict(settings)
        self._settings = settings
        self._schedule_direction = learning_rate_schedule(
            settings.get("learning_rate_decay", 1.0)
        )
        for expression in (self.exploration_scale, self.model_scale):
            reference = OperatorReference.parse(expression)
            if reference.name is not None and self.declared_variable(reference.name).operator is None:
                raise TypeError(f"Scale variable {reference.name!r} needs an explicit operator adapter")
        declared_names = [variable.name for variable in self.state_spec]
        if len(declared_names) != len(set(declared_names)):
            raise TypeError(f"{type(self).__name__} declares duplicate state variables.")

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        """Describe strategy-specific hyperparams to include in the run name."""
        return {}

    @classmethod
    def setting_names(cls) -> Tuple[str, ...]:
        """Configuration keys accepted by this strategy."""
        return tuple(cls.setting_defaults)

    @property
    def settings(self) -> Mapping[str, float]:
        """Read-only view of the current values, including the last scheduled rate."""
        return MappingProxyType(self._settings)

    def setting(self, name: str) -> float:
        """Read a current setting without changing it."""
        try:
            return self._settings[name]
        except KeyError as exc:
            raise ValueError(f"{type(self).__name__} declares no setting {name!r}.") from exc

    def configured_setting(self, name: str) -> float:
        """Read the configured value before automatic scheduling."""
        try:
            return self._configured_settings[name]
        except KeyError as exc:
            raise ValueError(f"{type(self).__name__} declares no setting {name!r}.") from exc

    def set_setting(self, name: str, value: float) -> None:
        """Let strategy code change a setting; readers receive a read-only view.

        Strategies validate their own domain constraints before calling this.
        Explicit changes replace both configured and current values. Scheduling
        only resolves the current learning rate in ``model_step``.
        """
        self.setting(name)
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        if name == "learning_rate_decay":
            self._schedule_direction = learning_rate_schedule(value)
        self._configured_settings[name] = value
        self._settings[name] = value

    @classmethod
    def state_schema(cls) -> Tuple[Tuple[str, str, str | None], ...]:
        return tuple((v.name, v.scope.value,
                      None if v.operator is None else v.operator.name) for v in cls.state_spec)

    @classmethod
    def per_tensor_slot_count(cls) -> int:
        return sum(
            variable.scope is StateScope.PER_TENSOR for variable in cls.state_spec
        )

    @classmethod
    def declared_variable(cls, name: str) -> StateVariable:
        for variable in cls.state_spec:
            if variable.name == name:
                return variable
        raise ValueError(f"{cls.__name__} declares no state variable named {name!r}.")

    def scale_operator(self, name: str):
        """Resolve the operator used to apply a configured exploration/model scale."""
        return self.declared_variable(name).operator

    @staticmethod
    def scalar_state(value: float, theta: torch.Tensor) -> torch.Tensor:
        return torch.tensor(float(value), dtype=torch.float32, device=theta.device)

    def initialize_variable(
        self,
        variable: StateVariable,
        birth: Birth,
    ) -> Any:
        birth = replace(birth, settings=MappingProxyType(self._configured_settings),
                        state_dtype=variable.dtype or birth.state_dtype)
        if variable.initial_value is not None:
            return torch.tensor(
                float(variable.initial_value),
                dtype=variable.dtype or birth.state_dtype,
                device=birth.theta.device,
            )
        if variable.initializer is not None:
            return variable.initializer(birth)
        if variable.setting is None:
            raise TypeError(
                f"{type(self).__name__} must initialize state variable {variable.name!r}."
            )
        value = self.configured_setting(variable.setting)
        if variable.scope is StateScope.GLOBAL:
            return torch.tensor(value, device=birth.theta.device, dtype=variable.dtype or birth.state_dtype)
        return torch.full_like(birth.theta, value, dtype=variable.dtype or birth.state_dtype)

    @abstractmethod
    def prepare(self, perf_by_key: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
        """Extract exact, JSON-safe inputs, including per-member ``advantages``.

        Advantages are the strategy's reward signal before learning-rate,
        population-size, and model-scale factors enter the update weights.
        Keys identify evaluated population members, including members whose
        realized noise is a combination of several basis seeds.
        """

    @abstractmethod
    def weigh(self, prepared: Mapping[str, Any]) -> Mapping[int, float]:
        """Return sparse member coefficients; omitted population members weigh zero."""

    def prepare_with_state(
        self,
        perf_by_key: Mapping[int, Mapping[str, Any]],
        state: EvolutionStateSnapshot,
    ) -> dict[str, Any]:
        """Prepare using resident state when needed; ordinary strategies need only rewards."""
        del state
        return self.prepare(perf_by_key)

    def explore(
        self,
        source_iteration: int,
        noise: NoiseCombination,
    ) -> PerturbationStep:
        """Describe ``theta_j = theta + sigma * epsilon_j`` for one candidate."""
        return PerturbationStep(source_iteration, noise, self.exploration_scale,
                                state_timing="before")

    def update(
        self,
        source_iteration: int,
        population: Sequence[PopulationMember],
        prepared: Mapping[str, Any],
        state: EvolutionStateSnapshot | None = None,
    ) -> EvolutionUpdate:
        """Build ``theta' = theta + scale * sum_j(w_j * epsilon_j)`` and state update."""
        weighted = Population(population, self.weigh(prepared))
        return EvolutionUpdate(
            model=self.model_step(source_iteration, weighted.direction()),
            optimizer=self.optimizer_update(prepared),
        )

    def model_step(
        self, source_iteration: int, direction: NoiseCombination
    ) -> PerturbationStep:
        """Record the effective learning rate in seed coefficients for exact replay.

        Prepared weights use the configured learning rate. Scale the complete model
        direction (including momentum), leaving optimizer adaptation untouched.
        Iteration zero uses the configured rate. Publish the resolved rate in the
        current settings after constructing the same scheduled direction.
        """
        step = PerturbationStep(
            source_iteration,
            self._schedule_direction(direction, source_iteration),
            self.model_scale,
            state_timing=self.model_state_timing,
        )
        learning_rate = self._configured_settings.get("learning_rate")
        if learning_rate is not None:
            self._settings["learning_rate"] = (
                learning_rate
                * self._configured_settings.get("learning_rate_decay", 1.0)
                ** source_iteration
            )
        return step

    def optimizer_update(
        self,
        prepared: Mapping[str, Any],
    ) -> OptimizerUpdate | None:
        del prepared
        return None


def centered_reward_statistics(perf_by_key: Mapping[int, Mapping[str, Any]]):
    """Returns ordered keys, mean-centered rewards, and their standard deviation."""
    keys = tuple(sorted(int(key) for key in perf_by_key))
    rewards = tuple(
        float(perf_by_key[key].get("avg_reward", 0.0)) for key in keys
    )
    if rewards and np.isfinite(rewards[0]) and all(
        reward == rewards[0] for reward in rewards
    ):
        # A repeated decimal can have a rounded mean different from its value.
        # Detect exact ties before reduction so their update is exactly zero.
        return keys, (0.0,) * len(rewards), 0.0
    mean_reward = float(np.mean(rewards)) if rewards else 0.0
    std_reward = float(np.std(rewards)) if rewards else 0.0
    return keys, tuple(reward - mean_reward for reward in rewards), std_reward


def weights_document(weights: Mapping[int, float]) -> list[dict[str, float | int]]:
    """Stable JSON form used in cached_state.json."""
    return [
        {"key": int(key), "weight": float(weights[key])}
        for key in sorted(weights)
    ]
