"""LOZO, Chen et al. (ICLR 2025), Equation (5) and Algorithm 1.

For each matrix, sample U (m x r) every step and V (n x r) every
sampling_interval steps. Explore X +/- sigma * U @ V.T, then ascend by
lr * (R_plus - R_minus) / (2*sigma*r) * U @ V.T. Vector/scalar parameters
use ordinary central differences, as in the authors' implementation.

The existing Gaussian stream supplies U through the first r entries of each
matrix row. With V fixed, that selection followed by multiplication by V.T
is linear, so seeded transactions and replay retain their existing meaning.
Matrix chunks must contain complete rows. The two operator slots hold equal
copies of V for exploration and the rank-normalized model update.

Requires exactly one full-space mirrored pair and identity tensor indexing.
This is LOZO, not the separately proposed LOZO-M momentum variant.
See docs/LOZO_IMPLEMENTATION.md for constraints and runtime improvements.
"""

from dataclasses import replace
from functools import partial
import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._layers import active_segments, layer_ranges, require_layer_metadata
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy,
    OptimizerUpdate,
    StateScope,
    StateVariable,
)


def _right_factor(shape, seed, generation, device, dtype):
    if device.type == "meta":
        return torch.empty(shape, device=device, dtype=dtype)
    generator = torch.Generator(device="cpu").manual_seed(
        (seed + 1000003 * generation) % (2**63))
    return torch.randn(shape, generator=generator, dtype=dtype).to(device=device)


def _factor_birth(birth, *, model):
    if len(birth.tensor_indices) > 1:
        raise ValueError("LOZO requires tensors.indexing=identity; factors belong to physical tensors.")
    theta = birth.theta
    if theta.ndim > 2:
        raise ValueError("LOZO supports matrix, vector, and scalar parameters; select tensors with ndim <= 2.")
    rank = int(birth.setting("rank"))
    columns = theta.shape[1] if theta.ndim == 2 else 0
    if columns:
        if rank > columns:
            raise ValueError("LOZO rank must not exceed a matrix's column count in this ES adapter.")
        if any(width % columns for width in birth.block_widths):
            raise ValueError(
                "LOZO state allocation requires the strategy's complete-row execution blocks.")
    owner = birth.owner if birth.owner is not None else birth.tensor_index
    seed = (int(birth.setting("initialization_seed")) + 104729 * (owner + 1)) % (2**63)
    segments, factor_size = [], 0
    if columns:
        for start, stop, _ in layer_ranges(birth):
            segments.append((start, stop, factor_size, columns))
            factor_size += columns
    shape = (factor_size, rank) if columns else (0, 0)
    return {
        "right": _right_factor(shape, seed, 0, theta.device, birth.state_dtype),
        "columns": columns,
        "rank": rank if columns else 1,
        "seed": seed,
        "scale": (1. / rank if columns else 1.) if model else birth.setting("sigma"),
        "segments": tuple(segments),
    }


class _LowRankOperator:
    name = "lozo_row_projection"

    def apply(self, value, context, direction, inverse=False):
        if inverse:
            raise ValueError("LOZO's low-rank projection is singular and has no inverse operator.")
        if context.count != direction.numel():
            raise ValueError("LOZO operator context and direction sizes differ.")
        columns = value["columns"]
        if not columns:
            return direction * value["scale"]
        if context.start % columns or context.count % columns:
            raise ValueError("LOZO requires complete matrix rows in every execution chunk.")
        dtype = torch.promote_types(torch.float32, direction.dtype)
        vector = direction.reshape(-1)
        result = torch.empty_like(vector, dtype=dtype)
        for offset, count, factor_start, width in active_segments(value["segments"], context.start, context.count):
            left = vector[offset:offset+count].reshape(-1, width)[:, :value["rank"]].to(dtype=dtype)
            right = value["right"][factor_start:factor_start+width].to(dtype=dtype)
            result[offset:offset+count] = (left @ right.T).reshape(-1)
        result.mul_(value["scale"])
        return result.to(dtype=direction.dtype).reshape(direction.shape)

    def workspace_bytes(self, birth):
        width = max(birth.block_widths, default=birth.theta.numel())
        rank = int(birth.setting("rank"))
        columns = sum(shape[1] for _, _, shape in layer_ranges(birth)) if birth.theta.ndim == 2 else 0
        return 4 * (3 * width + columns * rank)


class _RefreshRightFactors(OptimizerUpdate):
    requires_memberwise_noise = False
    update_boundary = "owner"
    # The runtime checks identity ownership even on non-refresh iterations.
    supports_coordinate_sharing = False

    def __init__(self, generation):
        self.generation = generation
        self.updated_state_variables = ("sigma", "projection") if generation is not None else ()
        super().__init__({})

    def begin_chunk(self, context):
        return None

    def observe_member(self, context, scratch, member, weight, epsilon):
        raise RuntimeError("LOZO factor refresh does not consume population-member noise.")

    def end_chunk(self, context, scratch):
        if self.generation is None:
            return
        value = context.state.sigma
        right = value["right"]
        if right.numel():
            refreshed = _right_factor(
                right.shape, value["seed"], self.generation, right.device, right.dtype)
            right.copy_(refreshed)
            context.state.projection["right"].copy_(refreshed)


@register_evolution_strategy
class LOZOEvolutionStrategy(EvolutionStrategy):
    """Lazy low-rank central differences with layerwise 1/r normalization."""

    strategy_name = "lozo"
    state_spec = (
        StateVariable("sigma", StateScope.PER_TENSOR,
                      initializer=partial(_factor_birth, model=False),
                      dtype=torch.float32, operator=_LowRankOperator()),
        StateVariable("projection", StateScope.PER_TENSOR,
                      initializer=partial(_factor_birth, model=True),
                      dtype=torch.float32, operator=_LowRankOperator()),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.,
        "rank": 4,
        "sampling_interval": 50,
        "initialization_seed": 12345,
    }
    exploration_scale = "sigma"
    model_scale = "projection"

    def validate_configuration(self, spec):
        self.validate_gaussian_pair(spec, pairing="mirrored", population_size=2)

    def block_width(self, shape, budget):
        return budget // shape[1] * shape[1] if len(shape) == 2 else budget

    def validate_layout(self, layout):
        require_layer_metadata(layout)
        if layout.indexing != "identity":
            raise ValueError("LOZO requires identity tensor indexing")
        width = layout.chunk_size or 1_000_000
        for tensor in layout.tensors:
            if len(tensor.shape) > 2:
                raise ValueError(f"LOZO needs logical matrices or vectors: {tensor.runtime_name}")
            if len(tensor.shape) == 2:
                columns = tensor.shape[1]
                if self.setting("rank") > columns:
                    raise ValueError(f"LOZO rank exceeds column count: {tensor.runtime_name}")
                if width < columns:
                    raise ValueError(
                        f"LOZO chunk budget must cover a row of {tensor.runtime_name} ({columns} columns)")

    def __init__(self, **configured):
        super().__init__(**configured)
        for name in ("rank", "sampling_interval", "initialization_seed"):
            if not self.setting(name).is_integer():
                raise ValueError(f"LOZO {name} must be a positive integer.")
        if self.setting("initialization_seed") > 2**32 - 1:
            raise ValueError("LOZO initialization_seed must fit in a positive 32-bit integer.")

    @classmethod
    def run_name_parameters(cls, config):
        return {name: config.strategy_settings.get(name)
                for name in ("learning_rate", "sigma", "rank", "sampling_interval")}

    def extra_workspace_bytes(self, births):
        return max((8 * sum(shape[1] for _, _, shape in layer_ranges(birth)) * int(self.setting("rank"))
                    for birth in births if birth.theta.ndim == 2), default=0)

    def prepare(self, perf_by_key):
        keys = tuple(sorted(perf_by_key))
        if len(keys) != 2:
            raise ValueError("LOZO Algorithm 1 requires population_size=2 and pairing=mirrored.")
        rewards = [float(perf_by_key[key]["avg_reward"]) for key in keys]
        if not all(math.isfinite(reward) for reward in rewards):
            raise ValueError("LOZO rewards must be finite.")
        difference = rewards[0] - rewards[1]
        return {
            "advantages": {keys[0]: difference / 2, keys[1]: -difference / 2},
            "weights": {
                keys[0]: self.configured_setting("learning_rate") * difference / (2 * self.setting("sigma")),
                keys[1]: 0.,
            },
        }

    def weigh(self, prepared):
        return prepared["weights"]

    def update(self, source_iteration, population, prepared, state=None):
        members = tuple(sorted(population, key=lambda member: member.key))
        if len(members) != 2 or len(members[0].terms) != 1:
            raise ValueError("LOZO needs one full-space mirrored pair; fixed-subspace combinations are unsupported.")
        plus, minus = members
        if next(iter(plus.terms.values())) != 1. or minus.noise != -plus.noise:
            raise ValueError("LOZO needs unit +u/-u directions; use pairing=mirrored without a fixed subspace.")
        if {int(key) for key in prepared["weights"]} != {member.key for member in members}:
            raise ValueError("LOZO rewards and population keys must match.")
        update = super().update(source_iteration, members, prepared, state)
        interval = int(self.setting("sampling_interval"))
        next_iteration = source_iteration + 1
        generation = next_iteration // interval if next_iteration % interval == 0 else None
        return replace(update, optimizer=_RefreshRightFactors(generation))
