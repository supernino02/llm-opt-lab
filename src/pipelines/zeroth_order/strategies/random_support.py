"""Random-support ES (es_yulu) and MeZO: perturb and update a random subset of coordinates.

Every evolved coordinate is kept with probability ``p = support_fraction``. The kept
set, the support, is shared by all candidates of an iteration and by that iteration's
update, and it is redrawn every ``k = support_interval`` iterations: iterations
``0..k-1`` use the first support, ``k..2k-1`` the second, and so on. With the 0/1
mask ``m`` of the current support::

    es_yulu_random_support:  theta_j  = theta + sigma * (m * epsilon_j)
                             theta'   = theta + sum_j(w_j * (m * epsilon_j))
    mezo_random_support:     theta_+- = theta +- sigma * (m * z)
                             theta'   = theta + (1 / sigma) * sum_j(w_j * (m * z_j))

where ``w_j`` are the unchanged es_yulu and mezo coefficients. Coordinates outside
the support are neither perturbed nor updated, and ``p = 1`` reproduces es_yulu and
mezo exactly. ``sigma`` and ``learning_rate`` are used as given: to keep MeZO's mean
per-coordinate noise variance and mean step, as ``lozo_matched`` does, configure
``sigma / sqrt(p)`` and ``learning_rate / p``.

The mask is never stored. ``m_i`` is a counter-based 32-bit integer hash of
(``support_seed``, tensor owner, generation, flat coordinate index), so it does not
depend on chunk boundaries, devices or the number of engines; CUDA uses a Triton
kernel and every other device a bit-identical torch implementation. The only
mutable state is the generation (``iteration // k``), a 0-dim tensor in each
tensor-owned slot: update previews restore it like any tensor state, and weight
broadcasts carry it to every engine. An owner-boundary optimizer hook advances it
after the model update has used the current support, as LOZO refreshes its factor.

Use a different ``support_seed`` for each experiment seed (for example the same
value), otherwise all seeds share the same sequence of supports.

``support_blocks_only = 1`` draws the support only within the transformer blocks:
the evolved tensors outside them (``depth`` unset in the layout, e.g. the final
norm and an untied output head) are always perturbed and updated in full, as in a
selection by depth. The default, 0, draws it over every evolved tensor.
"""

from dataclasses import replace
from functools import partial
import math

import torch
import triton
import triton.language as tl

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import OptimizerUpdate, StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.es_yulu import YuluEvolutionStrategy
from src.pipelines.zeroth_order.strategies.mezo import MeZOEvolutionStrategy


_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF
# A coordinate is kept when the top 24 bits of its hash fall below p * 2**24.
_KEEP_BITS = 24
_IDENTITY, _MULTIPLY, _DIVIDE = 0, 1, 2
_BLOCK_SIZE = 1024
_SUPPORT_SETTINGS = {"support_fraction": None, "support_interval": None, "support_seed": None,
                     "support_blocks_only": 0.0}


def _splitmix64(value):
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def support_keys(seed, owner):
    """Two 32-bit keys of one tensor owner; distinct (seed, owner) give distinct keys."""
    mixed = _splitmix64((int(seed) << 32) | int(owner))
    return mixed & _MASK32, mixed >> 32


def support_threshold(fraction):
    return int(round(float(fraction) * 2**_KEEP_BITS))


def _mix_torch(x):
    # Two-round 32-bit hash ([16 21f0aaad 15 735a2d97 15], Wellons' hash-prospector)
    # on int64 values in [0, 2**32). Both multipliers are below 2**31, so no product
    # overflows int64 and the masked result equals 32-bit wrapping arithmetic.
    x = x ^ (x >> 16)
    x = (x * 0x21F0AAAD) & _MASK32
    x = x ^ (x >> 15)
    x = (x * 0x735A2D97) & _MASK32
    return x ^ (x >> 15)


def support_mask(value, start, count, device=None):
    """Reference support of flat coordinates ``start .. start + count - 1``."""
    generation = value["generation"]
    device = generation.device if device is None else torch.device(device)
    index = torch.arange(start, start + count, dtype=torch.int64, device=device)
    bits = _mix_torch((index + value["key"]) & _MASK32)
    salt = _mix_torch(
        (generation.to(device=device, dtype=torch.int64) + value["generation_key"]) & _MASK32)
    bits = _mix_torch(bits ^ salt)
    return (bits >> (32 - _KEEP_BITS)) < value["threshold"]


@triton.jit
def _mix(x):
    x = x ^ (x >> 16)
    x = (x * 0x21F0AAAD) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    x = (x * 0x735A2D97) & 0xFFFFFFFF
    return x ^ (x >> 15)


@triton.jit
def _support_kernel(
    direction,
    output,
    generation,
    start,
    num_elements,
    key,
    generation_key,
    threshold,
    scale,
    MODE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Same integer hash as ``support_mask``, fused with the scale and the mask."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    inside = offsets < num_elements
    index = offsets + start
    bits = _mix((index + key) & 0xFFFFFFFF)
    salt = _mix((tl.load(generation).to(tl.int64) + generation_key) & 0xFFFFFFFF)
    bits = _mix(bits ^ salt)
    keep = (bits >> 8) < threshold
    value = tl.load(direction + offsets, mask=inside, other=0.0).to(tl.float32)
    if MODE == 1:
        value = value * scale
    elif MODE == 2:
        # IEEE division, as the scalar operator's inverse in MeZO.
        value = tl.math.div_rn(value, scale)
    value = tl.where(keep, value, 0.0)
    tl.store(output + offsets, value.to(output.dtype.element_ty), mask=inside)


def apply_support(value, start, direction):
    """Return ``mask * direction`` times the slot scale (or divided by it), as a new tensor."""
    mode = value["mode"]
    dtype = (direction.dtype if mode == _IDENTITY
             else torch.promote_types(direction.dtype, torch.float32))
    if direction.is_cuda:
        flat = direction.reshape(-1)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        output = torch.empty(flat.shape, dtype=dtype, device=direction.device)
        count = flat.numel()
        if count:
            _support_kernel[(triton.cdiv(count, _BLOCK_SIZE),)](
                flat, output, value["generation"], int(start), count,
                value["key"], value["generation_key"], value["threshold"], float(value["scale"]),
                MODE=mode, BLOCK_SIZE=_BLOCK_SIZE,
            )
        return output.view(direction.shape)
    keep = support_mask(value, start, direction.numel(), direction.device).view(direction.shape)
    if mode == _MULTIPLY:
        result = direction * torch.tensor(value["scale"], dtype=torch.float32, device=direction.device)
    elif mode == _DIVIDE:
        result = direction / torch.tensor(value["scale"], dtype=torch.float32, device=direction.device)
    else:
        result = direction
    return torch.where(keep, result, torch.zeros((), dtype=result.dtype, device=result.device))


class _RandomSupportOperator:
    name = "random_support"

    def apply(self, value, context, direction, inverse=False):
        if inverse:
            raise ValueError("A random support mask is singular and has no inverse operator.")
        if context.count != direction.numel():
            raise ValueError("Random-support operator context and direction sizes differ.")
        return apply_support(value, context.start, direction)

    def workspace_bytes(self, birth):
        # One float32 output buffer per execution block.
        return 4 * max(birth.block_widths, default=birth.theta.numel())


RANDOM_SUPPORT = _RandomSupportOperator()


def _support_birth(birth, *, mode):
    if len(birth.tensor_indices) > 1:
        raise ValueError("Random support requires tensors.indexing=identity.")
    owner = birth.owner if birth.owner is not None else birth.tensor_index
    key, generation_key = support_keys(int(birth.setting("support_seed")), int(owner))
    return {
        "mode": mode,
        "scale": 1.0 if mode == _IDENTITY else birth.setting("sigma"),
        "key": key,
        "generation_key": generation_key,
        "threshold": support_threshold(birth.setting("support_fraction")),
        "generation": torch.zeros((), dtype=birth.state_dtype, device=birth.theta.device),
    }


def _support_slots(update_mode):
    return (
        StateVariable("sigma", StateScope.PER_TENSOR,
                      initializer=partial(_support_birth, mode=_MULTIPLY),
                      dtype=torch.float32, operator=RANDOM_SUPPORT),
        StateVariable("support", StateScope.PER_TENSOR,
                      initializer=partial(_support_birth, mode=update_mode),
                      dtype=torch.float32, operator=RANDOM_SUPPORT),
    )


def next_generation(source_iteration, interval):
    """Generation to install after ``source_iteration``, or None to keep the current one."""
    following = int(source_iteration) + 1
    return following // int(interval) if following % int(interval) == 0 else None


class _RefreshSupport(OptimizerUpdate):
    requires_memberwise_noise = False
    update_boundary = "owner"
    supports_coordinate_sharing = False

    def __init__(self, generation):
        self.generation = generation
        self.updated_state_variables = () if generation is None else ("sigma", "support")
        super().__init__({})

    def begin_chunk(self, context):
        return None

    def observe_member(self, context, scratch, member, weight, epsilon):
        raise RuntimeError("The random-support refresh does not consume population noise.")

    def end_chunk(self, context, scratch):
        if self.generation is None:
            return
        for name in ("sigma", "support"):
            getattr(context.state, name)["generation"].fill_(float(self.generation))


class _RandomSupport:
    """Shared settings, validation and refresh; the base strategy supplies the weights."""

    exploration_scale = "sigma"
    model_scale = "support"

    def __init__(self, **configured):
        super().__init__(**configured)
        fraction = self.setting("support_fraction")
        if not 0 < fraction <= 1 or support_threshold(fraction) < 1:
            raise ValueError("support_fraction must be in (0, 1] and at least 2**-24.")
        for name in ("support_interval", "support_seed"):
            if not self.setting(name).is_integer():
                raise ValueError(f"{name} must be an integer.")
        if self.setting("support_interval") < 1:
            raise ValueError("support_interval must be a positive integer.")
        if self.setting("support_seed") >= 2**32:
            raise ValueError("support_seed must fit in 32 bits.")
        if self.setting("support_blocks_only") not in (0.0, 1.0):
            raise ValueError("support_blocks_only must be 0 or 1.")
        self._full_owners = None

    @classmethod
    def run_name_parameters(cls, config):
        settings = config.strategy_settings
        return {**super().run_name_parameters(config),
                "p": settings.get("support_fraction"), "k": settings.get("support_interval")}

    def validate_configuration(self, spec):
        super().validate_configuration(spec)
        if spec.tensors.indexing != "identity":
            raise ValueError(f"{self.strategy_name} requires tensors.indexing=identity")

    def validate_layout(self, layout):
        super().validate_layout(layout)
        if layout.indexing != "identity":
            raise ValueError(f"{self.strategy_name} requires identity tensor indexing")
        for tensor in layout.tensors:
            if math.prod(tensor.shape) >= 2**32:
                raise ValueError(f"Random support indexes coordinates with 32 bits: {tensor.runtime_name}")
        # Owners outside the transformer blocks, kept in full when support_blocks_only is set.
        self._full_owners = frozenset(
            owner for owner, group in enumerate(layout.groups)
            if self.setting("support_blocks_only") and layout.tensors[group[0]].depth is None)

    def initialize_variable(self, variable, birth):
        value = super().initialize_variable(variable, birth)
        if variable.name in ("sigma", "support") and self.setting("support_blocks_only"):
            if self._full_owners is None:
                raise RuntimeError("support_blocks_only needs a validated tensor layout.")
            owner = birth.owner if birth.owner is not None else birth.tensor_index
            if owner in self._full_owners:
                value["threshold"] = 2**_KEEP_BITS
        return value

    def update(self, source_iteration, population, prepared, state=None):
        update = super().update(source_iteration, population, prepared, state)
        if update.optimizer is not None:
            raise ValueError("Random support cannot be combined with another optimizer hook.")
        generation = next_generation(source_iteration, self.setting("support_interval"))
        return replace(update, optimizer=_RefreshSupport(generation))


@register_evolution_strategy
class RandomSupportYuluEvolutionStrategy(_RandomSupport, YuluEvolutionStrategy):
    """es_yulu on a random support of the coordinates, redrawn every k iterations."""

    strategy_name = "es_yulu_random_support"
    state_spec = _support_slots(_IDENTITY)
    setting_defaults = {**YuluEvolutionStrategy.setting_defaults, **_SUPPORT_SETTINGS}


@register_evolution_strategy
class RandomSupportMeZOEvolutionStrategy(_RandomSupport, MeZOEvolutionStrategy):
    """mezo on a random support of the coordinates, redrawn every k iterations."""

    strategy_name = "mezo_random_support"
    state_spec = _support_slots(_DIVIDE)
    setting_defaults = {**MeZOEvolutionStrategy.setting_defaults, **_SUPPORT_SETTINGS}
