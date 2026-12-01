"""Standalone EGGROLL estimator, Sarkar et al., arXiv:2511.16652v2, Eq. (6).

For each logical matrix and population seed, draw independent standard-normal
A (m x r), B (n x r), and E = A @ B.T / sqrt(r). Vectors and scalars use
ordinary Gaussian noise. Explore W + sigma*E and ascend by

    W += learning_rate / N * sum_i(fitness_i * E_i).

The paper absorbs 1/sigma into learning_rate. Fitnesses here are raw rewards,
without the reference repository's optional shaping, optimizer, noise reuse, or
additional sigma*sqrt(N) learning-rate convention. Mirrored sampling uses E and
-E, so constant rewards cancel exactly in the seed coefficients.

The existing sample_noise hook realizes E BEFORE the runtime combines seeds.
Whole physical tensors are execution blocks, preserving matrix geometry and
independent factors for packed logical projections. Temporary storage therefore
scales with the largest selected tensor, even with a smaller chunk budget; the
capacity planner charges it explicitly. This implementation materializes dense
perturbations and uses the existing candidate-at-a-time inference path, without
the paper's batched low-rank inference or factorized population-update speedups.
"""

import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.strategies._layers import require_layer_metadata
from src.pipelines.zeroth_order.strategies.base import EvolutionStrategy, StateScope, StateVariable


@register_evolution_strategy
class EGGROLLEvolutionStrategy(EvolutionStrategy):
    strategy_name = "eggroll"
    full_tensor_execution = True
    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, setting="sigma",
                      dtype=torch.float32, operator=SCALAR),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.0,
        "rank": 1,
    }
    exploration_scale = "sigma"
    model_scale = None

    def __init__(self, **configured):
        super().__init__(**configured)
        if not self.setting("rank").is_integer():
            raise ValueError("EGGROLL rank must be a positive integer.")
        # Worker-local metadata only, rebound when a worker adopts the strategy.
        # Whole-tensor execution passes the original tensor to sample_noise.
        self._logical_shapes_by_tensor = {}

    def validate_configuration(self, spec):
        sampling = spec.algorithm.sampling
        if sampling.pairing not in ("none", "mirrored") or sampling.subspace.dimension:
            raise ValueError("EGGROLL requires independent or mirrored full-space sampling.")
        if spec.runtime.noise_generation not in ("cpu", "device"):
            raise ValueError("EGGROLL requires native Gaussian noise (cpu or device).")
        if spec.tensors.indexing != "identity":
            raise ValueError("EGGROLL requires identity tensor indexing.")
        if (spec.tensors.noise_dtype or spec.tensors.buffer_dtype) != "float32" or spec.tensors.buffer_dtype != "float32":
            raise ValueError("EGGROLL requires float32 noise and buffer dtypes.")
        if spec.model.lora is not None:
            raise ValueError("EGGROLL updates native model weights; set model.lora=null.")

    def validate_layout(self, layout):
        require_layer_metadata(layout)
        if layout.indexing != "identity":
            raise ValueError("EGGROLL requires identity tensor indexing.")
        bound = {}
        for descriptor in layout.tensors:
            shapes = descriptor.logical_shapes or (descriptor.shape,)
            if (len(descriptor.shape) > 2
                    or any(len(shape) > 2 or math.prod(shape) <= 0 for shape in shapes)
                    or sum(math.prod(shape) for shape in shapes) != descriptor.numel):
                raise ValueError(
                    f"EGGROLL needs logical matrices, vectors, or scalars: {descriptor.runtime_name}")
            tensor = descriptor.tensor
            if tensor is not None and tensor.device.type != "meta":
                bound[id(tensor)] = shapes
        # Static capacity planning must not discard a live worker's bindings.
        if bound:
            self._logical_shapes_by_tensor = bound

    def block_width(self, shape, budget):
        return math.prod(shape)

    def extra_workspace_bytes(self, births):
        # Full-tensor noise, accumulation, scaling, transaction buffers, counts;
        # plus compact factors, allowing both host and device copies for CPU RNG.
        rank = int(self.setting("rank"))
        return max((
            40 * birth.theta.numel()
            + 8 * rank * max(
                (sum(shape) for shape in (birth.logical_shapes or (tuple(birth.theta.shape),))
                 if len(shape) == 2), default=0)
            for birth in births
        ), default=0)

    @torch.no_grad()
    def sample_noise(self, target, generator):
        if not isinstance(generator, torch.Generator):
            raise ValueError("EGGROLL requires a native torch Gaussian generator.")
        shapes = self._logical_shapes_by_tensor.get(id(target))
        if shapes is None:
            if self._logical_shapes_by_tensor:
                raise ValueError("EGGROLL noise requires an adopted whole tensor, not a chunk or copy.")
            shapes = (tuple(target.shape),)
        if any(len(shape) > 2 or math.prod(shape) <= 0 for shape in shapes):
            raise ValueError("EGGROLL supports nonempty matrices, vectors, and scalars.")
        output = torch.empty(target.shape, device=target.device, dtype=torch.float32)
        flat = output.view(-1)
        rank, start = int(self.setting("rank")), 0
        for shape in shapes:
            count = math.prod(shape)
            destination = flat[start:start + count].view(shape)
            if len(shape) == 2:
                rows, columns = shape
                # Match the reference's factor ordering: B first, then A.
                factors = torch.randn(
                    (columns + rows, rank), generator=generator,
                    device=generator.device, dtype=torch.float32).to(target.device)
                torch.mm(factors[columns:], factors[:columns].T, out=destination)
                destination.mul_(1.0 / math.sqrt(rank))
                del factors
            else:
                destination.copy_(torch.randn(
                    shape, generator=generator, device=generator.device, dtype=torch.float32))
            start += count
        return output

    @classmethod
    def run_name_parameters(cls, config):
        return {name: config.strategy_settings.get(name)
                for name in ("learning_rate", "sigma", "rank")}

    def prepare(self, perf_by_key):
        keys = tuple(sorted(perf_by_key))
        if not keys:
            raise ValueError("EGGROLL needs at least one evaluated population member.")
        rewards = {key: float(perf_by_key[key]["avg_reward"]) for key in keys}
        if not all(math.isfinite(reward) for reward in rewards.values()):
            raise ValueError("EGGROLL rewards must be finite.")
        coefficient = self.configured_setting("learning_rate") / len(keys)
        return {
            "advantages": rewards,
            "weights": {key: coefficient * reward for key, reward in rewards.items()},
        }

    def weigh(self, prepared):
        return prepared["weights"]

    def update(self, source_iteration, population, prepared, state=None):
        for member in population:
            if len(member.terms) != 1 or next(iter(member.terms.values())) not in (-1.0, 1.0):
                raise ValueError("EGGROLL needs unit independent or mirrored directions, without a fixed subspace.")
        if set(prepared["weights"]) != {member.key for member in population}:
            raise ValueError("EGGROLL rewards and population keys must match.")
        return super().update(source_iteration, population, prepared, state)
