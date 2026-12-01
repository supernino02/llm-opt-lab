"""LOREN as released by hseung88/loren, commit b80a32bc394332d1a1f115f41dfb5dcf7b326d37.

Mirrors GLUETransformerLOREN.perturb_parameters / lnes_zo_update:
the repeated factor is reduced over the flattened layer; exploration has no
outer 1/sqrt(rho); model, momentum and factor commit after EVERY candidate;
factor updates include epsilon**2; both SGD updates use decoupled weight decay.
Momentum applies only to matrices, and uses loss gradients (reward = -loss).

Whole physical tensors are executed together so packed logical projections
can each reduce over their complete layer. Memory planning reserves their full
workspace. The model delta is saved explicitly for ES model-tree replay; this
extra state is an adapter cost, not part of the authors' optimizer.
"""
import math

import numpy as np
import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.sampling import PerturbationStep
from src.pipelines.zeroth_order.strategies._layers import layer_ranges, require_layer_metadata
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy, EvolutionUpdate, OptimizerUpdate, StateScope, StateVariable,
)


def _segments(birth):
    offset = 0
    for start, stop, shape in layer_ranges(birth):
        width = shape[1] if len(shape) == 2 else math.prod(shape)
        yield start, stop, offset, width, len(shape) == 2
        offset += width


def _sigma_birth(birth):
    segments = tuple(_segments(birth))
    width = sum(s[3] for s in segments)
    return {
        "a": torch.empty(width, device=birth.theta.device, dtype=birth.theta.dtype),
        "epsilon": birth.setting("sigma"),
        "damping": birth.setting("damping"),
        "segments": segments,
    }


def _dynamics_birth(birth):
    return {
        "momentum": torch.zeros(
            sum(stop-start for start, stop, _, _, matrix in _segments(birth) if matrix),
            device=birth.theta.device, dtype=birth.theta.dtype),
        # Preserve sequential model-dtype rounding through additive replay.
        "delta": torch.zeros_like(birth.theta, dtype=torch.float64),
    }


def _reference_terms(u, a, rows, damping):
    """Literal flattened reductions from the author implementation."""
    a_flat = a.view(1, -1).expand(rows, -1).reshape(-1)
    norm2 = torch.dot(a_flat, a_flat)
    dot = torch.dot(a_flat, u)
    root = math.sqrt(damping + norm2.item())
    alpha = (math.sqrt(damping) + root) * dot / (norm2 * root)
    return a_flat, norm2, dot, root, alpha


class _ReferenceExploration:
    name = "loren_author_flattened"

    def apply(self, value, context, direction, inverse=False):
        vector = direction.reshape(-1)
        if context.start != 0 or context.count != value["segments"][-1][1]:
            raise ValueError("Reference LOREN requires a complete tensor for exploration")
        result = torch.empty_like(vector)
        for start, stop, offset, width, _ in value["segments"]:
            a = value["a"][offset:offset+width]
            u = vector[start:stop].to(a.dtype)
            a_flat, norm2, dot, root, alpha = _reference_terms(
                u, a, (stop-start)//width, value["damping"])
            if inverse:
                alpha = (math.sqrt(value["damping"]) + root) * dot / (
                    norm2 * math.sqrt(value["damping"]))
                result[start:stop] = (u - alpha*a_flat) / value["epsilon"]
            else:
                result[start:stop] = (u - alpha*a_flat) * value["epsilon"]
        return result.reshape(direction.shape)

    def workspace_bytes(self, birth):
        return 8 * birth.theta.numel() * max(4, birth.theta.element_size())

    def add_to(self, value, context, target, direction, coefficient, inverse=False):
        """Preserve the author's in-place add(alpha=epsilon), including rounding."""
        if inverse:
            target.add_(self.apply(value, context, direction, True), alpha=coefficient)
            return
        if context.start != 0 or context.count != value["segments"][-1][1]:
            raise ValueError("Reference LOREN requires a complete tensor for exploration")
        for start, stop, offset, width, _ in value["segments"]:
            a = value["a"][offset:offset+width]
            u = direction.reshape(-1)[start:stop].to(a.dtype)
            a_flat, _, _, _, alpha = _reference_terms(
                u, a, (stop-start)//width, value["damping"])
            target.reshape(-1)[start:stop].add_(
                u.sub(alpha*a_flat), alpha=coefficient*value["epsilon"])


class _ReferenceDelta:
    name = "loren_author_model_delta"
    preserve_direction_dtype = True

    def apply(self, value, context, direction, inverse=False):
        raise ValueError("LOREN model delta is a stored direction")

    def direction(self, value, context):
        return value["delta"].reshape(-1).narrow(0, context.start, context.count)


class _ReferenceUpdate(OptimizerUpdate):
    updated_state_variables = ("sigma", "dynamics")
    preserve_noise_dtype = True

    def __init__(self, prepared, rate, factor_rate, beta1, weight_decay):
        super().__init__(prepared["loss_weights"])
        self.rate, self.factor_rate = rate, factor_rate
        self.beta1, self.weight_decay = beta1, weight_decay
        self.count = len(self.weights)

    def begin_chunk(self, context):
        return context.theta.clone()

    def observe_member(self, context, scratch, member, weight, epsilon):
        # Zero-centered losses still decay weights and advance momentum.
        value = context.state.sigma
        momentum_offset = 0
        for start, stop, offset, width, matrix in value["segments"]:
            a = value["a"][offset:offset+width]
            u = epsilon.reshape(-1)[start:stop].to(a.dtype)
            rows = (stop-start)//width
            a_flat, norm2, dot, root, alpha = _reference_terms(u, a, rows, value["damping"])
            fweight = torch.tensor(weight, device=u.device, dtype=torch.float32)
            direction = u.sub(alpha*a_flat)
            gradient = direction.mul(fweight * (1. / (value["epsilon"] * (self.count-1))))
            if matrix:
                momentum = context.state.dynamics["momentum"][momentum_offset:momentum_offset+stop-start]
                momentum.mul_(self.beta1).add_(gradient)
                gradient = momentum
                momentum_offset += stop-start
            parameter = scratch.reshape(-1)[start:stop]
            parameter.mul_(1-self.rate*self.weight_decay)
            parameter.add_(gradient, alpha=-self.rate)

            c1 = dot*u-a_flat
            c2 = (math.sqrt(value["damping"])+root)*(dot**2-norm2)*a_flat/(norm2*root)
            factor_gradient = fweight*(value["epsilon"]**2)*(c1-c2)/root
            if matrix:
                factor_gradient = factor_gradient.view(rows, width).sum(0)
            else:
                # The reference sums dimension 0 for vectors too, broadcasting
                # the resulting scalar to every entry of the factor.
                factor_gradient = factor_gradient.sum(0)
            factor_gradient = factor_gradient * (1. / (self.count-1))
            a.mul_(1-self.factor_rate*self.weight_decay)
            a.add_(factor_gradient, alpha=-self.factor_rate)

    def end_chunk(self, context, scratch):
        if not all(bool(torch.isfinite(x).all()) for x in (
                scratch, context.state.sigma["a"], context.state.dynamics["momentum"])):
            raise ValueError("Reference LOREN update is non-finite")
        context.state.dynamics["delta"].copy_(scratch.double()-context.theta.double())


@register_evolution_strategy
class LORENEvolutionStrategy(EvolutionStrategy):
    strategy_name = "loren"
    requires_memberwise_noise = True
    full_tensor_execution = True
    sequential_transactions = True
    preserve_population_order = True
    exploration_scale = "sigma"
    model_scale = "dynamics"
    model_state_timing = "after"
    state_spec = (
        StateVariable("sigma", StateScope.PER_TENSOR, initializer=_sigma_birth,
                      operator=_ReferenceExploration()),
        StateVariable("dynamics", StateScope.PER_TENSOR, initializer=_dynamics_birth,
                      operator=_ReferenceDelta()),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.,
        "sigma_update_rate": .002,
        "damping": .1,
        "beta1": .9,
        "weight_decay": .01,
        "initialization_seed": 12345,
    }

    def __init__(self, **configured):
        beta = float(configured.pop("beta1", self.setting_defaults["beta1"]))
        decay = float(configured.pop("weight_decay", self.setting_defaults["weight_decay"]))
        if not math.isfinite(beta) or not 0 <= beta < 1:
            raise ValueError("LOREN beta1 must be finite and in [0, 1)")
        if not math.isfinite(decay) or decay < 0:
            raise ValueError("LOREN weight_decay must be finite and nonnegative")
        super().__init__(**configured, beta1=1., weight_decay=1.)
        self.set_setting("beta1", beta)
        self.set_setting("weight_decay", decay)
        seed = self.setting("initialization_seed")
        if not seed.is_integer() or seed > 2**32-1:
            raise ValueError("initialization_seed must be a positive 32-bit integer")
        self._initialization_generators = {}

    def initialize_variable(self, variable, birth):
        value = super().initialize_variable(variable, birth)
        if variable.name == "sigma" and birth.theta.device.type != "meta":
            key = str(birth.theta.device)
            owner = birth.owner if birth.owner is not None else birth.tensor_index
            if owner == 0 or key not in self._initialization_generators:
                self._initialization_generators[key] = torch.Generator(
                    device=birth.theta.device).manual_seed(int(self.setting("initialization_seed")))
            generator = self._initialization_generators[key]
            for _, _, offset, width, _ in value["segments"]:
                value["a"][offset:offset+width].copy_(torch.randn(
                    width, generator=generator, dtype=birth.theta.dtype, device=birth.theta.device))
        return value

    def block_width(self, shape, budget):
        return math.prod(shape)

    def extra_workspace_bytes(self, births):
        # Target, float64 delta construction, counts, and full-tensor RNG buffers.
        return max((40*birth.theta.numel() for birth in births), default=0)

    def validate_configuration(self, spec):
        sampling = spec.algorithm.sampling
        if (sampling.pairing != "none" or sampling.subspace.dimension
                or spec.algorithm.common.population_size < 2):
            raise ValueError("LOREN requires at least two independent full-space unpaired candidates")
        if (spec.runtime.noise_generation not in ("cpu", "device")
                or spec.tensors.indexing != "identity"
                or spec.tensors.noise_sharing != "independent"):
            raise ValueError("LOREN requires native Gaussian noise, identity indexing, and independent noise")

    def sample_noise(self, target, generator):
        # The reference uses randn_like(param), irrespective of ES buffer dtype.
        return torch.randn(target.shape, generator=generator, device=generator.device,
                           dtype=target.dtype).to(target.device)

    def validate_layout(self, layout):
        require_layer_metadata(layout)
        if layout.indexing != "identity" or layout.noise_sharing != "independent":
            raise ValueError("LOREN requires identity indexing and independent noise")
        for tensor in layout.tensors:
            if not 1 <= len(tensor.shape) <= 2:
                raise ValueError(f"Reference LOREN supports matrices and vectors: {tensor.runtime_name}")

    @classmethod
    def run_name_parameters(cls, config):
        return {name: config.strategy_settings.get(name) for name in
                ("learning_rate", "sigma", "sigma_update_rate", "damping", "beta1", "weight_decay")}

    def prepare(self, perf_by_key):
        keys = tuple(int(k) for k in perf_by_key)
        if len(keys) < 2:
            raise ValueError("LOREN requires at least two candidates")
        losses = [-float(perf_by_key[k]["avg_reward"]) for k in keys]
        if not all(math.isfinite(loss) for loss in losses):
            raise ValueError("LOREN rewards must be finite")
        mean = np.mean(losses)
        # Match torch.tensor(fvals, float32) - numpy.mean(fvals), including the
        # float32 conversion BEFORE subtraction, rather than rounding afterward.
        weights = np.asarray(losses, dtype=np.float32) - np.float32(mean)
        return {
            "loss_weights": {k: float(w) for k, w in zip(keys, weights)},
            "advantages": {k: -float(w)*len(keys)/(len(keys)-1) for k, w in zip(keys, weights)},
        }

    def weigh(self, prepared):
        scale = -self.configured_setting("learning_rate") / (
            self.setting("sigma")*(len(prepared["loss_weights"])-1))
        return {int(k): scale*w for k, w in prepared["loss_weights"].items()}

    def update(self, source_iteration, population, prepared, state=None):
        seeds = []
        for member in population:
            if len(member.terms) != 1 or next(iter(member.terms.values())) != 1.:
                raise ValueError("LOREN needs independent unit Gaussian directions")
            seeds.append(next(iter(member.terms)))
        if (len(set(seeds)) != len(seeds)
                or set(map(int, prepared["loss_weights"])) != {m.key for m in population}):
            raise ValueError("LOREN needs independent directions with matching reward keys")
        rate = self.configured_setting("learning_rate") * self.setting("learning_rate_decay")**source_iteration
        self._settings["learning_rate"] = rate
        return EvolutionUpdate(
            PerturbationStep(source_iteration, {}, "dynamics", state_timing="after", state_coefficient=1.),
            _ReferenceUpdate(prepared, rate, self.setting("sigma_update_rate"),
                             self.setting("beta1"), self.setting("weight_decay")))
