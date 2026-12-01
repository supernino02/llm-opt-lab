"""LOREN following Algorithm 1 of Seung et al., arXiv:2511.07971.

For a matrix with m rows and n columns, one n-vector a is shared across rows:
H = I_m kron (rho I + a a.T), covariance Sigma = H^{-1}, and factor
P = Sigma^{1/2}. Execution chunks contain complete rows. Vectors form one row.

With K independent Gaussian candidates and rewards to maximize::

    candidate_k = theta + epsilon * P * u_k
    c_k = (reward_k - mean_reward) / (K - 1)
    theta += learning_rate / epsilon * sum_k(c_k * P * u_k)
    a += sigma_update_rate * sum_k(c_k * sum_blocks(score_a(u_k)))

The covariance score is (Sigma - y y.T) a, where y = P u. This is the
negative sign in Appendix A and agrees with Equation (10). P uses the
signed square root in Equation (7), including its reflection along a.
The expression below avoids its division by ||a||^2 at a = 0.

The declared sigma operator is epsilon * P. Both exploration and the
natural model update use it forward; model weights absorb epsilon^{-2}.
The update sums block scores and commits once per owner, after every
model direction has used the old factor. No dense matrices are stored.

Requires independent, unpaired full-space Gaussian candidates.
The update rules follow Algorithm 1 on the paper's layer layout,
without experimental heavyball momentum or Appendix C's rate convention.
See docs/LOREN_PAPER_DIFFERENCES.md and the loren_decoupled strategy.
"""

import math

import torch

from src.pipelines.zeroth_order.strategies._layers import active_segments, layer_ranges, require_layer_metadata
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy,
    OptimizerUpdate,
    StateScope,
    StateVariable,
)


def _inverse_sqrt(direction, a, damping, inverse=False):
    """Apply the paper's signed H^{-1/2}, or H^{1/2}, in linear space."""
    dtype = torch.promote_types(
        torch.float32, torch.promote_types(direction.dtype, a.dtype))
    vector = direction.reshape(-1, a.numel()).to(dtype=dtype)
    a = a.to(dtype=dtype)
    squared_norm = a.dot(a)
    unit = a / squared_norm.sqrt().clamp_min(torch.finfo(dtype).tiny)
    shrink = math.sqrt(damping) / (damping + squared_norm).sqrt()
    projection = (vector @ unit).unsqueeze(1) * unit
    if inverse:
        result = (vector - (1 + shrink.reciprocal()) * projection) * math.sqrt(damping)
    else:
        result = (vector - (1 + shrink) * projection) / math.sqrt(damping)
    return result.reshape(direction.shape)


class _LorenOperator:
    name = "loren_rank_one"

    def apply(self, value, context, direction, inverse=False):
        if context.count != direction.numel():
            raise ValueError("LOREN operator context and direction sizes differ")
        vector = direction.reshape(-1)
        result = torch.empty_like(vector, dtype=torch.promote_types(torch.float32, direction.dtype))
        for offset, count, factor_start, width in active_segments(value["segments"], context.start, context.count):
            a = value["a"][factor_start:factor_start+width]
            result[offset:offset+count] = _inverse_sqrt(vector[offset:offset+count], a, value["damping"], inverse)
        result = result / value["epsilon"] if inverse else result * value["epsilon"]
        return result.to(dtype=direction.dtype).view(direction.shape)

    def workspace_bytes(self, birth):
        width = max(birth.block_widths, default=birth.theta.numel())
        size = max(4, torch.empty((), dtype=birth.state_dtype).element_size())
        return 6 * width * size


def _sigma_birth(birth):
    width, segments = 0, []
    for start, stop, shape in layer_ranges(birth):
        columns = shape[1] if len(shape) == 2 else math.prod(shape)
        segments.append((start, stop, width, columns))
        width += columns
    if birth.theta.device.type == "meta":
        a = torch.empty(width, device="meta", dtype=birth.state_dtype)
    else:
        # CPU initialization makes independent engines agree without changing
        # the process RNG, even when their devices or model dtypes differ.
        owner = birth.owner if birth.owner is not None else birth.tensor_index
        seed = (int(birth.setting("initialization_seed")) + 104729 * (owner + 1)) % (2**63)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn(width, generator=generator, dtype=birth.state_dtype)
        a = a.to(device=birth.theta.device)
    return {
        "a": a,
        "epsilon": birth.setting("sigma"),
        "damping": birth.setting("damping"),
        "segments": tuple(segments),
    }


class _LorenFactorUpdate(OptimizerUpdate):
    """Accumulate the RLOO likelihood score across all blocks of one owner."""

    supports_coordinate_sharing = False
    updated_state_variables = ("sigma",)
    update_boundary = "owner"

    def __init__(self, weights, rate):
        super().__init__(weights)
        self.rate = float(rate)

    def begin_chunk(self, context):
        return torch.zeros_like(context.state.sigma["a"])

    def observe_member(self, context, scratch, member, weight, epsilon):
        del member
        if not weight:
            return
        value = context.state.sigma
        for offset, count, factor_start, width in active_segments(value["segments"], context.start, epsilon.numel()):
            a = value["a"][factor_start:factor_start+width]
            y = _inverse_sqrt(epsilon.reshape(-1)[offset:offset+count], a, value["damping"]).reshape(-1, width)
            # Smoothing cancels: y = P*u, not epsilon*P*u.
            score = y.shape[0] * a / (value["damping"] + a.dot(a)) - y.T @ (y @ a)
            scratch[factor_start:factor_start+width].add_(score, alpha=weight)

    def end_chunk(self, context, scratch):
        a = context.state.sigma["a"]
        updated = a + self.rate * scratch
        if not bool(torch.isfinite(updated).all()):
            raise ValueError("LOREN factor update is non-finite; reduce sigma_update_rate.")
        a.copy_(updated)


class PaperLORENEvolutionStrategy(EvolutionStrategy):
    """RLOO natural mean updates with a damped rank-one block preconditioner."""

    strategy_name = None
    requires_memberwise_noise = True
    state_spec = (
        StateVariable(
            "sigma", StateScope.PER_TENSOR, initializer=_sigma_birth,
            dtype=torch.float32, operator=_LorenOperator()),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.0,
        "sigma_update_rate": 0.001,
        "damping": 0.1,
        "initialization_seed": 12345,
    }
    exploration_scale = "sigma"
    model_scale = "sigma"

    def block_width(self, shape, budget):
        columns = shape[1] if len(shape) == 2 else math.prod(shape)
        return budget // columns * columns

    def validate_configuration(self, spec):
        sampling = spec.algorithm.sampling
        if (sampling.pairing != "none" or sampling.subspace.dimension
                or spec.algorithm.common.population_size < 2):
            raise ValueError("LOREN requires at least two independent full-space unpaired candidates")
        if (spec.runtime.noise_generation not in ("cpu", "device")
                or spec.tensors.indexing != "identity"
                or spec.tensors.noise_sharing != "independent"):
            raise ValueError("LOREN requires native Gaussian noise, identity indexing, and independent noise")

    def validate_layout(self, layout):
        require_layer_metadata(layout)
        if layout.indexing != "identity" or layout.noise_sharing != "independent":
            raise ValueError("LOREN requires identity indexing and independent noise")
        budget = layout.chunk_size or 1_000_000
        for tensor in layout.tensors:
            if len(tensor.shape) > 2 or self.block_width(tensor.shape, budget) == 0:
                raise ValueError(f"LOREN needs matrices/vectors and a chunk budget covering one row: {tensor.runtime_name}")

    def __init__(self, **configured):
        super().__init__(**configured)
        seed = self.setting("initialization_seed")
        if not seed.is_integer() or seed > 2**32 - 1:
            raise ValueError("initialization_seed must be a positive 32-bit integer.")

    @classmethod
    def run_name_parameters(cls, config):
        return {
            "lr": config.strategy_settings.get("learning_rate"),
            "sig": config.strategy_settings.get("sigma"),
            "sigRate": config.strategy_settings.get("sigma_update_rate"),
            "damping": config.strategy_settings.get("damping"),
        }

    def extra_workspace_bytes(self, births):
        # Packed tensors own independent factors for each logical projection.
        width = max((sum(shape[1] if len(shape) == 2 else math.prod(shape)
                         for _, _, shape in layer_ranges(birth)) for birth in births), default=0)
        return 3 * width * 4

    def prepare(self, perf_by_key):
        keys = tuple(sorted(int(key) for key in perf_by_key))
        count = len(keys)
        if count < 2:
            raise ValueError("LOREN's leave-one-out estimator requires at least two candidates.")
        rewards = [float(perf_by_key[key].get("avg_reward", 0.0)) for key in keys]
        if not all(math.isfinite(reward) for reward in rewards):
            raise ValueError("LOREN rewards must be finite.")
        mean = math.fsum(rewards) / count
        coefficients = {key: (reward - mean) / (count - 1)
                        for key, reward in zip(keys, rewards)}
        return {
            "advantages": {key: count * value for key, value in coefficients.items()},
            "coefficients": coefficients,
        }

    def weigh(self, prepared):
        coefficient = self.configured_setting("learning_rate") / self.setting("sigma")**2
        return {int(key): coefficient * float(value)
                for key, value in prepared["coefficients"].items()}

    def optimizer_update(self, prepared):
        return _LorenFactorUpdate(
            prepared["coefficients"], self.setting("sigma_update_rate"))

    def update(self, source_iteration, population, prepared, state=None):
        seeds = []
        for member in population:
            if len(member.terms) != 1 or next(iter(member.terms.values())) != 1.:
                raise ValueError("LOREN needs independent unit Gaussian directions")
            seeds.append(next(iter(member.terms)))
        if len(set(seeds)) != len(seeds) or set(map(int, prepared["coefficients"])) != {m.key for m in population}:
            raise ValueError("LOREN needs independent directions with matching reward keys")
        return super().update(source_iteration, population, prepared, state)
