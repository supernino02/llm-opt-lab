"""Separable Natural Evolution Strategies (SNES).

This implementation follows the separable NES update of Wierstra et al. (2014):

    epsilon_j ~ N(0, I)
    theta_j   = theta + sigma * epsilon_j

After sorting the population by descending fitness, member at rank k receives

    u_k = max(0, log(lambda / 2 + 1) - log(k)) / Z - 1 / lambda

where

    Z = sum_{j=1}^lambda max(0, log(lambda / 2 + 1) - log(j)).

The distribution parameters are then updated as

    theta' = theta + learning_rate * sigma * sum_j(u_j * epsilon_j)

    sigma' = sigma * exp(
        sigma_update_rate / 2 * sum_j(u_j * (epsilon_j**2 - 1))
    )

Reference:
    D. Wierstra, T. Schaul, T. Glasmachers, Y. Sun, J. Peters,
    J. Schmidhuber (2014), "Natural Evolution Strategies", JMLR 15,
    Section 3.1 (fitness shaping) and Algorithm 6 (SNES).
    https://www.jmlr.org/papers/volume15/wierstra14a/wierstra14a.pdf

Important: utilities are assigned strictly by rank, as in the paper. There is no
special averaging or renormalization for equal-fitness members.
"""


import math
from typing import Any, Mapping

import torch

from src.pipelines.zeroth_order.operators import DIAGONAL
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy,
    OptimizerChunkContext,
    OptimizerUpdate,
    StateScope,
    StateVariable,
)


class MultiplicativeSigmaUpdate(OptimizerUpdate):
    """Apply the canonical SNES multiplicative scale update."""

    supports_coordinate_sharing = True
    updated_state_variables = ("sigma",)

    def __init__(self, weights, rate, minimum_sigma=1e-12, maximum_sigma=1.0):
        super().__init__(weights)
        self.rate = float(rate)
        self.minimum_sigma = float(minimum_sigma)
        self.maximum_sigma = float(maximum_sigma)

    def begin_chunk(self, context: OptimizerChunkContext):
        # Accumulate, coordinate-wise:
        #     grad_sigma = sum_j u_j * (epsilon_j**2 - 1)
        return torch.zeros_like(context.theta, dtype=context.buffer_dtype)

    def observe_member(self, context, scratch, member, weight, epsilon):
        del context, member
        scratch = scratch.reshape(-1)[:epsilon.numel()].view(epsilon.shape)
        scratch.addcmul_(epsilon, epsilon, value=weight)
        scratch.add_(-weight)

    def end_chunk(self, context, scratch):
        if context.counts is not None:
            scratch.div_(context.counts.view(scratch.shape).clamp_min(1))
        # Wierstra et al. (2014), Algorithm 6:
        #     sigma <- sigma * exp((eta_sigma / 2) * grad_sigma)
        sigma = context.aligned("sigma")
        scratch.mul_(self.rate * 0.5).exp_()

        minimum_sigma, maximum_sigma = _sigma_bounds(
            sigma.dtype, self.minimum_sigma, self.maximum_sigma
        )
        sigma.mul_(scratch).clamp_(minimum_sigma, maximum_sigma)


def _sigma_bounds(dtype, minimum, maximum):
    limits = torch.finfo(dtype)
    lower, upper = max(minimum, limits.tiny), min(maximum, limits.max)
    if lower > upper:
        raise ValueError("Configured sigma bounds have no safe range in the state dtype.")
    return lower, upper


@register_evolution_strategy
class SeparableNESEvolutionStrategy(EvolutionStrategy):
    """Canonical diagonal SNES with logarithmic rank utilities."""

    strategy_name = "snes"
    requires_memberwise_noise = True
    state_spec = (StateVariable("sigma", StateScope.PER_TENSOR, setting="sigma", operator=DIAGONAL),)
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.0,
        "sigma_update_rate": 0.1,
        "minimum_sigma": 1e-12,
        "maximum_sigma": 1.0,
    }
    model_scale = "sigma"

    def __init__(self, **configured: float):
        super().__init__(**configured)
        if self.setting("minimum_sigma") > self.setting("maximum_sigma"):
            raise ValueError("minimum_sigma must not exceed maximum_sigma.")

    def initialize_variable(self, variable, birth):
        if variable.name == "sigma":
            lower, upper = _sigma_bounds(
                variable.dtype or birth.state_dtype,
                self.setting("minimum_sigma"),
                self.setting("maximum_sigma"),
            )
            # Bound the scalar before conversion, avoiding overflow/underflow
            # when the configured initial sigma exceeds the state dtype range.
            initial = min(max(self.setting("sigma"), lower), upper)
            return torch.full_like(birth.theta, initial, dtype=variable.dtype or birth.state_dtype)
        return super().initialize_variable(variable, birth)

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            "lr": config.strategy_settings.get("learning_rate"),
            "sig": config.strategy_settings.get("sigma"),
            "sigRate": config.strategy_settings.get("sigma_update_rate"),
        }

    def prepare(self, perf_by_key):
        """Assign the paper's logarithmic utility directly by fitness rank.

        Wierstra et al. (2014), Section 3.1, defines z_k as the k-th best
        individual and assigns utility u_k from that rank. Consequently, equal
        fitness values do not trigger utility averaging here: once sorted, each
        population member receives the utility corresponding to its position.

        Python's stable sort preserves the pre-existing key order for exact
        fitness ties; this only makes the otherwise-unspecified ordering of tied
        members deterministic and does not alter the rank-utility formula.
        """
        keys = tuple(sorted(int(key) for key in perf_by_key))
        population_size = len(keys)
        if not keys:
            return {"advantages": {}, "utilities": {}}

        rewards = {
            key: float(perf_by_key[key].get("avg_reward", 0.0))
            for key in keys
        }

        # Paper semantics: sort by fitness, then assign u_k by rank k.
        # No tie-group averaging or utility renormalization is performed.
        ranked_keys = sorted(keys, key=lambda key: -rewards[key])

        raw_rank_weights = [
            max(
                0.0,
                math.log(population_size / 2.0 + 1.0) - math.log(rank),
            )
            for rank in range(1, population_size + 1)
        ]
        normalizer = sum(raw_rank_weights)

        ranked_utilities = [
            raw_weight / normalizer - 1.0 / population_size
            for raw_weight in raw_rank_weights
        ]

        utilities = {
            key: float(ranked_utilities[rank])
            for rank, key in enumerate(ranked_keys)
        }
        ordered_utilities = {key: utilities[key] for key in keys}
        return {"advantages": ordered_utilities, "utilities": ordered_utilities}

    def weigh(self, prepared):
        learning_rate = self.configured_setting("learning_rate")
        return {
            int(key): float(utility) * learning_rate
            for key, utility in prepared["utilities"].items()
        }

    def optimizer_update(self, prepared):
        return MultiplicativeSigmaUpdate(
            prepared["utilities"],
            self.setting("sigma_update_rate"),
            self.setting("minimum_sigma"),
            self.setting("maximum_sigma"),
        )
