"""Linearized separable NES with canonical NES rank utilities.

This strategy keeps the SNES mean update and the canonical rank-based fitness
shaping, but replaces the multiplicative/exponential sigma update by its
first-order additive (linear) approximation.

For population size ``lambda`` and rank ``k`` (1 = best), the utility is

    u_k = max(0, log(lambda / 2 + 1) - log(k))
          / sum_j max(0, log(lambda / 2 + 1) - log(j))
          - 1 / lambda

and, coordinate-wise,

    theta_j = theta + sigma * epsilon_j
    theta'  = theta + learning_rate * sigma * sum_j(u_j * epsilon_j)

The canonical SNES scale update is

    sigma' = sigma * exp(
        (sigma_update_rate / 2)
        * sum_j(u_j * (epsilon_j**2 - 1))
    )

and this strategy deliberately uses its first-order Taylor approximation

    sigma' ~= sigma + (sigma_update_rate / 2) * sigma
                      * sum_j(u_j * (epsilon_j**2 - 1)).

References:
    - T. Schaul, T. Glasmachers, J. Schmidhuber (2011),
      "High Dimensions and Heavy Tails for Natural Evolution Strategies",
      GECCO 2011, Algorithm 1 (SNES update).
    - D. Wierstra, T. Schaul, T. Glasmachers, Y. Sun, J. Peters,
      J. Schmidhuber (2014), "Natural Evolution Strategies", JMLR 15,
      Section 3.1 (rank-based utility function) and Algorithm 6 (SNES).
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


class AdditiveSigmaUpdate(OptimizerUpdate):
    """Linearized SNES scale update.

    ``sigma += (rate / 2) * sigma * sum(u * (epsilon**2 - 1))``
    """

    supports_coordinate_sharing = True
    updated_state_variables = ("sigma",)

    def __init__(self, weights, rate):
        super().__init__(weights)
        self.rate = float(rate)

    def begin_chunk(self, context: OptimizerChunkContext):
        # Accumulate the SNES scale natural-gradient term
        #     sum_j u_j * (epsilon_j**2 - 1).
        return torch.zeros_like(context.theta, dtype=context.buffer_dtype)

    def observe_member(self, context, scratch, member, weight, epsilon):
        del context, member
        scratch = scratch.reshape(-1)[:epsilon.numel()].view(epsilon.shape)
        scratch.addcmul_(epsilon, epsilon, value=weight)
        scratch.add_(-weight)

    def end_chunk(self, context, scratch):
        if context.counts is not None:
            scratch.div_(context.counts.view(scratch.shape).clamp_min(1))
        # Schaul et al. (2011), Algorithm 1, uses
        #   sigma <- sigma * exp((eta_sigma / 2) * grad_sigma).
        # Here we intentionally linearize ONLY that exponential transform:
        #   exp(x) ~= 1 + x,
        # giving
        #   sigma <- sigma + (eta_sigma / 2) * sigma * grad_sigma.
        sigma = context.aligned("sigma")
        scratch.mul_(sigma).mul_(self.rate * 0.5)
        minimum_sigma = max(1e-7, torch.finfo(sigma.dtype).tiny)
        sigma.add_(scratch).clamp_min_(minimum_sigma)


@register_evolution_strategy
class SeparableNESLinearEvolutionStrategy(EvolutionStrategy):
    """SNES with canonical rank utilities and a linearized sigma update."""

    strategy_name = "snes_linear"
    requires_memberwise_noise = True
    state_spec = (StateVariable("sigma", StateScope.PER_TENSOR, setting="sigma", operator=DIAGONAL),)
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.0,
        "sigma_update_rate": 0.1,
    }
    model_scale = "sigma"

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            "lr": config.strategy_settings.get("learning_rate"),
            "sig": config.strategy_settings.get("sigma"),
            "sigRate": config.strategy_settings.get("sigma_update_rate"),
        }

    def prepare(self, perf_by_key):
        """Compute the canonical NES logarithmic rank utilities.

        Wierstra et al. (2014), Section 3.1:

            u_k = max(0, log(lambda/2 + 1) - log(k)) / Z - 1/lambda,

        where ``k=1`` is the best-ranked member and ``Z`` is the sum of the
        non-negative logarithmic rank weights over all ``lambda`` members.

        The paper defines utilities by rank rather than raw fitness. It does
        not prescribe a special equal-fitness rule; key order is therefore
        used only as a deterministic tie-breaker.
        """
        keys = tuple(sorted(int(key) for key in perf_by_key))
        population_size = len(keys)
        if not keys:
            return {"advantages": {}, "utilities": {}}

        rewards = {
            key: float(perf_by_key[key].get("avg_reward", 0.0)) for key in keys
        }
        ranked_keys = sorted(keys, key=lambda key: (-rewards[key], key))

        raw_rank_weights = [
            max(
                0.0,
                math.log(population_size / 2.0 + 1.0) - math.log(rank),
            )
            for rank in range(1, population_size + 1)
        ]
        normalizer = sum(raw_rank_weights)

        # Exact rank-utility transformation used in Wierstra et al. (2014),
        # Sec. 3.1. The subtraction by 1/lambda makes the utilities sum to 0.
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
        return AdditiveSigmaUpdate(
            prepared["utilities"],
            self.setting("sigma_update_rate"),
        )
