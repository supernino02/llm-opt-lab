"""Separable Natural Evolution Strategies with permuted utilities for sigma update."""

import random

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.separable_nes import (
    MultiplicativeSigmaUpdate,
    SeparableNESEvolutionStrategy,
)


@register_evolution_strategy
class SeparableNESPermutedEvolutionStrategy(SeparableNESEvolutionStrategy):
    """Canonical diagonal SNES with permuted utilities for the sigma update."""

    strategy_name = "snes_permuted"

    def optimizer_update(self, prepared):
        utilities = prepared["utilities"]

        # Shuffle utilities only for the sigma update.
        # The mean update still uses the original utilities.
        keys = list(utilities.keys())
        shuffled = list(utilities.values())
        random.shuffle(shuffled)

        return MultiplicativeSigmaUpdate(
            dict(zip(keys, shuffled)),
            self.setting("sigma_update_rate"),
            self.setting("minimum_sigma"),
            self.setting("maximum_sigma"),
        )