"""Z-score SNES control that permutes utilities only for sigma adaptation."""

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._snes_zscore import _ZScoreSNESMixin
from src.pipelines.zeroth_order.strategies.separable_nes_permuted import (
    SeparableNESPermutedEvolutionStrategy,
)


@register_evolution_strategy
class ZScoreSeparableNESPermutedEvolutionStrategy(
    _ZScoreSNESMixin, SeparableNESPermutedEvolutionStrategy
):
    """Keep the z-score mean direction and shuffle the scale-update utilities."""

    strategy_name = "snes_permuted_zscore"
