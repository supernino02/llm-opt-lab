"""Z-score SNES with the first-order additive approximation to sigma adaptation.

Uses u_j = z_j / N and the same sigma-scaled mean update as snes_zscore:

    sigma' = sigma + sigma_update_rate / 2 * sigma * sum_j(u_j * (epsilon_j**2 - 1))
"""

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._snes_zscore import _ZScoreSNESMixin
from src.pipelines.zeroth_order.strategies.snes_linear import SeparableNESLinearEvolutionStrategy


@register_evolution_strategy
class ZScoreSeparableNESLinearEvolutionStrategy(
    _ZScoreSNESMixin, SeparableNESLinearEvolutionStrategy
):
    """Z-score SNES with a linearized scale update."""

    strategy_name = "snes_linear_zscore"
