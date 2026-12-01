"""Diagonal SNES with z-score utilities and multiplicative sigma adaptation.

For z_j = (reward_j - mean_reward) / std_reward and u_j = z_j / N:

    theta' = theta + learning_rate * sigma * sum_j(u_j * epsilon_j)
    sigma' = sigma * exp(sigma_update_rate / 2 * sum_j(u_j * (epsilon_j**2 - 1)))

Tied rewards leave both parameters unchanged. Setting sigma_update_rate to zero
uses the fixed-sigma isotropic ES mean update without adaptive sigma clipping.
"""

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._snes_zscore import _ZScoreSNESMixin
from src.pipelines.zeroth_order.strategies.separable_nes import SeparableNESEvolutionStrategy


@register_evolution_strategy
class ZScoreSeparableNESEvolutionStrategy(_ZScoreSNESMixin, SeparableNESEvolutionStrategy):
    """Z-score SNES with the canonical exponential scale update."""

    strategy_name = "snes_zscore"
