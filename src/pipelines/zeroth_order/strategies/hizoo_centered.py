"""HiZOO with the centered Hessian estimator from Equation (4) and Appendix H.2."""

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.hizoo import HiZOOEvolutionStrategy


@register_evolution_strategy
class CenteredHiZOOEvolutionStrategy(HiZOOEvolutionStrategy):
    """Retain the u**2 - 1 term; all other operations follow HiZOO Algorithm 1."""

    strategy_name = "hizoo_centered"
    centered_estimator = True
