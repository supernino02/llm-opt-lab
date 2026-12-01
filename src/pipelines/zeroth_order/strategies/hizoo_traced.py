"""Ordinary HiZOO with exact aggregate scale diagnostics for schedule replay."""
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._hizoo_traces import HiZOOTraceMixin, TRACE_STATE
from src.pipelines.zeroth_order.strategies.hizoo import HiZOOEvolutionStrategy


@register_evolution_strategy
class TracedHiZOOEvolutionStrategy(HiZOOTraceMixin, HiZOOEvolutionStrategy):
    strategy_name = "hizoo_traced"
    state_spec = (*HiZOOEvolutionStrategy.state_spec, *TRACE_STATE)
