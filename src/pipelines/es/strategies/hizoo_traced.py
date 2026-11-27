"""Ordinary HiZOO with exact aggregate scale diagnostics for schedule replay."""
from src.pipelines.es.catalog import register_evolution_strategy
from src.pipelines.es.strategies._hizoo_traces import HiZOOTraceMixin, TRACE_STATE
from src.pipelines.es.strategies.hizoo import HiZOOEvolutionStrategy


@register_evolution_strategy
class TracedHiZOOEvolutionStrategy(HiZOOTraceMixin, HiZOOEvolutionStrategy):
    strategy_name = "hizoo_traced"
    state_spec = (*HiZOOEvolutionStrategy.state_spec, *TRACE_STATE)
