"""Evolution strategies: one module per strategy, plus the framework they share.

Importing this package exposes the framework contract only. It deliberately does *not*
import the concrete strategy modules, so that a strategy module can safely
``from src.pipelines.es.strategies.base import ...`` without observing a
partially-initialized package.

Registration is a discovery step, not an import side effect: call
``src.pipelines.es.catalog.load_evolution_strategies()``, which imports every sibling module
here and returns the populated registry. Adding a strategy therefore means adding one
file — no edit to this file, to the registry, or to the CLI.
"""

from src.pipelines.es.strategies.base import (
    Birth,
    EvolutionState,
    EvolutionStateSnapshot,
    EvolutionStrategy,
    EvolutionUpdate,
    OptimizerChunkContext,
    OptimizerUpdate,
    Population,
    StateScope,
    StateVariable,
    centered_reward_statistics,
    weights_document,
)
from src.pipelines.es.state_values import StateCodec, register_state_codec

__all__ = [
    "Birth",
    "EvolutionState",
    "EvolutionStateSnapshot",
    "EvolutionStrategy",
    "EvolutionUpdate",
    "OptimizerChunkContext",
    "OptimizerUpdate",
    "Population",
    "StateScope",
    "StateVariable",
    "StateCodec",
    "register_state_codec",
    "centered_reward_statistics",
    "weights_document",
]
