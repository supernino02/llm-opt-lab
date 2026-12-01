"""Discovery of ZO strategies without leaking them into the shared catalog."""

from typing import Dict, Type

from src.core.catalog import import_package_modules


EVOLUTION_STRATEGY_REGISTRY: Dict[str, Type] = {}
EVOLUTION_STRATEGY_PACKAGE = "src.pipelines.zeroth_order.strategies"


def load_evolution_strategies() -> Dict[str, Type]:
    """Discover strategy modules lazily so decorator imports remain acyclic."""
    import_package_modules(EVOLUTION_STRATEGY_PACKAGE)
    return EVOLUTION_STRATEGY_REGISTRY


def register_evolution_strategy(cls: Type) -> Type:
    strategy_name = getattr(cls, "strategy_name", None)
    if not strategy_name:
        raise ValueError(
            f"Cannot register {cls.__name__}: Missing 'strategy_name' attribute."
        )
    target_name = strategy_name.lower()
    if target_name in EVOLUTION_STRATEGY_REGISTRY:
        raise ValueError(f"Evolution strategy name collision: '{target_name}'.")
    EVOLUTION_STRATEGY_REGISTRY[target_name] = cls
    return cls
