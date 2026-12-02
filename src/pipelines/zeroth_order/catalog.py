"""Discovery of ZO strategies without leaking them into the shared catalog."""

from typing import Dict, Type

from src.core.catalog import import_package_modules


EVOLUTION_STRATEGY_REGISTRY: Dict[str, Type] = {}
EVOLUTION_STRATEGY_PACKAGE = "src.pipelines.zeroth_order.strategies"


# Names written by releases before the thesis terminology was adopted.
_PREVIOUS_NAMES = {
    "hizoo_scalar": "s-hizoo",
    "hizoo_permuted": "p-hizoo",
    "lozo_matched": "n-lozo",
    "snes_zscore": "z-snes",
    "snes_permuted": "p-snes",
    "snes_linear": "snes-linear",
    "snes_linear_zscore": "z-snes-linear",
}


def canonical_strategy_name(name: str) -> str:
    return _PREVIOUS_NAMES.get(name, name)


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
