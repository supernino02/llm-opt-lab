"""Discovery and registration of first-order optimization kernels."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Dict, Type


ALGORITHM_PACKAGE = "src.pipelines.first_order.algorithms"
ALGORITHM_REGISTRY: Dict[str, Type] = {}


def register_algorithm(cls: Type) -> Type:
    name = getattr(cls, "algorithm_name", None)
    if not name:
        raise ValueError(
            f"Cannot register {cls.__name__}: Missing 'algorithm_name' attribute."
        )
    normalized = str(name).lower()
    if normalized in ALGORITHM_REGISTRY:
        raise ValueError(f"First-order algorithm name collision: {normalized!r}.")
    ALGORITHM_REGISTRY[normalized] = cls
    return cls


def discover_algorithm_names() -> tuple[str, ...]:
    """Module names under the package, without importing them.

    Configuration selects from the registry, not from this. It exists so a test can assert that
    module names and declared ``algorithm_name`` values still agree.
    """
    package = importlib.import_module(ALGORITHM_PACKAGE)
    return tuple(sorted(
        name
        for _, name, _ in pkgutil.iter_modules(package.__path__)
        if not name.startswith("_") and name not in {"base"}
    ))


def load_algorithms() -> Dict[str, Type]:
    package = importlib.import_module(ALGORITHM_PACKAGE)
    for _, module_name, _ in pkgutil.iter_modules(package.__path__):
        if module_name.startswith("_") or module_name == "base":
            continue
        importlib.import_module(f"{ALGORITHM_PACKAGE}.{module_name}")
    return ALGORITHM_REGISTRY
