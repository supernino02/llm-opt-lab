"""ZO import path for the shared, allocation-independent tensor layout resolver."""
from src.core.tensor_layout import (
    TensorDescriptor, TensorLayout, TensorSelectionConfig, describe,
    estimated_catalog, model_catalog, resolve_layout,
)

__all__ = [
    "TensorDescriptor", "TensorLayout", "TensorSelectionConfig", "describe",
    "estimated_catalog", "model_catalog", "resolve_layout",
]
