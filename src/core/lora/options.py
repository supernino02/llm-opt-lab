"""Pipeline-neutral LoRA option validation."""

from __future__ import annotations

from typing import Iterable, Sequence


def lora_enabled(lora: int | None, adapter_path: str | None) -> bool:
    """Return whether either public LoRA construction source was selected."""
    return lora is not None or adapter_path is not None


def validate_target_modules(target_modules: Sequence[str]) -> tuple[str, ...]:
    """Validate and normalize the shared generated-adapter module list."""
    if isinstance(target_modules, (str, bytes)) or not isinstance(
        target_modules,
        Sequence,
    ):
        raise ValueError("target_modules must be a non-empty list.")
    normalized = tuple(target_modules)
    if not normalized:
        raise ValueError("target_modules must contain at least one module.")
    if any(
        not isinstance(module, str) or not module.strip()
        for module in normalized
    ):
        raise ValueError(
            "target_modules entries must be non-empty strings."
        )
    if len(set(normalized)) != len(normalized):
        raise ValueError("target_modules cannot contain duplicates.")
    return normalized


def target_modules_match(
    saved: Iterable[str],
    requested: Iterable[str],
) -> bool:
    """Compare validated target-module collections without imposing order."""
    if isinstance(saved, (str, bytes)) or isinstance(requested, (str, bytes)):
        raise ValueError("target_modules must be a non-empty collection.")
    saved_modules = validate_target_modules(tuple(saved))
    requested_modules = validate_target_modules(tuple(requested))
    return frozenset(saved_modules) == frozenset(requested_modules)
