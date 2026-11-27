"""Canonical LoRA configuration fingerprints used by durable checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

_COMPATIBILITY_DEFAULTS: dict[str, Any] = {
    "r": 8,
    "lora_alpha": 8,
    "lora_dropout": 0.0,
    "bias": "none",
    "task_type": None,
    "target_modules": None,
    "exclude_modules": None,
    "fan_in_fan_out": False,
    "use_rslora": False,
    "use_dora": False,
    "modules_to_save": None,
    "trainable_token_indices": None,
    "rank_pattern": {},
    "alpha_pattern": {},
    "layers_to_transform": None,
    "layers_pattern": None,
    "layer_replication": None,
    "target_parameters": None,
    "lora_bias": False,
    "use_qalora": False,
    "qalora_group_size": 16,
    "megatron_config": None,
    "megatron_core": "megatron.core",
}
_NON_SEMANTIC_FIELDS = frozenset(
    {
        "inference_mode",
        "base_model_name_or_path",
        "revision",
        "runtime_config",
        "auto_mapping",
        "init_lora_weights",
        "loftq_config",
        "eva_config",
        "corda_config",
    }
)
_SEPARATELY_VALIDATED_FIELDS = frozenset({"peft_type"})
_SORTED_COLLECTION_FIELDS = frozenset({"target_modules", "exclude_modules"})
_EMPTY_AS_NONE_FIELDS = frozenset(
    {
        "modules_to_save",
        "trainable_token_indices",
        "layers_to_transform",
        "layers_pattern",
        "layer_replication",
        "target_parameters",
    }
)


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _normalized(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (set, frozenset, tuple)):
        normalized = [_normalized(item) for item in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
    if isinstance(value, list):
        return [_normalized(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_adapter_config(
    adapter_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the canonical compatibility representation used by checkpoints."""
    compatibility: dict[str, Any] = {}
    for field, default in _COMPATIBILITY_DEFAULTS.items():
        value = adapter_config.get(field, default)
        if field in _EMPTY_AS_NONE_FIELDS and value in ([], {}, ()):
            value = None
        normalized = _normalized(value)
        if field in _SORTED_COLLECTION_FIELDS and isinstance(normalized, list):
            normalized = sorted(
                normalized,
                key=lambda item: json.dumps(
                    item, sort_keys=True, separators=(",", ":")
                ),
            )
        compatibility[field] = normalized

    classified = (
        set(_COMPATIBILITY_DEFAULTS)
        | set(_NON_SEMANTIC_FIELDS)
        | set(_SEPARATELY_VALIDATED_FIELDS)
    )
    extensions = {
        str(key): _normalized(value)
        for key, value in sorted(
            adapter_config.items(), key=lambda item: str(item[0])
        )
        if key not in classified
    }
    return {
        "compatibility": compatibility,
        "extensions": extensions,
    }


def canonical_adapter_config_fingerprint(
    canonical_config: Mapping[str, Any],
) -> str:
    """Hash an explicitly canonical adapter configuration deterministically."""
    canonical = _normalized(canonical_config)
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def adapter_config_fingerprint(adapter_config: Mapping[str, Any]) -> str:
    """Canonicalize and hash a raw adapter configuration deterministically."""
    return canonical_adapter_config_fingerprint(
        canonical_adapter_config(adapter_config)
    )


def unclassified_adapter_fields(
    canonical_config: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return extension keys whose behavior has not yet been classified."""
    extensions = canonical_config.get("extensions", {})
    if not isinstance(extensions, Mapping):
        return ()
    return tuple(sorted(str(key) for key in extensions))
