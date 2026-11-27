"""Deterministic project, run, telemetry, and bin names."""

from __future__ import annotations

import re
from typing import Any, Mapping


def name_component(value: Any) -> str:
    """Normalize one backend-safe metric or bin component."""
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip())
    normalized = re.sub(r"[-_.]{2,}", "-", normalized).strip("-_.")
    return normalized or "unknown"


def format_value(value: Any) -> str:
    """Render one run parameter compactly and deterministically."""
    if isinstance(value, bool):
        return "" if value else "off"
    text = f"{value:g}" if isinstance(value, float) else str(value)
    return name_component(text)


def run_name(algorithm: str, parameters: Mapping[str, Any]) -> str:
    """Build ``ALGORITHM_keyvalue_..._hash`` while omitting unset parameters."""
    import hashlib
    import json
    parts = [name_component(algorithm).upper()]
    
    # Deterministic short hash based on the parameters
    hash_input = json.dumps(
        {k: parameters[k] for k in sorted(parameters.keys())},
        default=str,
        sort_keys=True
    )
    short_hash = hashlib.shake_128(hash_input.encode()).hexdigest(2)
    
    for key, value in parameters.items():
        if value is None or value is False:
            continue
        key_norm = name_component(key)
        val_str = format_value(value)
        if isinstance(value, bool) and value is True:
            parts.append(key_norm)
        else:
            parts.append(f"{key_norm}{val_str}")
            
    parts.append(short_hash)
    return "_".join(parts)


def lora_name_parameters(model_config: Any) -> dict[str, Any]:
    """Describe LoRA source and topology without coupling naming to a pipeline."""
    lora = getattr(model_config, "lora", None)
    if lora is None:
        return {}
    if lora.path is None:
        parameters = {}
        if getattr(lora, "rank", None):
            parameters["r"] = getattr(lora, "rank")
        if getattr(lora, "alpha", None):
            parameters["a"] = getattr(lora, "alpha")
    else:
        parameters = {"lora-adapter": getattr(lora, "path", None)}
    return parameters
