"""PEFT adapter construction, persistence, and durable validation."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.core.errors import CLIArgumentError
from src.core.lora.options import validate_target_modules


GENERATED_ADAPTER_DIRNAME = "generated_lora_adapter"
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")


def initialize_peft_lora(
    model: Any,
    *,
    rank: int,
    alpha: int,
    target_modules: Sequence[str],
) -> Any:
    """Wrap a model with the shared ordinary PEFT LoRA configuration."""
    modules = validate_target_modules(target_modules)
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or rank <= 0
        or not isinstance(alpha, int)
        or isinstance(alpha, bool)
        or alpha <= 0
    ):
        raise ValueError("Generated LoRA rank and alpha must be greater than zero.")
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise CLIArgumentError(
            "Generating a LoRA adapter requires the 'peft' package."
        ) from exc
    return get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(modules),
        ),
    )


def save_generated_peft_lora_adapter(
    model: Any,
    adapter_path: Path,
    *,
    rank: int,
    alpha: int,
    target_modules: Sequence[str],
) -> Any:
    """Initialize and cleanup-protect a generated PEFT adapter write."""
    destination = Path(adapter_path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"Generated LoRA adapter destination already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    wrapper = initialize_peft_lora(
        model,
        rank=rank,
        alpha=alpha,
        target_modules=target_modules,
    )
    try:
        wrapper.save_pretrained(
            str(destination),
            safe_serialization=True,
            save_embedding_layers=False,
        )
    except Exception:
        if destination.exists():
            shutil.rmtree(destination, ignore_errors=True)
        raise
    return wrapper


def read_adapter_config(directory: Path) -> dict[str, Any]:
    """Read one complete PEFT adapter configuration with concise diagnostics."""
    adapter_dir = Path(directory).expanduser().resolve()
    if not adapter_dir.is_dir():
        raise CLIArgumentError(f"LoRA adapter directory does not exist: {adapter_dir}")
    config_path = adapter_dir / ADAPTER_CONFIG_NAME
    if not config_path.is_file():
        raise CLIArgumentError(
            f"LoRA adapter configuration not found at {config_path}."
        )
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CLIArgumentError(
            f"LoRA adapter configuration could not be read at {config_path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise CLIArgumentError(
            f"LoRA adapter configuration must be a JSON object: {config_path}"
        )
    return value


def require_adapter_weights(directory: Path) -> Path:
    """Return the supported PEFT weight file or reject an incomplete artifact."""
    adapter_dir = Path(directory).expanduser().resolve()
    for name in ADAPTER_WEIGHT_NAMES:
        candidate = adapter_dir / name
        if candidate.is_file():
            return candidate
    expected = " or ".join(ADAPTER_WEIGHT_NAMES)
    raise CLIArgumentError(
        f"LoRA adapter weights are missing from {adapter_dir}; expected {expected}."
    )


def resolve_adapter_rank(
    adapter_config: Mapping[str, Any],
    requested_rank: int | None,
) -> int:
    """Apply saved-rank authority and an optional configuration assertion."""
    saved_rank = adapter_config.get("r")
    if (
        not isinstance(saved_rank, int)
        or isinstance(saved_rank, bool)
        or saved_rank <= 0
    ):
        raise CLIArgumentError(
            "LoRA adapter_config.json must contain a positive integer 'r'."
        )
    if requested_rank is not None and requested_rank != saved_rank:
        raise CLIArgumentError(
            f"model.lora.rank={requested_rank} does not match adapter rank {saved_rank}."
        )
    return saved_rank


def resolve_adapter_alpha(
    adapter_config: Mapping[str, Any],
    requested_alpha: int | None,
) -> tuple[int | float | None, bool]:
    """Return the saved alpha and whether a configuration assertion disagrees."""
    saved_alpha = adapter_config.get("lora_alpha")
    if saved_alpha is not None and (
        isinstance(saved_alpha, bool)
        or not isinstance(saved_alpha, (int, float))
        or not math.isfinite(float(saved_alpha))
        or saved_alpha <= 0
    ):
        raise CLIArgumentError(
            "LoRA adapter_config.json field 'lora_alpha' must be a positive number."
        )
    mismatch = (
        requested_alpha is not None
        and saved_alpha is not None
        and requested_alpha != saved_alpha
    )
    return saved_alpha, mismatch


def validate_adapter_config(adapter_config: Mapping[str, Any]) -> None:
    """Reject PEFT extensions outside the adapter-only checkpoint contract."""
    peft_type = str(adapter_config.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise CLIArgumentError(
            "Only PEFT LoRA adapters are supported; "
            f"adapter_config.json has peft_type={adapter_config.get('peft_type')!r}."
        )
    task_type = str(adapter_config.get("task_type", "")).upper()
    if task_type != "CAUSAL_LM":
        raise CLIArgumentError(
            "FO LoRA requires task_type='CAUSAL_LM'; "
            f"saved task_type={adapter_config.get('task_type')!r}."
        )
    bias = adapter_config.get("bias", "none")
    if bias != "none":
        raise CLIArgumentError(
            "FO LoRA v1 requires bias='none' so base-model biases remain frozen; "
            f"saved bias={bias!r}."
        )
    for field in ("modules_to_save", "trainable_token_indices"):
        value = adapter_config.get(field)
        if value not in (None, [], {}, ()):
            raise CLIArgumentError(
                f"FO LoRA v1 does not support non-empty {field!r}; its state is "
                "outside the adapter-only checkpoint contract."
            )
    if adapter_config.get("use_qalora") is True:
        raise CLIArgumentError("QLoRA/quantized LoRA adapters are not supported.")
    initializer = adapter_config.get("init_lora_weights", True)
    ordinary_initializer = isinstance(initializer, bool) or (
        isinstance(initializer, str) and initializer.lower() == "gaussian"
    )
    if not ordinary_initializer:
        raise CLIArgumentError(
            "FO LoRA v1 deliberately supports only ordinary adapter initialization "
            "(true, false, or 'gaussian'). Some advanced modes, including PiSSA, "
            "OLoRA, and CorDA, can rewrite base-model weights during attachment; "
            "the remaining advanced modes are also outside the v1 contract. "
            f"Saved init_lora_weights={initializer!r}."
        )
    if adapter_config.get("loftq_config"):
        raise CLIArgumentError(
            "Quantization-specific LoRA initialization is not supported."
        )
    resolve_adapter_rank(adapter_config, None)
    resolve_adapter_alpha(adapter_config, None)
