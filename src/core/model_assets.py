"""Lazy model snapshot and tokenizer preparation shared by entrypoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.configuration import ModelConfig
from src.core.errors import CLIArgumentError


_IGNORED_MODEL_ASSETS = (
    "onnx/*",
    "*.onnx",
    "*.gguf",
    "*.tflite",
    "*.msgpack",
)


def resolve_model_snapshot(model: ModelConfig) -> Path:
    """Return a usable local model directory, downloading it when necessary."""
    local_path = Path(model.id).expanduser()
    if local_path.exists():
        if not local_path.is_dir():
            raise CLIArgumentError(f"local model path must be a directory: {local_path}")
        local_path = local_path.resolve()
        if (local_path / "config.json").is_file():
            return local_path
        from src.core.es_checkpoint_export import (
            export_es_checkpoint,
            is_es_checkpoint_directory,
        )

        if is_es_checkpoint_directory(local_path):
            return export_es_checkpoint(local_path)
        return local_path

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        model.id,
        ignore_patterns=_IGNORED_MODEL_ASSETS,
    )).resolve()


def load_tokenizer(
    model: ModelConfig,
    *,
    padding_side: str | None = None,
    model_path: str | Path | None = None,
) -> Any:
    """Load the tokenizer described by the shared model configuration."""
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {
        "trust_remote_code": False,
    }
    if padding_side is not None:
        kwargs["padding_side"] = padding_side
    return AutoTokenizer.from_pretrained(
        str(model_path) if model_path is not None else model.id,
        **kwargs,
    )
