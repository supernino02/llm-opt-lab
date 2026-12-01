"""Materialize native ZO checkpoints as loadable Hugging Face models."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.core.configuration import ModelConfig
from src.core.errors import CLIArgumentError


EXPORT_DIRECTORY_NAME = "model"
EXPORT_MANIFEST_NAME = "es_export.json"
EXPORT_MAX_SHARD_SIZE = "256MB"
SUPPORTED_MODEL_TYPES = frozenset({"llama", "qwen2"})
_ITERATION_NAME = re.compile(r"^iteration_(\d+)$")
_MODEL_WEIGHT_SUFFIXES = frozenset(
    {
        ".bin",
        ".ckpt",
        ".gguf",
        ".h5",
        ".msgpack",
        ".onnx",
        ".pt",
        ".pth",
        ".safetensors",
        ".tflite",
    }
)
_MODEL_WEIGHT_INDEX_SUFFIXES = (".bin.index.json", ".safetensors.index.json")


def is_zo_checkpoint_directory(path: str | Path) -> bool:
    directory = Path(path).expanduser()
    return (
        directory.is_dir()
        and (directory / "model.pt").is_file()
        and (directory / "perturbation_model.json").is_file()
    )


def checkpoint_source(
    checkpoint: str | Path,
) -> tuple[Path, int, ModelConfig]:
    checkpoint_dir = Path(checkpoint).expanduser().resolve()
    match = _ITERATION_NAME.fullmatch(checkpoint_dir.parent.name)
    if (
        checkpoint_dir.name != "checkpoint"
        or checkpoint_dir.parent.parent.name != "iterations"
        or match is None
    ):
        raise CLIArgumentError(
            "ZO model checkpoints must be located at "
            "<run>/iterations/iteration_N/checkpoint."
        )
    run_dir = checkpoint_dir.parent.parent.parent
    config_path = run_dir / "config.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CLIArgumentError(
            f"Could not read the source run configuration at {config_path}: {exc}"
        ) from exc
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise CLIArgumentError(
            f"Source run configuration has no model mapping: {config_path}"
        )
    model = ModelConfig.model_validate(dict(config["model"]))
    if model.lora is not None:
        raise CLIArgumentError(
            "LoRA ZO checkpoints contain adapter tensors, not a complete native model."
        )
    return run_dir, int(match.group(1)), model


def checkpoint_base_model(checkpoint: str | Path) -> ModelConfig:
    """Follow checkpoint parents without opening any model-weight payload."""
    current = Path(checkpoint).expanduser().resolve()
    while True:
        run_dir, _, model = checkpoint_source(current)
        layout_path = run_dir / "assets" / "tensor_layout.json"
        if layout_path.is_file():
            recorded = json.loads(layout_path.read_text())
            layout = recorded.get("layout", {})
            selection = layout.get("selection", {})
            nondefault = layout.get("indexing", "identity") != "identity" or any(
                value is not None and value != [] for value in selection.values()
            )
            if nondefault:
                pinned = recorded.get("base_model", {}).get("path")
                if not pinned or not (Path(pinned) / "config.json").is_file():
                    raise CLIArgumentError("Selected checkpoint requires its recorded original base model snapshot")
                model = model.model_copy(update={"id": pinned})
        parent = Path(model.id).expanduser()
        if not is_zo_checkpoint_directory(parent):
            return model
        current = parent.resolve()


def unpack_vllm_decoder_state_dict(
    state: Mapping[str, Any],
    config: Any,
    *, partial: bool = False,
) -> dict[str, Any]:
    """Convert vLLM's packed Qwen2/Llama parameters to Hugging Face names."""
    hidden_size = int(config.hidden_size)
    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(config.num_key_value_heads)
    head_dim = int(getattr(config, "head_dim", hidden_size // num_heads))
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    intermediate_size = int(config.intermediate_size)

    converted: dict[str, Any] = {}
    qkv_count = 0
    gate_up_count = 0
    for name, tensor in state.items():
        if name.endswith(".self_attn.qkv_proj.weight"):
            prefix = name.removesuffix("qkv_proj.weight")
            q, k, v = tensor.split((q_size, kv_size, kv_size), dim=0)
            converted[f"{prefix}q_proj.weight"] = q
            converted[f"{prefix}k_proj.weight"] = k
            converted[f"{prefix}v_proj.weight"] = v
            qkv_count += 1
        elif name.endswith(".self_attn.qkv_proj.bias"):
            prefix = name.removesuffix("qkv_proj.bias")
            q, k, v = tensor.split((q_size, kv_size, kv_size), dim=0)
            converted[f"{prefix}q_proj.bias"] = q
            converted[f"{prefix}k_proj.bias"] = k
            converted[f"{prefix}v_proj.bias"] = v
        elif name.endswith(".mlp.gate_up_proj.bias"):
            prefix = name.removesuffix("gate_up_proj.bias")
            gate, up = tensor.split((intermediate_size, intermediate_size), dim=0)
            converted[f"{prefix}gate_proj.bias"] = gate
            converted[f"{prefix}up_proj.bias"] = up
        elif name.endswith(".mlp.gate_up_proj.weight"):
            prefix = name.removesuffix("gate_up_proj.weight")
            gate, up = tensor.split((intermediate_size, intermediate_size), dim=0)
            converted[f"{prefix}gate_proj.weight"] = gate
            converted[f"{prefix}up_proj.weight"] = up
            gate_up_count += 1
        else:
            converted[name] = tensor.contiguous()

    expected_layers = int(config.num_hidden_layers)
    if not partial and (qkv_count != expected_layers or gate_up_count != expected_layers):
        raise CLIArgumentError(
            "The ZO checkpoint does not contain one packed QKV and gate/up tensor "
            f"for each of the {expected_layers} decoder layers."
        )
    if any("qkv_proj" in name or "gate_up_proj" in name for name in converted):
        raise CLIArgumentError("The checkpoint contains unsupported packed tensors.")
    if not partial and not bool(config.tie_word_embeddings) and "lm_head.weight" not in converted:
        raise CLIArgumentError("The untied checkpoint has no lm_head.weight tensor.")
    return converted


def merge_selected_decoder_state(
    state: Mapping[str, Any], config: Any, base: Mapping[str, Any],
) -> dict[str, Any]:
    """Overlay selected native tensors onto the original HF weights on CPU."""
    converted = unpack_vllm_decoder_state_dict(state, config, partial=True)
    result = dict(base)
    for name, tensor in converted.items():
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            # vLLM pads the vocabulary to its parallel embedding alignment.
            tensor = tensor[:int(config.vocab_size)].contiguous()
        if name not in result or result[name].shape != tensor.shape:
            raise CLIArgumentError(f"Selected checkpoint tensor does not match its base: {name}")
        result[name] = tensor
    if bool(config.tie_word_embeddings):
        result.pop("lm_head.weight", None)
    return result


def _base_state(snapshot: Path, dtype: Any) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    for suffix in ("safetensors", "bin"):
        index = snapshot / ("model.safetensors.index.json" if suffix == "safetensors" else "pytorch_model.bin.index.json")
        single = snapshot / ("model.safetensors" if suffix == "safetensors" else "pytorch_model.bin")
        if index.is_file():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        elif single.is_file():
            files = [single.name]
        else:
            continue
        result = {}
        for name in files:
            if suffix == "safetensors":
                with safe_open(str(snapshot / name), framework="pt", device="cpu") as stream:
                    for key in stream.keys():
                        result[key] = stream.get_tensor(key).to(dtype=dtype)
            else:
                shard = torch.load(snapshot / name, map_location="cpu", weights_only=True, mmap=True)
                result.update({key: tensor.to(dtype=dtype) for key, tensor in shard.items()})
        # HF checkpoints can omit either alias for tied input/output weights.
        if "model.embed_tokens.weight" not in result and "lm_head.weight" in result:
            result["model.embed_tokens.weight"] = result["lm_head.weight"]
        return result
    raise CLIArgumentError(f"Cannot find base model weights for partial ZO export: {snapshot}")


def _existing_export(destination: Path) -> bool:
    return (
        (destination / "config.json").is_file()
        and (destination / EXPORT_MANIFEST_NAME).is_file()
        and (
            (destination / "model.safetensors").is_file()
            or (destination / "model.safetensors.index.json").is_file()
        )
    )


def _save_sharded_state_dict(state: Mapping[str, Any], destination: Path) -> None:
    from huggingface_hub import split_torch_state_dict_into_shards
    from safetensors.torch import save_file

    split = split_torch_state_dict_into_shards(
        dict(state),
        max_shard_size=EXPORT_MAX_SHARD_SIZE,
    )
    for filename, names in split.filename_to_tensors.items():
        shard = {}
        for name in names:
            tensor = state[name]
            storage_bytes = tensor.untyped_storage().nbytes()
            tensor_bytes = tensor.numel() * tensor.element_size()
            shard[name] = tensor if storage_bytes == tensor_bytes else tensor.clone()
        save_file(
            shard,
            str(destination / filename),
            metadata={"format": "pt"},
        )
        del shard
    if split.is_sharded:
        index = {
            "metadata": split.metadata,
            "weight_map": split.tensor_to_filename,
        }
        (destination / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def _copy_model_assets(source: Path, destination: Path) -> None:
    """Copy tokenizer and optional remote-code assets without base-model weights."""
    for asset in source.rglob("*"):
        if not asset.is_file():
            continue
        relative = asset.relative_to(source)
        if (
            relative == Path("config.json")
            or asset.suffix in _MODEL_WEIGHT_SUFFIXES
            or asset.name.endswith(_MODEL_WEIGHT_INDEX_SUFFIXES)
        ):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(asset, target)


def export_zo_checkpoint(
    checkpoint: str | Path,
    output: str | Path | None = None,
) -> Path:
    """Export one complete native ZO iteration checkpoint as a local HF model."""
    checkpoint_dir = Path(checkpoint).expanduser().resolve()
    if not is_zo_checkpoint_directory(checkpoint_dir):
        raise CLIArgumentError(
            f"Not a complete native ZO model checkpoint: {checkpoint_dir}"
        )
    run_dir, source_iteration, source_model = checkpoint_source(checkpoint_dir)
    destination = (
        Path(output).expanduser().resolve()
        if output is not None
        else checkpoint_dir / EXPORT_DIRECTORY_NAME
    )
    if _existing_export(destination):
        return destination
    if destination.exists():
        raise FileExistsError(
            f"ZO model export destination already exists but is incomplete: {destination}"
        )

    from src.core.model_assets import resolve_model_snapshot

    import torch
    from transformers import AutoConfig

    payload = torch.load(checkpoint_dir / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or payload.get("es_format_version") != 4:
        raise CLIArgumentError("Unsupported ZO checkpoint format; expected version 4")
    layout = payload.get("tensor_layout") if isinstance(payload, dict) else None
    if layout is not None:
        layout_path = run_dir / "assets" / "tensor_layout.json"
        try:
            recorded = json.loads(layout_path.read_text())
        except (OSError, ValueError) as exc:
            raise CLIArgumentError("Selected checkpoint export requires its run tensor layout manifest") from exc
        if recorded.get("layout") != layout:
            raise CLIArgumentError("Checkpoint and run tensor layouts disagree")
        pinned = recorded.get("base_model", {}).get("path")
        if not pinned or not (Path(pinned) / "config.json").is_file():
            raise CLIArgumentError("Selected checkpoint requires its recorded original base model snapshot")
        source_model = source_model.model_copy(update={"id": pinned})
    base_snapshot = resolve_model_snapshot(source_model)

    config = AutoConfig.from_pretrained(
        str(base_snapshot),
        trust_remote_code=False,
    )
    if config.model_type not in SUPPORTED_MODEL_TYPES:
        raise CLIArgumentError(
            "Native ZO checkpoint export supports the model families used by the ZO pipeline "
            f"({', '.join(sorted(SUPPORTED_MODEL_TYPES))}); "
            f"found model_type={config.model_type!r}."
        )

    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("model_state"), Mapping)
    ):
        raise CLIArgumentError(
            f"ZO checkpoint model payload is malformed: {checkpoint_dir / 'model.pt'}"
        )
    state = payload["model_state"]
    if not state:
        raise CLIArgumentError("ZO checkpoint model_state is empty.")
    if layout is not None:
        if list(state) != [entry["runtime_name"] for entry in layout["tensors"]]:
            raise CLIArgumentError("Checkpoint parameter names do not match its selected layout")
        for entry in layout["tensors"]:
            tensor = state[entry["runtime_name"]]
            if tuple(tensor.shape) != tuple(entry["shape"]) or str(tensor.dtype).removeprefix("torch.") != entry["dtype"]:
                raise CLIArgumentError("Checkpoint parameter shape/dtype differs from its selected layout")
    converted = unpack_vllm_decoder_state_dict(state, config, partial=layout is not None)
    dtypes = {tensor.dtype for tensor in converted.values()}
    if len(dtypes) != 1:
        raise CLIArgumentError(
            f"ZO checkpoint model tensors use mixed dtypes: {sorted(map(str, dtypes))}"
        )
    dtype = next(iter(dtypes))
    config.dtype = dtype
    if layout is not None:
        converted = merge_selected_decoder_state(state, config, _base_state(base_snapshot, dtype))

    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    temporary.mkdir(parents=True)
    try:
        _copy_model_assets(base_snapshot, temporary)
        config.save_pretrained(temporary)
        _save_sharded_state_dict(converted, temporary)
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_run": str(run_dir),
            "source_checkpoint": str(checkpoint_dir),
            "source_iteration": source_iteration,
            "includes_updates_through_iteration": source_iteration,
            "parent_model": source_model.model_dump(mode="json"),
            "base_model_snapshot": str(base_snapshot),
            "model_type": config.model_type,
            "parameter_count": sum(tensor.numel() for tensor in converted.values()),
            "tensor_count": len(converted),
            "dtype": str(dtype).removeprefix("torch."),
        }
        (temporary / EXPORT_MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination
