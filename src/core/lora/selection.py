"""Resolve logical LoRA placement and eligibility without loading model weights."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from src.core.configuration import TensorSelectionConfig
from src.core.tensor_layout import TensorLayout, estimated_catalog, resolve_layout
from src.core.lora.adapters import read_adapter_config, require_adapter_weights, resolve_adapter_rank


_PROJECTIONS = {
    "attention.qkv.q": "self_attn.q_proj",
    "attention.qkv.k": "self_attn.k_proj",
    "attention.qkv.v": "self_attn.v_proj",
    "attention.out": "self_attn.o_proj",
    "mlp.gate_up.gate": "mlp.gate_proj",
    "mlp.gate_up.up": "mlp.up_proj",
    "mlp.down": "mlp.down_proj",
}
_GLOBAL_MODULES = {"embedding.token": "model.embed_tokens", "output_head": "lm_head"}
_WEIGHT_NAME = re.compile(r"^(.*)\.lora_(?:embedding_)?([AB])(?:\.[^.]+)?(?:\.weight)?$")


def hf_module_name(descriptor):
    role, component = descriptor.tensor_type.rsplit(".", 1)
    if component not in ("lora_a", "lora_b"):
        raise ValueError(f"Not a LoRA tensor: {descriptor.canonical_name}")
    if descriptor.depth is None:
        module = _GLOBAL_MODULES.get(role)
    else:
        suffix = _PROJECTIONS.get(role)
        module = f"model.layers.{descriptor.depth}.{suffix}" if suffix else None
    if module is None:
        raise ValueError(f"Cannot map canonical LoRA tensor to an adapter module: {descriptor.canonical_name}")
    return module


@dataclass(frozen=True)
class LoRASelectionPlan:
    target_modules: tuple[str, ...]
    adapter_scope: tuple[str, ...]
    layout: TensorLayout


def plan_lora_selection(model_config, selection=None, *, rank, placement=None):
    """Derive PEFT placement, then apply training selection within that adapter."""
    selection = TensorSelectionConfig.model_validate(selection or {})
    placement = TensorSelectionConfig.model_validate(placement or {})
    placement = selection if placement.unrestricted else placement
    catalog = estimated_catalog(model_config, "float16", lora_rank=rank)
    layers = model_config.get("num_hidden_layers")
    placed = resolve_layout(catalog, placement, num_layers=layers)
    modules = tuple(dict.fromkeys(hf_module_name(entry) for entry in placed.tensors))
    # A packed logical role creates every projection and both adapter factors.
    module_set = set(modules)
    scope = tuple(sorted(entry.canonical_name for entry in catalog
                         if hf_module_name(entry) in module_set))
    layout = resolve_layout(catalog, selection, num_layers=layers, adapter_scope=scope)
    return LoRASelectionPlan(modules, scope, layout)


def adapter_scope_from_keys(keys, model_config, *, rank):
    """Actual saved A/B keys define coverage, including partial depth/role adapters."""
    catalog = estimated_catalog(model_config, "float16", lora_rank=rank)
    lookup = {(hf_module_name(entry), entry.tensor_type.rsplit(".", 1)[1][-1].upper()):
              entry.canonical_name for entry in catalog}
    found = {}
    for key in keys:
        match = _WEIGHT_NAME.fullmatch(key.removeprefix("base_model.model."))
        if match is None or (match[1], match[2]) not in lookup:
            raise ValueError(f"Unsupported tensor in ordinary LoRA adapter: {key}")
        pair = match[1], match[2]
        if pair in found:
            raise ValueError(f"Duplicate LoRA adapter tensor: {key}")
        found[pair] = lookup[pair]
    if not found:
        raise ValueError("LoRA adapter has no supported A/B tensors")
    for module, _ in found:
        if (module, "A") not in found or (module, "B") not in found:
            raise ValueError(f"LoRA adapter requires both A and B for {module}")
    return tuple(sorted(found.values()))


def read_adapter_scope(adapter_path, model_config):
    """Read only safetensors metadata; legacy binary weights load onto meta storage."""
    config = read_adapter_config(Path(adapter_path))
    path = require_adapter_weights(Path(adapter_path))
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as stream:
            keys = tuple(stream.keys())
    else:
        import torch
        keys = tuple(torch.load(path, map_location="meta", weights_only=True))
    return adapter_scope_from_keys(keys, model_config, rank=resolve_adapter_rank(config, None))
