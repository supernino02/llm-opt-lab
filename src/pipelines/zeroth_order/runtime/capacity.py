"""Pre-allocation VRAM planning for the vLLM utilization fraction.

`gpu_memory_utilization` is a cap, not a request: vLLM loads the weights, profiles one
forward pass, and then claims every remaining byte inside `total_device_bytes * fraction`
as KV cache. Anything this program allocates afterwards -- the strategy's state slots and
the ZO chunk workspace -- must fit in what the cap left behind.

This module therefore answers one question before any CUDA context exists: what fraction
can vLLM be given such that it still has everything it can actually use, while the
evolution state is guaranteed a home? It imports no CUDA, Ray, or vLLM code.

The plan is an estimate. The guarantee comes from `verify_zo_memory_headroom()` in
`src.pipelines.zeroth_order.bootstrap`, which measures real free memory on every worker after vLLM has
finished allocating and before any state is created.
"""

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

from src.core.data.contracts import DatasetCapabilities
from src.core.run.telemetry import Logger

GIB = 1024 ** 3
_MIB = 1024 ** 2

# vLLM's default CUDA paged-attention block size. KV cache is allocated in whole blocks.
VLLM_BLOCK_SIZE = 16

# Peak scratch buffers one ordinary or streamed ZO chunk element occupies:
#   1  noise chunk written by the selected RNG
#   1  direction accumulator, live across the whole population loop
#   1  second accumulator (SNES only, which folds both directions into one pass)
#   1  derived-slot temporary (derived strategies only)
# The generator owns only a small stream state. Chunk views into the model and the state
# are slices of existing tensors and cost nothing. This is a bound over the worst-case
# strategy, not a measurement; the startup headroom check is authoritative.
ZO_CHUNK_BUFFER_COUNT = 4
ZO_BYTES_PER_CHUNK_ELEMENT = ZO_CHUNK_BUFFER_COUNT * 4

# Concurrently live hidden-state and MLP-intermediate buffers during one forward step.
# A coarse multiplier, not a derivation; it is named in the plan's assumptions.
_ACTIVATION_BUFFER_MULTIPLIER = 4

# Peak native sampler memory relative to one float32 logits tensor. This includes
# sort indices, probability buffers, and deterministic scatter/radix-sort scratch.
# Franklin probes measured about 24.6x with PyTorch 2.8/vLLM 0.11; 32x adds margin.
_SAMPLER_BUFFER_MULTIPLIER = 32

_DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "half": 2,
    "float": 4,
}


class CapacityError(ValueError):
    """The requested configuration cannot fit in the selected GPUs."""


@dataclass(frozen=True)
class InferenceCapacity:
    """Token and concurrency limits for one shared inference runtime."""

    requires_prompt_logprobs: bool
    max_response_len: int
    max_model_len: int
    max_prompt_tokens: int
    max_logprob_prompt_tokens: int
    supports_prompt_logprobs: bool
    max_num_seqs: int
    max_num_batched_tokens: int


def derive_inference_capacity(
    capabilities: Sequence[DatasetCapabilities],
    *,
    request_widths: Sequence[int],
    num_rollouts: int,
    requires_prompt_logprobs: bool,
) -> InferenceCapacity:
    """Derive vLLM limits from already-preflighted dataset splits."""
    capabilities = tuple(capabilities)
    widths = tuple(int(value) for value in request_widths)
    if not capabilities:
        raise ValueError("At least one dataset capability is required.")
    if len(widths) != len(capabilities):
        raise ValueError("request_widths must align with capabilities.")
    if any(width <= 0 for width in widths):
        raise ValueError("Every inference request width must be positive.")
    if int(num_rollouts) <= 0:
        raise ValueError("num_rollouts must be positive.")

    max_model_len = max(
        item.required_model_len(requires_prompt_logprobs)
        for item in capabilities
    )
    max_num_seqs = max(widths) * int(num_rollouts)
    return InferenceCapacity(
        requires_prompt_logprobs=bool(requires_prompt_logprobs),
        max_response_len=max(item.max_response_tokens for item in capabilities),
        max_model_len=max_model_len,
        max_prompt_tokens=max(item.max_prompt_tokens for item in capabilities),
        max_logprob_prompt_tokens=max(
            item.max_logprob_prompt_tokens for item in capabilities
        ),
        supports_prompt_logprobs=all(
            item.supports_prompt_logprobs for item in capabilities
        ),
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max(max_model_len, max_num_seqs),
    )


def zo_chunk_buffer_count(
    *,
    subspace_basis_size: int,
    requires_memberwise_noise: bool,
) -> int:
    """Return the peak number of simultaneously live ZO chunk buffers.

    Linear subspace updates stream one basis at a time and retain the ordinary
    four-buffer bound. A memberwise adaptive update retains all K bases while
    reconstructing the population, alongside realized-noise, model-direction,
    and optimizer-scratch buffers.
    """
    basis_size = int(subspace_basis_size)
    if basis_size < 0:
        raise ValueError("subspace_basis_size cannot be negative")
    if basis_size and requires_memberwise_noise:
        return basis_size + 3
    return ZO_CHUNK_BUFFER_COUNT


@dataclass(frozen=True)
class GPUInventory:
    """One selected physical device as reported before any CUDA context exists."""

    physical_id: int
    name: str
    total_bytes: int
    free_bytes: int


@dataclass(frozen=True)
class VRAMPlan:
    """Every term behind the resolved vLLM utilization fraction."""

    utilization: float
    inventory: Tuple[GPUInventory, ...]
    planning_total_bytes: int
    planning_free_bytes: int
    model_bytes: int
    kv_cache_bytes: int
    logits_bytes: int
    activation_bytes: int
    runtime_reserve_bytes: int
    vllm_budget_bytes: int
    zo_state_bytes: int
    headroom_bytes: int
    assumptions: Tuple[str, ...]
    anchor_bytes: int = 0
    sampler_workspace_bytes: int = 0

    def describe(self) -> str:
        return (
            f"vLLM budget {_gib(self.vllm_budget_bytes)} "
            f"(weights {_gib(self.model_bytes)}, KV {_gib(self.kv_cache_bytes)}, "
            f"logits {_gib(self.logits_bytes)}, "
            f"sampler workspace {_gib(self.sampler_workspace_bytes)}, "
            f"activations {_gib(self.activation_bytes)}, "
            f"reserve {_gib(self.runtime_reserve_bytes)}); "
            f"evolution state {_gib(self.zo_state_bytes)} (anchor {_gib(self.anchor_bytes)}); "
            f"headroom {_gib(self.headroom_bytes)}; "
            f"utilization {self.utilization:.6f}"
        )

    def log(self) -> None:
        for device in self.inventory:
            Logger.info(
                "GPU %d (%s): %s free of %s total.",
                device.physical_id,
                device.name,
                _gib(device.free_bytes),
                _gib(device.total_bytes),
            )
        Logger.info("VRAM plan: %s", self.describe())
        for assumption in self.assumptions:
            Logger.info("VRAM plan assumption: %s", assumption)


def _gib(value: int) -> str:
    return f"{value / GIB:.2f} GiB"


def human_bytes(value: int) -> str:
    """Formats a byte count with the largest binary unit that keeps it readable."""
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(amount) < 1024.0 or unit == "TiB":
            return f"{amount:.2f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    return f"{amount:.2f} TiB"


def resolve_runtime_dtype_bytes(
    model_path: str,
    dtype: str,
    revision: str | None = None,
) -> int:
    """Returns the byte width of the resolved runtime dtype.

    Reads the model configuration only when the dtype is ``auto``; an explicit dtype
    needs no model metadata at all.
    """
    name = str(dtype).strip().lower()
    if name != "auto":
        try:
            return _DTYPE_BYTES[name]
        except KeyError as exc:
            raise CapacityError(f"Unsupported model dtype {dtype!r}.") from exc
    return resolve_dtype_bytes("auto", read_model_config(model_path, revision=revision))


def _resolved_dtype_name(dtype: str, config: dict) -> str:
    name = str(dtype).strip().lower()
    if name == "auto":
        name = str(config.get("torch_dtype") or "float16").strip().lower()
        name = name.replace("torch.", "")
    return {"half": "float16", "float": "float32"}.get(name, name)


def resolve_dtype_bytes(dtype: str, config: dict) -> int:
    """Returns the byte width of the resolved runtime dtype."""
    name = _resolved_dtype_name(dtype, config)
    try:
        return _DTYPE_BYTES[name]
    except KeyError as exc:
        raise CapacityError(
            f"Cannot size VRAM for unsupported dtype {dtype!r}."
        ) from exc


def read_gpu_inventory(physical_gpu_ids) -> Tuple[GPUInventory, ...]:
    """Reads total/free bytes for the selected devices without a CUDA context.

    Uses the same `nvidia-smi` reporting that `EnvManager.preflight_physical_gpus`
    already relies on, so physical ids mean the same thing in both places.
    """
    requested = [int(gpu_id) for gpu_id in physical_gpu_ids]
    if not requested:
        raise CapacityError("At least one physical GPU id is required to plan VRAM.")
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except FileNotFoundError as exc:
        raise CapacityError(
            "Cannot plan VRAM because nvidia-smi is unavailable. "
            "Set runtime.gpu_memory_utilization in YAML to bypass planning."
        ) from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise CapacityError(f"nvidia-smi VRAM query failed: {str(detail).strip()}") from exc

    devices = {}
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        try:
            index = int(fields[0])
            total = int(float(fields[2])) * _MIB
            free = int(float(fields[3])) * _MIB
        except ValueError:
            continue
        devices[index] = GPUInventory(
            physical_id=index,
            name=fields[1],
            total_bytes=total,
            free_bytes=free,
        )

    missing = [gpu_id for gpu_id in requested if gpu_id not in devices]
    if missing:
        raise CapacityError(f"nvidia-smi did not report selected GPU ids {missing}.")
    return tuple(devices[gpu_id] for gpu_id in requested)


def read_model_config(model_path: str, *, revision: str | None = None) -> dict:
    """Loads a model configuration without instantiating the model."""
    local_config = Path(model_path) / "config.json"
    if local_config.is_file():
        with local_config.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise CapacityError(
            "Cannot read the model configuration for VRAM planning without transformers."
        ) from exc
    try:
        return AutoConfig.from_pretrained(
            model_path,
            revision=revision,
            trust_remote_code=True,
        ).to_dict()
    except Exception as exc:
        raise CapacityError(
            f"Could not load a configuration for {model_path!r}: {exc}. "
            "Set runtime.gpu_memory_utilization to bypass planning."
        ) from exc


def _checkpoint_bytes(model_path: str) -> Optional[int]:
    """Sums on-disk tensor bytes for a local model directory."""
    directory = Path(model_path)
    if not directory.is_dir():
        return None
    for pattern in ("*.safetensors", "*.bin", "*.pt"):
        files = sorted(directory.glob(pattern))
        if files:
            return sum(path.stat().st_size for path in files)
    return None


def _analytic_parameter_count(config: dict) -> Optional[int]:
    """Counts parameters of a standard dense decoder-only transformer."""
    try:
        hidden = int(config["hidden_size"])
        layers = int(config["num_hidden_layers"])
        vocab = int(config["vocab_size"])
        heads = int(config["num_attention_heads"])
        intermediate = int(config["intermediate_size"])
    except (KeyError, TypeError, ValueError):
        return None
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (hidden // heads))

    attention = (
        hidden * heads * head_dim              # query
        + 2 * hidden * kv_heads * head_dim     # key and value
        + heads * head_dim * hidden            # output
    )
    mlp = 3 * hidden * intermediate            # gate, up, down (SwiGLU family)
    norms = 2 * hidden
    embedding = vocab * hidden
    output_head = 0 if config.get("tie_word_embeddings") else vocab * hidden
    return embedding + output_head + layers * (attention + mlp + norms) + hidden


def model_weight_bytes(
    model_path: str,
    config: dict,
    dtype_bytes: int,
) -> Tuple[int, str]:
    """Returns resident weight bytes and the source that produced the number."""
    checkpoint_bytes = _checkpoint_bytes(model_path)
    if checkpoint_bytes:
        checkpoint_dtype_bytes = resolve_dtype_bytes("auto", config)
        scaled = int(checkpoint_bytes * dtype_bytes / checkpoint_dtype_bytes)
        return scaled, "local checkpoint file sizes"

    parameter_count = _analytic_parameter_count(config)
    if parameter_count:
        return parameter_count * dtype_bytes, "dense decoder-only parameter formula"

    raise CapacityError(
        f"Could not size the weights of {model_path!r}: it is not a local directory and "
        "its configuration is not a recognized dense decoder-only architecture. "
        "Set runtime.gpu_memory_utilization in YAML to bypass planning."
    )


def kv_bytes_per_token(config: dict, dtype_bytes: int) -> int:
    """Bytes of key/value cache one cached token occupies."""
    try:
        layers = int(config["num_hidden_layers"])
        heads = int(config["num_attention_heads"])
        hidden = int(config["hidden_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CapacityError(
            "The model configuration lacks the fields needed to size the KV cache."
        ) from exc
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (hidden // heads))
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def plan_gpu_memory(
    *,
    model_path: str,
    model_revision: str | None = None,
    dtype: str,
    state_dtype: str = "float32",
    buffer_dtype: str = "float32",
    noise_dtype: str | None = None,
    anchor_model: bool = False,
    physical_gpu_ids,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    requires_prompt_logprobs: bool,
    persistent_model_copies: int,
    zo_chunk_size: int,
    zo_chunk_buffer_count: int,
    runtime_reserve_bytes: int,
    lora_enabled: bool = False,
    assumed_vram_bytes: Optional[int] = None,
    tensor_selection: dict | None = None,
    tensor_indexing: str = "identity",
    tensor_noise_sharing: str = "shared",
    lora_rank: int | None = None,
    target_modules: tuple[str, ...] = (),
    adapter_scope: tuple[str, ...] | None = None,
    strategy=None,
) -> VRAMPlan:
    """Resolves the vLLM utilization fraction, or refuses the configuration.

    `persistent_model_copies` is the number of model-sized buffers the selected strategy
    allocates outside vLLM's budget.
    """
    assumptions = []
    if assumed_vram_bytes is None:
        inventory = read_gpu_inventory(physical_gpu_ids)
    else:
        requested_gpu_ids = tuple(int(gpu_id) for gpu_id in physical_gpu_ids)
        if not requested_gpu_ids:
            raise CapacityError("At least one physical GPU id is required to plan VRAM.")
        try:
            assumed_bytes = int(assumed_vram_bytes)
        except (TypeError, ValueError) as exc:
            raise CapacityError("Assumed VRAM must be a positive byte count.") from exc
        if isinstance(assumed_vram_bytes, bool) or assumed_bytes <= 0:
            raise CapacityError("Assumed VRAM must be a positive byte count.")
        inventory = tuple(
            GPUInventory(
                physical_id=gpu_id,
                name="Preflight assumed GPU",
                total_bytes=assumed_bytes,
                free_bytes=assumed_bytes,
            )
            for gpu_id in requested_gpu_ids
        )
        assumptions.append(
            f"preflight assumes {_gib(assumed_bytes)} total/free VRAM per GPU"
        )
    config = read_model_config(model_path, revision=model_revision)
    model_dtype = _resolved_dtype_name(dtype, config)
    dtype_bytes = resolve_dtype_bytes(dtype, config)
    state_dtype_bytes = resolve_dtype_bytes(state_dtype, {})
    buffer_dtype_bytes = resolve_dtype_bytes(buffer_dtype, {})

    weight_bytes, weight_source = model_weight_bytes(model_path, config, dtype_bytes)
    assumptions.append(f"weights sized from {weight_source}")

    # KV demand conservatively gives every schedulable sequence one full context.
    # Automatic prefix caching shares blocks inside that same pool and evicts inactive
    # cached blocks on demand, so it does not require a larger allocation.
    blocks_per_sequence = math.ceil(max_model_len / VLLM_BLOCK_SIZE)
    cached_tokens = int(max_num_seqs) * blocks_per_sequence * VLLM_BLOCK_SIZE
    kv_cache_bytes = cached_tokens * kv_bytes_per_token(config, dtype_bytes)
    assumptions.append(
        f"KV sized for {max_num_seqs} concurrent sequences of {max_model_len} tokens; "
        "cache beyond this cannot be scheduled"
    )

    vocab_size = int(config.get("vocab_size") or 0)
    scored_positions = int(max_num_seqs)
    if requires_prompt_logprobs:
        scored_positions = max(scored_positions, int(max_num_batched_tokens))
    logits_bytes = scored_positions * vocab_size * 4
    # The sampler operates on one row per sequence, not every prefill token.
    # Raw logits already include its input, so charge only the other 31x here.
    sampler_logits_bytes = int(max_num_seqs) * vocab_size * 4
    sampler_workspace_bytes = (
        sampler_logits_bytes * (_SAMPLER_BUFFER_MULTIPLIER - 1)
    )
    assumptions.append(
        f"native sampler peak assumes {_SAMPLER_BUFFER_MULTIPLIER}x float32 "
        f"logits for {max_num_seqs} concurrent sequences, including deterministic "
        "scatter/sort scratch; input logits are already counted"
    )

    hidden = int(config.get("hidden_size") or 0)
    intermediate = int(config.get("intermediate_size") or hidden)
    activation_bytes = (
        int(max_num_batched_tokens)
        * (hidden + intermediate)
        * dtype_bytes
        * _ACTIVATION_BUFFER_MULTIPLIER
    )
    assumptions.append(
        f"activations assume {_ACTIVATION_BUFFER_MULTIPLIER} concurrently live "
        "hidden/intermediate buffers (heuristic)"
    )

    vllm_budget_bytes = (
        weight_bytes
        + kv_cache_bytes
        + logits_bytes
        + sampler_workspace_bytes
        + activation_bytes
        + int(runtime_reserve_bytes)
    )

    chunk_workspace_bytes = (
        ((int(zo_chunk_buffer_count) - 3) * resolve_dtype_bytes(noise_dtype or buffer_dtype, {})
         + 3 * buffer_dtype_bytes) * int(zo_chunk_size)
    )
    anchor_bytes = weight_bytes if anchor_model and not lora_enabled else 0
    from src.pipelines.zeroth_order.tensor_layout import TensorSelectionConfig, estimated_catalog, resolve_layout
    selection = TensorSelectionConfig.model_validate(tensor_selection or {})
    if not selection.unrestricted or tensor_indexing != "identity" or adapter_scope is not None:
        if lora_enabled and not lora_rank:
            raise CapacityError("Selected/shared LoRA admission requires its adapter rank")
        try:
            catalog = estimated_catalog(config, model_dtype, lora_rank=lora_rank if lora_enabled else None,
                                        target_modules=target_modules)
            layout = resolve_layout(catalog, selection, tensor_indexing,
                                    num_layers=config.get("num_hidden_layers"), adapter_scope=adapter_scope,
                                    chunk_size=zo_chunk_size, noise_sharing=tensor_noise_sharing)
        except ValueError as exc:
            raise CapacityError(str(exc)) from exc
        state_copy_bytes = layout.stored_elements * state_dtype_bytes
        anchor_bytes = layout.evolved_elements * dtype_bytes if anchor_model else 0
        largest_chunk = min(int(zo_chunk_size), max(t.numel for t in layout.tensors))
        chunk_workspace_bytes = ((int(zo_chunk_buffer_count) - 3) * resolve_dtype_bytes(noise_dtype or buffer_dtype, {})
                                 + 3 * buffer_dtype_bytes) * largest_chunk
        zo_state_bytes = int(persistent_model_copies) * state_copy_bytes + anchor_bytes + chunk_workspace_bytes
        assumptions.append(f"selected {layout.evolved_elements} model coordinates; {layout.stored_elements} independent state/noise coordinates; runtime layout verified before state allocation")
    elif lora_enabled:
        zo_state_bytes = chunk_workspace_bytes
        assumptions.append(
            "LoRA run: evolved-tensor bytes are not statically sized and are excluded; "
            "the startup headroom check measures them exactly"
        )
    else:
        state_copy_bytes = math.ceil(
            weight_bytes * state_dtype_bytes / dtype_bytes
        )
        zo_state_bytes = (
            int(persistent_model_copies) * state_copy_bytes
            + chunk_workspace_bytes
            + anchor_bytes
        )
        assumptions.append(
            f"evolution state uses {state_dtype}; work chunks use {buffer_dtype}; "
            f"noise chunks use {noise_dtype or buffer_dtype}; anchor_bytes={anchor_bytes}"
        )

    if strategy is not None and (not lora_enabled or lora_rank):
        import torch
        from src.pipelines.zeroth_order.state_allocation import estimate_strategy_storage
        try:
            state_layout = resolve_layout(
                estimated_catalog(config, model_dtype, lora_rank=lora_rank if lora_enabled else None,
                                  target_modules=target_modules),
                selection, tensor_indexing, num_layers=config.get("num_hidden_layers"),
                adapter_scope=adapter_scope, chunk_size=zo_chunk_size,
                noise_sharing=tensor_noise_sharing)
            state_bytes, extra_workspace = estimate_strategy_storage(
                strategy, state_layout, getattr(torch, state_dtype))
        except (ValueError, KeyError) as exc:
            raise CapacityError(f"Cannot plan declared strategy state: {exc}") from exc
        largest_chunk = min(zo_chunk_size, max(t.numel for t in state_layout.tensors))
        chunk_workspace_bytes = (
            ((int(zo_chunk_buffer_count) - 3) * resolve_dtype_bytes(noise_dtype or buffer_dtype, {})
             + 3 * buffer_dtype_bytes) * largest_chunk
            + extra_workspace
            + largest_chunk * (8 + 2 * buffer_dtype_bytes)
        )
        zo_state_bytes = state_bytes + chunk_workspace_bytes + anchor_bytes
        assumptions.append(f"declared state requires {state_bytes} bytes; operator and update scratch included")

    # A single fraction is applied to every engine, so a heterogeneous selection must be
    # planned against its smallest device.
    planning_total = min(device.total_bytes for device in inventory)
    planning_free = min(device.free_bytes for device in inventory)
    if len(set(device.total_bytes for device in inventory)) > 1:
        assumptions.append(
            "heterogeneous GPUs selected; the fraction is planned against the smallest"
        )

    required = vllm_budget_bytes + zo_state_bytes
    if required > planning_free:
        raise CapacityError(
            "The requested configuration does not fit in the selected GPUs.\n"
            f"  required        {_gib(required)}\n"
            f"    vLLM budget   {_gib(vllm_budget_bytes)}\n"
            f"      weights     {_gib(weight_bytes)}\n"
            f"      KV cache    {_gib(kv_cache_bytes)} "
            f"({max_num_seqs} seqs x {max_model_len} tokens)\n"
            f"      logits      {_gib(logits_bytes)}\n"
            f"      sampler workspace {_gib(sampler_workspace_bytes)}\n"
            f"      activations {_gib(activation_bytes)}\n"
            f"      reserve     {_gib(runtime_reserve_bytes)}\n"
            f"    evolution     {_gib(zo_state_bytes)} "
            f"({persistent_model_copies} state copies + anchor {anchor_bytes} bytes + chunk workspace)\n"
            f"  available free  {_gib(planning_free)} on the smallest selected GPU\n"
            f"  short by        {_gib(required - planning_free)}\n"
            "Reduce algorithm.common.mini_batch_size or num_rollouts, choose a smaller "
            "model or dtype, or select an algorithm that keeps less state."
        )

    utilization = vllm_budget_bytes / planning_total
    if not 0.0 < utilization < 1.0:
        raise CapacityError(
            f"Planned vLLM utilization {utilization:.6f} is outside the valid range."
        )

    return VRAMPlan(
        utilization=utilization,
        inventory=inventory,
        planning_total_bytes=planning_total,
        planning_free_bytes=planning_free,
        model_bytes=weight_bytes,
        anchor_bytes=anchor_bytes,
        kv_cache_bytes=kv_cache_bytes,
        logits_bytes=logits_bytes,
        sampler_workspace_bytes=sampler_workspace_bytes,
        activation_bytes=activation_bytes,
        runtime_reserve_bytes=int(runtime_reserve_bytes),
        vllm_budget_bytes=vllm_budget_bytes,
        zo_state_bytes=zo_state_bytes,
        headroom_bytes=planning_free - required,
        assumptions=tuple(assumptions),
    )
