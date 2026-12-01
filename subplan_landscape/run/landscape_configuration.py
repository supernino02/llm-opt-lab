"""Strict configuration for the standalone 2D landscape experiment."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence

from pydantic import Field, field_validator, model_validator

from src.core.configuration import (
    AdapterLoraConfig,
    DataConfig,
    EvaluatorRuntimeConfig,
    FrozenConfig,
    GeneratedLoraConfig,
    ModelConfig,
    RuntimeConfig,
    SampleLimit,
    canonical_config_payload,
    load_config,
)
from src.core.seeding import MAX_SEED_VALUE
from src.pipelines.zeroth_order.config import parse_byte_size


SUBPLAN_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = SUBPLAN_ROOT / "configurations" / "default" / "landscape.yaml"
BasisSeed = Annotated[int, Field(ge=0, le=MAX_SEED_VALUE)]


class LandscapeTaskConfig(FrozenConfig):
    name: str = Field(description="Registered dataset or task name.")
    split: Literal["train", "validation"] = Field(
        description="Dataset split evaluated at every landscape point."
    )
    max_samples: SampleLimit = Field(
        default=-1,
        description="Maximum prefix samples to evaluate; -1 uses the complete split.",
    )

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9_]*", normalized):
            raise ValueError("task name must use lowercase letters, digits, and underscores")
        return normalized


def normalize_basis_seeds(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        lines = [line.strip() for line in value.strip().splitlines() if line.strip()]
        result = []
        for line in lines:
            cleaned = re.sub(r"^\s*[-*•]\s*", "", line).strip()
            cleaned = re.sub(r"[,\s]+", " ", cleaned).strip()
            if cleaned:
                result.append(cleaned)
        return tuple(result)
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(x, int) for x in value):
            return (f"{value[0]} {value[1]}",)
        result = []
        for item in value:
            if isinstance(item, int):
                result.append(str(item))
            elif isinstance(item, (list, tuple)):
                result.append(" ".join(str(x) for x in item))
            elif isinstance(item, str):
                cleaned = re.sub(r"^\s*[-*•]\s*", "", item).strip()
                cleaned = re.sub(r"[,\s]+", " ", cleaned).strip()
                if cleaned:
                    result.append(cleaned)
            else:
                result.append(str(item))
        return tuple(result)
    raise ValueError("basis_seeds must be a sequence of basis definitions or a multiline string.")


def parse_seeds_from_basis(basis_entry: str | int) -> tuple[int, ...]:
    tokens = str(basis_entry).strip().split()
    if not tokens:
        raise ValueError("basis entry cannot be empty.")
    seeds = []
    for token in tokens:
        try:
            seed = int(token)
        except ValueError:
            raise ValueError(f"invalid seed token {token!r}; must be an integer.")
        if not (0 <= seed <= MAX_SEED_VALUE):
            raise ValueError(f"seed {seed} must be between 0 and {MAX_SEED_VALUE}.")
        seeds.append(seed)
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"basis entry {basis_entry!r} contains duplicate seeds; seeds defining a basis must be distinct.")
    return tuple(seeds)


class LandscapeBlockConfig(FrozenConfig):
    index: int = Field(
        ge=0,
        description="Zero-based block evaluated by this run.",
    )
    count: int = Field(
        ge=1,
        description="Number of balanced contiguous blocks, in snake order, into which each basis grid is split.",
    )

    @model_validator(mode="after")
    def index_within_count(self) -> "LandscapeBlockConfig":
        if self.index >= self.count:
            raise ValueError("landscape.block.index must be smaller than landscape.block.count")
        return self


class LandscapeGridConfig(FrozenConfig):
    total_length: float = Field(
        gt=0,
        description="Complete side length of the centered square.",
    )
    points_per_side: int = Field(
        ge=3,
        description="Odd number of lattice points along each axis.",
    )
    geometry: Literal["hypersphere", "hypercube"] = Field(
        default="hypersphere",
        description="Geometry of subspace exploration: 'hypersphere' (points within Euclidean radius total_length/2) or 'hypercube' (all points in the bounding box).",
    )
    basis_seeds: tuple[str, ...] = Field(
        description="List of basis instances; each entry specifies space-separated seed integers defining an arbitrary-dimensional basis."
    )
    cache: tuple[str, ...] = Field(
        default=(),
        description="Earlier landscapes of the same configuration (run, basis, or grid.npz paths) whose grid points are copied instead of evaluated again; the center is always evaluated again, as a check.",
    )
    block: LandscapeBlockConfig | None = Field(
        default=None,
        description="Evaluate only block `index` of `count` balanced contiguous blocks of each basis grid (in snake order), plus the center as a check, so that one landscape can be split over several jobs; null evaluates the whole grid. A run whose landscape.cache lists the blocks merges them.",
    )

    @field_validator("total_length")
    @classmethod
    def finite_length(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("total_length must be finite")
        return float(value)

    @field_validator("points_per_side")
    @classmethod
    def odd_grid(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("points_per_side must be odd")
        return value

    @field_validator("basis_seeds", mode="before")
    @classmethod
    def validate_basis_seeds(cls, value: Any) -> tuple[str, ...]:
        normalized = normalize_basis_seeds(value)
        if not normalized:
            raise ValueError("basis_seeds must contain at least one basis definition.")
        for item in normalized:
            parse_seeds_from_basis(item)
        return normalized

    @property
    def bases(self) -> tuple[tuple[int, ...], ...]:
        return tuple(parse_seeds_from_basis(item) for item in self.basis_seeds)


class LandscapeEvaluationConfig(EvaluatorRuntimeConfig):
    mini_batch_size: SampleLimit = Field(
        default=-1,
        description="Prompts submitted per inference request; -1 uses the selected split.",
    )
    max_response_length: int = Field(
        default=8,
        gt=0,
        description="Maximum generated response tokens.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0,
        description="Sampling temperature used for generated responses.",
    )
    num_rollouts: int = Field(
        default=1,
        gt=0,
        description="Independent generated responses per prompt.",
    )

    @model_validator(mode="before")
    @classmethod
    def migrate_generation_nesting(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        migrated = dict(value)
        generation = migrated.pop("generation", None)
        if isinstance(generation, dict):
            for key in ("max_response_length", "temperature", "num_rollouts"):
                if key in generation and key not in migrated:
                    migrated[key] = generation[key]
        return migrated

    @model_validator(mode="after")
    def coherent_sampling(self) -> "LandscapeEvaluationConfig":
        if self.num_rollouts > 1 and self.temperature <= 0:
            raise ValueError("multiple rollouts require temperature greater than zero")
        return self


class LandscapeRuntimeConfig(RuntimeConfig):
    gpus: int = Field(
        default=2,
        gt=0,
        description="Total physical GPUs to allocate.",
    )
    noise_generation: Literal["cpu", "device", "device_agnostic"] = Field(
        default="device",
        description="Perturbation RNG backend shared with the ZO pipeline.",
    )
    ray_object_store_memory: int | None = Field(
        default=None,
        gt=0,
        description="Explicit Ray object-store capacity in bytes; null lets Ray choose.",
    )
    gpu_memory_utilization: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="vLLM GPU memory fraction; null derives a safe value.",
    )
    vram_reserve_gib: float = Field(
        default=2.0,
        ge=0,
        description="GPU memory in GiB reserved outside the planned workload.",
    )


class LandscapeTensorConfig(FrozenConfig):
    model_dtype: Literal["auto", "float16", "float32"] = Field(
        default="float32",
        description="Storage and compute dtype of mutable model parameters.",
    )
    buffer_dtype: Literal["float16", "bfloat16", "float32"] = Field(
        default="float32",
        description="Dtype of temporary perturbation accumulation buffers.",
    )
    noise_dtype: Literal["float16", "bfloat16", "float32"] | None = Field(
        default=None,
        description="Seeded perturbation noise dtype; null uses buffer_dtype.",
    )
    anchor_model: bool = Field(
        default=True,
        description="Restore an exact model-dtype GPU anchor before every grid point.",
    )
    chunk_bytes: str | int = Field(
        default="32MB",
        description="Maximum parameter bytes processed in one perturbation chunk.",
    )

    @field_validator("chunk_bytes")
    @classmethod
    def valid_chunk_size(cls, value: str | int) -> str | int:
        parse_byte_size(value)
        return value


class LandscapeExperimentConfig(FrozenConfig):
    seed: int = Field(ge=0, le=MAX_SEED_VALUE, description="Global random seed for reproducibility.")


class LandscapeExperimentSpec(FrozenConfig):
    data: DataConfig = Field(description="Explicit prepared files and generation token budget.")
    experiment: LandscapeExperimentConfig = Field(
        description="Experiment identity and deterministic generation seed."
    )
    task: LandscapeTaskConfig = Field(
        description="Dataset split and deterministic bounded prefix to evaluate."
    )
    model: ModelConfig = Field(
        description="Base model and optional LoRA adapter."
    )
    landscape: LandscapeGridConfig = Field(
        description="Centered grid and the exact two seeded subspace directions."
    )
    evaluation: LandscapeEvaluationConfig = Field(
        description="Scorers and inference request settings."
    )
    runtime: LandscapeRuntimeConfig = Field(
        description="Single-GPU placement and memory settings."
    )
    tensors: LandscapeTensorConfig = Field(
        description="Mutable model and perturbation tensor representations."
    )

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_sections(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        migrated = dict(value)
        data = migrated.get("data")
        if isinstance(data, dict):
            data_copy = dict(data)
            max_resp = data_copy.pop("max_response_length", None)
            if max_resp is not None:
                eval_sec = dict(migrated.get("evaluation") or {})
                eval_sec.setdefault("max_response_length", max_resp)
                migrated["evaluation"] = eval_sec
            train_files = data_copy.pop("train_files", None)
            if train_files and "train" not in data_copy:
                first_train = train_files[0] if isinstance(train_files, (list, tuple)) else train_files
                data_copy["train"] = {"file": first_train}
            val_files = data_copy.pop("val_files", None)
            if val_files is not None and "validation" not in data_copy:
                first_val = (
                    val_files[0]
                    if isinstance(val_files, (list, tuple)) and val_files
                    else (val_files if not isinstance(val_files, (list, tuple)) else None)
                )
                data_copy["validation"] = {"file": first_val}
            migrated["data"] = data_copy
        model = migrated.get("model")
        if isinstance(model, dict):
            model_copy = dict(model)
            for legacy_key in ("revision", "trust_remote_code", "target_modules"):
                model_copy.pop(legacy_key, None)
            migrated["model"] = model_copy
        return migrated

    @model_validator(mode="after")
    def coherent_run(self) -> "LandscapeExperimentSpec":
        if self.model.lora is not None and self.tensors.model_dtype != "float16":
            raise ValueError("LoRA landscape evaluation requires model_dtype: float16")
        return self


@dataclass
class LandscapeRuntime:
    """Lean adapter consumed by the shared ES inference primitives."""

    spec: LandscapeExperimentSpec
    global_seed: int
    model_name: str
    model_revision: str | None
    num_physical_cpus: int
    num_physical_gpus: int
    physical_gpus: tuple[int, ...] | None
    ray_object_store_memory: int | None
    gpu_memory_utilization: float | None
    vram_reserve_gib: float
    deterministic: bool
    noise_generation: str
    temperature: float
    num_rollouts: int
    model_dtype: str
    state_dtype: str
    buffer_dtype: str
    noise_dtype: str
    anchor_model: bool
    chunk_bytes: int
    lora: int | None
    lora_adapter_path: str | None
    lora_rank: int | None
    target_modules: tuple[str, ...]
    ray_temp_dir: str | None
    lora_tensor_scope: tuple[str, ...] | None = None
    lora_planned_modules: tuple[str, ...] | None = None
    geometry: str = "hypersphere"
    num_engines: int = 1
    profile_mode: str = "no"
    requires_prompt_logprobs: bool = False
    max_response_len: int = 0
    max_model_len: int = 0
    max_num_seqs: int = 0
    max_num_batched_tokens: int = 0
    zo_chunk_size: int = 0

    @classmethod
    def from_spec(cls, spec: LandscapeExperimentSpec) -> "LandscapeRuntime":
        lora = spec.model.lora
        return cls(
            spec=spec,
            global_seed=spec.experiment.seed,
            model_name=spec.model.id,
            model_revision=None,
            num_physical_cpus=spec.runtime.cpus,
            num_physical_gpus=spec.runtime.gpus,
            physical_gpus=spec.runtime.gpu_ids,
            ray_object_store_memory=spec.runtime.ray_object_store_memory,
            gpu_memory_utilization=spec.runtime.gpu_memory_utilization,
            vram_reserve_gib=spec.runtime.vram_reserve_gib,
            deterministic=spec.runtime.deterministic,
            noise_generation=spec.runtime.noise_generation,
            temperature=spec.evaluation.temperature,
            num_rollouts=spec.evaluation.num_rollouts,
            model_dtype=spec.tensors.model_dtype,
            state_dtype="float32",
            buffer_dtype=spec.tensors.buffer_dtype,
            noise_dtype=spec.tensors.noise_dtype or spec.tensors.buffer_dtype,
            anchor_model=spec.tensors.anchor_model,
            chunk_bytes=parse_byte_size(spec.tensors.chunk_bytes),
            lora=lora.alpha if isinstance(lora, GeneratedLoraConfig) else None,
            lora_adapter_path=(
                str(lora.path) if isinstance(lora, AdapterLoraConfig) else None
            ),
            lora_rank=lora.rank if isinstance(lora, GeneratedLoraConfig) else None,
            target_modules=(),
            ray_temp_dir=os.environ.get("LLM_OPT_RAY_TEMP_DIR"),
            geometry=spec.landscape.geometry,
            num_engines=spec.runtime.gpus,
        )

    def serialized_config(self) -> dict:
        return canonical_config_payload(self.spec)


def load_landscape_spec(
    *,
    config: str | Sequence[str] | None,
    config_yaml: str | None,
) -> LandscapeExperimentSpec:
    return load_config(
        LandscapeExperimentSpec,
        default_path=DEFAULT_CONFIG_PATH,
        config=config,
        config_yaml=config_yaml,
    )
