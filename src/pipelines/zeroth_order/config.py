"""Strict YAML intent and lean resolved runtime configuration for ZO."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, field_validator, model_validator

from src.core.configuration import (
    AdapterLoraConfig,
    DataConfig,
    GenerationEvaluationConfig,
    ExperimentConfig,
    FrozenConfig,
    GeneratedLoraConfig,
    ModelConfig,
    PerturbationScopeConfig,
    RuntimeConfig,
    StorageConfig,
    SampleLimit,
    TelemetryConfig,
    canonical_config_payload,
    scorer_entries,
)
from src.pipelines.zeroth_order.catalog import canonical_strategy_name
from src.pipelines.zeroth_order.tensor_layout import TensorSelectionConfig
from src.core.seeding import MAX_SEED_VALUE
from src.core.run.naming import lora_name_parameters, run_name


DEFAULT_ES_CHUNK_BYTES_TEXT = "32MB"
_BYTE_SUFFIXES = {
    "": 1, "B": 1, "K": 1024, "KB": 1024, "KIB": 1024,
    "M": 1024**2, "MB": 1024**2, "MIB": 1024**2,
    "G": 1024**3, "GB": 1024**3, "GIB": 1024**3,
}


def parse_byte_size(value: str | int) -> int:
    if isinstance(value, bool):
        raise ValueError("byte size must be a positive integer or suffixed string")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("byte size must be positive")
        return value
    text = str(value).strip().replace(" ", "").replace("_", "")
    match = re.fullmatch(r"(\d*\.?\d+)([A-Za-z]*)", text)
    if match is None:
        raise ValueError(f"invalid byte size {value!r}")
    amount, suffix = match.groups()
    if suffix.upper() not in _BYTE_SUFFIXES:
        raise ValueError(f"unsupported byte-size suffix {suffix!r}")
    parsed = float(amount) * _BYTE_SUFFIXES[suffix.upper()]
    if not math.isfinite(parsed) or parsed < 1:
        raise ValueError("byte size must be at least one byte")
    return int(parsed)


class ZOCommonAlgorithmConfig(FrozenConfig):
    num_steps: int = Field(
        ge=0,
        description=(
            "Number of ZO optimization iterations; 0 evaluates the baseline model on "
            "both training batch and validation splits without optimization."
        ),
    )
    population_size: int = Field(
        gt=0,
        description="Number of population members evaluated per iteration, including the anchor when present.",
    )
    batch_size: SampleLimit = Field(
        description="Training prompts evaluated per iteration; -1 uses all loaded samples.",
    )
    mini_batch_size: SampleLimit = Field(
        description=(
            "Maximum prompts per inference request; clipped to the current batch. "
            "Validation retains this cap independently of training batch_size; -1 is unlimited."
        ),
    )
    epoch_aware_batching: bool = Field(
        description="Avoid crossing dataset epoch boundaries within one training batch."
    )

BasisSeed = Annotated[int, Field(ge=0, le=MAX_SEED_VALUE)]


class ZOSubspaceConfig(FrozenConfig):
    basis_size: int = Field(
        default=0,
        ge=0,
        le=MAX_SEED_VALUE + 1,
        description=(
            "Number of independently seeded random basis directions; 0 disables the "
            "subspace unless basis_seeds is provided."
        ),
    )
    basis_seeds: tuple[BasisSeed, ...] = Field(
        default=(),
        description=(
            "Exact noise seeds defining the subspace basis; mutually exclusive with "
            "a positive basis_size."
        ),
    )

    @field_validator("basis_size", mode="before")
    @classmethod
    def integer_basis_size(cls, value):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("subspace basis_size must be an integer")
        return int(value)

    @field_validator("basis_seeds", mode="before")
    @classmethod
    def integer_basis_seeds(cls, value):
        if isinstance(value, (str, bytes)):
            raise ValueError("subspace basis_seeds must be a sequence of integers")
        seeds = tuple(value)
        if any(
            isinstance(seed, bool) or not isinstance(seed, Integral)
            for seed in seeds
        ):
            raise ValueError("subspace basis_seeds must contain only integers")
        return tuple(int(seed) for seed in seeds)

    @model_validator(mode="after")
    def coherent_basis_source(self) -> "ZOSubspaceConfig":
        seeds = tuple(sorted(int(seed) for seed in self.basis_seeds))
        if len(seeds) != len(set(seeds)):
            raise ValueError("subspace basis_seeds must be unique")
        if self.basis_size and seeds:
            raise ValueError(
                "subspace basis_size and basis_seeds are mutually exclusive"
            )
        object.__setattr__(self, "basis_seeds", seeds)
        return self

    @property
    def dimension(self) -> int:
        return len(self.basis_seeds) if self.basis_seeds else int(self.basis_size)


class ZOSamplingConfig(FrozenConfig):
    pairing: Literal["none", "mirrored", "mirrored_with_anchor"] = Field(
        default="none",
        description=(
            "Population pairing mode: none samples independent directions, while "
            "mirrored evaluates each direction together with its negation, and "
            "mirrored_with_anchor adds one zero-noise member within population_size."
        ),
    )
    subspace: ZOSubspaceConfig = Field(
        default=ZOSubspaceConfig(),
        description="Optional fixed random subspace used to realize perturbations.",
    )


def canonical_strategy_blocks(blocks):
    if not isinstance(blocks, dict):
        return blocks
    result = {}
    for name, settings in blocks.items():
        key = canonical_strategy_name(name)
        if key in result:
            raise ValueError(f"multiple configurations for strategy {key!r} in one layer")
        result[key] = settings
    return result


class ZOAlgorithmConfig(FrozenConfig):
    family: Literal["zo"] = Field(
        description="Pipeline discriminator; must be zo for this configuration."
    )
    name: str = Field(description="Registered evolution strategy selected for this run.")
    common: ZOCommonAlgorithmConfig = Field(
        description="Settings shared by every evolution strategy."
    )
    configs: Annotated[dict[str, dict[str, Any]], BeforeValidator(canonical_strategy_blocks)] = Field(
        description="Settings keyed by registered evolution-strategy name."
    )
    sampling: ZOSamplingConfig = Field(
        description="Population pairing and optional fixed-subspace settings."
    )

    @field_validator("family", mode="before")
    @classmethod
    def legacy_family(cls, value):
        """Read saved run configurations created before the ZO pipeline rename."""
        return "zo" if value == "es" else value

    @field_validator("name")
    @classmethod
    def normalized_strategy_name(cls, value: str) -> str:
        normalized = canonical_strategy_name(value.strip().lower())
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", normalized):
            raise ValueError("strategy name must use lowercase letters, digits, underscores, or hyphens")
        return normalized

    @model_validator(mode="after")
    def validate_selected_strategy(self) -> "ZOAlgorithmConfig":
        from src.pipelines.zeroth_order.catalog import load_evolution_strategies

        strategies = load_evolution_strategies()
        unknown = set(self.configs) - set(strategies)
        if unknown:
            raise ValueError(f"unknown ZO strategy configuration blocks: {sorted(unknown)}")
        strategy_class = strategies.get(self.name)
        if strategy_class is None:
            raise ValueError(
                f"unknown ZO strategy {self.name!r}; available: {sorted(strategies)}"
            )
        configured = self.configs.get(self.name, {})
        if not isinstance(configured, dict):
            raise ValueError(f"algorithm.configs.{self.name} must be a mapping")
        try:
            strategy = strategy_class(**configured)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"algorithm.configs.{self.name}: {exc}") from exc
        normalized = dict(self.configs)
        normalized[self.name] = dict(strategy.settings)
        object.__setattr__(self, "configs", normalized)
        return self


class ZOEvaluationConfig(GenerationEvaluationConfig):
    pass


class ZORuntimeConfig(RuntimeConfig):
    ray_object_store_memory: int | None = Field(
        default=None,
        gt=0,
        description="Explicit Ray object-store capacity in bytes; null lets Ray choose.",
    )
    gpu_memory_utilization: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description=(
            "Fraction of each inference GPU available to vLLM; null derives it from "
            "the workspace capacity calculation."
        ),
    )
    vram_reserve_gib: float = Field(
        default=2.0,
        ge=0,
        description="GPU memory in GiB reserved outside the computed ZO workspace.",
    )
    noise_generation: Literal["cpu", "device", "device_agnostic"] = Field(
        default="device",
        description=(
            "Perturbation RNG backend: CPU generation with transfer, native device "
            "generation, or a counter-indexed hardware-agnostic standard-normal "
            "approximation generated on the device."
        ),
    )


class ZOTensorConfig(FrozenConfig):
    selection: TensorSelectionConfig = Field(default_factory=TensorSelectionConfig, description="ZO tensor selection by canonical type, name, and decoder depth.")
    indexing: Literal["identity", "by_type", "global"] = Field(default="identity", description="State ownership: per tensor, per type across depths, or one reusable global block.")
    noise_sharing: Literal["shared", "independent"] = Field(default="shared", description="Reuse noise across shared state coordinates, or draw independently for each physical use.")

    model_dtype: Literal["auto", "float16", "bfloat16", "float32"] = Field(
        default="float16",
        description="Storage and compute dtype of mutable model parameters.",
    )
    state_dtype: Literal["float16", "bfloat16", "float32"] = Field(
        default="float32",
        description="Dtype of persistent evolution-strategy optimizer state.",
    )
    buffer_dtype: Literal["float16", "bfloat16", "float32"] = Field(
        default="float32",
        description="Dtype of temporary perturbation and optimizer work buffers.",
    )
    noise_dtype: Literal["float16", "bfloat16", "float32"] | None = Field(
        default=None,
        description="Dtype of seeded perturbation noise; null uses buffer_dtype.",
    )
    anchor_model: bool = Field(
        default=False,
        description=(
            "Keep one exact model-dtype copy of evolved parameters and restore it "
            "before each candidate and committed update."
        ),
    )
    chunk_bytes: str | int = Field(
        default=DEFAULT_ES_CHUNK_BYTES_TEXT,
        description="Maximum parameter bytes processed in one perturbation chunk.",
    )
    chunk_max_entries: int | None = Field(
        default=None, strict=True, gt=0,
        description="Maximum coordinates per block; when set, overrides chunk_bytes.",
    )

    @field_validator("chunk_bytes")
    @classmethod
    def valid_chunk_size(cls, value: str | int) -> str | int:
        parse_byte_size(value)
        return value


class ZOCheckpointConfig(FrozenConfig):
    interval: int = Field(
        ge=0,
        description="Save checkpoints every N completed iterations; 0 disables them.",
    )
    save_model: bool = Field(description="Include model parameters in each checkpoint.")
    save_optimizer: bool = Field(
        description="Include evolution-strategy state in each checkpoint."
    )
    retention: Literal["all", "last", "best", "last_and_best"] | None = Field(
        description="Checkpoint retention policy; null is required when saving is disabled."
    )
    monitor: Literal["validation.reward_mean", "training_batch.reward_mean"] | None = Field(
        description=(
            "Reward metric used to identify the best checkpoint for all, best, and "
            "last_and_best retention; null for last retention or disabled saving."
        )
    )

    @model_validator(mode="before")
    @classmethod
    def auto_disable_checkpoints(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("interval") == 0:
            data["save_model"] = False
            data["save_optimizer"] = False
            data["retention"] = None
            data["monitor"] = None
        return data

    @model_validator(mode="after")
    def coherent_checkpointing(self) -> "ZOCheckpointConfig":
        enabled = self.save_model or self.save_optimizer
        if not enabled:
            if self.interval or self.retention is not None or self.monitor is not None:
                raise ValueError(
                    "disabled binary checkpointing requires interval 0, retention null, "
                    "and monitor null"
                )
            return self
        if self.interval <= 0 or self.retention is None:
            raise ValueError("enabled binary checkpointing requires a positive interval and retention")
        if self.retention == "last" and self.monitor is not None:
            raise ValueError("last retention does not accept a monitor")
        if self.retention != "last" and self.monitor is None:
            raise ValueError("all, best, and last_and_best retention require a monitor")
        return self


class TrainedParametersTelemetryConfig(FrozenConfig):
    interval: int = Field(
        default=0, ge=0, strict=True,
        description="Compute selected-weight summaries and histograms every N iterations, including iteration 0; 0 disables them.",
    )


class StepTelemetryConfig(FrozenConfig):
    interval: int = Field(
        default=0, ge=0, strict=True,
        description="Compute model-step summaries and histograms every N completed updates; 0 disables them. Preview restores device-local optimizer state one chunk or owner at a time.",
    )


class StateTelemetryConfig(FrozenConfig):
    histogram_interval: int = Field(
        default=0, ge=0, strict=True,
        description="Compute tensor-state summaries and histograms every N iterations, including iteration 0; 0 disables them. Scalar state is inspected every iteration.",
    )
    histogram_intervals: dict[str, Annotated[int, Field(ge=0, strict=True)]] = Field(
        default_factory=dict,
        description="Per-state-variable overrides of histogram_interval, keyed by variable name.",
    )


class ZOTelemetryConfig(TelemetryConfig):
    step: StepTelemetryConfig = Field(
        default_factory=StepTelemetryConfig,
        description="Computed model-update diagnostics scheduled independently of weight and state diagnostics.",
    )
    trained_parameters: TrainedParametersTelemetryConfig = Field(
        default_factory=TrainedParametersTelemetryConfig,
        description="Selected-weight diagnostics scheduled independently of evaluation and profiling.",
    )
    state: StateTelemetryConfig = Field(
        default_factory=StateTelemetryConfig,
        description="State tensor diagnostic intervals; scalar state is inspected every iteration.",
    )
    perturbations: PerturbationScopeConfig = Field(default_factory=PerturbationScopeConfig, description="Diagnostic logging for individual perturbed population members.")
    profile: Literal["no", "yes", "verbose"] = Field(
        description=(
            "ZO profiling detail: no disables profiles, yes records summaries, and "
            "verbose records detailed timing."
        )
    )


class ZOExperimentSpec(FrozenConfig):
    @staticmethod
    def normalize_layer(layer):
        """Resolve old block names before defaults and successive overlays are merged."""
        algorithm = layer.get("algorithm")
        if not isinstance(algorithm, dict) or "configs" not in algorithm:
            return layer
        blocks = canonical_strategy_blocks(algorithm["configs"])
        return {**layer, "algorithm": {**algorithm, "configs": blocks}}

    data: DataConfig = Field(description="One prepared file and sample limit per training/validation split; task identity comes from record data_source.")
    experiment: ExperimentConfig = Field(description="Experiment identity and random seed.")
    model: ModelConfig = Field(description="Base model and optional LoRA configuration.")
    algorithm: ZOAlgorithmConfig = Field(
        description="Evolution-strategy optimization and perturbation sampling settings."
    )
    evaluation: ZOEvaluationConfig = Field(
        description="Reward scorers and response generation settings."
    )
    runtime: ZORuntimeConfig = Field(
        description="Hardware allocation and ZO runtime memory settings."
    )
    tensors: ZOTensorConfig = Field(
        description="Model, optimizer-state, and workspace tensor representations."
    )
    checkpoint: ZOCheckpointConfig = Field(
        description="Model and optimizer checkpoint policy."
    )
    telemetry: ZOTelemetryConfig = Field(
        description="Console, external telemetry, and profiling settings."
    )
    storage: StorageConfig = Field(description="Persistent run-artifact location.")

    @model_validator(mode="after")
    def coherent_run(self) -> "ZOExperimentSpec":
        common = self.algorithm.common
        if self.data.train.max_samples > 0 and common.batch_size > self.data.train.max_samples:
            raise ValueError("algorithm.common.batch_size cannot exceed data.train.max_samples")
        if self.telemetry.validation.interval and self.data.validation.file is None:
            raise ValueError("telemetry.validation requires data.validation.file")
        if self.model.lora is not None and self.tensors.model_dtype != "float16":
            raise ValueError("ZO LoRA requires tensors.model_dtype: float16")
        checkpoint = self.checkpoint
        if checkpoint.monitor is not None:
            scope = (
                self.telemetry.validation
                if checkpoint.monitor.startswith("validation.")
                else self.telemetry.training_batch
            )
            if scope.interval <= 0:
                raise ValueError("checkpoint monitor scope must be enabled")
            if checkpoint.interval % scope.interval:
                raise ValueError("checkpoint monitor scope must run at every checkpoint interval")
        sampling = self.algorithm.sampling
        from src.pipelines.zeroth_order.sampling.population import sampled_population_size
        from src.pipelines.zeroth_order.catalog import load_evolution_strategies

        random_members = sampled_population_size(sampling.pairing, common.population_size)
        seed_domain = MAX_SEED_VALUE + (sampling.pairing != "mirrored_with_anchor")
        if random_members > seed_domain:
            raise ValueError("population_size exceeds the unique seed domain")
        if common.num_steps * random_members > seed_domain:
            raise ValueError(
                "the complete run requests more distinct population keys than "
                "the bounded seed domain contains"
            )
        strategy = load_evolution_strategies()[self.algorithm.name](
            **self.algorithm.configs[self.algorithm.name])
        strategy.validate_configuration(self)
        return self


@dataclass
class ZOConfig:
    """Resolved internal values; never serialized as the user configuration."""

    spec: ZOExperimentSpec
    global_seed: int
    model_name: str
    model_revision: str | None
    num_iterations: int
    population_size: int
    sampling_pairing: str
    subspace_basis_size: int
    subspace_basis_seeds: tuple[int, ...]
    num_physical_cpus: int
    num_physical_gpus: int
    physical_gpus: tuple[int, ...] | None
    ray_object_store_memory: int | None
    gpu_memory_utilization: float | None
    vram_reserve_gib: float
    deterministic: bool
    noise_generation: str
    dataset: str | None
    max_samples: int
    batch_size: int
    mini_batch_size: int
    epoch_aware_batching: bool
    temperature: float
    num_rollouts: int
    model_dtype: str
    state_dtype: str
    buffer_dtype: str
    noise_dtype: str
    anchor_model: bool
    lora: int | None
    lora_adapter_path: str | None
    lora_rank: int | None
    strategy_settings: dict[str, float]
    evaluation: tuple[tuple[str, float], ...]
    timeout_seconds: int
    max_workers: int
    training_batch_interval: int
    training_batch_verbose: bool
    validation_interval: int
    validation_max_samples: int
    validation_seed: int
    validation_verbose: bool
    perturbations_verbose: bool
    evolution_strategy: str
    chunk_bytes: int
    disable_stdout: bool
    enable_library_output: bool
    wandb_sync: bool
    project_name: str | None
    run_name: str | None
    profile_mode: str
    runs_dir: Path
    ckpt_interval: int
    ckpt_strategy: str | None
    save_checkpoint_model: bool
    save_checkpoint_optimizer: bool
    checkpoint_monitor: str | None
    trained_parameters_interval: int = 0
    step_interval: int = 0
    state_histogram_interval: int = 0
    state_histogram_intervals: dict[str, int] | None = None
    ray_temp_dir: str | None = None
    chunk_max_entries: int | None = None

    # Derived startup facts.
    lora_tensor_scope: tuple[str, ...] | None = None
    lora_planned_modules: tuple[str, ...] | None = None
    num_engines: int = 1
    requires_prompt_logprobs: bool = False
    max_response_len: int = 0
    max_model_len: int = 0
    dataset_max_prompt_tokens: int = 0
    dataset_max_logprob_prompt_tokens: int = 0
    dataset_supports_prompt_logprobs: bool = False
    max_num_seqs: int = 0
    max_num_batched_tokens: int = 0
    zo_chunk_size: int = 0

    @classmethod
    def from_spec(cls, spec: ZOExperimentSpec) -> "ZOConfig":
        common = spec.algorithm.common
        strategy_settings = dict(spec.algorithm.configs[spec.algorithm.name])
        sampling = spec.algorithm.sampling
        subspace = sampling.subspace
        lora = spec.model.lora
        return cls(
            spec=spec,
            global_seed=spec.experiment.seed,
            model_name=spec.model.id,
            model_revision=None,
            num_iterations=common.num_steps,
            population_size=common.population_size,
            sampling_pairing=sampling.pairing,
            subspace_basis_size=subspace.basis_size,
            subspace_basis_seeds=tuple(subspace.basis_seeds),
            num_physical_cpus=spec.runtime.cpus,
            num_physical_gpus=spec.runtime.gpus,
            physical_gpus=spec.runtime.gpu_ids,
            ray_object_store_memory=spec.runtime.ray_object_store_memory,
            gpu_memory_utilization=spec.runtime.gpu_memory_utilization,
            vram_reserve_gib=spec.runtime.vram_reserve_gib,
            deterministic=spec.runtime.deterministic,
            noise_generation=spec.runtime.noise_generation,
            dataset=None,
            max_samples=spec.data.train.max_samples,
            batch_size=common.batch_size,
            mini_batch_size=common.mini_batch_size,
            epoch_aware_batching=common.epoch_aware_batching,
            temperature=spec.evaluation.generation.temperature,
            num_rollouts=spec.evaluation.generation.num_rollouts,
            model_dtype=spec.tensors.model_dtype,
            state_dtype=spec.tensors.state_dtype,
            buffer_dtype=spec.tensors.buffer_dtype,
            noise_dtype=spec.tensors.noise_dtype or spec.tensors.buffer_dtype,
            anchor_model=spec.tensors.anchor_model,
            lora=lora.alpha if isinstance(lora, GeneratedLoraConfig) else None,
            lora_adapter_path=str(lora.path) if isinstance(lora, AdapterLoraConfig) else None,
            lora_rank=lora.rank if isinstance(lora, GeneratedLoraConfig) else None,
            strategy_settings=strategy_settings,
            evaluation=scorer_entries(spec.evaluation.scorers),
            timeout_seconds=spec.evaluation.timeout_seconds,
            max_workers=spec.runtime.cpus,
            training_batch_interval=spec.telemetry.training_batch.interval,
            training_batch_verbose=spec.telemetry.training_batch.verbose,
            validation_interval=spec.telemetry.validation.interval,
            validation_max_samples=spec.data.validation.max_samples,
            validation_seed=(
                spec.experiment.seed
                if spec.telemetry.validation.seed is None
                else spec.telemetry.validation.seed
            ),
            validation_verbose=spec.telemetry.validation.verbose,
            perturbations_verbose=spec.telemetry.perturbations.verbose,
            evolution_strategy=spec.algorithm.name,
            chunk_bytes=parse_byte_size(spec.tensors.chunk_bytes),
            chunk_max_entries=spec.tensors.chunk_max_entries,
            disable_stdout=not spec.telemetry.stdout,
            enable_library_output=spec.telemetry.library_output,
            wandb_sync=spec.telemetry.wandb.enabled,
            project_name=spec.telemetry.wandb.project,
            run_name=spec.experiment.name,
            profile_mode=spec.telemetry.profile,
            trained_parameters_interval=spec.telemetry.trained_parameters.interval,
            step_interval=spec.telemetry.step.interval,
            state_histogram_interval=spec.telemetry.state.histogram_interval,
            state_histogram_intervals=dict(spec.telemetry.state.histogram_intervals),
            runs_dir=spec.storage.artifact_root,
            ckpt_interval=spec.checkpoint.interval,
            ckpt_strategy=spec.checkpoint.retention,
            save_checkpoint_model=spec.checkpoint.save_model,
            save_checkpoint_optimizer=spec.checkpoint.save_optimizer,
            checkpoint_monitor=spec.checkpoint.monitor,
            num_engines=spec.runtime.gpus,
        )

    def validate(self) -> None:
        """Compatibility hook for startup callers; Pydantic already validated intent."""
        self.spec.model_validate(self.spec.model_dump(mode="python"))

    def serialized_config(self) -> dict[str, Any]:
        return canonical_config_payload(self.spec)

    @property
    def subspace_dimension(self) -> int:
        return (
            len(self.subspace_basis_seeds)
            if self.subspace_basis_seeds
            else int(self.subspace_basis_size)
        )

    def resolve_run_name(self) -> str:
        """Return the explicit name or derive one from the effective ZO search."""
        if self.run_name is None:
            from src.pipelines.zeroth_order.catalog import load_evolution_strategies

            registry = load_evolution_strategies()
            strategy_cls = registry[self.evolution_strategy]
            
            parameters: dict[str, Any] = {
                **lora_name_parameters(self.spec.model),
                "pop": self.population_size,
                "basis": self.subspace_dimension or None,
                **strategy_cls.run_name_parameters(self),
            }
            self.run_name = run_name(self.evolution_strategy, parameters)
        return self.run_name

    def update(self, values: dict[str, Any]) -> None:
        for name, value in values.items():
            if not hasattr(self, name):
                raise AttributeError(name)
            setattr(self, name, value)


def default_runs_dir() -> Path:
    return Path("artifacts/runs").resolve()
