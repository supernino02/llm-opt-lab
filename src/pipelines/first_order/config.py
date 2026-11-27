"""Strict YAML intent and resolved runtime values for the first-order pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import Field, model_validator

from src.core.configuration import (
    AdapterLoraConfig,
    DataConfig,
    GenerationConfig,
    GenerationEvaluationConfig,
    ExperimentConfig,
    FrozenConfig,
    GeneratedLoraConfig,
    ModelConfig,
    RuntimeConfig,
    StorageConfig,
    TelemetryConfig,
    canonical_config_payload,
    scorer_entries,
)
from src.core.data.contracts import DatasetCapabilities
from src.core.run.naming import lora_name_parameters, run_name
from src.core.run.telemetry import Logger


PINNED_TRL_VERSION = "0.18.0"
OPEN_R1_REFERENCE_COMMIT = "1416fa0cf21595d2083b399a2a0bbddd7f6e9563"
TRL_REFERENCE_COMMIT = "ef4b0b225cf04600332a12a2c83f187623312098"
DIAGNOSTIC_ONLY_EVALUATORS = frozenset({"log_prob"})


class FOCommonAlgorithmConfig(FrozenConfig):
    num_steps: int = Field(gt=0, description="Number of optimizer update steps.")
    per_device_train_batch_size: int = Field(
        gt=0,
        description="Training examples consumed per device and optimizer micro-batch.",
    )
    gradient_accumulation_steps: int = Field(
        gt=0,
        description="Micro-batches accumulated before each optimizer update.",
    )
    per_device_eval_batch_size: int = Field(
        gt=0,
        description="Validation examples processed per device at once.",
    )
    learning_rate: float = Field(gt=0, description="Peak optimizer learning rate.")
    weight_decay: float = Field(
        ge=0,
        description="Decoupled optimizer weight-decay coefficient.",
    )
    gradient_clip_norm: float = Field(
        gt=0,
        description="Maximum global gradient norm applied before optimizer updates.",
    )
    warmup_ratio: float = Field(
        ge=0,
        le=1,
        description="Fraction of training steps used for learning-rate warmup.",
    )
    lr_scheduler_type: str = Field(
        description="Transformers learning-rate scheduler identifier."
    )
    optimizer: str = Field(description="Transformers optimizer identifier.")
    max_prompt_length: int | None = Field(
        default=None,
        gt=0,
        description="Maximum prompt tokens; null derives the limit from the task.",
    )
    max_target_length: int | None = Field(
        default=None,
        gt=0,
        description="Maximum supervised target tokens; null derives it from the task.",
    )
    data_loader_workers: int = Field(
        ge=0,
        description="Worker processes used by each training data loader.",
    )
    gradient_checkpointing: bool = Field(
        description="Recompute activations during backward passes to reduce memory use."
    )
    attention_implementation: str | None = Field(
        description=(
            "Transformers attention backend, such as flash_attention_2; null uses "
            "the model default."
        )
    )
    use_liger_kernel: bool = Field(
        description="Enable supported Liger fused kernels in the trainer."
    )


class GRPOConfig(FrozenConfig):
    generation_batch_size: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Global number of completions generated per collection cycle; mutually "
            "exclusive with steps_per_generation."
        ),
    )
    steps_per_generation: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optimizer steps supplied by each generation cycle; mutually exclusive "
            "with generation_batch_size."
        ),
    )
    policy_iterations: int = Field(
        gt=0,
        description="Policy optimization passes over each collected generation batch.",
    )
    kl_coefficient: float = Field(
        ge=0,
        description="Coefficient of the reference-policy KL penalty.",
    )
    clip_epsilon: float = Field(
        ge=0,
        description="Lower symmetric clipping distance for the policy probability ratio.",
    )
    epsilon_high: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional upper clipping distance for asymmetric ratio clipping; null "
            "uses clip_epsilon."
        ),
    )
    scale_rewards: bool = Field(
        description="Normalize rewards by their standard deviation within each group."
    )
    loss_type: Literal["grpo", "bnpo", "dr_grpo"] = Field(
        description="TRL GRPO loss normalization variant."
    )
    mask_truncated_completions: bool = Field(
        description="Exclude completions truncated at the generation limit from the loss."
    )
    disable_dropout: bool = Field(
        description="Disable model dropout during GRPO training."
    )

    @model_validator(mode="after")
    def coherent_generation(self) -> "GRPOConfig":
        if self.generation_batch_size is not None and self.steps_per_generation is not None:
            raise ValueError(
                "generation_batch_size and steps_per_generation are mutually exclusive"
            )
        if self.epsilon_high is not None and self.epsilon_high < self.clip_epsilon:
            raise ValueError("epsilon_high cannot be smaller than clip_epsilon")
        return self


class SFTConfig(FrozenConfig):
    packing: bool = Field(
        description="Pack multiple training examples into fixed-length sequences."
    )
    padding_free: bool = Field(
        description="Flatten a batch into one padding-free token sequence."
    )
    pad_to_multiple_of: int | None = Field(
        default=None,
        gt=0,
        description="Pad sequence lengths to this multiple; null uses ordinary padding.",
    )

    @model_validator(mode="after")
    def coherent_layout(self) -> "SFTConfig":
        if self.packing and self.padding_free:
            raise ValueError("packing and padding_free cannot both be enabled")
        return self


class FOAlgorithmConfigs(FrozenConfig):
    grpo: GRPOConfig = Field(description="Group Relative Policy Optimization settings.")
    sft: SFTConfig = Field(description="Supervised fine-tuning settings.")


class FOAlgorithmConfig(FrozenConfig):
    family: Literal["fo"] = Field(
        description="Pipeline discriminator; must be fo for this configuration."
    )
    name: Literal["grpo", "sft"] = Field(
        description="First-order training algorithm selected for this run."
    )
    common: FOCommonAlgorithmConfig = Field(
        description="Trainer settings shared by GRPO and supervised fine-tuning."
    )
    configs: FOAlgorithmConfigs = Field(
        description="Algorithm-specific GRPO and supervised fine-tuning settings."
    )


class FOGenerationConfig(GenerationConfig):
    top_p: float = Field(
        gt=0,
        le=1,
        description="GRPO nucleus-sampling cumulative probability threshold.",
    )
    top_k: int | None = Field(
        default=None,
        gt=0,
        description="Maximum tokens retained for GRPO top-k sampling; null disables top-k.",
    )
    min_p: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Minimum GRPO token probability relative to the most likely token.",
    )
    repetition_penalty: float = Field(
        gt=0,
        description="GRPO generation-time penalty applied to previously emitted tokens.",
    )


class FOEvaluationConfig(GenerationEvaluationConfig):
    generation: FOGenerationConfig = Field(
        description="Response generation settings, including GRPO decoding controls."
    )


class FOTelemetryConfig(TelemetryConfig):
    logging_interval: int = Field(
        gt=0,
        description="Emit native Trainer logs every N optimizer steps for SFT or GRPO.",
    )


class FORuntimeConfig(RuntimeConfig):
    pass


class FOTensorConfig(FrozenConfig):
    model_dtype: Literal["auto", "float16", "bfloat16", "float32"] = Field(
        default="float16",
        description="Model parameter and training compute dtype.",
    )


class FOCheckpointConfig(FrozenConfig):
    interval: int = Field(
        ge=0,
        description="Save trainer checkpoints every N optimizer steps; 0 disables them.",
    )
    retention: Literal["all", "last"] | None = Field(
        description="Keep all checkpoints or only the latest; null when disabled."
    )

    @model_validator(mode="before")
    @classmethod
    def auto_disable_checkpoints(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("interval") == 0:
            data["retention"] = None
        return data

    @model_validator(mode="after")
    def coherent_checkpointing(self) -> "FOCheckpointConfig":
        if self.interval == 0 and self.retention is not None:
            raise ValueError("checkpoint retention must be null when interval is zero")
        if self.interval > 0 and self.retention is None:
            raise ValueError("checkpoint retention is required when interval is positive")
        return self


class FOExperimentSpec(FrozenConfig):
    data: DataConfig = Field(description="One prepared file and sample limit per training/validation split; task identity comes from record data_source.")
    experiment: ExperimentConfig = Field(description="Experiment identity and random seed.")
    model: ModelConfig = Field(description="Base model and optional LoRA configuration.")
    algorithm: FOAlgorithmConfig = Field(
        description="First-order trainer and selected algorithm settings."
    )
    evaluation: FOEvaluationConfig = Field(
        description="Reward scorers and response generation settings."
    )
    runtime: FORuntimeConfig = Field(
        description="Hardware allocation and deterministic execution settings."
    )
    tensors: FOTensorConfig = Field(description="Training tensor representation.")
    checkpoint: FOCheckpointConfig = Field(description="Trainer checkpoint policy.")
    telemetry: FOTelemetryConfig = Field(
        description="Trainer logging cadence, console, and external telemetry settings."
    )
    storage: StorageConfig = Field(description="Persistent run-artifact location.")

    @model_validator(mode="after")
    def coherent_run(self) -> "FOExperimentSpec":
        common = self.algorithm.common
        selected = getattr(self.algorithm.configs, self.algorithm.name)
        if self.telemetry.validation.interval and self.data.validation.file is None:
            raise ValueError("telemetry.validation requires data.validation.file")
        if self.algorithm.name == "grpo" and (
            self.evaluation.generation.num_rollouts < 2 or self.evaluation.generation.temperature <= 0
        ):
            raise ValueError("GRPO requires evaluation.generation.num_rollouts >= 2 and temperature > 0")
        if self.algorithm.name == "grpo" and not any(
            scorer.name not in DIAGNOSTIC_ONLY_EVALUATORS and scorer.weight > 0
            for scorer in self.evaluation.scorers
        ):
            raise ValueError("GRPO requires a response-dependent scorer")
        if self.algorithm.name == "sft":
            if selected.packing and self.telemetry.training_batch.interval:
                raise ValueError(
                    "training_batch evaluation requires SFT packing=false "
                    "to preserve original training tuple identities"
                )
            if common.use_liger_kernel:
                raise ValueError(
                    "TRL 0.18 Liger SFT drops the required completion-only loss mask"
                )
            if selected.padding_free and common.attention_implementation != "flash_attention_2":
                raise ValueError(
                    "SFT padding_free requires attention_implementation: flash_attention_2"
                )
        if self.checkpoint.interval and common.num_steps % self.checkpoint.interval:
            raise ValueError("FO checkpoint.interval must divide algorithm.common.num_steps")
        if self.runtime.cpus < self.runtime.gpus:
            raise ValueError("runtime.cpus must be at least runtime.gpus")
        if self.runtime.gpus > 1 and self.runtime.cpus % self.runtime.gpus:
            raise ValueError("FO runtime.cpus must be divisible by runtime.gpus")
        return self


@dataclass(frozen=True)
class FirstOrderBatchPlan:
    world_size: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    effective_global_batch_size: int
    generation_batch_size: int | None = None
    steps_per_generation: int | None = None
    local_generation_batch_size: int | None = None
    unique_prompts_per_generation_batch: int | None = None


@dataclass(frozen=True)
class FirstOrderConfig:
    """Lean adapter from the validated YAML tree to pinned TRL arguments."""

    spec: FOExperimentSpec
    algorithm: str
    model_name: str
    model_revision: str | None
    dataset: str | None
    evaluation: tuple[tuple[str, float], ...]
    seed: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    per_device_eval_batch_size: int
    num_iterations: int
    max_samples: int
    validation_max_samples: int
    max_prompt_length: int | None
    max_new_tokens: int | None
    max_target_length: int | None
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    warmup_ratio: float
    lr_scheduler_type: str
    optim: str
    n_rollouts: int
    generation_batch_size: int | None
    steps_per_generation: int | None
    policy_iterations: int
    kl_coef: float
    clip_eps: float
    epsilon_high: float | None
    scale_rewards: bool
    loss_type: str
    mask_truncated_completions: bool
    disable_dropout: bool
    top_p: float
    top_k: int | None
    min_p: float | None
    temperature: float
    repetition_penalty: float
    packing: bool
    padding_free: bool
    pad_to_multiple_of: int | None
    use_liger_kernel: bool
    attn_implementation: str | None
    data_loader_workers: int
    gradient_checkpointing: bool
    trust_remote_code: bool
    model_dtype: str
    lora: int | None
    lora_adapter_path: str | None
    lora_rank: int | None
    timeout_seconds: int
    max_workers: int
    validation_interval: int
    training_batch_interval: int
    training_batch_verbose: bool
    validation_verbose: bool
    validation_seed: int
    runs_dir: Path
    run_name: str | None
    project_name: str | None
    wandb_sync: bool
    disable_stdout: bool
    enable_library_output: bool
    logging_steps: int
    ckpt_interval: int
    save_total_limit: int | None

    @classmethod
    def from_spec(cls, spec: FOExperimentSpec) -> "FirstOrderConfig":
        common = spec.algorithm.common
        generation = spec.evaluation.generation
        grpo = spec.algorithm.configs.grpo
        sft = spec.algorithm.configs.sft
        lora = spec.model.lora
        return cls(
            spec=spec,
            algorithm=spec.algorithm.name,
            model_name=spec.model.id,
            model_revision=None,
            dataset=None,
            evaluation=scorer_entries(spec.evaluation.scorers),
            seed=spec.experiment.seed,
            per_device_train_batch_size=common.per_device_train_batch_size,
            gradient_accumulation_steps=common.gradient_accumulation_steps,
            per_device_eval_batch_size=common.per_device_eval_batch_size,
            num_iterations=common.num_steps,
            max_samples=spec.data.train.max_samples,
            validation_max_samples=spec.data.validation.max_samples,
            max_prompt_length=common.max_prompt_length,
            max_new_tokens=generation.max_response_length,
            max_target_length=common.max_target_length,
            learning_rate=common.learning_rate,
            weight_decay=common.weight_decay,
            gradient_clip_norm=common.gradient_clip_norm,
            warmup_ratio=common.warmup_ratio,
            lr_scheduler_type=common.lr_scheduler_type,
            optim=common.optimizer,
            n_rollouts=generation.num_rollouts,
            generation_batch_size=grpo.generation_batch_size,
            steps_per_generation=grpo.steps_per_generation,
            policy_iterations=grpo.policy_iterations,
            kl_coef=grpo.kl_coefficient,
            clip_eps=grpo.clip_epsilon,
            epsilon_high=grpo.epsilon_high,
            scale_rewards=grpo.scale_rewards,
            loss_type=grpo.loss_type,
            mask_truncated_completions=grpo.mask_truncated_completions,
            disable_dropout=grpo.disable_dropout,
            top_p=generation.top_p,
            top_k=generation.top_k,
            min_p=generation.min_p,
            temperature=generation.temperature,
            repetition_penalty=generation.repetition_penalty,
            packing=sft.packing,
            padding_free=sft.padding_free,
            pad_to_multiple_of=sft.pad_to_multiple_of,
            use_liger_kernel=common.use_liger_kernel,
            attn_implementation=common.attention_implementation,
            data_loader_workers=common.data_loader_workers,
            gradient_checkpointing=common.gradient_checkpointing,
            trust_remote_code=False,
            model_dtype=spec.tensors.model_dtype,
            lora=lora.alpha if isinstance(lora, GeneratedLoraConfig) else None,
            lora_adapter_path=str(lora.path) if isinstance(lora, AdapterLoraConfig) else None,
            lora_rank=lora.rank if isinstance(lora, GeneratedLoraConfig) else None,
            timeout_seconds=spec.evaluation.timeout_seconds,
            max_workers=spec.runtime.cpus,
            validation_interval=spec.telemetry.validation.interval,
            training_batch_interval=spec.telemetry.training_batch.interval,
            training_batch_verbose=spec.telemetry.training_batch.verbose,
            validation_verbose=spec.telemetry.validation.verbose,
            validation_seed=(
                spec.experiment.seed
                if spec.telemetry.validation.seed is None
                else spec.telemetry.validation.seed
            ),
            runs_dir=spec.storage.artifact_root,
            run_name=spec.experiment.name,
            project_name=spec.telemetry.wandb.project,
            wandb_sync=spec.telemetry.wandb.enabled,
            disable_stdout=not spec.telemetry.stdout,
            enable_library_output=spec.telemetry.library_output,
            logging_steps=spec.telemetry.logging_interval,
            ckpt_interval=spec.checkpoint.interval,
            save_total_limit=(1 if spec.checkpoint.retention == "last" else None),
        )

    def validate(self) -> None:
        self.spec.model_validate(self.spec.model_dump(mode="python"))

    def serialized_config(self) -> dict:
        return canonical_config_payload(self.spec)

    def batch_plan(self, *, world_size: int) -> FirstOrderBatchPlan:
        if world_size <= 0:
            raise ValueError("world_size must be greater than zero")
        global_device_batch = world_size * self.per_device_train_batch_size
        effective_batch = global_device_batch * self.gradient_accumulation_steps
        if self.algorithm != "grpo":
            return FirstOrderBatchPlan(
                world_size=world_size,
                per_device_train_batch_size=self.per_device_train_batch_size,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                effective_global_batch_size=effective_batch,
            )
        if self.generation_batch_size is not None:
            generation_batch = self.generation_batch_size
            if generation_batch % global_device_batch:
                raise ValueError(
                    "generation_batch_size must be divisible by world_size * "
                    "per_device_train_batch_size"
                )
            steps_per_generation = generation_batch // global_device_batch
        else:
            steps_per_generation = (
                self.steps_per_generation
                if self.steps_per_generation is not None
                else self.gradient_accumulation_steps
            )
            generation_batch = global_device_batch * steps_per_generation
        if generation_batch % self.n_rollouts:
            raise ValueError(
                "GRPO generation batch must be divisible by num_rollouts"
            )
        return FirstOrderBatchPlan(
            world_size=world_size,
            per_device_train_batch_size=self.per_device_train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            effective_global_batch_size=effective_batch,
            generation_batch_size=generation_batch,
            steps_per_generation=steps_per_generation,
            local_generation_batch_size=generation_batch // world_size,
            unique_prompts_per_generation_batch=generation_batch // self.n_rollouts,
        )


def resolve_first_order_run_name(
    config: FirstOrderConfig,
    algorithm_type: type,
) -> FirstOrderConfig:
    """Resolve the historical deterministic FO name when YAML leaves it null."""
    if config.run_name is not None:
        return config
    parameters = {
        **lora_name_parameters(config.spec.model),
        **algorithm_type.run_name_parameters(config),
    }
    return replace(config, run_name=run_name(config.algorithm, parameters))


def resolve_token_limits(
    config: FirstOrderConfig,
    capabilities: Iterable[DatasetCapabilities],
) -> FirstOrderConfig:
    measured = tuple(capabilities)
    if not measured:
        raise ValueError("Token limits cannot be resolved before dataset preflight")
    prompt_required = max(item.max_prompt_tokens for item in measured)
    response_required = max(item.max_response_tokens for item in measured)
    reference_required = max(item.max_reference_tokens for item in measured)
    prompt = config.max_prompt_length or prompt_required
    response = config.max_new_tokens or response_required
    target = config.max_target_length or reference_required or response
    if config.max_prompt_length is not None and prompt < prompt_required:
        Logger.warning(
            "max_prompt_length %d is below the measured %d tokens; prompts may truncate.",
            prompt,
            prompt_required,
        )
    return replace(
        config,
        max_prompt_length=int(prompt),
        max_new_tokens=int(response),
        max_target_length=int(target),
    )
