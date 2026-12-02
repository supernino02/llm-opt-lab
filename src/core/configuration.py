"""Strict YAML configuration I/O shared by the ZO and first-order entrypoints."""

from __future__ import annotations

import argparse
import copy
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Sequence, TypeVar

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator, model_validator

from src.core.seeding import MAX_SEED_VALUE


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIGURATION_ROOT = WORKSPACE_ROOT / "configurations" / "default"
_COMPONENT_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_T = TypeVar("_T", bound=BaseModel)


def smoke_progress(pipeline: str, message: str) -> None:
    """Keep smoke-run progress visible without corrupting JSON stdout."""
    print(f"{pipeline} smoke: {message}...", file=sys.stderr, flush=True)


class FrozenConfig(BaseModel):
    """Immutable, fully validated configuration that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class ExperimentConfig(FrozenConfig):
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description=(
            "Optional experiment run name. When null, the selected pipeline derives "
            "a deterministic name from the optimization settings."
        ),
    )
    seed: int = Field(ge=0, le=MAX_SEED_VALUE, description="Global random seed for reproducibility.")

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("experiment name cannot be blank")
        return value


def _nonzero_sample_limit(value: int) -> int:
    if value == 0:
        raise ValueError("Sample limits must be -1 (all entries) or a positive integer.")
    return value


SampleLimit = Annotated[
    int,
    Field(
        strict=True, ge=-1,
        json_schema_extra={"anyOf": [{"const": -1}, {"minimum": 1}]},
    ),
    AfterValidator(_nonzero_sample_limit),
]


class TrainingDataConfig(FrozenConfig):
    file: Path = Field(description="One prepared training file; relative paths use the YAML layer declaring it. Its data_source identifies the task.")
    max_samples: SampleLimit = Field(default=-1, description="Maximum training records to load; -1 loads the complete file.")

    @field_validator("file", mode="before")
    @classmethod
    def explicit_file(cls, value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Dataset file must be one nonempty path.")
        return value


class ValidationDataConfig(FrozenConfig):
    file: Path | None = Field(default=None, description="One prepared validation file; null means no validation split. Relative paths use the declaring YAML layer.")
    max_samples: SampleLimit = Field(default=-1, description="Maximum validation records per pass; -1 uses the complete file.")

    @field_validator("file", mode="before")
    @classmethod
    def explicit_file(cls, value):
        return None if value is None else TrainingDataConfig.explicit_file(value)


class DataConfig(FrozenConfig):
    train: TrainingDataConfig = Field(description="Prepared training file and record limit.")
    validation: ValidationDataConfig = Field(default_factory=ValidationDataConfig, description="Optional prepared validation file and record limit.")

    def files_by_split(self):
        return {
            "train": (self.train.file,),
            "validation": () if self.validation.file is None else (self.validation.file,),
        }


def resolve_data_paths(value, source_directory):
    """Resolve each split's file against the YAML layer that declares it."""
    data = value.get('data')
    if isinstance(data, dict):
        for key in ("train", "validation"):
            split = data.get(key)
            if isinstance(split, dict):
                path = split.get("file")
                if isinstance(path, (str, Path)) and str(path).strip():
                    split["file"] = str(_resolve_path(Path(path), source_directory))
    return value


class GenerationConfig(FrozenConfig):
    max_response_length: int = Field(gt=0, description="Maximum generated response tokens.")
    temperature: float = Field(ge=0, description="Response sampling temperature; zero selects greedy generation.")
    num_rollouts: int = Field(gt=0, description="Independent responses generated for each prompt; multiple rollouts require positive temperature. GRPO requires at least two.")

    @model_validator(mode="after")
    def coherent_sampling(self):
        if self.num_rollouts > 1 and self.temperature <= 0:
            raise ValueError("multiple rollouts require temperature greater than zero")
        return self


DepthBound = Annotated[int, Field(strict=True, ge=0)] | Annotated[
    str, Field(strict=True, pattern=r"^[0-9]+(?:\.[0-9]+)?%$")
]


class TensorSelectionConfig(FrozenConfig):
    min_depth: DepthBound | None = Field(default=None, description="Inclusive zero-based block index, or percentage lower boundary; global tensors are unaffected.")
    max_depth: DepthBound | None = Field(default=None, description="Inclusive zero-based block index, or exclusive percentage upper boundary; global tensors are unaffected.")
    include_types: tuple[str, ...] = Field(default=(), description="Logical packed-module include patterns, shared by native and LoRA modes: embedding.token, attention.qkv, attention.out, mlp.gate_up, mlp.down, norm.input, norm.post_attention, norm.final, output_head. Families and glob patterns are accepted; empty selects all eligible tensors.")
    exclude_types: tuple[str, ...] = Field(default=(), description="Logical packed-module exclude patterns; Q/K/V, gate/up, and adapter factors cannot be selected separately.")
    include_names: tuple[str, ...] = Field(default=(), description="Logical name include patterns: blocks.<depth>.<type> or global.<type>; empty imposes no restriction.")
    exclude_names: tuple[str, ...] = Field(default=(), description="Logical packed-module name exclude patterns.")

    @field_validator("min_depth", "max_depth")
    @classmethod
    def percentage_range(cls, value):
        if isinstance(value, str) and not 0 <= Fraction(value[:-1]) <= 100:
            raise ValueError("Depth percentages must be between 0% and 100%")
        return value

    @field_validator("include_types", "exclude_types", "include_names", "exclude_names")
    @classmethod
    def patterns(cls, values):
        if any(not value or value != value.strip() for value in values):
            raise ValueError("Tensor selectors must be nonempty, whitespace-free patterns")
        if len(values) != len(set(values)):
            raise ValueError("Duplicate tensor selectors")
        return values

    @model_validator(mode="after")
    def depths(self):
        lower, upper = self.min_depth, self.max_depth
        if isinstance(lower, int) and isinstance(upper, int) and lower > upper:
            raise ValueError("min_depth must not exceed max_depth")
        if isinstance(lower, str) and isinstance(upper, str) and Fraction(lower[:-1]) >= Fraction(upper[:-1]):
            raise ValueError("Percentage depth range must have a lower boundary below its upper boundary")
        return self

    @property
    def unrestricted(self):
        return self == TensorSelectionConfig()

    @property
    def uses_percentages(self):
        return isinstance(self.min_depth, str) or isinstance(self.max_depth, str)

    def resolve_depths(self, num_layers: int | None):
        """Resolve exact rational percentages against the full decoder, once per plan."""
        if self.min_depth is None and self.max_depth is None:
            return self
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("Depth selection requires the model's full decoder layer count")
        def resolve(value, upper=False):
            if not isinstance(value, str):
                return value
            boundary = int(Fraction(value[:-1]) * num_layers / 100)
            return boundary - int(upper)
        lower = resolve(self.min_depth)
        upper = resolve(self.max_depth, upper=True)
        if (lower if lower is not None else 0) > (upper if upper is not None else num_layers - 1):
            raise ValueError("Depth selection resolves to an empty block range")
        if any(bound is not None and not 0 <= bound < num_layers for bound in (lower, upper)):
            raise ValueError("Depth selector exceeds the decoder block range")
        return self.model_copy(update={"min_depth": lower, "max_depth": upper})


class GeneratedLoraConfig(FrozenConfig):
    path: None = Field(default=None, description="Null generates a new adapter; set a directory path to load an existing adapter instead.")
    alpha: int = Field(
        gt=0,
        description="LoRA scaling factor applied to the low-rank update.",
    )
    rank: int = Field(
        gt=0,
        description="Rank of the generated low-rank adapter matrices.",
    )
    placement: TensorSelectionConfig | None = Field(
        default=None,
        description="Optional explicit packed-module adapter placement. Omitted or empty placement inherits ZO tensors.selection; explicit placement may include frozen adapters.",
    )


class AdapterLoraConfig(FrozenConfig):
    path: Path = Field(
        description=(
            "Path to an existing LoRA adapter; relative paths use the YAML layer "
            "that declares this field."
        )
    )

    @field_validator("path", mode="before")
    @classmethod
    def nonempty_path(cls, value):
        return TrainingDataConfig.explicit_file(value)


def _lora_mode(value):
    path = value.get("path") if isinstance(value, dict) else getattr(value, "path", None)
    return "generated" if path is None else "adapter"


LoraConfig = Annotated[
    Annotated[GeneratedLoraConfig, Tag("generated")] | Annotated[AdapterLoraConfig, Tag("adapter")],
    Discriminator(_lora_mode),
]


class ModelConfig(FrozenConfig):
    id: str = Field(min_length=1, description="Hugging Face model ID or path.")
    lora: LoraConfig | None = Field(
        default=None,
        description="Null uses native parameters. An object with path:null generates an adapter using rank/alpha; a directory path loads saved adapter coverage, rank, and alpha."
    )

    @field_validator("id")
    @classmethod
    def clean_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model id cannot be blank")
        return value


class ScorerConfig(FrozenConfig):
    name: str = Field(description="Registered scorer used for rewards or evaluation.")
    weight: Annotated[float, Field(ge=0)] | Literal[-1] = Field(
        default=1.0,
        description=(
            "Non-negative reward weight, normalized over positive weights. "
            "0 keeps diagnostics in every scope; -1 evaluates diagnostics only "
            "for scheduled training_batch/validation, not optimization rollouts."
        ),
    )

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        value = value.strip().lower()
        if not _COMPONENT_NAME.fullmatch(value):
            raise ValueError("scorer name must use lowercase letters, digits, and underscores")
        return value

    @field_validator("weight")
    @classmethod
    def valid_scorer_weight(cls, value: float) -> float:
        if not math.isfinite(value) or (value < 0 and value != -1):
            raise ValueError("scorer weight must be finite and either non-negative or -1")
        return float(value)


class EvaluationScopeConfig(FrozenConfig):
    interval: int = Field(
        default=0,
        ge=0,
        description="Run this evaluation scope every N optimization steps; 0 disables it.",
    )
    verbose: bool = Field(
        default=False,
        description="Emit per-sample details when this evaluation scope runs.",
    )

    @model_validator(mode="before")
    @classmethod
    def auto_disable_on_zero_interval(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("interval") == 0:
            data["verbose"] = False
        return data


class ValidationScopeConfig(EvaluationScopeConfig):
    seed: int | None = Field(
        default=None,
        ge=0,
        le=MAX_SEED_VALUE,
        description="Validation sampling seed; null reuses experiment.seed.",
    )

    @model_validator(mode="before")
    @classmethod
    def auto_disable_validation_on_zero(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("interval") == 0:
            data["seed"] = None
        return data


class PerturbationScopeConfig(FrozenConfig):
    verbose: bool = Field(
        default=False,
        description="Emit per-perturbation diagnostic details during ZO evaluation.",
    )


class EvaluatorRuntimeConfig(FrozenConfig):
    scorers: tuple[ScorerConfig, ...] = Field(
        min_length=1,
        description="Ordered scorers whose normalized weights form the final reward.",
    )
    timeout_seconds: int = Field(
        default=10,
        gt=0,
        description="Per-sample scorer timeout in seconds.",
    )

    @model_validator(mode="after")
    def normalized_unique_scorers(self) -> "EvaluatorRuntimeConfig":
        names = [item.name for item in self.scorers]
        if len(names) != len(set(names)):
            raise ValueError("each scorer may appear only once")
        total = math.fsum(max(item.weight, 0) for item in self.scorers)
        if total <= 0:
            raise ValueError("sum of scorer weights must be strictly positive")
        normalized = tuple(
            item.model_copy(update={"weight": -1.0 if item.weight == -1 else item.weight / total})
            for item in self.scorers
        )
        object.__setattr__(self, "scorers", normalized)
        return self


class GenerationEvaluationConfig(EvaluatorRuntimeConfig):
    generation: GenerationConfig = Field(description="Response generation token budget and sampling settings.")


class RuntimeConfig(FrozenConfig):
    cpus: int = Field(default=16, gt=0, description="Total physical CPUs to allocate.")
    gpus: int = Field(default=1, gt=0, description="Total physical GPUs to allocate.")
    gpu_ids: tuple[int, ...] | None = Field(default=None, description="Specific GPU IDs to use (optional).")
    deterministic: bool = Field(default=True, description="Whether to enforce deterministic operations where possible.")

    @model_validator(mode="after")
    def validate_gpu_ids(self) -> "RuntimeConfig":
        if self.cpus < self.gpus:
            raise ValueError("cpus must be at least gpus")
        if self.gpu_ids is None:
            return self
        if len(self.gpu_ids) != self.gpus:
            raise ValueError("gpu_ids length must equal gpus")
        if len(set(self.gpu_ids)) != len(self.gpu_ids) or min(self.gpu_ids) < 0:
            raise ValueError("gpu_ids must contain unique nonnegative ids")
        return self


class WandbConfig(FrozenConfig):
    enabled: bool = Field(
        default=False,
        description="Send run telemetry to Weights & Biases.",
    )
    project: str | None = Field(
        default=None,
        description="Weights & Biases project name; required when wandb.enabled is true.",
    )

    @model_validator(mode="before")
    @classmethod
    def auto_clear_project(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("enabled"):
            data["project"] = None
        return data

    @model_validator(mode="after")
    def require_project(self) -> "WandbConfig":
        if self.enabled and (self.project is None or not self.project.strip()):
            raise ValueError("wandb.project is required when W&B is enabled")
        return self


class TelemetryConfig(FrozenConfig):
    training_batch: EvaluationScopeConfig = Field(default_factory=EvaluationScopeConfig, description="Periodic evaluation and logging of the unperturbed model on the current training batch.")
    validation: ValidationScopeConfig = Field(default_factory=ValidationScopeConfig, description="Periodic evaluation and logging on data.validation; its sample limit is data.validation.max_samples.")
    stdout: bool = Field(
        default=True,
        description="Write llm-opt-lab logs and metrics to standard output.",
    )
    library_output: bool = Field(
        default=False,
        description="Allow output from third-party libraries when stdout is enabled.",
    )
    wandb: WandbConfig = Field(
        default_factory=WandbConfig,
        description="Weights & Biases telemetry settings.",
    )

    @model_validator(mode="before")
    @classmethod
    def auto_disable_library_output(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("stdout"):
            data["library_output"] = False
        return data

    @model_validator(mode="after")
    def library_output_needs_stdout(self) -> "TelemetryConfig":
        if self.library_output and not self.stdout:
            raise ValueError("library_output requires stdout")
        return self


class StorageConfig(FrozenConfig):
    artifact_root: Path = Field(
        description=(
            "Root directory for run artifacts; relative paths use the YAML layer "
            "that declares this field."
        )
    )


class ConfigInput(FrozenConfig):
    source_path: Path | None
    source_directory: Path
    artifact_root_directory: Path | None = None
    adapter_path_directory: Path | None = None
    value: dict[str, Any]


def config_override_arguments(value: Mapping[str, Any]) -> list[str]:
    """Encode a mapping as CLI assignments, preserving YAML value types."""
    arguments = []
    for key, item in value.items():
        if isinstance(item, Mapping) and item:
            arguments.extend(
                f"{key}.{argument}" for argument in config_override_arguments(item)
            )
        else:
            encoded = yaml.safe_dump(
                item, default_flow_style=True, sort_keys=False
            ).removesuffix("...\n").strip()
            arguments.append(f"{key}={encoded}")
    return arguments


def _unchanged_layer(layer):
    return layer


class _ConfigOverridesAction(argparse.Action):
    def __init__(self, *args, normalize_layer, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalize_layer = normalize_layer

    def __call__(self, parser, namespace, values, option_string=None):
        merged: dict[str, Any] = {}
        for assignment in values:
            key, separator, text = assignment.partition("=")
            parts = key.split(".")
            if not separator or any(not part or part.strip() != part for part in parts):
                raise argparse.ArgumentError(
                    self, f"expected dotted key=value, got {assignment!r}"
                )
            try:
                value = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise argparse.ArgumentError(self, f"invalid value for {key}: {exc}") from exc
            layer = value
            for part in reversed(parts):
                layer = {part: layer}
            merged = deep_merge(merged, self.normalize_layer(layer))
        # Keep the programmatic configuration loader independent of CLI syntax.
        namespace.config_yaml = yaml.safe_dump(merged) if values else None
        setattr(namespace, self.dest, values)


def add_config_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_smoke: bool = True,
    normalize_layer=_unchanged_layer,
) -> None:
    group = parser.add_argument_group("configuration")
    group.add_argument(
        "--config",
        metavar="FILE",
        action="append",
        help=(
            "YAML overlay file. Repeat to merge files from left to right after the "
            "built-in pipeline default. Use '-' once to read one layer from standard input."
        ),
    )
    group.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        action=_ConfigOverridesAction,
        normalize_layer=normalize_layer,
        help=(
            "Dotted configuration assignments applied after every --config layer, "
            "from left to right. Values use YAML types. "
            "Example: tensors.model_dtype=float16 experiment.seed=17"
        ),
    )
    group.add_argument(
        "--help-config",
        action="store_true",
        help="Print the JSON schema for the YAML configuration and exit.",
    )
    if include_smoke:
        parser.add_argument(
            "--smoke-run",
            action="store_true",
            help="Validate and preload runtime assets without allocating GPUs or creating a run.",
        )
        parser.add_argument(
            "--output-format",
            choices=("text", "json"),
            default="text",
            help="Smoke report format.",
        )


def _config_sources(config: str | Sequence[str] | None) -> tuple[str, ...]:
    if config is None:
        return ()
    if isinstance(config, str):
        return (config,)
    return tuple(str(item) for item in config)


def _read_yaml_text_mapping(text: str, label: str) -> dict[str, Any]:
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"could not parse {label}: {exc}") from exc
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one YAML mapping")
    return value


def _declares_nested_key(value: Mapping[str, Any], *keys: str) -> bool:
    current: Any = value
    for key in keys[:-1]:
        if not isinstance(current, Mapping) or key not in current:
            return False
        current = current[key]
    return isinstance(current, Mapping) and keys[-1] in current


def read_config_input(
    *,
    config: str | Sequence[str] | None,
    config_yaml: str | None,
    normalize_layer=_unchanged_layer,
) -> ConfigInput:
    sources = _config_sources(config)
    if not sources and config_yaml is None:
        raise ValueError("at least one configuration file or overlay is required")
    if sources.count("-") > 1:
        raise ValueError("--config - may be supplied at most once")

    merged_value: dict[str, Any] = {}
    source_path = None
    source_directory = Path.cwd().resolve()
    artifact_root_directory = None
    adapter_path_directory = None

    for source in sources:
        if source == "-":
            text = sys.stdin.read()
            label = "standard input"
            layer_path = None
            layer_directory = Path.cwd().resolve()
        else:
            layer_path = Path(source).expanduser().resolve()
            layer_directory = layer_path.parent
            label = str(layer_path)
            try:
                text = layer_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(f"could not read configuration {layer_path}: {exc}") from exc

        layer = resolve_data_paths(_read_yaml_text_mapping(text, label), layer_directory)
        merged_value = deep_merge(merged_value, normalize_layer(layer))
        source_path = layer_path
        source_directory = layer_directory
        if _declares_nested_key(layer, "storage", "artifact_root"):
            artifact_root_directory = layer_directory
        if _declares_nested_key(layer, "model", "lora", "path"):
            adapter_path_directory = layer_directory

    if config_yaml is not None:
        layer_directory = Path.cwd().resolve()
        layer = resolve_data_paths(_read_yaml_text_mapping(config_yaml, "raw YAML"), layer_directory)
        merged_value = deep_merge(merged_value, normalize_layer(layer))
        source_directory = layer_directory
        if _declares_nested_key(layer, "storage", "artifact_root"):
            artifact_root_directory = layer_directory
        if _declares_nested_key(layer, "model", "lora", "path"):
            adapter_path_directory = layer_directory

    return ConfigInput(
        source_path=source_path,
        source_directory=source_directory,
        artifact_root_directory=artifact_root_directory,
        adapter_path_directory=adapter_path_directory,
        value=merged_value,
    )


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"could not read default configuration {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"default configuration {path} must contain one mapping")
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge mappings recursively; lists and explicit nulls replace the default."""
    result = copy.deepcopy(dict(base))
    for key, incoming in override.items():
        current = result.get(key)
        if isinstance(current, Mapping) and isinstance(incoming, Mapping):
            result[key] = deep_merge(current, incoming)
        else:
            result[key] = copy.deepcopy(incoming)
    # A path changes adapter mode. Fields from the previous mode must not leak
    # across YAML layers (for example, FO's default generated rank and alpha).
    incoming_model = override.get("model")
    previous_model = base.get("model")
    if isinstance(incoming_model, Mapping) and isinstance(previous_model, Mapping):
        incoming_lora = incoming_model.get("lora")
        previous_lora = previous_model.get("lora")
        if isinstance(incoming_lora, Mapping) and isinstance(previous_lora, Mapping) and "path" in incoming_lora:
            if (incoming_lora["path"] is None) != (previous_lora.get("path") is None):
                result["model"]["lora"] = copy.deepcopy(dict(incoming_lora))
    return result


def _resolve_path(value: Path, source_directory: Path) -> Path:
    path = value.expanduser()
    if not path.is_absolute():
        path = source_directory / path
    return path.resolve()


def load_pipeline_config(
    model: type[_T],
    *,
    default_name: str,
    config: str | Sequence[str] | None,
    config_yaml: str | None,
) -> _T:
    """Load one standard pipeline configuration from the shared defaults."""
    return load_config(
        model,
        default_path=DEFAULT_CONFIGURATION_ROOT / default_name,
        config=config,
        config_yaml=config_yaml,
    )


def load_config(
    model: type[_T],
    *,
    default_path: Path,
    config: str | Sequence[str] | None,
    config_yaml: str | None,
) -> _T:
    """Validate defaults plus ordered overlays for any strict configuration model.

    Storage is optional so small auxiliary pipelines can reuse the same composition
    rules without pretending to be a training run. Model adapter paths retain the
    standard layer-relative resolution whenever a model section is present.
    """
    default_path = default_path.expanduser().resolve()
    if config is None and config_yaml is None:
        incoming = ConfigInput(
            source_path=None,
            source_directory=Path.cwd().resolve(),
            value={},
        )
    else:
        incoming = read_config_input(
            config=config, config_yaml=config_yaml,
            normalize_layer=getattr(model, "normalize_layer", _unchanged_layer),
        )
    defaults = resolve_data_paths(_read_yaml_mapping(default_path), default_path.parent)
    parsed = model.model_validate(deep_merge(defaults, incoming.value))
    updates: dict[str, Any] = {}

    storage = getattr(parsed, "storage", None)
    if storage is not None:
        configured_artifact_root = os.environ.get("LLM_OPT_ARTIFACT_ROOT")
        if incoming.artifact_root_directory is not None:
            artifact_value = storage.artifact_root
            artifact_base = incoming.artifact_root_directory
        elif configured_artifact_root:
            artifact_value = Path(configured_artifact_root)
            artifact_base = Path.cwd()
        else:
            artifact_value = storage.artifact_root
            artifact_base = default_path.parent
        updates["storage"] = storage.model_copy(update={
            "artifact_root": _resolve_path(artifact_value, artifact_base),
        })

    model_config = getattr(parsed, "model", None)
    if model_config is not None and isinstance(model_config.lora, AdapterLoraConfig):
        adapter_base = incoming.adapter_path_directory or default_path.parent
        updates["model"] = model_config.model_copy(update={
            "lora": model_config.lora.model_copy(update={
                "path": _resolve_path(model_config.lora.path, adapter_base),
            }),
        })

    return parsed.model_copy(update=updates) if updates else parsed


def canonical_config_payload(config: BaseModel) -> dict[str, Any]:
    """Return the portable, replayable form persisted for one resolved run.

    Defaults remain materialized, but inactive algorithm branches are discarded.
    Runtime-only placement such as ``LLM_OPT_RUN_DIR`` is deliberately
    absent because it never mutates the validated configuration.
    """
    payload = config.model_dump(mode="json")
    algorithm = payload.get("algorithm")
    if not isinstance(algorithm, dict):
        return payload

    selected = algorithm.get("name")
    configs = algorithm.get("configs")
    if isinstance(selected, str) and isinstance(configs, dict):
        algorithm["configs"] = (
            {selected: configs[selected]} if selected in configs else {}
        )

    return payload


def dump_yaml(config: BaseModel) -> str:
    return yaml.safe_dump(
        config.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )


def scorer_entries(
    scorers: Sequence[ScorerConfig],
) -> tuple[tuple[str, float], ...]:
    return tuple((scorer.name, float(scorer.weight)) for scorer in scorers)
