"""Strict collection settings and layer-relative path composition."""
from pathlib import Path
from typing import Literal
import json
import math

from pydantic import Field, model_validator
from src.core.configuration import (
    DataConfig, FrozenConfig, RuntimeConfig, ScorerConfig, SampleLimit, StorageConfig,
    EvaluatorRuntimeConfig, read_config_input, deep_merge,
)
from src.core.seeding import MAX_SEED_VALUE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configurations/default/collection.yaml"


class Experiment(FrozenConfig):
    name: str = Field(default="trajectory-density", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$", description="Collection directory name beneath storage.artifact_root.")
    seed: int = Field(default=123456, ge=0, le=MAX_SEED_VALUE, description="Measurement seed; does not replace source model/optimizer initialization seed.")


class Source(FrozenConfig):
    run_dir: Path | None = Field(default=None, description="Existing ZO run containing config.yaml and model_tree.json; required for execution. Relative to declaring YAML layer.")
    prefer_saved_checkpoints: bool = Field(default=True, description="Load each available model.pt/optimizer.pt independently instead of replaying that component.")


class Replay(FrozenConfig):
    mode: Literal["recorded", "algebraic"] = Field(default="recorded", description="Recorded worker blocks or ideal anchor-based algebra, starting from a saved/resident anchor.")
    reuse_resident_anchor: bool = Field(default=True, description="Reuse a clean resident model and optimizer anchor when newer than usable disk checkpoints. False starts from saved artifacts or initialization.")


class Anchors(FrozenConfig):
    start: int = Field(default=0, ge=0, description="First anchor to measure; preceding transitions are still replayed.")
    stop: int | None = Field(default=None, ge=0, description="Last anchor to measure, inclusive; null selects the last committed source anchor.")
    stride: int = Field(default=1, gt=0, description="Measure every N anchors; optimizer still advances through intervening steps.")

    @model_validator(mode="after")
    def ordered(self):
        if self.stop is not None and self.stop < self.start:
            raise ValueError("anchors.stop must be >= anchors.start")
        return self


class Scale(FrozenConfig):
    mode: Literal["fixed", "optimizer"] = Field(default="fixed", description="Fixed scalar Gaussian standard deviation or live scalar/elementwise optimizer sigma.")
    sigma: float | None = Field(default=0.0008, gt=0, description="Positive finite Gaussian standard deviation for fixed mode; must be null for optimizer mode.")

    @model_validator(mode="after")
    def coherent(self):
        if self.mode == "optimizer" and self.sigma is not None:
            raise ValueError("optimizer scale requires sampling.scale.sigma: null")
        if self.mode == "fixed" and (self.sigma is None or not math.isfinite(self.sigma)):
            raise ValueError("fixed scale requires a positive finite sigma")
        return self


class Sampling(FrozenConfig):
    points: int = Field(default=1000, gt=0, le=MAX_SEED_VALUE, description="K independent Gaussian perturbations per measured anchor; baseline is additional.")
    seed_policy: Literal["shared", "independent"] = Field(default="shared", description="Reuse standard-normal directions across anchors or derive a fresh set per anchor.")
    scale: Scale = Field(default_factory=Scale, description="Exactly one neighborhood scale; no normalization or optimizer subspace restriction.")


class Task(FrozenConfig):
    name: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$", description="Registered evaluation task; null inherits source task. A different task requires explicit max_samples.")
    split: Literal["train", "validation"] = Field(default="train", description="Only training or validation split is supported.")
    max_samples: SampleLimit | None = Field(default=None, description="Loaded prefix size; -1 uses all examples; null inherits the selected source split limit.")


class Evaluation(FrozenConfig):
    max_response_length: int | None = Field(default=None, gt=0, description="Maximum generated tokens per response. Null inherits the source run setting.")
    scorers: tuple[ScorerConfig, ...] | None = Field(default=None, min_length=1, description="Registered scorer names and positive weights, normalized to sum to one; null inherits source scorers.")
    mini_batch_size: SampleLimit = Field(default=32, description="Dataset prompts per inference request, NOT perturbations; -1 means entire selected dataset; final batch can be smaller.")
    temperature: float = Field(default=0, ge=0, allow_inf_nan=False, description="Generation sampling temperature; zero selects greedy decoding.")
    num_rollouts: int = Field(default=1, gt=0, description="Responses per prompt; more than one requires positive temperature.")
    timeout_seconds: int = Field(default=10, gt=0, description="Per-sample scorer timeout in seconds, not generation/job timeout.")

    @model_validator(mode="after")
    def coherent(self):
        if self.num_rollouts > 1 and self.temperature <= 0:
            raise ValueError("multiple rollouts require positive temperature")
        if self.scorers is not None:
            normalized = EvaluatorRuntimeConfig(scorers=self.scorers, timeout_seconds=self.timeout_seconds)
            object.__setattr__(self, "scorers", normalized.scorers)
        return self


class Runtime(FrozenConfig):
    cpus: int = Field(default=6, gt=0, description="Physical CPU budget, at least the GPU count.")
    gpus: int = Field(default=2, gt=0, description="One full-model inference engine per GPU.")
    gpu_ids: tuple[int, ...] | None = Field(default=None, description="Optional unique nonnegative physical GPU IDs; length must equal gpus.")
    ray_object_store_memory: int | None = Field(default=None, gt=0, description="Ray object-store bytes; null uses shared runtime default.")
    gpu_memory_utilization: float | None = Field(default=None, gt=0, lt=1, description="vLLM GPU-memory fraction; null derives a safe value including optimizer workspace.")
    vram_reserve_gib: float = Field(default=2, ge=0, allow_inf_nan=False, description="Additional GPU memory reserved outside planned workload, in GiB.")

    @model_validator(mode="after")
    def placement(self):
        RuntimeConfig(cpus=self.cpus, gpus=self.gpus, gpu_ids=self.gpu_ids)
        return self


class Tensors(FrozenConfig):
    anchor_model: bool = Field(
        default=True,
        description="Use the shared exact model-dtype GPU anchor; false retains CPU snapshots. Noise and other tensor dtypes inherit the source ZO run.",
    )


class Telemetry(FrozenConfig):
    stdout: bool = Field(default=True, description="Print collection progress to standard output.")
    library_output: bool = Field(default=False, description="Allow third-party library output; requires stdout.")

    @model_validator(mode="after")
    def coherent(self):
        if self.library_output and not self.stdout:
            raise ValueError("library_output requires stdout")
        return self


class Storage(StorageConfig):
    """Artifact location; every collection requires a fresh directory."""

class Collection(FrozenConfig):
    data: DataConfig | None = Field(default=None, description="Prepared files and split limits. Null inherits the source run data settings.")
    experiment: Experiment = Field(default_factory=Experiment, description="Collection identity and measurement randomness.")
    replay: Replay = Field(default_factory=Replay, description="Reconstruction mode and resident-anchor reuse.")
    source: Source = Field(default_factory=Source, description="Read-only recorded ZO experiment.")
    anchors: Anchors = Field(default_factory=Anchors, description="Inclusive measurement range; all required transitions are replayed.")
    sampling: Sampling = Field(default_factory=Sampling, description="Gaussian neighborhood sampling only; no density statistics.")
    task: Task = Field(default_factory=Task, description="Fixed dataset used for all measured models.")
    evaluation: Evaluation = Field(default_factory=Evaluation, description="Scorers, prompt mini-batches and decoding.")
    runtime: Runtime = Field(default_factory=Runtime, description="Placement and memory controls; replay dtypes/backend remain inherited.")
    tensors: Tensors = Field(default_factory=Tensors, description="Anchor storage; replay dtypes remain inherited from the source ZO run.")
    telemetry: Telemetry = Field(default_factory=Telemetry, description="Console output only; no W&B or profiler artifacts.")
    storage: Storage = Field(description="Artifact parent; each collection requires a new output directory.")


def load_collection(config=None, config_yaml=None):
    """Reuse shared YAML parsing/merge; resolve this pipeline's paths per layer."""
    paths = [str(DEFAULT)] + ([config] if isinstance(config, str) else list(config or []))
    if paths.count("-") > 1:
        raise ValueError("--config - may be supplied at most once")
    merged = {}
    for path in paths:
        layer = read_config_input(config=path, config_yaml=None)
        value = layer.value
        for section, key in (("source", "run_dir"), ("storage", "artifact_root")):
            raw = value.get(section, {}).get(key)
            if raw is not None:
                target = Path(raw).expanduser()
                value[section][key] = str((layer.source_directory / target).resolve())
        merged = deep_merge(merged, value)
    if config_yaml is not None:
        layer = read_config_input(config=None, config_yaml=config_yaml)
        for section, key in (("source", "run_dir"), ("storage", "artifact_root")):
            raw = layer.value.get(section, {}).get(key)
            if raw is not None:
                layer.value[section][key] = str(Path(raw).expanduser().resolve())
        merged = deep_merge(merged, layer.value)
    return Collection.model_validate(merged)


def schema_text():
    return json.dumps(Collection.model_json_schema(), indent=2, sort_keys=True) + "\n"
