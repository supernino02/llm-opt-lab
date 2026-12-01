"""Connect VERL entry points to the shared prepared-data and reward contracts."""
import os
from pathlib import Path

from omegaconf import OmegaConf


def _file_list(value):
    return [value] if isinstance(value, str) else list(value)


def configure(config, algorithm):
    run_dir = os.environ.get("VERL_RUN_DIR")
    task = config.get("task", {})
    evaluation = config.get("evaluation", {})
    native_task = task.get("name")
    scorers = evaluation.get("scorers")
    if algorithm == "es" and not native_task:
        raise ValueError("RandOpt ES requires task.name, prepared files, and evaluation.scorers.")
    if bool(native_task) != bool(scorers):
        raise ValueError("Set both task.name and evaluation.scorers for native data/evaluation")

    def put(key, value):
        OmegaConf.update(config, key, value, force_add=True, merge=False)

    if native_task:
        from src.core.configuration import DataConfig, GenerationEvaluationConfig
        from src.integrations.verl.config import build_verl_overrides

        training_files = _file_list(config.data.train_files)
        validation_files = _file_list(config.data.val_files)
        if not training_files or not validation_files:
            raise ValueError("VERL training requires explicit training and validation files.")
        prepared = DataConfig(
            train={"file": training_files[0],
                   "max_samples": config.data.get("train_max_samples", -1)},
            validation={"file": validation_files[0],
                        "max_samples": config.data.get("val_max_samples", -1)},
        )
        reward_config = GenerationEvaluationConfig(
            scorers=OmegaConf.to_container(scorers, resolve=True),
            timeout_seconds=evaluation.get("timeout_seconds", 10),
            generation={
                "max_response_length": config.data.max_response_length,
                "temperature": config.get("es", {}).get("temperature", 1.0),
                "num_rollouts": config.get("es", {}).get("num_rollouts", 1),
            },
        )
        hooks = build_verl_overrides(reward_config, data=prepared)
        # VERL owns its multi-file Hydra interface independently of ZO/FO YAML.
        hooks["data"]["train_files"] = training_files
        hooks["data"]["val_files"] = validation_files
        # Keep VERL's explicit validation limit when no native validation scope is given.
        hooks["data"]["val_max_samples"] = evaluation.get("validation", {}).get(
            "max_samples", config.data.get("val_max_samples", -1)
        )
        for key, value in hooks["data"].items():
            put(f"data.{key}", value)
        kwargs = hooks["custom_reward_function"]["reward_kwargs"]
        kwargs["max_workers"] = evaluation.get("max_workers", 1)
        if algorithm == "es":
            put("es.max_tokens", reward_config.generation.max_response_length)
            put("data.task_type", "custom")
            put("data.reward_kwargs", kwargs)
        else:
            for key in ("custom_reward_function", "reward_manager", "reward_model"):
                for field, value in hooks[key].items():
                    put(f"{key}.{field}", value)

    address = os.environ.get("RAY_ADDRESS")
    if run_dir and address:
        # Ray starts before the experiment shell. Carry its non-secret settings
        # to workers explicitly; credentials remain in the inherited environment.
        worker_env = {
            key: os.environ[key]
            for key in (
                "VLLM_ATTENTION_BACKEND", "TRANSFORMERS_ATTN_IMPLEMENTATION",
                "WANDB_MODE", "WANDB_PROJECT", "WANDB_ENTITY", "WANDB_DIR",
                "WANDB_NAME", "WANDB_RUN_ID", "VERL_FILE_LOGGER_PATH", "VERL_RUN_DIR", "PYTHONPATH",
            )
            if key in os.environ
        }
        if algorithm == "es":
            import ray
            if not ray.is_initialized():
                ray.init(address=address, include_dashboard=False,
                         runtime_env={"env_vars": worker_env})
        else:
            put("ray_kwargs.ray_init.address", address)
            for key, value in worker_env.items():
                put(f"ray_kwargs.ray_init.runtime_env.env_vars.{key}", value)
    if run_dir:
        Path(run_dir, "meta").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, Path(run_dir, "meta/resolved_config.yaml"), resolve=True)
