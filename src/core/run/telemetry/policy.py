"""Third-party log levels and environment-variable policy."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional


class LibraryOutputPolicy:
    LIBRARIES = ("wandb", "torch", "transformers", "datasets", "ray", "vllm")

    def __init__(self) -> None:
        self.enabled = False
        self._environment_before: Dict[str, Optional[str]] = {}
        self._levels_before: Dict[str, int] = {}

    def configure(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        level = logging.INFO if self.enabled else logging.ERROR
        self._levels_before = {
            name: logging.getLogger(name).level for name in self.LIBRARIES
        }
        for name in self.LIBRARIES:
            logging.getLogger(name).setLevel(level)
        values = self.environment_values(self.enabled)
        self._environment_before = {key: os.environ.get(key) for key in values}
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def restore(self) -> None:
        for name, level in self._levels_before.items():
            logging.getLogger(name).setLevel(level)
        self._levels_before = {}
        for key, value in self._environment_before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._environment_before = {}
        self.enabled = False

    def worker_environment(self) -> Dict[str, str]:
        return {
            key: value
            for key, value in self.environment_values(self.enabled).items()
            if value is not None
        }

    def ray_init_options(self) -> Dict[str, Any]:
        return {
            "logging_level": "INFO" if self.enabled else "ERROR",
            "log_to_driver": self.enabled,
        }

    @staticmethod
    def environment_values(enabled: bool) -> Dict[str, Optional[str]]:
        return {
            "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
            "TRANSFORMERS_VERBOSITY": "warning" if enabled else "error",
            "VLLM_LOGGING_LEVEL": "INFO" if enabled else "ERROR",
            "NCCL_DEBUG": "INFO" if enabled else "WARN",
            "WANDB_SILENT": None if enabled else "true",
            "WANDB_CONSOLE": None if enabled else "off",
            "HF_DATASETS_DISABLE_PROGRESS_BARS": None if enabled else "1",
            "TOKENIZERS_PARALLELISM": None if enabled else "false",
            "TORCH_CPP_LOG_LEVEL": None if enabled else "ERROR",
        }
