"""Declarative registration contract for upstream TRL trainers."""

from __future__ import annotations

from abc import ABC
from typing import Any, Mapping


class FirstOrderAlgorithm(ABC):
    """Identify an upstream trainer without reimplementing its optimization step."""

    algorithm_name: str
    trainer_class_name: str
    config_class_name: str

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        del config
        return {}
