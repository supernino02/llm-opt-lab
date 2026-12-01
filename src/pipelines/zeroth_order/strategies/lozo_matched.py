"""LOZO with exact global trace normalization at birth and every factor refresh.

Only two global scalars change; the factors, rank, and refresh rule remain LOZO.
For each matrix's m rows and factor V, its covariance trace is m*||V||_F^2.
The corresponding mean-update trace is divided by rank. Vector parameters
contribute their number of coordinates to both traces.
"""
from dataclasses import replace
import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.state_allocation import allocation_births
from src.pipelines.zeroth_order.strategies.base import StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.lozo import (
    LOZOEvolutionStrategy, _factor_birth, _right_factor, _RefreshRightFactors,
)


def _target_variance(birth):
    return birth.theta.new_tensor(
        birth.setting("target_noise_variance"), dtype=torch.float64)


class _RefreshMatchedFactors(_RefreshRightFactors):
    def __init__(self, generation, sigma, gain):
        super().__init__(generation)
        self.sigma, self.gain = sigma, gain

    def end_chunk(self, context, scratch):
        super().end_chunk(context, scratch)
        if self.generation is not None:
            context.state.sigma["scale"] = self.sigma
            context.state.projection["scale"] = 1 / (
                context.state.projection["rank"] * self.gain)


@register_evolution_strategy
class MatchedLOZOEvolutionStrategy(LOZOEvolutionStrategy):
    strategy_name = "lozo_matched"
    setting_defaults = {**LOZOEvolutionStrategy.setting_defaults,
                        "target_noise_variance": None}
    state_spec = (
        *LOZOEvolutionStrategy.state_spec,
        StateVariable("mean_effective_learning_rate", StateScope.GLOBAL,
                      setting="learning_rate", dtype=torch.float64),
        StateVariable("mean_diagonal_noise_variance", StateScope.GLOBAL,
                      initializer=_target_variance, dtype=torch.float64),
    )

    def __init__(self, **configured):
        super().__init__(**configured)
        if self.setting("target_noise_variance") <= 0:
            raise ValueError("target_noise_variance must be positive")
        self._normalizers = {}

    def validate_layout(self, layout):
        super().validate_layout(layout)
        self._geometry = []
        for birth in allocation_births(layout, torch.float32, self):
            value = _factor_birth(replace(birth, settings=self.settings), model=False)
            self._geometry.append((birth.theta.numel(), value))
        self._normalizers = {}

    def normalization(self, generation):
        if generation not in self._normalizers:
            if not hasattr(self, "_geometry"):
                raise RuntimeError("Matched LOZO requires a validated layout")
            count, covariance, gain = 0, 0., 0.
            for size, value in self._geometry:
                count += size
                if not value["columns"]:
                    covariance += size
                    gain += size
                    continue
                right = _right_factor(
                    value["right"].shape, value["seed"], generation,
                    torch.device("cpu"), torch.float32)
                for start, stop, offset, width in value["segments"]:
                    trace = (stop - start) / width * right[
                        offset:offset + width].double().square().sum().item()
                    covariance += trace
                    gain += trace / value["rank"]
            covariance, gain = covariance / count, gain / count
            if not math.isfinite(covariance + gain) or min(covariance, gain) <= 0:
                raise ValueError("Matched LOZO requires finite positive factor traces")
            self._normalizers[generation] = (
                math.sqrt(self.setting("target_noise_variance") / covariance), gain)
        return self._normalizers[generation]

    def initialize_variable(self, variable, birth):
        value = super().initialize_variable(variable, birth)
        if variable.name in ("sigma", "projection") and birth.theta.device.type != "meta":
            sigma, gain = self.normalization(0)
            value["scale"] = sigma if variable.name == "sigma" else 1 / (value["rank"] * gain)
        return value

    def prepare_with_state(self, perf_by_key, state):
        prepared = super().prepare(perf_by_key)
        sigma = state.value_for("sigma")[0]["scale"]
        # The normalized projection already contains 1/G. Correct only the
        # central-difference denominator to the actual exploration sigma.
        prepared["weights"] = {
            key: weight * self.setting("sigma") / sigma
            for key, weight in prepared["weights"].items()
        }
        prepared["matched_nominal_sigma"] = sigma
        prepared["target_noise_variance"] = self.setting("target_noise_variance")
        return prepared

    def update(self, source_iteration, population, prepared, state=None):
        update = super().update(source_iteration, population, prepared, state)
        generation = update.optimizer.generation
        sigma, gain = self.normalization(
            (source_iteration + 1) // int(self.setting("sampling_interval")))
        return replace(
            update, optimizer=_RefreshMatchedFactors(generation, sigma, gain),
            global_replacements={
                "mean_effective_learning_rate": state.value_for(
                    "mean_effective_learning_rate").new_tensor(
                        self.configured_setting("learning_rate") *
                        self.setting("learning_rate_decay") ** source_iteration),
            },
        )
