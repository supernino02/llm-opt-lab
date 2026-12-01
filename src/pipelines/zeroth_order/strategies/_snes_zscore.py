"""Shared reward shaping and frozen-sigma behavior for z-score SNES."""

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.strategies.base import EvolutionStrategy
from src.pipelines.zeroth_order.strategies.es_isotropic import IsotropicEvolutionStrategy


class _FixedSigmaOperator:
    """Apply a frozen uniform diagonal with isotropic scalar dtype promotion."""

    def apply(self, value, context, direction, inverse=False):
        return SCALAR.apply(value.reshape(-1)[0], context, direction, inverse)


_FIXED_SIGMA = _FixedSigmaOperator()


class _ZScoreSNESMixin:
    """Use z/N for adaptation and isotropic ES's exact mean coefficients."""

    def __init__(self, **configured):
        super().__init__(**configured)
        if self.setting("sigma_update_rate") == 0:
            self.requires_memberwise_noise = False

    def prepare(self, perf_by_key):
        # Reuse the coefficient calculation, including its floating-point order.
        # Multiplying (z/N) by learning_rate can round differently from isotropic
        # ES's centered_reward * (learning_rate / (N * std_reward)).
        prepared = IsotropicEvolutionStrategy.prepare(self, perf_by_key)
        population_size = len(prepared["advantages"])
        prepared["utilities"] = {
            key: advantage / population_size
            for key, advantage in prepared["advantages"].items()
        }
        return prepared

    def weigh(self, prepared):
        return prepared["weights"]

    def scale_operator(self, name):
        if name == "sigma" and self.setting("sigma_update_rate") == 0:
            # With mixed buffer/state dtypes, a scalar and a diagonal tensor
            # have different PyTorch promotion rules even when values match.
            return _FIXED_SIGMA
        return super().scale_operator(name)

    def initialize_variable(self, variable, birth):
        if self.setting("sigma_update_rate") == 0:
            # A fixed sigma must retain the configured value, including values
            # outside the adaptive strategy's clipping bounds.
            return EvolutionStrategy.initialize_variable(self, variable, birth)
        return super().initialize_variable(variable, birth)

    def optimizer_update(self, prepared):
        if self.setting("sigma_update_rate") == 0 or not any(
            prepared["utilities"].values()
        ):
            # No clamping, noise traversal, or utility permutation on a no-op.
            return None
        return super().optimizer_update(prepared)
