"""Isotropic evolution strategy with explicit sigma model scaling.

For population size N and fixed scalar sigma:

    epsilon_j ~ N(0, I)
    theta_j   = theta + sigma * epsilon_j
    z_j       = (reward_j - mean_reward) / std_reward
    theta'    = theta + learning_rate * sigma / N * sum_j(z_j * epsilon_j)
    sigma'    = sigma

Reward preparation and learning-rate decay follow es_yulu. The worker applies
``model_scale = "sigma"`` using the existing state-aware update and replay
path. Equal rewards produce a zero update.

For identical sigma and rewards, matching an es_yulu update requires
``isotropic_learning_rate = yulu_learning_rate / sigma``.
"""


from typing import Any, Mapping

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy,
    StateScope,
    StateVariable,
    centered_reward_statistics,
)


@register_evolution_strategy
class IsotropicEvolutionStrategy(EvolutionStrategy):
    """Standardized-reward isotropic ES with explicit sigma scaling."""

    strategy_name = "es_isotropic"
    state_spec = (StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),)
    setting_defaults = {"sigma": None, "learning_rate": None, "learning_rate_decay": 1.0}

    # Multiply by pre-update scalar sigma in the worker.
    model_scale = "sigma"

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            "lr": config.strategy_settings.get("learning_rate"),
            "sig": config.strategy_settings.get("sigma"),
        }

    def prepare(self, perf_by_key):
        # Store learning_rate * z_j / N; the worker multiplies by sigma once.
        keys, centered_rewards, std_reward = centered_reward_statistics(perf_by_key)
        normalizer = len(keys) * std_reward
        coefficient = self.configured_setting("learning_rate") / normalizer if normalizer else 0.0

        return {
            "advantages": {
                int(key): float(centered / std_reward) if std_reward else 0.0
                for key, centered in zip(keys, centered_rewards)
            },
            "weights": {
                int(key): float(centered * coefficient)
                for key, centered in zip(keys, centered_rewards)
            }
        }

    def weigh(self, prepared):
        return prepared["weights"]
