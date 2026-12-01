"""ES-at-Scale-style evolution strategy with digested learning rate.

This implementation follows the update used by Qiu et al. (2025), where the
usual ``1 / sigma`` factor is absorbed into the reported learning rate.
For population size ``N``:

    epsilon_j ~ N(0, I)
    theta_j   = theta + sigma * epsilon_j

    z_j       = (reward_j - mean_reward) / std_reward

    theta'    = theta + learning_rate / N * sum_j(z_j * epsilon_j)

    sigma'    = sigma

``learning_rate`` is alpha itself: there is no additional sigma or inverse-sigma
multiplier when committing the update. Sigma still affects the candidate rewards
through the exploration radius. Equal rewards produce a zero update.

Legacy ``standard`` configurations assumed ``model_scale = "sigma"`` and used
``learning_rate = alpha / sigma``. Migrate those values once using
``new_learning_rate = old_learning_rate * sigma``; new callers pass alpha directly.

Reference:
    X. Qiu et al. (2025),
    "Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning",
    Algorithm 1 and the "Learning rate digestion" description.
    arXiv:2509.24372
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
class YuluEvolutionStrategy(EvolutionStrategy):
    """ES-at-Scale standardized-reward ES with fixed scalar exploration sigma."""

    strategy_name = "es_yulu"
    state_spec = (StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),)
    setting_defaults = {"sigma": None, "learning_rate": None, "learning_rate_decay": 1.0}

    # Qiu et al. (2025), Algorithm 1, digest 1/sigma into alpha:
    #
    #   standard form:
    #       Delta theta = alpha_raw / (sigma * N) * sum_j(z_j * epsilon_j)
    #
    #   ES-at-Scale form:
    #       Delta theta = alpha_digested / N * sum_j(z_j * epsilon_j)
    #
    # Here ``learning_rate`` is alpha_digested, exactly as reported by the
    # paper. Sigma is used when generating candidates but is NOT applied again
    # to the committed update direction.
    model_scale = None

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            "lr": config.strategy_settings.get("learning_rate"),
            "sig": config.strategy_settings.get("sigma"),
        }

    def prepare(self, perf_by_key):
        # The worker will materialize:
        #   Delta theta = sum_j weight_j * epsilon_j
        # with
        #   weight_j = learning_rate * z_j / N.
        #
        # No sigma factor belongs here or in model_scale: the configured
        # learning_rate is already the paper's digested learning rate.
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
