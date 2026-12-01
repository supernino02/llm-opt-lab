"""Raw-reward ZO-SGD with fixed scalar exploration sigma.

For one coordinate and q population members::

    theta_j = theta + sigma * epsilon_j
    g       = sum_j(reward_j * epsilon_j) / (q * sigma)
    w_j     = learning_rate * reward_j / q
    theta'  = theta + (1 / sigma) * sum_j(w_j * epsilon_j)
    sigma'  = sigma

Rewards are maximized, so the update adds the estimated reward gradient.

Here q counts evaluated candidates, not antithetic pairs. For independent
standard Gaussian directions this is the one-point estimator of the
Gaussian-smoothed reward gradient: E[R(theta + sigma*z)*z/sigma].
It does not subtract an evaluated R(theta). A constant reward offset therefore
adds sampling noise for a finite unpaired population, although its expectation
is zero. This is a valid one-point estimator, not the two-evaluation
forward-difference estimator (R(theta + sigma*z) - R(theta))*z/sigma.

With mirrored sampling, consecutive members have noises z and -z. Their
contributions combine into (R_plus - R_minus)*z, so the same implementation
becomes the central-difference estimator with q = 2 * number_of_pairs.
For that estimator see Malladi et al., "Fine-Tuning Language Models with Just
Forward Passes", arXiv:2305.17333, Section 2 / Algorithm 1.

The isotropic gradient interpretation assumes full-space Gaussian sampling.
For a fixed subspace z = B*u, the expected update instead contains B*B^T:
it searches through the supplied basis, not an unbiased full-space gradient.
"""


from typing import Any, Mapping

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import EvolutionStrategy, StateScope, StateVariable


@register_evolution_strategy
class ZOSGDEvolutionStrategy(EvolutionStrategy):
    """Estimate the reward gradient without centering or standardization."""

    strategy_name = "zo_sgd"
    # One fixed scalar controls candidate exploration; no optimizer hook changes it.
    state_spec = (StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),)
    setting_defaults = {"sigma": None, "learning_rate": None, "learning_rate_decay": 1.0}
    model_scale = "inv(sigma)"

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            "lr": config.strategy_settings.get("learning_rate"),
            "sig": config.strategy_settings.get("sigma"),
        }

    def prepare(self, perf_by_key: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
        keys = tuple(sorted(int(key) for key in perf_by_key))
        # Keys identify evaluations. The sampler, not the key itself, determines
        # the realized direction (which can contain several subspace seeds).
        # Store lr * reward / q; model_scale supplies 1/sigma on the worker.
        coefficient = (
            self.configured_setting("learning_rate") / len(keys)
            if keys else 0.0
        )
        return {
            "advantages": {
                key: float(perf_by_key[key].get("avg_reward", 0.0))
                for key in keys
            },
            "weights": {
                key: float(perf_by_key[key].get("avg_reward", 0.0)) * coefficient
                for key in keys
            }
        }

    def weigh(self, prepared: Mapping[str, Any]) -> Mapping[int, float]:
        # Population.direction expands these member weights into seed weights.
        # The worker regenerates those seeds and divides the sum by sigma once.
        return prepared["weights"]
