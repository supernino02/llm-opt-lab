"""ZO-SGD gated by a fixed reward threshold.

For one coordinate and q population members::

    theta_j = theta + sigma * epsilon_j
    accept  = 1 if max_j(reward_j) > reward_threshold else 0
    w_j     = accept * learning_rate * reward_j / q
    theta'  = theta + (1 / sigma) * sum_j(w_j * epsilon_j)
    sigma'  = sigma

The threshold is a setting, not an evaluated unperturbed-model baseline.

Algorithm status: this is the local proposal's reward-threshold heuristic,
NOT published ZO-SGD-Cons. In Appendix A of Zhang et al., "Revisiting Zeroth-Order
Optimization for Memory-Efficient LLM Fine-Tuning: A Benchmark",
arXiv:2402.11592, the reward-ascent version of the conservative rule is::

    g = estimated reward gradient
    theta' = argmax_y R(y), y in {theta, theta + lr*g, theta - lr*g}

Those are three model evaluations after estimating g. The exploration rewards
R(theta + sigma*epsilon_j) are generally not rewards at theta +/- lr*g.
Consequently, this threshold gate cannot guarantee that the committed model
improves even when one exploration candidate passes the threshold.

The current prepare/weigh interface receives only exploration rewards and has
no callback to evaluate the two proposed updates. Implementing the published
rule requires a second evaluation phase in the trainer; changing these weights
alone cannot implement it. This class retains the explicitly documented local
heuristic pending that orchestration decision.
"""


import math
from typing import Any, Mapping

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.zo_sgd import ZOSGDEvolutionStrategy

#---------------------------------------------------------------
#CANNOT BE IMPLEMENTED WIT THIS ABSTRACTION, SO IT IS REMOVED
#---------------------------------------------------------------
#@register_evolution_strategy
class ZOSGDConsEvolutionStrategy(ZOSGDEvolutionStrategy):
    """Skip updates unless at least one candidate exceeds reward_threshold."""

    strategy_name = "zo_sgd_cons"
    state_spec = (StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),)
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.0,
        "reward_threshold": 0.0,
    }
    model_scale = "inv(sigma)"

    def __init__(self, **configured: float):
        # The base validates positive scales; a reward threshold may be any
        # finite number, including the documented default of zero.
        threshold = float(configured.pop("reward_threshold", 0.0))
        if not math.isfinite(threshold):
            raise ValueError("reward_threshold must be finite.")
        super().__init__(**configured, reward_threshold=1.0)
        self.set_setting("reward_threshold", threshold)

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            **super().run_name_parameters(config),
            "thresh": config.strategy_settings.get("reward_threshold"),
        }

    def prepare(self, perf_by_key: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
        # First construct the ordinary raw-reward ZO-SGD direction. The gate
        # accepts or rejects the whole direction; it does not select a candidate.
        prepared = super().prepare(perf_by_key)
        best_reward = max(
            (float(perf.get("avg_reward", 0.0)) for perf in perf_by_key.values()),
            default=float("-inf"),
        )
        if best_reward <= self.setting("reward_threshold"):
            # accept = 0: commit an empty direction and keep the model fixed.
            prepared["weights"] = {key: 0.0 for key in prepared["weights"]}
            prepared["advantages"] = {key: 0.0 for key in prepared["advantages"]}
        # A passing candidate does not establish the quality of this combined
        # update. There is deliberately no claim of monotonic improvement.
        return prepared
