"""ZO-SGD with signs of paired directional derivatives.

For one coordinate and P mirrored pairs (q = 2 * P evaluations)::

    theta_p+ = theta + sigma * z_p
    theta_p- = theta - sigma * z_p
    d_p      = (R_p+ - R_p-) / (2 * sigma)
    w_p+     = learning_rate * sign(d_p) / (2 * P)
    w_p-     = -w_p+
    theta'   = theta + learning_rate / P * sum_p(sign(d_p) * z_p)
    sigma'  = sigma

Since sigma is positive, sign(d_p) = sign(R_p+ - R_p-). Sigma controls where
rewards are evaluated, but disappears from the update magnitude after signing.
The opposite member coefficients combine with opposite noises, giving two
equal contributions per pair. Exactly equal rewards give zero contribution.

This follows Appendix A's directional formula and the reference zo_sign_opt
implementation of Zhang et al., "Revisiting Zeroth-Order Optimization for
Memory-Efficient LLM Fine-Tuning: A Benchmark", arXiv:2402.11592.
That paper's Section 3 instead describes element-wise sign of the gradient.
These are different algorithms for Gaussian noise: sign(d)*z generally differs
from sign(d*z), and signing an average differs from averaging signed directions.
This class implements the explicit appendix/reference-code variant.

The local proposal's population-mean centering was not a paired derivative:
other pairs could change its signs. Its additional 1/sigma multiplier was also
incorrect for this signed-derivative rule.
"""


import math
from typing import Any, Mapping

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import (
    StateScope,
    StateVariable,
)
from src.pipelines.zeroth_order.strategies.mezo import MeZOEvolutionStrategy


@register_evolution_strategy
class ZOSGDSignEvolutionStrategy(MeZOEvolutionStrategy):
    """Average signed directional derivatives; require pairing: mirrored."""

    strategy_name = "zo_sgd_sign"
    state_spec = (StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),)
    setting_defaults = {"sigma": None, "learning_rate": None, "learning_rate_decay": 1.0}
    # Positive sigma cancels inside sign; applying it again changes the algorithm.
    model_scale = None

    def prepare(self, perf_by_key: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
        keys = tuple(sorted(int(key) for key in perf_by_key))
        if len(keys) % 2:
            raise ValueError("ZO-SGD-SIGN requires an even population with pairing: mirrored.")
        coefficient = self.configured_setting("learning_rate") / len(keys) if keys else 0.0
        advantages = {}
        weights = {}
        for plus, minus in zip(keys[::2], keys[1::2]):
            r_plus = float(perf_by_key[plus].get("avg_reward", 0.0))
            r_minus = float(perf_by_key[minus].get("avg_reward", 0.0))
            if not math.isfinite(r_plus) or not math.isfinite(r_minus):
                raise ValueError("ZO-SGD-SIGN rewards must be finite.")
            # Compare directly: no division, global mean, or arbitrary deadband
            # is needed to determine the sign of this pair's finite difference.
            sign = float(r_plus > r_minus) - float(r_plus < r_minus)
            advantages[plus] = sign
            advantages[minus] = -sign
            weights[plus] = coefficient * sign
            weights[minus] = -weights[plus]
        # Inherited MeZO.update verifies the actual noises are exact opposites;
        # an even number of evaluation keys alone does not establish pairing.
        return {"advantages": advantages, "weights": weights}
