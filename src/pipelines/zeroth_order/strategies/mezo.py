"""Memory-efficient central differences using exact mirrored noise pairs.

For one coordinate and P pairs (q = 2 * P evaluated members)::

    theta_p+ = theta + sigma * z_p
    theta_p- = theta - sigma * z_p
    g        = sum_p((R_p+ - R_p-) * z_p) / (2 * P * sigma)
    w_p+     = learning_rate * R_p+ / (2 * P)
    w_p-     = learning_rate * R_p- / (2 * P)
    theta'   = theta + (1 / sigma) * sum_p(w_p+ * z_p + w_p- * (-z_p))
    sigma'   = sigma

The sampler supplies the minus sign in the second member's noise.

This is Algorithm 1's two-point update in Malladi et al., "Fine-Tuning Language
Models with Just Forward Passes", arXiv:2305.17333, written for reward ascent
instead of loss descent. P=1 is the single-direction rule; P>1 averages several
such estimates. Both sides must evaluate the same objective/training batch.
Independent rollout randomness can still add noise to the reward difference.

MeZO's memory saving comes from regenerating z from its seed during the update,
not from a different gradient formula. The ZO worker already does this.
No model-sized gradient or momentum state is allocated by this strategy.
"""


from typing import Any, Mapping, Sequence

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.sampling import PopulationMember
from src.pipelines.zeroth_order.strategies.base import EvolutionUpdate, StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.zo_sgd import ZOSGDEvolutionStrategy


@register_evolution_strategy
class MeZOEvolutionStrategy(ZOSGDEvolutionStrategy):
    """Use pairing: mirrored for lr * mean((R+ - R-) * z / (2 * sigma))."""

    strategy_name = "mezo"
    state_spec = (StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),)
    setting_defaults = {"sigma": None, "learning_rate": None, "learning_rate_decay": 1.0}
    model_scale = "inv(sigma)"

    def prepare(self, perf_by_key: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
        if len(perf_by_key) % 2:
            raise ValueError("MeZO requires an even population with pairing: mirrored.")
        # q = 2 * number_of_pairs. The negative member already carries -z,
        # so both reward coefficients retain their original sign.
        # Negating R_minus here (as the local draft did) would give R_plus +
        # R_minus after multiplying by -z, which is not a finite difference.
        return super().prepare(perf_by_key)

    def update(
        self,
        source_iteration: int,
        population: Sequence[PopulationMember],
        prepared: Mapping[str, Any],
        state=None,
    ) -> EvolutionUpdate:
        members = tuple(sorted(population, key=lambda member: member.key))
        # PopulationSampler assigns sorted consecutive keys to each mirrored
        # pair. Validate the full seed combinations, including subspace terms.
        if len(members) % 2:
            raise ValueError("MeZO requires an even population with pairing: mirrored.")
        for plus, minus in zip(members[::2], members[1::2]):
            if not plus.noise or minus.noise != -plus.noise:
                raise ValueError("MeZO requires exact antithetic pairs; use pairing: mirrored.")
        return super().update(source_iteration, members, prepared, state)
