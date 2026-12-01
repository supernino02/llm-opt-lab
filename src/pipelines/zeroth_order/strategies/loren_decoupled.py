"""Layer-based LOREN with the rate reparameterization in Appendix C.

Configured learning_rate and sigma_update_rate are eta' and nu', where
eta' = eta / sqrt(rho) and nu' = nu / sqrt(rho). The inherited factor and
score retain their 1/sqrt(rho), so both update coefficients multiply by
sqrt(rho). Exploration remains epsilon * P * u.

State ownership, block geometry, RLOO, and owner-boundary commits are
inherited from the private mathematical variant. Native loren instead mirrors
the released author's optimizer. See docs/LOREN_PAPER_DIFFERENCES.md for the
distinct contracts; no rate-only conversion to native loren exists.
"""

import math

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._loren_paper import (
    PaperLORENEvolutionStrategy,
    _LorenFactorUpdate,
)


@register_evolution_strategy
class LORENDecoupledEvolutionStrategy(PaperLORENEvolutionStrategy):
    """LOREN with Appendix C's primed model and covariance learning rates."""

    strategy_name = "loren_decoupled"

    def weigh(self, prepared):
        scale = math.sqrt(self.setting("damping"))
        return {key: scale * weight for key, weight in super().weigh(prepared).items()}

    def optimizer_update(self, prepared):
        rate = self.setting("sigma_update_rate") * math.sqrt(self.setting("damping"))
        return _LorenFactorUpdate(prepared["coefficients"], rate)
