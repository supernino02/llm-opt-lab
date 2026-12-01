
"""HiZOO with one global scalar curvature state."""

from dataclasses import replace
import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.strategies.base import StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.hizoo import HiZOOEvolutionStrategy


@register_evolution_strategy
class HiZOOGlobalScalarEvolutionStrategy(HiZOOEvolutionStrategy):
    """HiZOO with a single global scalar instead of a Hessian diagonal."""

    strategy_name = "hizoo_scalar"

    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),
        *(
            variable
            for variable in HiZOOEvolutionStrategy.state_spec
            if variable.name != "sigma"
        ),
    )

    # The global replacement is committed after the model traversal.
    # Use the old state during traversal and correct the coefficient
    # to reproduce HiZOO's after-Hessian-update model step.
    model_state_timing = "before"

    def update(self, source_iteration, population, prepared, state=None):
        if state is None:
            raise ValueError("Global scalar HiZOO requires a state snapshot")

        previous = state.value_for("sigma")

        alpha = self.setting("hessian_smoothing")
        curvature = prepared["curvature"]

        multiplier = 1 - alpha + alpha * abs(curvature)
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("Invalid global scalar Hessian update")
        scale = math.sqrt(1.0 / multiplier)
        # Store epsilon / sqrt(hessian), the effective exploration scale.
        new_sigma = previous * scale
        if not bool(torch.isfinite(new_sigma).all()) or not bool((new_sigma > 0).all()):
            raise ValueError("Invalid global scalar exploration scale")

        # The parent weighs the direction assuming an after-update
        # inverse sqrt Hessian. Compensate because the global state
        # replacement is not applied during the model traversal.
        adjusted = dict(prepared)
        adjusted["gradient"] = prepared["gradient"] * scale

        update = super().update(
            source_iteration, population, adjusted, state
        )

        # Restore true diagnostics; replace the inherited per-coordinate
        # optimizer with a single global state replacement.
        replacements = dict(update.global_replacements)
        replacements["gradient"] = (
            replacements["gradient"].new_tensor(prepared["gradient"])
        )
        replacements["sigma"] = new_sigma

        return replace(
            update,
            optimizer=None,
            global_replacements=replacements,
        )
