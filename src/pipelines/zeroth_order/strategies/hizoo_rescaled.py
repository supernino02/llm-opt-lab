"""HiZOO controls with a faster per-coordinate diagonal and HiZOO's own schedule.

The diagonal of HiZOO moves at the rate hessian_smoothing (1 - beta, 1e-8 in the paper), so that after a few
thousand iterations its coordinates differ by a few percent only: permuting them (hizoo_permuted) cannot change a
run, whatever information they carry. These controls let the diagonal spread at a larger rate,
anisotropy_smoothing (1 - beta'), while keeping the schedule of HiZOO:

1. within every execution block, the transition of HiZOO is computed twice from the same diagonal, once at
   hessian_smoothing (the reference) and once at anisotropy_smoothing;
2. the second is rescaled by one scalar per block, so that the mean of 1/h over the block -- the mean perturbation
   variance in units of sigma^2 -- equals that of the reference.

The block's mean noise variance follows the reference transition. Permuting the new diagonal can also change the
effective mean step because the perturbation uses the old diagonal and the update uses the new one. With anisotropy_smoothing == hessian_smoothing the strategy is HiZOO
(hizoo_traced) exactly. hizoo_rescaled_permuted additionally reassigns the rescaled diagonal within each block, as
hizoo_permuted does: if the diagonal carried information about single coordinates, only the unpermuted control could
use it.
"""

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._hizoo_traces import HiZOOTraceMixin, TRACE_STATE
from src.pipelines.zeroth_order.strategies.hizoo import (
    HiZOOEvolutionStrategy,
    _HessianUpdate,
    _updated_diagonal,
)
from src.pipelines.zeroth_order.strategies.hizoo_permuted import permutation_indices


def rescaled_diagonal(diagonal, noise, curvature, alpha, anisotropy, centered):
    """HiZOO transition at `anisotropy`, rescaled to the mean of 1/h of the transition at `alpha`."""
    reference = _updated_diagonal(diagonal, noise, curvature, alpha, centered)
    if anisotropy == alpha:
        return reference
    updated = _updated_diagonal(diagonal, noise, curvature, anisotropy, centered)
    ratio = (
        updated.double().reciprocal().mean() / reference.double().reciprocal().mean()
    ).to(updated.dtype)
    rescaled = updated * ratio
    if not bool((torch.isfinite(rescaled) & (rescaled > 0)).all()):
        raise ValueError("Rescaled HiZOO diagonal is not finite and positive")
    return rescaled


class _RescaledHessianUpdate(_HessianUpdate):
    def __init__(self, prepared, alpha, centered, anisotropy, permutation=None):
        super().__init__(prepared, alpha, centered)
        self.anisotropy, self.permutation = anisotropy, permutation

    def observe_member(self, context, scratch, member, weight, epsilon):
        if member.key != self.plus:
            return
        diagonal = (
            context.state.sigma["hessian"]
            .reshape(-1)
            .narrow(0, context.start, context.theta.numel())
        )
        dtype = torch.promote_types(torch.float32, epsilon.dtype)
        updated = rescaled_diagonal(
            diagonal.to(dtype),
            epsilon.reshape(-1).to(dtype),
            self.curvature,
            self.alpha,
            self.anisotropy,
            self.centered,
        )
        if self.permutation is not None:
            seed, iteration = self.permutation
            indices = permutation_indices(
                updated.numel(),
                seed=seed,
                iteration=iteration,
                owner=context.owner,
                start=context.start,
                device=updated.device,
            )
            updated = updated.reshape(-1)[indices].reshape(updated.shape)
        scratch["updated"] = updated


@register_evolution_strategy
class RescaledHiZOOEvolutionStrategy(HiZOOTraceMixin, HiZOOEvolutionStrategy):
    """HiZOO whose diagonal spreads at anisotropy_smoothing, with the schedule of hessian_smoothing."""

    strategy_name = "hizoo_rescaled"
    state_spec = (*HiZOOEvolutionStrategy.state_spec, *TRACE_STATE)
    setting_defaults = {
        **HiZOOEvolutionStrategy.setting_defaults,
        "anisotropy_smoothing": 1e-8,
    }

    def __init__(self, **configured):
        super().__init__(**configured)
        if not 0 < self.setting("anisotropy_smoothing") <= 1:
            raise ValueError("HiZOO anisotropy_smoothing must be in (0, 1].")

    @classmethod
    def run_name_parameters(cls, config):
        return {
            name: config.strategy_settings.get(name)
            for name in (
                "learning_rate",
                "sigma",
                "hessian_smoothing",
                "anisotropy_smoothing",
            )
        }

    def permutation(self, source_iteration):
        return None

    def hessian_update(self, prepared, source_iteration):
        return _RescaledHessianUpdate(
            prepared,
            self.setting("hessian_smoothing"),
            self.centered_estimator,
            self.setting("anisotropy_smoothing"),
            self.permutation(source_iteration),
        )

    def extra_workspace_bytes(self, births):
        return super().extra_workspace_bytes(births) + 24 * max(
            (max(b.block_widths, default=0) for b in births), default=0
        )

    @torch.no_grad()
    def diagonal_step(
        self,
        theta,
        hessian,
        noise,
        *,
        reward_anchor,
        reward_plus,
        reward_minus,
        source_iteration=0,
    ):
        """Reference kernel: the input is one execution block (owner 0, start 0)."""
        if theta.shape != hessian.shape or theta.shape != noise.shape:
            raise ValueError(
                "HiZOO theta, Hessian diagonal, and noise must have identical shapes."
            )
        dtype = torch.promote_types(
            torch.float32,
            torch.promote_types(
                theta.dtype, torch.promote_types(hessian.dtype, noise.dtype)
            ),
        )
        gradient, curvature = self.finite_differences(
            reward_anchor, reward_plus, reward_minus
        )
        updated = rescaled_diagonal(
            hessian.to(dtype).reshape(-1),
            noise.to(dtype).reshape(-1),
            curvature,
            self.setting("hessian_smoothing"),
            self.setting("anisotropy_smoothing"),
            self.centered_estimator,
        )
        permutation = self.permutation(source_iteration)
        if permutation is not None:
            seed, iteration = permutation
            updated = updated[
                permutation_indices(
                    updated.numel(),
                    seed=seed,
                    iteration=iteration,
                    owner=0,
                    start=0,
                    device=updated.device,
                )
            ]
        updated = updated.reshape(theta.shape)
        rate = (
            self.configured_setting("learning_rate")
            * self.setting("learning_rate_decay") ** source_iteration
        )
        model = theta.to(dtype) + rate * gradient * noise.to(dtype) / updated.sqrt()
        model, updated = model.to(theta.dtype), updated.to(hessian.dtype)
        if not bool((torch.isfinite(updated) & (updated > 0)).all()) or not bool(
            torch.isfinite(model).all()
        ):
            raise ValueError(
                "Rescaled HiZOO update is non-finite or its diagonal underflowed."
            )
        return model, updated


@register_evolution_strategy
class PermutedRescaledHiZOOEvolutionStrategy(RescaledHiZOOEvolutionStrategy):
    """hizoo_rescaled, with the rescaled diagonal reassigned within each block at every iteration."""

    strategy_name = "hizoo_rescaled_permuted"
    setting_defaults = {
        **RescaledHiZOOEvolutionStrategy.setting_defaults,
        "permutation_seed": 12345,
    }

    def __init__(self, **configured):
        super().__init__(**configured)
        value = self.setting("permutation_seed")
        if not value.is_integer() or not 0 <= value <= 2**32 - 1:
            raise ValueError(
                "HiZOO permutation_seed must be a 32-bit nonnegative integer"
            )

    def permutation(self, source_iteration):
        return int(self.setting("permutation_seed")), source_iteration
