"""Parameter-weighted HiZOO moments, collected during the existing update pass."""
from dataclasses import replace

import torch

from src.pipelines.zeroth_order.strategies.base import OptimizerUpdate, StateScope, StateVariable


def _initial_variance(birth):
    return birth.theta.new_tensor(birth.setting("sigma") ** 2, dtype=torch.float64)


TRACE_STATE = (
    StateVariable("mean_effective_learning_rate", StateScope.GLOBAL,
                  setting="learning_rate", dtype=torch.float64),
    StateVariable("mean_diagonal_noise_variance", StateScope.GLOBAL,
                  initializer=_initial_variance, dtype=torch.float64),
)


class _TraceHessianUpdate(OptimizerUpdate):
    """Wrap a block transition without changing its noise or model direction."""
    updated_state_variables = ("sigma",)
    update_boundary = "block"

    def __init__(self, transition, moments, count, sigma, rate):
        super().__init__(transition.weights)
        self.transition, self.moments = transition, moments
        self.count, self.sigma, self.rate = count, sigma, rate

    def begin_chunk(self, context):
        # Preview and real execution use the same update object. Restart the
        # reductions on each traversal, so a telemetry preview cannot double them.
        if context.owner == 0 and context.start == 0:
            for value in self.moments.values():
                value.zero_()
        return self.transition.begin_chunk(context)

    def observe_member(self, context, scratch, member, weight, epsilon):
        self.transition.observe_member(context, scratch, member, weight, epsilon)

    def end_chunk(self, context, scratch):
        old = context.state.sigma["hessian"].reshape(-1).narrow(
            0, context.start, context.theta.numel())
        # Use the stored new diagonal, including the storage-dtype cast.
        new = scratch["updated"].to(old.dtype)
        old_root = old.to(torch.float64).rsqrt()
        new_root = new.to(torch.float64).rsqrt()
        self.moments["mean_diagonal_noise_variance"].add_(
            old_root.square().sum() * (self.sigma**2 / self.count))
        self.moments["mean_effective_learning_rate"].add_(
            (old_root * new_root).sum() * (self.rate / self.count))
        self.transition.end_chunk(context, scratch)


class HiZOOTraceMixin:
    """Exact inverse moments, with old-H exploration and new-H mean updates."""

    def update(self, source_iteration, population, prepared, state=None):
        update = super().update(source_iteration, population, prepared, state)
        if state is None:
            raise ValueError("HiZOO trace collection requires resident state")
        moments = {
            name: torch.zeros_like(state.value_for(name)) for name in
            ("mean_effective_learning_rate", "mean_diagonal_noise_variance")
        }
        count = sum(value["hessian"].numel() for value in state.value_for("sigma"))
        rate = self.configured_setting("learning_rate") * self.setting(
            "learning_rate_decay") ** source_iteration
        return replace(
            update,
            optimizer=_TraceHessianUpdate(
                update.optimizer, moments, count, self.setting("sigma"), rate),
            global_replacements={**update.global_replacements, **moments},
        )

    def extra_workspace_bytes(self, births):
        return super().extra_workspace_bytes(births) + 32 * max(
            (max(b.block_widths, default=0) for b in births), default=0)
