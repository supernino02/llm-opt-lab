"""HiZOO control that reassigns the updated diagonal within execution blocks.

The full updated diagonal (EMA included) is permuted before the model update.
Each block keeps exactly the same multiset of values it would have had without
permutation. The gradient direction and finite differences are unchanged.
The independent local PRNG is deterministic under replay; it never consumes the
population-noise stream. This is a blockwise, not model-wide, permutation.
"""
import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._hizoo_traces import HiZOOTraceMixin, TRACE_STATE
from src.pipelines.zeroth_order.strategies.hizoo import HiZOOEvolutionStrategy, _HessianUpdate


def permutation_indices(count, *, seed, iteration, owner, start, device):
    combined = (int(seed) + 1000003 * (iteration + 1)
                + 104729 * (owner + 1) + 15485863 * start) % (2**63 - 1)
    generator = torch.Generator(device=device).manual_seed(combined)
    return torch.randperm(count, generator=generator, device=device)


class _PermutedHessianUpdate(_HessianUpdate):
    def __init__(self, prepared, alpha, centered, seed, iteration):
        super().__init__(prepared, alpha, centered)
        self.seed, self.iteration = seed, iteration

    def observe_member(self, context, scratch, member, weight, epsilon):
        super().observe_member(context, scratch, member, weight, epsilon)
        if member.key == self.plus:
            updated = scratch["updated"]
            indices = permutation_indices(
                updated.numel(), seed=self.seed, iteration=self.iteration,
                owner=context.owner, start=context.start, device=updated.device)
            scratch["updated"] = updated.reshape(-1)[indices].reshape(updated.shape)


@register_evolution_strategy
class PermutedHiZOOEvolutionStrategy(HiZOOTraceMixin, HiZOOEvolutionStrategy):
    strategy_name = "hizoo_permuted"
    state_spec = (*HiZOOEvolutionStrategy.state_spec, *TRACE_STATE)
    setting_defaults = {**HiZOOEvolutionStrategy.setting_defaults, "permutation_seed": 12345}

    def __init__(self, **configured):
        super().__init__(**configured)
        value = self.setting("permutation_seed")
        if not value.is_integer() or value > 2**32 - 1:
            raise ValueError("HiZOO permutation_seed must be a 32-bit nonnegative integer")

    def hessian_update(self, prepared, source_iteration):
        return _PermutedHessianUpdate(
            prepared, self.setting("hessian_smoothing"), self.centered_estimator,
            int(self.setting("permutation_seed")), source_iteration)

    @torch.no_grad()
    def diagonal_step(self, theta, hessian, noise, *,
                      reward_anchor, reward_plus, reward_minus, source_iteration=0):
        # The reference treats its input as one execution block (owner 0).
        _, updated = super().diagonal_step(
            theta, hessian, noise, reward_anchor=reward_anchor,
            reward_plus=reward_plus, reward_minus=reward_minus,
            source_iteration=source_iteration)
        indices = permutation_indices(
            updated.numel(), seed=int(self.setting("permutation_seed")),
            iteration=source_iteration, owner=0, start=0, device=updated.device)
        updated = updated.reshape(-1)[indices].reshape(updated.shape)
        gradient, _ = self.finite_differences(
            reward_anchor, reward_plus, reward_minus)
        rate = self.configured_setting("learning_rate") * self.setting(
            "learning_rate_decay") ** source_iteration
        dtype = torch.promote_types(torch.float32, torch.promote_types(
            theta.dtype, torch.promote_types(hessian.dtype, noise.dtype)))
        model = (theta.to(dtype) + rate * gradient * noise.to(dtype) /
                 updated.to(dtype).sqrt()).to(theta.dtype)
        if not bool(torch.isfinite(model).all()):
            raise ValueError("Permuted HiZOO model update is non-finite")
        return model, updated

    def extra_workspace_bytes(self, births):
        return super().extra_workspace_bytes(births) + 16 * max(
            (max(b.block_widths, default=0) for b in births), default=0)
