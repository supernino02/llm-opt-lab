"""HiZOO, Zhao et al. (ICLR 2025), Algorithm 1's uncentered estimator.

Evaluate an anchor and one mirrored pair using the old diagonal, then update
the Hessian before applying the model step. See docs/HIZOO_IMPLEMENTATION.md.
"""

from dataclasses import replace
import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import EvolutionStrategy, OptimizerUpdate, StateScope, StateVariable


def _hessian_birth(birth):
    return {
        "hessian": torch.ones_like(birth.theta, dtype=birth.state_dtype),
        "epsilon": birth.setting("sigma"),
    }


def _updated_diagonal(diagonal, noise, curvature, alpha, centered):
    if not bool((torch.isfinite(diagonal) & (diagonal > 0)).all()):
        raise ValueError("HiZOO requires a finite positive source Hessian diagonal")
    square = noise.square()
    if centered:
        square.sub_(1)
    updated = (1 - alpha) * diagonal + alpha * (curvature * diagonal * square).abs()
    if not bool((torch.isfinite(updated) & (updated > 0)).all()):
        raise ValueError("HiZOO requires a finite positive updated Hessian diagonal")
    return updated


class _HessianUpdate(OptimizerUpdate):
    updated_state_variables = ("sigma",)
    update_boundary = "block"

    def __init__(self, prepared, alpha, centered):
        self.plus, minus = prepared["pair_keys"]
        super().__init__({0: 0., self.plus: 1., minus: 0.})
        self.curvature = prepared["curvature"]
        self.alpha, self.centered = alpha, centered

    def begin_chunk(self, context):
        return {}

    def observe_member(self, context, scratch, member, weight, epsilon):
        if member.key != self.plus:
            return
        diagonal = context.state.sigma["hessian"].reshape(-1).narrow(
            0, context.start, context.theta.numel())
        dtype = torch.promote_types(torch.float32, epsilon.dtype)
        scratch["updated"] = _updated_diagonal(
            diagonal.to(dtype), epsilon.reshape(-1).to(dtype),
            self.curvature, self.alpha, self.centered)

    def end_chunk(self, context, scratch):
        diagonal = context.state.sigma["hessian"].reshape(-1).narrow(
            0, context.start, context.theta.numel())
        updated = scratch["updated"].to(diagonal.dtype)
        if not bool((torch.isfinite(updated) & (updated > 0)).all()):
            raise ValueError("HiZOO updated Hessian is not finite and positive in its storage dtype")
        diagonal.copy_(updated)


class _HiZOOExploration:
    name = "hizoo_inverse_sqrt_diagonal"

    def apply(self, value, context, direction, inverse=False):
        hessian = value["hessian"].reshape(-1).narrow(0, context.start, context.count)
        if context.count != direction.numel() or not bool((torch.isfinite(hessian) & (hessian > 0)).all()):
            raise ValueError("HiZOO exploration requires a finite positive Hessian diagonal.")
        dtype = torch.promote_types(torch.float32, direction.dtype)
        root = hessian.to(dtype=dtype).sqrt().reshape(direction.shape)
        vector = direction.to(dtype=dtype)
        result = vector * root / value["epsilon"] if inverse else vector * value["epsilon"] / root
        return result.to(dtype=direction.dtype)

    def workspace_bytes(self, birth):
        return 4 * 4 * max(birth.block_widths, default=birth.theta.numel())


@register_evolution_strategy
class HiZOOEvolutionStrategy(EvolutionStrategy):
    """Algorithm 1: one anchor, one Gaussian pair, and a diagonal Hessian EMA."""

    strategy_name = "hizoo"
    requires_memberwise_noise = True
    centered_estimator = False
    state_spec = (
        StateVariable("sigma", StateScope.PER_TENSOR, initializer=_hessian_birth,
                      dtype=torch.float32, operator=_HiZOOExploration()),
        StateVariable("gradient", StateScope.GLOBAL, initial_value=0.),
        StateVariable("curvature", StateScope.GLOBAL, initial_value=0.),
        StateVariable("gradient_numerator", StateScope.GLOBAL, initial_value=0.),
        StateVariable("curvature_numerator", StateScope.GLOBAL, initial_value=0.),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.,
        "hessian_smoothing": 1e-8,
    }
    exploration_scale = "sigma"
    model_scale = "sigma"
    model_state_timing = "after"

    def validate_configuration(self, spec):
        self.validate_gaussian_pair(spec, pairing="mirrored_with_anchor", population_size=3)

    def validate_layout(self, layout):
        if layout.indexing != "identity":
            raise ValueError("HiZOO requires identity tensor indexing")

    def extra_workspace_bytes(self, births):
        return 8 * max((max(birth.block_widths, default=0) for birth in births), default=0)

    def __init__(self, **configured):
        super().__init__(**configured)
        if self.setting("hessian_smoothing") > 1:
            raise ValueError("HiZOO hessian_smoothing must be in (0, 1].")

    @classmethod
    def run_name_parameters(cls, config):
        return {name: config.strategy_settings.get(name)
                for name in ("learning_rate", "sigma", "hessian_smoothing")}

    def finite_differences(self, reward_anchor, reward_plus, reward_minus):
        """Reward ascent; curvature is estimated for the corresponding loss -R."""
        values = tuple(float(value) for value in (reward_anchor, reward_plus, reward_minus))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("HiZOO needs three finite rewards evaluated on the same batch.")
        anchor, plus, minus = values
        epsilon = self.setting("sigma")
        gradient = (plus - minus) / (2 * epsilon)
        curvature = -(plus + minus - 2 * anchor) / (2 * epsilon**2)
        if not math.isfinite(gradient) or not math.isfinite(curvature):
            raise ValueError("HiZOO finite differences overflowed; inspect rewards and sigma.")
        return gradient, curvature

    def prepare(self, perf_by_key):
        if 0 not in perf_by_key or len(perf_by_key) != 3:
            raise ValueError("HiZOO requires the anchor (key 0) and one mirrored pair")
        plus, minus = sorted(key for key in perf_by_key if key != 0)
        anchor_reward, plus_reward, minus_reward = (
            float(perf_by_key[key]["avg_reward"]) for key in (0, plus, minus)
        )
        gradient, curvature = self.finite_differences(anchor_reward, plus_reward, minus_reward)
        return {
            "advantages": {0: 0., plus: gradient, minus: -gradient},
            "gradient": gradient,
            "curvature": curvature,
            "gradient_numerator": plus_reward - minus_reward,
            "curvature_numerator": plus_reward + minus_reward - 2 * anchor_reward,
            "pair_keys": (plus, minus),
        }

    def weigh(self, prepared):
        plus, minus = prepared["pair_keys"]
        # The model operator includes mu. Divide once here to leave u/sqrt(h_new).
        coefficient = self.configured_setting("learning_rate") * prepared["gradient"] / self.setting("sigma")
        return {0: 0., plus: coefficient, minus: 0.}

    def hessian_update(self, prepared, source_iteration):
        """Construct the streaming Hessian transition; controls may override it."""
        return _HessianUpdate(
            prepared, self.setting("hessian_smoothing"), self.centered_estimator)

    def update(self, source_iteration, population, prepared, state=None):
        members = tuple(sorted(population, key=lambda member: member.key))
        if len(members) != 3 or members[0].key != 0 or members[0].noise:
            raise ValueError("HiZOO requires a zero-noise anchor and one mirrored pair")
        plus, minus = members[1:]
        if (len(plus.terms) != 1 or next(iter(plus.terms.values())) != 1.
                or minus.noise != -plus.noise):
            raise ValueError("HiZOO requires a full-space unit +u/-u pair")
        if tuple(prepared["pair_keys"]) != (plus.key, minus.key):
            raise ValueError("HiZOO rewards and population keys must match")
        update = super().update(source_iteration, members, prepared, state)
        return replace(update, optimizer=self.hessian_update(prepared, source_iteration),
            global_replacements={
                name: (state.value_for(name) if state is not None else torch.tensor(0.)).new_tensor(prepared[name])
                for name in ("gradient", "curvature", "gradient_numerator", "curvature_numerator")
            })

    @torch.no_grad()
    def diagonal_step(
        self, theta, hessian, noise, *,
        reward_anchor, reward_plus, reward_minus, source_iteration=0,
    ):
        """Return (new_theta, new_hessian) without mutating caller tensors.

        hessian holds diag(Sigma^{-1}), not Sigma. The three rewards must be
        measured at theta and theta +/- sigma * noise / sqrt(hessian).
        This reference kernel is not an EvolutionUpdate or a pipeline adapter.
        """
        if theta.shape != hessian.shape or theta.shape != noise.shape:
            raise ValueError("HiZOO theta, Hessian diagonal, and noise must have identical shapes.")
        if theta.device != hessian.device or theta.device != noise.device:
            raise ValueError("HiZOO tensors must share a device.")
        if type(source_iteration) is not int or source_iteration < 0:
            raise ValueError("HiZOO source_iteration must be a nonnegative integer.")
        if not all(value.is_floating_point() for value in (theta, hessian, noise)):
            raise ValueError("HiZOO tensors must be floating point.")
        dtype = torch.promote_types(torch.float32, torch.promote_types(
            theta.dtype, torch.promote_types(hessian.dtype, noise.dtype)))
        diagonal = hessian.to(dtype=dtype)
        u = noise.to(dtype=dtype)
        if not bool((torch.isfinite(diagonal) & (diagonal > 0)).all()):
            raise ValueError("HiZOO requires a finite positive Hessian diagonal.")
        if not bool(torch.isfinite(theta).all()) or not bool(torch.isfinite(u).all()):
            raise ValueError("HiZOO model values and noise must be finite.")
        gradient, curvature = self.finite_differences(reward_anchor, reward_plus, reward_minus)
        alpha = self.setting("hessian_smoothing")
        updated = _updated_diagonal(diagonal, u, curvature, alpha, self.centered_estimator)
        rate = self.configured_setting("learning_rate") * self.setting("learning_rate_decay")**source_iteration
        model = theta.to(dtype=dtype) + rate * gradient * u / updated.sqrt()
        model, updated = model.to(theta.dtype), updated.to(hessian.dtype)
        if not bool((torch.isfinite(updated) & (updated > 0)).all()) or not bool(torch.isfinite(model).all()):
            raise ValueError("HiZOO update is non-finite or its Hessian diagonal underflowed.")
        return model, updated
