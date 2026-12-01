"""HELENE, Zhao et al., EMNLP 2025, Algorithms 1–2.

One mirrored Gaussian pair supplies the mean SPSA gradient and each example's
SPSA gradient. A-GNB sums their squares (Algorithm 2, without the 1/B used in
Section 3.4). With reward = -loss, store ascent momentum:

    alpha_t = beta1 + (1-beta1)*exp(-t/T), t starts at 1
    m_t = beta1*m_(t-1) + alpha_t*g_t
    h_t = beta2*h_old + (1-beta2)*sum_b(g_b**2), every k steps
    theta += eta_t*m_t/(gamma*max(h_t,lambda_i)+epsilon)

The layer thresholds instantiate the paper's positive lambda_i with
lambda_i = clipping_radius/(2*sqrt(number_of_parameters_in_layer_i)).
Packed QKV and gate/up projections retain separate logical layer thresholds.
Both state arrays start at zero.
No momentum bias correction, gradient clipping, or extra anchor evaluation.
See docs/HELENE_IMPLEMENTATION.md for the paper's inconsistencies and scope.
"""
import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies._layers import layer_ranges, require_layer_metadata
from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.sampling import PerturbationStep
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy, EvolutionUpdate, OptimizerUpdate, StateScope, StateVariable,
)


def _moments_birth(birth):
    return {
        "momentum": torch.zeros_like(birth.theta, dtype=birth.state_dtype),
        "hessian": torch.zeros_like(birth.theta, dtype=birth.state_dtype),
        "thresholds": tuple((start, stop, birth.setting("clipping_radius") / (2 * math.sqrt(stop-start)))
                            for start, stop, _ in layer_ranges(birth)),
        "gamma": birth.setting("hessian_scale"),
        "epsilon": birth.setting("denominator_epsilon"),
    }


class _HeleneDirection:
    name = "helene_momentum_direction"

    def apply(self, value, context, direction, inverse=False):
        raise ValueError("HELENE momentum is a stored direction, not a noise operator")

    def direction(self, value, context):
        m = value["momentum"].reshape(-1).narrow(0, context.start, context.count)
        h = value["hessian"].reshape(-1).narrow(0, context.start, context.count)
        result = torch.empty_like(m)
        for start, stop, threshold in value["thresholds"]:
            left, right = max(start, context.start), min(stop, context.start+context.count)
            if left < right:
                selection = slice(left-context.start, right-context.start)
                result[selection] = m[selection] / (value["gamma"] * h[selection].clamp_min(threshold) + value["epsilon"])
        return result

    def workspace_bytes(self, birth):
        return 12 * max(birth.block_widths, default=birth.theta.numel())


class _MomentsUpdate(OptimizerUpdate):
    updated_state_variables = ("moments",)

    def __init__(self, prepared, beta1, beta2, alpha, refresh):
        plus, minus = prepared["pair_keys"]
        super().__init__({plus: 1., minus: 0.})
        self.gradient = prepared["gradient"]
        self.squared_gradients = prepared["squared_gradients"]
        self.beta1, self.beta2, self.alpha = beta1, beta2, alpha
        self.refresh = refresh

    def begin_chunk(self, context):
        return {}

    def observe_member(self, context, scratch, member, weight, epsilon):
        if not weight:
            return
        value = context.state.moments
        noise = epsilon.reshape(-1).float()
        old_m = value["momentum"].reshape(-1).narrow(0, context.start, noise.numel())
        scratch["momentum"] = self.beta1 * old_m + self.alpha * self.gradient * noise
        if self.refresh:
            old_h = value["hessian"].reshape(-1).narrow(0, context.start, noise.numel())
            scratch["hessian"] = self.beta2 * old_h + (1 - self.beta2) * self.squared_gradients * noise.square()

    def end_chunk(self, context, scratch):
        for name, updated in scratch.items():
            if not bool(torch.isfinite(updated).all()):
                raise ValueError(f"HELENE {name} update is non-finite")
            context.state.moments[name].reshape(-1).narrow(
                0, context.start, context.theta.numel()).copy_(updated)


@register_evolution_strategy
class HELENEEvolutionStrategy(EvolutionStrategy):
    strategy_name = "helene"
    requires_memberwise_noise = True
    exploration_scale = "sigma"
    model_scale = "moments"
    model_state_timing = "after"
    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),
        StateVariable("moments", StateScope.PER_TENSOR, initializer=_moments_birth,
                      dtype=torch.float32, operator=_HeleneDirection()),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.,
        "beta1": .9,
        "beta2": .99,
        "annealing_steps": 1000,
        "hessian_interval": 10,
        "clipping_radius": 1.,
        "hessian_scale": 1.,
        "denominator_epsilon": 1e-8,
    }

    def __init__(self, **configured):
        betas = {name: float(configured.pop(name, self.setting_defaults[name]))
                 for name in ("beta1", "beta2")}
        if any(not math.isfinite(b) or not 0 <= b < 1 for b in betas.values()):
            raise ValueError("HELENE beta1 and beta2 must be finite and in [0, 1)")
        super().__init__(**configured, beta1=1., beta2=1.)
        for name, value in betas.items():
            self.set_setting(name, value)
        for name in ("annealing_steps", "hessian_interval"):
            if not self.setting(name).is_integer():
                raise ValueError(f"HELENE {name} must be a positive integer")

    def validate_configuration(self, spec):
        self.validate_gaussian_pair(spec, pairing="mirrored", population_size=2)
        if spec.evaluation.generation.num_rollouts != 1:
            raise ValueError("HELENE requires one reward per training example")

    def validate_layout(self, layout):
        require_layer_metadata(layout)
        if layout.indexing != "identity":
            raise ValueError("HELENE requires identity tensor indexing")

    def extra_workspace_bytes(self, births):
        return 12 * max((max(b.block_widths, default=0) for b in births), default=0)

    def prepare(self, perf_by_key):
        keys = tuple(sorted(perf_by_key))
        if len(keys) != 2:
            raise ValueError("HELENE requires one mirrored pair")
        samples = []
        for key in keys:
            metrics = perf_by_key[key]
            if metrics.get("evaluation_failure_count", 0):
                raise ValueError("HELENE needs successful evaluations for every example")
            entries = metrics.get("sample_rewards")
            if not entries:
                raise ValueError("HELENE requires per-example sample_rewards for A-GNB")
            values = {int(entry["sample_idx"]): float(entry["reward"]) for entry in entries}
            if len(values) != len(entries) or not all(math.isfinite(v) for v in values.values()):
                raise ValueError("HELENE sample rewards must have unique ids and finite values")
            mean = math.fsum(values.values()) / len(values)
            if not math.isclose(mean, float(metrics["avg_reward"]), rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("HELENE aggregate reward must equal the mean of its example rewards")
            samples.append(values)
        if samples[0].keys() != samples[1].keys():
            raise ValueError("HELENE mirrored candidates must evaluate the same examples")
        derivatives = [(samples[0][i] - samples[1][i]) / (2 * self.setting("sigma"))
                       for i in sorted(samples[0])]
        gradient = math.fsum(derivatives) / len(derivatives)
        squared = math.fsum(d * d for d in derivatives)
        if not math.isfinite(gradient) or not math.isfinite(squared):
            raise ValueError("HELENE finite differences overflowed")
        return {"pair_keys": keys, "gradient": gradient, "squared_gradients": squared,
                "advantages": {keys[0]: gradient, keys[1]: -gradient}}

    def weigh(self, prepared):
        # Telemetry reports the current gradient's influence. The committed
        # direction lives in tensor state and includes historical momentum.
        plus, minus = prepared["pair_keys"]
        return {plus: self.configured_setting("learning_rate") * prepared["gradient"], minus: 0.}

    def update(self, source_iteration, population, prepared, state=None):
        members = tuple(sorted(population, key=lambda m: m.key))
        if (len(members) != 2 or len(members[0].terms) != 1
                or next(iter(members[0].terms.values())) != 1.
                or members[1].noise != -members[0].noise
                or tuple(prepared["pair_keys"]) != tuple(m.key for m in members)):
            raise ValueError("HELENE needs a unit full-space mirrored pair with matching rewards")
        beta1, beta2 = self.setting("beta1"), self.setting("beta2")
        alpha = beta1 + (1 - beta1) * math.exp(-(source_iteration + 1) / self.setting("annealing_steps"))
        rate = self.configured_setting("learning_rate") * self.setting("learning_rate_decay")**source_iteration
        self._settings["learning_rate"] = rate
        return EvolutionUpdate(
            PerturbationStep(source_iteration, {}, "moments", state_timing="after", state_coefficient=rate),
            _MomentsUpdate(prepared, beta1, beta2, alpha,
                           source_iteration % int(self.setting("hessian_interval")) == 0))
