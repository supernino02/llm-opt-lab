"""AdaMeZO, Cai et al., arXiv:2605.00650v1, Algorithm 3.

One Gaussian mirrored pair gives p = (R_plus - R_minus)/(2*sigma).
During T_w warm-up steps, theta += eta*p*z. Thereafter, for the newest h
seed/projection pairs (age i = 0,...,h-1), reconstruct each chunk:

    m = sum(beta1**i * p_i * z_i)
    v = sum(beta2**i * p_i**2 * z_i**2)
    theta += eta * cancel_factor * m / sqrt(v + denominator_epsilon)

Only bounded seed/projection history is persistent; both moments are temporary
chunk buffers. Independent PRNG streams continue across chunks exactly as in
the paper's state-caching description. No Adam bias correction, weight decay,
or implicit (1-beta) factors are added. cancel_factor is Algorithm 3's beta_v.
The paper leaves its numerical value, epsilon and warm-up length unspecified;
their explicit adapter defaults are 1, 1e-8 and 10.
"""
from collections import deque
import math

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.sampling import PerturbationStep
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy, EvolutionUpdate, StateScope, StateVariable,
)


def _history_birth(birth):
    return {
        "entries": deque(maxlen=int(birth.setting("horizon"))),
        "beta1": birth.setting("beta1"),
        "beta2": birth.setting("beta2"),
        "cancel_factor": birth.setting("cancel_factor"),
        "epsilon": birth.setting("denominator_epsilon"),
    }


class _TruncatedAdamDirection:
    name = "adamezo_truncated_moments"
    preserve_direction_dtype = True

    def apply(self, value, context, direction, inverse=False):
        raise ValueError("AdaMeZO reconstructs a nonlinear direction from seed history")

    def direction_from_seeds(self, value, context, noise_for_seed):
        # Repeated seeds must retain a sum of squared projections for v,
        # not the square of their combined first-moment coefficient.
        weights = {}
        for age, (seed, projection) in enumerate(reversed(value["entries"])):
            first, second = weights.get(seed, (0., 0.))
            weights[seed] = (first + value["beta1"]**age * projection,
                             second + value["beta2"]**age * projection**2)
        if not weights:
            raise ValueError("AdaMeZO adaptive direction needs nonempty history")
        m = v = None
        for seed, (first, second) in weights.items():
            noise = noise_for_seed(seed).reshape(-1)
            noise = noise.to(torch.promote_types(torch.float32, noise.dtype))
            if m is None:
                m, v = torch.zeros_like(noise), torch.zeros_like(noise)
            m.add_(noise, alpha=first)
            v.addcmul_(noise, noise, value=second)
        v.add_(value["epsilon"]).sqrt_()
        return m.div_(v).mul_(value["cancel_factor"])

@register_evolution_strategy
class AdaMeZOEvolutionStrategy(EvolutionStrategy):
    strategy_name = "adamezo"
    exploration_scale = "sigma"
    model_scale = None
    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),
        StateVariable("history", StateScope.GLOBAL, initializer=_history_birth,
                      operator=_TruncatedAdamDirection()),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.,
        "horizon": 10,
        "beta1": .7,
        "beta2": .9,
        "warmup_steps": 10,
        "cancel_factor": 1.,
        "denominator_epsilon": 1e-8,
    }

    def __init__(self, **configured):
        special = {name: float(configured.pop(name, self.setting_defaults[name]))
                   for name in ("beta1", "beta2", "warmup_steps")}
        for name in ("beta1", "beta2"):
            if not math.isfinite(special[name]) or not 0 <= special[name] < 1:
                raise ValueError(f"AdaMeZO {name} must be finite and in [0, 1)")
        warmup = special["warmup_steps"]
        if not math.isfinite(warmup) or warmup < 0 or not warmup.is_integer():
            raise ValueError("AdaMeZO warmup_steps must be a nonnegative integer")
        super().__init__(**configured, **{name: 1. for name in special})
        for name, value in special.items():
            self.set_setting(name, value)
        horizon = self.setting("horizon")
        if not horizon.is_integer():
            raise ValueError("AdaMeZO horizon must be a positive integer")
        if warmup < horizon-1:
            raise ValueError("AdaMeZO warmup_steps must be at least horizon-1 to fill the history")

    def validate_configuration(self, spec):
        self.validate_gaussian_pair(spec, pairing="mirrored", population_size=2)
        if spec.tensors.noise_sharing != "independent":
            raise ValueError("AdaMeZO requires independent noise")

    def validate_layout(self, layout):
        if layout.indexing != "identity" or layout.noise_sharing != "independent":
            raise ValueError("AdaMeZO requires identity indexing and independent noise")

    def extra_workspace_bytes(self, births):
        # Global history applies to every tensor, so size scratch against the
        # largest execution chunk, not just the first tensor's birth.
        return max((4 * max(b.block_widths, default=b.theta.numel()) * max(
            4, b.theta.element_size(),
            torch.empty((), dtype=b.state_dtype).element_size()) for b in births), default=0)

    @classmethod
    def run_name_parameters(cls, config):
        return {name: config.strategy_settings.get(name) for name in
                ("learning_rate", "sigma", "horizon", "beta1", "beta2")}

    def prepare(self, perf_by_key):
        keys = tuple(sorted(int(k) for k in perf_by_key))
        if len(keys) != 2:
            raise ValueError("AdaMeZO requires one mirrored pair")
        rewards = [float(perf_by_key[k]["avg_reward"]) for k in keys]
        if not all(math.isfinite(r) for r in rewards):
            raise ValueError("AdaMeZO rewards must be finite")
        projection = (rewards[0]-rewards[1])/(2*self.setting("sigma"))
        if not math.isfinite(projection) or not math.isfinite(projection*projection):
            raise ValueError("AdaMeZO projected gradient overflows")
        return {"pair_keys": keys, "projection": projection,
                "advantages": {keys[0]: projection, keys[1]: -projection}}

    def weigh(self, prepared):
        plus, minus = prepared["pair_keys"]
        return {int(plus): self.configured_setting("learning_rate")*prepared["projection"],
                int(minus): 0.}

    def update(self, source_iteration, population, prepared, state=None):
        members = tuple(sorted(population, key=lambda m: m.key))
        if (len(members) != 2 or len(members[0].terms) != 1
                or next(iter(members[0].terms.values())) != 1.
                or members[1].noise != -members[0].noise
                or tuple(map(int, prepared["pair_keys"])) != tuple(m.key for m in members)):
            raise ValueError("AdaMeZO needs a unit full-space mirrored pair with matching rewards")
        if state is None:
            raise ValueError("AdaMeZO needs its seed/projection history")
        old = state.value_for("history")
        horizon = int(self.setting("horizon"))
        entries = deque(old["entries"], maxlen=horizon)
        entries.append((next(iter(members[0].terms)), float(prepared["projection"])))
        history = {**old, "entries": entries}
        iteration = int(source_iteration)
        rate = self.configured_setting("learning_rate") * self.setting("learning_rate_decay")**iteration
        self._settings["learning_rate"] = rate
        if iteration < int(self.setting("warmup_steps")):
            # theta += eta*p*z; preserve sigma solely for exploration.
            step = PerturbationStep(iteration, {
                entries[-1][0]: rate*entries[-1][1],
            }, None, state_timing="before")
        else:
            if len(entries) != horizon:
                raise ValueError("AdaMeZO adaptive phase requires a complete horizon")
            step = PerturbationStep(iteration, {}, "history",
                                    state_timing="after", state_coefficient=rate)
        return EvolutionUpdate(step, global_replacements={"history": history})
