"""ZO-SGD momentum expressed as a pruned sum of historical seeded directions.

For one coordinate, fixed sigma and learning_rate, and q members per iteration::

    theta_t,j = theta_t + sigma * epsilon_t,j
    g_t       = sum_j(reward_t,j * epsilon_t,j) / (q * sigma)
    m_t       = beta * m_(t-1) + g_t
    theta_t+1 = theta_t + learning_rate * m_t
    sigma_t+1 = sigma

Store coefficients c_t whose seeded sum is learning_rate * sigma * m_t::

    c_t = beta * c_(t-1) + current_coefficients
    current_coefficients_j = learning_rate * reward_t,j / q
    theta_t+1 = theta_t + (1 / sigma) * sum_seed(c_t,seed * epsilon_seed)

This is the momentum convention in Appendix A of Zhang et al., "Revisiting
Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning: A Benchmark",
arXiv:2402.11592. The local proposal instead used an EMA with (1-beta)*g_t.
For fixed beta those differ by a learning-rate factor of 1-beta; they are not
the same update with the same configured learning_rate.

truncation_threshold defaults to zero: retain history for the stated recurrence,
subject to the shared seed algebra's 1e-12 coefficient cutoff. A positive
threshold enables an approximation that drops decayed seed coefficients below
that value before adding the current generation. The threshold is measured in
the stored c coefficients, before learning-rate scheduling and division by sigma.
With learning-rate decay enabled, the complete momentum direction is scaled by
learning_rate_decay**t at zero-based iteration t; stored history retains the
initial learning-rate factor.

Retaining every historical direction costs increasing noise-regeneration work.
momentum_buffer_size limits history to the latest k iterations in FIFO order,
including the current iteration. It defaults to -1 for unlimited history.
Pruning limits this in practice but is not an exact implementation of momentum.
This method inherits ZO-SGD's estimator: use mirrored sampling for central
differences; unpaired sampling uses the raw one-point estimator.
"""


import math
from collections import deque
from typing import Any, Mapping, Sequence

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.sampling import NoiseCombination, PopulationMember
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionUpdate,
    Population,
    StateScope,
    StateVariable,
)
from src.pipelines.zeroth_order.strategies.zo_sgd import ZOSGDEvolutionStrategy


def momentum_history(birth):
    size = int(birth.setting("momentum_buffer_size"))
    return deque(maxlen=None if size == -1 else size)


@register_evolution_strategy
class ZOSGDMMTEvolutionStrategy(ZOSGDEvolutionStrategy):
    """m = beta * m + g; theta += lr * m.

    History is declared optimizer state and is saved in checkpoints.
    Each emitted model step contains its complete historical seed combination.
    """

    strategy_name = "zo_sgd_mmt"
    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),
        StateVariable("momentum_history", StateScope.GLOBAL, initializer=momentum_history),
    )
    setting_defaults = {
        "sigma": None,
        "learning_rate": None,
        "learning_rate_decay": 1.0,
        "beta": 0.9,
        "truncation_threshold": 0.0,
        "momentum_buffer_size": -1,
    }
    model_scale = "inv(sigma)"

    def __init__(self, **configured: float):
        # Zero beta is ordinary ZO-SGD; zero threshold disables optional pruning.
        # Validate these here because the shared constructor requires >0 settings.
        beta = float(configured.pop("beta", self.setting_defaults["beta"]))
        threshold = float(configured.pop(
            "truncation_threshold", self.setting_defaults["truncation_threshold"]
        ))
        buffer_size = float(configured.pop(
            "momentum_buffer_size", self.setting_defaults["momentum_buffer_size"]
        ))
        if not math.isfinite(beta) or not 0.0 <= beta < 1.0:
            raise ValueError("beta must be finite and in [0, 1).")
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("truncation_threshold must be finite and non-negative.")
        if (
            not math.isfinite(buffer_size)
            or (buffer_size != -1 and buffer_size <= 0)
            or not buffer_size.is_integer()
        ):
            raise ValueError("momentum_buffer_size must be a positive integer or -1.")
        super().__init__(
            **configured, beta=1.0, truncation_threshold=1.0, momentum_buffer_size=1.0
        )
        self.set_setting("beta", beta)
        self.set_setting("truncation_threshold", threshold)
        self.set_setting("momentum_buffer_size", buffer_size)

    @classmethod
    def run_name_parameters(cls, config: Any) -> Mapping[str, Any]:
        return {
            **super().run_name_parameters(config),
            "beta": config.strategy_settings.get("beta"),
            "momentum_buffer_size": config.strategy_settings.get("momentum_buffer_size"),
        }

    def update(
        self,
        source_iteration: int,
        population: Sequence[PopulationMember],
        prepared: Mapping[str, Any],
        state,
    ) -> EvolutionUpdate:
        # Inherited prepare stores lr*reward/q without an EMA (1-beta) factor.
        # Expand realized member noises before merging history, so mirrored
        # cancellations and shared subspace seeds have their actual coefficients.
        current = Population(population, self.weigh(prepared)).direction()
        beta = self.setting("beta")
        threshold = self.setting("truncation_threshold")
        buffer_size = int(self.setting("momentum_buffer_size"))
        # Coefficients include lr and momentum decay, but no sigma factor.
        history = deque(
            (
                {seed: coefficient * beta for seed, coefficient in generation.items()}
                for generation in state.value_for("momentum_history")
            ),
            maxlen=None if buffer_size == -1 else buffer_size,
        )
        historical_terms: dict[int, float] = {}
        for generation in history:
            for seed, coefficient in generation.items():
                historical_terms[seed] = historical_terms.get(seed, 0.0) + coefficient
        # Preserve threshold pruning on the combined historical coefficient.
        retained_seeds = {
            seed for seed, coefficient in historical_terms.items()
            if abs(coefficient) >= threshold
        }
        for generation in history:
            for seed in tuple(generation):
                if seed not in retained_seeds:
                    del generation[seed]
        # Appending automatically evicts the oldest iteration when bounded.
        history.append(dict(current.terms))
        terms: dict[int, float] = {}
        for generation in history:
            for seed, coefficient in generation.items():
                terms[seed] = terms.get(seed, 0.0) + coefficient
        direction = NoiseCombination(terms)
        step = self.model_step(source_iteration, direction)
        # Keep history at the initial learning rate so scheduling scales the
        # entire momentum once, without repeatedly decaying stored history.
        # Keep cancelling contributions separate: after FIFO eviction, a seed
        # that cancelled in this update can have a nonzero coefficient again.

        # Every model step records the complete direction needed for replay.
        # The declared deque also preserves the state needed to continue optimization.
        return EvolutionUpdate(model=step, global_replacements={"momentum_history": history})
